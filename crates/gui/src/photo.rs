//! The full-screen photo viewer: one picture on black, the arrow keys go
//! through the set it was opened from, the wheel and + / - zoom, 0 fits,
//! 1 is actual size, dragging moves, Esc goes back. A clip's first frame
//! plays its clip.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use iced::widget::{Column, button, column, container, image, row, space, stack, text};
use iced::{Background, Color, Element, Length, Subscription, Task, window};
use picasso_service::Service;

use crate::app::{App, Modal};
use crate::message::Message;
use crate::viewer::{self, ZoomTo};

/// What the photo viewer is showing.
#[derive(Debug)]
pub struct Photo {
    paths: Vec<PathBuf>,
    index: usize,
    /// The shown picture's pixel size.
    size: (u32, u32),
    /// The latest Fit or 1:1 button press, numbered.
    request: Option<(u32, ZoomTo)>,
    /// What was open before (the gallery), shown again on close.
    back: Option<Box<Modal>>,
    /// The clip the shown picture is the first frame of.
    video: Option<PathBuf>,
    clip: Clip,
}

/// The shown picture's clip, once asked for.
#[derive(Debug, Default)]
enum Clip {
    #[default]
    Still,
    Loading,
    Playing(Player),
    Failed(String),
}

/// A clip's frames and where playing is.
#[derive(Debug)]
struct Player {
    frames: Frames,
    at: usize,
    paused: bool,
}

/// A clip's frames, ready to draw.
#[derive(Clone, Debug)]
pub struct Frames {
    /// Which clip: zoom and pan stay while its frames change.
    key: u64,
    fps: f32,
    size: (u32, u32),
    handles: Vec<image::Handle>,
}

/// The photo viewer's messages.
#[derive(Clone, Debug)]
pub enum PhotoMsg {
    /// Show `paths[index]`, full screen; `true` plays its clip at once.
    Open(Vec<PathBuf>, usize, bool),
    Step(isize),
    Zoom(ZoomTo),
    /// Play the clip, or pause and go on.
    Play,
    Loaded(PathBuf, Result<Frames, String>),
    /// The next frame is due.
    Tick,
    Close,
}

impl Photo {
    fn path(&self) -> Option<&PathBuf> {
        self.paths.get(self.index)
    }

    fn show(&mut self, index: usize) {
        self.index = index.min(self.paths.len().saturating_sub(1));
        self.size = self
            .path()
            .and_then(|p| ::image::image_dimensions(p).ok())
            .unwrap_or((1, 1));
        self.video = self.path().and_then(|p| picasso_service::video_path(p));
        self.clip = Clip::Still;
    }

    /// Starts, pauses or resumes the clip; a task when it must be read first.
    fn play(&mut self, service: &Arc<Service>) -> Task<Message> {
        match &mut self.clip {
            Clip::Playing(player) => {
                player.paused = !player.paused;
                Task::none()
            }
            Clip::Loading => Task::none(),
            Clip::Still | Clip::Failed(_) => {
                let Some(video) = self.video.clone() else {
                    return Task::none();
                };
                self.clip = Clip::Loading;
                load(Arc::clone(service), video)
            }
        }
    }

    fn tick(&mut self) {
        if let Clip::Playing(p) = &mut self.clip
            && !p.paused
        {
            p.at = (p.at + 1) % p.frames.handles.len().max(1);
        }
    }

    /// While a clip plays: when its next frame is due.
    pub fn frame_rate(&self) -> Option<f32> {
        match &self.clip {
            Clip::Playing(p) if !p.paused => Some(p.frames.fps),
            _ => None,
        }
    }
}

/// Reads `video`'s frames off the UI thread.
fn load(service: Arc<Service>, video: PathBuf) -> Task<Message> {
    Task::perform(
        async move {
            let played = service.play(&video).await.map_err(|e| e.to_string());
            let frames = played.map(|p| Frames {
                key: key_of(&video),
                fps: p.fps,
                size: (p.width, p.height),
                handles: p
                    .frames
                    .into_iter()
                    .map(|rgba| image::Handle::from_rgba(p.width, p.height, rgba))
                    .collect(),
            });
            (video, frames)
        },
        |(video, frames)| Message::Photo(PhotoMsg::Loaded(video, frames)),
    )
}

fn key_of(video: &std::path::Path) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    video.hash(&mut h);
    h.finish()
}

/// Ticks while a clip plays in the photo viewer.
pub fn ticks(app: &App) -> Subscription<Message> {
    match &app.modal {
        Some(Modal::Photo(p)) => p.frame_rate().map_or_else(Subscription::none, |fps| {
            iced::time::every(Duration::from_secs_f32(1.0 / fps.max(1.0)))
                .map(|_| Message::Photo(PhotoMsg::Tick))
        }),
        _ => Subscription::none(),
    }
}

impl App {
    pub fn photo_update(&mut self, msg: PhotoMsg) -> Task<Message> {
        match msg {
            PhotoMsg::Open(paths, index, play) => {
                let mut photo = Photo {
                    paths,
                    index: 0,
                    size: (1, 1),
                    request: None,
                    back: self.modal.take().map(Box::new),
                    video: None,
                    clip: Clip::Still,
                };
                photo.show(index);
                let started = if play {
                    photo.play(&self.service)
                } else {
                    Task::none()
                };
                self.modal = Some(Modal::Photo(photo));
                Task::batch([window_mode(window::Mode::Fullscreen), started])
            }
            PhotoMsg::Play => match &mut self.modal {
                Some(Modal::Photo(p)) => p.play(&self.service),
                _ => Task::none(),
            },
            PhotoMsg::Loaded(video, frames) => {
                if let Some(Modal::Photo(p)) = &mut self.modal
                    && p.video.as_ref() == Some(&video)
                    && matches!(p.clip, Clip::Loading)
                {
                    p.clip = match frames {
                        Ok(frames) => Clip::Playing(Player {
                            frames,
                            at: 0,
                            paused: false,
                        }),
                        Err(e) => Clip::Failed(e),
                    };
                }
                Task::none()
            }
            PhotoMsg::Tick => {
                if let Some(Modal::Photo(p)) = &mut self.modal {
                    p.tick();
                }
                Task::none()
            }
            PhotoMsg::Step(step) => {
                if let Some(Modal::Photo(p)) = &mut self.modal {
                    let index = p.index.saturating_add_signed(step);
                    p.show(index);
                }
                Task::none()
            }
            PhotoMsg::Zoom(to) => {
                if let Some(Modal::Photo(p)) = &mut self.modal {
                    let seq = p.request.map_or(1, |(n, _)| n.wrapping_add(1));
                    p.request = Some((seq, to));
                }
                Task::none()
            }
            PhotoMsg::Close => {
                if !matches!(self.modal, Some(Modal::Photo(_))) {
                    return Task::none();
                }
                if let Some(Modal::Photo(p)) = self.modal.take() {
                    self.modal = p.back.map(|b| *b);
                    // The gallery shows the picture the viewer ended on.
                    if let Some(Modal::Gallery(g)) = &mut self.modal
                        && g.open.is_some()
                    {
                        g.open = Some(p.index);
                    }
                }
                window_mode(window::Mode::Windowed)
            }
        }
    }
}

/// Puts the app's window in `mode`.
fn window_mode(mode: window::Mode) -> Task<Message> {
    window::latest().then(move |id| id.map_or_else(Task::none, |id| window::set_mode(id, mode)))
}

/// The picture on black, with a thin bar over its top.
pub fn view(p: &Photo) -> Element<'_, Message> {
    let Some(path) = p.path() else {
        return space().into();
    };
    let picture = match &p.clip {
        Clip::Playing(player) => viewer::photo(
            player.frames.handles[player.at].clone(),
            player.frames.size,
            p.request,
            Some(player.frames.key),
        ),
        _ => viewer::photo(image::Handle::from_path(path), p.size, p.request, None),
    };
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let bar = row![
        light(format!("{name}  ·  {} of {}", p.index + 1, p.paths.len())),
        space().width(16),
        clip_controls(p),
        space().width(Length::Fill),
        bar_button("‹", (p.index > 0).then_some(PhotoMsg::Step(-1))),
        bar_button(
            "›",
            (p.index + 1 < p.paths.len()).then_some(PhotoMsg::Step(1))
        ),
        space().width(12),
        bar_button("Fit", Some(PhotoMsg::Zoom(ZoomTo::Fit))),
        bar_button("1:1", Some(PhotoMsg::Zoom(ZoomTo::Actual))),
        space().width(12),
        bar_button("✕", Some(PhotoMsg::Close)),
    ]
    .spacing(6)
    .align_y(iced::Center);
    let hint = light(
        "← → next  ·  wheel or + − zoom  ·  drag to move  ·  0 fit  ·  1 actual size  ·  Esc back",
    )
    .size(11);
    let overlay: Column<'_, Message> = column![
        container(bar).padding([8, 14]).style(shade),
        space().height(Length::Fill),
        container(hint).padding([6, 14]).style(shade),
    ];
    container(stack![picture, overlay])
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::BLACK)),
            ..container::Style::default()
        })
        .into()
}

/// Play / pause and where the clip is, when the picture has one.
fn clip_controls(p: &Photo) -> Element<'_, Message> {
    if p.video.is_none() {
        return space().into();
    }
    match &p.clip {
        Clip::Still => bar_button("▶ Play clip", Some(PhotoMsg::Play)),
        Clip::Loading => light("Loading the clip…").into(),
        Clip::Failed(e) => row![
            light(format!("Can't play it: {e}")),
            bar_button("Try again", Some(PhotoMsg::Play)),
        ]
        .spacing(6)
        .align_y(iced::Center)
        .into(),
        Clip::Playing(player) => row![
            bar_button(
                if player.paused {
                    "▶ Play"
                } else {
                    "❚❚ Pause"
                },
                Some(PhotoMsg::Play)
            ),
            light(format!(
                "frame {} of {}",
                player.at + 1,
                player.frames.handles.len()
            )),
        ]
        .spacing(6)
        .align_y(iced::Center)
        .into(),
    }
}

fn light<'a>(caption: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(caption)
        .size(13)
        .color(Color::from_rgb8(0xdd, 0xdd, 0xdd))
}

fn bar_button(caption: &str, on: Option<PhotoMsg>) -> Element<'_, Message> {
    button(light(caption))
        .padding([3, 10])
        .style(|_, status| button::Style {
            background: matches!(status, button::Status::Hovered)
                .then_some(Background::Color(Color::from_rgba8(255, 255, 255, 0.15))),
            text_color: Color::WHITE,
            border: iced::Border::default().rounded(4),
            ..button::Style::default()
        })
        .on_press_maybe(on.map(Message::Photo))
        .into()
}

fn shade(_: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(Color::from_rgba8(0, 0, 0, 0.55))),
        ..container::Style::default()
    }
}
