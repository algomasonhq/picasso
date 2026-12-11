//! The full-screen photo viewer: one picture on black, the arrow keys go
//! through the set it was opened from, the wheel and + / - zoom, 0 fits,
//! 1 is actual size, dragging moves, Esc goes back.

use std::path::PathBuf;

use iced::widget::{Column, button, column, container, image, row, space, stack, text};
use iced::{Background, Color, Element, Length, Task, window};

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
}

/// The photo viewer's messages.
#[derive(Clone, Debug)]
pub enum PhotoMsg {
    /// Show `paths[index]`, full screen.
    Open(Vec<PathBuf>, usize),
    Step(isize),
    Zoom(ZoomTo),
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
    }
}

impl App {
    pub fn photo_update(&mut self, msg: PhotoMsg) -> Task<Message> {
        match msg {
            PhotoMsg::Open(paths, index) => {
                let mut photo = Photo {
                    paths,
                    index: 0,
                    size: (1, 1),
                    request: None,
                    back: self.modal.take().map(Box::new),
                };
                photo.show(index);
                self.modal = Some(Modal::Photo(photo));
                window_mode(window::Mode::Fullscreen)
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
    let picture = viewer::photo(image::Handle::from_path(path), p.size, p.request);
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let bar = row![
        light(format!("{name}  ·  {} of {}", p.index + 1, p.paths.len())),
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
