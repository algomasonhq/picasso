//! The right pane: the image (the imported original until there is one of
//! ours), progress, and what the import could not reproduce.

use std::path::Path;

use iced::widget::{
    Column, Space, button, column, container, image, progress_bar, row, stack, text,
};
use iced::{ContentFit, Element, Length};

use crate::app::App;
use crate::message::{Message, Tool};
use crate::style;
use crate::viewer::{Before, viewer};
use crate::widgets::{self, action};
use crate::workspace::Tab;

impl App {
    pub fn preview(&self) -> Element<'_, Message> {
        let mut pane = Column::new()
            .spacing(12)
            .padding(16)
            .align_x(iced::Center)
            .width(Length::Fill)
            .height(Length::Fill)
            .push(self.stage());
        if let Some(progress) = self.progress() {
            pane = pane.push(progress);
        } else if self.showing_grid() {
            pane = pane.push(widgets::dim("Click a picture to see it bigger").size(12));
        } else if let Some(path) = &self.shown {
            if let Some(back) = self.back_to_grid() {
                pane = pane.push(back);
            }
            pane = pane.push(image_actions(
                path,
                self.tab,
                self.compare_toggle(path),
                self.full_screen(path, false),
                self.full_screen(path, true),
            ));
        }
        pane.push(self.meta()).into()
    }

    /// Opens `shown` full screen, among the history's pictures.
    /// `play` starts the picture's clip at once.
    fn full_screen(&self, shown: &std::path::Path, play: bool) -> Message {
        let mut paths: Vec<_> = self.shots.iter().map(|s| s.path.clone()).collect();
        let index = paths.iter().position(|p| p == shown).unwrap_or_else(|| {
            paths.insert(0, shown.to_path_buf());
            0
        });
        Message::Photo(crate::photo::PhotoMsg::Open(paths, index, play))
    }

    /// The source image of an import arrived (or there is none).
    pub fn original_loaded(&mut self, path: Option<std::path::PathBuf>) {
        self.original = path.map(image::Handle::from_path);
    }

    fn stage(&self) -> Element<'_, Message> {
        if let Some(live) = self
            .live
            .as_ref()
            .filter(|_| self.render_tab == Some(self.tab))
        {
            return frame(Some(live.clone()), None, "");
        }
        if self.showing_grid() {
            return self.batch_grid();
        }
        if self.tab.uses_start() && self.shown.is_none() {
            let empty = if self.tab == Tab::Upscale {
                "The bigger picture appears here."
            } else {
                "The result appears here."
            };
            return frame(None, None, empty);
        }
        if self.recipe.is_none() && self.shown.is_none() && self.original.is_none() {
            return self.welcome();
        }
        if let Some(path) = &self.shown {
            let before = self.before(path);
            return look_into(path, before, self.zoomed_click(), None);
        }
        if let Some(original) = &self.original {
            return frame(Some(original.clone()), Some("Original"), "");
        }
        let empty = if self.recipe.is_some() {
            "Write a prompt and press Generate."
        } else {
            "Choose a checkpoint, or Import ▸ a Civitai link."
        };
        frame(None, None, empty)
    }

    /// First screen without a recipe: importing is the way in.
    fn welcome(&self) -> Element<'_, Message> {
        let checkpoints = self
            .catalog
            .iter()
            .filter(|m| m.kind == picasso_service::domain::ResourceKind::Checkpoint)
            .count();
        let mut col = Column::new()
            .spacing(14)
            .align_x(iced::Center)
            .max_width(520)
            .push(text("Start from an image you like").size(22))
            .push(
                widgets::dim(
                    "Paste a Civitai image link: Picasso finds its model, LoRAs and \
                     settings, downloads what's missing, and makes it again.",
                )
                .size(14)
                .align_x(iced::Center),
            )
            .push(
                row![
                    widgets::primary("Import a Civitai link", Some(Message::OpenImportLink)),
                    action(text("Open a PNG…"), Some(Message::ImportPng)),
                ]
                .spacing(10)
                .align_y(iced::Center),
            );
        if checkpoints > 0 {
            col = col.push(
                action(
                    text(format!(
                        "Or start from one of your {}",
                        widgets::count(checkpoints, "checkpoint")
                    )),
                    Some(Message::OpenBrowser(
                        picasso_service::domain::ResourceKind::Checkpoint,
                    )),
                )
                .style(style::ghost),
            );
        }
        container(col)
            .center(Length::Fill)
            .style(style::frame)
            .into()
    }

    fn progress(&self) -> Option<Element<'_, Message>> {
        let p = self.rendering.as_ref()?;
        #[allow(clippy::cast_precision_loss)] // step counts
        let (done, total) = (p.completed as f32, p.total.max(1) as f32);
        let mut label = if p.total > 0 {
            format!("{} {}/{}", p.stage, p.completed, p.total)
        } else {
            p.stage.clone()
        };
        let results = &self.results;
        if results.is_batch() && self.render_tab == Some(self.tab) {
            label = format!("{} of {} · {label}", results.made.len() + 1, results.asked);
        }
        Some(
            row![
                progress_bar(0.0..=total, done)
                    .girth(6)
                    .length(Length::Fill),
                widgets::dim(label),
                action(text("Cancel"), Some(Message::Cancel)),
            ]
            .spacing(10)
            .align_y(iced::Center)
            .width(Length::Fixed(560.0))
            .into(),
        )
    }

    /// The start picture to compare `shown` with, when it was made from it.
    fn before(&self, shown: &Path) -> Option<Before> {
        if !self.compare {
            return None;
        }
        self.start_of(shown)
    }

    fn start_of(&self, shown: &Path) -> Option<Before> {
        let start = self.start.as_ref().filter(|_| self.tab.uses_start())?;
        if start.path == shown || self.tab == Tab::Video {
            return None;
        }
        let (w, h) = ::image::image_dimensions(shown).ok()?;
        let e = start.extend;
        // An outpaint result holds the picture at its old place, unscaled.
        let extended = self.tab == Tab::Outpaint && e.around(start.size.0, start.size.1) == (w, h);
        #[allow(clippy::cast_precision_loss)] // picture sides
        let place = if extended {
            iced::Rectangle::new(
                iced::Point::new(e.left as f32, e.top as f32),
                iced::Size::new(start.size.0 as f32, start.size.1 as f32),
            )
        } else {
            iced::Rectangle::new(iced::Point::ORIGIN, iced::Size::new(w as f32, h as f32))
        };
        Some(Before {
            handle: start.handle.clone(),
            place,
        })
    }

    /// "Compare with before" when there is a before to compare with.
    fn compare_toggle(&self, shown: &Path) -> Option<Message> {
        self.start_of(shown)?;
        Some(Message::Tool(Tool::Compare(!self.compare)))
    }

    fn meta(&self) -> Element<'_, Message> {
        let mut lines = Column::new().spacing(2).align_x(iced::Center);
        let line = if self.showing_grid() {
            self.batch_line()
        } else {
            self.shown_line.clone()
        };
        if let Some(line) = line {
            lines = lines.push(widgets::dim(line));
        }
        if let Some(source) = self.recipe.as_ref().and_then(|r| r.source.as_ref())
            && !source.not_reproduced.is_empty()
        {
            let line = format!("Not reproduced: {}", source.not_reproduced.join(", "));
            lines = lines.push(text(line).size(12).color(style::WARN));
        }
        for note in &self.notes {
            lines = lines.push(text(note).size(12).color(style::WARN));
        }
        lines.into()
    }
}

/// A picture in the viewer (zoom, pan, compare), with an optional caption.
fn look_into<'a>(
    path: &Path,
    before: Option<Before>,
    on_click: Option<Message>,
    caption: Option<&'a str>,
) -> Element<'a, Message> {
    let size = ::image::image_dimensions(path).unwrap_or((1, 1));
    let picture = viewer(image::Handle::from_path(path), size, before, on_click);
    let content: Element<'a, Message> = match caption {
        Some(caption) => stack![picture, badge(caption)].into(),
        None => picture,
    };
    container(content)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(style::frame)
        .into()
}

fn badge(caption: &str) -> Element<'_, Message> {
    container(
        container(text(caption).size(11))
            .padding([2, 8])
            .style(style::badge),
    )
    .padding(8)
    .into()
}

/// What can be done with the shown image.
fn image_actions(
    path: &std::path::Path,
    here: Tab,
    compare: Option<Message>,
    full_screen: Message,
    play: Message,
) -> Element<'_, Message> {
    let link = |caption: String, message: Message| {
        button(text(caption).size(12))
            .padding([2, 6])
            .style(style::ghost)
            .on_press(message)
    };
    let mut send = row![widgets::dim("Send to").size(12)]
        .spacing(4)
        .align_y(iced::Center);
    for tab in Tab::ALL.into_iter().filter(|t| t.uses_start()) {
        if tab != here {
            send = send.push(link(
                format!("→ {}", tab.label()),
                Message::Tool(Tool::SendTo(tab, path.to_path_buf())),
            ));
        }
    }
    let compare = compare.map(|message| {
        let on = matches!(message, Message::Tool(Tool::Compare(false)));
        let caption = if on {
            "Hide before"
        } else {
            "Compare with before"
        };
        link(caption.to_owned(), message)
    });
    column![
        row![
            play_link(path, play),
            iced::widget::Row::new().extend(compare.map(Element::from)),
            link("⛶ Full screen".to_owned(), full_screen),
            link("Open".to_owned(), Message::OpenImage(path.to_path_buf())),
            link(
                "Show in folder".to_owned(),
                Message::RevealImage(path.to_path_buf())
            ),
            link(
                "Delete".to_owned(),
                Message::DeleteImage(path.to_path_buf())
            ),
        ]
        .spacing(10),
        send,
    ]
    .spacing(4)
    .align_x(iced::Center)
    .into()
}

/// A render's picture so far, ready to show.
pub fn live_handle(preview: &picasso_service::Image) -> image::Handle {
    let channels = usize::from(preview.channels.max(1));
    let rgba = preview
        .pixels
        .chunks_exact(channels)
        .flat_map(|px| match px {
            [g] | [g, _] => [*g, *g, *g, 255],
            [r, g, b] => [*r, *g, *b, 255],
            [r, g, b, a, ..] => [*r, *g, *b, *a],
            [] => [0; 4],
        })
        .collect::<Vec<_>>();
    image::Handle::from_rgba(preview.width, preview.height, rgba)
}

/// "Play video" when the picture is a clip's first frame: it plays full
/// screen in the app.
fn play_link<'a>(path: &Path, play: Message) -> Element<'a, Message> {
    if picasso_service::video_path(path).is_none() {
        return Space::new().into();
    }
    button(text("▶ Play video").size(12))
        .padding([2, 6])
        .style(style::ghost)
        .on_press(play)
        .into()
}

/// An image with an optional caption, or a hint when there is none.
fn frame<'a>(
    handle: Option<image::Handle>,
    caption: Option<&'a str>,
    empty: &'a str,
) -> Element<'a, Message> {
    let content: Element<'a, Message> = match handle {
        Some(handle) => {
            let picture = image(handle)
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(ContentFit::Contain);
            match caption {
                Some(caption) => stack![picture, badge(caption)].into(),
                None => picture.into(),
            }
        }
        None => container(widgets::dim(empty).size(13))
            .center(Length::Fill)
            .into(),
    };
    container(content)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(style::frame)
        .into()
}
