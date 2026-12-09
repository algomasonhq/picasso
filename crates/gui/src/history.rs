//! The strip of recent images; clicking one loads its recipe.

use std::path::{Path, PathBuf};

use iced::widget::{
    Row, button, container, image, mouse_area, row, scrollable, space, stack, text,
};
use iced::{Element, Length, Task};
use picasso_service::HistoryItem;
use picasso_service::domain::{Recipe, sampler_label};

use crate::app::App;
use crate::message::Message;
use crate::style;
use crate::{jobs, widgets};

/// One image in the history.
#[derive(Debug)]
pub struct Shot {
    pub path: PathBuf,
    pub recipe: Option<Recipe>,
    pub thumb: Option<image::Handle>,
}

impl App {
    /// The output folder was read: fill the strip and, on start, continue
    /// with the newest image's recipe.
    pub fn history_loaded(&mut self, items: Vec<HistoryItem>) -> Task<Message> {
        self.shots = items
            .into_iter()
            .map(|item| Shot {
                path: item.path,
                recipe: item.recipe,
                thumb: None,
            })
            .collect();
        let mut tasks: Vec<Task<Message>> = self
            .shots
            .iter()
            .map(|s| jobs::thumbnail(self.service.clone(), s.path.clone()))
            .collect();
        if self.recipe.is_none() && !self.shots.is_empty() {
            tasks.push(self.show_shot(0));
        }
        Task::batch(tasks)
    }

    pub fn thumbnail_loaded(&mut self, path: &Path, handle: Option<image::Handle>) {
        if let Some(shot) = self.shots.iter_mut().find(|s| s.path == path) {
            shot.thumb = handle;
        }
    }

    /// An image was saved (by the window or an MCP client): put it first.
    pub fn image_saved(&mut self, path: PathBuf) -> Task<Message> {
        if self.shots.iter().any(|s| s.path == path) {
            return Task::none();
        }
        let recipe = picasso_service::image_recipe(&path);
        self.shots.insert(
            0,
            Shot {
                path: path.clone(),
                recipe,
                thumb: None,
            },
        );
        self.shots.truncate(jobs::HISTORY);
        jobs::thumbnail(self.service.clone(), path)
    }

    /// Shows history image `index` and loads its recipe.
    pub fn show_shot(&mut self, index: usize) -> Task<Message> {
        let Some(shot) = self.shots.get(index) else {
            return Task::none();
        };
        let (path, recipe) = (shot.path.clone(), shot.recipe.clone());
        self.show_image(path, recipe)
    }

    /// Shows an image Picasso made and loads its recipe, if it has one.
    pub fn show_image(&mut self, path: PathBuf, recipe: Option<Recipe>) -> Task<Message> {
        self.shown = Some(path);
        self.results.grid = false;
        self.notes.clear();
        self.original = None;
        let Some(recipe) = recipe else {
            self.shown_line = None;
            return Task::none();
        };
        self.shown_line = Some(format!(
            "Seed {} · {} steps · {}",
            recipe.sampling.seed,
            recipe.sampling.steps,
            sampler_label(recipe.sampling.sampler)
        ));
        self.set_recipe(recipe)
    }

    pub fn history_strip(&self) -> Element<'_, Message> {
        let content: Element<'_, Message> = if self.shots.is_empty() {
            widgets::dim("Generated images appear here — click one to load its recipe.").into()
        } else {
            let thumbs = self.shots.iter().enumerate().map(|(i, shot)| {
                let picture: Element<'_, Message> = match &shot.thumb {
                    Some(handle) => widgets::cover(handle.clone(), 44, 66),
                    None => container(space())
                        .width(44)
                        .height(66)
                        .style(style::frame)
                        .into(),
                };
                let active = self.shown.as_deref() == Some(shot.path.as_path());
                let thumb = button(picture)
                    .padding(2)
                    .style(style::thumb(active))
                    .on_press(Message::ShowShot(i));
                let mut layers = stack![thumb];
                if self.shot_hover == Some(i) {
                    layers = layers.push(
                        container(
                            button(text("✕").size(10))
                                .padding([1, 4])
                                .style(style::danger)
                                .on_press(Message::DeleteImage(shot.path.clone())),
                        )
                        .align_right(Length::Fill)
                        .padding(3),
                    );
                }
                mouse_area(layers)
                    .on_enter(Message::ShotHover(Some(i)))
                    .on_exit(Message::ShotHover(None))
                    .into()
            });
            scrollable(Row::with_children(thumbs).spacing(8))
                .direction(scrollable::Direction::Horizontal(
                    scrollable::Scrollbar::new().width(4).scroller_width(4),
                ))
                .width(Length::Fill)
                .into()
        };
        let mut strip = row![text("HISTORY").size(11).color(style::DIM), content]
            .spacing(12)
            .align_y(iced::Center);
        if !self.shots.is_empty() {
            strip = strip.push(widgets::action(text("All ›"), Some(Message::OpenGallery)));
        }
        container(strip)
            .padding([8, 14])
            .height(88)
            .width(Length::Fill)
            .style(style::panel)
            .into()
    }
}
