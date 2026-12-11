//! The gallery: every image Picasso made, newest first and grouped by day.
//! One image opens large with what can be done with it: use its recipe,
//! open it, show it in its folder, delete it (to the trash).

use std::path::Path;

use iced::widget::{
    Column, button, column, container, grid, image, mouse_area, row, scrollable, space, stack, text,
};
use iced::{ContentFit, Element, Length, Task};
use picasso_service::HistoryItem;
use picasso_service::domain::sampler_label;

use crate::app::{App, Modal};
use crate::history::Shot;
use crate::message::Message;
use crate::photo::PhotoMsg;
use crate::widgets::{self, action, ghost};
use crate::{jobs, style};

/// Thumbnails added per "Show more".
const PAGE: usize = 120;

/// The gallery's state while it is open.
#[derive(Debug, Default)]
pub struct Gallery {
    pub shots: Vec<Shot>,
    pub loaded: bool,
    /// How many tiles are listed (and have thumbnails loading).
    pub listed: usize,
    /// The image shown large.
    pub open: Option<usize>,
    /// The tile under the mouse (shows its delete button).
    pub hover: Option<usize>,
}

impl App {
    pub fn gallery_update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::OpenGallery => {
                self.modal = Some(Modal::Gallery(Gallery::default()));
                jobs::gallery(self.service.clone())
            }
            Message::GalleryLoaded(items) => {
                let Some(Modal::Gallery(g)) = &mut self.modal else {
                    return Task::none();
                };
                g.shots = items.into_iter().map(Shot::from).collect();
                g.loaded = true;
                self.list_more()
            }
            Message::GalleryMore => self.list_more(),
            Message::GalleryOpen(open) => {
                if let Some(Modal::Gallery(g)) = &mut self.modal {
                    g.open = open;
                }
                Task::none()
            }
            Message::GalleryStep(step) => {
                if let Some(Modal::Gallery(g)) = &mut self.modal
                    && let Some(i) = g.open
                {
                    let last = g.shots.len().saturating_sub(1);
                    g.open = Some(i.saturating_add_signed(step).min(last));
                }
                Task::none()
            }
            Message::ShotHover(hover) => {
                self.shot_hover = hover;
                Task::none()
            }
            Message::GalleryHover(hover) => {
                if let Some(Modal::Gallery(g)) = &mut self.modal {
                    g.hover = hover;
                }
                Task::none()
            }
            Message::UseImage(path) => {
                let recipe = self.gallery_shot(&path).and_then(|s| s.recipe.clone());
                self.modal = None;
                self.show_image(path, recipe)
            }
            Message::OpenImage(path) => {
                if let Err(e) = opener::open(&path) {
                    return self.say(format!("Couldn't open the image: {e}"));
                }
                Task::none()
            }
            Message::RevealImage(path) => {
                if let Err(e) = opener::reveal(&path) {
                    return self.say(format!("Couldn't show the folder: {e}"));
                }
                Task::none()
            }
            Message::DeleteImage(path) => jobs::delete_image(self.service.clone(), path),
            Message::ImageDeleted(path, result) => self.image_deleted(&path, result),
            _ => Task::none(),
        }
    }

    /// Lists the next page of tiles and loads their thumbnails.
    fn list_more(&mut self) -> Task<Message> {
        let Some(Modal::Gallery(g)) = &mut self.modal else {
            return Task::none();
        };
        let from = g.listed;
        g.listed = (g.listed + PAGE).min(g.shots.len());
        let tasks: Vec<Task<Message>> = g.shots[from..g.listed]
            .iter()
            .map(|s| jobs::thumbnail(self.service.clone(), s.path.clone()))
            .collect();
        Task::batch(tasks)
    }

    fn gallery_shot(&self, path: &Path) -> Option<&Shot> {
        let in_gallery = match &self.modal {
            Some(Modal::Gallery(g)) => g.shots.iter().find(|s| s.path == path),
            _ => None,
        };
        in_gallery.or_else(|| self.shots.iter().find(|s| s.path == path))
    }

    /// A thumbnail arrived for the gallery.
    pub fn gallery_thumbnail(&mut self, path: &Path, handle: Option<&image::Handle>) {
        if let Some(Modal::Gallery(g)) = &mut self.modal
            && let Some(shot) = g.shots.iter_mut().find(|s| s.path == path)
        {
            shot.thumb = handle.cloned();
        }
    }

    fn image_deleted(&mut self, path: &Path, result: Result<(), String>) -> Task<Message> {
        if let Err(e) = result {
            return self.say(format!("Couldn't delete: {e}"));
        }
        self.shots.retain(|s| s.path != path);
        if self.shown.as_deref() == Some(path) {
            self.shown = None;
            self.shown_line = None;
        }
        if let Some(Modal::Gallery(g)) = &mut self.modal
            && let Some(index) = g.shots.iter().position(|s| s.path == path)
        {
            g.shots.remove(index);
            g.listed = g.listed.saturating_sub(1);
            g.open = g
                .open
                .and_then(|_| (!g.shots.is_empty()).then(|| index.min(g.shots.len() - 1)));
        }
        self.say("Moved to the trash.")
    }
}

/// The gallery dialog: the grid, or one image large.
pub fn view(g: &Gallery) -> Element<'_, Message> {
    let body = match g.open.and_then(|i| g.shots.get(i).map(|s| (i, s))) {
        Some((i, shot)) => large(g, i, shot),
        None => tiles(g),
    };
    container(body)
        .width(Length::FillPortion(94))
        .height(Length::FillPortion(92))
        .max_width(1600)
        .style(style::dialog)
        .into()
}

/// The grid, a section per day.
fn tiles(g: &Gallery) -> Element<'_, Message> {
    let header = row![
        text("Gallery").size(16),
        widgets::dim(if g.loaded {
            widgets::count(g.shots.len(), "image")
        } else {
            "Loading…".to_owned()
        }),
        space().width(Length::Fill),
        ghost("✕", Message::CloseModal),
    ]
    .spacing(12)
    .align_y(iced::Center);
    let mut sections = Column::new().spacing(14).padding(18);
    if g.loaded && g.shots.is_empty() {
        sections = sections.push(widgets::dim(
            "No images yet. The ones you generate appear here.",
        ));
    }
    let listed = &g.shots[..g.listed.min(g.shots.len())];
    let mut start = 0;
    while start < listed.len() {
        let day = day_of(&listed[start].path);
        let end = listed[start..]
            .iter()
            .position(|s| day_of(&s.path) != day)
            .map_or(listed.len(), |n| start + n);
        let cells: Vec<Element<'_, Message>> = (start..end).map(|i| tile(g, i)).collect();
        sections = sections
            .push(text(day.to_uppercase()).size(11).color(style::DIM))
            .push(
                grid(cells)
                    .fluid(170)
                    .spacing(10)
                    .height(grid::aspect_ratio(2, 3)),
            );
        start = end;
    }
    if g.listed < g.shots.len() {
        sections = sections.push(
            container(action(text("Show more"), Some(Message::GalleryMore))).center_x(Length::Fill),
        );
    }
    column![
        container(header).padding([14, 18]),
        scrollable(sections).height(Length::Fill),
    ]
    .into()
}

fn tile(g: &Gallery, i: usize) -> Element<'_, Message> {
    let shot = &g.shots[i];
    let picture: Element<'_, Message> = match &shot.thumb {
        Some(handle) => widgets::cover(handle.clone(), Length::Fill, Length::Fill),
        None => container(space()).style(style::frame).into(),
    };
    let open = button(picture)
        .padding(0)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(style::thumb(false))
        .on_press(Message::GalleryOpen(Some(i)));
    let mut layers = stack![open];
    if g.hover == Some(i) {
        layers = layers.push(
            container(
                button(text("Delete").size(12))
                    .padding([3, 8])
                    .style(style::danger)
                    .on_press(Message::DeleteImage(shot.path.clone())),
            )
            .align_right(Length::Fill)
            .padding(6),
        );
    }
    mouse_area(layers)
        .on_enter(Message::GalleryHover(Some(i)))
        .on_exit(Message::GalleryHover(None))
        .into()
}

/// One image, large, with its actions.
fn large<'a>(g: &'a Gallery, i: usize, shot: &'a Shot) -> Element<'a, Message> {
    let path = shot.path.clone();
    let step = |caption: &'static str, delta: isize, enabled: bool| {
        action(
            text(caption),
            enabled.then_some(Message::GalleryStep(delta)),
        )
    };
    let header = row![
        ghost("← All images", Message::GalleryOpen(None)),
        widgets::dim(format!("{} of {}", i + 1, g.shots.len())),
        space().width(Length::Fill),
        step("‹ Newer", -1, i > 0),
        step("Older ›", 1, i + 1 < g.shots.len()),
        action(
            text("⛶ Full screen"),
            Some(Message::Photo(PhotoMsg::Open(
                g.shots.iter().map(|s| s.path.clone()).collect(),
                i,
                false,
            ))),
        ),
        ghost("✕", Message::CloseModal),
    ]
    .spacing(10)
    .align_y(iced::Center);
    let picture = image(image::Handle::from_path(&path))
        .width(Length::Fill)
        .height(Length::Fill)
        .content_fit(ContentFit::Contain);
    let about = shot.recipe.as_ref().map_or_else(
        || widgets::dim("No recipe in this image."),
        |r| {
            widgets::dim(format!(
                "{} · seed {} · {} steps · {}",
                r.checkpoint.as_ref().map_or("?", |c| c.name.as_str()),
                r.sampling.seed,
                r.sampling.steps,
                sampler_label(r.sampling.sampler),
            ))
        },
    );
    let prompt = shot
        .recipe
        .as_ref()
        .map(|r| text(r.prompt.positive.clone()).size(12));
    let actions = row![
        widgets::primary(
            "Use this recipe",
            shot.recipe
                .as_ref()
                .map(|_| Message::UseImage(path.clone()))
        ),
        action(text("Open"), Some(Message::OpenImage(path.clone()))),
        action(
            text("Show in folder"),
            Some(Message::RevealImage(path.clone()))
        ),
        space().width(Length::Fill),
        button(text("Delete").size(13))
            .padding([7, 14])
            .style(style::danger)
            .on_press(Message::DeleteImage(path.clone())),
    ]
    .spacing(8)
    .align_y(iced::Center);
    let mut info = Column::new().spacing(6).push(about);
    if let Some(prompt) = prompt {
        info = info.push(scrollable(prompt).height(Length::Shrink));
    }
    column![
        container(header).padding([14, 18]),
        container(picture).padding([0, 18]).height(Length::Fill),
        container(column![info, actions].spacing(12)).padding([12, 18]),
    ]
    .into()
}

/// "Today", "Yesterday" or the date, from the image's day folder.
fn day_of(path: &Path) -> String {
    let folder = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let Ok(date) = folder.parse::<jiff::civil::Date>() else {
        return folder.to_owned();
    };
    let today = jiff::ZonedDateTime::now().date();
    if date == today {
        "Today".to_owned()
    } else if today.yesterday().is_ok_and(|y| y == date) {
        "Yesterday".to_owned()
    } else {
        date.strftime("%A, %B %-d, %Y").to_string()
    }
}

impl From<HistoryItem> for Shot {
    fn from(item: HistoryItem) -> Self {
        Self {
            path: item.path,
            recipe: item.recipe,
            thumb: None,
        }
    }
}
