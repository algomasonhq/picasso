//! Tabs, A1111 style: each tool keeps its own recipe, picture and result;
//! the active tab's state lives in the [`App`] fields, the others wait here.

use std::path::{Path, PathBuf};

use iced::widget::image::Handle;
use iced::widget::{Row, button, container, text};
use iced::{Element, Length, Task};
use picasso_service::ResourceStatus;
use picasso_service::domain::{ControlKind, Extend, InputImage, Recipe};

use crate::app::App;
use crate::batch::Results;
use crate::editor::Form;
use crate::mask::Mask;
use crate::message::{Message, Tool};
use crate::style;

/// A tool tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tab {
    Text,
    Image,
    Inpaint,
    Outpaint,
    Edit,
    Video,
    Upscale,
}

impl Tab {
    pub const ALL: [Self; 7] = [
        Self::Text,
        Self::Image,
        Self::Inpaint,
        Self::Outpaint,
        Self::Edit,
        Self::Video,
        Self::Upscale,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Text => "Text to image",
            Self::Image => "Image to image",
            Self::Inpaint => "Inpaint",
            Self::Outpaint => "Outpaint",
            Self::Edit => "Edit",
            Self::Video => "Video",
            Self::Upscale => "Upscale",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    /// Whether the tab starts from a picture.
    pub const fn uses_start(self) -> bool {
        !matches!(self, Self::Text)
    }

    /// Whether the tab renders a recipe (Upscale doesn't).
    pub const fn uses_recipe(self) -> bool {
        !matches!(self, Self::Upscale)
    }
}

/// The picture a tab starts from, with its tool settings.
#[derive(Debug, Clone)]
pub struct Start {
    pub path: PathBuf,
    pub handle: Handle,
    pub size: (u32, u32),
    /// How much may change, 0–1.
    pub strength: f32,
    /// Edit: more pictures the instruction can refer to.
    pub references: Vec<PathBuf>,
    /// Image: keep the picture's outlines (ControlNet).
    pub keep_outlines: bool,
    /// Image, used as a layout: what to follow (outlines, depth, pose, …).
    pub control_kind: ControlKind,
    /// Image: what the picture is for.
    pub use_as: UseAs,
    /// Inpaint: where to repaint.
    pub mask: Option<Mask>,
    /// Outpaint: pixels to add.
    pub extend: Extend,
    /// Video, speech-to-video: the voice the picture speaks.
    pub voice: Option<PathBuf>,
}

/// What the Image tab does with its picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UseAs {
    /// Change it.
    #[default]
    Start,
    /// Draw something new in its look (IP-Adapter).
    Look,
    /// Draw the person in it (PhotoMaker).
    Person,
    /// Draw something new that follows its layout (ControlNet).
    Layout,
}

/// One tab's state while another tab is shown.
#[derive(Debug)]
pub struct Workspace {
    recipe: Option<Recipe>,
    form: Form,
    seed_locked: bool,
    files: Vec<ResourceStatus>,
    original: Option<Handle>,
    notes: Vec<String>,
    shown: Option<PathBuf>,
    shown_line: Option<String>,
    start: Option<Start>,
    results: Results,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            recipe: None,
            form: Form::default(),
            seed_locked: true,
            files: Vec::new(),
            original: None,
            notes: Vec::new(),
            shown: None,
            shown_line: None,
            start: None,
            results: Results::default(),
        }
    }
}

/// Every tab's stored state; the active tab's slot holds a placeholder.
pub type Workspaces = [Workspace; Tab::ALL.len()];

impl App {
    /// Exchanges the window's state with `tab`'s stored one.
    fn swap_workspace(&mut self, tab: Tab) {
        let w = &mut self.workspaces[tab.index()];
        std::mem::swap(&mut self.recipe, &mut w.recipe);
        std::mem::swap(&mut self.form, &mut w.form);
        std::mem::swap(&mut self.seed_locked, &mut w.seed_locked);
        std::mem::swap(&mut self.files, &mut w.files);
        std::mem::swap(&mut self.original, &mut w.original);
        std::mem::swap(&mut self.notes, &mut w.notes);
        std::mem::swap(&mut self.shown, &mut w.shown);
        std::mem::swap(&mut self.shown_line, &mut w.shown_line);
        std::mem::swap(&mut self.start, &mut w.start);
        std::mem::swap(&mut self.results, &mut w.results);
    }

    /// Makes `tab` the shown one, without checking its files.
    fn enter(&mut self, tab: Tab) {
        if tab != self.tab {
            self.swap_workspace(self.tab);
            self.swap_workspace(tab);
            self.tab = tab;
        }
    }

    /// Shows `tab`.
    pub fn switch_tab(&mut self, tab: Tab) -> Task<Message> {
        if tab == self.tab {
            return Task::none();
        }
        self.enter(tab);
        self.refresh_files()
    }

    /// Runs `f` with `tab` shown (a render finishing in another tab), then
    /// shows the current tab again.
    pub fn in_tab<R>(&mut self, tab: Tab, f: impl FnOnce(&mut Self) -> R) -> R {
        let current = self.tab;
        self.enter(tab);
        let result = f(self);
        self.enter(current);
        result
    }

    /// Opens `path` in `tab` as its start picture. A tab without a recipe
    /// takes the picture's own, or the current one.
    pub fn send_to(&mut self, tab: Tab, path: &Path) -> Task<Message> {
        let carried = picasso_service::image_recipe(path).or_else(|| self.recipe.clone());
        let switched = self.switch_tab(tab);
        let recipe = (self.recipe.is_none() && tab.uses_recipe())
            .then_some(carried)
            .flatten()
            .map(|mut r| {
                r.input = None;
                r.hires.enabled = false;
                r
            });
        let set = recipe.map_or_else(Task::none, |r| self.set_recipe(r));
        let started = self.set_start(path);
        Task::batch([switched, set, started])
    }

    /// Makes `path` the start picture of the shown tab.
    pub fn set_start(&mut self, path: &Path) -> Task<Message> {
        let (width, height) = match image::image_dimensions(path) {
            Ok(size) => size,
            Err(e) => return self.say(format!("Can't open that picture: {e}")),
        };
        let strength = match self.tab {
            Tab::Outpaint => InputImage::EXTEND_STRENGTH,
            _ => InputImage::STRENGTH,
        };
        #[allow(clippy::cast_possible_truncation)] // 0–1
        let strength = strength as f32;
        self.start = Some(Start {
            path: path.to_path_buf(),
            handle: Handle::from_path(path),
            size: (width, height),
            strength,
            references: Vec::new(),
            keep_outlines: false,
            control_kind: ControlKind::default(),
            use_as: UseAs::Start,
            mask: (self.tab == Tab::Inpaint).then(|| Mask::new(width, height)),
            extend: Extend::default(),
            voice: None,
        });
        Task::none()
    }

    pub fn tab_bar(&self) -> Element<'_, Message> {
        let tabs = Tab::ALL.iter().map(|&tab| {
            let active = tab == self.tab;
            let busy = self.render_tab == Some(tab) && !active;
            let caption = if busy {
                format!("{} •", tab.label())
            } else {
                tab.label().to_owned()
            };
            button(text(caption).size(13))
                .padding([6, 12])
                .style(style::toggle(active))
                .on_press(Message::Tool(Tool::Tab(tab)))
                .into()
        });
        container(Row::with_children(tabs).spacing(6))
            .padding([6, 14])
            .width(Length::Fill)
            .style(style::panel)
            .into()
    }
}
