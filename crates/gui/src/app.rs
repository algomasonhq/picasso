//! Window state, message dispatch and layout.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use iced::event::{self, Event};
use iced::keyboard::{self, key};
use iced::widget::{column, container, row, space, text};
use iced::{Element, Length, Subscription, Task, task, window};
use picasso_service::domain::{ModelFamily, Recipe, ResourceKind, Sha256, Tuning, validate};
use picasso_service::{
    Availability, GenerateProgress, ModelInfo, ResourceStatus, ScanProgress, Service,
};

use crate::batch::{Made, Results};
use crate::browser::Browser;
use crate::editor::Form;
use crate::gallery::Gallery;
use crate::history::Shot;
use crate::import::LinkDialog;
use crate::message::{Message, PromptBox, Tool};
use crate::photo::PhotoMsg;
use crate::settings::SettingsDialog;
use crate::start_pane::UpscaleChoice;
use crate::widgets::{self, action, ghost};
use crate::workspace::{Start, Tab, Workspace, Workspaces};
use crate::{Launch, PreferencesStore, jobs, style};

/// A dialog over the window.
#[derive(Debug)]
pub enum Modal {
    Browser(Browser),
    ImportLink(LinkDialog),
    Settings(SettingsDialog),
    /// A prompt in the large editor.
    Prompt(PromptBox),
    Gallery(Gallery),
    /// The node editor (its state lives in `App::node_editor`).
    Nodes,
    /// A picture full screen.
    Photo(crate::photo::Photo),
}

/// The MCP server's state, for the status bar.
#[derive(Debug)]
pub enum Mcp {
    Off,
    Serving(task::Handle),
    Failed(String),
}

/// Bytes on disk per file name while downloading.
pub type Downloads = HashMap<String, (u64, Option<u64>)>;

#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)] // independent switches of the window
pub struct App {
    pub service: Arc<Service>,
    pub store: Arc<dyn PreferencesStore>,
    pub mcp_address: SocketAddr,
    pub mcp: Mcp,

    /// The recipe being edited; `None` until a checkpoint is chosen.
    pub recipe: Option<Recipe>,
    pub form: Form,
    pub seed_locked: bool,
    pub advanced: bool,
    /// Files the recipe needs, and whether they are on disk.
    pub files: Vec<ResourceStatus>,
    resolve_seq: u64,

    /// Local models.
    pub catalog: Vec<ModelInfo>,
    pub scanning: Option<ScanProgress>,

    /// The image an imported recipe came from.
    pub original: Option<iced::widget::image::Handle>,
    /// What the import couldn't reproduce or changed.
    pub notes: Vec<String>,

    pub shots: Vec<Shot>,
    /// The history thumbnail under the mouse (shows its delete button).
    pub shot_hover: Option<usize>,
    /// The image in the preview.
    pub shown: Option<PathBuf>,
    /// One line about the shown image (seed, time…).
    pub shown_line: Option<String>,

    pub rendering: Option<GenerateProgress>,
    /// The picture so far, while it renders.
    pub live: Option<iced::widget::image::Handle>,
    pub render_started: Option<std::time::Instant>,
    pub downloads: Option<Downloads>,
    /// Stops the running render or upscale; what it reports when stopped.
    pub render_job: Option<(iced::task::Handle, fn() -> Message)>,
    /// Stops the running downloads.
    pub download_job: Option<iced::task::Handle>,
    /// File names by download id.
    pub download_names: HashMap<usize, String>,
    pub importing: bool,
    pub loaded: Option<String>,

    pub modal: Option<Modal>,
    pub import_menu: bool,
    pub toast: Option<(u64, String)>,
    /// Whether this build's GPU backend sees a card.
    pub has_gpu: bool,

    /// The shown tab; the others' state waits in `workspaces`.
    pub tab: Tab,
    pub workspaces: Workspaces,
    /// The shown tab's start picture.
    pub start: Option<Start>,
    /// Mask brush radius on screen, and whether it erases.
    pub brush: f32,
    pub erase: bool,
    pub upscale: UpscaleChoice,
    /// The tab whose render or upscale is running.
    pub render_tab: Option<Tab>,
    /// Show the strip of recent images.
    pub show_history: bool,
    /// The header's Nodes button (a setting, off by default).
    pub show_nodes: bool,
    /// Results of a start picture show it beside them (a divider to drag).
    pub compare: bool,
    pub node_editor: crate::nodes::NodeEditor,
    /// Pictures per Generate, and the text of its box.
    pub batch_size: usize,
    pub batch_text: String,
    /// The shown tab's last Generate.
    pub results: Results,
}

impl App {
    pub fn boot(launch: Launch) -> (Self, Task<Message>) {
        let service = Arc::new(launch.service);
        let mut app = Self {
            service: service.clone(),
            store: launch.store,
            mcp_address: launch.mcp_address,
            mcp: Mcp::Off,
            recipe: None,
            form: Form::default(),
            seed_locked: true,
            advanced: false,
            files: Vec::new(),
            resolve_seq: 0,
            catalog: Vec::new(),
            scanning: None,
            original: None,
            notes: Vec::new(),
            shots: Vec::new(),
            shot_hover: None,
            shown: None,
            shown_line: None,
            batch_size: 1,
            batch_text: "1".to_owned(),
            results: Results::default(),
            rendering: None,
            live: None,
            render_started: None,
            downloads: None,
            render_job: None,
            download_job: None,
            download_names: HashMap::new(),
            importing: false,
            loaded: None,
            modal: None,
            import_menu: false,
            toast: None,
            has_gpu: !picasso_service::gpus().is_empty(),
            tab: Tab::Text,
            workspaces: std::array::from_fn(|_| Workspace::default()),
            start: None,
            brush: 30.0,
            erase: false,
            upscale: UpscaleChoice::default(),
            render_tab: None,
            show_history: true,
            show_nodes: false,
            compare: true,
            node_editor: crate::nodes::NodeEditor::default(),
        };
        if let Ok(p) = app.store.load() {
            app.show_history = p.history;
            app.show_nodes = p.nodes;
            app.batch_size = crate::batch::allowed(p.images);
            app.batch_text = app.batch_size.to_string();
        }
        let mcp = app.start_mcp();
        let tasks = Task::batch([
            jobs::catalog(service.clone()),
            jobs::history(service.clone()),
            jobs::saved_images(&service),
            mcp,
        ]);
        (app, tasks)
    }

    /// Serves MCP if the preferences say so.
    pub fn start_mcp(&mut self) -> Task<Message> {
        if let Mcp::Serving(handle) = &self.mcp {
            handle.abort();
        }
        self.mcp = Mcp::Off;
        let on = self.store.load().map_or(true, |p| p.mcp);
        if !on {
            return Task::none();
        }
        let (task, handle) = jobs::mcp(self.service.clone(), self.mcp_address);
        self.mcp = Mcp::Serving(handle);
        task
    }

    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Catalog(_)
            | Message::History(_)
            | Message::Thumbnail(..)
            | Message::Resolved(..)
            | Message::Scanning(_)
            | Message::ImageSaved(_)
            | Message::Original(_)
            | Message::McpStopped(_)
            | Message::ClearToast(_) => self.background(message),

            Message::Prompt(..)
            | Message::NumberChanged(..)
            | Message::RandomSeed
            | Message::ToggleSeedLock
            | Message::SizePicked(_)
            | Message::SamplerPicked(_)
            | Message::SchedulerPicked(_)
            | Message::RngPicked(_)
            | Message::ToggleAdvanced
            | Message::LoraWeight(..) => {
                self.edit(message);
                Task::none()
            }
            Message::ExpandPrompt(which) => self.expand_prompt(which),
            Message::FileDropped(path) if self.tab.uses_start() => self.set_start(&path),
            Message::Tool(tool) => self.tab_update(tool),
            Message::VaePicked(sha) => self.pick_vae(sha.as_ref()),
            Message::RemoveLora(i) => self.remove_lora(i),
            Message::RemoveEmbedding(i) => self.remove_embedding(i),
            Message::New => self.new_recipe(),

            Message::OpenBrowser(_)
            | Message::Replace(..)
            | Message::FindOnline(..)
            | Message::BrowserSearch(_)
            | Message::BrowserFamily(_)
            | Message::Carousel(..)
            | Message::Pick(_) => self.browser_update(message),
            Message::Finder(f) => self.finder_update(f),

            Message::ToggleImportMenu
            | Message::OpenImportLink
            | Message::ImportLinkChanged(_)
            | Message::ImportLink
            | Message::ImportPng
            | Message::PngChosen(_)
            | Message::FileDropped(_)
            | Message::Imported(..)
            | Message::DownloadMissing
            | Message::Download(_)
            | Message::Downloaded(_) => self.import_update(message),

            Message::Generate => self.generate(),
            Message::Progress(progress) => {
                if let Some(preview) = &progress.preview {
                    self.live = Some(crate::preview::live_handle(preview));
                }
                self.rendering = Some(progress);
                Task::none()
            }
            Message::Generated(result) => self.generated(result),
            Message::Cancel => self.cancel_render(),
            Message::CancelDownloads => self.cancel_downloads(),
            Message::ShowShot(i) => self.show_shot(i),

            Message::OpenSettings => self.open_settings(),
            Message::SettingsText(..)
            | Message::SettingsGpu(_)
            | Message::SettingsKeepFree(..)
            | Message::SettingsMcp(_)
            | Message::SettingsHistory(_)
            | Message::SettingsNodes(_)
            | Message::SettingsMp4(_)
            | Message::SettingsPage(_)
            | Message::SettingsSearch(_) => {
                self.settings_edit(message);
                Task::none()
            }
            Message::BrowseFolder(which) => self.browse_folder(which),
            Message::FolderChosen(which, path) => {
                self.folder_chosen(which, path);
                Task::none()
            }
            Message::SaveSettings => self.save_settings(),

            Message::Nodes(msg) => self.nodes_update(msg),
            Message::Photo(msg) => self.photo_update(msg),
            Message::OpenGallery
            | Message::GalleryLoaded(_)
            | Message::GalleryMore
            | Message::GalleryOpen(_)
            | Message::GalleryStep(_)
            | Message::GalleryHover(_)
            | Message::ShotHover(_)
            | Message::UseImage(_)
            | Message::OpenImage(_)
            | Message::RevealImage(_)
            | Message::DeleteImage(_)
            | Message::ImageDeleted(..) => self.gallery_update(message),
            Message::Arrow(_) | Message::DeleteKey | Message::Escape | Message::CloseModal => {
                self.window_key(&message)
            }
        }
    }

    /// Tabs, start pictures and their tools.
    fn tab_update(&mut self, tool: Tool) -> Task<Message> {
        match tool {
            Tool::WhenDone(on) => self.when_done(on),
            Tool::Tab(tab) => self.switch_tab(tab),
            Tool::SendTo(tab, path) => self.send_to(tab, &path),
            Tool::Compare(on) => {
                self.compare = on;
                Task::none()
            }
            Tool::BatchSize(_) | Tool::Zoom(_) | Tool::Grid => {
                self.batch_update(&tool);
                Task::none()
            }
            other => self.start_update(other),
        }
    }

    /// Shows `line` in the header for a few seconds.
    pub fn say(&mut self, line: impl Into<String>) -> Task<Message> {
        let id = self.toast.as_ref().map_or(0, |(id, _)| id + 1);
        self.toast = Some((id, line.into()));
        jobs::expire_toast(id)
    }

    /// Makes `recipe` the one being edited and checks its files.
    pub fn set_recipe(&mut self, recipe: Recipe) -> Task<Message> {
        self.form = Form::load(Some(&recipe));
        self.recipe = Some(recipe);
        self.refresh_files()
    }

    /// Checks the recipe's files again.
    pub fn refresh_files(&mut self) -> Task<Message> {
        let Some(recipe) = self.recipe.clone() else {
            self.files.clear();
            return Task::none();
        };
        self.resolve_seq += 1;
        jobs::resolve(self.service.clone(), recipe, self.resolve_seq)
    }

    fn resolved(&mut self, seq: u64, result: Result<Vec<ResourceStatus>, String>) -> Task<Message> {
        self.scanning = None;
        if seq != self.resolve_seq {
            return Task::none();
        }
        match result {
            Ok(files) => {
                self.files = files;
                Task::none()
            }
            Err(e) => self.say(format!("Files could not be checked: {e}")),
        }
    }

    /// The recipe's checkpoint family, if known.
    pub fn family(&self) -> Option<ModelFamily> {
        self.recipe
            .as_ref()
            .and_then(|r| r.checkpoint.as_ref())
            .and_then(|c| c.family)
    }

    /// Results of background work: lists, thumbnails, scans, saved images.
    fn background(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Catalog(Ok(models)) => {
                self.scanning = None;
                self.catalog = models;
                Task::none()
            }
            Message::Catalog(Err(e)) => self.say(format!("Models could not be listed: {e}")),
            Message::History(items) => self.history_loaded(items),
            Message::Thumbnail(path, handle) => {
                self.gallery_thumbnail(&path, handle.as_ref());
                self.thumbnail_loaded(&path, handle);
                Task::none()
            }
            Message::Resolved(seq, result) => self.resolved(seq, result),
            Message::Scanning(progress) => {
                self.scanning = Some(progress);
                Task::none()
            }
            Message::ImageSaved(path) => self.image_saved(path),
            Message::Original(path) => {
                self.original_loaded(path);
                Task::none()
            }
            Message::McpStopped(why) => {
                self.mcp = Mcp::Failed(why);
                Task::none()
            }
            Message::ClearToast(id) => {
                if self.toast.as_ref().is_some_and(|(shown, _)| *shown == id) {
                    self.toast = None;
                }
                Task::none()
            }

            _ => Task::none(),
        }
    }

    /// Escape, arrows, Delete and closing dialogs.
    fn window_key(&mut self, message: &Message) -> Task<Message> {
        match *message {
            Message::Arrow(step) => match &self.modal {
                Some(Modal::Photo(_)) => self.photo_update(PhotoMsg::Step(step)),
                Some(Modal::Gallery(g)) if g.open.is_some() => {
                    self.gallery_update(Message::GalleryStep(step))
                }
                None => {
                    self.step_zoom(step);
                    Task::none()
                }
                _ => Task::none(),
            },
            Message::DeleteKey => match &self.modal {
                Some(Modal::Gallery(g)) => match g.open.and_then(|i| g.shots.get(i)) {
                    Some(shot) => self.gallery_update(Message::DeleteImage(shot.path.clone())),
                    None => Task::none(),
                },
                _ => Task::none(),
            },
            Message::Escape | Message::CloseModal
                if matches!(self.modal, Some(Modal::Photo(_))) =>
            {
                self.photo_update(PhotoMsg::Close)
            }
            Message::Escape => {
                if let Some(Modal::Gallery(g)) = &mut self.modal
                    && g.open.is_some()
                {
                    g.open = None;
                } else if self.modal.is_none() && !self.import_menu {
                    self.unzoom();
                } else {
                    self.modal = None;
                    self.import_menu = false;
                }
                Task::none()
            }
            Message::CloseModal => {
                self.modal = None;
                self.import_menu = false;
                Task::none()
            }
            _ => Task::none(),
        }
    }

    /// The checkpoint's usual settings, when its Civitai examples say.
    pub fn tuning(&self) -> Option<&Tuning> {
        let sha = self.recipe.as_ref()?.checkpoint.as_ref()?.sha256.as_ref()?;
        self.model(sha)?.tuning.as_ref()
    }

    /// A local model by hash.
    pub fn model(&self, sha: &Sha256) -> Option<&ModelInfo> {
        self.catalog.iter().find(|m| &m.sha256 == sha)
    }

    /// The status of a file the recipe references.
    pub fn status(
        &self,
        kind: ResourceKind,
        name: &str,
        sha: Option<&Sha256>,
    ) -> Option<&ResourceStatus> {
        self.files.iter().find(|f| {
            f.kind == kind
                && match (sha, &f.sha256) {
                    (Some(a), Some(b)) => a == b,
                    _ => f.name == name,
                }
        })
    }

    /// Files that are not on disk.
    pub fn missing(&self) -> impl Iterator<Item = &ResourceStatus> {
        self.files
            .iter()
            .filter(|f| !matches!(f.availability, Availability::Local(_)))
    }

    /// Why Generate can't run now, if it can't.
    pub fn blocked(&self) -> Option<&'static str> {
        let recipe = self.recipe.as_ref()?;
        if recipe.checkpoint.is_none() {
            Some("Choose a checkpoint first")
        } else if let Some(why) = self.start_blocked() {
            Some(why)
        } else if recipe.prompt.positive.trim().is_empty() {
            Some("Write a prompt first")
        } else if !self.has_gpu {
            Some("No GPU found: check the graphics driver")
        } else if self.downloads.is_some() {
            Some("Downloading…")
        } else if self.missing().next().is_some() {
            Some("Download missing files first")
        } else if self.rendering.is_some() {
            Some("Rendering…")
        } else {
            None
        }
    }

    fn generate(&mut self) -> Task<Message> {
        if self.blocked().is_some() || self.recipe.is_none() {
            return Task::none();
        }
        let count = if self.tab.uses_recipe() {
            self.batch_size
        } else {
            1
        };
        // A batch is for picking among different pictures: every seed is new.
        if !self.seed_locked || count > 1 {
            self.new_seed();
        }
        let Some(recipe) = self.recipe.clone() else {
            return Task::none();
        };
        let recipe = match self.with_start(recipe) {
            Ok(recipe) => recipe,
            Err(e) => return self.say(format!("The mask could not be saved: {e}")),
        };
        let recipe = match validate(recipe) {
            Ok(checked) => checked.recipe,
            Err(e) => return self.say(e.to_string()),
        };
        self.results = Results::start(count);
        self.begin_render();
        let job = jobs::generate(self.service.clone(), recipe, count);
        self.cancellable_render(job, || Message::Generated(Err("cancelled".to_owned())))
    }

    /// Runs a render or upscale that Cancel can stop.
    pub fn cancellable_render(
        &mut self,
        job: Task<Message>,
        stopped: fn() -> Message,
    ) -> Task<Message> {
        let (job, handle) = job.abortable();
        self.render_job = Some((handle, stopped));
        job
    }

    /// Stops the render at once: dropping it cancels the image, even one
    /// whose model is still loading, and the rest of a batch.
    fn cancel_render(&mut self) -> Task<Message> {
        let Some((handle, stopped)) = self.render_job.take() else {
            return Task::none();
        };
        handle.abort();
        if self.rendering.is_none() && self.render_started.is_none() {
            return Task::none(); // it had already finished
        }
        self.update(stopped())
    }

    /// Stops the downloads; the files resume where they left off next time.
    fn cancel_downloads(&mut self) -> Task<Message> {
        let Some(handle) = self.download_job.take() else {
            return Task::none();
        };
        handle.abort();
        if self.downloads.is_none() {
            return Task::none();
        }
        self.downloaded(Err("cancelled".to_owned()))
    }

    /// Marks a render or upscale as running in the shown tab.
    pub fn begin_render(&mut self) {
        self.begin_next();
        self.render_tab = Some(self.tab);
    }

    /// The next picture of a run starts.
    fn begin_next(&mut self) {
        self.rendering = Some(GenerateProgress::stage("starting"));
        self.live = None;
        self.render_started = Some(std::time::Instant::now());
    }

    /// A render finished: its tab shows it, whichever tab is shown now.
    fn generated(
        &mut self,
        result: Result<Box<picasso_service::GenerateReport>, String>,
    ) -> Task<Message> {
        let tab = self.render_tab.unwrap_or(self.tab);
        let task = self.in_tab(tab, |app| app.generated_here(result));
        if self.rendering.is_none() {
            self.render_tab = None;
        }
        task
    }

    fn generated_here(
        &mut self,
        result: Result<Box<picasso_service::GenerateReport>, String>,
    ) -> Task<Message> {
        self.rendering = None;
        self.live = None;
        let seconds = self
            .render_started
            .take()
            .map_or(0.0, |t| t.elapsed().as_secs_f32());
        match result {
            Ok(report) => {
                self.loaded = self
                    .recipe
                    .as_ref()
                    .and_then(|r| r.checkpoint.as_ref())
                    .map(|c| c.name.clone());
                let r = &report.recipe;
                let line = format!(
                    "Seed {} · {} steps · {} · {seconds:.1}s",
                    report.seed,
                    r.sampling.steps,
                    picasso_service::domain::sampler_label(r.sampling.sampler),
                );
                let files = self.forget_loras(&report.left_out);
                let saved = self.image_saved(report.path.clone());
                self.made(Made {
                    path: report.path,
                    seed: report.seed,
                    line,
                });
                let notes = report.notes.join("; ");
                if notes.is_empty() {
                    Task::batch([files, saved])
                } else {
                    Task::batch([files, saved, self.say(notes)])
                }
            }
            Err(e) => {
                self.results.stop();
                if let Some(last) = self.results.made.last().filter(|_| !self.results.grid) {
                    self.shown = Some(last.path.clone());
                    self.shown_line = Some(last.line.clone());
                }
                if e.contains("cancel") {
                    self.say("Cancelled")
                } else {
                    self.say(format!("Rendering failed: {e}"))
                }
            }
        }
    }

    /// A picture of the run is done: it joins the results, and the next
    /// one starts if more were asked for.
    fn made(&mut self, made: Made) {
        let results = &mut self.results;
        // Don't take the big view from a picture the user is looking at.
        if results.grid || results.made.is_empty() || !results.is_batch() {
            self.shown = Some(made.path.clone());
            self.shown_line = Some(made.line.clone());
        }
        results.made.push(made);
        if results.remaining() > 0 {
            self.begin_next();
        }
    }

    /// Takes LoRAs the render left out (they fit nothing in the model) off
    /// the recipe, so it shows what was rendered.
    fn forget_loras(&mut self, left_out: &[picasso_service::domain::ModelRef]) -> Task<Message> {
        let Some(recipe) = self.recipe.as_mut().filter(|_| !left_out.is_empty()) else {
            return Task::none();
        };
        recipe.loras.retain(|l| {
            !left_out
                .iter()
                .any(|m| m.name == l.model.name && m.sha256 == l.model.sha256)
        });
        self.refresh_files()
    }

    pub fn subscription(app: &Self) -> Subscription<Message> {
        Subscription::batch([event::listen_with(on_event), crate::photo::ticks(app)])
    }

    pub fn view(&self) -> Element<'_, Message> {
        let left = if self.tab.uses_recipe() {
            self.recipe_panel()
        } else {
            self.upscale_panel()
        };
        let right: Element<'_, Message> = if self.tab.uses_start() {
            row![self.input_pane(), self.preview()].into()
        } else {
            self.preview()
        };
        let body = row![
            container(left)
                .width(480)
                .height(Length::Fill)
                .style(style::panel),
            right,
        ]
        .height(Length::Fill);
        let mut page = column![self.header(), self.tab_bar(), body];
        if self.show_history {
            page = page.push(self.history_strip());
        }
        let page = page.push(self.footer());
        let page: Element<'_, Message> = if self.import_menu {
            crate::import::with_menu(page.into())
        } else {
            page.into()
        };
        match &self.modal {
            None => page,
            Some(Modal::Browser(b)) => widgets::modal(page, self.browser(b), Message::CloseModal),
            Some(Modal::ImportLink(d)) => widgets::modal(
                page,
                crate::import::link_dialog(d, self.importing),
                Message::CloseModal,
            ),
            Some(Modal::Settings(s)) => {
                widgets::modal(page, self.settings_dialog(s), Message::CloseModal)
            }
            Some(Modal::Prompt(which)) => {
                widgets::modal(page, self.prompt_dialog(*which), Message::CloseModal)
            }
            Some(Modal::Gallery(g)) => {
                widgets::modal(page, crate::gallery::view(g), Message::CloseModal)
            }
            Some(Modal::Nodes) => widgets::modal(page, self.nodes_view(), Message::CloseModal),
            Some(Modal::Photo(p)) => crate::photo::view(p),
        }
    }

    fn header(&self) -> Element<'_, Message> {
        let toast = self.toast.as_ref().map_or("", |(_, line)| line.as_str());
        container(
            row![
                text("Picasso").size(15).font(iced::Font {
                    weight: iced::font::Weight::Bold,
                    ..iced::Font::DEFAULT
                }),
                space().width(8),
                action(text("New"), Some(Message::New)),
                action(text("Import ▾"), Some(Message::ToggleImportMenu)),
                action(text("Gallery"), Some(Message::OpenGallery)),
                if self.show_nodes {
                    Element::from(action(
                        text("Nodes"),
                        Some(Message::Nodes(crate::nodes::NodeMsg::Open)),
                    ))
                } else {
                    space().width(0).into()
                },
                widgets::dim(toast),
                space().width(Length::Fill),
                ghost("Settings", Message::OpenSettings),
            ]
            .spacing(8)
            .align_y(iced::Center),
        )
        .padding([10, 14])
        .width(Length::Fill)
        .style(style::panel)
        .into()
    }
}

/// Window-wide keys and dropped files.
fn on_event(event: Event, status: event::Status, _: window::Id) -> Option<Message> {
    match event {
        Event::Keyboard(keyboard::Event::KeyPressed {
            key: keyboard::Key::Named(key::Named::Enter),
            modifiers,
            ..
        }) if modifiers.control() => Some(Message::Generate),
        Event::Keyboard(keyboard::Event::KeyPressed {
            key: keyboard::Key::Named(key::Named::Escape),
            ..
        }) => Some(Message::Escape),
        Event::Keyboard(keyboard::Event::KeyPressed {
            key: keyboard::Key::Named(named),
            ..
        }) if status == event::Status::Ignored => match named {
            key::Named::ArrowLeft => Some(Message::Arrow(-1)),
            key::Named::ArrowRight => Some(Message::Arrow(1)),
            key::Named::Delete => Some(Message::DeleteKey),
            _ => None,
        },
        // The photo viewer's zoom keys, when nothing else took them.
        Event::Keyboard(keyboard::Event::KeyPressed {
            key: keyboard::Key::Character(c),
            ..
        }) if status == event::Status::Ignored => {
            crate::viewer::ZoomTo::from_key(c.as_str()).map(|to| Message::Photo(PhotoMsg::Zoom(to)))
        }
        Event::Window(window::Event::FileDropped(path)) => Some(Message::FileDropped(path)),
        _ => None,
    }
}
