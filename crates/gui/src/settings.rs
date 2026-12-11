//! The Settings window: folders, GPU, tokens, MCP, and a search over them.
//! Saving restarts the service with the new settings.

use std::path::PathBuf;
use std::sync::Arc;

use iced::widget::{
    Column, button, checkbox, column, container, pick_list, row, scrollable, space, text,
    text_input,
};
use iced::{Element, Length, Task};
use picasso_service::{Gpu, Service, gpus};

use crate::app::{App, Modal};
use crate::message::{Folder, GpuOption, Message, SettingsPage, SettingsText};
use crate::style;
use crate::widgets::{self, action, ghost};
use crate::{Preferences, jobs};

/// The Settings window's state.
#[derive(Debug)]
pub struct SettingsDialog {
    pub preferences: Preferences,
    pub gpus: Vec<GpuOption>,
    pub error: Option<String>,
    pub page: SettingsPage,
    pub query: String,
}

impl App {
    pub fn open_settings(&mut self) -> Task<Message> {
        match self.store.load() {
            Ok(preferences) => {
                self.modal = Some(Modal::Settings(SettingsDialog {
                    preferences,
                    gpus: gpu_options(),
                    error: None,
                    page: SettingsPage::General,
                    query: String::new(),
                }));
                Task::none()
            }
            Err(e) => self.say(format!("Settings could not be read: {e:#}")),
        }
    }

    pub fn settings_edit(&mut self, message: Message) {
        let Some(Modal::Settings(dialog)) = &mut self.modal else {
            return;
        };
        let p = &mut dialog.preferences;
        match message {
            Message::SettingsText(SettingsText::Folder(Folder::Models), v) => {
                p.models_dir = v.into();
            }
            Message::SettingsText(SettingsText::Folder(Folder::Output), v) => {
                p.output_dir = v.into();
            }
            Message::SettingsText(SettingsText::CivitaiToken, v) => p.civitai_token = v,
            Message::SettingsText(SettingsText::HuggingfaceToken, v) => p.huggingface_token = v,
            Message::SettingsGpu(option) => p.gpu = option.gpu,
            Message::SettingsKeepFree(card, gib) => {
                if p.keep_free.len() <= card {
                    p.keep_free.resize(card + 1, picasso_service::KEEP_FREE_GIB);
                }
                p.keep_free[card] = gib;
            }
            Message::SettingsMcp(on) => p.mcp = on,
            Message::SettingsHistory(on) => p.history = on,
            Message::SettingsNodes(on) => p.nodes = on,
            Message::SettingsMp4(on) => p.mp4 = on,
            Message::SettingsPage(page) => {
                dialog.page = page;
                dialog.query.clear();
            }
            Message::SettingsSearch(query) => dialog.query = query,
            _ => {}
        }
    }

    pub fn browse_folder(&self, which: Folder) -> Task<Message> {
        let Some(Modal::Settings(dialog)) = &self.modal else {
            return Task::none();
        };
        let start = match which {
            Folder::Models => dialog.preferences.models_dir.clone(),
            Folder::Output => dialog.preferences.output_dir.clone(),
        };
        jobs::pick_folder(which, start)
    }

    pub fn folder_chosen(&mut self, which: Folder, path: Option<PathBuf>) {
        let (Some(Modal::Settings(dialog)), Some(path)) = (&mut self.modal, path) else {
            return;
        };
        match which {
            Folder::Models => dialog.preferences.models_dir = path,
            Folder::Output => dialog.preferences.output_dir = path,
        }
    }

    /// Saves, then starts over with a service built from the new settings.
    pub fn save_settings(&mut self) -> Task<Message> {
        let Some(Modal::Settings(dialog)) = &mut self.modal else {
            return Task::none();
        };
        if self.rendering.is_some() || self.downloads.is_some() {
            dialog.error = Some("Wait for the current render or download to finish.".to_owned());
            return Task::none();
        }
        let service = self
            .store
            .save(&dialog.preferences)
            .and_then(|settings| Ok(Service::new(settings)?));
        let service = match service {
            Ok(service) => Arc::new(service),
            Err(e) => {
                dialog.error = Some(format!("{e:#}"));
                return Task::none();
            }
        };
        self.show_history = dialog.preferences.history;
        self.show_nodes = dialog.preferences.nodes;
        self.modal = None;
        self.service = service.clone();
        self.catalog.clear();
        self.loaded = None;
        Task::batch([
            self.start_mcp(),
            jobs::saved_images(&service),
            jobs::catalog(service.clone()),
            jobs::history(service),
            self.refresh_files(),
            self.say("Settings saved."),
        ])
    }

    pub fn settings_dialog<'a>(&'a self, dialog: &'a SettingsDialog) -> Element<'a, Message> {
        let searching = !dialog.query.trim().is_empty();
        let (title, content) = if searching {
            ("Search", self.found(dialog))
        } else {
            (dialog.page.title(), self.page(dialog))
        };
        let mut footer = row![].spacing(8).align_y(iced::Center);
        if let Some(e) = &dialog.error {
            footer = footer.push(text(e).size(12).color(style::BAD));
        }
        footer = footer
            .push(space().width(Length::Fill))
            .push(action(text("Cancel"), Some(Message::CloseModal)))
            .push(widgets::primary("Save", Some(Message::SaveSettings)));
        let main = column![
            row![
                text(title).size(18),
                space().width(Length::Fill),
                ghost("✕", Message::CloseModal)
            ]
            .align_y(iced::Center),
            scrollable(content).height(Length::Fill),
            footer,
        ]
        .spacing(16)
        .padding(20)
        .width(Length::Fill);
        container(row![nav(dialog), main])
            .width(880)
            .height(580)
            .style(style::dialog)
            .into()
    }

    /// The settings of the page picked on the left.
    fn page<'a>(&'a self, dialog: &'a SettingsDialog) -> Element<'a, Message> {
        let rows = Setting::ALL
            .into_iter()
            .filter(|s| s.page() == dialog.page)
            .map(|s| self.setting(s, dialog));
        Column::with_children(rows).spacing(18).into()
    }

    /// Every setting the search words fit, under its page's name.
    fn found<'a>(&'a self, dialog: &'a SettingsDialog) -> Element<'a, Message> {
        let hits: Vec<Setting> = Setting::ALL
            .into_iter()
            .filter(|s| s.fits(&dialog.query))
            .collect();
        if hits.is_empty() {
            return widgets::dim("No setting fits those words.").into();
        }
        let mut col = Column::new().spacing(18);
        let mut page = None;
        for hit in hits {
            if page != Some(hit.page()) {
                page = Some(hit.page());
                col = col.push(text(hit.page().title()).size(11).color(style::DIM));
            }
            col = col.push(self.setting(hit, dialog));
        }
        col.into()
    }

    fn setting<'a>(&'a self, which: Setting, dialog: &'a SettingsDialog) -> Element<'a, Message> {
        let p = &dialog.preferences;
        match which {
            Setting::SaveIn => labelled("Save pictures in", folder(Folder::Output, &p.output_dir)),
            Setting::History => checkbox(p.history)
                .label("Show recent pictures under the image")
                .on_toggle(Message::SettingsHistory)
                .into(),
            Setting::Mp4 => explained(
                checkbox(p.mp4)
                    .label("Save videos as MP4")
                    .on_toggle(Message::SettingsMp4),
                format!(
                    "{}. Downloaded the first time a video is saved. Off: videos are saved as GIF.",
                    picasso_service::H264_CREDIT
                ),
            ),
            Setting::Nodes => explained(
                checkbox(p.nodes)
                    .label("Show the node editor")
                    .on_toggle(Message::SettingsNodes),
                "For building your own pipelines from stable-diffusion.cpp's building blocks. \
                 Adds a Nodes button at the top.",
            ),
            Setting::ModelsFolder => explained(
                labelled("Models folder", folder(Folder::Models, &p.models_dir)),
                "Checkpoints, LoRAs, embeddings, VAEs, text encoders and upscalers go in \
                 subfolders here. An existing ComfyUI models folder works as is.",
            ),
            Setting::CivitaiToken => explained(
                labelled(
                    "Civitai token",
                    token(
                        p,
                        &p.civitai_token,
                        SettingsText::CivitaiToken,
                        "CIVITAI_TOKEN",
                    ),
                ),
                "Some Civitai models need it: civitai.com → Account settings → API keys.",
            ),
            Setting::HuggingfaceToken => explained(
                labelled(
                    "Hugging Face token",
                    token(
                        p,
                        &p.huggingface_token,
                        SettingsText::HuggingfaceToken,
                        "HF_TOKEN",
                    ),
                ),
                "Some model parts need it: huggingface.co → Settings → Access Tokens.",
            ),
            Setting::Gpu => gpu(dialog),
            Setting::KeepFree => keep_free(p),
            Setting::Mcp => explained(
                checkbox(p.mcp)
                    .label("Let AI assistants use Picasso")
                    .on_toggle(Message::SettingsMcp),
                format!(
                    "Assistants such as Claude connect over MCP at http://{}/mcp while this window is open.",
                    self.mcp_address
                ),
            ),
            Setting::Version => explained(
                text(format!("Picasso {}", env!("CARGO_PKG_VERSION"))).size(14),
                "Makes pictures on your own graphics card with stable-diffusion.cpp.",
            ),
        }
    }
}

impl SettingsPage {
    const EVERYDAY: [Self; 3] = [Self::General, Self::Models, Self::Accounts];
    const ADVANCED: [Self; 3] = [Self::Performance, Self::Connections, Self::About];

    const fn title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Models => "Models",
            Self::Accounts => "Accounts",
            Self::Performance => "Performance",
            Self::Connections => "Connections",
            Self::About => "About",
        }
    }
}

/// One setting, wherever it shows: on its page or in search results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Setting {
    SaveIn,
    History,
    Mp4,
    Nodes,
    ModelsFolder,
    CivitaiToken,
    HuggingfaceToken,
    Gpu,
    KeepFree,
    Mcp,
    Version,
}

impl Setting {
    const ALL: [Self; 11] = [
        Self::SaveIn,
        Self::History,
        Self::Mp4,
        Self::Nodes,
        Self::ModelsFolder,
        Self::CivitaiToken,
        Self::HuggingfaceToken,
        Self::Gpu,
        Self::KeepFree,
        Self::Mcp,
        Self::Version,
    ];

    const fn page(self) -> SettingsPage {
        match self {
            Self::SaveIn | Self::History | Self::Mp4 | Self::Nodes => SettingsPage::General,
            Self::ModelsFolder => SettingsPage::Models,
            Self::CivitaiToken | Self::HuggingfaceToken => SettingsPage::Accounts,
            Self::Gpu | Self::KeepFree => SettingsPage::Performance,
            Self::Mcp => SettingsPage::Connections,
            Self::Version => SettingsPage::About,
        }
    }

    /// The words people may search for it by.
    const fn words(self) -> &'static str {
        match self {
            Self::SaveIn => "save pictures in output folder directory images where location",
            Self::History => "show recent pictures under the image history strip thumbnails",
            Self::Mp4 => "save videos as mp4 h264 gif clips movie openh264 cisco codec",
            Self::Nodes => "node editor nodes graph pipeline workflow dgl script advanced",
            Self::ModelsFolder => {
                "models folder directory comfyui checkpoints loras embeddings vae text encoders upscalers"
            }
            Self::CivitaiToken => "civitai token api key account login sign in password",
            Self::HuggingfaceToken => {
                "hugging face huggingface hf token api key access account login sign in password"
            }
            Self::Gpu => "graphics card gpu cuda video memory vram device performance speed",
            Self::KeepFree => {
                "keep free leave memory vram reserve limit guard other programs games desktop graphics card gpu"
            }
            Self::Mcp => "let ai assistants use picasso claude mcp connections agents",
            Self::Version => "about version picasso stable-diffusion.cpp",
        }
    }

    /// True when every search word is in its words or its page's name.
    fn fits(self, query: &str) -> bool {
        let page = self.page().title().to_lowercase();
        query.split_whitespace().all(|w| {
            let w = w.to_lowercase();
            self.words().contains(&w) || page.contains(&w)
        })
    }
}

/// The search box and the categories down the left side.
fn nav(dialog: &SettingsDialog) -> Element<'_, Message> {
    let searching = !dialog.query.trim().is_empty();
    let item = |page: SettingsPage| {
        button(text(page.title()).size(13))
            .width(Length::Fill)
            .padding([6, 10])
            .style(style::toggle(!searching && page == dialog.page))
            .on_press(Message::SettingsPage(page))
    };
    let heading = |t: &'static str| text(t).size(11).color(style::DIM);
    let search = text_input("Search settings…", &dialog.query)
        .on_input(Message::SettingsSearch)
        .padding([6, 8])
        .style(style::input(true));
    let mut col = Column::new().spacing(4).padding(14).width(190);
    col = col
        .push(search)
        .push(space().height(10))
        .push(heading("EVERYDAY"));
    for page in SettingsPage::EVERYDAY {
        col = col.push(item(page));
    }
    col = col.push(space().height(10)).push(heading("ADVANCED"));
    for page in SettingsPage::ADVANCED {
        col = col.push(item(page));
    }
    container(col)
        .height(Length::Fill)
        .style(style::panel)
        .into()
}

fn folder(which: Folder, path: &std::path::Path) -> Element<'_, Message> {
    row![
        text_input("", &path.to_string_lossy())
            .on_input(move |v| Message::SettingsText(SettingsText::Folder(which), v))
            .padding([6, 8])
            .style(style::input(true)),
        action(text("Browse…"), Some(Message::BrowseFolder(which))),
    ]
    .spacing(6)
    .into()
}

/// A token box, with a word when the environment's token wins over it.
fn token<'a>(
    p: &Preferences,
    value: &'a str,
    which: SettingsText,
    env: &'static str,
) -> Element<'a, Message> {
    let input = text_input("not set", value)
        .secure(true)
        .on_input(move |v| Message::SettingsText(which, v))
        .padding([6, 8])
        .style(style::input(true));
    let mut col = Column::new().spacing(2).push(input);
    if p.token_overrides.contains(&env) {
        col = col.push(widgets::dim(format!("{env} is set and is used instead.")).size(11));
    }
    col.into()
}

fn gpu(dialog: &SettingsDialog) -> Element<'_, Message> {
    let selected = dialog
        .gpus
        .iter()
        .find(|o| o.gpu == dialog.preferences.gpu)
        .cloned();
    explained(
        labelled(
            "Graphics card",
            pick_list(dialog.gpus.clone(), selected, Message::SettingsGpu).padding([6, 8]),
        ),
        format!("This build runs on {}.", picasso_service::BACKEND),
    )
}

/// Per card: how much memory it always leaves free, in steps of 1 GB.
fn keep_free(p: &Preferences) -> Element<'_, Message> {
    let mut rows = Column::new().spacing(6);
    for (i, card) in gpus().iter().enumerate() {
        let gib = p
            .keep_free
            .get(i)
            .copied()
            .unwrap_or(picasso_service::KEEP_FREE_GIB);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // whole GB of a card
        let most = (card.memory >> 30) as u32;
        let step = |to: u32| {
            button(text(if to < gib { "−" } else { "+" }).size(13))
                .padding([2, 10])
                .on_press_maybe(
                    (to != gib && to <= most).then_some(Message::SettingsKeepFree(i, to)),
                )
        };
        rows = rows.push(labelled(
            "",
            row![
                text(format!("Card {i}: {}", card.name)).width(Length::Fill),
                step(gib.saturating_sub(1)),
                text(format!("{gib} GB free"))
                    .width(80)
                    .align_x(iced::Center),
                step(gib + 1),
            ]
            .spacing(8)
            .align_y(iced::Center),
        ));
    }
    explained(
        column![text("Always leave free").color(style::DIM), rows].spacing(6),
        "Memory each card keeps for other programs (your desktop, a game, another AI app). \
         Models that don't fit in the rest run partly from RAM, more slowly.",
    )
}

fn labelled<'a>(
    caption: &'a str,
    content: impl Into<Element<'a, Message>>,
) -> Element<'a, Message> {
    row![
        text(caption).width(150).color(style::DIM),
        container(content).width(Length::Fill)
    ]
    .spacing(10)
    .align_y(iced::Center)
    .into()
}

/// A setting with a line of help under it.
fn explained<'a>(
    content: impl Into<Element<'a, Message>>,
    help: impl text::IntoFragment<'a>,
) -> Element<'a, Message> {
    column![content.into(), widgets::dim(help).size(12)]
        .spacing(6)
        .into()
}

/// The GPU choices this machine has.
fn gpu_options() -> Vec<GpuOption> {
    let cards = gpus();
    let mut options = vec![GpuOption {
        gpu: Gpu::Auto,
        label: "Automatic (the card with the most free memory)".to_owned(),
    }];
    for (i, card) in cards.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)] // display only
        let gib = card.memory as f64 / f64::from(1u32 << 30);
        options.push(GpuOption {
            gpu: Gpu::Card(i),
            label: format!("Card {i}: {} ({gib:.0} GB)", card.name),
        });
    }
    if cards.len() > 1 {
        options.push(GpuOption {
            gpu: Gpu::Both,
            label: "Every card (one image per card at a time)".to_owned(),
        });
        options.push(GpuOption {
            gpu: Gpu::Split,
            label: "Split one model over every card (very large models)".to_owned(),
        });
    }
    options
}

#[cfg(test)]
mod tests {
    use super::Setting;

    fn found(query: &str) -> Vec<Setting> {
        Setting::ALL.into_iter().filter(|s| s.fits(query)).collect()
    }

    #[test]
    fn search_finds_settings_by_their_words() {
        assert_eq!(
            found("token"),
            [Setting::CivitaiToken, Setting::HuggingfaceToken]
        );
        assert_eq!(found("HF Token"), [Setting::HuggingfaceToken]);
        assert_eq!(found("gpu"), [Setting::Gpu, Setting::KeepFree]);
        assert_eq!(found("vram free"), [Setting::KeepFree]);
        assert_eq!(found("folder"), [Setting::SaveIn, Setting::ModelsFolder]);
        assert!(found("banana").is_empty());
    }

    #[test]
    fn a_page_name_finds_its_settings() {
        assert_eq!(
            found("general"),
            [
                Setting::SaveIn,
                Setting::History,
                Setting::Mp4,
                Setting::Nodes
            ]
        );
        assert_eq!(found("accounts civitai"), [Setting::CivitaiToken]);
    }
}
