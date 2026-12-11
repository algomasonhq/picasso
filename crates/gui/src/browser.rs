//! The near-fullscreen model browser: cards with example images; one click
//! uses a checkpoint, or adds / removes an add-on, and closes.

use iced::widget::{
    Column, Row, button, column, container, grid, image, pick_list, row, scrollable, space, stack,
    text, text_input,
};
use iced::{Element, Length, Task};
use picasso_service::domain::{ModelFamily, ResourceKind, Sha256, validate};
use picasso_service::{ModelInfo, search_words};

use crate::app::{App, Modal};
use crate::finder::{Finder, Online};
use crate::message::Message;
use crate::recipe_panel::{LORA_WEIGHT, starter};
use crate::style;
use crate::widgets::{self, ghost};
use crate::workspace::Tab;

/// What the browser shows.
#[derive(Debug)]
pub struct Browser {
    pub kind: ResourceKind,
    pub query: String,
    /// Checkpoints only: one family, or all.
    pub family: Option<ModelFamily>,
    /// The add-on (index in the recipe) a pick replaces; `None` = a pick adds
    /// or removes.
    pub replacing: Option<usize>,
    /// Searching Civitai and Hugging Face instead of the disk.
    pub online: Option<Online>,
}

impl Browser {
    pub fn new(kind: ResourceKind) -> Self {
        Self {
            kind,
            query: String::new(),
            family: None,
            replacing: None,
            online: None,
        }
    }

    /// A browser whose pick replaces the add-on at `index`.
    pub fn replacing(kind: ResourceKind, index: usize) -> Self {
        Self {
            replacing: Some(index),
            ..Self::new(kind)
        }
    }
}

impl App {
    /// Messages of the model browser.
    pub fn browser_update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::OpenBrowser(kind) => {
                self.modal = Some(Modal::Browser(Browser::new(kind)));
                Task::none()
            }
            Message::Replace(kind, index) => {
                let mut b = Browser::replacing(kind, index);
                b.query = self
                    .add_on_name(kind, index)
                    .map(search_words)
                    .unwrap_or_default();
                self.open_browser(b)
            }
            Message::FindOnline(kind, name) => {
                let mut b = Browser::new(kind);
                b.query = search_words(&name);
                b.online = Some(Online::default());
                self.modal = Some(Modal::Browser(b));
                self.finder_update(Finder::Search)
            }
            Message::BrowserSearch(query) => {
                if let Some(Modal::Browser(b)) = &mut self.modal {
                    b.query = query;
                }
                Task::none()
            }
            Message::BrowserFamily(family) => {
                if let Some(Modal::Browser(b)) = &mut self.modal {
                    b.family = family;
                    if b.online.is_some() {
                        return self.finder_update(Finder::Search);
                    }
                }
                Task::none()
            }
            Message::Carousel(sha, step) => self.turn_cover(sha, step),
            Message::Pick(sha) => self.pick(&sha),
            _ => Task::none(),
        }
    }

    /// Opens `b`; online at once when nothing on disk matches its search.
    fn open_browser(&mut self, mut b: Browser) -> Task<Message> {
        let none_here = !b.query.is_empty() && self.listed(&b).next().is_none();
        if none_here {
            b.online = Some(Online::default());
        }
        self.modal = Some(Modal::Browser(b));
        if none_here {
            return self.finder_update(Finder::Search);
        }
        Task::none()
    }

    /// The name of the recipe's add-on at `index`.
    fn add_on_name(&self, kind: ResourceKind, index: usize) -> Option<&str> {
        let recipe = self.recipe.as_ref()?;
        match kind {
            ResourceKind::Lora => recipe.loras.get(index).map(|l| l.model.name.as_str()),
            ResourceKind::Embedding => recipe.embeddings.get(index).map(|e| e.name.as_str()),
            _ => None,
        }
    }

    /// Shows a model's next (`step` 1) or previous (-1) example image. The
    /// one left showing becomes the model's picture everywhere, for good.
    fn turn_cover(&mut self, sha: Sha256, step: isize) -> Task<Message> {
        let Some(model) = self.catalog.iter_mut().find(|m| m.sha256 == sha) else {
            return Task::none();
        };
        let count = model.previews.len();
        if count < 2 {
            return Task::none();
        }
        // `count` added first so a step back from 0 wraps to the last.
        let next = (model.cover % count + count).wrapping_add_signed(step) % count;
        model.cover = next;
        let preview = model.previews[next].clone();
        crate::jobs::set_cover(self.service.clone(), sha, preview)
    }

    /// Uses, adds or removes the model `sha`, then closes the browser.
    pub fn pick(&mut self, sha: &Sha256) -> Task<Message> {
        let replacing = match self.modal.take() {
            Some(Modal::Browser(b)) => b.replacing,
            _ => None,
        };
        let Some(model) = self.model(sha).cloned() else {
            return Task::none();
        };
        if let Some(index) = replacing {
            return self.replace(index, &model);
        }
        match model.kind {
            ResourceKind::Checkpoint => self.use_checkpoint(&model),
            ResourceKind::Lora => self.toggle_lora(&model),
            ResourceKind::Embedding => self.toggle_embedding(&model),
            ResourceKind::Vae
            | ResourceKind::TextEncoder
            | ResourceKind::Upscaler
            | ResourceKind::ControlNet
            | ResourceKind::IpAdapter
            | ResourceKind::PhotoMaker => Task::none(),
        }
    }

    /// Puts `model` in place of the add-on at `index` (one that can't be found).
    fn replace(&mut self, index: usize, model: &ModelInfo) -> Task<Message> {
        let Some(recipe) = self.recipe.as_mut() else {
            return Task::none();
        };
        let old = match model.kind {
            ResourceKind::Lora if index < recipe.loras.len() => {
                let old = recipe.loras[index].model.name.clone();
                recipe.replace_lora_at(index, model.to_ref(), &model.trained_words);
                old
            }
            ResourceKind::Embedding if index < recipe.embeddings.len() => {
                let old = recipe.embeddings[index].name.clone();
                recipe.replace_embedding_at(index, model.to_ref());
                old
            }
            _ => return Task::none(),
        };
        self.form.sync_prompts(recipe);
        let line = format!("Replaced {old} with {}.", model.name);
        Task::batch([self.refresh_files(), self.say(line)])
    }

    fn use_checkpoint(&mut self, model: &ModelInfo) -> Task<Message> {
        let Some(mut recipe) = self.recipe.clone() else {
            let recipe = starter(
                model.to_ref(),
                &self.form.prompt_text(),
                model.tuning.as_ref(),
            );
            let resolve = self.set_recipe(recipe);
            return Task::batch([resolve, self.say(format!("Using {}.", model.name))]);
        };
        recipe.set_checkpoint(model.to_ref());
        if let Some(t) = &model.tuning {
            recipe.apply_tuning(t, false);
        }
        let checked = match validate(recipe) {
            Ok(checked) => checked,
            Err(e) => return self.say(e.to_string()),
        };
        let dropped: Vec<String> = checked
            .warnings
            .iter()
            .filter_map(|w| match w {
                picasso_service::domain::Warning::ResourceDropped { name, .. } => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        let usual = if model.tuning.is_some() {
            " with its usual settings"
        } else {
            ""
        };
        let line = if dropped.is_empty() {
            format!("Switched to {}{usual}.", model.name)
        } else {
            format!(
                "Switched to {}{usual}. Removed {} (made for another model family).",
                model.name,
                dropped.join(", ")
            )
        };
        self.form.sync_prompts(&checked.recipe);
        self.form.reset_numbers();
        self.recipe = Some(checked.recipe);
        Task::batch([self.refresh_files(), self.say(line)])
    }

    fn toggle_lora(&mut self, model: &ModelInfo) -> Task<Message> {
        let Some(recipe) = self.recipe.as_mut() else {
            return self.say("Choose a checkpoint first.");
        };
        let line = if let Some(i) = recipe
            .loras
            .iter()
            .position(|l| l.model.sha256.as_ref() == Some(&model.sha256))
        {
            recipe.remove_lora_at(i);
            format!("Removed {}.", model.name)
        } else {
            recipe.set_lora(model.to_ref(), LORA_WEIGHT, &model.trained_words);
            let added = &recipe.loras.last().map(|l| l.triggers_added.join(", "));
            match added.as_deref() {
                Some(words) if !words.is_empty() => {
                    format!(
                        "Added {} — trigger words added to the prompt: {words}",
                        model.name
                    )
                }
                _ => format!("Added {}.", model.name),
            }
        };
        self.form.sync_prompts(recipe);
        Task::batch([self.refresh_files(), self.say(line)])
    }

    fn toggle_embedding(&mut self, model: &ModelInfo) -> Task<Message> {
        let Some(recipe) = self.recipe.as_mut() else {
            return self.say("Choose a checkpoint first.");
        };
        let line = if let Some(i) = recipe
            .embeddings
            .iter()
            .position(|e| e.sha256.as_ref() == Some(&model.sha256))
        {
            recipe.embeddings.remove(i);
            format!("Removed {}.", model.name)
        } else {
            recipe.add_embedding(model.to_ref());
            let word = model
                .trained_words
                .first()
                .cloned()
                .unwrap_or_else(|| file_stem(model));
            format!(
                "Added {} — write \"{word}\" in a prompt to use it.",
                model.name
            )
        };
        Task::batch([self.refresh_files(), self.say(line)])
    }

    fn in_recipe(&self, model: &ModelInfo) -> bool {
        let Some(recipe) = &self.recipe else {
            return false;
        };
        let same = |sha: Option<&Sha256>| sha == Some(&model.sha256);
        match model.kind {
            ResourceKind::Checkpoint => {
                same(recipe.checkpoint.as_ref().and_then(|c| c.sha256.as_ref()))
            }
            ResourceKind::Lora => recipe.loras.iter().any(|l| same(l.model.sha256.as_ref())),
            ResourceKind::Embedding => recipe.embeddings.iter().any(|e| same(e.sha256.as_ref())),
            ResourceKind::Vae => same(recipe.vae.as_ref().and_then(|v| v.sha256.as_ref())),
            ResourceKind::TextEncoder
            | ResourceKind::Upscaler
            | ResourceKind::ControlNet
            | ResourceKind::IpAdapter
            | ResourceKind::PhotoMaker => false,
        }
    }

    /// The models the browser lists: its kind, matching the search; add-ons
    /// only when they fit the checkpoint.
    fn listed<'a>(&'a self, b: &'a Browser) -> impl Iterator<Item = &'a ModelInfo> {
        let query = b.query.trim().to_lowercase();
        let fits = self.family();
        self.catalog.iter().filter(move |m| {
            let family_ok = if b.kind == ResourceKind::Checkpoint {
                fits_tab(self.tab, m.family) && (b.family.is_none() || m.family == b.family)
            } else {
                fits.is_none() || m.family.is_none() || m.family == fits
            };
            m.kind == b.kind
                && family_ok
                && (query.is_empty()
                    || m.name.to_lowercase().contains(&query)
                    || file_stem(m).to_lowercase().contains(&query))
        })
    }

    pub fn browser<'a>(&'a self, b: &'a Browser) -> Element<'a, Message> {
        let body = match &b.online {
            Some(online) => self.finder(b, online),
            None => self.on_disk(b),
        };
        container(column![self.browser_header(b), body])
            .width(Length::FillPortion(94))
            .height(Length::FillPortion(92))
            .max_width(1600)
            .style(style::dialog)
            .into()
    }

    fn on_disk<'a>(&'a self, b: &'a Browser) -> Element<'a, Message> {
        let cards: Vec<Element<'a, Message>> = self.listed(b).map(|m| self.card(b, m)).collect();
        if cards.is_empty() {
            let line = if self.catalog.is_empty() && self.scanning.is_some() {
                "Looking through your models folder…"
            } else if b.query.is_empty() {
                "Nothing here yet. Click \"Find online\" to search Civitai and Hugging Face."
            } else {
                "Nothing matches your search. \"Find online\" looks on Civitai and Hugging Face."
            };
            container(widgets::dim(line)).padding(30).into()
        } else {
            scrollable(
                container(
                    grid(cards)
                        .fluid(260)
                        .spacing(16)
                        .height(grid::aspect_ratio(230, 430)),
                )
                .padding(18),
            )
            .height(Length::Fill)
            .into()
        }
    }

    fn browser_header<'a>(&'a self, b: &'a Browser) -> Element<'a, Message> {
        let title = match (b.kind, b.replacing) {
            (ResourceKind::Lora | ResourceKind::Embedding, Some(_)) => "Pick a replacement",
            (ResourceKind::Checkpoint, _) => "Checkpoints",
            (ResourceKind::Lora, _) => "LoRAs",
            (ResourceKind::Embedding, _) => "Embeddings",
            (ResourceKind::Vae, _) => "VAEs",
            (ResourceKind::TextEncoder, _) => "Text encoders",
            (ResourceKind::Upscaler, _) => "Upscalers",
            (ResourceKind::ControlNet, _) => "ControlNets",
            (ResourceKind::IpAdapter, _) => "IP-Adapters",
            (ResourceKind::PhotoMaker, _) => "PhotoMaker",
        };
        let online = b.online.is_some();
        let place = |on: bool, label: &'static str| {
            button(text(label).size(12))
                .padding([4, 12])
                .style(style::toggle(online == on))
                .on_press(Message::Finder(Finder::Online(on)))
        };
        let mut search = text_input(
            if online {
                "Search Civitai and Hugging Face, then Enter…"
            } else {
                "Search…"
            },
            &b.query,
        )
        .on_input(Message::BrowserSearch)
        .width(320)
        .padding([6, 8])
        .style(style::input(true));
        if online {
            search = search.on_submit(Message::Finder(Finder::Search));
        }
        let mut header = Row::new()
            .spacing(12)
            .align_y(iced::Center)
            .push(text(title).size(16))
            .push(row![place(false, "On disk"), place(true, "Find online")].spacing(4))
            .push(search);
        if online && b.kind == ResourceKind::Checkpoint {
            let families: Vec<FamilyChoice> = std::iter::once(FamilyChoice(None))
                .chain(ModelFamily::ALL.iter().map(|f| FamilyChoice(Some(*f))))
                .collect();
            header = header.push(
                pick_list(families, Some(FamilyChoice(b.family)), |c| {
                    Message::BrowserFamily(c.0)
                })
                .text_size(12)
                .padding([4, 8]),
            );
        } else if b.kind == ResourceKind::Checkpoint {
            let chip = |label: &'static str, family: Option<ModelFamily>| {
                button(text(label).size(12))
                    .padding([4, 12])
                    .style(style::toggle(b.family == family))
                    .on_press(Message::BrowserFamily(family))
            };
            let mut chips = row![chip("All", None)].spacing(6);
            // Only the families the user has checkpoints of.
            let have = |f: ModelFamily| {
                self.catalog
                    .iter()
                    .any(|m| m.kind == ResourceKind::Checkpoint && m.family == Some(f))
            };
            for family in ModelFamily::ALL.iter().filter(|f| have(**f)) {
                chips = chips.push(chip(family.label(), Some(*family)));
            }
            header = header
                .push(chips)
                .push(widgets::dim("Picking one replaces the current checkpoint."));
        } else if let Some(family) = self.family() {
            header = header.push(widgets::dim(format!(
                "Showing only those made for {}.",
                family.label()
            )));
        }
        container(
            header
                .push(space().width(Length::Fill))
                .push(ghost("✕", Message::CloseModal)),
        )
        .padding([14, 18])
        .into()
    }

    fn card<'a>(&'a self, b: &'a Browser, m: &'a ModelInfo) -> Element<'a, Message> {
        let in_use = self.in_recipe(m);
        let page = m.cover;
        let picture: Element<'a, Message> = match m.cover_preview() {
            Some(path) => {
                widgets::cover(image::Handle::from_path(path), Length::Fill, Length::Fill)
            }
            None => container(widgets::dim("no example image"))
                .center(Length::Fill)
                .style(style::frame)
                .into(),
        };
        let family = m.family.map_or("?", ModelFamily::label);
        let mut overlay = Column::new()
            .push(row![
                container(text(family).size(11))
                    .padding([2, 8])
                    .style(style::badge),
                space().width(Length::Fill),
                container(text("✓ on disk").size(11).color(style::OK))
                    .padding([2, 8])
                    .style(style::badge),
            ])
            .push(space().height(Length::Fill))
            .padding(8)
            .height(Length::Fill);
        if m.previews.len() > 1 {
            let nav = |label: &'static str, step: isize| {
                button(text(label).size(18))
                    .padding([6, 10])
                    .style(style::secondary)
                    .on_press(Message::Carousel(m.sha256.clone(), step))
            };
            overlay = overlay.push(
                row![
                    nav("‹", -1),
                    space().width(Length::Fill),
                    widgets::dim(format!("{}/{}", page + 1, m.previews.len())),
                    space().width(Length::Fill),
                    nav("›", 1),
                ]
                .align_y(iced::Center),
            );
        }
        // Replacing with an add-on already in the recipe would list it twice.
        let pick = (!(in_use && b.replacing.is_some())).then(|| Message::Pick(m.sha256.clone()));
        let cta = match (m.kind, in_use) {
            (ResourceKind::Checkpoint, true) => "✓ Current checkpoint",
            (_, false) if b.replacing.is_some() => "Use as the replacement",
            (_, true) if b.replacing.is_some() => "✓ Already in the recipe",
            (ResourceKind::Checkpoint, false) => "Use this checkpoint",
            (_, true) => "✓ Added — click to remove",
            (ResourceKind::Lora, false) => "Add LoRA",
            (_, false) => "Add embedding",
        };
        let mut details = Column::new()
            .spacing(4)
            .push(text(&m.name).size(14))
            .push(widgets::dim(format!(
                "{} · {}",
                m.base_model.as_deref().unwrap_or(family),
                widgets::bytes(m.size_bytes)
            )));
        if !m.trained_words.is_empty() {
            details = details
                .push(widgets::dim(format!("Trigger: {}", m.trained_words.join(", "))).size(11));
        }
        details =
            details
                .push(space().height(Length::Fill))
                .push(
                    text(cta)
                        .size(12)
                        .color(if in_use { style::OK } else { style::ACCENT }),
                );
        let body = button(details.height(Length::Fill))
            .width(Length::Fill)
            .height(110)
            .padding([10, 12])
            .style(style::bare)
            .on_press_maybe(pick.clone());
        let picture = button(picture)
            .padding(0)
            .style(style::bare)
            .on_press_maybe(pick);
        container(column![stack![picture, overlay].height(Length::Fill), body])
            .style(style::card(in_use))
            .clip(true)
            .into()
    }
}

/// A family to search for, or any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FamilyChoice(Option<ModelFamily>);

impl std::fmt::Display for FamilyChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.map_or("Any family", ModelFamily::label))
    }
}

fn file_stem(m: &ModelInfo) -> String {
    m.path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Checkpoints a tab can use: edit models on Edit, video models on Video
/// and only there.
fn fits_tab(tab: Tab, family: Option<ModelFamily>) -> bool {
    let caps = family.map(ModelFamily::capabilities);
    let video = caps.is_some_and(|c| c.video.is_some());
    match tab {
        Tab::Edit => caps.is_some_and(|c| c.edit),
        Tab::Video => video,
        _ => !video,
    }
}
