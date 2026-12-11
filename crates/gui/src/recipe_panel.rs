//! The recipe form: checkpoint, prompts, settings, add-ons, Generate.

use iced::widget::{
    Column, Row, button, column, container, image, pick_list, row, scrollable, slider, space, text,
};
use iced::{Color, Element, Length, Task};
use picasso_service::domain::{
    Capabilities, ModelFamily, ModelRef, Recipe, ResourceKind, Rng, Sha256, Size, Tuning,
    size_choices, upscaler_for, upscaler_name, validate,
};
use picasso_service::{Availability, ResourceStatus, SeedChoice};

use crate::app::App;
use crate::message::{Message, Number, PromptBox, Tool};
use crate::style;
use crate::widgets::{
    self, SamplerChoice, SchedulerChoice, SizeChoice, action, field, ghost, label, sampler_choices,
    scheduler_choices,
};

/// "Make bigger": twice the size, redrawn lightly.
const HIRES_SCALE: f64 = 2.0;
const HIRES_DENOISE: f64 = 0.35;

/// Default LoRA weight when one is added.
pub const LORA_WEIGHT: f64 = 0.8;

impl App {
    /// The capability row to show fields for (SDXL's when the family is unknown).
    pub fn capabilities(&self) -> Capabilities {
        self.family().unwrap_or(ModelFamily::Sdxl).capabilities()
    }

    /// Field edits that need no service call.
    pub fn edit(&mut self, message: Message) {
        if let Message::ToggleAdvanced = message {
            self.advanced = !self.advanced;
            return;
        }
        if let Message::ToggleSeedLock = message {
            self.seed_locked = !self.seed_locked;
            return;
        }
        if let Message::Prompt(which, action) = message {
            self.form.edit_prompt(which, action, self.recipe.as_mut());
            return;
        }
        if let Message::RandomSeed = message {
            self.new_seed();
            return;
        }
        let Some(recipe) = self.recipe.as_mut() else {
            return;
        };
        let s = &mut recipe.sampling;
        match message {
            Message::NumberChanged(field, value) => self.form.set_number(field, value, recipe),
            Message::SizePicked(size) => (s.width, s.height) = (size.width, size.height),
            Message::SamplerPicked(sampler) => s.sampler = sampler,
            Message::SchedulerPicked(scheduler) => s.scheduler = scheduler,
            Message::RngPicked(rng) => s.rng = rng,
            Message::LoraWeight(i, weight) => {
                if let Some(lora) = recipe.loras.get_mut(i) {
                    lora.weight = (f64::from(weight) * 20.0).round() / 20.0;
                }
            }
            _ => {}
        }
    }

    /// Turns the hires fix on or off. Turned on here, it doubles the size
    /// with the upscaler that suits the checkpoint (anime or photo).
    pub fn when_done(&mut self, on: bool) -> Task<Message> {
        let Some(recipe) = self.recipe.as_mut() else {
            return Task::none();
        };
        recipe.hires.enabled = on;
        if on {
            recipe.hires.scale = HIRES_SCALE;
            recipe.hires.denoise = HIRES_DENOISE;
            upscaler_name(upscaler_for(Some(recipe))).clone_into(&mut recipe.hires.upscaler);
            self.form.reset_numbers();
        }
        self.refresh_files()
    }

    /// A new random seed in the recipe and its field.
    pub fn new_seed(&mut self) {
        if let Some(recipe) = self.recipe.as_mut() {
            let seed = SeedChoice::Random.resolve();
            self.form.set_number(Number::Seed, seed.to_string(), recipe);
        }
    }

    pub fn pick_vae(&mut self, sha: Option<&Sha256>) -> Task<Message> {
        let vae = sha
            .and_then(|s| self.model(s))
            .map(picasso_service::ModelInfo::to_ref);
        if let Some(recipe) = self.recipe.as_mut() {
            recipe.vae = vae;
        }
        self.refresh_files()
    }

    pub fn remove_lora(&mut self, index: usize) -> Task<Message> {
        if let Some(recipe) = self.recipe.as_mut().filter(|r| index < r.loras.len()) {
            recipe.remove_lora_at(index);
            self.form.sync_prompts(recipe);
        }
        self.refresh_files()
    }

    pub fn remove_embedding(&mut self, index: usize) -> Task<Message> {
        if let Some(recipe) = self.recipe.as_mut().filter(|r| index < r.embeddings.len()) {
            recipe.embeddings.remove(index);
        }
        self.refresh_files()
    }

    /// A blank recipe for the same checkpoint, with its family's settings.
    pub fn new_recipe(&mut self) -> Task<Message> {
        self.original = None;
        self.notes.clear();
        self.shown = None;
        self.shown_line = None;
        let Some(checkpoint) = self.recipe.as_ref().and_then(|r| r.checkpoint.clone()) else {
            self.recipe = None;
            self.form = crate::editor::Form::default();
            return self.refresh_files();
        };
        let tuning = self.tuning().cloned();
        let recipe = starter(checkpoint, "", tuning.as_ref());
        self.set_recipe(recipe)
    }

    pub fn recipe_panel(&self) -> Element<'_, Message> {
        let caps = self.capabilities();
        let mut form = Column::new().spacing(14).padding(14);
        form = form.push(field("Checkpoint", self.checkpoint_card()));
        form = form.push(self.prompt_field(PromptBox::Positive, 120.0));
        if caps.negative_prompt {
            form = form.push(self.prompt_field(PromptBox::Negative, 80.0));
        }
        if let Some(recipe) = &self.recipe {
            form = form
                .push(self.numbers_row(recipe, &caps))
                .push(self.choices_row(recipe, &caps))
                .push(self.advanced_section(recipe, &caps))
                .push(self.add_ons(recipe, &caps));
        }
        // The banner stays in sight under the form: it holds the action
        // (Download missing) that unblocks Generate.
        let mut panel = column![scrollable(form).height(Length::Fill)];
        let banner = self.banner();
        let has_banner = banner.is_some();
        if let Some(banner) = banner {
            panel = panel.push(container(banner).padding([0, 14]));
        }
        panel.push(self.generate_row(has_banner)).into()
    }

    fn checkpoint_card(&self) -> Element<'_, Message> {
        let checkpoint = self.recipe.as_ref().and_then(|r| r.checkpoint.as_ref());
        let content: Element<'_, Message> = match checkpoint {
            None => row![
                text("Choose a checkpoint…").size(14),
                space().width(Length::Fill),
                text("Browse").size(12).color(style::ACCENT),
            ]
            .align_y(iced::Center)
            .into(),
            Some(c) => {
                let (status, tone) =
                    self.status_line(ResourceKind::Checkpoint, &c.name, c.sha256.as_ref());
                let family = c.family.map_or("unknown family", ModelFamily::label);
                let sub = row![
                    widgets::dim(format!("{family} · ")),
                    text(status).size(12).color(tone)
                ];
                row![
                    self.preview_thumb(c.sha256.as_ref(), 56.0, 82.0),
                    column![text(&c.name).size(14), sub]
                        .spacing(2)
                        .width(Length::Fill),
                    text("Change").size(12).color(style::ACCENT),
                ]
                .spacing(12)
                .align_y(iced::Center)
                .into()
            }
        };
        button(container(content).padding(8))
            .width(Length::Fill)
            .padding(0)
            .style(style::secondary)
            .on_press(Message::OpenBrowser(ResourceKind::Checkpoint))
            .into()
    }

    /// A model's first example image, or an empty frame.
    pub fn preview_thumb(
        &self,
        sha: Option<&Sha256>,
        width: f32,
        height: f32,
    ) -> Element<'_, Message> {
        let preview = sha
            .and_then(|s| self.model(s))
            .and_then(picasso_service::ModelInfo::cover_preview);
        match preview {
            Some(path) => widgets::cover(image::Handle::from_path(path), width, height),
            None => container(space())
                .width(width)
                .height(height)
                .style(style::frame)
                .into(),
        }
    }

    /// "✓ on disk", "✗ missing · 2 GB", "↓ 40%"… and its colour.
    pub fn status_line(
        &self,
        kind: ResourceKind,
        name: &str,
        sha: Option<&Sha256>,
    ) -> (String, Color) {
        if let Some((done, total)) = self.downloads.as_ref().and_then(|d| d.get(name)) {
            let percent = total.filter(|t| *t > 0).map_or(0, |t| done * 100 / t);
            return (format!("↓ {percent}%"), style::ACCENT);
        }
        let Some(status) = self.status(kind, name, sha) else {
            return ("checking…".to_owned(), style::DIM);
        };
        let size = status
            .size_bytes
            .map(|b| format!(" · {}", widgets::bytes(b)));
        match status.availability {
            Availability::Local(_) => ("✓ on disk".to_owned(), style::OK),
            Availability::Missing => (format!("✗ missing{}", size.unwrap_or_default()), style::BAD),
            Availability::Unresolvable => ("✗ not found".to_owned(), style::BAD),
        }
    }

    fn numbers_row<'a>(&'a self, recipe: &'a Recipe, caps: &Capabilities) -> Element<'a, Message> {
        let input = |n: Number, width: f32| {
            widgets::number(
                &self.form.number(n, recipe),
                self.form.valid(n),
                width,
                move |t| Message::NumberChanged(n, t),
            )
        };
        let lock = button(text(if self.seed_locked { "🔒" } else { "🔓" }).size(13))
            .padding([5, 7])
            .style(style::toggle(self.seed_locked))
            .on_press(Message::ToggleSeedLock);
        let seed = row![
            input(Number::Seed, 130.0),
            ghost("🎲", Message::RandomSeed),
            lock,
        ]
        .spacing(4)
        .align_y(iced::Center);
        let mut fields = vec![
            field("Seed", seed),
            field("Steps", input(Number::Steps, 70.0)),
        ];
        if caps.cfg {
            fields.push(field("CFG", input(Number::Cfg, 70.0)));
        }
        if caps.guidance {
            fields.push(field("Guidance", input(Number::Guidance, 70.0)));
        }
        fields.push(field("Batch size", self.batch_input()));
        Row::with_children(fields).spacing(10).into()
    }

    fn choices_row<'a>(&self, recipe: &'a Recipe, caps: &Capabilities) -> Element<'a, Message> {
        let s = &recipe.sampling;
        let current = Size {
            width: s.width,
            height: s.height,
        };
        let mut sizes: Vec<SizeChoice> = size_choices(self.family(), self.tuning())
            .into_iter()
            .map(SizeChoice)
            .collect();
        if !sizes.contains(&SizeChoice(current)) {
            sizes.push(SizeChoice(current));
        }
        let samplers = sampler_choices(s.sampler);
        let size = field(
            "Size",
            pick_list(sizes, Some(SizeChoice(current)), |c| {
                Message::SizePicked(c.0)
            })
            .width(Length::Fill)
            .padding([6, 8]),
        );
        let mut fields = vec![field(
            "Sampler",
            pick_list(samplers, Some(SamplerChoice(s.sampler)), |c| {
                Message::SamplerPicked(c.0)
            })
            .width(Length::Fill)
            .padding([6, 8]),
        )];
        if caps.scheduler {
            let schedulers = scheduler_choices(s.scheduler);
            fields.push(field(
                "Scheduler",
                pick_list(schedulers, Some(SchedulerChoice(s.scheduler)), |c| {
                    Message::SchedulerPicked(c.0)
                })
                .width(Length::Fill)
                .padding([6, 8]),
            ));
        }
        let fields = Row::with_children(fields).spacing(10);
        if self.tab.uses_start() {
            // The picture decides the size.
            return fields.into();
        }
        column![size, fields].spacing(14).into()
    }

    fn advanced_section<'a>(
        &'a self,
        recipe: &'a Recipe,
        caps: &Capabilities,
    ) -> Element<'a, Message> {
        let arrow = if self.advanced { "▾" } else { "▸" };
        let toggle = button(text(format!("{arrow} Advanced")).color(style::DIM))
            .padding([4, 0])
            .style(style::ghost)
            .on_press(Message::ToggleAdvanced);
        if !self.advanced {
            return toggle.into();
        }
        let input = |n: Number, width: f32| {
            widgets::number(
                &self.form.number(n, recipe),
                self.form.valid(n),
                width,
                move |t| Message::NumberChanged(n, t),
            )
        };
        let mut first = Vec::new();
        if caps.clip_skip {
            first.push(field("Clip skip", input(Number::ClipSkip, 60.0)));
        }
        let rngs = [RngChoice(Rng::Cuda), RngChoice(Rng::Cpu)];
        first.push(field(
            "Noise",
            pick_list(rngs, Some(RngChoice(recipe.sampling.rng)), |c| {
                Message::RngPicked(c.0)
            })
            .padding([6, 8]),
        ));
        if caps.vae_choice {
            first.push(field("VAE", self.vae_pick(recipe)));
        }
        let hires = [WhenDone(false), WhenDone(true)];
        let mut second = vec![field(
            "When done",
            pick_list(hires, Some(WhenDone(recipe.hires.enabled)), |c| {
                Message::Tool(Tool::WhenDone(c.0))
            })
            .padding([6, 8]),
        )];
        if recipe.hires.enabled {
            second.push(field("Scale", input(Number::HiresScale, 60.0)));
            second.push(field("Denoise", input(Number::HiresDenoise, 60.0)));
        }
        column![
            toggle,
            Row::with_children(first).spacing(10),
            Row::with_children(second).spacing(10),
        ]
        .spacing(10)
        .into()
    }

    fn vae_pick<'a>(&'a self, recipe: &'a Recipe) -> Element<'a, Message> {
        let family = self.family();
        let mut options = vec![VaeChoice {
            sha: None,
            name: "Built-in".to_owned(),
        }];
        options.extend(
            self.catalog
                .iter()
                .filter(|m| m.kind == ResourceKind::Vae)
                .filter(|m| family.is_none() || m.family.is_none() || m.family == family)
                .map(|m| VaeChoice {
                    sha: Some(m.sha256.clone()),
                    name: m.name.clone(),
                }),
        );
        let selected = match &recipe.vae {
            None => options[0].clone(),
            Some(v) => options
                .iter()
                .find(|o| o.sha.is_some() && o.sha == v.sha256)
                .cloned()
                .unwrap_or_else(|| VaeChoice {
                    sha: v.sha256.clone(),
                    name: v.name.clone(),
                }),
        };
        pick_list(options, Some(selected), |c| Message::VaePicked(c.sha))
            .padding([6, 8])
            .into()
    }

    fn add_ons<'a>(&'a self, recipe: &'a Recipe, caps: &Capabilities) -> Element<'a, Message> {
        let mut list = Column::new().spacing(6);
        for (i, lora) in recipe.loras.iter().enumerate() {
            let status = self.add_on_status(
                ResourceKind::Lora,
                &lora.model.name,
                lora.model.sha256.as_ref(),
                i,
            );
            #[allow(clippy::cast_possible_truncation)] // a weight
            let weight = lora.weight as f32;
            list = list.push(add_on_row(
                "lora",
                &lora.model.name,
                row![
                    slider(0.0..=1.5, weight, move |w| Message::LoraWeight(i, w))
                        .step(0.05_f32)
                        .width(80),
                    text(format!("{:.2}", lora.weight)).size(12).width(32),
                ]
                .spacing(6)
                .align_y(iced::Center)
                .into(),
                status,
                Message::RemoveLora(i),
            ));
        }
        for (i, embedding) in recipe.embeddings.iter().enumerate() {
            let status = self.add_on_status(
                ResourceKind::Embedding,
                &embedding.name,
                embedding.sha256.as_ref(),
                i,
            );
            list = list.push(add_on_row(
                "embedding",
                &embedding.name,
                space().into(),
                status,
                Message::RemoveEmbedding(i),
            ));
        }
        if recipe.loras.is_empty() && recipe.embeddings.is_empty() {
            list = list.push(widgets::dim("None. Add a LoRA to change the style."));
        }
        let mut buttons = row![action(
            text("+ LoRA"),
            Some(Message::OpenBrowser(ResourceKind::Lora))
        )]
        .spacing(6);
        if caps.embeddings {
            buttons = buttons.push(action(
                text("+ Embedding"),
                Some(Message::OpenBrowser(ResourceKind::Embedding)),
            ));
        }
        column![label("Add-ons"), list, buttons].spacing(6).into()
    }

    /// The add-on's status, or "Pick another" when it can't be found.
    fn add_on_status(
        &self,
        kind: ResourceKind,
        name: &str,
        sha: Option<&Sha256>,
        index: usize,
    ) -> Element<'_, Message> {
        if self.unresolvable(kind, name, sha) {
            return row![
                text("✗ not found").size(12).color(style::BAD),
                action(text("Pick another"), Some(Message::Replace(kind, index))),
            ]
            .spacing(6)
            .align_y(iced::Center)
            .into();
        }
        let (status, tone) = self.status_line(kind, name, sha);
        text(status).size(12).color(tone).into()
    }

    fn unresolvable(&self, kind: ResourceKind, name: &str, sha: Option<&Sha256>) -> bool {
        self.status(kind, name, sha)
            .is_some_and(|s| s.availability == Availability::Unresolvable)
    }

    /// The first LoRA or embedding that can't be found: its kind and index.
    fn first_unresolvable_add_on(&self) -> Option<(ResourceKind, usize)> {
        let recipe = self.recipe.as_ref()?;
        let loras = recipe.loras.iter().enumerate().map(|(i, l)| {
            (
                ResourceKind::Lora,
                i,
                l.model.name.as_str(),
                l.model.sha256.as_ref(),
            )
        });
        let embeddings = recipe.embeddings.iter().enumerate().map(|(i, e)| {
            (
                ResourceKind::Embedding,
                i,
                e.name.as_str(),
                e.sha256.as_ref(),
            )
        });
        loras
            .chain(embeddings)
            .find(|(kind, _, name, sha)| self.unresolvable(*kind, name, *sha))
            .map(|(kind, i, _, _)| (kind, i))
    }

    /// The unresolvable-file banner: replace the first unknown add-on, or
    /// find a checkpoint online.
    fn unresolvable_fix(&self, line: String) -> Element<'_, Message> {
        let (label, on, line) = if let Some((kind, index)) = self.first_unresolvable_add_on() {
            ("Pick a replacement", Message::Replace(kind, index), line)
        } else {
            let checkpoint = self
                .recipe
                .as_ref()
                .and_then(|r| r.checkpoint.as_ref())
                .map(|c| c.name.clone())
                .unwrap_or_default();
            (
                "Find it online",
                Message::FindOnline(ResourceKind::Checkpoint, checkpoint),
                format!("{line} Choose another checkpoint."),
            )
        };
        // The add-on rows may be scrolled away: offer the fix right here.
        row![
            text(line).width(Length::Fill),
            action(text(label), Some(on))
        ]
        .spacing(8)
        .align_y(iced::Center)
        .into()
    }

    fn banner(&self) -> Option<Element<'_, Message>> {
        // Without a recipe the welcome screen says how to start.
        let no_checkpoint = self.recipe.as_ref().is_some_and(|r| r.checkpoint.is_none());
        if no_checkpoint {
            return Some(widgets::banner(
                style::BAD,
                text("Choose a checkpoint to start."),
            ));
        }
        if let Some(downloads) = &self.downloads {
            let files: Vec<&ResourceStatus> = self
                .missing()
                .filter(|f| f.availability == Availability::Missing)
                .collect();
            let total: u64 = files.iter().filter_map(|f| f.size_bytes).sum();
            let done: u64 = downloads.values().map(|(done, _)| done).sum();
            let line = format!(
                "Downloading {} · {} of {}…",
                widgets::count(files.len(), "file"),
                widgets::bytes(done),
                widgets::bytes(total)
            );
            let content = row![
                text(line).width(Length::Fill),
                widgets::action(text("Cancel"), Some(Message::CancelDownloads)),
            ]
            .spacing(10)
            .align_y(iced::Center);
            return Some(widgets::banner(style::WARN, content));
        }
        let unresolvable: Vec<&str> = self
            .missing()
            .filter(|f| f.availability == Availability::Unresolvable)
            .map(|f| f.name.as_str())
            .collect();
        if !unresolvable.is_empty() {
            let line = format!("✗ Not on Civitai or on disk: {}.", unresolvable.join(", "));
            // The add-on rows may be scrolled away: offer the fix right here.
            let content = self.unresolvable_fix(line);
            return Some(widgets::banner(style::BAD, content));
        }
        let missing: Vec<_> = self.missing().collect();
        if missing.is_empty() {
            return None;
        }
        let total: u64 = missing.iter().filter_map(|f| f.size_bytes).sum();
        let size = if total > 0 {
            format!(" · {}", widgets::bytes(total))
        } else {
            String::new()
        };
        let line = row![
            text(format!("⚠ {} missing{size}", missing.len())),
            space().width(Length::Fill),
            action(text("Download missing"), Some(Message::DownloadMissing)),
        ]
        .align_y(iced::Center);
        Some(widgets::banner(style::WARN, line))
    }

    /// Generate, with why it can't run yet (unless the banner above says so).
    fn generate_row(&self, banner_shown: bool) -> Element<'_, Message> {
        let hint = self
            .blocked()
            .filter(|_| self.rendering.is_none() && !banner_shown)
            .unwrap_or("");
        let can = self.recipe.is_some() && self.blocked().is_none();
        container(
            row![
                widgets::dim(hint),
                space().width(Length::Fill),
                widgets::primary("Generate", can.then_some(Message::Generate)),
                widgets::dim("Ctrl ↵"),
            ]
            .spacing(8)
            .align_y(iced::Center),
        )
        .padding([10, 14])
        .style(style::panel)
        .into()
    }
}

/// One LoRA or embedding row.
fn add_on_row<'a>(
    kind: &'a str,
    name: &'a str,
    middle: Element<'a, Message>,
    status: Element<'a, Message>,
    remove: Message,
) -> Element<'a, Message> {
    // Names can be long: the name gets its own line, the controls the next.
    container(column![
        row![
            text(kind.to_uppercase())
                .size(11)
                .color(style::DIM)
                .width(70),
            text(name).size(13).width(Length::Fill),
            ghost("✕", remove),
        ]
        .spacing(8)
        .align_y(iced::Center),
        row![
            space().width(70),
            middle,
            space().width(Length::Fill),
            status,
        ]
        .spacing(8)
        .align_y(iced::Center),
    ])
    .padding([5, 8])
    .style(style::boxed)
    .into()
}

/// A starter recipe for `checkpoint` with its usual settings when known
/// (SDXL settings when its family is unknown).
pub fn starter(checkpoint: ModelRef, prompt: &str, tuning: Option<&Tuning>) -> Recipe {
    let known = checkpoint.family;
    let mut recipe = Recipe::starter(checkpoint, known.unwrap_or(ModelFamily::Sdxl), prompt);
    if let Some(t) = tuning {
        recipe.apply_tuning(t, true);
    }
    if known.is_none()
        && let Some(c) = recipe.checkpoint.as_mut()
    {
        c.family = None;
    }
    recipe.sampling.seed = SeedChoice::Random.resolve();
    validate(recipe.clone()).map_or(recipe, |v| v.recipe)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RngChoice(Rng);

impl std::fmt::Display for RngChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.0 {
            Rng::Cuda => "GPU",
            Rng::Cpu => "CPU",
        })
    }
}

/// The hires fix, in words: redraw bigger once the picture is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WhenDone(bool);

impl std::fmt::Display for WhenDone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0 { "Make bigger" } else { "Nothing" })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VaeChoice {
    sha: Option<Sha256>,
    name: String,
}

impl std::fmt::Display for VaeChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name)
    }
}
