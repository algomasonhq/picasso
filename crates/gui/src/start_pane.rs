//! The start picture of the image tabs: choosing it, the tools over it
//! (strength, mask brush, outpaint room), and the Upscale tab's options.

use std::path::PathBuf;

use iced::widget::canvas::{self, Frame, Geometry, Path};
use iced::widget::{
    Column, button, checkbox, column, container, image, pick_list, row, slider, space, text,
};
use iced::{
    Color, ContentFit, Element, Length, Point, Rectangle, Renderer, Size, Task, Theme, mouse,
};
use picasso_service::domain::{
    Control, ControlKind, Extend, InputImage, Look, ModelFamily, Person, Recipe, Video, size_for,
};
use picasso_service::{Upscale, UpscaleMethod};

use crate::app::App;
use crate::mask::fitted;
use crate::message::{Grow, Message, Tool};
use crate::widgets::{self, action, ghost};
use crate::workspace::{Start, Tab, UseAs};
use crate::{jobs, style};

/// Brush sizes on screen, in pixels.
const BRUSH: std::ops::RangeInclusive<f32> = 4.0..=120.0;
/// Each outpaint step adds this share of the picture's side.
const GROW_STEP: f64 = 0.25;
/// An outpaint side never grows beyond the picture's own side.
const GROW_MAX: f64 = 1.0;

/// The Upscale tab's choices.
#[derive(Clone, Copy, Debug)]
pub struct UpscaleChoice {
    pub method: UpscaleMethod,
    pub scale: u32,
}

impl Default for UpscaleChoice {
    fn default() -> Self {
        Self {
            method: UpscaleMethod::Sharpen,
            scale: 2,
        }
    }
}

impl App {
    /// Start-picture and tool messages.
    pub fn start_update(&mut self, tool: Tool) -> Task<Message> {
        match tool {
            Tool::ChooseStart => return jobs::pick_picture(),
            Tool::StartChosen(Some(path)) => return self.set_start(&path),
            Tool::ClearStart => self.start = None,
            Tool::AddReference => return jobs::pick_reference(),
            Tool::ReferenceChosen(Some(path)) => {
                if let Some(s) = &mut self.start {
                    s.references.push(path);
                }
            }
            Tool::RemoveReference(i) => {
                if let Some(s) = self.start.as_mut().filter(|s| i < s.references.len()) {
                    s.references.remove(i);
                }
            }
            Tool::PickVoice => return jobs::pick_voice(),
            Tool::VoiceChosen(Some(path)) => {
                if let Some(s) = &mut self.start {
                    s.voice = Some(path);
                }
            }
            Tool::RemoveVoice => {
                if let Some(s) = &mut self.start {
                    s.voice = None;
                }
            }
            Tool::Seconds(seconds) => self.set_seconds(seconds),
            Tool::KeepOutlines(on) => {
                if let Some(s) = &mut self.start {
                    s.keep_outlines = on;
                }
            }
            Tool::ControlKind(kind) => {
                if let Some(s) = &mut self.start {
                    s.control_kind = kind;
                }
            }
            Tool::UseAs(use_as) => {
                if let Some(s) = &mut self.start {
                    s.use_as = use_as;
                }
            }
            Tool::Strength(v) => {
                if let Some(s) = &mut self.start {
                    s.strength = v;
                }
            }
            Tool::BrushSize(v) => self.brush = v,
            Tool::Erase(on) => self.erase = on,
            Tool::MaskStroke(brush) => {
                if let Some(mask) = self.start.as_mut().and_then(|s| s.mask.as_mut()) {
                    mask.brush(brush);
                }
            }
            Tool::KeepPainted(on) => {
                if let Some(mask) = self.start.as_mut().and_then(|s| s.mask.as_mut()) {
                    mask.keep_painted = on;
                }
            }
            Tool::MaskUndo => {
                if let Some(mask) = self.start.as_mut().and_then(|s| s.mask.as_mut()) {
                    mask.undo();
                }
            }
            Tool::MaskClear => {
                if let Some(mask) = self.start.as_mut().and_then(|s| s.mask.as_mut()) {
                    mask.clear();
                }
            }
            Tool::Grow(grow) => {
                if let Some(s) = &mut self.start {
                    s.extend = grown(s.extend, grow, s.size);
                }
            }
            Tool::UpscaleMethod(m) => self.upscale.method = m,
            Tool::UpscaleScale(n) => self.upscale.scale = n,
            Tool::Upscale => return self.run_upscale(),
            Tool::Upscaled(result) => return self.upscaled(result),
            _ => {}
        }
        Task::none()
    }

    /// Why the start picture isn't ready, if it isn't.
    pub fn start_blocked(&self) -> Option<&'static str> {
        if !self.tab.uses_start() {
            return None;
        }
        if self.tab == Tab::Video {
            return self.video_blocked();
        }
        let Some(start) = &self.start else {
            return Some("Choose a picture first");
        };
        match self.tab {
            Tab::Inpaint if start.mask.as_ref().is_none_or(crate::mask::Mask::is_empty) => {
                Some("Paint where to change it first")
            }
            Tab::Outpaint if start.extend.is_empty() => Some("Pick where to add room first"),
            Tab::Edit if !self.capabilities().edit => {
                Some("Pick an edit model (FLUX.1 Kontext or Qwen Image Edit)")
            }
            _ => None,
        }
    }

    /// Video: a video model, and a picture when the model needs one.
    fn video_blocked(&self) -> Option<&'static str> {
        let family = self.family();
        if family.is_none_or(|f| f.capabilities().video.is_none()) {
            return Some("Pick a video model (Wan)");
        }
        let needs_picture = family.is_some_and(ModelFamily::needs_start);
        (needs_picture && self.start.is_none())
            .then_some("This model needs a picture to start from")
    }

    /// Video: sets the clip's length, in the model's own frame steps (4n+1).
    fn set_seconds(&mut self, seconds: f32) {
        let fallback = self.capabilities().video;
        let Some(recipe) = &mut self.recipe else {
            return;
        };
        let Some(video) = recipe.video.or(fallback) else {
            return;
        };
        recipe.video = Some(video.lasting(f64::from(seconds)));
    }

    /// Video: the clip being asked for.
    fn video(&self) -> Option<Video> {
        self.recipe
            .as_ref()
            .and_then(|r| r.video)
            .or(self.capabilities().video)
    }

    /// The recipe with the start picture in it, sized to its shape. Saves the
    /// painted mask next to the app's cache.
    pub fn with_start(&self, mut recipe: Recipe) -> Result<Recipe, String> {
        let Some(start) = self.start.as_ref().filter(|_| self.tab.uses_start()) else {
            return Ok(recipe);
        };
        let painted = start.mask.as_ref().filter(|_| self.tab == Tab::Inpaint);
        let mask = match painted {
            Some(mask) => Some(self.save_mask(&mask.image)?),
            None => None,
        };
        let invert = painted.is_some_and(|m| m.keep_painted);
        let extend = (self.tab == Tab::Outpaint).then_some(start.extend);
        let (w, h) = extend.map_or(start.size, |e| e.around(start.size.0, start.size.1));
        let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
        let size = size_for(family, w, h);
        recipe.look = None;
        recipe.person = None;
        match self.use_as(start) {
            // Something new, guided by the picture: no start picture.
            UseAs::Look => {
                recipe.look = Some(Look {
                    image: start.path.clone(),
                    strength: Look::STRENGTH,
                });
                return Ok(recipe);
            }
            UseAs::Person => {
                let images = std::iter::once(start.path.clone())
                    .chain(start.references.iter().cloned())
                    .collect();
                recipe.person = Some(Person { images });
                return Ok(recipe);
            }
            UseAs::Layout => {
                recipe.control = Some(Control {
                    image: start.path.clone(),
                    kind: start.control_kind,
                    strength: Control::STRENGTH,
                });
                recipe.input = None;
                (recipe.sampling.width, recipe.sampling.height) = (size.width, size.height);
                return Ok(recipe);
            }
            UseAs::Start => {}
        }
        let outlines = self.tab == Tab::Image
            && start.keep_outlines
            && family
                .and_then(|f| f.capabilities().control)
                .is_some_and(|c| c.follows(ControlKind::Outlines));
        recipe.control = outlines.then(|| Control {
            image: start.path.clone(),
            kind: ControlKind::Outlines,
            strength: Control::STRENGTH,
        });
        (recipe.sampling.width, recipe.sampling.height) = (size.width, size.height);
        recipe.input = Some(InputImage {
            path: start.path.clone(),
            strength: f64::from(start.strength),
            mask,
            extend,
            references: if self.tab == Tab::Edit {
                start.references.clone()
            } else {
                Vec::new()
            },
            end: (self.tab == Tab::Video)
                .then(|| start.references.first().cloned())
                .flatten(),
            audio: (self.tab == Tab::Video)
                .then(|| start.voice.clone())
                .flatten(),
            invert,
            ..InputImage::default()
        });
        Ok(recipe)
    }

    /// What the picture is for, given what the model can do.
    fn use_as(&self, start: &Start) -> UseAs {
        let caps = self.capabilities();
        match start.use_as {
            _ if self.tab != Tab::Image => UseAs::Start,
            UseAs::Look if caps.look.is_some() => UseAs::Look,
            UseAs::Person if caps.person.is_some() => UseAs::Person,
            UseAs::Layout if caps.control.is_some() => UseAs::Layout,
            _ => UseAs::Start,
        }
    }

    /// The Image tab's ways to use the picture, for the families that have them.
    fn image_options<'a>(&'a self, start: &'a Start) -> Element<'a, Message> {
        let caps = self.capabilities();
        let use_as = self.use_as(start);
        let mut col = Column::new().spacing(6);
        let choice = |u: UseAs, label: &'static str| {
            button(text(label).size(12))
                .padding([4, 10])
                .style(style::toggle(use_as == u))
                .on_press(Message::Tool(Tool::UseAs(u)))
        };
        if caps.look.is_some() || caps.person.is_some() || caps.control.is_some() {
            let mut r = row![
                widgets::dim("Use it as").size(12),
                choice(UseAs::Start, "Starting point")
            ]
            .spacing(6)
            .align_y(iced::Center);
            if caps.look.is_some() {
                r = r.push(choice(UseAs::Look, "Its look"));
            }
            if caps.person.is_some() {
                r = r.push(choice(UseAs::Person, "The person in it"));
            }
            if caps.control.is_some() {
                r = r.push(choice(UseAs::Layout, "Its layout"));
            }
            col = col.push(r).push(
                widgets::dim(match use_as {
                    UseAs::Start => "Changes this picture; the slider says how much.",
                    UseAs::Look => "Draws your prompt in this picture's style and colours.",
                    UseAs::Person => {
                        "Draws this person into your prompt. Clear, front-facing portraits work best."
                    }
                    UseAs::Layout => "Draws your prompt following this picture's shapes.",
                })
                .size(11),
            );
        }
        if let (UseAs::Layout, Some(set)) = (use_as, caps.control) {
            let kinds: Vec<ControlKind> = set.kinds().collect();
            let kind = Some(start.control_kind).filter(|k| kinds.contains(k));
            col = col.push(
                row![
                    widgets::dim("Follow its").size(12),
                    pick_list(kinds, kind, |k| Message::Tool(Tool::ControlKind(k)))
                        .text_size(12)
                        .padding([4, 8]),
                    widgets::dim(format!("Give {}", start.control_kind.hint())).size(11),
                ]
                .spacing(6)
                .align_y(iced::Center),
            );
        }
        if use_as == UseAs::Person {
            col = col.push(references_row(&start.references, "More photos of them"));
        }
        let outlines = caps
            .control
            .is_some_and(|c| c.follows(ControlKind::Outlines));
        if outlines && use_as == UseAs::Start {
            col = col.push(
                checkbox(start.keep_outlines)
                    .label("Keep the outlines: change as much as you like, the shapes stay")
                    .on_toggle(|on| Message::Tool(Tool::KeepOutlines(on)))
                    .text_size(12),
            );
        }
        col.into()
    }

    fn save_mask(&self, mask: &::image::GrayImage) -> Result<PathBuf, String> {
        let dir = self.service.settings().cache_dir.join("masks");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let stamp = jiff::Timestamp::now().as_millisecond();
        let path = dir.join(format!("mask-{stamp}.png"));
        mask.save(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path)
    }

    fn run_upscale(&mut self) -> Task<Message> {
        let Some(start) = &self.start else {
            return Task::none();
        };
        if self.rendering.is_some() {
            return self.say("Wait for the current render to finish.");
        }
        let job = Upscale {
            image: start.path.clone(),
            scale: self.upscale.scale,
            method: self.upscale.method,
        };
        self.begin_render();
        let job = jobs::upscale(self.service.clone(), job);
        self.cancellable_render(job, || {
            Message::Tool(crate::message::Tool::Upscaled(Err("cancelled".to_owned())))
        })
    }

    fn upscaled(&mut self, result: Result<(PathBuf, Vec<String>), String>) -> Task<Message> {
        let tab = self.render_tab.unwrap_or(Tab::Upscale);
        self.rendering = None;
        self.live = None;
        self.render_tab = None;
        let seconds = self
            .render_started
            .take()
            .map_or(0.0, |t| t.elapsed().as_secs_f32());
        match result {
            Ok((path, notes)) => {
                let saved = self.image_saved(path.clone());
                self.in_tab(tab, |app| {
                    let size = ::image::image_dimensions(&path)
                        .map(|(w, h)| format!("{w}×{h} · "))
                        .unwrap_or_default();
                    app.shown_line = Some(format!("{size}{seconds:.1}s"));
                    app.shown = Some(path);
                });
                let said = if notes.is_empty() {
                    Task::none()
                } else {
                    self.say(notes.join("; "))
                };
                Task::batch([saved, said])
            }
            Err(e) if e == "cancelled" => self.say("Cancelled"),
            Err(e) => self.say(format!("Upscaling failed: {e}")),
        }
    }

    /// The left side of the Upscale tab.
    pub fn upscale_panel(&self) -> Element<'_, Message> {
        let method = |m: UpscaleMethod, title: &'static str, about: &'static str| {
            button(column![text(title).size(14), widgets::dim(about).size(12)].spacing(4))
                .width(Length::Fill)
                .padding(10)
                .style(style::toggle(self.upscale.method == m))
                .on_press(Message::Tool(Tool::UpscaleMethod(m)))
        };
        let scale = |n: u32| {
            button(text(format!("{n}×")).size(13))
                .padding([6, 14])
                .style(style::toggle(self.upscale.scale == n))
                .on_press(Message::Tool(Tool::UpscaleScale(n)))
        };
        let size = self.start.as_ref().map(|s| {
            let n = self.upscale.scale;
            widgets::dim(format!(
                "{}×{} → {}×{}",
                s.size.0,
                s.size.1,
                s.size.0 * n,
                s.size.1 * n
            ))
        });
        let mut form = Column::new()
            .spacing(14)
            .padding(14)
            .push(widgets::field(
                "Method",
                column![
                    method(
                        UpscaleMethod::Sharpen,
                        "Sharpen",
                        "Crisp edges, nothing new drawn. Fast."
                    ),
                    method(
                        UpscaleMethod::Detail,
                        "Sharpen + new detail",
                        "Then redraws lightly with the picture's own model and prompt."
                    ),
                    method(
                        UpscaleMethod::Restore,
                        "Restore",
                        "Fixes blur, noise and lost detail on any picture. Slow; \
                         downloads SeedVR2 the first time."
                    ),
                ]
                .spacing(8),
            ))
            .push(widgets::field("Scale", row![scale(2), scale(4)].spacing(8)));
        if let Some(size) = size {
            form = form.push(size);
        }
        let can = self.start.is_some() && self.rendering.is_none() && self.has_gpu;
        let hint = if self.start.is_none() {
            "Choose a picture first"
        } else {
            ""
        };
        column![
            form.height(Length::Fill),
            container(
                row![
                    widgets::dim(hint),
                    space().width(Length::Fill),
                    widgets::primary("Upscale", can.then_some(Message::Tool(Tool::Upscale))),
                ]
                .spacing(8)
                .align_y(iced::Center),
            )
            .padding([10, 14])
            .style(style::panel),
        ]
        .into()
    }

    /// The start picture with the tab's tools.
    pub fn input_pane(&self) -> Element<'_, Message> {
        let Some(start) = &self.start else {
            if self.tab == Tab::Video {
                let col = column![self.drop_zone(), length_row(self.video())].spacing(8);
                return pane(Column::new(), col);
            }
            return pane(Column::new(), self.drop_zone());
        };
        let mut tools = row![].spacing(8).align_y(iced::Center);
        let picture: Element<'_, Message> = match self.tab {
            Tab::Inpaint => {
                tools = tools.push(self.brush_tools(start));
                match &start.mask {
                    Some(mask) => crate::mask::painter(
                        &start.handle,
                        start.size,
                        mask,
                        self.brush,
                        self.erase,
                    ),
                    None => text("").into(),
                }
            }
            Tab::Outpaint => {
                tools = tools.push(grow_tools());
                canvas::Canvas::new(Room {
                    picture: &start.handle,
                    size: start.size,
                    extend: start.extend,
                })
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
            }
            _ => image(start.handle.clone())
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(ContentFit::Contain)
                .into(),
        };
        let mut col = Column::new().spacing(8).push(tools);
        col = col.push(container(picture).height(Length::Fill).style(style::frame));
        if self.tab == Tab::Edit {
            col = col
                .push(references_row(&start.references, "Also use"))
                .push(widgets::dim("e.g. \"put the hat from the second picture on her\"").size(11));
        }
        if matches!(self.tab, Tab::Image | Tab::Inpaint) && self.use_as(start) == UseAs::Start {
            col = col.push(strength_row(start.strength));
        }
        if self.tab == Tab::Image {
            col = col.push(self.image_options(start));
        }
        if self.tab == Tab::Video {
            if self.family().is_some_and(ModelFamily::ends_on_picture) {
                col = col.push(end_row(&start.references));
            }
            if self.family().is_some_and(ModelFamily::takes_audio) {
                col = col.push(voice_row(start.voice.as_deref()));
            }
            col = col.push(length_row(self.video()));
        }
        let (w, h) = start.extend.around(start.size.0, start.size.1);
        let size = if self.tab == Tab::Outpaint && !start.extend.is_empty() {
            format!("{}×{} → {w}×{h}", start.size.0, start.size.1)
        } else {
            format!("{}×{}", start.size.0, start.size.1)
        };
        col = col.push(
            row![
                widgets::dim(size).size(12),
                space().width(Length::Fill),
                action(
                    text("Other picture…").size(12),
                    Some(Message::Tool(Tool::ChooseStart))
                ),
                ghost("✕", Message::Tool(Tool::ClearStart)),
            ]
            .spacing(8)
            .align_y(iced::Center),
        );
        pane(Column::new(), col)
    }

    fn drop_zone(&self) -> Element<'_, Message> {
        let hint = match self.tab {
            Tab::Upscale => "The picture to make bigger",
            Tab::Inpaint => "The picture to paint over",
            Tab::Outpaint => "The picture to give more room",
            Tab::Edit => "The picture to change",
            Tab::Video => "A picture to start from (optional)",
            _ => "The picture to start from",
        };
        container(
            column![
                text(hint).size(16),
                widgets::dim("Drop it here, or use Send to under any picture.").size(13),
                action(
                    text("Choose a picture…"),
                    Some(Message::Tool(Tool::ChooseStart))
                ),
            ]
            .spacing(10)
            .align_x(iced::Center),
        )
        .center(Length::Fill)
        .style(style::frame)
        .into()
    }

    fn brush_tools(&self, start: &Start) -> Element<'_, Message> {
        let can_undo = start.mask.as_ref().is_some_and(crate::mask::Mask::can_undo);
        let keep = start.mask.as_ref().is_some_and(|m| m.keep_painted);
        row![
            button(text("Brush").size(12))
                .padding([4, 10])
                .style(style::toggle(!self.erase))
                .on_press(Message::Tool(Tool::Erase(false))),
            button(text("Erase").size(12))
                .padding([4, 10])
                .style(style::toggle(self.erase))
                .on_press(Message::Tool(Tool::Erase(true))),
            widgets::dim("Size").size(12),
            slider(BRUSH, self.brush, |v| Message::Tool(Tool::BrushSize(v))).width(60),
            action(
                text("Undo").size(12),
                can_undo.then_some(Message::Tool(Tool::MaskUndo))
            ),
            action(text("Clear").size(12), Some(Message::Tool(Tool::MaskClear))),
            button(
                text("Keep painted")
                    .size(12)
                    .wrapping(iced::widget::text::Wrapping::None),
            )
            .padding([4, 10])
            .style(style::toggle(keep))
            .on_press(Message::Tool(Tool::KeepPainted(!keep))),
        ]
        .spacing(6)
        .align_y(iced::Center)
        .into()
    }
}

/// The input pane's frame: an optional header, then the content.
fn pane<'a>(
    header: Column<'a, Message>,
    content: impl Into<Element<'a, Message>>,
) -> Element<'a, Message> {
    container(
        column![header, content.into()]
            .spacing(8)
            .height(Length::Fill),
    )
    .padding(16)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

/// Edit: the extra pictures, each removable, and a button for one more.
fn references_row<'a>(references: &'a [PathBuf], label: &'a str) -> Element<'a, Message> {
    let mut r = row![widgets::dim(label).size(12)]
        .spacing(8)
        .align_y(iced::Center);
    for (i, path) in references.iter().enumerate() {
        r = r.push(
            column![
                image(image::Handle::from_path(path))
                    .width(56)
                    .height(56)
                    .content_fit(ContentFit::Cover),
                ghost("✕", Message::Tool(Tool::RemoveReference(i))),
            ]
            .align_x(iced::Center),
        );
    }
    r.push(action(
        text("Add a picture…").size(12),
        Some(Message::Tool(Tool::AddReference)),
    ))
    .into()
}

/// Video, first-and-last-frame models: the picture the clip ends on (the
/// Video tab keeps it as the start's one reference).
fn end_row(references: &[PathBuf]) -> Element<'_, Message> {
    let Some(end) = references.first() else {
        return row![
            widgets::dim("Ends on").size(12),
            action(
                text("Pick a picture… (optional)").size(12),
                Some(Message::Tool(Tool::AddReference)),
            )
        ]
        .spacing(8)
        .align_y(iced::Center)
        .into();
    };
    row![
        widgets::dim("Ends on").size(12),
        image(image::Handle::from_path(end))
            .width(56)
            .height(56)
            .content_fit(ContentFit::Cover),
        ghost("✕", Message::Tool(Tool::RemoveReference(0))),
    ]
    .spacing(8)
    .align_y(iced::Center)
    .into()
}

/// Video, speech-to-video models: the voice recording the picture speaks.
fn voice_row(voice: Option<&std::path::Path>) -> Element<'_, Message> {
    let picked: Element<'_, Message> = match voice {
        None => action(
            text("Pick a voice recording…").size(12),
            Some(Message::Tool(Tool::PickVoice)),
        )
        .into(),
        Some(path) => row![
            text(
                path.file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
            )
            .size(12),
            ghost("✕", Message::Tool(Tool::RemoveVoice)),
        ]
        .spacing(8)
        .align_y(iced::Center)
        .into(),
    };
    row![widgets::dim("Speaks").size(12), picked]
        .spacing(8)
        .align_y(iced::Center)
        .into()
}

/// Video: the clip's length in seconds.
fn length_row<'a>(video: Option<Video>) -> Element<'a, Message> {
    let Some(video) = video else {
        return widgets::dim("Pick a video model to set the length")
            .size(12)
            .into();
    };
    #[allow(clippy::cast_possible_truncation)]
    let seconds = video.seconds() as f32;
    row![
        widgets::dim("Length").size(12),
        slider(1.0..=8.0, seconds, |v| Message::Tool(Tool::Seconds(v)))
            .step(0.5_f32)
            .width(Length::Fill),
        text(format!("{seconds:.1} s · {} frames", video.frames))
            .size(12)
            .width(150),
    ]
    .spacing(10)
    .align_y(iced::Center)
    .into()
}

fn strength_row<'a>(strength: f32) -> Element<'a, Message> {
    let words = match strength {
        s if s < 0.3 => "a little",
        s if s < 0.6 => "some",
        s if s < 0.85 => "a lot",
        _ => "almost everything",
    };
    row![
        widgets::dim("How much to change").size(12),
        slider(0.05..=1.0, strength, |v| Message::Tool(Tool::Strength(v)))
            .step(0.05_f32)
            .width(Length::Fill),
        text(format!("{strength:.2} · {words}")).size(12).width(150),
    ]
    .spacing(10)
    .align_y(iced::Center)
    .into()
}

fn grow_tools<'a>() -> Element<'a, Message> {
    let b = |caption: &'static str, grow: Grow| {
        button(text(caption).size(12))
            .padding([4, 10])
            .style(style::secondary)
            .on_press(Message::Tool(Tool::Grow(grow)))
    };
    row![
        widgets::dim("Add room").size(12),
        b("◀ Left", Grow::Left),
        b("Right ▶", Grow::Right),
        b("▲ Top", Grow::Up),
        b("Bottom ▼", Grow::Down),
        b("Wider", Grow::Wider),
        b("Taller", Grow::Taller),
        action(
            text("Reset").size(12),
            Some(Message::Tool(Tool::Grow(Grow::Reset)))
        ),
    ]
    .spacing(6)
    .align_y(iced::Center)
    .into()
}

/// `extend` with one more step of room on the chosen sides.
fn grown(extend: Extend, grow: Grow, (width, height): (u32, u32)) -> Extend {
    let step = |side: u32| {
        let raw = f64::from(side) * GROW_STEP;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a fraction of a side
        let n = ((raw / 8.0).round() * 8.0) as u32;
        n.max(8)
    };
    let cap = |side: u32, current: u32| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max = (f64::from(side) * GROW_MAX) as u32;
        (current + step(side)).min(max)
    };
    let mut e = extend;
    match grow {
        Grow::Left => e.left = cap(width, e.left),
        Grow::Right => e.right = cap(width, e.right),
        Grow::Up => e.top = cap(height, e.top),
        Grow::Down => e.bottom = cap(height, e.bottom),
        Grow::Wider => {
            e.left = cap(width, e.left);
            e.right = cap(width, e.right);
        }
        Grow::Taller => {
            e.top = cap(height, e.top);
            e.bottom = cap(height, e.bottom);
        }
        Grow::Reset => e = Extend::default(),
    }
    e
}

/// The outpaint preview: the picture where it will sit, new room shaded.
#[derive(Debug)]
struct Room<'a> {
    picture: &'a image::Handle,
    size: (u32, u32),
    extend: Extend,
}

impl canvas::Program<Message> for Room<'_> {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (w, h) = self.extend.around(self.size.0, self.size.1);
        let whole = fitted(bounds.size(), w, h);
        #[allow(clippy::cast_precision_loss)] // picture sides
        let scale = whole.width / w.max(1) as f32;
        frame.fill_rectangle(
            whole.position(),
            whole.size(),
            Color::from_rgba(0.55, 0.6, 1.0, 0.12),
        );
        #[allow(clippy::cast_precision_loss)]
        let picture = Rectangle::new(
            Point::new(
                whole.x + self.extend.left as f32 * scale,
                whole.y + self.extend.top as f32 * scale,
            ),
            Size::new(self.size.0 as f32 * scale, self.size.1 as f32 * scale),
        );
        frame.draw_image(picture, canvas::Image::new(self.picture.clone()));
        frame.stroke(
            &Path::rectangle(whole.position(), whole.size()),
            canvas::Stroke::default()
                .with_color(style::ACCENT)
                .with_width(1.0),
        );
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_grows_in_steps_up_to_the_picture_side() {
        let mut e = Extend::default();
        e = grown(e, Grow::Wider, (800, 600));
        assert_eq!((e.left, e.right, e.top), (200, 200, 0));
        for _ in 0..10 {
            e = grown(e, Grow::Left, (800, 600));
        }
        assert_eq!(e.left, 800, "capped at the picture's width");
        assert_eq!(grown(e, Grow::Reset, (800, 600)), Extend::default());
    }
}
