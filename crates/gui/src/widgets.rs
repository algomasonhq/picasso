//! Small building blocks shared by the screens.

use iced::widget::{
    button, center, column, container, image, mouse_area, opaque, stack, text, text_input,
};
use iced::{Color, ContentFit, Element, Length};
use picasso_service::domain::{
    Sampler, Scheduler, Size, sampler_label, scheduler_label, shape_label,
};

use crate::message::Message;
use crate::style;

/// A small uppercase caption above a field.
pub fn label(caption: &str) -> Element<'_, Message> {
    text(caption.to_uppercase())
        .size(11)
        .color(style::DIM)
        .into()
}

/// A caption with its field below.
pub fn field<'a>(
    caption: &'a str,
    content: impl Into<Element<'a, Message>>,
) -> Element<'a, Message> {
    column![label(caption), content.into()].spacing(4).into()
}

/// Dimmed secondary text.
pub fn dim<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(12).color(style::DIM)
}

/// A number box; red when what was typed can't be used.
pub fn number<'a>(
    value: &str,
    valid: bool,
    width: f32,
    on_input: impl Fn(String) -> Message + 'a,
) -> Element<'a, Message> {
    text_input("", value)
        .on_input(on_input)
        .width(width)
        .padding([6, 8])
        .style(style::input(valid))
        .into()
}

/// A plain button.
pub fn action<'a>(
    content: impl Into<Element<'a, Message>>,
    on: Option<Message>,
) -> button::Button<'a, Message> {
    button(content)
        .padding([6, 12])
        .style(style::secondary)
        .on_press_maybe(on)
}

/// The main action of a screen.
pub fn primary(caption: &str, on: Option<Message>) -> button::Button<'_, Message> {
    button(text(caption).size(14))
        .padding([9, 22])
        .style(style::primary)
        .on_press_maybe(on)
}

/// A borderless button.
pub fn ghost<'a>(caption: impl text::IntoFragment<'a>, on: Message) -> button::Button<'a, Message> {
    button(text(caption))
        .padding([4, 6])
        .style(style::ghost)
        .on_press(on)
}

/// A coloured notice.
pub fn banner<'a>(tone: Color, content: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    container(content)
        .padding([8, 10])
        .width(Length::Fill)
        .style(style::banner(tone))
        .into()
}

/// `content` in a dialog over `base`; clicking outside sends `on_close`.
pub fn modal<'a>(
    base: impl Into<Element<'a, Message>>,
    content: impl Into<Element<'a, Message>>,
    on_close: Message,
) -> Element<'a, Message> {
    stack![
        base.into(),
        opaque(mouse_area(center(opaque(content)).style(style::backdrop)).on_press(on_close))
    ]
    .into()
}

/// File sizes as people read them.
#[allow(clippy::cast_precision_loss)] // display only
/// A picture that fills its box, cropped to it.
pub fn cover<'a>(
    handle: image::Handle,
    width: impl Into<Length>,
    height: impl Into<Length>,
) -> Element<'a, Message> {
    container(
        image(handle)
            .width(Length::Fill)
            .height(Length::Fill)
            .content_fit(ContentFit::Cover),
    )
    .width(width)
    .height(height)
    .clip(true)
    .into()
}

/// "1 file", "3 files".
pub fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

pub fn bytes(size: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    #[allow(clippy::cast_precision_loss)] // shown rounded
    let size = size as f64;
    if size >= GB {
        format!("{:.1} GB", size / GB)
    } else {
        format!("{:.0} MB", (size / MB).max(1.0))
    }
}

/// A size with its shape: "Portrait 2:3 · 832×1216".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeChoice(pub Size);

impl std::fmt::Display for SizeChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.0;
        write!(f, "{} · {}×{}", shape_label(s), s.width, s.height)
    }
}

/// Samplers listed by default; the rest appear only when a recipe uses them.
const EVERYDAY_SAMPLERS: [Sampler; 11] = [
    Sampler::Euler,
    Sampler::EulerA,
    Sampler::Heun,
    Sampler::Dpm2,
    Sampler::DpmPp2sA,
    Sampler::DpmPp2m,
    Sampler::DpmPp2mSde,
    Sampler::Ipndm,
    Sampler::DdimTrailing,
    Sampler::ResMultistep,
    Sampler::ErSde,
];

/// Schedules listed by default (besides the model's own).
const EVERYDAY_SCHEDULERS: [Scheduler; 6] = [
    Scheduler::Discrete,
    Scheduler::Karras,
    Scheduler::Exponential,
    Scheduler::SgmUniform,
    Scheduler::Simple,
    Scheduler::Beta,
];

/// The samplers to offer: the everyday ones plus `current`.
pub fn sampler_choices(current: Sampler) -> Vec<SamplerChoice> {
    Sampler::ALL
        .iter()
        .copied()
        .filter(|s| EVERYDAY_SAMPLERS.contains(s) || *s == current)
        .map(SamplerChoice)
        .collect()
}

/// The schedules to offer: the model's own, the everyday ones, and `current`.
pub fn scheduler_choices(current: Option<Scheduler>) -> Vec<SchedulerChoice> {
    std::iter::once(None)
        .chain(
            Scheduler::ALL
                .iter()
                .copied()
                .filter(|s| EVERYDAY_SCHEDULERS.contains(s) || Some(*s) == current)
                .map(Some),
        )
        .map(SchedulerChoice)
        .collect()
}

/// A sampler under its A1111 name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerChoice(pub Sampler);

impl std::fmt::Display for SamplerChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(sampler_label(self.0))
    }
}

/// A scheduler under its A1111 name; `None` = the model's default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerChoice(pub Option<Scheduler>);

impl std::fmt::Display for SchedulerChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.map_or("Default", scheduler_label))
    }
}

#[cfg(test)]
mod tests {
    use super::bytes;

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(bytes(6_938_040_682), "6.5 GB");
        assert_eq!(bytes(228 * 1024 * 1024), "228 MB");
        assert_eq!(bytes(10), "1 MB");
    }
}
