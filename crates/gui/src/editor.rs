//! The editable text of the recipe form. Fields keep what the user typed;
//! the recipe takes a value as soon as it parses.

use std::collections::HashMap;

use iced::widget::text_editor::{self, Content};
use picasso_service::domain::Recipe;

use crate::message::{Number, PromptBox};

/// Prompt boxes and number drafts.
#[derive(Debug, Default)]
pub struct Form {
    pub prompt: Content,
    pub negative: Content,
    drafts: HashMap<Number, String>,
}

impl Form {
    /// The form for `recipe` (empty without one).
    pub fn load(recipe: Option<&Recipe>) -> Self {
        let mut form = Self::default();
        if let Some(recipe) = recipe {
            form.sync_prompts(recipe);
        }
        form
    }

    /// Shows the recipe's prompts again (after edits made for the user,
    /// e.g. trigger words).
    pub fn sync_prompts(&mut self, recipe: &Recipe) {
        self.prompt = Content::with_text(&recipe.prompt.positive);
        self.negative = Content::with_text(recipe.prompt.negative.as_deref().unwrap_or(""));
    }

    /// Forgets drafts so fields show the recipe's values.
    pub fn reset_numbers(&mut self) {
        self.drafts.clear();
    }

    /// The positive prompt as typed (kept even without a recipe).
    pub fn prompt_text(&self) -> String {
        text(&self.prompt)
    }

    /// Applies an edit to a prompt box, and to the recipe if there is one.
    pub fn edit_prompt(
        &mut self,
        which: PromptBox,
        action: text_editor::Action,
        recipe: Option<&mut Recipe>,
    ) {
        let content = match which {
            PromptBox::Positive => &mut self.prompt,
            PromptBox::Negative => &mut self.negative,
        };
        let edits = action.is_edit();
        content.perform(action);
        if !edits {
            return;
        }
        let value = text(content);
        if let Some(recipe) = recipe {
            match which {
                PromptBox::Positive => recipe.prompt.positive = value,
                PromptBox::Negative => {
                    recipe.prompt.negative = Some(value).filter(|v| !v.trim().is_empty());
                }
            }
        }
    }

    /// What a number field shows.
    pub fn number(&self, field: Number, recipe: &Recipe) -> String {
        self.drafts
            .get(&field)
            .cloned()
            .unwrap_or_else(|| shown(field, recipe))
    }

    /// Whether a number field's text is usable.
    pub fn valid(&self, field: Number) -> bool {
        self.drafts
            .get(&field)
            .is_none_or(|text| parse(field, text).is_some())
    }

    /// Keeps `text` as typed and sets the recipe when it parses.
    pub fn set_number(&mut self, field: Number, text: String, recipe: &mut Recipe) {
        if let Some(value) = parse(field, &text) {
            apply(field, value, recipe);
        }
        self.drafts.insert(field, text);
    }
}

fn text(content: &Content) -> String {
    content.text().trim_end_matches('\n').to_owned()
}

fn shown(field: Number, recipe: &Recipe) -> String {
    let s = &recipe.sampling;
    let h = &recipe.hires;
    match field {
        Number::Seed => s.seed.to_string(),
        Number::Steps => s.steps.to_string(),
        Number::Cfg => s.cfg.map(|v| v.to_string()).unwrap_or_default(),
        Number::Guidance => s.guidance.map(|v| v.to_string()).unwrap_or_default(),
        Number::ClipSkip => s.clip_skip.unwrap_or(1).to_string(),
        Number::HiresScale => h.scale.to_string(),
        Number::HiresDenoise => h.denoise.to_string(),
    }
}

/// A typed number.
#[derive(Clone, Copy)]
enum Value {
    Whole(u64),
    Real(f64),
}

/// A field's text as a value, checked against sensible bounds.
fn parse(field: Number, text: &str) -> Option<Value> {
    let text = text.trim();
    let whole = |range: std::ops::RangeInclusive<u64>| {
        text.parse::<u64>()
            .ok()
            .filter(|v| range.contains(v))
            .map(Value::Whole)
    };
    let real = |ok: fn(f64) -> bool| text.parse::<f64>().ok().filter(|v| ok(*v)).map(Value::Real);
    match field {
        Number::Seed => whole(0..=u64::MAX),
        Number::Steps => whole(1..=150),
        Number::ClipSkip => whole(1..=12),
        Number::Cfg | Number::Guidance => real(|v| v > 0.0 && v <= 30.0),
        Number::HiresScale => real(|v| (1.0..=4.0).contains(&v)),
        Number::HiresDenoise => real(|v| (0.0..=1.0).contains(&v)),
    }
}

fn apply(field: Number, value: Value, recipe: &mut Recipe) {
    let s = &mut recipe.sampling;
    let small = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    match (field, value) {
        (Number::Seed, Value::Whole(v)) => s.seed = v,
        (Number::Steps, Value::Whole(v)) => s.steps = small(v),
        (Number::ClipSkip, Value::Whole(v)) => s.clip_skip = Some(small(v)).filter(|&c| c > 1),
        (Number::Cfg, Value::Real(v)) => s.cfg = Some(v),
        (Number::Guidance, Value::Real(v)) => s.guidance = Some(v),
        (Number::HiresScale, Value::Real(v)) => recipe.hires.scale = v,
        (Number::HiresDenoise, Value::Real(v)) => recipe.hires.denoise = v,
        _ => unreachable!("parse gives each field its kind of value"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picasso_service::domain::{ModelFamily, ModelRef};

    fn recipe() -> Recipe {
        Recipe::starter(ModelRef::named("m"), ModelFamily::Sdxl, "a cat")
    }

    #[test]
    fn drafts_apply_only_when_they_parse() {
        let mut r = recipe();
        let mut form = Form::load(Some(&r));
        form.set_number(Number::Steps, "4".into(), &mut r);
        form.set_number(Number::Steps, "4x".into(), &mut r);
        assert_eq!(r.sampling.steps, 4);
        assert!(!form.valid(Number::Steps));
        assert_eq!(form.number(Number::Steps, &r), "4x");
        form.set_number(Number::Cfg, "5.5".into(), &mut r);
        assert_eq!(r.sampling.cfg, Some(5.5));
        form.set_number(Number::ClipSkip, "1".into(), &mut r);
        assert_eq!(r.sampling.clip_skip, None);
    }
}
