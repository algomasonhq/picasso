//! Changes front ends make to a recipe before rendering: settings, seed,
//! checkpoint and LoRAs. Shared by the CLI flags and the MCP tools.

use picasso_domain::{
    Control, InputImage, Look, Person, Recipe, ResourceKind, Rng, Sampler, Scheduler, Size,
    size_for, validate,
};

use crate::error::ServiceError;
use crate::service::Service;

/// A seed to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedChoice {
    /// This seed.
    Fixed(u64),
    /// A new random seed.
    Random,
}

impl SeedChoice {
    /// The seed number.
    #[must_use]
    pub fn resolve(self) -> u64 {
        match self {
            Self::Fixed(n) => n,
            Self::Random => random_seed(),
        }
    }
}

impl std::str::FromStr for SeedChoice {
    type Err = String;

    /// A number, or `random` / `-1`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "random" | "-1" => Ok(Self::Random),
            n => n
                .parse()
                .map(Self::Fixed)
                .map_err(|_| "a number or \"random\"".to_owned()),
        }
    }
}

/// A seed in A1111's usual 32-bit range.
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(std::time::Instant::now()) & u64::from(u32::MAX)
}

/// What to change; `None` or empty keeps the recipe's value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecipeChanges {
    pub prompt: Option<String>,
    pub negative: Option<String>,
    pub seed: Option<SeedChoice>,
    pub steps: Option<u32>,
    pub cfg: Option<f64>,
    pub guidance: Option<f64>,
    pub sampler: Option<Sampler>,
    pub scheduler: Option<Scheduler>,
    pub rng: Option<Rng>,
    pub size: Option<Size>,
    /// Another local checkpoint, by name, part of it or hash prefix.
    pub checkpoint: Option<String>,
    /// LoRAs to add, or whose weight to change: (name, weight).
    pub loras: Vec<(String, f64)>,
    /// LoRAs to remove, by name or part of it.
    pub remove_loras: Vec<String>,
    /// Start from this picture. Without a `size`, the recipe takes its shape.
    pub input: Option<InputImage>,
    /// Follow this picture's layout: outlines, depth, pose, … (ControlNet).
    pub control: Option<Control>,
    /// Borrow this picture's look (SD 1.5 and SDXL models).
    pub look: Option<Look>,
    /// Draw the person in these portraits (SDXL models).
    pub person: Option<Person>,
}

/// A changed recipe and what happened to it, one line each.
#[derive(Clone, Debug)]
pub struct Changed {
    pub recipe: Recipe,
    pub notes: Vec<String>,
}

impl Service {
    /// Applies `changes`, then fits the recipe to its checkpoint: add-ons and
    /// settings its family doesn't use are dropped (and listed in the notes);
    /// sizes and steps that can't work are errors.
    pub async fn change(
        &self,
        mut recipe: Recipe,
        changes: &RecipeChanges,
    ) -> Result<Changed, ServiceError> {
        let mut notes = Vec::new();
        if let Some(q) = &changes.checkpoint {
            let m = self.find_model(ResourceKind::Checkpoint, q, |_| {}).await?;
            notes.push(format!("checkpoint: {}", m.name));
            recipe.set_checkpoint(m.to_ref());
            if let Some(t) = &m.tuning {
                recipe.apply_tuning(t, false);
            }
        }
        // After the checkpoint's own settings, so what was asked for wins.
        apply_settings(&mut recipe, changes);
        for q in &changes.remove_loras {
            notes.push(format!("LoRA removed: {}", recipe.remove_lora(q)?));
        }
        for (q, weight) in &changes.loras {
            let m = self.find_model(ResourceKind::Lora, q, |_| {}).await?;
            notes.push(format!("LoRA: {} @ {weight}", m.name));
            recipe.set_lora(m.to_ref(), *weight, &m.trained_words);
        }
        if let Some(input) = &changes.input {
            recipe.input = Some(input.clone());
            if changes.size.is_none() {
                fit_to_input(&mut recipe, &mut notes)?;
            }
        }
        if let Some(control) = &changes.control {
            recipe.control = Some(control.clone());
        }
        if let Some(look) = &changes.look {
            recipe.look = Some(look.clone());
        }
        if let Some(person) = &changes.person {
            recipe.person = Some(person.clone());
        }
        let fitted = validate(recipe)?;
        notes.extend(fitted.warnings.iter().map(ToString::to_string));
        Ok(Changed {
            recipe: fitted.recipe,
            notes,
        })
    }

    /// A new recipe for a local checkpoint with its family's usual settings,
    /// a random seed, then `changes`.
    pub async fn new_recipe(
        &self,
        checkpoint: &str,
        prompt: &str,
        changes: &RecipeChanges,
    ) -> Result<Changed, ServiceError> {
        let m = self
            .find_model(ResourceKind::Checkpoint, checkpoint, |_| {})
            .await?;
        let family = m
            .family
            .ok_or_else(|| ServiceError::UnknownFamily(m.name.clone()))?;
        let mut recipe = Recipe::starter(m.to_ref(), family, prompt);
        if let Some(t) = &m.tuning {
            recipe.apply_tuning(t, true);
        }
        recipe.sampling.seed = SeedChoice::Random.resolve();
        let mut result = self.change(recipe, changes).await?;
        result.notes.insert(0, format!("new recipe for {}", m.name));
        Ok(result)
    }
}

/// Sizes the recipe to its start picture's shape (margins included).
fn fit_to_input(recipe: &mut Recipe, notes: &mut Vec<String>) -> Result<(), ServiceError> {
    let Some(input) = &recipe.input else {
        return Ok(());
    };
    let (w, h) = image::image_dimensions(&input.path)
        .map_err(|e| ServiceError::Io(format!("{}: {e}", input.path.display())))?;
    let (w, h) = input.extend.map_or((w, h), |e| e.around(w, h));
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
    let size = size_for(family, w, h);
    (recipe.sampling.width, recipe.sampling.height) = (size.width, size.height);
    notes.push(format!("size {size} to match the {w}x{h} picture"));
    Ok(())
}

fn apply_settings(recipe: &mut Recipe, c: &RecipeChanges) {
    if let Some(p) = &c.prompt {
        recipe.prompt.positive.clone_from(p);
    }
    if let Some(n) = &c.negative {
        recipe.prompt.negative = Some(n.clone()).filter(|n| !n.is_empty());
    }
    let s = &mut recipe.sampling;
    s.seed = c.seed.map_or(s.seed, SeedChoice::resolve);
    s.steps = c.steps.unwrap_or(s.steps);
    s.cfg = c.cfg.or(s.cfg);
    s.guidance = c.guidance.or(s.guidance);
    s.sampler = c.sampler.unwrap_or(s.sampler);
    s.scheduler = c.scheduler.or(s.scheduler);
    s.rng = c.rng.unwrap_or(s.rng);
    if let Some(size) = c.size {
        (s.width, s.height) = (size.width, size.height);
    }
}

#[cfg(test)]
mod tests {
    use super::SeedChoice;

    #[test]
    fn parses_seeds() {
        assert_eq!("42".parse(), Ok(SeedChoice::Fixed(42)));
        assert_eq!("random".parse(), Ok(SeedChoice::Random));
        assert_eq!("-1".parse(), Ok(SeedChoice::Random));
        assert!("x".parse::<SeedChoice>().is_err());
        assert!(u32::try_from(SeedChoice::Random.resolve()).is_ok());
    }
}
