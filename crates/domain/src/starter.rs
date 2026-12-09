//! New recipes, started from a checkpoint and a prompt.

use crate::family::ModelFamily;
use crate::recipe::{Hires, Prompt, RECIPE_VERSION, Recipe, Sampling};
use crate::resource::ModelRef;

impl Recipe {
    /// A recipe for `checkpoint` with its family's usual settings and first
    /// native size. Seed 0; callers pick the seed.
    #[must_use]
    pub fn starter(checkpoint: ModelRef, family: ModelFamily, prompt: impl Into<String>) -> Self {
        let caps = family.capabilities();
        let d = caps.defaults;
        let size = caps.native_sizes[0];
        Self {
            version: RECIPE_VERSION,
            name: None,
            source: None,
            checkpoint: Some(ModelRef {
                family: Some(family),
                ..checkpoint
            }),
            vae: None,
            loras: Vec::new(),
            embeddings: Vec::new(),
            prompt: Prompt {
                positive: prompt.into(),
                negative: None,
            },
            sampling: Sampling {
                seed: 0,
                steps: d.steps,
                sampler: d.sampler,
                scheduler: d.scheduler,
                cfg: d.cfg,
                guidance: d.guidance,
                clip_skip: None,
                rng: d.rng,
                width: size.width,
                height: size.height,
            },
            hires: Hires::default(),
            input: None,
            video: caps.video,
            outlines: None,
            look: None,
            person: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{ModelFamily, ModelRef, Recipe, validate};

    #[test]
    fn starters_are_valid_without_changes() {
        for family in ModelFamily::ALL {
            let recipe = Recipe::starter(ModelRef::named("model"), *family, "a cat");
            let checked = validate(recipe.clone()).unwrap();
            assert!(
                checked.warnings.is_empty(),
                "{family}: {:?}",
                checked.warnings
            );
            assert_eq!(checked.recipe, recipe);
        }
    }

    #[test]
    fn parses_sizes() {
        let s: crate::Size = "832x1216".parse().unwrap();
        assert_eq!((s.width, s.height), (832, 1216));
        assert!("832".parse::<crate::Size>().is_err());
    }
}
