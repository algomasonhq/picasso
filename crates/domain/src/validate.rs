//! Makes a recipe fit its checkpoint's family. Never fails on unsupported
//! fields: it drops them and says so. Fails only on what can't be fixed.

use crate::capabilities::Capabilities;
use crate::family::ModelFamily;
use crate::recipe::Recipe;
use crate::recipe_edit::remove_words;
use crate::resource::{ModelRef, ResourceKind};

/// Smallest and largest accepted image side, in pixels.
pub const SIDE_RANGE: std::ops::RangeInclusive<u32> = 64..=4096;
/// Image sides must be a multiple of this.
pub const SIDE_MULTIPLE: u32 = 8;

/// A recipe that fits its checkpoint, plus what was changed to make it fit.
#[derive(Clone, Debug, PartialEq)]
pub struct Validated {
    /// The adjusted recipe.
    pub recipe: Recipe,
    /// What was dropped and why.
    pub warnings: Vec<Warning>,
}

/// Something validation changed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Warning {
    /// A setting the family does not have.
    #[error("{field} ignored: {family} models don't use it")]
    FieldDropped {
        /// Recipe field.
        field: &'static str,
        /// Checkpoint family.
        family: &'static str,
    },
    /// An add-on made for another family.
    #[error("{kind} \"{name}\" removed: made for {made_for}, checkpoint is {family}")]
    ResourceDropped {
        /// Resource kind.
        kind: ResourceKind,
        /// Resource name.
        name: String,
        /// The resource's family.
        made_for: &'static str,
        /// Checkpoint family.
        family: &'static str,
    },
    /// Family unknown: nothing could be checked.
    #[error("model family of \"{0}\" is unknown; settings were not checked against it")]
    UnknownFamily(String),
}

/// A recipe that cannot be made valid automatically.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ValidationError {
    /// No checkpoint chosen.
    #[error("no checkpoint chosen")]
    NoCheckpoint,
    /// Size out of range or not a multiple of 8.
    #[error(
        "size {width}×{height} is invalid: sides must be {min}–{max} px and a multiple of {SIDE_MULTIPLE}",
        min = SIDE_RANGE.start(),
        max = SIDE_RANGE.end()
    )]
    InvalidSize {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// Zero steps.
    #[error("steps must be at least 1")]
    NoSteps,
}

/// Fits `recipe` to its checkpoint's family.
pub fn validate(mut recipe: Recipe) -> Result<Validated, ValidationError> {
    let checkpoint = recipe
        .checkpoint
        .as_ref()
        .ok_or(ValidationError::NoCheckpoint)?;
    check_size(recipe.sampling.width, recipe.sampling.height)?;
    if recipe.sampling.steps == 0 {
        return Err(ValidationError::NoSteps);
    }
    let Some(family) = checkpoint.family else {
        let warning = Warning::UnknownFamily(checkpoint.name.clone());
        return Ok(Validated {
            recipe,
            warnings: vec![warning],
        });
    };

    let mut warnings = Vec::new();
    drop_unsupported_fields(&mut recipe, family, &mut warnings);
    drop_foreign_resources(&mut recipe, family, &mut warnings);
    Ok(Validated { recipe, warnings })
}

fn check_size(width: u32, height: u32) -> Result<(), ValidationError> {
    let ok = |side: u32| SIDE_RANGE.contains(&side) && side.is_multiple_of(SIDE_MULTIPLE);
    if ok(width) && ok(height) {
        Ok(())
    } else {
        Err(ValidationError::InvalidSize { width, height })
    }
}

/// Clears `slot` if unsupported, warning only when it held a meaningful value.
fn drop_if<T>(
    supported: bool,
    slot: &mut Option<T>,
    meaningful: impl FnOnce(&T) -> bool,
    field: &'static str,
    family: ModelFamily,
    warnings: &mut Vec<Warning>,
) {
    if supported {
        return;
    }
    if let Some(value) = slot.take()
        && meaningful(&value)
    {
        warnings.push(Warning::FieldDropped {
            field,
            family: family.label(),
        });
    }
}

fn drop_unsupported_fields(recipe: &mut Recipe, family: ModelFamily, warnings: &mut Vec<Warning>) {
    let caps: Capabilities = family.capabilities();
    let s = &mut recipe.sampling;
    let non_empty = |t: &String| !t.trim().is_empty();
    drop_if(
        caps.negative_prompt,
        &mut recipe.prompt.negative,
        non_empty,
        "negative prompt",
        family,
        warnings,
    );
    drop_if(caps.cfg, &mut s.cfg, |_| true, "CFG", family, warnings);
    drop_if(
        caps.guidance,
        &mut s.guidance,
        |_| true,
        "guidance",
        family,
        warnings,
    );
    drop_if(
        caps.scheduler,
        &mut s.scheduler,
        |_| true,
        "scheduler",
        family,
        warnings,
    );
    drop_if(
        caps.clip_skip,
        &mut s.clip_skip,
        |c| *c > 1,
        "clip skip",
        family,
        warnings,
    );
    drop_if(
        caps.vae_choice,
        &mut recipe.vae,
        |_| true,
        "VAE",
        family,
        warnings,
    );
    if !caps.embeddings && !recipe.embeddings.is_empty() {
        recipe.embeddings.clear();
        warnings.push(Warning::FieldDropped {
            field: "embeddings",
            family: family.label(),
        });
    }
}

fn foreign(model: &ModelRef, family: ModelFamily) -> Option<ModelFamily> {
    model.family.filter(|f| *f != family)
}

fn drop_foreign_resources(recipe: &mut Recipe, family: ModelFamily, warnings: &mut Vec<Warning>) {
    let mut report = |kind, model: &ModelRef| {
        let made_for = foreign(model, family)?;
        warnings.push(Warning::ResourceDropped {
            kind,
            name: model.name.clone(),
            made_for: made_for.label(),
            family: family.label(),
        });
        Some(())
    };
    let mut orphaned_triggers = Vec::new();
    recipe.loras.retain(|l| {
        let fits = report(ResourceKind::Lora, &l.model).is_none();
        if !fits {
            orphaned_triggers.extend(l.triggers_added.iter().cloned());
        }
        fits
    });
    remove_words(&mut recipe.prompt.positive, &orphaned_triggers);
    recipe
        .embeddings
        .retain(|e| report(ResourceKind::Embedding, e).is_none());
    if recipe
        .vae
        .as_ref()
        .is_some_and(|v| report(ResourceKind::Vae, v).is_some())
    {
        recipe.vae = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::tests::sample;

    fn with_family(family: Option<ModelFamily>) -> Recipe {
        let mut r = sample();
        r.checkpoint.as_mut().unwrap().family = family;
        r
    }

    #[test]
    fn sdxl_recipe_passes_unchanged() {
        let r = sample();
        let v = validate(r.clone()).unwrap();
        assert_eq!(v.recipe, r);
        assert!(v.warnings.is_empty(), "{:?}", v.warnings);
    }

    #[test]
    fn flux_drops_what_it_does_not_have() {
        let v = validate(with_family(Some(ModelFamily::Flux))).unwrap();
        let s = &v.recipe.sampling;
        assert_eq!(v.recipe.prompt.negative, None);
        assert_eq!((s.cfg, s.scheduler, s.clip_skip), (None, None, None));
        assert!(v.recipe.embeddings.is_empty());
        // the SDXL LoRA does not fit Flux either
        assert!(v.recipe.loras.is_empty());
        let fields: Vec<_> = v
            .warnings
            .iter()
            .filter_map(|w| match w {
                Warning::FieldDropped { field, .. } => Some(*field),
                _ => None,
            })
            .collect();
        assert_eq!(
            fields,
            [
                "negative prompt",
                "CFG",
                "scheduler",
                "clip skip",
                "embeddings"
            ]
        );
        assert!(
            v.warnings
                .iter()
                .any(|w| matches!(w, Warning::ResourceDropped { .. }))
        );
    }

    #[test]
    fn unknown_family_is_a_warning_not_an_error() {
        let v = validate(with_family(None)).unwrap();
        assert!(matches!(v.warnings.as_slice(), [Warning::UnknownFamily(_)]));
    }

    #[test]
    fn rejects_missing_checkpoint_and_bad_size() {
        let mut r = sample();
        r.checkpoint = None;
        assert_eq!(validate(r).unwrap_err(), ValidationError::NoCheckpoint);
        let mut r = sample();
        r.sampling.width = 833;
        assert!(matches!(
            validate(r),
            Err(ValidationError::InvalidSize { .. })
        ));
    }
}
