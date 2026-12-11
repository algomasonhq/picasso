//! Recipe settings → an [`ImageRequest`]. File paths come from the caller,
//! which knows where the recipe's models are.

use std::path::PathBuf;

use picasso_domain::{Hires, HiresUpscaler, Recipe, hires_upscaler, upscaler_name};

use crate::request::{HiresPass, ImageRequest, Lora};

/// The per-image part of a recipe, plus notes on anything approximated.
/// `hires_model` is the upscaler file when the hires fix uses one.
#[must_use]
pub fn image_request(
    recipe: &Recipe,
    loras: Vec<Lora>,
    hires_model: Option<PathBuf>,
) -> (ImageRequest, Vec<String>) {
    let s = &recipe.sampling;
    let mut notes = Vec::new();
    let hires = recipe
        .hires
        .enabled
        .then(|| hires_pass(&recipe.hires, hires_model, &mut notes));
    let request = ImageRequest {
        prompt: recipe.prompt.positive.clone(),
        negative: recipe.prompt.negative.clone().unwrap_or_default(),
        width: s.width,
        height: s.height,
        // Seeds above i64::MAX keep their low 63 bits; such seeds are rare.
        seed: i64::try_from(s.seed)
            .unwrap_or_else(|_| i64::try_from(s.seed & (u64::MAX >> 1)).unwrap_or(0)),
        steps: s.steps,
        sampler: s.sampler,
        scheduler: s.scheduler,
        cfg: s.cfg.or_else(|| no_cfg(recipe).then_some(1.0)),
        guidance: s.guidance,
        clip_skip: s.clip_skip,
        loras,
        hires,
        init: None,
        references: Vec::new(),
        video: recipe.video,
        end_frame: None,
        audio: None,
        control: None,
        flow_shift: family_default(recipe, |d| d.flow_shift),
    };
    (request, notes)
}

/// A setting the recipe doesn't carry, from its family's defaults.
fn family_default<T>(
    recipe: &Recipe,
    pick: impl Fn(picasso_domain::Defaults) -> Option<T>,
) -> Option<T> {
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family)?;
    pick(family.capabilities().defaults)
}

/// Families without CFG (Flux) must run at 1.0: sd.cpp's default is 7, which
/// would add a negative pass and burn the image.
fn no_cfg(recipe: &Recipe) -> bool {
    recipe
        .checkpoint
        .as_ref()
        .and_then(|c| c.family)
        .is_some_and(|f| !f.capabilities().cfg)
}

/// The second pass, with the closest upscaler we can run.
fn hires_pass(hires: &Hires, model: Option<PathBuf>, notes: &mut Vec<String>) -> HiresPass {
    let wanted = hires_upscaler(&hires.upscaler);
    let (upscaler, model) = match (wanted, model) {
        (Some((HiresUpscaler::Builtin(mode), _)), _) => (mode, None),
        (Some((HiresUpscaler::Model(file), exact)), Some(path)) => {
            if !exact {
                notes.push(format!(
                    "hires upscaler \"{}\" is not available; using {}",
                    hires.upscaler,
                    upscaler_name(file)
                ));
            }
            ("model", Some(path))
        }
        _ => {
            notes.push(format!(
                "hires upscaler \"{}\" is not available; using lanczos",
                hires.upscaler
            ));
            ("lanczos", None)
        }
    };
    HiresPass {
        upscaler,
        model,
        scale: hires.scale,
        steps: hires.steps,
        denoise: hires.denoise,
    }
}

#[cfg(test)]
mod tests {
    use picasso_domain::{ModelFamily, ModelRef, Recipe};

    use super::image_request;

    fn recipe(family: ModelFamily, cfg: Option<f64>) -> Recipe {
        let mut r = Recipe::starter(ModelRef::named("m"), family, "a cat");
        r.sampling.cfg = cfg;
        r
    }

    #[test]
    fn families_without_cfg_run_at_one() {
        // sd.cpp's default (7) would add a negative pass to Flux.
        let (flux, _) = image_request(&recipe(ModelFamily::Flux, None), Vec::new(), None);
        assert_eq!(flux.cfg, Some(1.0));
        let (sd1, _) = image_request(&recipe(ModelFamily::Sd1, None), Vec::new(), None);
        assert_eq!(sd1.cfg, None, "CFG families keep sd.cpp's default");
    }

    #[test]
    fn hires_uses_the_upscaler_file_or_falls_back() {
        let mut r = recipe(ModelFamily::Sd1, None);
        r.hires.enabled = true;
        r.hires.upscaler = "4x-UltraSharp".into();
        let (with, notes) = image_request(&r, Vec::new(), Some("x.pth".into()));
        let h = with.hires.expect("hires");
        assert_eq!((h.upscaler, h.model.is_some()), ("model", true));
        assert_eq!(notes.len(), 1, "a stand-in upscaler is noted");
        let (without, _) = image_request(&r, Vec::new(), None);
        assert_eq!(without.hires.expect("hires").upscaler, "lanczos");
        r.hires.upscaler = "Latent".into();
        let (latent, notes) = image_request(&r, Vec::new(), None);
        assert_eq!(latent.hires.expect("hires").upscaler, "latent");
        assert!(notes.is_empty());
    }
}
