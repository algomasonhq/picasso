//! A recipe and its local files → what the engine loads and renders.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use picasso_domain::{Part, Recipe, ResourceKind};
use picasso_engine::{Checkpoint, Embedding, ImageRequest, Lora, ModelSetup, image_request};
use picasso_library::{Availability, Resolution};

use crate::catalog::InfoCache;

/// Engine inputs plus notes on anything approximated.
#[derive(Debug)]
pub struct Inputs {
    pub setup: ModelSetup,
    pub request: ImageRequest,
    pub notes: Vec<String>,
}

/// Files the recipe needs that are not on disk, by display name.
pub fn missing(resolutions: &[Resolution]) -> Vec<String> {
    resolutions
        .iter()
        .filter(|r| !matches!(r.availability, Availability::Local(_)))
        .map(|r| format!("{} ({})", r.name, r.kind))
        .collect()
}

/// Builds engine inputs. Every resolution must be local (see [`missing`]).
pub fn inputs(recipe: &Recipe, resolutions: &[Resolution], info: &InfoCache) -> Option<Inputs> {
    let local = |r: &Resolution| match &r.availability {
        Availability::Local(p) => Some(p.clone()),
        _ => None,
    };
    let of_kind = |kind| {
        resolutions
            .iter()
            .filter(move |r| r.kind == kind && r.extra.is_none())
    };
    let parts: Vec<(Part, PathBuf)> = resolutions
        .iter()
        .filter_map(|r| Some((r.extra?.spec().part, local(r)?)))
        .collect();

    let checkpoint = local(of_kind(ResourceKind::Checkpoint).next()?)?;
    let checkpoint = if parts.iter().any(|(p, _)| p.is_text_encoder()) {
        Checkpoint::DiffusionOnly(checkpoint)
    } else {
        Checkpoint::Full(checkpoint)
    };
    let family_vae = parts
        .iter()
        .find(|(p, _)| *p == Part::Vae)
        .map(|(_, f)| f.clone());
    let vae = family_vae.or_else(|| of_kind(ResourceKind::Vae).next().and_then(local));
    let text_parts = parts
        .iter()
        .filter(|(p, _)| !matches!(p, Part::Vae | Part::Upscaler))
        .cloned()
        .collect();
    let embeddings = of_kind(ResourceKind::Embedding)
        .filter_map(|r| Some((r, local(r)?)))
        .flat_map(|(r, path)| {
            embedding_names(r, &path, info)
                .into_iter()
                .map(move |name| Embedding {
                    name,
                    path: path.clone(),
                })
        })
        .collect();
    // Recipe LoRAs and LoRA resolutions are in the same order.
    let loras = recipe
        .loras
        .iter()
        .zip(of_kind(ResourceKind::Lora))
        .filter_map(|(l, r)| {
            Some(Lora {
                path: local(r)?,
                weight: narrow(l.weight),
            })
        })
        .collect();
    let hires_model = parts
        .iter()
        .find(|(p, _)| *p == Part::Upscaler)
        .map(|(_, f)| f.clone());
    let (request, notes) = image_request(recipe, loras, hires_model);
    Some(Inputs {
        setup: ModelSetup {
            checkpoint,
            vae,
            text_parts,
            embeddings,
            rng: recipe.sampling.rng,
            device: None,
        },
        request,
        notes,
    })
}

/// Words that trigger an embedding: its file name, Civitai's file name and
/// trained words. Prompts use any of them.
fn embedding_names(r: &Resolution, path: &Path, info: &InfoCache) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    names.extend(stem(path));
    if let Some(v) = r.sha256.as_ref().and_then(|h| info.info(h)) {
        if let Some(f) = r.sha256.as_ref().and_then(|h| v.file_with_sha256(h)) {
            names.extend(stem(&PathBuf::from(&f.name)));
        }
        names.extend(v.trigger_words());
    }
    names.retain(|n| !n.is_empty() && !n.contains([',', '<', '>', '(', ')', ':', '\n']));
    names
}

fn stem(path: &Path) -> Option<String> {
    path.file_stem().map(|s| s.to_string_lossy().into_owned())
}

#[allow(clippy::cast_possible_truncation)]
const fn narrow(weight: f64) -> f32 {
    weight as f32
}
