//! Recipe → which files are here, which can be downloaded, which are unknown.

use std::path::PathBuf;

use picasso_domain::{ExtraFile, HiresUpscaler, Recipe, ResourceKind, Sha256, hires_upscaler};

use crate::index::Index;
use crate::safetensors::tensor_names;

/// Whether a referenced file can be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Availability {
    /// On disk.
    Local(PathBuf),
    /// Identified, not on disk: can be downloaded.
    Missing,
    /// Not identified and not found by name: needs a replacement.
    Unresolvable,
}

/// One referenced file and its availability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolution {
    pub kind: ResourceKind,
    pub name: String,
    /// The recipe's hash, or the hash of the local file found by name.
    pub sha256: Option<Sha256>,
    pub availability: Availability,
    /// Set for files the checkpoint's family needs (not listed in the recipe).
    pub extra: Option<ExtraFile>,
}

/// Checks every file the recipe references, plus the extra files its
/// checkpoint's family needs, against the index.
#[must_use]
pub fn resolve(recipe: &Recipe, index: &Index) -> Vec<Resolution> {
    let mut resolutions = resolve_refs(recipe, index);
    let extras = resolve_extras(recipe, index, &resolutions);
    resolutions.extend(extras);
    resolutions.extend(hires_model(recipe).map(|extra| resolve_extra(extra, index)));
    resolutions
}

/// The upscaler file a hires fix needs, if it uses one.
fn hires_model(recipe: &Recipe) -> Option<ExtraFile> {
    if !recipe.hires.enabled {
        return None;
    }
    match hires_upscaler(&recipe.hires.upscaler)? {
        (HiresUpscaler::Model(file), _) => Some(file),
        (HiresUpscaler::Builtin(_), _) => None,
    }
}

/// One extra file: on disk (any accepted variant) or to download.
#[must_use]
pub fn resolve_extra(extra: ExtraFile, index: &Index) -> Resolution {
    let spec = extra.spec();
    let local = spec.accepted().find_map(|h| index.find_by_sha256(&h));
    Resolution {
        kind: spec.kind,
        name: spec.label.to_owned(),
        sha256: Some(local.map_or_else(|| spec.sha256(), |e| e.sha256.clone())),
        availability: local.map_or(Availability::Missing, |e| {
            Availability::Local(e.path.clone())
        }),
        extra: Some(extra),
    }
}

fn resolve_refs(recipe: &Recipe, index: &Index) -> Vec<Resolution> {
    recipe
        .model_refs()
        .map(|(kind, model)| {
            let (sha256, availability) = match &model.sha256 {
                Some(h) => match index.find_by_sha256(h) {
                    Some(e) => (Some(h.clone()), Availability::Local(e.path.clone())),
                    None => (Some(h.clone()), Availability::Missing),
                },
                None => match index.find_by_name(kind, &model.name) {
                    Some(e) => (Some(e.sha256.clone()), Availability::Local(e.path.clone())),
                    None => (None, Availability::Unresolvable),
                },
            };
            Resolution {
                kind,
                name: model.name.clone(),
                sha256,
                availability,
                extra: None,
            }
        })
        .collect()
}

/// Extra files of the checkpoint's family, minus those the checkpoint
/// bundles. While the checkpoint isn't on disk, all of them are listed.
fn resolve_extras(recipe: &Recipe, index: &Index, refs: &[Resolution]) -> Vec<Resolution> {
    let Some(family) = recipe.checkpoint.as_ref().and_then(|c| c.family) else {
        return Vec::new();
    };
    let caps = family.capabilities();
    let control = caps
        .control
        .zip(recipe.control.as_ref())
        .and_then(|(set, c)| set.file(c.kind));
    // Borrowing a look reads the picture with CLIP vision H first.
    let look = caps
        .look
        .filter(|_| recipe.look.is_some())
        .into_iter()
        .flat_map(|adapter| [ExtraFile::ClipVisionH, adapter]);
    let extras: Vec<ExtraFile> = caps
        .extra_files
        .iter()
        .copied()
        .chain(control)
        .chain(look)
        .chain(caps.person.filter(|_| recipe.person.is_some()))
        .collect();
    if extras.is_empty() {
        return Vec::new();
    }
    let tensors = refs
        .iter()
        .find_map(|r| match (&r.kind, &r.availability) {
            (ResourceKind::Checkpoint, Availability::Local(path)) => Some(path),
            _ => None,
        })
        .map(|path| {
            tensor_names(path).unwrap_or_else(|e| {
                tracing::warn!("cannot read {}: {e}", path.display());
                Vec::new()
            })
        })
        .unwrap_or_default();
    extras
        .iter()
        .filter(|extra| {
            let prefixes = extra.spec().bundle_prefixes;
            !tensors
                .iter()
                .any(|t| prefixes.iter().any(|p| t.starts_with(p)))
        })
        .map(|&extra| resolve_extra(extra, index))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use picasso_domain::ExtraFile;

    use super::*;
    use crate::folders::ModelFolders;
    use crate::safetensors::write_test_file;

    fn flux_recipe(checkpoint_sha: &str) -> Recipe {
        Recipe::from_toml(&format!(
            r#"version = 1
[checkpoint]
name = "some flux"
sha256 = "{checkpoint_sha}"
family = "flux"
[prompt]
positive = "a cat"
[sampling]
seed = 1
steps = 20
sampler = "euler"
rng = "cuda"
width = 1024
height = 1024
"#
        ))
        .unwrap()
    }

    fn indexed(root: &Path) -> Index {
        let folders = ModelFolders {
            checkpoint: vec![root.join("checkpoints")],
            text_encoder: vec![root.join("text_encoders")],
            ..ModelFolders::default()
        };
        let mut index = Index::default();
        index.refresh(&folders, &mut |_| {});
        index
    }

    fn extras(resolutions: &[Resolution]) -> Vec<(ExtraFile, bool)> {
        resolutions
            .iter()
            .filter_map(|r| Some((r.extra?, matches!(r.availability, Availability::Local(_)))))
            .collect()
    }

    #[test]
    fn bundled_parts_are_not_needed_and_local_variants_count() {
        let dir = tempfile::tempdir().unwrap();
        let ckpt = dir.path().join("checkpoints/flux.safetensors");
        write_test_file(
            &ckpt,
            &["model.diffusion_model.x", "vae.decoder.conv_in.weight"],
        );
        // A T5 fp8 file is accepted in place of fp16, but only by its hash,
        // which the test file can't have: so it must show as missing.
        write_test_file(
            &dir.path().join("text_encoders/t5xxl_fp8.safetensors"),
            &["x"],
        );
        let index = indexed(dir.path());
        let sha = index.entries()[0].sha256.clone();

        let found = extras(&resolve(&flux_recipe(sha.as_str()), &index));

        assert_eq!(
            found,
            [(ExtraFile::ClipL, false), (ExtraFile::T5Xxl, false)]
        );
    }

    #[test]
    fn missing_checkpoint_lists_every_extra() {
        let dir = tempfile::tempdir().unwrap();
        let index = indexed(dir.path());
        let found = extras(&resolve(&flux_recipe(&"a".repeat(64)), &index));
        assert_eq!(found.len(), 3);
    }
}
