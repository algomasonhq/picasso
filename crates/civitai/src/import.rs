//! Civitai image → validated recipe: fetch, draft, resolve, assemble, validate.

use picasso_domain::{
    LoraRef, ModelFamily, Recipe, ResourceKind, SourceKind, Tool, ValidationError, Warning,
    validate,
};

use crate::api::{ApiError, CivitaiApi};
use crate::by_name::find_by_name;
use crate::draft::{draft, kind_from_str};
use crate::dto::ImageItem;
use crate::infotext::parse_infotext;
use crate::link::ImageLink;
use crate::note::ImportNote;
use crate::resolve::{ResolvedResource, resolve_all};
use crate::tuning::tuning;

/// Total strength shared by LoRAs whose weights the image doesn't give:
/// up to three get 1 each; more share it (six get 0.5). Six LoRAs at 1
/// each turn most pictures to mush.
const LORA_BUDGET: f64 = 3.0;

/// The weight for each LoRA of `count` whose weight is unknown, to 0.05.
fn guessed_lora_weight(count: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)] // a handful of LoRAs
    let share = LORA_BUDGET / count.max(1) as f64;
    (share.min(1.0) * 20.0).round() / 20.0
}

/// The result of importing one image.
#[derive(Clone, Debug)]
pub struct Imported {
    /// The recipe, fitted to its checkpoint where possible.
    pub recipe: Recipe,
    /// Every referenced file, resolved or not, with download info.
    pub resources: Vec<ResolvedResource>,
    /// What couldn't be imported exactly.
    pub notes: Vec<ImportNote>,
    /// What validation changed.
    pub warnings: Vec<Warning>,
}

/// An import that produced no recipe.
#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    /// Image missing, private, or hidden by the browsing level.
    #[error("Civitai has no image {0} (deleted, private, or hidden at your browsing level)")]
    ImageNotFound(u64),
    /// Uploader stripped the generation data.
    #[error("image {0} has no generation data; its uploader didn't include it")]
    NoMetadata(u64),
    /// A PNG's `parameters` text has no prompt or settings.
    #[error("the image's generation settings could not be read")]
    UnreadableParameters,
    /// Request failed.
    #[error(transparent)]
    Api(#[from] ApiError),
}

/// Imports the image a link points to.
pub async fn import_image<A: CivitaiApi>(
    api: &A,
    link: &ImageLink,
) -> Result<Imported, ImportError> {
    let id = link.image_id;
    let item = api.image(id).await?.ok_or(ImportError::ImageNotFound(id))?;
    let url = format!("https://{}/images/{id}", link.host);
    if let Some(imported) = complete(api, &item, Some(&url)).await? {
        return Ok(imported);
    }
    stripped(api, &item, &url)
        .await?
        .ok_or(ImportError::NoMetadata(id))
}

/// An image whose uploader removed the generation data while Civitai still
/// lists its models: the recipe gets those models, the checkpoint's usual
/// settings and no prompt. `None` when no model is listed either.
async fn stripped<A: CivitaiApi>(
    api: &A,
    item: &ImageItem,
    url: &str,
) -> Result<Option<Imported>, ImportError> {
    let mut ids = item.model_version_ids.clone();
    if ids.is_empty() {
        // The public API sometimes lists none while the image page does.
        ids = api
            .image_resources(item.id)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|l| l.model_version_id)
            .collect();
    }
    let mut listed = Vec::new();
    let mut usual = None;
    for id in ids {
        let Some(version) = api.model_version(id).await? else {
            continue;
        };
        let kind = kind_from_str(&version.model.kind);
        if kind == Some(ResourceKind::Checkpoint) && usual.is_none() {
            usual = Some(tuning(&version).unwrap_or_default());
        }
        listed.push(serde_json::json!({"type": version.model.kind, "modelVersionId": id}));
    }
    if listed.is_empty() {
        return Ok(None);
    }
    let rebuilt = ImageItem {
        meta: Some(serde_json::json!({ "civitaiResources": listed })),
        ..item.clone()
    };
    let Some(mut imported) = complete(api, &rebuilt, Some(url)).await? else {
        return Ok(None);
    };
    imported.notes.retain(|n| {
        !matches!(
            n,
            ImportNote::NoPrompt | ImportNote::MissingSetting(_) | ImportNote::Approximate(_)
        )
    });
    imported.notes.insert(0, ImportNote::NoSettings);
    if let Some(source) = imported.recipe.source.as_mut() {
        source.batch = None;
    }
    usual_settings(&mut imported.recipe, usual.as_ref());
    if let Ok(v) = validate(imported.recipe.clone()) {
        imported.recipe = v.recipe;
    }
    Ok(Some(imported))
}

/// The family's starting settings, then the checkpoint's usual ones.
fn usual_settings(recipe: &mut Recipe, usual: Option<&picasso_domain::Tuning>) {
    if let Some(family) = recipe.checkpoint.as_ref().and_then(|c| c.family) {
        let caps = family.capabilities();
        let (d, size) = (caps.defaults, caps.native_sizes[0]);
        let s = &mut recipe.sampling;
        (s.steps, s.sampler, s.scheduler) = (d.steps, d.sampler, d.scheduler);
        (s.cfg, s.guidance, s.clip_skip) = (d.cfg, d.guidance, None);
        (s.width, s.height) = (size.width, size.height);
    }
    if let Some(t) = usual {
        recipe.apply_tuning(t, true);
    }
}

/// Imports A1111 / Forge `parameters` text, e.g. from a PNG. Files are
/// identified on Civitai by their hashes.
pub async fn import_infotext<A: CivitaiApi>(
    api: &A,
    text: &str,
    size: Option<(u32, u32)>,
) -> Result<Imported, ImportError> {
    let item = ImageItem {
        id: 0,
        url: None,
        width: size.map(|s| s.0),
        height: size.map(|s| s.1),
        base_model: None,
        created_at: None,
        meta: Some(parse_infotext(text)),
        model_version_ids: Vec::new(),
    };
    let mut imported = complete(api, &item, None)
        .await?
        .ok_or(ImportError::UnreadableParameters)?;
    if let Some(source) = imported.recipe.source.as_mut() {
        source.kind = SourceKind::Png;
        source.image_id = None;
    }
    Ok(imported)
}

/// Draft → resolve → assemble → validate; `None` without metadata.
async fn complete<A: CivitaiApi>(
    api: &A,
    item: &ImageItem,
    url: Option<&str>,
) -> Result<Option<Imported>, ImportError> {
    let Some(d) = draft(item, url) else {
        return Ok(None);
    };
    let mut notes = d.notes;
    let mut resources = resolve_all(api, d.pending, &mut notes).await;
    let image_id = Some(item.id).filter(|id| *id != 0);
    find_by_name(api, image_id, &mut resources).await;
    let mut recipe = d.recipe;
    assemble(&mut recipe, &resources, &mut notes);
    fill_checkpoint_family(
        &mut recipe,
        item.base_model.as_deref(),
        &resources,
        &mut notes,
    );
    civitai_flux_guidance(&mut recipe);

    let (recipe, warnings) = match validate(recipe.clone()) {
        Ok(v) => (v.recipe, v.warnings),
        Err(ValidationError::NoCheckpoint) => {
            notes.push(ImportNote::NoCheckpoint);
            (recipe, Vec::new())
        }
        Err(e) => {
            notes.push(ImportNote::Invalid(e));
            (recipe, Vec::new())
        }
    };
    Ok(Some(Imported {
        recipe,
        resources,
        notes,
        warnings,
    }))
}

fn assemble(recipe: &mut Recipe, resources: &[ResolvedResource], notes: &mut Vec<ImportNote>) {
    let loras = resources.iter().filter(|r| r.kind == ResourceKind::Lora);
    let guessed = guessed_lora_weight(loras.clone().count());
    if loras.clone().any(|r| r.weight.is_none()) {
        notes.push(ImportNote::LoraWeightsGuessed(guessed));
    }
    for r in resources {
        let model = r.model.clone();
        match r.kind {
            ResourceKind::Checkpoint if recipe.checkpoint.is_none() => {
                recipe.checkpoint = Some(model);
            }
            ResourceKind::Checkpoint => notes.push(ImportNote::ExtraCheckpoint(model.name)),
            ResourceKind::Vae => recipe.vae = Some(model),
            ResourceKind::Lora => recipe.loras.push(LoraRef {
                model,
                weight: r.weight.unwrap_or(guessed),
                triggers_added: Vec::new(),
            }),
            ResourceKind::Embedding => recipe.embeddings.push(model),
            // Implied by the checkpoint's family or the hires upscaler name,
            // never stored in recipes.
            ResourceKind::TextEncoder
            | ResourceKind::Upscaler
            | ResourceKind::ControlNet
            | ResourceKind::IpAdapter
            | ResourceKind::PhotoMaker => {}
        }
    }
}

/// Uses the image's base model when the checkpoint itself couldn't be looked
/// up, and reports base models we don't support.
/// Civitai's generator labels Flux guidance "CFG scale" (its sampler runs
/// without CFG), so for a Flux checkpoint that number is the guidance.
fn civitai_flux_guidance(recipe: &mut Recipe) {
    let flux = recipe
        .checkpoint
        .as_ref()
        .is_some_and(|c| c.family.is_some_and(|f| f.capabilities().guidance));
    let by_civitai = recipe
        .source
        .as_ref()
        .is_some_and(|s| s.tool == Tool::Civitai);
    let s = &mut recipe.sampling;
    if flux && by_civitai && s.guidance.is_none() {
        s.guidance = s.cfg.take();
    }
}

fn fill_checkpoint_family(
    recipe: &mut Recipe,
    image_base_model: Option<&str>,
    resources: &[ResolvedResource],
    notes: &mut Vec<ImportNote>,
) {
    let Some(checkpoint) = recipe.checkpoint.as_mut() else {
        return;
    };
    if checkpoint.family.is_some() {
        return;
    }
    let ckpt_base = resources
        .iter()
        .find(|r| r.kind == ResourceKind::Checkpoint)
        .and_then(|r| r.base_model.as_deref());
    let Some(base) = ckpt_base
        .or(image_base_model)
        .or_else(|| add_ons_base_model(resources))
    else {
        return;
    };
    checkpoint.family = ModelFamily::from_civitai_base_model(base);
    if checkpoint.family.is_none() {
        notes.push(ImportNote::UnsupportedBaseModel(base.to_owned()));
    }
}

/// The base model all found add-ons agree on: a checkpoint known only by
/// name is very likely of the same family as its LoRAs.
fn add_ons_base_model(resources: &[ResolvedResource]) -> Option<&str> {
    let mut bases = resources
        .iter()
        .filter(|r| r.kind != ResourceKind::Checkpoint)
        .filter_map(|r| r.base_model.as_deref());
    let first = bases.next()?;
    bases.all(|b| b == first).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_lora_weights_share_a_budget() {
        let weights = [1, 3, 4, 6, 7].map(guessed_lora_weight);
        let want = [1.0, 1.0, 0.75, 0.5, 0.45];
        assert!(
            weights.iter().zip(want).all(|(w, x)| (w - x).abs() < 1e-9),
            "{weights:?}"
        );
    }
}
