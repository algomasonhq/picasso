//! Image metadata → a recipe without resolved files, plus the files to look up.

use picasso_domain::{
    Prompt, RECIPE_VERSION, Recipe, ResourceKind, SIDE_MULTIPLE, SIDE_RANGE, Sampler, Sampling,
    Sha256, Source, SourceKind, model_file_stem,
};

use crate::dto::ImageItem;
use crate::hires::map_hires;
use crate::meta::GenerationMeta;
use crate::note::ImportNote;
use crate::prompt_tags::{LoraTag, extract_lora_tags};
use crate::sampler_names::{SamplerChoice, map_sampler};
use crate::tool_detect::detect_tool;

const DEFAULT_STEPS: u32 = 20;
const DEFAULT_SIDE: u32 = 1024;

/// How to find a referenced file on Civitai.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Civitai model-version id.
    VersionId(u64),
    /// File hash (SHA256 or `AutoV2`).
    Hash(String),
    /// Only a name is known; matched against local files later.
    Name,
}

/// A referenced file not yet identified.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingResource {
    pub kind: ResourceKind,
    pub name: Option<String>,
    pub lookup: Lookup,
    pub weight: Option<f64>,
}

impl PendingResource {
    /// Best available label for messages.
    #[must_use]
    pub fn label(&self) -> String {
        match (&self.name, &self.lookup) {
            (Some(name), _) => name.clone(),
            (None, Lookup::Hash(h)) => h.clone(),
            (None, Lookup::VersionId(id)) => format!("model version {id}"),
            (None, Lookup::Name) => "unnamed".to_owned(),
        }
    }
}

/// A recipe whose files are still to be resolved.
#[derive(Clone, Debug)]
pub struct Draft {
    pub recipe: Recipe,
    pub pending: Vec<PendingResource>,
    pub notes: Vec<ImportNote>,
}

/// Builds a draft from an image; `None` if the image carries no metadata.
#[must_use]
pub fn draft(item: &ImageItem, url: Option<&str>) -> Option<Draft> {
    let meta = GenerationMeta::from_value(item.meta.as_ref()?)?;
    let mut notes = Vec::new();
    let tool = detect_tool(&meta);
    let extracted = extract_lora_tags(meta.prompt.as_deref().unwrap_or_default());
    let (positive, tags) = (extracted.text, extracted.loras);
    if positive.trim().is_empty() {
        notes.push(ImportNote::NoPrompt);
    }
    notes.extend(extracted.skipped.into_iter().map(ImportNote::TagSkipped));
    let width = fit_side(meta.width.or(item.width));
    let height = fit_side(meta.height.or(item.height));
    let (hires, hires_issue) = map_hires(&meta.hires, width);
    let mut not_reproduced: Vec<String> = unsupported_features(&meta);
    not_reproduced.extend(hires_issue);

    let mut recipe = Recipe {
        version: RECIPE_VERSION,
        name: None,
        source: Some(Source {
            kind: SourceKind::Civitai,
            url: url.map(str::to_owned),
            image_id: Some(item.id),
            tool,
            not_reproduced,
            batch: None,
        }),
        checkpoint: None,
        vae: None,
        loras: Vec::new(),
        embeddings: Vec::new(),
        prompt: Prompt {
            positive,
            negative: meta.negative_prompt.clone(),
        },
        sampling: sampling(
            &meta,
            width,
            height,
            rng(&meta, tool, item.base_model.as_deref()),
            &mut notes,
        ),
        hires,
        input: None,
        video: None,
        outlines: None,
        look: None,
        person: None,
    };
    if let (Some(count @ 2..), Some(first)) = (meta.quantity, meta.seed)
        && let Some(source) = &mut recipe.source
    {
        source.batch = Some(picasso_domain::Batch {
            count,
            first_seed: first,
        });
    }
    notes.extend(
        approximate_reason(item, tool)
            .into_iter()
            .map(ImportNote::Approximate),
    );
    let pending = collect_pending(&meta, &tags, &mut notes);
    Some(Draft {
        recipe,
        pending,
        notes,
    })
}

/// Why an image is known not to reproduce exactly, if it is. Both cases were
/// checked by rendering generator images with each noise mode, scheduler and
/// shift.
fn approximate_reason(item: &ImageItem, tool: picasso_domain::Tool) -> Option<&'static str> {
    if tool != picasso_domain::Tool::Civitai {
        return None;
    }
    let year = item
        .created_at
        .as_deref()
        .and_then(|t| t.get(..4))
        .and_then(|y| y.parse::<u32>().ok());
    if year.is_some_and(|y| y < 2025) {
        Some("Civitai's generator worked differently before 2025, and its noise can't be matched")
    } else if item
        .base_model
        .as_deref()
        .is_some_and(|b| matches!(b, "Anima" | "Krea 2 Turbo" | "MOSS Image"))
    {
        Some("Civitai's generator makes this model's noise in a way that can't be matched")
    } else {
        None
    }
}

/// The image's own RNG setting if it names one, else the tool's default.
/// Civitai's generator uses GPU noise when its "enhanced compatibility" is off
/// and CPU noise when it is on (checked by reproducing SD 1.5 and Illustrious
/// images with the switch off and on). Without the switch (Flux and newer families): SD 1.x GPU, others CPU.
fn rng(
    meta: &GenerationMeta,
    tool: picasso_domain::Tool,
    base_model: Option<&str>,
) -> picasso_domain::Rng {
    match meta.rng.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("cpu") => picasso_domain::Rng::Cpu,
        Some("gpu" | "nv") => picasso_domain::Rng::Cuda,
        _ if tool == picasso_domain::Tool::Civitai && meta.enhanced_compatibility == Some(true) => {
            picasso_domain::Rng::Cpu
        }
        _ if tool == picasso_domain::Tool::Civitai
            && meta.enhanced_compatibility == Some(false) =>
        {
            picasso_domain::Rng::Cuda
        }
        _ if tool == picasso_domain::Tool::Civitai
            && meta.ecosystem.as_deref().or(base_model).is_some_and(is_sd1) =>
        {
            picasso_domain::Rng::Cuda
        }
        _ => tool.rng(),
    }
}

/// `SD1` (generator ecosystem) or `SD 1.5`, `SD 1.4`, `SD 1.5 LCM` … (base model).
fn is_sd1(name: &str) -> bool {
    let key: String = name
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    key.starts_with("sd1")
}

/// Rounds a side down to a multiple of 8 within the accepted range.
pub(crate) fn fit_side(side: Option<u32>) -> u32 {
    let s = side
        .unwrap_or(DEFAULT_SIDE)
        .clamp(*SIDE_RANGE.start(), *SIDE_RANGE.end());
    s - s % SIDE_MULTIPLE
}

fn sampling(
    meta: &GenerationMeta,
    width: u32,
    height: u32,
    rng: picasso_domain::Rng,
    notes: &mut Vec<ImportNote>,
) -> Sampling {
    let choice = match meta.sampler.as_deref() {
        Some(name) => {
            let c = map_sampler(name, meta.scheduler.as_deref());
            if !c.exact {
                notes.push(ImportNote::SamplerApproximated {
                    original: original_sampler_name(meta),
                    used: used_sampler_name(c),
                });
            }
            c
        }
        None => SamplerChoice {
            sampler: Sampler::EulerA,
            scheduler: None,
            exact: true,
        },
    };
    let seed = meta.seed.unwrap_or_else(|| {
        notes.push(ImportNote::MissingSetting("seed"));
        0
    });
    let steps = meta.steps.filter(|s| *s > 0).unwrap_or_else(|| {
        notes.push(ImportNote::MissingSetting("steps"));
        DEFAULT_STEPS
    });
    Sampling {
        seed,
        steps,
        sampler: choice.sampler,
        scheduler: choice.scheduler,
        cfg: meta.cfg_scale,
        guidance: meta.distilled_cfg,
        clip_skip: meta.clip_skip,
        rng,
        width,
        height,
    }
}

fn original_sampler_name(meta: &GenerationMeta) -> String {
    match (&meta.sampler, &meta.scheduler) {
        (Some(s), Some(sch)) => format!("{s} / {sch}"),
        (Some(s), None) => s.clone(),
        _ => String::new(),
    }
}

fn used_sampler_name(c: SamplerChoice) -> String {
    match c.scheduler {
        Some(s) => format!("{} / {s}", c.sampler),
        None => c.sampler.to_string(),
    }
}

/// Features in the metadata that this app can't reproduce.
fn unsupported_features(meta: &GenerationMeta) -> Vec<String> {
    let mut out = Vec::new();
    for (prefix, label) in [("ADetailer", "ADetailer"), ("ControlNet", "ControlNet")] {
        if meta.keys.iter().any(|k| k.starts_with(prefix)) {
            out.push(label.to_owned());
        }
    }
    if let Some(w) = meta
        .workflow
        .as_deref()
        .filter(|w| !w.starts_with("txt2img"))
    {
        out.push(format!("Civitai workflow \"{w}\""));
    }
    out
}

pub(crate) fn kind_from_str(text: &str) -> Option<ResourceKind> {
    match text.trim().to_ascii_lowercase().as_str() {
        // Z-Image, Qwen Image and friends ship as bare diffusion models.
        "checkpoint" | "model" | "diffusionmodel" | "diffusion model" | "unet" => {
            Some(ResourceKind::Checkpoint)
        }
        "lora" | "locon" | "lycoris" | "dora" => Some(ResourceKind::Lora),
        "embedding" | "embed" | "textualinversion" | "textual inversion" => {
            Some(ResourceKind::Embedding)
        }
        "vae" => Some(ResourceKind::Vae),
        _ => None,
    }
}

/// The A1111 `hashes` map key for a resource.
fn hash_key(kind: ResourceKind, name: Option<&str>) -> Option<String> {
    match kind {
        ResourceKind::Checkpoint => Some("model".to_owned()),
        ResourceKind::Vae => Some("vae".to_owned()),
        ResourceKind::Lora => name.map(|n| format!("lora:{n}")),
        ResourceKind::Embedding => name.map(|n| format!("embed:{n}")),
        ResourceKind::TextEncoder
        | ResourceKind::Upscaler
        | ResourceKind::ControlNet
        | ResourceKind::IpAdapter
        | ResourceKind::PhotoMaker => None,
    }
}

fn collect_pending(
    meta: &GenerationMeta,
    tags: &[LoraTag],
    notes: &mut Vec<ImportNote>,
) -> Vec<PendingResource> {
    let mut pending = Vec::new();
    if meta.civitai_resources.is_empty() {
        from_a1111(meta, &mut pending, notes);
    } else {
        from_civitai_resources(meta, &mut pending, notes);
    }
    add_prompt_tags(tags, &mut pending);
    pending
}

fn push_unique(pending: &mut Vec<PendingResource>, r: PendingResource) {
    let duplicate = pending.iter().any(|p| {
        p.kind == r.kind
            && match (&p.lookup, &r.lookup) {
                (Lookup::Name, Lookup::Name) => p.name == r.name,
                (a, b) => a == b,
            }
    });
    if !duplicate {
        pending.push(r);
    }
}

fn from_civitai_resources(
    meta: &GenerationMeta,
    pending: &mut Vec<PendingResource>,
    notes: &mut Vec<ImportNote>,
) {
    for r in &meta.civitai_resources {
        let (Some(kind_text), Some(id)) = (r.kind.as_deref(), r.model_version_id) else {
            continue;
        };
        let Some(kind) = kind_from_str(kind_text) else {
            notes.push(ImportNote::UnsupportedResourceType(kind_text.to_owned()));
            continue;
        };
        let weight = r.weight;
        push_unique(
            pending,
            PendingResource {
                kind,
                name: None,
                lookup: Lookup::VersionId(id),
                weight,
            },
        );
    }
}

fn from_a1111(
    meta: &GenerationMeta,
    pending: &mut Vec<PendingResource>,
    notes: &mut Vec<ImportNote>,
) {
    for r in &meta.resources {
        let Some(kind_text) = r.kind.as_deref() else {
            continue;
        };
        let Some(kind) = kind_from_str(kind_text) else {
            notes.push(ImportNote::UnsupportedResourceType(kind_text.to_owned()));
            continue;
        };
        let name = r.name.clone();
        let hash = r
            .hash
            .clone()
            .or_else(|| map_hash(meta, kind, name.as_deref()));
        let lookup = match (hash, &name) {
            (Some(h), _) => Lookup::Hash(h),
            (None, Some(n)) if Sha256::parse(n).is_ok() => Lookup::Hash(n.clone()),
            _ => Lookup::Name,
        };
        push_unique(
            pending,
            PendingResource {
                kind,
                name,
                lookup,
                weight: r.weight,
            },
        );
    }
    if !has_kind(pending, ResourceKind::Checkpoint)
        && (meta.model_hash.is_some() || meta.model_name.is_some())
    {
        let lookup = meta.model_hash.clone().map_or(Lookup::Name, Lookup::Hash);
        let name = meta.model_name.clone();
        pending.push(PendingResource {
            kind: ResourceKind::Checkpoint,
            name,
            lookup,
            weight: None,
        });
    }
    if !has_kind(pending, ResourceKind::Vae)
        && let Some(hash) = map_hash(meta, ResourceKind::Vae, None)
    {
        let name = meta.vae_name.clone();
        pending.push(PendingResource {
            kind: ResourceKind::Vae,
            name,
            lookup: Lookup::Hash(hash),
            weight: None,
        });
    }
}

fn has_kind(pending: &[PendingResource], kind: ResourceKind) -> bool {
    pending.iter().any(|p| p.kind == kind)
}

fn map_hash(meta: &GenerationMeta, kind: ResourceKind, name: Option<&str>) -> Option<String> {
    let key = hash_key(kind, name)?;
    meta.hashes.get(&key)?.as_str().map(str::to_owned)
}

/// Same name, ignoring case and a model-file extension.
pub(crate) fn same_name(a: &str, b: &str) -> bool {
    model_file_stem(a).eq_ignore_ascii_case(model_file_stem(b))
}

fn add_prompt_tags(tags: &[LoraTag], pending: &mut Vec<PendingResource>) {
    for tag in tags {
        let existing = pending.iter_mut().find(|p| {
            p.kind == ResourceKind::Lora
                && p.name.as_deref().is_some_and(|n| same_name(n, &tag.name))
        });
        match existing {
            Some(p) => {
                p.weight.get_or_insert(tag.weight);
            }
            None => pending.push(PendingResource {
                kind: ResourceKind::Lora,
                name: Some(tag.name.clone()),
                lookup: Lookup::Name,
                weight: Some(tag.weight),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sides_are_rounded_into_range() {
        assert_eq!(fit_side(Some(833)), 832);
        assert_eq!(fit_side(Some(10)), 64);
        assert_eq!(fit_side(Some(9000)), 4096);
        assert_eq!(fit_side(None), 1024);
    }

    #[test]
    fn old_generator_and_anima_images_are_marked_approximate() {
        let item = |created: &str, base: &str| ImageItem {
            id: 1,
            url: None,
            width: None,
            height: None,
            base_model: Some(base.to_owned()),
            created_at: Some(created.to_owned()),
            meta: None,
            model_version_ids: Vec::new(),
        };
        let civitai = picasso_domain::Tool::Civitai;
        assert!(approximate_reason(&item("2024-06-01T00:00:00Z", "SDXL 1.0"), civitai).is_some());
        assert!(approximate_reason(&item("2026-08-22T00:00:00Z", "Anima"), civitai).is_some());
        assert!(
            approximate_reason(&item("2026-08-22T00:00:00Z", "Krea 2 Turbo"), civitai).is_some()
        );
        assert!(
            approximate_reason(&item("2026-08-22T00:00:00Z", "Illustrious"), civitai).is_none()
        );
        // Krea 2 itself reproduces; only Turbo doesn't.
        assert!(approximate_reason(&item("2026-08-22T00:00:00Z", "Krea 2"), civitai).is_none());
        let a1111 = picasso_domain::Tool::A1111;
        assert!(approximate_reason(&item("2024-06-01T00:00:00Z", "SDXL 1.0"), a1111).is_none());
    }

    #[test]
    fn names_match_without_extension_or_case() {
        assert!(same_name("brightStar.safetensors", "BrightStar"));
        assert!(!same_name("brightStar", "bright"));
        assert!(same_name(
            "sample-base-v1.0",
            "sample-base-v1.0.safetensors"
        ));
        assert!(!same_name("sample-base-v1.0", "sample-base-v1.1"));
    }
}
