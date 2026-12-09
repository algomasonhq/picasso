//! Free-form image metadata → typed fields. Tolerant: A1111, Forge, ComfyUI
//! and Civitai's generator all use different keys and number formats.

use serde_json::{Map, Value};

/// Generation settings found in an image's metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerationMeta {
    pub prompt: Option<String>,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    pub steps: Option<u32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub cfg_scale: Option<f64>,
    /// Forge `Distilled CFG Scale` (Flux guidance).
    pub distilled_cfg: Option<f64>,
    pub clip_skip: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// A1111 `Model` (checkpoint name).
    pub model_name: Option<String>,
    /// A1111 `Model hash` (`AutoV2`).
    pub model_hash: Option<String>,
    /// A1111 `VAE` (file name).
    pub vae_name: Option<String>,
    /// A1111-style resource list.
    pub resources: Vec<MetaResource>,
    /// Civitai-matched resources (model-version ids).
    pub civitai_resources: Vec<CivitaiResource>,
    /// A1111 `hashes` map, e.g. `model`, `vae`, `lora:<name>`.
    pub hashes: Map<String, Value>,
    /// Civitai generator workflow, e.g. `txt2img`.
    pub workflow: Option<String>,
    /// Civitai generator family, e.g. `SD1`, `Illustrious`.
    pub ecosystem: Option<String>,
    /// Civitai generator batch size; the seed is the batch's first.
    pub quantity: Option<u32>,
    /// Civitai generator's "enhanced compatibility" switch; it decides the noise.
    pub enhanced_compatibility: Option<bool>,
    /// A1111 `RNG` (written only when not the default GPU noise), e.g. `CPU`.
    pub rng: Option<String>,
    /// Hires-fix settings.
    pub hires: HiresMeta,
    /// Every top-level key, for tool detection and unsupported-feature checks.
    pub keys: Vec<String>,
}

/// One entry of the A1111-style `resources` list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetaResource {
    pub name: Option<String>,
    /// `model`, `lora`, `embed`, …
    pub kind: Option<String>,
    pub hash: Option<String>,
    pub weight: Option<f64>,
}

/// One entry of `civitaiResources`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CivitaiResource {
    /// `checkpoint`, `lora`, `embedding`, `vae`, …
    pub kind: Option<String>,
    pub weight: Option<f64>,
    pub model_version_id: Option<u64>,
}

/// A1111 hires-fix keys.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HiresMeta {
    pub upscaler: Option<String>,
    pub upscale: Option<f64>,
    pub resize: Option<(u32, u32)>,
    pub steps: Option<u32>,
    pub denoise: Option<f64>,
}

/// Keys Civitai adds around the generation data; alone they mean "no metadata".
const BOOKKEEPING_KEYS: [&str; 2] = ["id", "meta"];

impl GenerationMeta {
    /// Parses `meta`; settings may sit at the top or one level down (`meta.meta`).
    /// Returns `None` when there is nothing usable.
    #[must_use]
    pub fn from_value(meta: &Value) -> Option<Self> {
        let outer = meta.as_object()?;
        let m = match outer.get("meta") {
            Some(Value::Object(inner)) if !outer.contains_key("prompt") => inner,
            _ => outer,
        };
        // `{"id": 1, "meta": null}` is how the API says "stripped".
        if m.keys().all(|k| BOOKKEEPING_KEYS.contains(&k.as_str())) {
            return None;
        }
        let (width, height) = size(m);
        Some(Self {
            prompt: text(m, &["prompt"]),
            negative_prompt: text(m, &["negativePrompt"]),
            seed: int(m, &["seed"]),
            steps: int(m, &["steps"]).and_then(|v| u32::try_from(v).ok()),
            sampler: text(m, &["sampler", "sampler_name"]),
            scheduler: text(m, &["scheduler", "Schedule type", "Scheduler type"]),
            cfg_scale: number(m, &["cfgScale", "cfg"]),
            distilled_cfg: number(m, &["Distilled CFG Scale", "distilledCfgScale", "guidance"]),
            clip_skip: int(m, &["clipSkip", "Clip skip"]).and_then(|v| u32::try_from(v).ok()),
            width,
            height,
            model_name: text(m, &["Model"]),
            model_hash: text(m, &["Model hash"]),
            vae_name: text(m, &["VAE"]),
            resources: [
                list(m, "resources", meta_resource),
                list(m, "additionalResources", meta_resource),
            ]
            .concat(),
            civitai_resources: list(m, "civitaiResources", civitai_resource),
            hashes: m
                .get("hashes")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            workflow: text(m, &["workflow"]),
            ecosystem: text(m, &["ecosystem"]),
            quantity: int(m, &["quantity"]).and_then(|v| u32::try_from(v).ok()),
            enhanced_compatibility: m.get("enhancedCompatibility").and_then(Value::as_bool),
            rng: text(m, &["RNG"]),
            hires: hires(m),
            keys: m.keys().cloned().collect(),
        })
    }

    /// True if the metadata has a key with this exact name.
    #[must_use]
    pub fn has_key(&self, key: &str) -> bool {
        self.keys.iter().any(|k| k == key)
    }
}

fn first<'a>(m: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| m.get(*k)).filter(|v| !v.is_null())
}

fn text(m: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    match first(m, keys)? {
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// A number that may be written as a JSON number or a numeric string.
fn number(m: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    as_number(first(m, keys)?)
}

fn as_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// A non-negative integer that may be written as a number or a string.
fn int(m: &Map<String, Value>, keys: &[&str]) -> Option<u64> {
    as_int(first(m, keys)?)
}

fn as_int(v: &Value) -> Option<u64> {
    match v {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Parses `832x1216`.
pub(crate) fn parse_dimensions(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X', '×'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

fn size(m: &Map<String, Value>) -> (Option<u32>, Option<u32>) {
    let w = int(m, &["width"]).and_then(|v| u32::try_from(v).ok());
    let h = int(m, &["height"]).and_then(|v| u32::try_from(v).ok());
    if w.is_some() && h.is_some() {
        return (w, h);
    }
    match text(m, &["Size"]).as_deref().and_then(parse_dimensions) {
        Some((w, h)) => (Some(w), Some(h)),
        None => (w, h),
    }
}

fn list<T>(m: &Map<String, Value>, key: &str, parse: fn(&Map<String, Value>) -> T) -> Vec<T> {
    m.get(key)
        .and_then(Value::as_array)
        .map_or_default(|items| {
            items
                .iter()
                .filter_map(Value::as_object)
                .map(parse)
                .collect()
        })
}

fn meta_resource(r: &Map<String, Value>) -> MetaResource {
    MetaResource {
        name: text(r, &["name"]).map(|n| file_name(&n).to_owned()),
        kind: text(r, &["type"]),
        hash: text(r, &["hash"]),
        weight: number(r, &["weight", "strength"]),
    }
}

/// The last part of a path, with `/` or `\` separators: ComfyUI writes
/// model sub-folders into names, e.g. `styles\foo.safetensors`.
fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn civitai_resource(r: &Map<String, Value>) -> CivitaiResource {
    CivitaiResource {
        kind: text(r, &["type"]),
        weight: number(r, &["weight", "strength"]),
        model_version_id: int(r, &["modelVersionId"]),
    }
}

fn hires(m: &Map<String, Value>) -> HiresMeta {
    HiresMeta {
        upscaler: text(m, &["Hires upscaler"]),
        upscale: number(m, &["Hires upscale"]),
        resize: text(m, &["Hires resize"])
            .as_deref()
            .and_then(parse_dimensions),
        steps: int(m, &["Hires steps"]).and_then(|v| u32::try_from(v).ok()),
        denoise: number(m, &["Denoising strength"]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn comfyui_additional_resources_are_read_without_their_folder() {
        let m = GenerationMeta::from_value(&json!({
            "prompt": "x",
            "additionalResources": [{"name": "text\\detail5.safetensors", "type": "lora", "strength": 0.6}]
        }))
        .unwrap();
        let r = &m.resources[0];
        assert_eq!(r.name.as_deref(), Some("detail5.safetensors"));
        assert_eq!((r.kind.as_deref(), r.weight), (Some("lora"), Some(0.6)));
    }

    #[test]
    fn id_only_wrapper_means_no_metadata() {
        assert!(GenerationMeta::from_value(&json!({"id": 1, "meta": null})).is_none());
        assert!(GenerationMeta::from_value(&json!({})).is_none());
    }

    #[test]
    fn reads_nested_meta_and_string_numbers() {
        let v = json!({"id": 1, "meta": {
            "prompt": "a cat", "seed": "42", "steps": 25, "cfgScale": "4.5",
            "Size": "832x1216", "Hires steps": "15", "Hires resize": "2048x2048"
        }});
        let m = GenerationMeta::from_value(&v).unwrap();
        assert_eq!(m.prompt.as_deref(), Some("a cat"));
        assert_eq!(
            (m.seed, m.steps, m.cfg_scale),
            (Some(42), Some(25), Some(4.5))
        );
        assert_eq!((m.width, m.height), (Some(832), Some(1216)));
        assert_eq!(
            (m.hires.steps, m.hires.resize),
            (Some(15), Some((2048, 2048)))
        );
    }

    #[test]
    fn reads_generator_batch_and_forge_flux_guidance() {
        let v = json!({"prompt": "x", "cfgScale": 1, "Distilled CFG Scale": "3.5",
            "quantity": 4, "ecosystem": "SD1"});
        let m = GenerationMeta::from_value(&v).unwrap();
        assert_eq!((m.cfg_scale, m.distilled_cfg), (Some(1.0), Some(3.5)));
        assert_eq!((m.quantity, m.ecosystem.as_deref()), (Some(4), Some("SD1")));
    }

    #[test]
    fn empty_meta_is_none() {
        assert!(GenerationMeta::from_value(&json!({})).is_none());
        assert!(GenerationMeta::from_value(&json!(null)).is_none());
    }
}
