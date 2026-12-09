//! `GET /api/v1/model-versions/{id}` and `/by-hash/{hash}` response.

use picasso_domain::{ModelFamily, ResourceKind, Sha256};
use serde::{Deserialize, Serialize};

/// A published version of a model, with its files.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelVersion {
    /// Version id.
    pub id: u64,
    /// Parent model id (for `civitai.com/models/{id}` links).
    #[serde(default)]
    pub model_id: Option<u64>,
    /// Version name, e.g. `v17.0`.
    pub name: String,
    /// Civitai base-model label, e.g. `Illustrious`.
    #[serde(default)]
    pub base_model: Option<String>,
    /// Trigger words.
    #[serde(default)]
    pub trained_words: Vec<String>,
    /// The model this version belongs to.
    pub model: ModelSummary,
    /// Downloadable files.
    #[serde(default)]
    pub files: Vec<ModelFile>,
    /// Example images.
    #[serde(default)]
    pub images: Vec<PreviewImage>,
}

/// Parent model info.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSummary {
    /// Model name.
    pub name: String,
    /// Civitai model type, e.g. `Checkpoint`, `LORA`, `TextualInversion`.
    #[serde(rename = "type")]
    pub kind: String,
}

/// One file of a version.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFile {
    /// File name on Civitai (often generic, e.g. `LoRA.safetensors`).
    pub name: String,
    /// Size in KiB.
    #[serde(rename = "sizeKB", default)]
    pub size_kb: f64,
    /// File role, e.g. `Model`, `Negative`, `Training Data`.
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    /// The main file of the version.
    #[serde(default)]
    pub primary: bool,
    /// Hashes by algorithm.
    #[serde(default)]
    pub hashes: FileHashes,
    /// Download URL (`/api/download/models/{versionId}?…`).
    #[serde(default)]
    pub download_url: Option<String>,
}

impl ModelFile {
    /// Parsed SHA256, if Civitai has one.
    #[must_use]
    pub fn sha256(&self) -> Option<Sha256> {
        Sha256::parse(self.hashes.sha256.as_deref()?).ok()
    }
}

/// File hashes; only the ones we use.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct FileHashes {
    /// Full SHA256.
    #[serde(rename = "SHA256", default)]
    pub sha256: Option<String>,
}

/// An example image (or video).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewImage {
    /// Full-size URL.
    #[serde(default)]
    pub url: Option<String>,
    /// `image` or `video`.
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    /// Civitai's 1 (PG) … 32 (XXX) rating.
    #[serde(default)]
    pub nsfw_level: Option<u32>,
    /// Generation data, when the author kept it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl PreviewImage {
    /// URL of a still image resized by Civitai's CDN to `width` pixels;
    /// `None` for videos.
    #[must_use]
    pub fn sized_url(&self, width: u32) -> Option<String> {
        if self.kind.as_deref().is_some_and(|k| k != "image") {
            return None;
        }
        let url = self.url.as_deref()?;
        let resized: Vec<String> = url
            .split('/')
            .map(|seg| {
                if seg == "original=true" || seg.starts_with("width=") {
                    format!("width={width}")
                } else {
                    seg.to_owned()
                }
            })
            .collect();
        Some(resized.join("/"))
    }
}

impl ModelVersion {
    /// The trigger words, without blanks and the placeholders authors type
    /// when there are none ("none", "n/a", "-").
    #[must_use]
    pub fn trigger_words(&self) -> Vec<String> {
        const PLACEHOLDERS: [&str; 5] = ["none", "n/a", "na", "-", "no trigger"];
        self.trained_words
            .iter()
            .map(|w| w.trim())
            .filter(|w| !w.is_empty() && !PLACEHOLDERS.iter().any(|p| w.eq_ignore_ascii_case(p)))
            .map(str::to_owned)
            .collect()
    }

    /// The primary file, or the first model file if none is marked primary.
    #[must_use]
    pub fn primary_file(&self) -> Option<&ModelFile> {
        self.files
            .iter()
            .find(|f| f.primary)
            .or_else(|| {
                self.files
                    .iter()
                    .find(|f| f.kind.as_deref() == Some("Model"))
            })
            .or_else(|| self.files.first())
    }

    /// SHA256 of the primary file.
    #[must_use]
    pub fn sha256(&self) -> Option<Sha256> {
        self.primary_file()?.sha256()
    }

    /// The file with this hash (a version can ship several, e.g. fp16 and fp32).
    #[must_use]
    pub fn file_with_sha256(&self, sha256: &Sha256) -> Option<&ModelFile> {
        self.files
            .iter()
            .find(|f| f.sha256().as_ref() == Some(sha256))
    }

    /// Our family for this version's base model.
    #[must_use]
    pub fn family(&self) -> Option<ModelFamily> {
        ModelFamily::from_civitai_base_model(self.base_model.as_deref()?)
            .map(|f| f.by_name(&self.model.name))
    }

    /// What the file is used for, from Civitai's model type.
    #[must_use]
    pub fn resource_kind(&self) -> Option<ResourceKind> {
        match self.model.kind.to_ascii_lowercase().as_str() {
            "checkpoint" | "diffusionmodel" | "diffusion model" => Some(ResourceKind::Checkpoint),
            "lora" | "locon" | "lycoris" | "dora" => Some(ResourceKind::Lora),
            "textualinversion" => Some(ResourceKind::Embedding),
            "vae" => Some(ResourceKind::Vae),
            _ => None,
        }
    }

    /// Name for people: model name plus version name.
    #[must_use]
    pub fn display_name(&self) -> String {
        format!("{} {}", self.model.name, self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(url: &str, kind: &str) -> PreviewImage {
        PreviewImage {
            url: Some(url.into()),
            kind: Some(kind.into()),
            nsfw_level: None,
            meta: None,
        }
    }

    #[test]
    fn previews_are_resized_by_the_cdn() {
        let original = image(
            "https://image.civitai.com/x/uuid/original=true/1.jpeg",
            "image",
        );
        let sized = image(
            "https://image.civitai.com/x/uuid/width=1024/1.jpeg",
            "image",
        );
        assert_eq!(
            original.sized_url(450).unwrap(),
            "https://image.civitai.com/x/uuid/width=450/1.jpeg"
        );
        assert_eq!(
            sized.sized_url(450).unwrap(),
            "https://image.civitai.com/x/uuid/width=450/1.jpeg"
        );
        assert_eq!(
            image("https://x/original=true/1.mp4", "video").sized_url(450),
            None
        );
    }

    #[test]
    fn placeholder_trigger_words_are_dropped() {
        let version: ModelVersion = serde_json::from_value(serde_json::json!({
            "id": 1,
            "name": "v1",
            "trainedWords": ["None", " neon glow ", "", "N/A"],
            "model": { "name": "m", "type": "LORA" }
        }))
        .unwrap();
        assert_eq!(version.trigger_words(), ["neon glow"]);
    }
}
