//! `GET /api/v1/models?query=…` and the image page's resource list.

use serde::Deserialize;
use serde_json::Value;

use super::{ModelFile, PreviewImage};

/// One page of a model search.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelsPage {
    /// Matching models.
    #[serde(default)]
    pub items: Vec<ModelHit>,
    /// Where the next page starts.
    #[serde(default)]
    pub metadata: PageInfo,
}

/// Paging of a search.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PageInfo {
    /// Pass back as `cursor` for the next page.
    #[serde(default)]
    pub next_cursor: Option<Value>,
}

/// A model in search results.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelHit {
    /// Model id.
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub name: String,
    /// Civitai model type, e.g. `Checkpoint`, `LORA`.
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub nsfw: bool,
    #[serde(default)]
    pub creator: Option<Creator>,
    #[serde(default)]
    pub stats: ModelStats,
    /// `None`, or the commercial uses allowed (`Image`, `Rent`, `Sell`, …).
    #[serde(default)]
    pub allow_commercial_use: Value,
    /// `Public`, `EarlyAccess`, `Private`, …
    #[serde(default)]
    pub availability: Option<String>,
    /// Its versions, newest first.
    #[serde(default)]
    pub model_versions: Vec<VersionHit>,
}

/// Who published a model.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Creator {
    #[serde(default)]
    pub username: Option<String>,
}

/// A model's counts.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelStats {
    #[serde(default)]
    pub download_count: u64,
    #[serde(default)]
    pub thumbs_up_count: u64,
}

/// A version in search results.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VersionHit {
    /// Version id.
    pub id: u64,
    #[serde(default)]
    pub name: String,
    /// Civitai base-model label, e.g. `Illustrious`.
    #[serde(default)]
    pub base_model: Option<String>,
    #[serde(default)]
    pub trained_words: Vec<String>,
    /// `Public`, `EarlyAccess`, …
    #[serde(default)]
    pub availability: Option<String>,
    #[serde(default)]
    pub files: Vec<ModelFile>,
    #[serde(default)]
    pub images: Vec<PreviewImage>,
}

/// A model version Civitai shows on an image's page.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LinkedResource {
    /// Version id.
    pub model_version_id: u64,
}
