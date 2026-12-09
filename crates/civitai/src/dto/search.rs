//! `GET /api/v1/models?query=…` and the image page's resource list.

use serde::Deserialize;

/// One page of a model search.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelsPage {
    /// Matching models.
    #[serde(default)]
    pub items: Vec<ModelHit>,
}

/// A model in search results.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelHit {
    /// Its versions, newest first.
    #[serde(default)]
    pub model_versions: Vec<VersionHit>,
}

/// A version in search results: only what file-name matching needs.
#[derive(Clone, Debug, Deserialize)]
pub struct VersionHit {
    /// Version id.
    pub id: u64,
    /// File names.
    #[serde(default)]
    pub files: Vec<FileHit>,
}

/// A file in search results.
#[derive(Clone, Debug, Deserialize)]
pub struct FileHit {
    /// File name on Civitai.
    pub name: String,
}

/// A model version Civitai shows on an image's page.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LinkedResource {
    /// Version id.
    pub model_version_id: u64,
}
