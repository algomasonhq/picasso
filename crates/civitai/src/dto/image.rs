//! `GET /api/v1/images` response.

use serde::Deserialize;

/// One page of images.
#[derive(Clone, Debug, Deserialize)]
pub struct ImagesPage {
    /// Images on this page.
    #[serde(default)]
    pub items: Vec<ImageItem>,
}

/// One image. Only the fields we use are typed; `meta` stays free-form.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageItem {
    /// Image id.
    pub id: u64,
    /// Full-size image URL (on the image CDN, which redirects).
    #[serde(default)]
    pub url: Option<String>,
    /// Image width in pixels.
    #[serde(default)]
    pub width: Option<u32>,
    /// Image height in pixels.
    #[serde(default)]
    pub height: Option<u32>,
    /// Civitai's base-model label, e.g. `Illustrious`.
    #[serde(default)]
    pub base_model: Option<String>,
    /// Upload time, RFC 3339 (`2026-08-22T08:29:05.432Z`).
    #[serde(default)]
    pub created_at: Option<String>,
    /// Generation metadata as uploaded; shape varies by tool.
    #[serde(default)]
    pub meta: Option<serde_json::Value>,
    /// The model versions Civitai lists for the image (also when `meta` was
    /// stripped).
    #[serde(default)]
    pub model_version_ids: Vec<u64>,
}
