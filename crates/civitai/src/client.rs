//! HTTP implementation of [`CivitaiApi`].

use std::time::Duration;

use picasso_domain::{ResourceKind, Sha256, model_file_stem};
use reqwest::StatusCode;
use serde::de::DeserializeOwned;

use crate::api::{ApiError, CivitaiApi};
use crate::draft::same_name;
use crate::dto::{ImageItem, ImagesPage, LinkedResource, ModelHit, ModelVersion, ModelsPage};

/// Public API base. Links from `.red`/`.green` resolve here too.
pub const DEFAULT_BASE_URL: &str = "https://civitai.com/api/v1";

/// Browsing-level query variants for image lookups, tried in order.
/// Most search results read when finding a file by name.
const SEARCH_LIMIT: &str = "20";

const IMAGE_LEVEL_PARAMS: &[&[(&str, &str)]] = &[&[("browsingLevel", "31")], &[], &[("nsfw", "X")]];

/// Civitai REST client. The token is sent as a Bearer header, never in URLs.
#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    base_url: String,
    token: Option<String>,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("base_url", &self.base_url)
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .finish_non_exhaustive()
    }
}

impl Client {
    /// A client for the public API, optionally authenticated.
    pub fn new(token: Option<String>) -> Result<Self, ApiError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("picasso/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self {
            http,
            base_url: DEFAULT_BASE_URL.to_owned(),
            token: token.filter(|t| !t.trim().is_empty()),
        })
    }

    /// Points the client at another base URL (tests, mirrors).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    async fn post_json<T: DeserializeOwned>(
        &self,
        path: &str,
        body: &impl serde::Serialize,
    ) -> Result<T, ApiError> {
        let mut request = self
            .http
            .post(format!("{}{path}", self.base_url))
            .json(body);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            return Err(ApiError::Status {
                status: status.as_u16(),
                path: path.to_owned(),
            });
        }
        Ok(response.json().await?)
    }

    async fn get_json<T: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<Option<T>, ApiError> {
        self.get_url(&format!("{}{path}", self.base_url), path, query)
            .await
    }

    /// The site's own (tRPC) API, next to the public one: `…/api/trpc`.
    fn trpc_url(&self, procedure: &str) -> String {
        let api = self.base_url.trim_end_matches("/v1");
        format!("{api}/trpc/{procedure}")
    }

    /// `label` names the request in errors; it never includes the token.
    async fn get_url<T: DeserializeOwned>(
        &self,
        url: &str,
        label: &str,
        query: &[(&str, String)],
    ) -> Result<Option<T>, ApiError> {
        let mut request = self.http.get(url).query(query);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await?;
        match response.status() {
            StatusCode::NOT_FOUND => Ok(None),
            s if s.is_success() => Ok(Some(response.json().await?)),
            s => Err(ApiError::Status {
                status: s.as_u16(),
                path: label.to_owned(),
            }),
        }
    }
}

/// A model search: what to send to `GET /models`.
#[derive(Clone, Debug, Default)]
pub struct ModelSearch {
    /// Words to look for; empty = browse.
    pub query: String,
    /// Civitai model types, e.g. `LORA`.
    pub types: Vec<String>,
    /// Civitai base-model labels, e.g. `SDXL 1.0`.
    pub base_models: Vec<String>,
    /// `Most Downloaded`, `Highest Rated` or `Newest`.
    pub sort: String,
    /// Include adult models.
    pub nsfw: bool,
    pub limit: u32,
    /// From the previous page.
    pub cursor: Option<String>,
}

impl Client {
    /// One page of models matching `search`.
    ///
    /// # Errors
    /// The request fails or Civitai answers with an error.
    pub async fn search_models(&self, search: &ModelSearch) -> Result<ModelsPage, ApiError> {
        let mut query = vec![
            ("limit", search.limit.clamp(1, 100).to_string()),
            ("nsfw", search.nsfw.to_string()),
        ];
        if !search.query.trim().is_empty() {
            query.push(("query", search.query.trim().to_owned()));
        }
        if !search.sort.is_empty() {
            query.push(("sort", search.sort.clone()));
        }
        query.extend(search.types.iter().map(|t| ("types", t.clone())));
        query.extend(search.base_models.iter().map(|b| ("baseModels", b.clone())));
        if let Some(cursor) = &search.cursor {
            query.push(("cursor", cursor.clone()));
        }
        Ok(self.get_json("/models", &query).await?.unwrap_or_default())
    }

    /// One model with all its versions.
    ///
    /// # Errors
    /// The request fails or Civitai answers with an error.
    pub async fn model(&self, id: u64) -> Result<Option<ModelHit>, ApiError> {
        self.get_json(&format!("/models/{id}"), &[]).await
    }
}

impl CivitaiApi for Client {
    async fn image(&self, id: u64) -> Result<Option<ImageItem>, ApiError> {
        // Civitai's browsing-level filtering is inconsistent: the same image has
        // appeared only with, then only without, a level parameter. Try each.
        for level in IMAGE_LEVEL_PARAMS {
            let mut query = vec![("imageId", id.to_string()), ("withMeta", "true".to_owned())];
            query.extend(level.iter().map(|(k, v)| (*k, (*v).to_owned())));
            let page: Option<ImagesPage> = self.get_json("/images", &query).await?;
            if let Some(item) = page.and_then(|p| p.items.into_iter().find(|i| i.id == id)) {
                return Ok(Some(item));
            }
        }
        Ok(None)
    }

    async fn model_version(&self, id: u64) -> Result<Option<ModelVersion>, ApiError> {
        self.get_json(&format!("/model-versions/{id}"), &[]).await
    }

    async fn model_version_by_hash(&self, hash: &str) -> Result<Option<ModelVersion>, ApiError> {
        self.get_json(&format!("/model-versions/by-hash/{hash}"), &[])
            .await
    }

    async fn model_versions_by_hashes(
        &self,
        hashes: &[Sha256],
    ) -> Result<Vec<ModelVersion>, ApiError> {
        let body: Vec<&str> = hashes.iter().map(Sha256::as_str).collect();
        self.post_json("/model-versions/by-hash", &body).await
    }

    async fn image_resources(&self, image_id: u64) -> Result<Vec<LinkedResource>, ApiError> {
        let procedure = "image.getGenerationData";
        let input = serde_json::json!({ "json": { "id": image_id } }).to_string();
        let data: Option<serde_json::Value> = self
            .get_url(&self.trpc_url(procedure), procedure, &[("input", input)])
            .await?;
        let resources = data
            .as_ref()
            .and_then(|d| d.pointer("/result/data/json/resources"))
            .cloned()
            .unwrap_or_default();
        Ok(serde_json::from_value(resources).unwrap_or_default())
    }

    async fn versions_by_file_name(
        &self,
        kind: ResourceKind,
        file_name: &str,
    ) -> Result<Vec<u64>, ApiError> {
        let mut query = vec![
            ("query", model_file_stem(file_name).to_owned()),
            ("limit", SEARCH_LIMIT.to_owned()),
            ("nsfw", "true".to_owned()),
        ];
        query.extend(
            search_types(kind)
                .iter()
                .map(|t| ("types", (*t).to_owned())),
        );
        if query.len() == 3 {
            return Ok(Vec::new());
        }
        let page: Option<ModelsPage> = self.get_json("/models", &query).await?;
        let mut ids: Vec<u64> = page
            .unwrap_or_default()
            .items
            .into_iter()
            .flat_map(|m| m.model_versions)
            .filter(|v| v.files.iter().any(|f| same_name(&f.name, file_name)))
            .map(|v| v.id)
            .collect();
        ids.dedup();
        Ok(ids)
    }
}

/// Civitai model types to search for a kind of file.
fn search_types(kind: ResourceKind) -> &'static [&'static str] {
    match kind {
        ResourceKind::Checkpoint => &["Checkpoint"],
        ResourceKind::Lora => &["LORA", "LoCon", "DoRA"],
        ResourceKind::Embedding => &["TextualInversion"],
        ResourceKind::Vae => &["VAE"],
        ResourceKind::Upscaler => &["Upscaler"],
        ResourceKind::ControlNet => &["Controlnet"],
        ResourceKind::TextEncoder | ResourceKind::IpAdapter | ResourceKind::PhotoMaker => &[],
    }
}
