//! The Civitai calls the importer needs, as a trait so tests can run offline.

use std::future::Future;

use picasso_domain::{ResourceKind, Sha256};

use crate::dto::{ImageItem, LinkedResource, ModelVersion};

/// A failed Civitai request.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    /// Network or decoding failure.
    #[error("Civitai request failed: {0}")]
    Http(#[from] reqwest::Error),
    /// Non-success status other than 404.
    #[error("Civitai answered HTTP {status} for {path}")]
    Status {
        /// HTTP status code.
        status: u16,
        /// Request path (never includes the token).
        path: String,
    },
}

/// Read access to Civitai. `Ok(None)` means "doesn't exist".
pub trait CivitaiApi: Sync {
    /// One image with its metadata.
    fn image(&self, id: u64) -> impl Future<Output = Result<Option<ImageItem>, ApiError>> + Send;

    /// A model version by id.
    fn model_version(
        &self,
        id: u64,
    ) -> impl Future<Output = Result<Option<ModelVersion>, ApiError>> + Send;

    /// A model version by file hash (SHA256, `AutoV2`, …).
    fn model_version_by_hash(
        &self,
        hash: &str,
    ) -> impl Future<Output = Result<Option<ModelVersion>, ApiError>> + Send;

    /// Versions owning any of these SHA256 hashes (at most [`BULK_LIMIT`] per call).
    /// Unknown hashes are simply absent from the result.
    fn model_versions_by_hashes(
        &self,
        hashes: &[Sha256],
    ) -> impl Future<Output = Result<Vec<ModelVersion>, ApiError>> + Send;

    /// The model versions Civitai links to an image on its page. It finds
    /// some that the metadata names only by file name.
    fn image_resources(
        &self,
        image_id: u64,
    ) -> impl Future<Output = Result<Vec<LinkedResource>, ApiError>> + Send;

    /// Ids of the versions of this kind whose file has this name (ignoring
    /// case and extension), from a model search.
    fn versions_by_file_name(
        &self,
        kind: ResourceKind,
        file_name: &str,
    ) -> impl Future<Output = Result<Vec<u64>, ApiError>> + Send;
}

/// Most hashes Civitai accepts in one bulk lookup.
pub const BULK_LIMIT: usize = 100;
