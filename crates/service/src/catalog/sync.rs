//! Fills the info cache for local files: one bulk Civitai lookup for the
//! files not seen yet, then a few small preview images per model.

use std::sync::Arc;

use picasso_civitai::{ApiError, CivitaiApi, versions_by_hash};
use picasso_domain::Sha256;
use picasso_downloader::{Downloader, Job};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use super::cache::InfoCache;

/// Example images kept per model.
pub const PREVIEWS: usize = 4;
/// Preview width in pixels (resized by Civitai's CDN).
const PREVIEW_WIDTH: u32 = 450;
/// Preview downloads in flight.
const PREVIEW_PARALLEL: usize = 8;

/// Looks up every hash the cache doesn't know yet and fetches previews.
/// Returns how many files were looked up.
pub async fn sync(
    api: &impl CivitaiApi,
    downloader: &Downloader,
    cache: &InfoCache,
    hashes: Vec<Sha256>,
) -> Result<usize, ApiError> {
    let todo: Vec<Sha256> = {
        let cache = cache.clone();
        tokio::task::spawn_blocking(move || {
            hashes
                .into_iter()
                .filter(|h| cache.needs_lookup(h))
                .collect()
        })
        .await
        .unwrap_or_default()
    };
    if todo.is_empty() {
        return Ok(0);
    }
    let found = versions_by_hash(api, &todo).await?;
    let mut jobs = Vec::new();
    for sha in &todo {
        let version = found.get(sha);
        if let Err(e) = cache.store(sha, version) {
            tracing::warn!("cannot cache model info: {e}");
        }
        let urls = version
            .into_iter()
            .flat_map(|v| &v.images)
            .filter_map(|i| i.sized_url(PREVIEW_WIDTH))
            .take(PREVIEWS);
        for (n, url) in urls.enumerate() {
            let dest = cache.preview_path(sha, n);
            if !dest.exists() {
                jobs.push(Job {
                    url,
                    token: None,
                    dest,
                    sha256: None,
                });
            }
        }
    }
    fetch_previews(downloader, jobs).await;
    Ok(todo.len())
}

/// Best effort: a missing preview only means a placeholder in the browser.
async fn fetch_previews(downloader: &Downloader, jobs: Vec<Job>) {
    let slots = Arc::new(Semaphore::new(PREVIEW_PARALLEL));
    let mut tasks = JoinSet::new();
    for job in jobs {
        let (slots, downloader) = (slots.clone(), downloader.clone());
        tasks.spawn(async move {
            let _slot = slots
                .acquire_owned()
                .await
                .expect("semaphore is never closed");
            if let Err(e) = downloader.download(&job, |_| {}).await {
                tracing::debug!("preview {}: {e}", job.dest.display());
            }
        });
    }
    while tasks.join_next().await.is_some() {}
}
