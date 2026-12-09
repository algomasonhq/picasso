//! Runs planned downloads, two at a time, reporting progress as events.

use std::path::PathBuf;
use std::sync::Arc;

use picasso_domain::ResourceKind;
use picasso_downloader::{DownloadError, Downloader};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;

use super::plan::PlannedFile;

/// Files fetched at the same time.
const PARALLEL: usize = 2;

/// What front ends see while downloading. `id` is the file's position in the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadEvent {
    /// A file started (or resumed).
    Started {
        id: usize,
        kind: ResourceKind,
        name: String,
        dest: PathBuf,
    },
    /// Bytes on disk so far.
    Progress {
        id: usize,
        done: u64,
        total: Option<u64>,
    },
    /// A file finished: its path, or why it failed.
    Finished {
        id: usize,
        result: Result<PathBuf, String>,
    },
}

/// Downloads every file; returns each file's result in plan order.
pub async fn run(
    downloader: &Downloader,
    files: &[PlannedFile],
    mut on_event: impl FnMut(DownloadEvent),
) -> Vec<Result<PathBuf, String>> {
    let slots = Arc::new(Semaphore::new(PARALLEL));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut tasks = JoinSet::new();
    for (id, file) in files.iter().enumerate() {
        let (slots, tx, downloader) = (slots.clone(), tx.clone(), downloader.clone());
        let (job, hint) = (file.job.clone(), file.token_hint);
        let started = DownloadEvent::Started {
            id,
            kind: file.kind,
            name: file.name.clone(),
            dest: job.dest.clone(),
        };
        tasks.spawn(async move {
            let _slot = slots
                .acquire_owned()
                .await
                .expect("semaphore is never closed");
            let _ = tx.send(started);
            let progress = |p: picasso_downloader::Progress| {
                let _ = tx.send(DownloadEvent::Progress {
                    id,
                    done: p.done,
                    total: p.total,
                });
            };
            let result = downloader
                .download(&job, progress)
                .await
                .map_err(|e| describe(&e, hint));
            let _ = tx.send(DownloadEvent::Finished {
                id,
                result: result.clone(),
            });
        });
    }
    drop(tx);

    let mut results = vec![Err("not run".to_owned()); files.len()];
    while let Some(event) = rx.recv().await {
        if let DownloadEvent::Finished { id, result } = &event {
            results[*id].clone_from(result);
        }
        on_event(event);
    }
    while let Some(joined) = tasks.join_next().await {
        if let Err(e) = joined {
            tracing::error!("download task failed: {e}");
        }
    }
    results
}

fn describe(error: &DownloadError, token_hint: &str) -> String {
    if error.needs_token() {
        format!("{error}: {token_hint}")
    } else {
        error.to_string()
    }
}
