//! Resumable, verified download of one file.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use picasso_domain::Sha256;
use reqwest::StatusCode;
use sha2::Digest;
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;

use crate::chunks::state_path;
use crate::error::DownloadError;
use crate::fetch::{open, probe, status_error};
use crate::job::{Job, Progress};
use crate::part::{hash_existing, part_path};
use crate::segmented;

/// How often progress is reported at most.
pub(crate) const PROGRESS_EVERY: Duration = Duration::from_millis(250);
/// Connections per file, when the server serves byte ranges.
const CONNECTIONS: usize = 8;
/// Size of the pieces those connections fetch.
const PIECE_SIZE: u64 = 32 * 1024 * 1024;
/// Tries in a row that add no bytes before a dropped connection is an error.
const TRIES: u32 = 5;
/// Wait before the first retry; doubles each time.
const FIRST_WAIT: Duration = Duration::from_secs(1);

/// Downloads files; cheap to clone and share.
#[derive(Clone, Debug)]
pub struct Downloader {
    http: reqwest::Client,
    connections: usize,
    piece_size: u64,
}

impl Downloader {
    /// A downloader with connect and stall timeouts (no total timeout: files are GBs).
    pub fn new() -> Result<Self, DownloadError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("picasso/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            // HTTP/2 would carry every piece over one connection, the very
            // limit the pieces are there to get around.
            .http1_only()
            .build()?;
        Ok(Self {
            http,
            connections: CONNECTIONS,
            piece_size: PIECE_SIZE,
        })
    }

    /// Fetches each file over `connections` connections in pieces of
    /// `piece_size` bytes (default 8 × 32 MiB). Files under two pieces
    /// come over one connection.
    #[must_use]
    pub fn with_pieces(mut self, connections: usize, piece_size: u64) -> Self {
        self.connections = connections.max(1);
        self.piece_size = piece_size.max(1);
        self
    }

    /// Downloads `job` to `job.dest`, resuming `<dest>.part` if present,
    /// and returns the final path once the hash checks out. A dropped
    /// connection or a busy server is retried from where it stopped, until
    /// [`TRIES`] tries in a row add nothing. If a resumed file turns out
    /// corrupt, it starts over once from scratch.
    pub async fn download(
        &self,
        job: &Job,
        mut on_progress: impl FnMut(Progress) + Send,
    ) -> Result<PathBuf, DownloadError> {
        let part = part_path(&job.dest);
        let mut may_restart = part.exists();
        let mut idle = 0;
        let mut reached = 0;
        loop {
            let before = reached;
            let result = self
                .attempt(job, &mut |p: Progress| {
                    reached = reached.max(p.done);
                    on_progress(p);
                })
                .await;
            match result {
                Err(DownloadError::HashMismatch { .. }) if may_restart => {
                    tracing::info!(dest = %job.dest.display(), "resumed file was corrupt, starting over");
                    may_restart = false;
                }
                Err(e) if e.is_transient() => {
                    idle = if reached > before { 1 } else { idle + 1 };
                    if idle >= TRIES {
                        return Err(e);
                    }
                    let wait = FIRST_WAIT * 2u32.pow(idle - 1);
                    tracing::warn!(dest = %job.dest.display(), error = %e, ?wait, "retrying");
                    tokio::time::sleep(wait).await;
                }
                other => return other,
            }
        }
    }

    async fn attempt(
        &self,
        job: &Job,
        on_progress: &mut (impl FnMut(Progress) + Send),
    ) -> Result<PathBuf, DownloadError> {
        let part = part_path(&job.dest);
        if let Some(dir) = job.dest.parent() {
            fs::create_dir_all(dir)
                .await
                .map_err(DownloadError::io(dir))?;
        }
        let source = probe(&self.http, job).await?;
        let hasher = match source.ranged_size {
            Some(total) if total >= 2 * self.piece_size => {
                let shape = (total, self.piece_size, self.connections);
                segmented::fetch(&self.http, source, &part, shape, on_progress).await?;
                hash_part(&part).await?.0
            }
            _ => self.stream(job, &part, on_progress).await?,
        };
        verify(&part, hasher, job.sha256.as_ref()).await?;
        fs::rename(&part, &job.dest)
            .await
            .map_err(DownloadError::io(&job.dest))?;
        Ok(job.dest.clone())
    }

    /// One connection, front to back, appending to (and hashing) any part
    /// file already there.
    async fn stream(
        &self,
        job: &Job,
        part: &Path,
        on_progress: &mut (impl FnMut(Progress) + Send),
    ) -> Result<sha2::Sha256, DownloadError> {
        if state_path(part).exists() {
            // Pieces from a parallel try aren't front to back: start over.
            let _ = fs::remove_file(state_path(part)).await;
            let _ = fs::remove_file(part).await;
        }
        let (mut hasher, mut done) = hash_part(part).await?;
        let mut response = open(&self.http, job, done).await?;
        if done > 0 && response.status() == StatusCode::PARTIAL_CONTENT {
            tracing::info!(dest = %job.dest.display(), from = done, "resuming");
        } else if done > 0 {
            // The server can't resume (or the part is stale): start over.
            tracing::info!(dest = %job.dest.display(), "resume refused, restarting");
            (hasher, done) = (sha2::Sha256::new(), 0);
            if response.status() == StatusCode::RANGE_NOT_SATISFIABLE {
                response = open(&self.http, job, 0).await?;
            }
        }
        if !response.status().is_success() {
            return Err(status_error(&response));
        }

        let total = response.content_length().map(|n| n + done);
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(done > 0)
            .truncate(done == 0)
            .open(part)
            .await
            .map_err(DownloadError::io(part))?;
        let mut last = Instant::now();
        on_progress(Progress { done, total });
        while let Some(chunk) = response.chunk().await? {
            file.write_all(&chunk)
                .await
                .map_err(DownloadError::io(part))?;
            hasher.update(&chunk);
            done += chunk.len() as u64;
            if last.elapsed() >= PROGRESS_EVERY {
                last = Instant::now();
                on_progress(Progress { done, total });
            }
        }
        file.flush().await.map_err(DownloadError::io(part))?;
        on_progress(Progress { done, total });
        Ok(hasher)
    }
}

/// Hash state and length of an existing part file (hashing GBs: off the async threads).
async fn hash_part(part: &Path) -> Result<(sha2::Sha256, u64), DownloadError> {
    let path = part.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut hasher = sha2::Sha256::new();
        let done = hash_existing(&path, &mut hasher)?;
        Ok((hasher, done))
    })
    .await
    .map_err(|e| std::io::Error::other(e.to_string()))
    .and_then(|r| r)
    .map_err(DownloadError::io(part))
}

/// Checks the hash; on mismatch deletes the part so the next try starts clean.
async fn verify(
    part: &Path,
    hasher: sha2::Sha256,
    expected: Option<&Sha256>,
) -> Result<(), DownloadError> {
    let Some(expected) = expected else {
        return Ok(());
    };
    let actual =
        Sha256::parse(&hex::encode(hasher.finalize())).expect("hex-encoded SHA256 is always valid");
    if &actual == expected {
        return Ok(());
    }
    fs::remove_file(part)
        .await
        .map_err(DownloadError::io(part))?;
    let _ = fs::remove_file(state_path(part)).await;
    Err(DownloadError::HashMismatch {
        expected: expected.clone(),
        actual,
    })
}
