//! Resumable, verified download of one file.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use picasso_domain::Sha256;
use reqwest::StatusCode;
use sha2::Digest;
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;

use crate::error::DownloadError;
use crate::fetch::{host, open};
use crate::job::{Job, Progress};
use crate::part::{hash_existing, part_path};

/// How often progress is reported at most.
const PROGRESS_EVERY: Duration = Duration::from_millis(250);
/// Tries in a row that add no bytes before a dropped connection is an error.
const TRIES: u32 = 5;
/// Wait before the first retry; doubles each time.
const FIRST_WAIT: Duration = Duration::from_secs(1);

/// Downloads files; cheap to clone and share.
#[derive(Clone, Debug)]
pub struct Downloader {
    http: reqwest::Client,
}

impl Downloader {
    /// A downloader with connect and stall timeouts (no total timeout: files are GBs).
    pub fn new() -> Result<Self, DownloadError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("picasso/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self { http })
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
        loop {
            let before = length(&part).await;
            match self.attempt(job, &mut on_progress).await {
                Err(DownloadError::HashMismatch { .. }) if may_restart => {
                    tracing::info!(dest = %job.dest.display(), "resumed file was corrupt, starting over");
                    may_restart = false;
                }
                Err(e) if e.is_transient() => {
                    idle = if length(&part).await > before {
                        1
                    } else {
                        idle + 1
                    };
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
        let (mut hasher, mut done) = resume_state(&part).await?;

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
            return Err(DownloadError::Status {
                status: response.status().as_u16(),
                host: host(response.url()),
            });
        }

        let total = response.content_length().map(|n| n + done);
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(done > 0)
            .truncate(done == 0)
            .open(&part)
            .await
            .map_err(DownloadError::io(&part))?;
        let mut last = Instant::now();
        on_progress(Progress { done, total });
        while let Some(chunk) = response.chunk().await? {
            file.write_all(&chunk)
                .await
                .map_err(DownloadError::io(&part))?;
            hasher.update(&chunk);
            done += chunk.len() as u64;
            if last.elapsed() >= PROGRESS_EVERY {
                last = Instant::now();
                on_progress(Progress { done, total });
            }
        }
        file.flush().await.map_err(DownloadError::io(&part))?;
        drop(file);
        on_progress(Progress { done, total });

        verify(&part, hasher, job.sha256.as_ref()).await?;
        fs::rename(&part, &job.dest)
            .await
            .map_err(DownloadError::io(&job.dest))?;
        Ok(job.dest.clone())
    }
}

/// Bytes in a part file; 0 when there is none.
async fn length(part: &Path) -> u64 {
    fs::metadata(part).await.map_or(0, |m| m.len())
}

/// Hash state and length of an existing part file (hashing GBs: off the async threads).
async fn resume_state(part: &Path) -> Result<(sha2::Sha256, u64), DownloadError> {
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
    Err(DownloadError::HashMismatch {
        expected: expected.clone(),
        actual,
    })
}
