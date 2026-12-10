//! Fetches one file as many pieces over several connections at once: one
//! connection is often capped well below the line's speed (CDNs, long routes).

use std::collections::VecDeque;
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::fs::OpenOptions;
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::task::JoinSet;

use crate::chunks::{Chunks, state_path};
use crate::error::DownloadError;
use crate::fetch::{Source, host, piece};
use crate::job::Progress;

/// Tries for one piece before the whole attempt gives up (and is retried).
const PIECE_TRIES: u32 = 4;
/// Wait before a piece's first retry; doubles each time.
const FIRST_WAIT: Duration = Duration::from_millis(500);

/// What the workers share.
struct Shared {
    http: reqwest::Client,
    source: Source,
    part: PathBuf,
    queue: Mutex<VecDeque<usize>>,
    chunks: Mutex<Chunks>,
    done: AtomicU64,
}

/// Fills `part` (`total` bytes) in pieces of `piece_size` over `connections`
/// connections, resuming the pieces its state file says are written.
pub async fn fetch(
    http: &reqwest::Client,
    source: Source,
    part: &Path,
    (total, piece_size, connections): (u64, u64, usize),
    on_progress: &mut (impl FnMut(Progress) + Send),
) -> Result<(), DownloadError> {
    let chunks = prepare(part, total, piece_size).await?;
    let shared = Arc::new(Shared {
        http: http.clone(),
        source,
        part: part.to_path_buf(),
        queue: Mutex::new(chunks.pending().into()),
        done: AtomicU64::new(chunks.done_bytes()),
        chunks: Mutex::new(chunks),
    });
    let mut workers = JoinSet::new();
    for _ in 0..connections {
        workers.spawn(work(shared.clone()));
    }
    let progress = || Progress {
        done: shared.done.load(Ordering::Relaxed),
        total: Some(total),
    };
    on_progress(progress());
    let mut tick = tokio::time::interval(crate::download::PROGRESS_EVERY);
    loop {
        tokio::select! {
            finished = workers.join_next() => match finished {
                None => break,
                Some(Ok(Ok(()))) => {}
                Some(Ok(Err(e))) => return Err(e),
                Some(Err(e)) => return Err(DownloadError::io(part)(std::io::Error::other(e))),
            },
            _ = tick.tick() => on_progress(progress()),
        }
    }
    on_progress(progress());
    let _ = std::fs::remove_file(state_path(part));
    Ok(())
}

/// The saved piece state (or a fresh one), with the part file at full length.
async fn prepare(part: &Path, total: u64, piece_size: u64) -> Result<Chunks, DownloadError> {
    let state = state_path(part);
    let on_disk = tokio::fs::metadata(part).await.map_or(0, |m| m.len());
    let chunks = match Chunks::load(&state, total, piece_size) {
        Some(saved) if on_disk == total => saved,
        // A part written front to back (an older version, or a server that
        // served ranges only later) keeps its whole pieces.
        _ if on_disk <= total && !state.exists() => Chunks::from_prefix(total, piece_size, on_disk),
        _ => Chunks::new(total, piece_size),
    };
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(part)
        .await
        .map_err(DownloadError::io(part))?;
    file.set_len(total).await.map_err(DownloadError::io(part))?;
    chunks.save(&state).map_err(DownloadError::io(&state))?;
    Ok(chunks)
}

/// Takes pieces off the queue until it is empty.
async fn work(shared: Arc<Shared>) -> Result<(), DownloadError> {
    loop {
        let Some(i) = shared.queue.lock().expect("queue lock").pop_front() else {
            return Ok(());
        };
        let (start, end) = shared.chunks.lock().expect("chunks lock").bounds(i);
        let mut tries = 0;
        loop {
            let mut written = 0;
            match fetch_piece(&shared, start, end, &mut written).await {
                Ok(()) => break,
                Err(e) => {
                    shared.done.fetch_sub(written, Ordering::Relaxed);
                    tries += 1;
                    if !e.is_transient() || tries >= PIECE_TRIES {
                        return Err(e);
                    }
                    tracing::debug!(error = %e, start, "retrying piece");
                    tokio::time::sleep(FIRST_WAIT * 2u32.pow(tries - 1)).await;
                }
            }
        }
        let state = state_path(&shared.part);
        let mut chunks = shared.chunks.lock().expect("chunks lock");
        chunks.mark(i);
        chunks.save(&state).map_err(DownloadError::io(&state))?;
    }
}

/// Writes bytes `start..=end` into the part file, counting them as they land.
async fn fetch_piece(
    shared: &Shared,
    start: u64,
    end: u64,
    written: &mut u64,
) -> Result<(), DownloadError> {
    let part = &shared.part;
    let mut response = piece(&shared.http, &shared.source, start, end).await?;
    let mut file = OpenOptions::new()
        .write(true)
        .open(part)
        .await
        .map_err(DownloadError::io(part))?;
    file.seek(SeekFrom::Start(start))
        .await
        .map_err(DownloadError::io(part))?;
    let want = end - start + 1;
    while let Some(chunk) = response.chunk().await? {
        let take = usize::try_from(want - *written)
            .unwrap_or(usize::MAX)
            .min(chunk.len());
        file.write_all(&chunk[..take])
            .await
            .map_err(DownloadError::io(part))?;
        *written += take as u64;
        shared.done.fetch_add(take as u64, Ordering::Relaxed);
    }
    file.flush().await.map_err(DownloadError::io(part))?;
    if *written < want {
        return Err(DownloadError::Short {
            host: host(&shared.source.url),
        });
    }
    Ok(())
}
