//! Freeing every GPU before the process exits, whoever ends it.
//!
//! Some exits skip Rust's destructors: on macOS, Cmd+Q ends the process from
//! inside the window's event loop. The GPU backend's own cleanup then finds
//! buffers still in use and aborts, which macOS reports as a crash.
//! [`release_gpus`] lets the exit path free them first.

use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use super::GpuPool;

static LIVE: Mutex<Vec<Weak<GpuPool>>> = Mutex::new(Vec::new());

/// Remembers a started pool so [`release_gpus`] can stop it.
pub(crate) fn track(pool: &Arc<GpuPool>) {
    let mut live = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
    live.retain(|p| p.strong_count() > 0);
    live.push(Arc::downgrade(pool));
}

/// Stops every GPU thread, giving each up to `within` to free its GPU. False
/// if one is still busy (a model mid-load can't be interrupted).
pub fn release_gpus(within: Duration) -> bool {
    let live: Vec<Arc<GpuPool>> = LIVE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    live.iter().all(|pool| pool.stop(within))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_every_live_pool_and_later_jobs_fail() {
        let pool = Arc::new(GpuPool::start(vec![None]).unwrap());
        track(&pool);
        assert!(release_gpus(Duration::from_secs(5)));
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let upscaled = rt.block_on(pool.upscale(
            "missing".into(),
            picasso_engine::Image {
                width: 1,
                height: 1,
                channels: 3,
                pixels: vec![0; 3],
            },
            |_| {},
        ));
        assert!(upscaled.is_err());
    }
}
