//! MCP progress notifications from synchronous progress callbacks.
//!
//! Callbacks run on render and download threads and can't await, so they
//! post to a channel; a task forwards to the client, at most a few per second.

use std::time::{Duration, Instant};

use rmcp::model::{ProgressNotificationParam, RequestMetaObject};
use rmcp::{Peer, RoleServer};
use tokio::sync::mpsc;

/// Fewest milliseconds between two notifications.
const INTERVAL: Duration = Duration::from_millis(250);

/// One update: progress so far (only ever grows), total if known, and what is happening.
#[derive(Debug)]
pub struct Update {
    pub progress: f64,
    pub total: Option<f64>,
    pub message: String,
}

/// Sends progress for one tool call, if the client asked for it.
#[derive(Clone, Debug)]
pub struct Reporter {
    tx: Option<mpsc::UnboundedSender<Update>>,
}

impl Reporter {
    /// A reporter for the call `meta` belongs to; silent without a progress token.
    pub fn start(meta: &RequestMetaObject, peer: Peer<RoleServer>) -> Self {
        let Some(token) = meta.get_progress_token() else {
            return Self { tx: None };
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<Update>();
        tokio::spawn(async move {
            let mut last: Option<Instant> = None;
            while let Some(mut update) = rx.recv().await {
                // Skip to the newest queued update.
                while let Ok(newer) = rx.try_recv() {
                    update = newer;
                }
                if last.is_some_and(|t| t.elapsed() < INTERVAL) {
                    continue;
                }
                last = Some(Instant::now());
                let mut param = ProgressNotificationParam::new(token.clone(), update.progress)
                    .with_message(update.message);
                if let Some(total) = update.total {
                    param = param.with_total(total);
                }
                if peer.notify_progress(param).await.is_err() {
                    break;
                }
            }
        });
        Self { tx: Some(tx) }
    }

    /// Queues an update.
    pub fn send(&self, progress: f64, total: Option<f64>, message: impl Into<String>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Update {
                progress,
                total,
                message: message.into(),
            });
        }
    }
}
