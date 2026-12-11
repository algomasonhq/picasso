//! Long tool calls as jobs: a render keeps going when the call that started
//! it returns, so a client's time limit never cuts a video short. Callers
//! wait a while, and get a job id to wait on again if it isn't done.

use std::collections::VecDeque;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rmcp::model::ContentBlock;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::progress::{Reporter, Update};

/// Finished jobs kept for `list_jobs` and late waiters.
const KEPT: usize = 50;
/// How long a call waits for its job by default before returning its id.
pub const WAIT: Duration = Duration::from_secs(240);

/// How long one call may wait: `seconds`, at most [`WAIT`]. HTTP sessions
/// drop a call that stays silent for about five minutes.
pub fn wait_for(seconds: Option<u64>) -> Duration {
    seconds.map_or(WAIT, |s| Duration::from_secs(s).min(WAIT))
}

/// Where a job is.
#[derive(Clone, Debug)]
pub enum State {
    Running,
    Done(Vec<ContentBlock>),
    Failed(String),
    Cancelled,
}

impl State {
    const fn name(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Done(_) => "done",
            Self::Failed(_) => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug)]
struct Job {
    id: String,
    tool: &'static str,
    started: Instant,
    ended: Option<Instant>,
    state: State,
    progress: Option<Update>,
    cancel: CancellationToken,
    finished: watch::Receiver<bool>,
}

impl Job {
    fn summary(&self) -> Value {
        let seconds = self.ended.unwrap_or_else(Instant::now) - self.started;
        let mut v = json!({
            "job": self.id,
            "tool": self.tool,
            "status": self.state.name(),
            "seconds": (seconds.as_secs_f64() * 10.0).round() / 10.0,
        });
        if let (State::Running, Some(p)) = (&self.state, &self.progress) {
            v["progress"] = json!({
                "done": p.progress,
                "total": p.total,
                "doing": p.message,
            });
        }
        if let State::Failed(e) = &self.state {
            v["error"] = json!(e);
        }
        v
    }
}

/// Every job of this server process (shared by its sessions).
#[derive(Debug, Default)]
pub struct Jobs {
    list: Mutex<VecDeque<Job>>,
    next: Mutex<u64>,
}

static JOBS: LazyLock<Arc<Jobs>> = LazyLock::new(Arc::default);

/// What a wait found.
pub enum Waited {
    /// Finished: the tool's result, or why it didn't finish.
    Finished(Result<Vec<ContentBlock>, String>),
    /// Still running (or unknown): its status.
    Pending(Value),
}

impl Jobs {
    /// The process's jobs.
    pub fn shared() -> Arc<Self> {
        Arc::clone(&JOBS)
    }

    fn with<T>(&self, f: impl FnOnce(&mut VecDeque<Job>) -> T) -> T {
        f(&mut self.list.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Starts `work` as a job of `tool`, reporting through `progress` as
    /// well; returns its id.
    pub fn start<F>(self: &Arc<Self>, tool: &'static str, progress: Reporter, work: F) -> String
    where
        F: FnOnce(
            Reporter,
        )
            -> futures_util::future::BoxFuture<'static, anyhow::Result<Vec<ContentBlock>>>,
    {
        let id = {
            let mut next = self.next.lock().unwrap_or_else(PoisonError::into_inner);
            *next += 1;
            format!("job-{next}")
        };
        let cancel = CancellationToken::new();
        let (done_tx, done_rx) = watch::channel(false);
        let (tx, mut rx) = mpsc::unbounded_channel::<Update>();
        self.with(|list| {
            list.push_back(Job {
                id: id.clone(),
                tool,
                started: Instant::now(),
                ended: None,
                state: State::Running,
                progress: None,
                cancel: cancel.clone(),
                finished: done_rx,
            });
            trim(list);
        });
        // Keep the newest progress on the job.
        let jobs = Arc::clone(self);
        let job_id = id.clone();
        tokio::spawn(async move {
            while let Some(update) = rx.recv().await {
                jobs.with(|list| {
                    if let Some(job) = list.iter_mut().find(|j| j.id == job_id) {
                        job.progress = Some(update);
                    }
                });
            }
        });
        let jobs = Arc::clone(self);
        let job_id = id.clone();
        let task = work(progress.and(tx));
        tokio::spawn(async move {
            let state = tokio::select! {
                result = task => match result {
                    Ok(content) => State::Done(content),
                    Err(e) => State::Failed(format!("{e:#}")),
                },
                () = cancel.cancelled() => State::Cancelled,
            };
            jobs.with(|list| {
                if let Some(job) = list.iter_mut().find(|j| j.id == job_id) {
                    job.state = state;
                    job.ended = Some(Instant::now());
                }
            });
            let _ = done_tx.send(true);
        });
        id
    }

    /// Waits up to `limit` for the job to finish.
    pub async fn wait(&self, id: &str, limit: Duration) -> Waited {
        let Some(mut finished) =
            self.with(|list| list.iter().find(|j| j.id == id).map(|j| j.finished.clone()))
        else {
            return Waited::Pending(json!({ "job": id, "status": "unknown" }));
        };
        let _ = tokio::time::timeout(limit, finished.wait_for(|done| *done)).await;
        self.with(|list| {
            let Some(job) = list.iter().find(|j| j.id == id) else {
                return Waited::Pending(json!({ "job": id, "status": "unknown" }));
            };
            match &job.state {
                State::Running => Waited::Pending(job.summary()),
                State::Done(content) => Waited::Finished(Ok(content.clone())),
                State::Failed(e) => Waited::Finished(Err(e.clone())),
                State::Cancelled => Waited::Finished(Err("cancelled".to_owned())),
            }
        })
    }

    /// Asks a running job to stop; whether it was running.
    pub fn cancel(&self, id: &str) -> Option<bool> {
        self.with(|list| {
            let job = list.iter().find(|j| j.id == id)?;
            let running = matches!(job.state, State::Running);
            job.cancel.cancel();
            Some(running)
        })
    }

    /// One job's status, if known.
    pub fn status(&self, id: &str) -> Option<Value> {
        self.with(|list| list.iter().find(|j| j.id == id).map(Job::summary))
    }

    /// Every kept job, newest first.
    pub fn list(&self) -> Vec<Value> {
        self.with(|list| list.iter().rev().map(Job::summary).collect())
    }
}

/// Drops the oldest finished jobs beyond `KEPT`.
fn trim(list: &mut VecDeque<Job>) {
    while list.len() > KEPT {
        let Some(i) = list.iter().position(|j| !matches!(j.state, State::Running)) else {
            return;
        };
        list.remove(i);
    }
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt;

    use super::*;

    fn jobs() -> Arc<Jobs> {
        Arc::new(Jobs::default())
    }

    #[tokio::test]
    async fn a_quick_job_is_waited_for() {
        let jobs = jobs();
        let id = jobs.start("generate", Reporter::default(), |_| {
            async { Ok(vec![ContentBlock::text("hi")]) }.boxed()
        });
        let Waited::Finished(Ok(content)) = jobs.wait(&id, Duration::from_secs(5)).await else {
            panic!("not finished");
        };
        assert_eq!(content.len(), 1);
        assert_eq!(jobs.status(&id).unwrap()["status"], "done");
    }

    #[tokio::test]
    async fn a_long_job_returns_its_status_then_cancels() {
        let jobs = jobs();
        let id = jobs.start("generate", Reporter::default(), |progress| {
            async move {
                progress.send(1.0, Some(4.0), "sampling");
                tokio::time::sleep(Duration::from_secs(60)).await;
                Ok(Vec::new())
            }
            .boxed()
        });
        let Waited::Pending(status) = jobs.wait(&id, Duration::from_millis(100)).await else {
            panic!("finished too soon");
        };
        assert_eq!(status["status"], "running");
        assert_eq!(status["progress"]["doing"], "sampling");
        assert_eq!(jobs.cancel(&id), Some(true));
        let Waited::Finished(Err(e)) = jobs.wait(&id, Duration::from_secs(5)).await else {
            panic!("not cancelled");
        };
        assert_eq!(e, "cancelled");
        assert_eq!(jobs.list().len(), 1);
    }
}
