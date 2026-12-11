//! The GPU queue: one thread per card in use, each owning an engine that
//! keeps its model loaded. Idle threads take the next job, so with two cards
//! two images render at once.
//!
//! Every job carries a [`Ticket`]. Dropping the future that waits for a job
//! cancels it: still queued, it is skipped; rendering, sd.cpp is told to stop.
//! Other jobs are untouched.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use std::path::PathBuf;

use picasso_engine::{
    Canceller, DglInput, Engine, EngineError, Generated, Image, ImageRequest, ModelSetup, Progress,
};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

/// What a GPU thread does for one job.
enum Work {
    Generate(Box<(ModelSetup, ImageRequest)>),
    /// Enlarge with an upscaler model file.
    Upscale(PathBuf, Image),
    /// Run a DGL script with named inputs.
    Script(String, Vec<(String, DglInput)>),
}

struct Job {
    work: Work,
    ticket: Arc<Ticket>,
    progress: tokio_mpsc::UnboundedSender<Progress>,
    done: oneshot::Sender<Result<Generated, EngineError>>,
}

/// One job's cancel state, shared by the waiting future and the GPU thread.
#[derive(Debug, Default)]
struct Ticket {
    cancelled: AtomicBool,
    /// The engine rendering this job, while it does.
    rendering: Mutex<Option<Canceller>>,
}

impl Ticket {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        // Under the lock: the thread can't move on to its next job meanwhile.
        if let Some(engine) = &*self
            .rendering
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            engine.cancel();
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn set_rendering(&self, engine: Option<Canceller>) {
        *self
            .rendering
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = engine;
    }
}

/// Cancels its job when dropped before the job finished.
struct CancelOnDrop(Option<Arc<Ticket>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(ticket) = self.0.take() {
            ticket.cancel();
        }
    }
}

type Queue = Arc<Mutex<mpsc::Receiver<Job>>>;

/// Handle to the GPU threads. Dropping it (or [`GpuPool::stop`]) waits for
/// them to free their GPUs: the GPU backend must be torn down before the
/// process exits.
#[derive(Debug)]
pub struct GpuPool {
    jobs: Mutex<Option<mpsc::Sender<Job>>>,
    threads: Mutex<Vec<thread::JoinHandle<()>>>,
    cancellers: Vec<Canceller>,
    /// Set by `stop`: threads drop queued jobs instead of rendering them.
    stopping: Arc<AtomicBool>,
}

impl GpuPool {
    /// Starts one thread per device (`None` = sd.cpp's choice). Nothing loads
    /// until the first job.
    pub fn start(devices: Vec<Option<String>>) -> std::io::Result<Self> {
        let (jobs, queue) = mpsc::channel::<Job>();
        let queue: Queue = Arc::new(Mutex::new(queue));
        let stopping = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        let mut cancellers = Vec::new();
        for device in devices {
            let engine = Engine::new();
            cancellers.push(engine.canceller());
            let name = format!("gpu-{}", device.as_deref().unwrap_or("auto"));
            let queue = Arc::clone(&queue);
            let stopping = Arc::clone(&stopping);
            threads.push(
                thread::Builder::new()
                    .name(name)
                    .spawn(move || serve(engine, device.as_deref(), &queue, &stopping))?,
            );
        }
        Ok(Self {
            jobs: Mutex::new(Some(jobs)),
            threads: Mutex::new(threads),
            cancellers,
            stopping,
        })
    }

    /// How many images can render at once.
    pub fn width(&self) -> usize {
        self.cancellers.len()
    }

    /// Queues one image and waits for it, reporting progress on the way.
    /// Dropping the returned future cancels the image.
    pub async fn generate(
        &self,
        setup: ModelSetup,
        request: ImageRequest,
        on_progress: impl FnMut(Progress),
    ) -> Result<Generated, EngineError> {
        self.run(Work::Generate(Box::new((setup, request))), on_progress)
            .await
    }

    /// Queues a DGL script and waits for the pictures it makes (at least one).
    pub async fn script(
        &self,
        source: String,
        inputs: Vec<(String, DglInput)>,
        on_progress: impl FnMut(Progress),
    ) -> Result<Generated, EngineError> {
        self.run(Work::Script(source, inputs), on_progress).await
    }

    /// Queues an upscale with the given model file and waits for it.
    pub async fn upscale(
        &self,
        model: PathBuf,
        image: Image,
        on_progress: impl FnMut(Progress),
    ) -> Result<Image, EngineError> {
        let done = self.run(Work::Upscale(model, image), on_progress).await?;
        Ok(done.image)
    }

    async fn run(
        &self,
        work: Work,
        mut on_progress: impl FnMut(Progress),
    ) -> Result<Generated, EngineError> {
        let (progress, mut progress_rx) = tokio_mpsc::unbounded_channel();
        let (done, done_rx) = oneshot::channel();
        let ticket = Arc::new(Ticket::default());
        let job = Job {
            work,
            ticket: Arc::clone(&ticket),
            progress,
            done,
        };
        let sent = self
            .jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            return Err(stopped());
        }
        let mut guard = CancelOnDrop(Some(ticket));
        // The channel closes when the worker drops the finished job.
        while let Some(p) = progress_rx.recv().await {
            on_progress(p);
        }
        let result = done_rx.await.unwrap_or_else(|_| Err(stopped()));
        guard.0 = None;
        result
    }

    /// Stops every image being rendered now (queued ones still run).
    pub fn cancel(&self) {
        self.cancellers.iter().for_each(Canceller::cancel);
    }

    /// Cancels everything, closes the queue and waits up to `within` for the
    /// threads to free their GPUs. False if one is still busy (a model mid-load
    /// can't be interrupted). Later jobs fail at once.
    pub fn stop(&self, within: Duration) -> bool {
        self.stopping.store(true, Ordering::SeqCst);
        self.cancel();
        // Closing the queue ends each thread's loop; they then free their engines.
        self.jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let mut threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
        let deadline = Instant::now().checked_add(within);
        while threads.iter().any(|t| !t.is_finished()) {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
        for thread in threads.drain(..) {
            let _ = thread.join();
        }
        true
    }
}

fn serve(mut engine: Engine, device: Option<&str>, queue: &Queue, stopping: &AtomicBool) {
    let canceller = engine.canceller();
    loop {
        // Only an idle thread waits here; the lock is released before rendering.
        let job = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(mut job) = job else { return };
        // Stopping: the job is dropped, which tells its caller.
        if stopping.load(Ordering::SeqCst) {
            return;
        }
        if job.ticket.is_cancelled() {
            let _ = job.done.send(Err(EngineError::Cancelled));
            continue;
        }
        job.ticket.set_rendering(Some(canceller.clone()));
        let ticket = &job.ticket;
        let progress = &job.progress;
        let on_progress = |p: &Progress| {
            // sd.cpp clears stale cancels when a run starts; a cancel that
            // landed during model loading is repeated here.
            if ticket.is_cancelled() {
                canceller.cancel();
            }
            let _ = progress.send(p.clone());
        };
        let result = match &mut job.work {
            Work::Generate(job) => {
                let (setup, request) = &mut **job;
                setup.device = device.map(str::to_owned);
                engine.generate(setup, request, on_progress)
            }
            Work::Script(source, inputs) => {
                let named: Vec<_> = inputs
                    .iter()
                    .map(|(n, v)| (n.as_str(), v.clone()))
                    .collect();
                engine
                    .run_script(source, &named, on_progress)
                    .map(|images| Generated {
                        image: images.into_iter().next().unwrap_or_else(|| Image {
                            width: 0,
                            height: 0,
                            channels: 3,
                            pixels: Vec::new(),
                        }),
                        clip: None,
                        loaded_weights: false,
                    })
            }
            Work::Upscale(model, image) => {
                engine
                    .upscale(model, image, on_progress)
                    .map(|image| Generated {
                        image,
                        clip: None,
                        loaded_weights: false,
                    })
            }
        };
        job.ticket.set_rendering(None);
        let _ = job.done.send(result);
    }
}

impl Drop for GpuPool {
    fn drop(&mut self) {
        self.stop(Duration::MAX);
    }
}

fn stopped() -> EngineError {
    EngineError::BadResult("the GPU thread stopped".into())
}
