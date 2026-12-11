//! The MCP tools. Each one is a thin call into the service; state is the
//! session's last recipe, so "make it brighter" can change it.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::FutureExt;

use picasso_service::domain::{Recipe, ResourceKind};
use picasso_service::{DownloadEvent, ModelFilter, Service};
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, RequestMetaObject, ServerCapabilities,
    ServerConfig,
};
use rmcp::{Peer, RoleServer, ServerHandler, tool, tool_handler, tool_router};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::jobs::{self, Jobs, Waited};
use crate::params::{
    CheckpointArgs, DownloadArgs, GenerateArgs, GetRecipeArgs, HistoryArgs, ImportArgs, JobArgs,
    ListModelsArgs, PreviewMaskArgs, UpscaleArgs, WaitJobArgs, recipe,
};
use crate::progress::Reporter;
use crate::views;

const INSTRUCTIONS: &str = "Picasso renders images on the local GPU from recipes \
(prompt, checkpoint, LoRAs, settings). Reproduce a Civitai image: import_civitai(url) → \
download_missing() → generate(). Find new models: search_models(query, kind) → \
download_model(source, id). New image: list_models(kind=\"checkpoint\") → \
get_capabilities(checkpoint) → generate(checkpoint, prompt). Then tweak: generate with only \
the fields to change (prompt, seed=\"random\", loras…) changes the last recipe. Images are \
saved as PNG with the recipe inside; history() lists them, get_recipe(id) reloads one. \
Change a picture: generate(start_image=id, strength) redraws it; inpaint with mask_shapes \
(boxes, ellipses, sides, as 0–1 shares; check with preview_mask first) or a mask file, or extend \
(outpaint). upscale(id) makes it bigger. Long renders (videos, batches) return a job id after \
wait_seconds (default 240): call wait_job(job) for the result; list_jobs, job_status and \
cancel_job manage them.";

/// One MCP session.
#[derive(Clone, Debug)]
pub struct PicassoMcp {
    pub(crate) service: Arc<Service>,
    /// The recipe the session last imported, loaded or rendered.
    pub(crate) last: Arc<Mutex<Option<Recipe>>>,
    /// Renders running or done, shared by every session of this process.
    pub(crate) jobs: Arc<Jobs>,
    tool_router: ToolRouter<Self>,
}

type ToolResult = CallToolResult;

/// A tool's answer: its content, or the error as text for the LLM to read.
pub(crate) fn reply(result: anyhow::Result<Vec<ContentBlock>>) -> ToolResult {
    match result {
        Ok(content) => CallToolResult::success(content),
        Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("{e:#}"))]),
    }
}

/// Runs `work` until it finishes or the client cancels the call (or goes
/// away). Cancelling drops `work`, which stops its downloads and renders.
pub(crate) async fn unless_cancelled(
    ct: &CancellationToken,
    work: impl Future<Output = anyhow::Result<Vec<ContentBlock>>>,
) -> anyhow::Result<Vec<ContentBlock>> {
    tokio::select! {
        result = work => result,
        () = ct.cancelled() => Err(anyhow::anyhow!("cancelled")),
    }
}

pub(crate) fn json(value: &Value) -> ContentBlock {
    ContentBlock::text(serde_json::to_string_pretty(value).unwrap_or_default())
}

#[tool_router]
impl PicassoMcp {
    /// A session on `service`.
    #[must_use]
    pub fn new(service: Arc<Service>) -> Self {
        Self {
            service,
            last: Arc::default(),
            jobs: Jobs::shared(),
            tool_router: Self::tool_router() + Self::browse_router(),
        }
    }

    pub(crate) fn remember(&self, recipe: &Recipe) {
        *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recipe.clone());
    }

    pub(crate) fn last_recipe(&self) -> Option<Recipe> {
        self.last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Which recipe fields a checkpoint's family uses, its native sizes,
    /// default settings, and the valid sampler and scheduler names.
    #[tool]
    async fn get_capabilities(&self, Parameters(args): Parameters<CheckpointArgs>) -> ToolResult {
        reply(
            async {
                let m = self
                    .service
                    .find_model(ResourceKind::Checkpoint, &args.checkpoint, |_| {})
                    .await?;
                let family = m.family.ok_or_else(|| {
                    anyhow::anyhow!("the model family of \"{}\" is unknown", m.name)
                })?;
                let caps = family.capabilities();
                Ok(vec![json(&views::capabilities(&m, family, &caps))])
            }
            .await,
        )
    }

    /// Local models: name, kind, family, size and trigger words (put a
    /// LoRA's trigger words in the prompt).
    #[tool]
    async fn list_models(&self, Parameters(args): Parameters<ListModelsArgs>) -> ToolResult {
        reply(
            async {
                let family = match &args.compatible_with {
                    Some(q) => {
                        self.service
                            .find_model(ResourceKind::Checkpoint, q, |_| {})
                            .await?
                            .family
                    }
                    None => None,
                };
                let filter = ModelFilter {
                    kind: args.kind.map(Into::into),
                    family,
                };
                let models = self.service.models(filter, |_| {}).await?;
                let list: Vec<Value> = models.iter().map(views::model).collect();
                Ok(vec![json(&Value::Array(list))])
            }
            .await,
        )
    }

    /// Imports a Civitai image's prompt, settings and model files as a recipe
    /// (becomes the session's recipe). Lists which files are missing.
    #[tool]
    async fn import_civitai(&self, Parameters(args): Parameters<ImportArgs>) -> ToolResult {
        reply(
            async {
                let report = self.service.import_civitai(&args.url, |_| {}).await?;
                self.remember(&report.recipe);
                Ok(vec![json(&self.imported(&report).await)])
            }
            .await,
        )
    }

    /// Downloads the model files a recipe needs and doesn't have (the
    /// session's recipe by default). Resumes interrupted downloads. Can take
    /// minutes; reports progress.
    #[tool]
    async fn download_missing(
        &self,
        Parameters(args): Parameters<DownloadArgs>,
        meta: RequestMetaObject,
        peer: Peer<RoleServer>,
        ct: CancellationToken,
    ) -> ToolResult {
        let progress = Reporter::start(&meta, peer);
        let work = async {
            let recipe = match args.recipe {
                Some(object) => recipe(object)?.0,
                None => self.last_recipe().ok_or_else(|| {
                    anyhow::anyhow!("no recipe yet: pass one, or call import_civitai first")
                })?,
            };
            let mut bytes = BytesSeen::default();
            let report = self
                .service
                .download_missing(&recipe, |_| {}, |e| bytes.update(&e, &progress))
                .await?;
            Ok(vec![json(&views::download(&report))])
        };
        reply(unless_cancelled(&ct, work).await)
    }

    /// Renders images on the GPU and returns them with their file paths and
    /// the recipe used. Pass a recipe, or only the fields to change on the
    /// session's last recipe, or (fresh) a checkpoint and a prompt.
    #[tool]
    async fn generate(
        &self,
        Parameters(args): Parameters<GenerateArgs>,
        meta: RequestMetaObject,
        peer: Peer<RoleServer>,
        ct: CancellationToken,
    ) -> ToolResult {
        let progress = Reporter::start(&meta, peer);
        let wait = args.wait_seconds.map_or(jobs::WAIT, Duration::from_secs);
        let me = self.clone();
        let id = self.jobs.start("generate", progress, move |p| {
            async move { crate::generate::run(&me, args, &p).await }.boxed()
        });
        self.answer(&id, wait, &ct).await
    }

    /// Makes an image 2× or 4× bigger and saves it as a new PNG (its recipe
    /// kept). `detail` also redraws it lightly with its own recipe.
    #[tool]
    async fn upscale(
        &self,
        Parameters(args): Parameters<UpscaleArgs>,
        meta: RequestMetaObject,
        peer: Peer<RoleServer>,
        ct: CancellationToken,
    ) -> ToolResult {
        let progress = Reporter::start(&meta, peer);
        let wait = args.wait_seconds.map_or(jobs::WAIT, Duration::from_secs);
        let me = self.clone();
        let id = self.jobs.start("upscale", progress, move |p| {
            async move { crate::generate::upscale(&me, args, &p).await }.boxed()
        });
        self.answer(&id, wait, &ct).await
    }

    /// Waits for a job (from `generate` or `upscale`) and returns its result
    /// once done, or its progress if still running after `seconds`.
    #[tool]
    async fn wait_job(
        &self,
        Parameters(args): Parameters<WaitJobArgs>,
        ct: CancellationToken,
    ) -> ToolResult {
        let wait = args.seconds.map_or(jobs::WAIT, Duration::from_secs);
        tokio::select! {
            answer = self.waited(&args.job, wait) => answer,
            () = ct.cancelled() => reply(Err(anyhow::anyhow!("stopped waiting; the job goes on"))),
        }
    }

    /// A job's status and progress, without waiting.
    #[tool]
    async fn job_status(&self, Parameters(args): Parameters<JobArgs>) -> ToolResult {
        reply(
            self.jobs
                .status(&args.job)
                .map(|s| vec![json(&s)])
                .ok_or_else(|| anyhow::anyhow!("no job {}", args.job)),
        )
    }

    /// Stops a running job.
    #[tool]
    async fn cancel_job(&self, Parameters(args): Parameters<JobArgs>) -> ToolResult {
        reply(match self.jobs.cancel(&args.job) {
            Some(true) => Ok(vec![json(
                &serde_json::json!({"job": args.job, "status": "cancelled"}),
            )]),
            Some(false) => Ok(vec![json(
                &serde_json::json!({"job": args.job, "status": "already finished"}),
            )]),
            None => Err(anyhow::anyhow!("no job {}", args.job)),
        })
    }

    /// Jobs of this server, newest first: running ones with their progress.
    #[tool]
    async fn list_jobs(&self) -> ToolResult {
        reply(Ok(vec![json(
            &serde_json::json!({ "jobs": self.jobs.list() }),
        )]))
    }

    /// Recently rendered images, newest first, with their recipes in brief.
    #[tool]
    async fn history(&self, Parameters(args): Parameters<HistoryArgs>) -> ToolResult {
        reply(
            async {
                let items = self
                    .service
                    .history(args.limit.unwrap_or(10).clamp(1, 100))
                    .await?;
                Ok(vec![json(&views::history(&items))])
            }
            .await,
        )
    }

    /// Shows where an inpaint would repaint: the start picture with the mask
    /// tinted red, and the share of the picture it covers. Check shapes here
    /// before `generate`.
    #[tool]
    async fn preview_mask(&self, Parameters(args): Parameters<PreviewMaskArgs>) -> ToolResult {
        reply(
            async {
                let input = args.input(|p| self.service.image_path(p))?;
                let (jpeg, share) = self.service.mask_preview(&input, crate::generate::PREVIEW_SIDE).await?;
                Ok(vec![
                    ContentBlock::image(
                        base64::Engine::encode(&base64::engine::general_purpose::STANDARD, jpeg),
                        "image/jpeg",
                    ),
                    json(&serde_json::json!({ "repainted_share": (share * 1000.0).round() / 1000.0 })),
                ])
            }
            .await,
        )
    }

    /// The full recipe of an image (history id or PNG path; also reads
    /// A1111 / Forge PNGs). It becomes the session's recipe.
    #[tool]
    async fn get_recipe(&self, Parameters(args): Parameters<GetRecipeArgs>) -> ToolResult {
        reply(
            async {
                let path = self.service.image_path(&args.image);
                let report = self.service.import_png(&path, |_| {}).await?;
                self.remember(&report.recipe);
                Ok(vec![json(&self.imported(&report).await)])
            }
            .await,
        )
    }
}

impl PicassoMcp {
    /// An import's view, with what to do about missing files.
    async fn imported(&self, report: &picasso_service::ImportReport) -> Value {
        let mut view = views::import(report);
        if let Some(offer) =
            crate::offers::offer(&self.service, &report.recipe, &report.resources).await
        {
            view["offer"] = offer;
        }
        view
    }

    /// Waits for the job this call started; a client that cancels the call
    /// stops the job too.
    pub(crate) async fn answer(
        &self,
        id: &str,
        wait: Duration,
        ct: &CancellationToken,
    ) -> ToolResult {
        tokio::select! {
            answer = self.waited(id, wait) => answer,
            () = ct.cancelled() => {
                self.jobs.cancel(id);
                reply(Err(anyhow::anyhow!("cancelled")))
            }
        }
    }

    /// The job's result, or its status and how to get the result later.
    async fn waited(&self, id: &str, wait: Duration) -> ToolResult {
        match self.jobs.wait(id, wait).await {
            Waited::Finished(Ok(content)) => reply(Ok(content)),
            Waited::Finished(Err(e)) => reply(Err(anyhow::anyhow!(e))),
            Waited::Pending(mut status) => {
                status["next"] = serde_json::json!(format!(
                    "still working: call wait_job(job=\"{id}\") for the result"
                ));
                reply(Ok(vec![json(&status)]))
            }
        }
    }
}

#[tool_handler(router = self.tool_router)]
#[allow(clippy::unused_async_trait_impl)] // generated by the macro
impl ServerHandler for PicassoMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("picasso", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS.to_owned())
    }
}

/// Bytes downloaded across files, for one growing progress number.
#[derive(Debug, Default)]
pub(crate) struct BytesSeen {
    files: Vec<(String, u64, Option<u64>)>,
}

impl BytesSeen {
    pub(crate) fn update(&mut self, event: &DownloadEvent, progress: &Reporter) {
        match event {
            DownloadEvent::Started { id, name, .. } => {
                if self.files.len() <= *id {
                    self.files.resize(id + 1, (String::new(), 0, None));
                }
                self.files[*id].0.clone_from(name);
            }
            DownloadEvent::Progress { id, done, total } => {
                if let Some(f) = self.files.get_mut(*id) {
                    (f.1, f.2) = (*done, *total);
                }
            }
            DownloadEvent::Finished { .. } => return,
        }
        let done: u64 = self.files.iter().map(|f| f.1).sum();
        let total: Option<u64> = self.files.iter().map(|f| f.2).sum();
        let names: Vec<&str> = self.files.iter().map(|f| f.0.as_str()).collect();
        #[allow(clippy::cast_precision_loss)] // byte counts, shown as progress
        progress.send(
            done as f64,
            total.map(|t| t as f64),
            format!("downloading {}", names.join(", ")),
        );
    }
}
