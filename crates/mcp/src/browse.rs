//! Finding and downloading models from Civitai and Hugging Face.

use std::time::Duration;

use futures_util::FutureExt;
use picasso_service::domain::{ModelFamily, ResourceKind};
use picasso_service::{
    Fit, FoundFile, FoundModel, FoundVersion, ModelQuery, ModelSource, SearchSort, Service, Wanted,
};
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, RequestMetaObject};
use rmcp::{Peer, RoleServer, tool, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json as j};
use tokio_util::sync::CancellationToken;

use crate::jobs;
use crate::progress::Reporter;
use crate::server::{BytesSeen, PicassoMcp, json, reply};

/// Kinds of file a search can ask for.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FindKind {
    Checkpoint,
    Lora,
    Embedding,
    Vae,
    Upscaler,
    Controlnet,
}

impl From<FindKind> for ResourceKind {
    fn from(k: FindKind) -> Self {
        match k {
            FindKind::Checkpoint => Self::Checkpoint,
            FindKind::Lora => Self::Lora,
            FindKind::Embedding => Self::Embedding,
            FindKind::Vae => Self::Vae,
            FindKind::Upscaler => Self::Upscaler,
            FindKind::Controlnet => Self::ControlNet,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchArgs {
    /// Words to look for; omit to list the most popular.
    #[serde(default)]
    pub query: String,
    pub kind: Option<FindKind>,
    /// Only models made for this family (e.g. "sdxl", "flux", "z_image_turbo"; see
    /// get_capabilities). Defaults to the session recipe's checkpoint family for
    /// LoRAs, embeddings and ControlNets; "any" turns that off.
    pub family: Option<String>,
    /// A Civitai base-model label, finer than a family (e.g. "Illustrious", "Pony").
    pub base_model: Option<String>,
    /// "civitai" or "huggingface"; both when omitted.
    pub source: Option<String>,
    /// "popular" (default), "newest" or "liked".
    pub sort: Option<String>,
    /// Include adult models (default false).
    #[serde(default)]
    pub nsfw: bool,
    /// Results per source, 1–50 (default 10).
    pub limit: Option<u32>,
    /// `next_page` of a previous search, for more Civitai results.
    pub page: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ModelFilesArgs {
    /// "civitai" or "huggingface".
    pub source: String,
    /// Civitai model id or Hugging Face "owner/name", from search_models.
    pub id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DownloadModelArgs {
    /// "civitai" or "huggingface".
    pub source: String,
    /// Civitai model id or Hugging Face "owner/name".
    pub id: String,
    /// Civitai version id; the newest when omitted.
    pub version: Option<String>,
    /// File name (or part of it); the version's main file when omitted. Needed
    /// for Hugging Face repositories with more than one model file.
    pub file: Option<String>,
    /// What the file is, when the source doesn't say (Hugging Face).
    pub kind: Option<FindKind>,
    /// Seconds to wait before answering with a job id (default 240).
    pub wait_seconds: Option<u64>,
}

fn source(s: &str) -> anyhow::Result<ModelSource> {
    ModelSource::parse(s).ok_or_else(|| anyhow::anyhow!("source is \"civitai\" or \"huggingface\""))
}

fn sort(s: Option<&str>) -> anyhow::Result<SearchSort> {
    Ok(match s.map(str::to_lowercase).as_deref() {
        None | Some("popular" | "downloads") => SearchSort::Popular,
        Some("newest" | "new") => SearchSort::Newest,
        Some("liked" | "rated" | "likes") => SearchSort::Liked,
        Some(other) => anyhow::bail!("sort \"{other}\": use popular, newest or liked"),
    })
}

fn family(s: &str) -> anyhow::Result<ModelFamily> {
    s.parse().map_err(|_| {
        let names: Vec<&str> = ModelFamily::ALL.iter().map(|f| f.as_str()).collect();
        anyhow::anyhow!("unknown family \"{s}\"; one of: {}", names.join(", "))
    })
}

/// Kinds whose files only work with one family.
const fn follows_checkpoint(kind: Option<ResourceKind>) -> bool {
    matches!(
        kind,
        Some(ResourceKind::Lora | ResourceKind::Embedding | ResourceKind::ControlNet)
    )
}

#[tool_router(router = browse_router, vis = "pub(crate)")]
impl PicassoMcp {
    /// Searches Civitai and Hugging Face for models to download, by words,
    /// kind, family and base model. Each find says whether it works with the
    /// session's checkpoint, its licence, and whether it's gated. Then
    /// download_model(source, id).
    #[tool]
    async fn search_models(&self, Parameters(args): Parameters<SearchArgs>) -> CallToolResult {
        reply(
            async {
                let kind = args.kind.map(Into::into);
                let current = self.current_family();
                let family = match args.family.as_deref() {
                    Some("any" | "all") => None,
                    Some(f) => Some(family(f)?),
                    None if follows_checkpoint(kind) && args.base_model.is_none() => current,
                    None => None,
                };
                let query = ModelQuery {
                    text: args.query,
                    kind,
                    family,
                    base_model: args.base_model,
                    source: args.source.as_deref().map(source).transpose()?,
                    sort: sort(args.sort.as_deref())?,
                    nsfw: args.nsfw,
                    limit: args.limit.unwrap_or(10),
                    page: args.page,
                };
                let found = self.service.search_models(&query).await;
                let models: Vec<Value> = found
                    .models
                    .iter()
                    .map(|m| brief(&self.service, m, current))
                    .collect();
                let mut out = j!({ "models": models });
                if let Some(f) = family {
                    out["family"] = j!(f.as_str());
                }
                if let Some(next) = found.next_page {
                    out["next_page"] = j!(next);
                }
                if !found.errors.is_empty() {
                    out["errors"] = j!(found.errors);
                }
                Ok(vec![json(&out)])
            }
            .await,
        )
    }

    /// Every version and file of a found model (Hugging Face: the
    /// repository's model files), with sizes.
    #[tool]
    async fn model_files(&self, Parameters(args): Parameters<ModelFilesArgs>) -> CallToolResult {
        reply(
            async {
                let m = self
                    .service
                    .model_files(source(&args.source)?, &args.id)
                    .await?;
                let current = self.current_family();
                let mut out = brief(&self.service, &m, current);
                out["versions"] = m
                    .versions
                    .iter()
                    .map(|v| full_version(&self.service, v))
                    .collect();
                Ok(vec![json(&out)])
            }
            .await,
        )
    }

    /// Downloads a model found by search_models into the library: checked
    /// against its SHA256, then ready for recipes. Big files take minutes;
    /// after wait_seconds it answers with a job id for wait_job.
    #[tool]
    async fn download_model(
        &self,
        Parameters(args): Parameters<DownloadModelArgs>,
        meta: RequestMetaObject,
        peer: Peer<RoleServer>,
        ct: CancellationToken,
    ) -> CallToolResult {
        let wanted = match self.wanted(&args).await {
            Ok(w) => w,
            Err(e) => return reply(Err(e)),
        };
        let progress = Reporter::start(&meta, peer);
        let wait = args.wait_seconds.map_or(jobs::WAIT, Duration::from_secs);
        let service = self.service.clone();
        let id = self.jobs.start("download_model", progress, move |p| {
            async move {
                let mut bytes = BytesSeen::default();
                let report = service
                    .download_found(wanted, |e| bytes.update(&e, &p))
                    .await?;
                Ok(vec![json(&crate::views::download(&report))])
            }
            .boxed()
        });
        self.answer(&id, wait, &ct).await
    }
}

impl PicassoMcp {
    /// The family of the session recipe's checkpoint.
    fn current_family(&self) -> Option<ModelFamily> {
        self.last_recipe()?.checkpoint?.family
    }

    /// The file `args` asks for.
    async fn wanted(&self, args: &DownloadModelArgs) -> anyhow::Result<Wanted> {
        let src = source(&args.source)?;
        let m = self.service.model_files(src, &args.id).await?;
        let version =
            match &args.version {
                Some(v) => m.versions.iter().find(|x| &x.id == v).ok_or_else(|| {
                    anyhow::anyhow!("{} has no version {v}; see model_files", m.name)
                })?,
                None => m
                    .versions
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("{} has no versions", m.name))?,
            };
        let file = pick_file(&self.service, version, args.file.as_deref())?;
        let kind = args
            .kind
            .map(Into::into)
            .or(m.kind)
            .ok_or_else(|| anyhow::anyhow!("say what it is: kind=\"lora\", \"checkpoint\"…"))?;
        let name = if version.name == "main" || m.versions.len() == 1 {
            m.name.clone()
        } else {
            format!("{} {}", m.name, version.name)
        };
        Ok(Wanted {
            source: src,
            kind,
            name,
            file: file.clone(),
        })
    }
}

fn pick_file<'a>(
    service: &Service,
    version: &'a FoundVersion,
    asked: Option<&str>,
) -> anyhow::Result<&'a FoundFile> {
    let files = &version.files;
    let names = || {
        files
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    match asked {
        Some(a) => {
            let a = a.to_lowercase();
            files
                .iter()
                .find(|f| f.name.to_lowercase() == a)
                .or_else(|| files.iter().find(|f| f.name.to_lowercase().contains(&a)))
                .ok_or_else(|| anyhow::anyhow!("no file \"{a}\"; files: {}", names()))
        }
        None => service
            .file_for_card(files)
            .ok_or_else(|| anyhow::anyhow!("no downloadable model files")),
    }
}

/// A find in a few lines: what it is, whether it fits, what to know first.
fn brief(service: &Service, m: &FoundModel, current: Option<ModelFamily>) -> Value {
    let latest = m.versions.first();
    let made_for = latest.and_then(|v| v.family);
    let fit = Fit::of(m.kind, made_for, current);
    let mut out = j!({
        "source": m.source,
        "id": m.id,
        "name": m.name,
        "kind": m.kind.map(|k| k.to_string()),
        "by": m.creator,
        "downloads": m.downloads,
        "license": m.license.summary(),
        "page": m.page_url,
    });
    if let Some(v) = latest {
        if v.name != "main" {
            out["version"] = j!({"id": v.id, "name": v.name});
        }
        out["base_model"] = j!(v.base_model);
        out["family"] = j!(v.family.map(ModelFamily::as_str));
        if !v.trigger_words.is_empty() {
            out["trigger_words"] = j!(v.trigger_words);
        }
        if let Some(f) = service.file_for_card(&v.files) {
            out["file"] = file_view(service, f);
        }
    }
    if current.is_some() || fit == Fit::Checkpoint {
        out["fits"] = j!(fit.summary(current));
    }
    if m.nsfw {
        out["nsfw"] = j!(true);
    }
    if let Some(g) = &m.gated {
        out["gated"] = j!(g);
    }
    out
}

/// A file with its size and whether it fits this card.
fn file_view(service: &Service, f: &FoundFile) -> Value {
    let mut out = j!({"name": f.name, "size_mb": f.size_bytes.map(|b| b / 1_000_000)});
    match service.fits_card(f) {
        Some(true) => out["fits_card"] = j!(true),
        Some(false) => out["fits_card"] = j!("no: part of it stays in RAM (slower)"),
        None => {}
    }
    out
}

fn full_version(service: &Service, v: &FoundVersion) -> Value {
    let picked = service.file_for_card(&v.files).map(|f| f.name.as_str());
    j!({
        "id": v.id,
        "name": v.name,
        "base_model": v.base_model,
        "family": v.family.map(ModelFamily::as_str),
        "trigger_words": v.trigger_words,
        "files": v.files.iter().map(|f| j!({
            "name": f.name,
            "size_mb": f.size_bytes.map(|b| b / 1_000_000),
            "main": f.primary,
            "for_this_card": picked == Some(f.name.as_str()),
            "fits_card": service.fits_card(f),
            "checkable": f.sha256.is_some(),
        })).collect::<Vec<_>>(),
    })
}
