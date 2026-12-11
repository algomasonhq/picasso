//! The `generate` tool: pick the base recipe, apply changes, render, and
//! return the images as JPEG previews with the full PNGs' paths.

use std::time::Instant;

use base64::Engine;
use futures_util::{StreamExt, stream};
use picasso_service::domain::Recipe;
use picasso_service::{
    Changed, GenerateReport, RecipeChanges, Service, ServiceError, Upscale, UpscaleMethod,
};
use rmcp::model::ContentBlock;
use serde_json::json;

use crate::params::{GenerateArgs, UpscaleArgs, recipe};
use crate::progress::Reporter;
use crate::server::{PicassoMcp, json};

/// Longest preview side: about what vision models look at anyway.
pub const PREVIEW_SIDE: u32 = 1568;
/// Most images per call.
const MAX_COUNT: u32 = 8;

pub async fn run(
    server: &PicassoMcp,
    args: GenerateArgs,
    progress: &Reporter,
) -> anyhow::Result<Vec<ContentBlock>> {
    let count = args.count.unwrap_or(1).clamp(1, MAX_COUNT);
    let fetch = args.download_missing;
    let mut changes = args.changes(|id| server.service.image_path(id))?;
    let Changed { recipe, mut notes } = base(server, args, &mut changes).await?;
    server.remember(&recipe);
    have_files(server, &recipe, fetch, progress).await?;

    let service = &server.service;
    let jobs: Vec<Recipe> = (0..count)
        .map(|i| {
            let mut r = recipe.clone();
            r.sampling.seed = recipe.sampling.seed.wrapping_add(u64::from(i));
            r
        })
        .collect();
    let started = Instant::now();
    let steps = Steps::default();
    // Collected so the future holds no closure (keeps it `Send` for rmcp).
    let renders: Vec<_> = jobs
        .into_iter()
        .enumerate()
        .map(|(i, job)| {
            let label = if count > 1 {
                format!("[{}/{count}] ", i + 1)
            } else {
                String::new()
            };
            render(service, job, label, &steps, progress)
        })
        .collect();
    let mut renders = stream::iter(renders).buffered(service.parallel_images()?);

    let mut content = Vec::new();
    let mut images = Vec::new();
    while let Some(report) = renders.next().await {
        let report = report?;
        let jpeg = service.preview(&report.path, PREVIEW_SIDE).await?;
        content.push(ContentBlock::image(
            base64::engine::general_purpose::STANDARD.encode(jpeg),
            "image/jpeg",
        ));
        let id = service
            .history(64)
            .await?
            .into_iter()
            .find(|h| h.path == report.path)
            .map(|h| h.id);
        images.push(json!({
            "id": id,
            "path": report.path,
            "video": report.video,
            "seed": report.seed,
            "model_loaded": report.loaded_weights,
        }));
        notes.extend(report.notes);
    }
    notes.dedup();
    content.push(json(&json!({
        "images": images,
        "seconds": (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "recipe": recipe,
        "notes": notes,
    })));
    Ok(content)
}

/// The `upscale` tool: enlarge, then return the preview and path.
pub async fn upscale(
    server: &PicassoMcp,
    args: UpscaleArgs,
    progress: &Reporter,
) -> anyhow::Result<Vec<ContentBlock>> {
    let service = &server.service;
    let method = match (args.detail, args.restore) {
        (_, true) => UpscaleMethod::Restore,
        (true, _) => UpscaleMethod::Detail,
        _ => UpscaleMethod::Sharpen,
    };
    let job = Upscale {
        image: service.image_path(&args.image),
        scale: if args.scale == Some(4) { 4 } else { 2 },
        method,
    };
    let steps = Steps::default();
    let report = service
        .upscale(job, |_| {}, |_| {}, |p| steps.report(progress, p.stage))
        .await?;
    let jpeg = service.preview(&report.path, PREVIEW_SIDE).await?;
    Ok(vec![
        ContentBlock::image(
            base64::engine::general_purpose::STANDARD.encode(jpeg),
            "image/jpeg",
        ),
        json(&json!({ "path": report.path, "notes": report.notes })),
    ])
}

async fn render(
    service: &Service,
    recipe: Recipe,
    label: String,
    steps: &Steps,
    progress: &Reporter,
) -> Result<GenerateReport, ServiceError> {
    service
        .generate(
            &recipe,
            |_| {},
            |p| {
                let detail = if p.total > 0 {
                    format!(" {}/{}", p.completed, p.total)
                } else {
                    String::new()
                };
                steps.report(progress, format!("{label}{}{detail}", p.stage));
            },
        )
        .await
}

/// The recipe to render: the one passed, the session's last one, or a new one.
async fn base(
    server: &PicassoMcp,
    args: GenerateArgs,
    changes: &mut RecipeChanges,
) -> anyhow::Result<Changed> {
    let service = &server.service;
    if let Some(object) = args.recipe {
        let (given, mut notes) = recipe(object)?;
        let mut result = service.change(given, changes).await?;
        notes.append(&mut result.notes);
        result.notes = notes;
        return Ok(result);
    }
    if !args.fresh
        && let Some(last) = server.last_recipe()
    {
        return Ok(service.change(last, changes).await?);
    }
    let (Some(checkpoint), Some(prompt)) = (changes.checkpoint.take(), changes.prompt.take())
    else {
        anyhow::bail!(
            "no recipe yet: pass `checkpoint` and `prompt` (see list_models), \
             a `recipe`, or call import_civitai first"
        );
    };
    Ok(service.new_recipe(&checkpoint, &prompt, changes).await?)
}

/// Counts progress events so the reported number only grows.
#[derive(Debug, Default)]
struct Steps(std::sync::atomic::AtomicU64);

impl Steps {
    fn report(&self, progress: &Reporter, message: String) {
        let n = self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        #[allow(clippy::cast_precision_loss)] // an event count
        progress.send(n as f64, None, message);
    }
}

/// Fails with what's missing (and how to get it) unless every file is on
/// disk, downloading first when `fetch`.
async fn have_files(
    server: &PicassoMcp,
    recipe: &Recipe,
    fetch: bool,
    progress: &Reporter,
) -> anyhow::Result<()> {
    let service = &server.service;
    let mut offer = crate::offers::missing(service, recipe).await?;
    if offer.is_some() && fetch {
        let mut bytes = crate::server::BytesSeen::default();
        service
            .download_missing(recipe, |_| {}, |e| bytes.update(&e, progress))
            .await?;
        offer = crate::offers::missing(service, recipe).await?;
    }
    match offer {
        None => Ok(()),
        Some(offer) => anyhow::bail!(
            "the recipe's files aren't all on disk:\n{}",
            serde_json::to_string_pretty(&offer).unwrap_or_default()
        ),
    }
}
