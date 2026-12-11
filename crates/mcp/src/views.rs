//! Tool outputs as JSON: short keys, sizes in MB, enums as their names.

use picasso_service::domain::{Capabilities, ModelFamily, Recipe, Sampler, Scheduler};
use picasso_service::{
    Availability, DownloadReport, HistoryItem, ImportReport, ModelInfo, Outcome, ResourceStatus,
};
use serde_json::{Value, json};

/// Bytes as megabytes, one decimal.
#[allow(clippy::cast_precision_loss)] // exact below 2^52 tenths of a MB
fn mb(bytes: u64) -> f64 {
    (bytes / 100_000) as f64 / 10.0
}

pub fn model(m: &ModelInfo) -> Value {
    json!({
        "kind": m.kind.as_str(),
        "name": m.name,
        "file": m.path.file_name().map(|f| f.to_string_lossy()),
        "sha256": m.sha256.to_string(),
        "family": m.family.map(ModelFamily::as_str),
        "base_model": m.base_model,
        "size_mb": mb(m.size_bytes),
        "trigger_words": m.trained_words,
    })
}

pub fn capabilities(m: &ModelInfo, family: ModelFamily, caps: &Capabilities) -> Value {
    let d = caps.defaults;
    json!({
        "checkpoint": m.name,
        "family": family.as_str(),
        "fields": {
            "negative_prompt": caps.negative_prompt,
            "cfg": caps.cfg,
            "guidance": caps.guidance,
            "scheduler": caps.scheduler,
            "clip_skip": caps.clip_skip,
            "vae": caps.vae_choice,
            "embeddings": caps.embeddings,
            "loras": true,
            "edit": caps.edit,
            "look": caps.look.is_some(),
            "person": caps.person.is_some(),
            "video": caps.video.is_some(),
            "start_image_required": family.needs_start(),
            "end_image": family.ends_on_picture(),
            "audio": family.takes_audio(),
        },
        "video": caps.video.map(|v| json!({
            "frames": v.frames,
            "fps": v.fps,
            "makes_sound": caps.extra_files.iter().any(|f| f.spec().part == picasso_service::domain::Part::AudioVae),
            "ffmpeg": if picasso_service::ffmpeg().is_some() {
                "installed: any sound file works as audio, and sound goes into the MP4"
            } else {
                "not installed: audio must be WAV, and a clip's sound is saved beside it as WAV"
            },
        })),
        "control_types": caps
            .control
            .map(|set| set.kinds().map(|k| json!({"type": k.as_str(), "give": k.hint()})).collect::<Vec<_>>())
            .unwrap_or_default(),
        "native_sizes": caps.native_sizes.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "defaults": {
            "steps": d.steps,
            "sampler": d.sampler.as_str(),
            "scheduler": d.scheduler.map(Scheduler::as_str),
            "cfg": d.cfg,
            "guidance": d.guidance,
        },
        "samplers": Sampler::ALL.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "schedulers": Scheduler::ALL.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    })
}

pub fn file_status(r: &ResourceStatus) -> Value {
    let status = match r.availability {
        Availability::Local(_) => "on_disk",
        Availability::Missing => "missing (download_missing gets it)",
        Availability::Unresolvable => "unknown (replace it with a local model)",
    };
    json!({
        "kind": r.kind.as_str(),
        "name": r.name,
        "status": status,
        "size_mb": r.size_bytes.map(mb),
    })
}

pub fn import(report: &ImportReport) -> Value {
    json!({
        "recipe": report.recipe,
        "files": report.resources.iter().map(file_status).collect::<Vec<_>>(),
        "notes": report.notes,
    })
}

pub fn download(report: &DownloadReport) -> Value {
    let files: Vec<Value> = report
        .files
        .iter()
        .map(|f| {
            let (result, detail) = match &f.outcome {
                Outcome::Downloaded(p) => ("downloaded", p.display().to_string()),
                Outcome::Failed(e) => ("failed", e.clone()),
                Outcome::Skipped(why) => ("skipped", why.clone()),
            };
            json!({ "kind": f.kind.as_str(), "name": f.name, "result": result, "detail": detail })
        })
        .collect();
    json!({ "complete": report.complete(), "files": files })
}

/// A recipe in a few fields, for lists.
pub fn summary(recipe: &Recipe) -> Value {
    let s = &recipe.sampling;
    json!({
        "prompt": shorten(&recipe.prompt.positive, 160),
        "checkpoint": recipe.checkpoint.as_ref().map(|c| &c.name),
        "loras": recipe.loras.iter().map(|l| format!("{} @ {}", l.model.name, l.weight)).collect::<Vec<_>>(),
        "seed": s.seed,
        "size": format!("{}x{}", s.width, s.height),
    })
}

pub fn history(items: &[HistoryItem]) -> Value {
    items
        .iter()
        .map(|i| {
            json!({
                "id": i.id,
                "path": i.path,
                "recipe": i.recipe.as_ref().map(summary),
            })
        })
        .collect()
}

fn shorten(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &text[..i]),
        None => text.to_owned(),
    }
}
