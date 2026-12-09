//! `picasso generate <recipe>…`

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, bail};
use futures_util::{StreamExt, stream};
use picasso_service::domain::Recipe;
use picasso_service::{GenerateProgress, Service};

use super::recipe_file;
use crate::args::Overrides;
use crate::output::print_scan_progress;

/// What to make besides the recipes' own settings.
#[derive(Debug)]
pub struct Plan {
    /// Images per recipe; each uses the next seed.
    pub count: u32,
    /// Save the changed recipe here.
    pub save: Option<PathBuf>,
    /// Copy the image here.
    pub output: Option<PathBuf>,
}

/// Renders `count` images per recipe, as many at once as there are cards in use.
pub async fn run(
    service: &Service,
    paths: &[PathBuf],
    overrides: &Overrides,
    plan: Plan,
) -> anyhow::Result<()> {
    let count = plan.count.max(1);
    if plan.output.is_some() && paths.len() * count as usize > 1 {
        bail!("-o/--output takes one image; drop it or render one image");
    }
    if plan.save.is_some() && paths.len() > 1 {
        bail!("--save takes one recipe");
    }
    // Hash new model files once, up front, instead of once per image.
    service.scan(print_scan_progress).await?;
    let changes = overrides.changes();
    let mut jobs = Vec::new();
    for path in paths {
        let edited = service.change(recipe_file::load(path)?, &changes).await?;
        for note in &edited.notes {
            println!("  - {note}");
        }
        let recipe = edited.recipe;
        let first_seed = recipe.sampling.seed;
        if let Some(save) = &plan.save {
            recipe_file::write_new(save, &recipe.to_toml()?, true)?;
            println!("Saved recipe → {}", save.display());
        }
        for i in 0..count {
            let mut r = recipe.clone();
            r.sampling.seed = first_seed.wrapping_add(u64::from(i));
            jobs.push(r);
        }
    }
    let total = jobs.len();
    let parallel = service.parallel_images()?;
    let mut results = stream::iter(jobs.into_iter().enumerate())
        .map(|(i, recipe)| render(service, recipe, i + 1, total))
        .buffered(parallel);
    while let Some(result) = results.next().await {
        let path = result?;
        if let Some(out) = &plan.output {
            std::fs::copy(&path, out).with_context(|| format!("cannot write {}", out.display()))?;
            println!("  copied → {}", out.display());
        }
    }
    Ok(())
}

async fn render(
    service: &Service,
    recipe: Recipe,
    n: usize,
    total: usize,
) -> anyhow::Result<PathBuf> {
    let started = Instant::now();
    let label = if total > 1 {
        format!("[{n}/{total}] ")
    } else {
        String::new()
    };
    let report = service
        .generate(&recipe, |_| {}, |p| show_progress(&label, &p))
        .await;
    clear_line();
    let report = report?;
    let warm = if report.loaded_weights {
        "loaded model"
    } else {
        "model already loaded"
    };
    println!(
        "✓ {label}{} (seed {}, {:.1}s, {warm})",
        report.path.display(),
        report.seed,
        started.elapsed().as_secs_f64()
    );
    if let Some(video) = &report.video {
        println!("  video → {}", video.display());
    }
    for note in &report.notes {
        println!("  - {note}");
    }
    Ok(report.path)
}

pub(crate) fn show_progress(label: &str, p: &GenerateProgress) {
    let detail = if p.total > 0 {
        format!(" {}/{}", p.completed, p.total)
    } else {
        String::new()
    };
    eprint!("\r\x1b[K  {label}{}{detail}", p.stage);
    let _ = std::io::stderr().flush();
}

pub(crate) fn clear_line() {
    eprint!("\r\x1b[K");
}
