//! `picasso download <recipe>`

use std::path::Path;

use anyhow::bail;
use picasso_service::{Outcome, Service};

use super::recipe_file;
use crate::output::print_scan_progress;
use crate::progress::DownloadView;

pub async fn run(service: &Service, recipe_path: &Path) -> anyhow::Result<()> {
    let recipe = recipe_file::load(recipe_path)?;
    let mut view = DownloadView::default();
    let report = service
        .download_missing(&recipe, print_scan_progress, |e| view.handle(e))
        .await?;

    if report.files.is_empty() {
        println!("Nothing missing.");
        return Ok(());
    }
    // Failures were already shown as they happened; list what wasn't tried.
    for f in &report.files {
        if let Outcome::Skipped(why) = &f.outcome {
            println!("  – skipped  {} {}: {why}", f.kind, f.name);
        }
    }
    if !report.complete() {
        bail!("some files are still missing (failed downloads resume on the next run)");
    }
    println!("All files are on disk.");
    Ok(())
}
