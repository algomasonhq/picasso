//! `picasso upscale <image>`

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context;
use picasso_service::{Service, Upscale, UpscaleMethod};

use super::generate::{clear_line, show_progress};
use crate::output::print_scan_progress;
use crate::progress::DownloadView;

pub async fn run(
    service: &Service,
    image: PathBuf,
    scale: u32,
    (detail, restore): (bool, bool),
    output: Option<PathBuf>,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let method = match (detail, restore) {
        (_, true) => UpscaleMethod::Restore,
        (true, _) => UpscaleMethod::Detail,
        _ => UpscaleMethod::Sharpen,
    };
    let mut view = DownloadView::default();
    let job = Upscale {
        image,
        scale,
        method,
    };
    let report = service
        .upscale(
            job,
            print_scan_progress,
            |e| view.handle(e),
            |p| show_progress("", &p),
        )
        .await;
    clear_line();
    let report = report?;
    println!(
        "✓ {} ({:.1}s)",
        report.path.display(),
        started.elapsed().as_secs_f64()
    );
    for note in &report.notes {
        println!("  - {note}");
    }
    if let Some(out) = output {
        std::fs::copy(&report.path, &out)
            .with_context(|| format!("cannot write {}", out.display()))?;
        println!("  copied → {}", out.display());
    }
    Ok(())
}
