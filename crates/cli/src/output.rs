//! Terminal formatting shared by commands.

use picasso_service::domain::Tool;
use picasso_service::{Availability, ImportReport, ResourceStatus, ScanProgress};

/// `6.6 GB`, `218 MB`, `12 KB`.
#[must_use]
#[allow(clippy::cast_precision_loss)] // display only
pub fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit < UNITS.len() - 1 {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// One status line per file, plus a summary of what's missing.
pub fn print_resources(resources: &[ResourceStatus]) {
    let width = resources
        .iter()
        .map(|r| r.name.chars().count())
        .max()
        .unwrap_or(0)
        .min(48);
    for r in resources {
        let status = match &r.availability {
            Availability::Local(path) => format!("✓ on disk   {}", path.display()),
            Availability::Missing => match r.size_bytes {
                Some(size) => format!("↓ missing   {}", human_size(size)),
                None => "↓ missing".to_owned(),
            },
            Availability::Unresolvable => "✗ unknown   (pick a replacement)".to_owned(),
        };
        println!(
            "  {:<12}  {:<width$}  {status}",
            r.kind.as_str(),
            truncate(&r.name, width)
        );
    }
    let missing: Vec<_> = resources
        .iter()
        .filter(|r| r.availability == Availability::Missing)
        .collect();
    let unknown = resources
        .iter()
        .filter(|r| r.availability == Availability::Unresolvable)
        .count();
    if !missing.is_empty() {
        let total: u64 = missing.iter().filter_map(|r| r.size_bytes).sum();
        let size = if total > 0 {
            format!(" ({})", human_size(total))
        } else {
            String::new()
        };
        println!("\n  {} missing{size}", missing.len());
    }
    if unknown > 0 {
        println!("  {unknown} unknown: not on Civitai and not found locally by name");
    }
}

pub fn truncate(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        text.to_owned()
    } else {
        let cut: String = text.chars().take(width.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

/// Prints hashing progress to stderr (one line per file).
#[allow(clippy::needless_pass_by_value)] // used as an owned-progress callback
pub fn print_scan_progress(p: ScanProgress) {
    let name = p
        .path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    eprintln!(
        "  hashing {}/{}  {name} ({})",
        p.current,
        p.total,
        human_size(p.size)
    );
}

/// An import's result: where the recipe went, the source tool, files and notes.
pub fn print_import(what: &str, saved_to: &std::path::Path, report: &ImportReport) {
    let recipe = &report.recipe;
    println!("Imported {what} → {}", saved_to.display());
    if let Some(s) = &recipe.source {
        println!(
            "  made with {} · rng {}",
            tool_label(s.tool),
            recipe.sampling.rng
        );
        if !s.not_reproduced.is_empty() {
            println!("  not reproduced: {}", s.not_reproduced.join(", "));
        }
    }
    println!();
    print_resources(&report.resources);
    if !report.notes.is_empty() {
        println!("\nNotes:");
        for note in &report.notes {
            println!("  - {note}");
        }
    }
}

fn tool_label(tool: Tool) -> &'static str {
    match tool {
        Tool::A1111 => "A1111 / Forge",
        Tool::ComfyUi => "ComfyUI",
        Tool::Civitai => "Civitai's generator",
        Tool::Unknown => "an unknown tool",
    }
}

#[cfg(test)]
mod tests {
    use super::human_size;

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(228_000_000), "228.0 MB");
        assert_eq!(human_size(6_938_000_000), "6.9 GB");
    }
}
