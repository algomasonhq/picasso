//! `picasso models [--kind K] [--compatible-with recipe.toml]`

use std::path::Path;

use anyhow::Context;
use picasso_service::domain::ResourceKind;
use picasso_service::{ModelFilter, Service};

use super::recipe_file;
use crate::output::{human_size, print_scan_progress, truncate};

pub async fn run(
    service: &Service,
    kind: Option<ResourceKind>,
    compatible_with: Option<&Path>,
) -> anyhow::Result<()> {
    let family = match compatible_with {
        Some(path) => Some(
            recipe_file::load(path)?
                .checkpoint
                .and_then(|c| c.family)
                .with_context(|| format!("{}: checkpoint family unknown", path.display()))?,
        ),
        None => None,
    };
    let models = service
        .models(ModelFilter { kind, family }, print_scan_progress)
        .await?;
    if models.is_empty() {
        println!("No models found. Check the folders in your config, or run `picasso download`.");
        return Ok(());
    }
    for m in &models {
        let base = m.base_model.as_deref().unwrap_or("?");
        let triggers = if m.trained_words.is_empty() {
            String::new()
        } else {
            format!("  triggers: {}", truncate(&m.trained_words.join(", "), 60))
        };
        println!(
            "  {:<12}  {:<48}  {:<14}  {:>9}{triggers}",
            m.kind.as_str(),
            truncate(&m.name, 48),
            truncate(base, 14),
            human_size(m.size_bytes),
        );
    }
    println!("\n  {} models", models.len());
    Ok(())
}
