//! `picasso import <url>`

use std::path::PathBuf;

use picasso_service::Service;

use super::recipe_file::write_new;
use crate::output::{print_import, print_scan_progress};

pub async fn run(
    service: &Service,
    url: &str,
    output: Option<PathBuf>,
    force: bool,
) -> anyhow::Result<()> {
    let report = service.import_civitai(url, print_scan_progress).await?;
    let image_id = report
        .recipe
        .source
        .as_ref()
        .and_then(|s| s.image_id)
        .unwrap_or_default();
    let path = output.unwrap_or_else(|| PathBuf::from(format!("recipe-{image_id}.toml")));
    write_new(&path, &report.recipe.to_toml()?, force)?;
    print_import(&format!("image {image_id}"), &path, &report);
    Ok(())
}
