//! `picasso import-png <file>`

use std::path::{Path, PathBuf};

use picasso_service::Service;

use super::recipe_file::write_new;
use crate::output::{print_import, print_scan_progress};

pub async fn run(
    service: &Service,
    png: &Path,
    output: Option<PathBuf>,
    force: bool,
) -> anyhow::Result<()> {
    let report = service.import_png(png, print_scan_progress).await?;
    let path = output.unwrap_or_else(|| {
        let stem = png
            .file_stem()
            .map_or_else(|| "recipe".into(), |s| s.to_string_lossy());
        PathBuf::from(format!("{stem}.toml"))
    });
    write_new(&path, &report.recipe.to_toml()?, force)?;
    print_import(&png.display().to_string(), &path, &report);
    Ok(())
}
