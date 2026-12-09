//! Reading recipe files given on the command line.

use std::path::Path;

use anyhow::{Context, bail};
use picasso_service::domain::Recipe;

/// Reads and parses a recipe TOML file.
pub fn load(path: &Path) -> anyhow::Result<Recipe> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    Recipe::from_toml(&text).with_context(|| path.display().to_string())
}

/// Writes a new file; an existing one is replaced only with `force`.
pub fn write_new(path: &Path, text: &str, force: bool) -> anyhow::Result<()> {
    if path.exists() && !force {
        bail!(
            "{} already exists (use --force to overwrite)",
            path.display()
        );
    }
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))
}
