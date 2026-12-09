//! `picasso settings [--models-dir PATH] [--civitai-token T] [--hf-token T]`:
//! show or change settings.
//! (The GUI's Settings screen changes the same file the same way.)

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use picasso_service::domain::ResourceKind;

use crate::config::{self, expand_home};
use crate::config_edit;
use crate::paths::Paths;
use crate::tokens::{self, CIVITAI_ENV, HUGGINGFACE_ENV};

/// What `picasso settings` was asked to change.
pub struct Change {
    pub models_dir: Option<PathBuf>,
    pub civitai_token: Option<String>,
    pub hf_token: Option<String>,
}

pub fn run(config_file: &Path, paths: &Paths, change: Change) -> anyhow::Result<()> {
    config::load_or_create(config_file, paths)?;
    if let Some(dir) = change.models_dir {
        set_models_dir(config_file, paths, dir)?;
    }
    for (key, token) in [
        ("civitai", change.civitai_token),
        ("huggingface", change.hf_token),
    ] {
        if let Some(token) = token {
            config_edit::set(
                config_file,
                &[("tokens", key, toml_edit::value(token.trim()))],
            )?;
        }
    }
    show(config_file, paths)
}

/// Points the config at `dir` and creates its subfolders, so downloads work right away.
fn set_models_dir(config_file: &Path, paths: &Paths, mut dir: PathBuf) -> anyhow::Result<()> {
    expand_home(&mut dir, &paths.home);
    let dir = std::path::absolute(&dir).context("cannot resolve the models folder path")?;
    for folder in picasso_service::ModelFolders::under(&dir)
        .iter()
        .map(|(_, f)| f)
    {
        fs::create_dir_all(folder)
            .with_context(|| format!("cannot create {}", folder.display()))?;
    }
    config_edit::set_models_dir(config_file, &dir)?;
    println!("Models folder set. Files already in the old folder stay there.\n");
    Ok(())
}

fn show(config_file: &Path, paths: &Paths) -> anyhow::Result<()> {
    let config = config::load_or_create(config_file, paths)?;
    let folders = config.models.folders(paths);
    println!("Config         {}", config_file.display());
    println!("Models folder  {}", config.models.dir(paths).display());
    for kind in ResourceKind::ALL {
        let list: Vec<String> = folders
            .for_kind(*kind)
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        println!("  {:<12}  {}", kind.as_str(), list.join(", "));
    }
    println!("Output folder  {}", config.output.dir(paths).display());
    println!("GPU            {}", config.gpu.choice);
    let chosen = config.gpu.choice.gpu().devices(&picasso_service::gpus());
    for (i, gpu) in picasso_service::gpus().iter().enumerate() {
        let used = chosen
            .iter()
            .flatten()
            .any(|d| picasso_service::device_uses(d, &gpu.backend));
        let mark = if used { "▶" } else { " " };
        #[allow(clippy::cast_precision_loss)]
        let gib = gpu.memory as f64 / f64::from(1u32 << 30);
        println!("  {mark} card {i}  {}  {gib:.0} GB", gpu.name);
    }
    let civitai = tokens::status(config.tokens.civitai.as_deref(), CIVITAI_ENV);
    let hf = tokens::status(config.tokens.huggingface.as_deref(), HUGGINGFACE_ENV);
    println!("Civitai token  {civitai}");
    println!("HF token       {hf}");
    Ok(())
}
