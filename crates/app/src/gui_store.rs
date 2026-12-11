//! The window's Settings, kept in the same config file as everything else.

use std::fs;
use std::path::PathBuf;

use anyhow::Context;
use picasso_gui::{Preferences, PreferencesStore};
use picasso_service::{ModelFolders, Settings};
use toml_edit::value;

use crate::config::{self, expand_home};
use crate::config_edit::{self, path_value};
use crate::gpu_choice::GpuChoice;
use crate::paths::Paths;
use crate::tokens::{CIVITAI_ENV, HUGGINGFACE_ENV};

/// Reads and writes the config file for the Settings window.
#[derive(Debug)]
pub struct ConfigStore {
    pub file: PathBuf,
    pub paths: Paths,
}

impl PreferencesStore for ConfigStore {
    fn load(&self) -> anyhow::Result<Preferences> {
        let c = config::load_or_create(&self.file, &self.paths)?;
        let token_overrides = [CIVITAI_ENV, HUGGINGFACE_ENV]
            .into_iter()
            .filter(|name| std::env::var(name).is_ok_and(|v| !v.trim().is_empty()))
            .collect();
        Ok(Preferences {
            models_dir: c.models.dir(&self.paths),
            output_dir: c.output.dir(&self.paths),
            gpu: c.gpu.choice.gpu(),
            keep_free: c.gpu.keep_free,
            civitai_token: c.tokens.civitai.unwrap_or_default(),
            huggingface_token: c.tokens.huggingface.unwrap_or_default(),
            token_overrides,
            mcp: c.mcp.serve,
            history: c.window.history,
            images: c.window.images,
            nodes: c.window.nodes,
            mp4: c.output.mp4,
        })
    }

    fn save(&self, p: &Preferences) -> anyhow::Result<Settings> {
        let models_dir = absolute(&p.models_dir, &self.paths)?;
        let output_dir = absolute(&p.output_dir, &self.paths)?;
        // Downloads go to the subfolders, so they must exist.
        for (_, folder) in ModelFolders::under(&models_dir).iter() {
            fs::create_dir_all(folder)
                .with_context(|| format!("cannot create {}", folder.display()))?;
        }
        config_edit::set(
            &self.file,
            &[
                ("models", "dir", path_value(&models_dir)?),
                ("output", "dir", path_value(&output_dir)?),
                ("output", "mp4", value(p.mp4)),
                ("gpu", "use", value(GpuChoice::config_value(p.gpu))),
                (
                    "gpu",
                    "keep_free",
                    crate::settings_cmd::keep_free_value(&p.keep_free),
                ),
                ("tokens", "civitai", value(p.civitai_token.trim())),
                ("tokens", "huggingface", value(p.huggingface_token.trim())),
                ("mcp", "serve", value(p.mcp)),
                ("window", "history", value(p.history)),
                ("window", "nodes", value(p.nodes)),
            ],
        )?;
        Ok(config::load_or_create(&self.file, &self.paths)?.settings(&self.paths))
    }

    fn save_images(&self, images: usize) -> anyhow::Result<()> {
        let images = i64::try_from(images).unwrap_or(1);
        config_edit::set(&self.file, &[("window", "images", value(images))])
    }
}

/// `~` expanded, relative paths made absolute.
fn absolute(path: &std::path::Path, paths: &Paths) -> anyhow::Result<PathBuf> {
    let mut path = path.to_path_buf();
    expand_home(&mut path, &paths.home);
    std::path::absolute(&path).with_context(|| format!("cannot use {}", path.display()))
}
