//! The config file. Created with commented defaults on first run.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::Context;
use picasso_service::{ModelFolders, Settings};
use serde::Deserialize;

use crate::config_edit::write_private;
use crate::gpu_choice::GpuChoice;
use crate::paths::Paths;
use crate::tokens::Tokens;

/// Settings read from `config.toml`.
#[derive(Debug, Default, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub models: ModelsConfig,
    /// API tokens (environment variables override these).
    #[serde(default)]
    pub tokens: Tokens,
    #[serde(default)]
    pub output: OutputConfig,
    #[serde(default)]
    pub gpu: GpuConfig,
    #[serde(default)]
    pub mcp: McpConfig,
    #[serde(default)]
    pub window: WindowConfig,
}

/// `[window]`: how the window looks.
#[derive(Debug, Deserialize)]
pub struct WindowConfig {
    /// The strip of recent images under the picture.
    #[serde(default = "yes")]
    pub history: bool,
    /// Pictures per Generate.
    #[serde(default = "one")]
    pub images: usize,
    /// The node editor, for people who build their own pipelines.
    #[serde(default)]
    pub nodes: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            history: true,
            images: one(),
            nodes: false,
        }
    }
}

const fn one() -> usize {
    1
}

/// `[mcp]`: the window serves MCP over HTTP for AI assistants.
#[derive(Debug, Deserialize)]
pub struct McpConfig {
    #[serde(default = "yes")]
    pub serve: bool,
    #[serde(default = "default_mcp_address")]
    pub address: SocketAddr,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            serve: true,
            address: default_mcp_address(),
        }
    }
}

const fn yes() -> bool {
    true
}

fn default_mcp_address() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 7861))
}

/// `[output]`: where generated images go, and how clips are saved.
#[derive(Debug, Deserialize)]
pub struct OutputConfig {
    pub dir: Option<PathBuf>,
    /// Clips as MP4, with Cisco's OpenH264 fetched on first use; else GIF.
    #[serde(default = "yes")]
    pub mp4: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            dir: None,
            mp4: true,
        }
    }
}

/// `[gpu]`: which card renders.
#[derive(Debug, Default, Deserialize)]
pub struct GpuConfig {
    /// `auto`, a card number, `both` or `split`.
    #[serde(rename = "use", default)]
    pub choice: GpuChoice,
    /// GB each card keeps free for other programs, by card number.
    #[serde(default)]
    pub keep_free: Vec<u32>,
}

/// `[models]`: one models folder, plus optional extra folders per kind.
#[derive(Debug, Default, Deserialize)]
pub struct ModelsConfig {
    /// Holds `checkpoints/`, `loras/`, `embeddings/`, `vae/`, `text_encoders/`.
    pub dir: Option<PathBuf>,
    /// Extra folders, searched after `dir` (downloads always go to `dir`).
    #[serde(flatten)]
    pub extra: ModelFolders,
}

const TEMPLATE: &str = r#"# Picasso settings. Paths may start with ~.

[models]
# Your models folder, with checkpoints/, loras/, embeddings/, vae/ and text_encoders/
# inside (ComfyUI's layout: an existing ComfyUI models/ folder works as is).
# Change it here or with: picasso settings --models-dir <path>
dir = "~/.local/share/picasso/models"

# Extra folders to search, per kind (downloads still go to dir):
# lora = ["~/old-loras"]

[output]
# Where generated images go.
dir = "~/Pictures/picasso"

[gpu]
# Which graphics card renders: "auto" (the one with the most free memory), a card
# number ("0", "1": as `picasso settings` lists them), "both"
# (each card renders its own image, so two images are made at once), or
# "split" (one model spread over all cards, for models too big for one).
use = "auto"
# GB of memory each card always leaves free for other programs, by card number
# (cards not listed keep 4): [4, 8] keeps 4 GB free on card 0 and 8 GB on card 1.
# Change it here or with: picasso settings --keep-free 1=8
keep_free = []

[mcp]
# While the window is open, AI assistants (Claude Code, …) can use Picasso at
# http://<address>/mcp. Only programs on this computer can reach 127.0.0.1.
serve = true
address = "127.0.0.1:7861"

[tokens]
# Needed for some downloads. The CIVITAI_TOKEN and HF_TOKEN environment variables override these.
civitai = ""
huggingface = ""
"#;

/// Loads the config at `path`, writing the default template there first if it doesn't exist.
pub fn load_or_create(path: &Path, paths: &Paths) -> anyhow::Result<Config> {
    if !path.exists() {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        }
        write_private(path, TEMPLATE)
            .with_context(|| format!("cannot write {}", path.display()))?;
        eprintln!("Created config {}.", path.display());
    }
    let text =
        fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut config: Config =
        toml::from_str(&text).with_context(|| format!("invalid config {}", path.display()))?;
    let home = &paths.home;
    if let Some(dir) = config.models.dir.as_mut() {
        expand_home(dir, home);
    }
    config
        .models
        .extra
        .iter_mut()
        .for_each(|p| expand_home(p, home));
    if let Some(dir) = config.output.dir.as_mut() {
        expand_home(dir, home);
    }
    Ok(config)
}

impl Config {
    /// What the service needs, with token environment variables applied.
    pub fn settings(self, paths: &Paths) -> Settings {
        let tokens = self.tokens.with_env();
        Settings {
            folders: self.models.folders(paths),
            index_path: paths.index_file(),
            cache_dir: paths.cache_dir.clone(),
            civitai_token: tokens.civitai,
            huggingface_token: tokens.huggingface,
            output_dir: self.output.dir(paths),
            gpu: self.gpu.choice.gpu(),
            keep_free: self.gpu.keep_free,
            mp4: self.output.mp4,
        }
    }
}

impl ModelsConfig {
    /// The models folder (default: `<data dir>/models`).
    pub fn dir(&self, paths: &Paths) -> PathBuf {
        self.dir
            .clone()
            .unwrap_or_else(|| paths.data_dir.join("models"))
    }

    /// Every folder to search, the models folder's subfolders first.
    pub fn folders(&self, paths: &Paths) -> ModelFolders {
        ModelFolders::under(&self.dir(paths)).then(&self.extra)
    }
}

impl OutputConfig {
    /// The output folder (default: `~/Pictures/picasso`).
    pub fn dir(&self, paths: &Paths) -> PathBuf {
        self.dir
            .clone()
            .unwrap_or_else(|| paths.pictures_dir.clone())
    }
}

/// `~/x` → `<home>/x`.
pub fn expand_home(path: &mut PathBuf, home: &Path) {
    if let Ok(rest) = path.strip_prefix("~") {
        *path = home.join(rest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_parses_with_a_models_dir() {
        let config: Config = toml::from_str(TEMPLATE).unwrap();
        let mut dir = config.models.dir.unwrap();
        expand_home(&mut dir, Path::new("/home/u"));
        assert_eq!(dir, Path::new("/home/u/.local/share/picasso/models"));
        assert!(config.models.extra.lora.is_empty());
        assert_eq!(config.gpu.choice, GpuChoice::Auto);
        assert!(config.output.dir.is_some());
        assert!(config.mcp.serve);
        assert_eq!(config.mcp.address.port(), 7861);
    }
}
