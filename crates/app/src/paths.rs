//! Standard (XDG) locations for config and data.

use std::path::PathBuf;

use anyhow::Context;
use directories::{BaseDirs, ProjectDirs, UserDirs};

/// Where Picasso keeps its files.
#[derive(Debug, Clone)]
pub struct Paths {
    /// `~/.config/picasso/config.toml`
    pub config_file: PathBuf,
    /// `~/.local/share/picasso` (`$XDG_DATA_HOME` is honoured).
    pub data_dir: PathBuf,
    /// `~/.cache/picasso` (`$XDG_CACHE_HOME` is honoured): model info and previews.
    pub cache_dir: PathBuf,
    /// The user's home, for `~` in config paths.
    pub home: PathBuf,
    /// Default output folder: `~/Pictures/picasso` (`$XDG_PICTURES_DIR` is honoured).
    pub pictures_dir: PathBuf,
}

impl Paths {
    /// Detects the standard locations (XDG variables are honoured).
    pub fn detect() -> anyhow::Result<Self> {
        let project =
            ProjectDirs::from("", "", "picasso").context("cannot find the home directory")?;
        let home = BaseDirs::new()
            .context("cannot find the home directory")?
            .home_dir()
            .to_path_buf();
        let pictures_dir = UserDirs::new()
            .and_then(|u| u.picture_dir().map(|p| p.join("picasso")))
            .unwrap_or_else(|| project.data_local_dir().join("outputs"));
        Ok(Self {
            pictures_dir,
            config_file: project.config_dir().join("config.toml"),
            // Local, not roaming, on Windows: models are far too big to sync.
            data_dir: project.data_local_dir().to_path_buf(),
            cache_dir: project.cache_dir().to_path_buf(),
            home,
        })
    }

    /// The library index file.
    #[must_use]
    pub fn index_file(&self) -> PathBuf {
        self.data_dir.join("index.json")
    }
}
