//! What the service needs from configuration.

use std::path::PathBuf;

use picasso_library::ModelFolders;

use crate::generate::Gpu;

/// Service configuration, built by the app from the config file and environment.
#[derive(Clone, Debug, Default)]
pub struct Settings {
    /// Model folders per kind.
    pub folders: ModelFolders,
    /// Library index file.
    pub index_path: PathBuf,
    /// Cache for model info and preview images.
    pub cache_dir: PathBuf,
    /// Civitai API token, if any.
    pub civitai_token: Option<String>,
    /// Hugging Face token, if any (for gated downloads).
    pub huggingface_token: Option<String>,
    /// Where generated images are saved.
    pub output_dir: PathBuf,
    /// Which GPU(s) render.
    pub gpu: Gpu,
    /// Save clips as MP4 with Cisco's OpenH264, fetched on first use (else GIF).
    pub mp4: bool,
}
