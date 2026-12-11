//! What the service needs from configuration.

use std::path::PathBuf;

use picasso_library::ModelFolders;

use crate::generate::Gpu;
use picasso_engine::GpuInfo;

impl Settings {
    /// GiB card `index` keeps free.
    #[must_use]
    pub fn keep_free(&self, index: usize) -> u32 {
        self.keep_free
            .get(index)
            .copied()
            .unwrap_or(picasso_engine::KEEP_FREE_GIB)
    }

    /// `gpus` with what each keeps free taken off its memory: what models can use.
    #[must_use]
    pub fn usable(&self, gpus: &[GpuInfo]) -> Vec<GpuInfo> {
        gpus.iter()
            .enumerate()
            .map(|(i, g)| {
                let keep = u64::from(self.keep_free(i)) << 30;
                GpuInfo {
                    memory: g.memory.saturating_sub(keep),
                    free: g.free.saturating_sub(keep),
                    ..g.clone()
                }
            })
            .collect()
    }

    /// Tells the engine what each card keeps free.
    pub(crate) fn apply_keep_free(&self, gpus: &[GpuInfo]) {
        picasso_engine::set_keep_free(
            gpus.iter()
                .enumerate()
                .map(|(i, g)| (g.backend.clone(), self.keep_free(i)))
                .collect(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_keep_their_own_amount_free() {
        let card = |backend: &str| GpuInfo {
            backend: backend.into(),
            name: String::new(),
            memory: 24 << 30,
            free: 20 << 30,
            pci_bus: String::new(),
        };
        let settings = Settings {
            keep_free: vec![2],
            ..Settings::default()
        };
        let usable = settings.usable(&[card("cuda0"), card("cuda1")]);
        assert_eq!(usable[0].memory, 22 << 30);
        assert_eq!(usable[1].memory, 20 << 30);
        assert_eq!(usable[1].free, 16 << 30);
    }
}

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
    /// GiB each card keeps free for other programs, by card number (as
    /// [`crate::gpus`] lists them); cards past the end keep
    /// [`picasso_engine::KEEP_FREE_GIB`].
    pub keep_free: Vec<u32>,
    /// Save clips as MP4 with Cisco's OpenH264, fetched on first use (else GIF).
    pub mp4: bool,
}
