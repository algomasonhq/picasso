//! What must be loaded: model files and context-wide settings. Changing any of
//! it reconfigures the context; everything else is per image.

use std::path::PathBuf;

use picasso_domain::{Part, Rng};

use crate::error::EngineError;
use crate::ffi::Options;

/// Model files and context-wide settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSetup {
    /// The checkpoint.
    pub checkpoint: Checkpoint,
    /// Separate VAE (the family's, or one the recipe picks).
    pub vae: Option<PathBuf>,
    /// Text encoders and tokenizer the checkpoint doesn't bundle.
    pub text_parts: Vec<(Part, PathBuf)>,
    /// Embeddings and the prompt words that trigger them.
    pub embeddings: Vec<Embedding>,
    /// Noise generator.
    pub rng: Rng,
    /// sd.cpp backend to run on, e.g. `cuda0` (see [`crate::gpus`]); `None` = sd.cpp's choice.
    pub device: Option<String>,
}

/// A checkpoint file and what it contains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// Diffusion model with its text encoders and VAE.
    Full(PathBuf),
    /// Diffusion model only; encoders and VAE come from the other fields.
    DiffusionOnly(PathBuf),
}

/// An embedding file and one word that triggers it in prompts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Embedding {
    pub name: String,
    pub path: PathBuf,
}

impl ModelSetup {
    /// Whether a tiny decoder for sharp previews is loaded with the model.
    #[must_use]
    pub fn has_preview_decoder(&self) -> bool {
        self.text_parts
            .iter()
            .any(|(p, _)| *p == Part::PreviewDecoder)
    }

    pub(crate) fn options(&self) -> Result<Options, EngineError> {
        let mut o = Options::context();
        let path = match &self.checkpoint {
            Checkpoint::Full(p) => {
                o.set_path("model_path", p)?;
                p
            }
            Checkpoint::DiffusionOnly(p) => {
                o.set_path("diffusion_model_path", p)?;
                p
            }
        };
        if let Some(args) = model_args(path) {
            o.set_str("model_args", args)?;
        }
        if let Some(p) = &self.vae {
            o.set_path("vae_path", p)?;
            // SDXL VAEs overflow FP16 (white or black images) unless scaled; sd.cpp
            // scales only its bundled VAE by default. Only SDXL reads this.
            o.set_bool("force_sdxl_vae_conv_scale", true)?;
        }
        for (part, p) in &self.text_parts {
            if let Some(key) = option_key(*part) {
                o.set_path(key, p)?;
            }
        }
        if !self.embeddings.is_empty() {
            let pairs: Vec<_> = self
                .embeddings
                .iter()
                .map(|e| (e.name.as_str(), e.path.as_path()))
                .collect();
            o.set_embeddings("embeddings", &pairs)?;
        }
        if self.has_preview_decoder() {
            // The tiny decoder only draws previews; pictures use the full VAE.
            o.set_bool("tae_preview_only", true)?;
        }
        o.set_str("rng_type", self.rng.as_str())?;
        if let Some(device) = &self.device {
            o.set_str("backend", device)?;
        }
        o.set_bool("flash_attn", true)?;
        if let Some(budget) = vram_budget(&crate::gpus()) {
            o.set_str("max_vram", &budget)?;
        }
        Ok(o)
    }
}

/// Settings a model needs that sd.cpp can't always read from its weights.
/// Qwen Image Edit 2511 conditions on a zero timestep for the reference
/// pictures; files converted without its marker tensor would edit badly.
fn model_args(checkpoint: &std::path::Path) -> Option<&'static str> {
    let name = checkpoint.file_name()?.to_string_lossy().to_lowercase();
    (name.contains("edit") && name.contains("2511")).then_some("qwen_image_zero_cond_t=true")
}

/// Free memory sd.cpp leaves unplanned on a card, in GiB, unless the user
/// set another amount for it. Its own margin (0.5 GiB plus a fixed compute
/// reserve) is too small for large images with big models: MOSS Image at
/// 1344×1792 on a 32 GB card ran out of memory, and a CUDA out-of-memory
/// aborts the whole process. 2 GiB was enough there; 4 leaves room for
/// whatever else the card is doing (a desktop, a game).
pub const KEEP_FREE_GIB: u32 = 4;

/// GiB each card keeps free, by backend (`cuda1`), where the user chose.
static KEEP_FREE: std::sync::RwLock<Vec<(String, u32)>> = std::sync::RwLock::new(Vec::new());

/// Sets how much memory each card keeps free for other programs (GiB, by
/// backend); cards not listed keep [`KEEP_FREE_GIB`]. Applies to models
/// loaded from now on.
pub fn set_keep_free(cards: Vec<(String, u32)>) {
    *KEEP_FREE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = cards;
}

/// GiB `backend` keeps free.
#[must_use]
pub fn keep_free(backend: &str) -> u32 {
    KEEP_FREE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(b, _)| b == backend)
        .map_or(KEEP_FREE_GIB, |&(_, gib)| gib)
}

/// sd.cpp's `max_vram`: every card's free memory minus what it keeps free.
fn vram_budget(gpus: &[crate::GpuInfo]) -> Option<String> {
    let budget: Vec<String> = gpus
        .iter()
        .map(|g| format!("{}=-{}", g.backend, keep_free(&g.backend)))
        .collect();
    (!budget.is_empty()).then(|| budget.join(","))
}

/// sd.cpp's context option for a text part; the VAE has its own field.
const fn option_key(part: Part) -> Option<&'static str> {
    match part {
        Part::ClipL => Some("clip_l_path"),
        Part::ClipG => Some("clip_g_path"),
        Part::T5Xxl => Some("t5xxl_path"),
        Part::Llm => Some("llm_path"),
        Part::Tokenizer => Some("tokenizer"),
        Part::ClipVision => Some("clip_vision_path"),
        Part::HighNoise => Some("high_noise_diffusion_model_path"),
        Part::EmbeddingsConnectors => Some("embeddings_connectors_path"),
        Part::AudioEncoder => Some("audio_encoder_path"),
        Part::AudioVae => Some("audio_vae_path"),
        Part::ControlNet => Some("control_net_path"),
        Part::PreviewDecoder => Some("taesd_path"),
        Part::Vae | Part::Upscaler | Part::IpAdapter | Part::PhotoMaker => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_edit_2511_gets_its_zero_timestep_setting() {
        let args = |n: &str| model_args(std::path::Path::new(n));
        assert_eq!(
            args("/m/qwen-image-edit-2511-Q8_0.gguf"),
            Some("qwen_image_zero_cond_t=true")
        );
        assert_eq!(args("/m/Qwen-Image-Edit-2509-Q8_0.gguf"), None);
        assert_eq!(args("/m/sdxl.safetensors"), None);
    }

    #[test]
    fn every_card_keeps_a_margin() {
        let gpu = |backend: &str| crate::GpuInfo {
            backend: backend.into(),
            name: String::new(),
            memory: 0,
            free: 0,
            pci_bus: String::new(),
        };
        assert_eq!(
            vram_budget(&[gpu("cuda0"), gpu("cuda1")]).as_deref(),
            Some("cuda0=-4,cuda1=-4")
        );
        assert_eq!(vram_budget(&[]), None);
        set_keep_free(vec![("vulkan7".into(), 6)]);
        assert_eq!(keep_free("vulkan7"), 6);
        assert_eq!(keep_free("vulkan8"), KEEP_FREE_GIB);
        set_keep_free(Vec::new());
    }
}
