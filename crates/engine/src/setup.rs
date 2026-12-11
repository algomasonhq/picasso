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
        match &self.checkpoint {
            Checkpoint::Full(p) => o.set_path("model_path", p)?,
            Checkpoint::DiffusionOnly(p) => o.set_path("diffusion_model_path", p)?,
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

/// Free memory sd.cpp leaves unplanned on each card, in GiB. Its own margin
/// (0.5 GiB plus a fixed compute reserve) is too small for large images with
/// big models: MOSS Image at 1344×1792 on a 32 GB card ran out of memory, and
/// a CUDA out-of-memory aborts the whole process. 2 GiB was enough there.
const VRAM_MARGIN_GIB: u32 = 3;

/// sd.cpp's `max_vram`: every card's free memory minus the margin.
fn vram_budget(gpus: &[crate::GpuInfo]) -> Option<String> {
    let budget: Vec<String> = gpus
        .iter()
        .map(|g| format!("{}=-{VRAM_MARGIN_GIB}", g.backend))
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
        Part::ControlNet => Some("control_net_path"),
        Part::PreviewDecoder => Some("taesd_path"),
        Part::Vae | Part::Upscaler | Part::IpAdapter | Part::PhotoMaker => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            Some("cuda0=-3,cuda1=-3")
        );
        assert_eq!(vram_budget(&[]), None);
    }
}
