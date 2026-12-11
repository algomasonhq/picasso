//! One image to generate with the loaded model.

use std::path::PathBuf;

use picasso_domain::{Sampler, Scheduler, Video};

use crate::error::EngineError;
use crate::ffi::Options;
use crate::image::Image;

/// Per-image settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
    pub steps: u32,
    pub sampler: Sampler,
    /// `None` = the model's default.
    pub scheduler: Option<Scheduler>,
    /// CFG scale; `None` = the model's default.
    pub cfg: Option<f64>,
    /// Distilled guidance (Flux).
    pub guidance: Option<f64>,
    /// 1 = none; `None` = the model's default.
    pub clip_skip: Option<u32>,
    pub loras: Vec<Lora>,
    pub hires: Option<HiresPass>,
    /// Start from this image instead of noise (image to image, inpaint, outpaint).
    pub init: Option<InitImage>,
    /// Pictures an edit model takes from (the first is the one edited).
    pub references: Vec<Image>,
    /// Video models: make a clip of this length instead of a picture.
    pub video: Option<Video>,
    /// ControlNet: a guide picture to follow.
    pub control: Option<ControlHint>,
    /// Video: the frame the clip ends on (RGB, at the request's size).
    pub end_frame: Option<Image>,
    /// Video: the voice a speech-to-video model lip-syncs to.
    pub audio: Option<crate::Audio>,
    /// Flow models: the sigma shift; `None` = the model's default.
    pub flow_shift: Option<f64>,
}

/// A ControlNet guide: the map (RGB, at the request's size), how closely to
/// follow it, and sd.cpp's name for what it shows (`canny`, `depth`, …).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlHint {
    pub image: Image,
    pub strength: f64,
    pub kind: &'static str,
}

/// The picture a generation starts from.
#[derive(Clone, Debug, PartialEq)]
pub struct InitImage {
    /// RGB, at the request's size.
    pub image: Image,
    /// One channel, same size; white = repaint. `None` = repaint everywhere.
    pub mask: Option<Image>,
    /// How much may change: 0 = nothing, 1 = everything.
    pub strength: f64,
}

/// A LoRA file and its strength.
#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub path: PathBuf,
    pub weight: f32,
}

/// Second pass: upscale, then denoise again.
#[derive(Clone, Debug, PartialEq)]
pub struct HiresPass {
    /// sd.cpp upscaler mode, e.g. `latent` or `lanczos`; `model` uses `model`.
    pub upscaler: &'static str,
    /// The upscaler model file when `upscaler` is `model`.
    pub model: Option<PathBuf>,
    pub scale: f64,
    /// 0 = same as the first pass.
    pub steps: u32,
    pub denoise: f64,
}

/// Pictures bigger than this (pixels) go through the VAE in tiles: an
/// untiled encode of an 8-megapixel picture needs about 25 GB, and sd.cpp
/// retries a failed decode with tiles but not a failed encode.
const TILED_VAE_PIXELS: f64 = 2.5e6;

impl ImageRequest {
    /// The most pixels the VAE handles at once: the final size, after a
    /// hires pass.
    #[allow(clippy::cast_precision_loss)] // sizes are far below 2^52
    fn vae_pixels(&self) -> f64 {
        let scale = self.hires.as_ref().map_or(1.0, |h| h.scale);
        f64::from(self.width) * f64::from(self.height) * scale * scale
    }

    pub(crate) fn options(&self) -> Result<Options, EngineError> {
        let mut o = if self.video.is_some() {
            Options::video()
        } else {
            Options::image()
        };
        if let Some(v) = self.video {
            o.set_int("video_frames", v.frames.into())?;
            o.set_int("fps", v.fps.into())?;
        }
        o.set_str("prompt", &self.prompt)?;
        if !self.negative.is_empty() {
            o.set_str("negative_prompt", &self.negative)?;
        }
        o.set_int("width", self.width.into())?;
        o.set_int("height", self.height.into())?;
        o.set_int("seed", self.seed)?;
        o.set_int("sample.steps", self.steps.into())?;
        o.set_str("sample.method", self.sampler.as_str())?;
        o.set_str(
            "sample.scheduler",
            self.scheduler.map_or("auto", Scheduler::as_str),
        )?;
        if let Some(cfg) = self.cfg {
            o.set_float("sample.guidance.txt_cfg", cfg)?;
        }
        if let Some(shift) = self.flow_shift {
            o.set_float("sample.flow_shift", shift)?;
        }
        if let Some(g) = self.guidance {
            o.set_float("sample.guidance.distilled_guidance", g)?;
        }
        if let Some(skip) = self.clip_skip {
            o.set_int("clip_skip", skip.into())?;
        }
        if !self.loras.is_empty() {
            let pairs: Vec<_> = self
                .loras
                .iter()
                .map(|l| (l.path.as_path(), l.weight))
                .collect();
            o.set_loras("loras", &pairs)?;
        }
        // A clip has no second pass.
        if let Some(h) = self.hires.as_ref().filter(|_| self.video.is_none()) {
            o.set_bool("hires.enabled", true)?;
            o.set_str("hires.upscaler", h.upscaler)?;
            if let Some(model) = &h.model {
                o.set_path("hires.model_path", model)?;
            }
            o.set_float("hires.scale", h.scale)?;
            o.set_int("hires.steps", h.steps.into())?;
            o.set_float("hires.denoising_strength", h.denoise)?;
        }
        if !self.references.is_empty() {
            o.set_images("ref_images", &self.references)?;
        }
        if let Some(control) = &self.control {
            o.set_image("control_image", &control.image)?;
            o.set_float("control_strength", control.strength)?;
            o.set_str("control_type", control.kind)?;
        }
        if self.vae_pixels() > TILED_VAE_PIXELS {
            o.set_bool("vae_tiling.enabled", true)?;
        }
        if let Some(audio) = self.audio.as_ref().filter(|_| self.video.is_some()) {
            o.set_audios("ref_audios", std::slice::from_ref(audio))?;
        }
        if let Some(end) = self.end_frame.as_ref().filter(|_| self.video.is_some()) {
            o.set_image("end_image", end)?;
        }
        if let Some(init) = &self.init {
            o.set_image("init_image", &init.image)?;
            o.set_float("strength", init.strength)?;
            if let Some(mask) = &init.mask {
                o.set_image("mask_image", mask)?;
            }
        }
        Ok(o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hires_pass_counts_at_its_final_size() {
        let mut r = ImageRequest {
            prompt: String::new(),
            negative: String::new(),
            width: 1856,
            height: 1088,
            seed: 0,
            steps: 1,
            sampler: picasso_domain::Sampler::Euler,
            scheduler: None,
            cfg: None,
            guidance: None,
            clip_skip: None,
            loras: Vec::new(),
            hires: None,
            init: None,
            references: Vec::new(),
            video: None,
            control: None,
            end_frame: None,
            audio: None,
            flow_shift: None,
        };
        assert!(r.vae_pixels() < TILED_VAE_PIXELS);
        r.hires = Some(HiresPass {
            upscaler: "latent",
            model: None,
            scale: 2.0,
            steps: 0,
            denoise: 0.4,
        });
        assert!(r.vae_pixels() > TILED_VAE_PIXELS);
    }
}
