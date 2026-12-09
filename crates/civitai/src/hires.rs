//! A1111 hires-fix keys → recipe hires settings.

use picasso_domain::{ANIME_UPSCALER, Hires, HiresUpscaler, PHOTO_UPSCALER, hires_upscaler};

use crate::meta::HiresMeta;

/// Hires settings, plus a description of what could not be reproduced.
pub fn map_hires(meta: &HiresMeta, base_width: u32) -> (Hires, Option<String>) {
    let enabled = meta.upscaler.is_some() || meta.upscale.is_some() || meta.resize.is_some();
    let mut hires = Hires::default();
    if !enabled {
        return (hires, None);
    }
    hires.enabled = true;
    if let Some(scale) = meta.upscale {
        hires.scale = scale;
    } else if let Some((w, _)) = meta.resize
        && base_width > 0
    {
        hires.scale = f64::from(w) / f64::from(base_width);
    }
    if let Some(steps) = meta.steps {
        hires.steps = steps;
    }
    if let Some(denoise) = meta.denoise {
        hires.denoise = denoise;
    }
    let Some(name) = meta.upscaler.as_deref() else {
        return (hires, None);
    };
    // Built-in resizes and the RealESRGAN models are used as named; other
    // model upscalers become the RealESRGAN of their kind.
    let unsupported = match hires_upscaler(name) {
        Some((_, true)) => {
            name.clone_into(&mut hires.upscaler);
            None
        }
        Some((HiresUpscaler::Model(file), false)) => {
            let stand_in = if file == picasso_domain::ExtraFile::EsrganAnime {
                ANIME_UPSCALER
            } else {
                PHOTO_UPSCALER
            };
            stand_in.clone_into(&mut hires.upscaler);
            Some(format!(
                "hires upscaler \"{name}\" (using {stand_in} instead)"
            ))
        }
        _ => Some(format!("hires upscaler \"{name}\" (using Latent instead)")),
    };
    (hires, unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_hires_keys() {
        let (h, note) = map_hires(&HiresMeta::default(), 1024);
        assert!(!h.enabled);
        assert!(note.is_none());
    }

    fn with_upscaler(name: &str) -> HiresMeta {
        HiresMeta {
            upscaler: Some(name.into()),
            resize: Some((2048, 2048)),
            steps: Some(15),
            denoise: Some(0.33),
            upscale: None,
        }
    }

    #[test]
    fn resize_becomes_scale_and_another_model_upscaler_gets_a_stand_in() {
        let (h, note) = map_hires(&with_upscaler("4x-UltraSharp"), 1024);
        assert!(h.enabled);
        assert!((h.scale - 2.0).abs() < f64::EPSILON);
        assert_eq!((h.steps, h.upscaler.as_str()), (15, PHOTO_UPSCALER));
        assert!(note.unwrap().contains("4x-UltraSharp"));
    }

    #[test]
    fn realesrgan_upscalers_are_used_as_named() {
        let (h, note) = map_hires(&with_upscaler("R-ESRGAN 4x+ Anime6B"), 1024);
        assert_eq!(h.upscaler, "R-ESRGAN 4x+ Anime6B");
        assert!(note.is_none());
    }
}
