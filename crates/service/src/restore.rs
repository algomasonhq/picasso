//! SeedVR2 restoring upscale, run as a DGL script.

use image::RgbImage;
use image::imageops::{FilterType, resize};
use picasso_domain::ExtraFile;
use picasso_engine::DglInput;

use crate::downloads::DownloadEvent;
use crate::error::ServiceError;
use crate::generate::GenerateProgress;
use crate::generate::source::{from_engine_rgb, to_engine_rgb};
use crate::service::{OnScan, Service};

/// The script, with `@DIT@`, `@VAE@`, `@WIDTH@`, `@HEIGHT@` and `@SEED@` to
/// fill in.
const SCRIPT: &str = include_str!("scripts/seedvr2.dgl");

/// The largest side SeedVR2 itself makes; bigger targets are enlarged
/// smoothly from there (its memory grows with the picture).
const RESTORE_MAX_SIDE: u32 = 2048;

impl Service {
    /// Restores and enlarges `picture` to `target`, downloading SeedVR2 the
    /// first time.
    pub(crate) async fn restore(
        &self,
        picture: RgbImage,
        target: (u32, u32),
        seed: u64,
        on_scan: impl OnScan,
        on_download: &mut impl FnMut(DownloadEvent),
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<picasso_engine::Image, ServiceError> {
        let files = [ExtraFile::SeedVr2, ExtraFile::SeedVr2Vae];
        let paths = self.extra_files(&files, on_scan, on_download).await?;
        let (w, h) = restore_size(target);
        let source = script(&path_text(&paths[0])?, &path_text(&paths[1])?, (w, h), seed);
        let inputs = vec![(
            "picture".to_owned(),
            DglInput::Picture(to_engine_rgb(picture)),
        )];
        on_progress(GenerateProgress::stage("restoring"));
        let done = self
            .gpu()?
            .script(source, inputs, |p| {
                on_progress(GenerateProgress {
                    stage: format!("restoring · {}", p.stage),
                    ..GenerateProgress::from(p)
                });
            })
            .await?;
        if (w, h) == target {
            return Ok(done.image);
        }
        let restored =
            from_engine_rgb(&done.image).ok_or(ServiceError::Io("restored picture".into()))?;
        let enlarged = tokio::task::spawn_blocking(move || {
            resize(&restored, target.0, target.1, FilterType::Lanczos3)
        })
        .await?;
        Ok(to_engine_rgb(enlarged))
    }
}

/// The script for one picture.
fn script(dit: &str, vae: &str, (width, height): (u32, u32), seed: u64) -> String {
    let literal = |text: &str| serde_json::to_string(text).unwrap_or_default();
    SCRIPT
        .replace("@DIT@", &literal(dit))
        .replace("@VAE@", &literal(vae))
        .replace("@WIDTH@", &width.to_string())
        .replace("@HEIGHT@", &height.to_string())
        .replace("@SEED@", &(seed & (u64::MAX >> 1)).to_string())
}

/// `target`, shrunk to fit SeedVR2's largest side, in multiples of 16.
fn restore_size((w, h): (u32, u32)) -> (u32, u32) {
    let longest = w.max(h);
    if longest <= RESTORE_MAX_SIDE {
        return (w, h);
    }
    let fit = |side: u32| {
        let scaled = u64::from(side) * u64::from(RESTORE_MAX_SIDE) / u64::from(longest);
        u32::try_from(scaled / 16 * 16)
            .unwrap_or(RESTORE_MAX_SIDE)
            .max(16)
    };
    (fit(w), fit(h))
}

pub(crate) fn path_text(path: &std::path::Path) -> Result<String, ServiceError> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| ServiceError::Io(format!("{}: the path is not UTF-8", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use picasso_engine::Dgl;

    #[test]
    fn the_script_compiles_with_its_inputs() {
        let picture = picasso_engine::Image {
            width: 64,
            height: 64,
            channels: 3,
            pixels: vec![0; 64 * 64 * 3],
        };
        let inputs = [("picture", DglInput::Picture(picture))];
        let source = script(
            "models/a \"b\".safetensors",
            "vae.safetensors",
            (1024, 768),
            42,
        );
        Dgl::check(&source, &inputs).unwrap();
    }

    #[test]
    fn big_targets_are_restored_smaller_then_enlarged() {
        assert_eq!(restore_size((1024, 1536)), (1024, 1536));
        assert_eq!(restore_size((4096, 3072)), (2048, 1536));
    }
}
