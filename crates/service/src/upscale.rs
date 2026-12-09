//! Making a picture bigger: an upscaler model, optionally followed by a light
//! redraw with the picture's own recipe for new detail.

use std::path::{Path, PathBuf};

use image::RgbImage;
use image::imageops::{FilterType, resize};
use picasso_domain::{ExtraFile, Recipe, SIDE_MULTIPLE, SIDE_RANGE, upscaler_for, upscaler_name};
use picasso_library::{Availability, resolve_extra};

use crate::downloads::{DownloadEvent, Outcome};
use crate::error::ServiceError;
use crate::generate::source::{self, from_engine_rgb};
use crate::generate::{GenerateProgress, image_recipe, png};
use crate::service::{OnScan, Service};

/// How much a detail pass may change: enough for new texture, not new shapes.
const DETAIL_STRENGTH: f64 = 0.25;

/// How a picture is made bigger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscaleMethod {
    /// An upscaler model: crisp edges, nothing new drawn.
    Sharpen,
    /// Sharpen, then redraw lightly with the picture's own model and prompt.
    Detail,
    /// SeedVR2: restores blur, noise and missing detail on any picture; no
    /// prompt needed. Slower, and a bigger download.
    Restore,
}

/// One upscale.
#[derive(Clone, Debug)]
pub struct Upscale {
    pub image: PathBuf,
    /// 2 or 4.
    pub scale: u32,
    pub method: UpscaleMethod,
}

/// A finished upscale.
#[derive(Clone, Debug)]
pub struct UpscaleReport {
    pub path: PathBuf,
    pub notes: Vec<String>,
}

impl Service {
    /// Enlarges a picture and saves it as a new PNG, keeping its generation
    /// text. The upscaler model (anime or photo, picked from the picture's
    /// recipe) is downloaded the first time.
    pub async fn upscale(
        &self,
        job: Upscale,
        on_scan: impl OnScan,
        mut on_download: impl FnMut(DownloadEvent),
        mut on_progress: impl FnMut(GenerateProgress),
    ) -> Result<UpscaleReport, ServiceError> {
        let path = job.image.clone();
        let (picture, text, recipe) = tokio::task::spawn_blocking(move || load(&path)).await??;
        let seed = recipe.as_ref().map_or(0, |r| r.sampling.seed);
        if job.method == UpscaleMethod::Restore {
            let target = target_size(&picture, job.scale);
            let restored = self
                .restore(
                    picture,
                    target,
                    seed,
                    on_scan,
                    &mut on_download,
                    &mut on_progress,
                )
                .await?;
            let parameters =
                postprocessed(text.parameters.as_deref(), job.scale, ExtraFile::SeedVr2);
            let toml = text.recipe.unwrap_or_default();
            let path = self
                .save_png(seed, restored, None, parameters, toml)
                .await?;
            return Ok(UpscaleReport {
                path,
                notes: Vec::new(),
            });
        }
        let file = upscaler_for(recipe.as_ref());
        let model = self.upscaler_file(file, on_scan, &mut on_download).await?;
        let mut notes = Vec::new();
        let target = target_size(&picture, job.scale);
        on_progress(stage("upscaling"));
        let image = self
            .gpu()?
            .upscale(model, to_engine(picture), |p| on_progress(progress(p)))
            .await?;
        let sharp = from_engine_rgb(&image).ok_or(ServiceError::Io("upscaler output".into()))?;
        let sharp = tokio::task::spawn_blocking(move || {
            resize(&sharp, target.0, target.1, FilterType::Lanczos3)
        })
        .await?;
        let finished = match (job.method, &recipe) {
            (UpscaleMethod::Detail, Some(recipe)) => {
                self.add_detail(recipe, sharp, &mut on_progress).await?
            }
            (UpscaleMethod::Detail, None) => {
                notes.push("this picture has no recipe, so it was sharpened only".to_owned());
                to_engine(sharp)
            }
            (UpscaleMethod::Sharpen | UpscaleMethod::Restore, _) => to_engine(sharp),
        };
        let parameters = postprocessed(text.parameters.as_deref(), job.scale, file);
        let toml = text.recipe.unwrap_or_default();
        let path = self
            .save_png(seed, finished, None, parameters, toml)
            .await?;
        Ok(UpscaleReport { path, notes })
    }

    /// The upscaler model on disk, downloading it if needed.
    async fn upscaler_file(
        &self,
        file: ExtraFile,
        on_scan: impl OnScan,
        on_download: &mut impl FnMut(DownloadEvent),
    ) -> Result<PathBuf, ServiceError> {
        let mut paths = self.extra_files(&[file], on_scan, on_download).await?;
        Ok(paths.remove(0))
    }

    /// Model files on disk, in order, downloading the missing ones.
    pub(crate) async fn extra_files(
        &self,
        files: &[ExtraFile],
        on_scan: impl OnScan,
        on_download: &mut impl FnMut(DownloadEvent),
    ) -> Result<Vec<PathBuf>, ServiceError> {
        let (index, _) = self.refreshed_index(on_scan).await?;
        let mut paths = Vec::with_capacity(files.len());
        for &file in files {
            let wanted = resolve_extra(file, &index);
            if let Availability::Local(path) = &wanted.availability {
                paths.push(path.clone());
                continue;
            }
            let label = file.spec().label;
            let fetched = self.fetch(None, &[wanted], on_download).await?;
            paths.push(match fetched.into_iter().next().map(|f| f.outcome) {
                Some(Outcome::Downloaded(path)) => path,
                Some(Outcome::Failed(why) | Outcome::Skipped(why)) => {
                    return Err(ServiceError::Io(format!(
                        "{label} could not be downloaded: {why}"
                    )));
                }
                None => return Err(ServiceError::MissingFiles(vec![label.to_owned()])),
            });
        }
        Ok(paths)
    }

    /// Redraws the enlarged picture lightly with its own recipe.
    async fn add_detail(
        &self,
        recipe: &Recipe,
        sharp: RgbImage,
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<picasso_engine::Image, ServiceError> {
        let mut redraw = recipe.clone();
        redraw.sampling.width = sharp.width();
        redraw.sampling.height = sharp.height();
        redraw.hires.enabled = false;
        redraw.input = None;
        let mut prepared = self.prepare(&redraw, |_| {}).await?;
        let (w, h) = sharp.dimensions();
        let start =
            tokio::task::spawn_blocking(move || source::whole(sharp, DETAIL_STRENGTH, w, h))
                .await?;
        prepared.request.init = Some(start.init);
        let generated = self
            .render(&prepared, recipe.sampling.seed, |p| {
                on_progress(GenerateProgress {
                    stage: format!("adding detail · {}", p.stage),
                    ..p
                });
            })
            .await?;
        Ok(generated.image)
    }
}

/// The picture, its generation text and its recipe.
fn load(path: &Path) -> Result<(RgbImage, png::PngText, Option<Recipe>), ServiceError> {
    let picture = image::ImageReader::open(path)
        .and_then(image::ImageReader::with_guessed_format)
        .map_err(image::ImageError::IoError)
        .and_then(image::ImageReader::decode)
        .map_err(|e| ServiceError::Io(format!("{}: {e}", path.display())))?
        .to_rgb8();
    let text = png::read(path).unwrap_or_default();
    Ok((picture, text, image_recipe(path)))
}

/// The picture's size times `scale`, in whole multiples of 8 and within the
/// largest side we render.
fn target_size(picture: &RgbImage, scale: u32) -> (u32, u32) {
    let fit = |side: u32| {
        let wanted = side.saturating_mul(scale.max(1));
        (wanted / SIDE_MULTIPLE * SIDE_MULTIPLE).clamp(*SIDE_RANGE.start(), *SIDE_RANGE.end())
    };
    (fit(picture.width()), fit(picture.height()))
}

/// A1111's generation text with the upscale added, as its Extras tab writes it.
fn postprocessed(parameters: Option<&str>, scale: u32, file: ExtraFile) -> String {
    let added = format!(
        "Postprocess upscale by: {scale}, Postprocess upscaler: {}",
        upscaler_name(file)
    );
    match parameters.map(str::trim_end) {
        Some(p) if !p.is_empty() => format!("{p}, {added}"),
        _ => added,
    }
}

fn to_engine(rgb: RgbImage) -> picasso_engine::Image {
    picasso_engine::Image {
        width: rgb.width(),
        height: rgb.height(),
        channels: 3,
        pixels: rgb.into_raw(),
    }
}

fn stage(name: &str) -> GenerateProgress {
    GenerateProgress::stage(name)
}

fn progress(p: picasso_engine::Progress) -> GenerateProgress {
    GenerateProgress::from(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upscale_keeps_sides_in_range_and_aligned() {
        let picture = RgbImage::new(1023, 2600);
        assert_eq!(target_size(&picture, 2), (2040, 4096));
    }

    #[test]
    fn generation_text_records_the_upscale() {
        assert_eq!(
            postprocessed(Some("a cat\nSteps: 20"), 2, ExtraFile::EsrganPhoto),
            "a cat\nSteps: 20, Postprocess upscale by: 2, Postprocess upscaler: R-ESRGAN 4x+"
        );
        assert!(postprocessed(None, 4, ExtraFile::EsrganAnime).starts_with("Postprocess"));
    }
}
