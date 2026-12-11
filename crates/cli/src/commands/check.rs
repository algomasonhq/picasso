//! `picasso check [--family F]…`: a small test render with one model of each
//! family on disk, to catch a family a stable-diffusion.cpp update broke.
//! Run it after every bump of the pinned sd.cpp.

use std::path::{Path, PathBuf};
use std::time::Instant;

use picasso_service::domain::{InputImage, ModelFamily, Recipe, ResourceKind, Size, Video};
use picasso_service::{ModelFilter, ModelInfo, RecipeChanges, SeedChoice, Service};

use super::generate::{clear_line, show_progress};
use crate::output::print_scan_progress;

/// Longest side of a test picture. Not smaller: sd.cpp renders SDXL at
/// 384×512 wrongly the second time in a process, which a test would blame
/// on the model.
const SIDE: u32 = 768;
/// Frames of a test clip (Wan and LTX accept 4n+1 and 8n+1).
const FRAMES: u32 = 9;
const PROMPT: &str = "a red apple on a wooden table, soft daylight";

/// What one family's test found.
#[derive(Debug)]
enum Outcome {
    Ok(PathBuf),
    /// A picture came out, but it is one flat colour.
    Flat(PathBuf),
    Failed(String),
}

pub async fn run(service: &Service, only: &[String], steps: u32) -> anyhow::Result<()> {
    let models = service
        .models(
            ModelFilter {
                kind: Some(ResourceKind::Checkpoint),
                family: None,
            },
            print_scan_progress,
        )
        .await?;
    let picks = pick(&models, only);
    if picks.is_empty() {
        anyhow::bail!("no checkpoint of {} on disk", wanted(only));
    }
    let inputs = tempfile::tempdir()?;
    let (picture, voice) = test_inputs(inputs.path())?;
    let mut failed = 0;
    println!(
        "Checking {} famil{}…",
        picks.len(),
        if picks.len() == 1 { "y" } else { "ies" }
    );
    for (family, model) in picks {
        let started = Instant::now();
        let outcome = render(service, family, model, &picture, &voice, steps).await;
        clear_line();
        let seconds = started.elapsed().as_secs_f64();
        let (mark, detail) = match &outcome {
            Outcome::Ok(path) => ("ok  ", path.display().to_string()),
            Outcome::Flat(path) => ("FLAT", format!("one flat colour: {}", path.display())),
            Outcome::Failed(e) => ("FAIL", e.clone()),
        };
        if !matches!(outcome, Outcome::Ok(_)) {
            failed += 1;
        }
        println!(
            "{mark} {:<24} {:>6.1}s  {}  {detail}",
            family.label(),
            seconds,
            model.name
        );
    }
    if failed > 0 {
        anyhow::bail!(
            "{failed} famil{} failed",
            if failed == 1 { "y" } else { "ies" }
        );
    }
    println!("All good.");
    Ok(())
}

fn wanted(only: &[String]) -> String {
    if only.is_empty() {
        "any family".to_owned()
    } else {
        only.join(", ")
    }
}

/// One model per family, the smallest file (quickest to load), in the
/// families' own order.
fn pick<'a>(models: &'a [ModelInfo], only: &[String]) -> Vec<(ModelFamily, &'a ModelInfo)> {
    ModelFamily::ALL
        .iter()
        .copied()
        .filter(|f| only.is_empty() || only.iter().any(|o| o == f.as_str()))
        .filter_map(|f| {
            models
                .iter()
                .filter(|m| m.family == Some(f))
                .min_by_key(|m| m.size_bytes)
                .map(|m| (f, m))
        })
        .collect()
}

async fn render(
    service: &Service,
    family: ModelFamily,
    model: &ModelInfo,
    picture: &Path,
    voice: &Path,
    steps: u32,
) -> Outcome {
    let recipe = match recipe(service, family, model, picture, voice, steps).await {
        Ok(r) => r,
        Err(e) => return Outcome::Failed(e),
    };
    let label = format!("{} ", family.label());
    let report = service
        .generate(&recipe, |_| {}, |p| show_progress(&label, &p))
        .await;
    match report {
        Ok(report) => match is_flat(&report.path) {
            Ok(false) => Outcome::Ok(report.path),
            Ok(true) => Outcome::Flat(report.path),
            Err(e) => Outcome::Failed(e),
        },
        Err(e) => Outcome::Failed(e.to_string()),
    }
}

/// The family's starter recipe, small and short: a test, not a picture.
async fn recipe(
    service: &Service,
    family: ModelFamily,
    model: &ModelInfo,
    picture: &Path,
    voice: &Path,
    steps: u32,
) -> Result<Recipe, String> {
    let caps = family.capabilities();
    let changes = RecipeChanges {
        seed: Some(SeedChoice::Fixed(1)),
        size: Some(small(caps.native_sizes[0])),
        ..RecipeChanges::default()
    };
    let mut recipe = service
        .new_recipe(model.sha256.as_str(), PROMPT, &changes)
        .await
        .map_err(|e| e.to_string())?
        .recipe;
    recipe.sampling.steps = recipe.sampling.steps.min(steps.max(1));
    if let Some(video) = recipe.video {
        recipe.video = Some(Video {
            frames: FRAMES,
            ..video
        });
    }
    if family.needs_start() {
        let mut input = InputImage::new(picture.to_path_buf(), 1.0);
        if family.takes_audio() {
            input.audio = Some(voice.to_path_buf());
        }
        recipe.input = Some(input);
    }
    Ok(recipe)
}

/// `native` scaled so its longest side is [`SIDE`], in steps of 64.
fn small(native: Size) -> Size {
    let longest = native.width.max(native.height).max(1);
    let scale = |side: u32| (side * SIDE / longest / 64).max(1) * 64;
    if longest <= SIDE {
        return native;
    }
    Size {
        width: scale(native.width),
        height: scale(native.height),
    }
}

/// A picture whose brightness barely varies: what a broken model makes
/// (black, white, grey or one colour).
fn is_flat(path: &Path) -> Result<bool, String> {
    let picture = image::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .to_luma8();
    let n = f64::from(picture.width() * picture.height()).max(1.0);
    let mean = picture.pixels().map(|p| f64::from(p.0[0])).sum::<f64>() / n;
    let variance = picture
        .pixels()
        .map(|p| (f64::from(p.0[0]) - mean).powi(2))
        .sum::<f64>()
        / n;
    Ok(variance.sqrt() < 4.0)
}

/// A start picture (a soft gradient with a disc) and two seconds of a
/// hummed tone, for the families that need them.
fn test_inputs(dir: &Path) -> anyhow::Result<(PathBuf, PathBuf)> {
    let picture = dir.join("start.png");
    image::RgbImage::from_fn(SIDE, SIDE, |x, y| {
        let middle = f64::from(SIDE) / 2.0;
        let (dx, dy) = (f64::from(x) - middle, f64::from(y) - middle);
        let inside = dx.hypot(dy) < middle / 2.0;
        #[allow(clippy::cast_possible_truncation)] // < 256
        let shade = (x * 255 / SIDE) as u8;
        if inside {
            image::Rgb([200, 40, 40])
        } else {
            image::Rgb([shade, 120, 255 - shade])
        }
    })
    .save(&picture)?;
    let voice = dir.join("voice.wav");
    let rate = 16_000;
    let samples = (0..rate * 2)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            #[allow(clippy::cast_possible_truncation)]
            let s =
                ((t * 220.0 * std::f64::consts::TAU).sin() * 0.3 * (t * 3.0).sin().abs()) as f32;
            s
        })
        .collect();
    picasso_service::write_wav(
        &voice,
        &picasso_service::Audio {
            sample_rate: rate,
            channels: 1,
            samples,
        },
    )
    .map_err(anyhow::Error::msg)?;
    Ok((picture, voice))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sizes_are_small_and_keep_their_shape() {
        let s = small(Size {
            width: 1280,
            height: 720,
        });
        assert_eq!((s.width, s.height), (768, 384));
        let s = small(Size {
            width: 896,
            height: 1152,
        });
        assert_eq!((s.width, s.height), (576, 768));
        let s = small(Size {
            width: 512,
            height: 768,
        });
        assert_eq!((s.width, s.height), (512, 768));
    }

    #[test]
    fn a_flat_picture_is_caught() {
        let dir = tempfile::tempdir().unwrap();
        let flat = dir.path().join("flat.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([0, 0, 0]))
            .save(&flat)
            .unwrap();
        assert!(is_flat(&flat).unwrap());
        let (picture, voice) = test_inputs(dir.path()).unwrap();
        assert!(!is_flat(&picture).unwrap());
        assert!(voice.exists());
    }
}
