//! Tool inputs, as the LLM sees them (JSON Schema from these types and docs).

use std::path::PathBuf;

use picasso_service::domain::{
    Control, ControlKind, Extend, InputImage, Look, MaskShape, Person, Recipe, ResourceKind,
    Sampler, Scheduler, Side, Size, validate,
};
use picasso_service::{RecipeChanges, SeedChoice};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};

/// A recipe object as returned by `import_civitai`, `generate` or `get_recipe`.
pub type RecipeObject = Map<String, Value>;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CheckpointArgs {
    /// Local checkpoint: name, part of it, or sha256 prefix (see `list_models`).
    pub checkpoint: String,
}

/// Model kinds that can be listed.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Checkpoint,
    Lora,
    Embedding,
    Vae,
}

impl From<Kind> for ResourceKind {
    fn from(k: Kind) -> Self {
        match k {
            Kind::Checkpoint => Self::Checkpoint,
            Kind::Lora => Self::Lora,
            Kind::Embedding => Self::Embedding,
            Kind::Vae => Self::Vae,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListModelsArgs {
    /// Only this kind; all kinds when omitted.
    pub kind: Option<Kind>,
    /// Only models that work with this local checkpoint (name, part of it or sha256 prefix).
    pub compatible_with: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ImportArgs {
    /// Civitai image link, e.g. https://civitai.com/images/<id> (.com, .red or .green).
    pub url: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DownloadArgs {
    /// Recipe whose files to download; the session's last recipe when omitted.
    pub recipe: Option<RecipeObject>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct HistoryArgs {
    /// How many images, newest first (default 10, at most 100).
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetRecipeArgs {
    /// An image id from `history` or `generate` (`YYYY-MM-DD/HHMMSS-seed`), or a PNG path.
    pub image: String,
}

/// A seed number, or "random".
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SeedArg {
    Number(u64),
    Negative(i64),
    Text(String),
}

/// A LoRA to add, or whose weight to change.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct LoraArg {
    /// Local LoRA: name, part of it, or sha256 prefix.
    pub name: String,
    /// Strength, usually 0.3–1.2 (default 1).
    pub weight: Option<f64>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct GenerateArgs {
    /// Recipe to render. When omitted, the session's last recipe (from
    /// import_civitai, get_recipe or the previous generate) is changed by the
    /// fields below; with no last recipe (or `fresh`), `checkpoint` and
    /// `prompt` start a new one with the family's usual settings.
    pub recipe: Option<RecipeObject>,
    /// Start a new recipe from `checkpoint` and `prompt` instead of changing the last one.
    #[serde(default)]
    pub fresh: bool,
    /// Positive prompt (replaces the current one).
    pub prompt: Option<String>,
    /// Negative prompt; "" removes it. Not used by Flux.
    pub negative: Option<String>,
    /// Seed number, or "random". Omitted = keep the recipe's seed (same image if nothing else changes).
    pub seed: Option<SeedArg>,
    pub steps: Option<u32>,
    /// CFG scale (SD 1.x, SDXL).
    pub cfg: Option<f64>,
    /// Distilled guidance (Flux).
    pub guidance: Option<f64>,
    /// Sampler name, e.g. "euler_a", "dpm++2m" (see get_capabilities).
    pub sampler: Option<String>,
    /// Scheduler name, e.g. "karras" (see get_capabilities).
    pub scheduler: Option<String>,
    /// Image size "WIDTHxHEIGHT", e.g. "832x1216"; sides multiples of 8.
    pub size: Option<String>,
    /// Another local checkpoint (name, part of it or sha256 prefix); add-ons made for another family are removed.
    pub checkpoint: Option<String>,
    /// LoRAs to add or re-weight.
    #[serde(default)]
    pub loras: Vec<LoraArg>,
    /// LoRAs to remove (name or part of it).
    #[serde(default)]
    pub remove_loras: Vec<String>,
    /// Images to make (1–8, default 1); each uses the next seed.
    pub count: Option<u32>,
    /// Start from this picture instead of noise (image to image): an image id
    /// from `history`/`generate`, or a file path. Without `size`, the size
    /// follows its shape.
    pub start_image: Option<String>,
    /// How much of the start image may change, 0–1 (default 0.75; 1 when extending).
    pub strength: Option<f64>,
    /// Inpaint: path of a black-and-white picture, white where to repaint.
    pub mask: Option<String>,
    /// Inpaint areas described by shapes (added together, and to `mask`).
    /// Check them first with `preview_mask`.
    #[serde(default)]
    pub mask_shapes: Vec<MaskShapeArg>,
    /// Inpaint everything except the mask (e.g. a new background around a
    /// subject).
    #[serde(default)]
    pub mask_invert: bool,
    /// Width in pixels of the band, just outside the mask, that is redrawn so
    /// the new picture fades into the old (default: from the mask's size,
    /// 8–64). Larger = softer seam; small (e.g. 8) keeps a kept subject's
    /// edge exact.
    pub mask_feather: Option<u32>,
    /// Outpaint: pixels to add around the start image, "256" (every side) or
    /// "LEFT,RIGHT,TOP,BOTTOM".
    pub extend: Option<String>,
    /// Edit models (instruction editing): more pictures the prompt can refer
    /// to, after `start_image`; image ids or file paths.
    #[serde(default)]
    pub references: Vec<String>,
    /// Video, first-and-last-frame models (Wan 2.2 I2V 14B): the picture the
    /// clip ends on, with `start_image` as the one it starts on.
    pub end_image: Option<String>,
    /// Video, speech-to-video models (Wan 2.2 S2V 14B): path of a voice
    /// recording the `start_image` person speaks. WAV always works; MP3, M4A
    /// and others need ffmpeg installed (`get_info` says whether it is).
    /// Make `frames` match its length (about seconds × fps).
    pub audio: Option<String>,
    /// ControlNet: follow this picture's layout (image id or file path).
    /// SD 1.5, SDXL and Z-Image models; `get_capabilities` lists the types
    /// each follows.
    #[serde(alias = "outlines")]
    pub control_image: Option<String>,
    /// What `control_image` shows: "outlines" (default: any picture, edges
    /// are found for you), "tile" (any picture, redrawn with new detail), or
    /// a ready-made map: "depth" (near = bright), "pose" (OpenPose
    /// skeleton), "lineart", "scribble", "softedge", "lines" (MLSD),
    /// "normal", "segment". Dark-on-light drawings are inverted for you.
    pub control_type: Option<String>,
    /// How closely to follow it, 0–1 (default 0.8).
    #[serde(alias = "outline_strength")]
    pub control_strength: Option<f64>,
    /// Borrow this picture's look: style, colours, subject (image id or file
    /// path); SD 1.5 and SDXL models, text to image.
    pub look: Option<String>,
    /// How strongly to borrow the look, 0–1 (default 0.6).
    pub look_strength: Option<f64>,
    /// Draw the person in these portraits (image ids or file paths, up to 4
    /// of the same person); SDXL models, text to image.
    #[serde(default)]
    pub person: Vec<String>,
    /// Seconds to wait for the images (default 240). If they take longer
    /// (videos, big batches) the call returns a job id instead: get the
    /// result with `wait_job`. 0 = return the job id at once.
    pub wait_seconds: Option<u64>,
    /// Download the recipe's missing files first (default false: the call
    /// lists what's missing and how big it is).
    #[serde(default)]
    pub download_missing: bool,
}

impl GenerateArgs {
    /// The changes these arguments ask for.
    /// `image_path` turns an image id or path into a file.
    pub fn changes(&self, image_path: impl Fn(&str) -> PathBuf) -> anyhow::Result<RecipeChanges> {
        Ok(RecipeChanges {
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            seed: self.seed.clone().map(seed).transpose()?,
            steps: self.steps,
            cfg: self.cfg,
            guidance: self.guidance,
            sampler: named(self.sampler.as_deref(), Sampler::ALL)?,
            scheduler: named(self.scheduler.as_deref(), Scheduler::ALL)?,
            rng: None,
            size: self
                .size
                .as_deref()
                .map(str::parse::<Size>)
                .transpose()
                .map_err(anyhow::Error::msg)?,
            checkpoint: self.checkpoint.clone(),
            loras: self
                .loras
                .iter()
                .map(|l| (l.name.clone(), l.weight.unwrap_or(1.0)))
                .collect(),
            remove_loras: self.remove_loras.clone(),
            input: self.input(&image_path)?,
            control: self.control(&image_path)?,
            look: self.look.as_deref().map(|l| Look {
                image: image_path(l),
                strength: self.look_strength.unwrap_or(Look::STRENGTH).clamp(0.0, 1.0),
            }),
            person: (!self.person.is_empty()).then(|| Person {
                images: self.person.iter().map(|p| image_path(p)).collect(),
            }),
        })
    }

    fn control(&self, image_path: &impl Fn(&str) -> PathBuf) -> anyhow::Result<Option<Control>> {
        let Some(image) = &self.control_image else {
            if self.control_type.is_some() {
                anyhow::bail!("control_type needs a control_image");
            }
            return Ok(None);
        };
        let kind = self
            .control_type
            .as_deref()
            .map(|k| control_kind(k.trim()))
            .transpose()?
            .unwrap_or_default();
        Ok(Some(Control {
            image: image_path(image),
            kind,
            strength: self
                .control_strength
                .unwrap_or(Control::STRENGTH)
                .clamp(0.0, 1.0),
        }))
    }

    fn input(&self, image_path: &impl Fn(&str) -> PathBuf) -> anyhow::Result<Option<InputImage>> {
        let Some(start) = &self.start_image else {
            if self.mask.is_some()
                || !self.mask_shapes.is_empty()
                || self.extend.is_some()
                || self.end_image.is_some()
                || self.audio.is_some()
            {
                anyhow::bail!("mask, mask_shapes, extend, end_image and audio need a start_image");
            }
            return Ok(None);
        };
        let shapes = shapes(&self.mask_shapes)?;
        let extend = self
            .extend
            .as_deref()
            .map(str::parse::<Extend>)
            .transpose()
            .map_err(|e| anyhow::anyhow!("extend: {e}"))?;
        let usual = if extend.is_some() {
            InputImage::EXTEND_STRENGTH
        } else {
            InputImage::STRENGTH
        };
        Ok(Some(InputImage {
            path: image_path(start),
            strength: self.strength.unwrap_or(usual).clamp(0.0, 1.0),
            mask: self.mask.as_deref().map(PathBuf::from),
            extend,
            references: self.references.iter().map(|r| image_path(r)).collect(),
            shapes,
            invert: self.mask_invert,
            feather: self.mask_feather,
            end: self.end_image.as_deref().map(image_path),
            audio: self.audio.as_deref().map(PathBuf::from),
        }))
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PreviewMaskArgs {
    /// The picture to inpaint: an image id from `history`/`generate`, or a file path.
    pub start_image: String,
    /// Path of a black-and-white picture, white where to repaint.
    pub mask: Option<String>,
    /// Areas to repaint (as in `generate`).
    #[serde(default)]
    pub mask_shapes: Vec<MaskShapeArg>,
    /// Repaint everything except the mask.
    #[serde(default)]
    pub mask_invert: bool,
}

impl PreviewMaskArgs {
    /// The start picture and mask as a recipe input.
    pub fn input(&self, image_path: impl Fn(&str) -> PathBuf) -> anyhow::Result<InputImage> {
        Ok(InputImage {
            path: image_path(&self.start_image),
            mask: self.mask.as_deref().map(PathBuf::from),
            shapes: shapes(&self.mask_shapes)?,
            invert: self.mask_invert,
            ..InputImage::default()
        })
    }
}

/// An area to repaint, as a share of the picture (0–1 from its top-left
/// corner). Boxes and ellipses take x, y, width, height; sides take amount.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct MaskShapeArg {
    /// "box", "ellipse" (inside its box), or a side: "left", "right", "top",
    /// "bottom".
    pub shape: String,
    /// Box/ellipse: left edge, 0–1 of the width.
    pub x: Option<f64>,
    /// Box/ellipse: top edge, 0–1 of the height.
    pub y: Option<f64>,
    /// Box/ellipse: width, 0–1 of the picture's width.
    pub width: Option<f64>,
    /// Box/ellipse: height, 0–1 of the picture's height.
    pub height: Option<f64>,
    /// Side: how deep the strip reaches, 0–1 (default 0.5: "left half").
    pub amount: Option<f64>,
}

impl MaskShapeArg {
    fn shape(&self) -> anyhow::Result<MaskShape> {
        let rect = || -> anyhow::Result<(f64, f64, f64, f64)> {
            match (self.x, self.y, self.width, self.height) {
                (Some(x), Some(y), Some(w), Some(h)) => Ok((x, y, w, h)),
                _ => anyhow::bail!("{}: give x, y, width and height (0–1)", self.shape),
            }
        };
        let side = |side| MaskShape::Side {
            side,
            amount: self.amount.unwrap_or(0.5),
        };
        let shape = match self.shape.trim().to_lowercase().as_str() {
            "box" | "rectangle" | "rect" => {
                let (x, y, width, height) = rect()?;
                MaskShape::Box {
                    x,
                    y,
                    width,
                    height,
                }
            }
            "ellipse" | "circle" | "oval" => {
                let (x, y, width, height) = rect()?;
                MaskShape::Ellipse {
                    x,
                    y,
                    width,
                    height,
                }
            }
            "left" => side(Side::Left),
            "right" => side(Side::Right),
            "top" => side(Side::Top),
            "bottom" => side(Side::Bottom),
            other => anyhow::bail!(
                "mask shape \"{other}\": use box, ellipse, left, right, top or bottom"
            ),
        };
        shape
            .check()
            .map_err(|e| anyhow::anyhow!("{}: {e}", self.shape))?;
        Ok(shape)
    }
}

/// A control type by its name or a common other name for it.
fn control_kind(name: &str) -> anyhow::Result<ControlKind> {
    let name = name.to_lowercase();
    let known = match name.as_str() {
        "canny" | "edges" | "edge" => "outlines",
        "openpose" | "skeleton" => "pose",
        "hed" | "pidi" | "soft_edge" => "softedge",
        "mlsd" | "straight_lines" => "lines",
        "seg" | "segmentation" => "segment",
        "line_art" | "lines_art" => "lineart",
        "sketch" => "scribble",
        "normalbae" | "normal_map" => "normal",
        other => other,
    };
    known.parse().map_err(|_| {
        let all: Vec<_> = ControlKind::ALL.iter().map(|k| k.as_str()).collect();
        anyhow::anyhow!("control_type \"{name}\": use one of {}", all.join(", "))
    })
}

/// The shapes as domain values.
pub fn shapes(args: &[MaskShapeArg]) -> anyhow::Result<Vec<MaskShape>> {
    args.iter().map(MaskShapeArg::shape).collect()
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct JobArgs {
    /// The job id `generate` or `upscale` returned.
    pub job: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WaitJobArgs {
    /// The job id `generate` or `upscale` returned.
    pub job: String,
    /// Seconds to wait at most (default and limit 240).
    pub seconds: Option<u64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UpscaleArgs {
    /// An image id from `history`/`generate`, or a file path.
    pub image: String,
    /// 2 or 4 (default 2).
    pub scale: Option<u32>,
    /// Also redraw lightly with the image's own recipe for new detail (slower).
    #[serde(default)]
    pub detail: bool,
    /// Restore with SeedVR2 instead: fixes blur, noise and lost detail on any
    /// image, no prompt needed (first use downloads it; slower).
    #[serde(default)]
    pub restore: bool,
    /// Seconds to wait (default 240); longer returns a job id for `wait_job`.
    pub wait_seconds: Option<u64>,
}

fn seed(arg: SeedArg) -> anyhow::Result<SeedChoice> {
    match arg {
        SeedArg::Number(n) => Ok(SeedChoice::Fixed(n)),
        SeedArg::Negative(n) => Ok(u64::try_from(n).map_or(SeedChoice::Random, SeedChoice::Fixed)),
        SeedArg::Text(t) => t.parse().map_err(|e: String| anyhow::anyhow!("seed: {e}")),
    }
}

/// Parses a sampler or scheduler name; the error lists the valid ones.
fn named<T>(text: Option<&str>, all: &[T]) -> anyhow::Result<Option<T>>
where
    T: Copy + std::fmt::Display + std::str::FromStr,
{
    let Some(text) = text else { return Ok(None) };
    text.parse().map(Some).map_err(|_| {
        let valid: Vec<String> = all.iter().map(ToString::to_string).collect();
        anyhow::anyhow!("unknown name \"{text}\"; use one of: {}", valid.join(", "))
    })
}

/// A recipe object as a recipe, fitted to its checkpoint; returns what fitting changed.
pub fn recipe(object: RecipeObject) -> anyhow::Result<(Recipe, Vec<String>)> {
    let recipe: Recipe = serde_json::from_value(Value::Object(object))
        .map_err(|e| anyhow::anyhow!("invalid recipe: {e}"))?;
    let fitted = validate(recipe)?;
    let notes = fitted.warnings.iter().map(ToString::to_string).collect();
    Ok((fitted.recipe, notes))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use picasso_service::SeedChoice;
    use picasso_service::domain::Sampler;
    use serde_json::json;

    use super::GenerateArgs;

    fn path(id: &str) -> PathBuf {
        PathBuf::from(id)
    }

    fn args(value: serde_json::Value) -> GenerateArgs {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn turns_arguments_into_changes() {
        let c = args(json!({
            "seed": "random", "sampler": "euler_a", "size": "832x1216",
            "loras": [{"name": "detail"}, {"name": "style", "weight": 0.6}]
        }))
        .changes(path)
        .unwrap();
        assert_eq!(c.seed, Some(SeedChoice::Random));
        assert_eq!(c.sampler, Some(Sampler::EulerA));
        assert_eq!(c.size.map(|s| (s.width, s.height)), Some((832, 1216)));
        assert_eq!(c.loras, [("detail".into(), 1.0), ("style".into(), 0.6)]);

        let seeds = |v| args(json!({ "seed": v })).changes(path).unwrap().seed;
        assert_eq!(seeds(json!(42)), Some(SeedChoice::Fixed(42)));
        assert_eq!(seeds(json!(-1)), Some(SeedChoice::Random));
        assert_eq!(seeds(json!(u64::MAX)), Some(SeedChoice::Fixed(u64::MAX)));
    }

    #[test]
    fn bad_names_list_the_valid_ones() {
        let err = args(json!({ "scheduler": "nope" }))
            .changes(path)
            .unwrap_err();
        assert!(err.to_string().contains("karras"), "{err}");
        assert!(args(json!({ "size": "big" })).changes(path).is_err());
    }
}
