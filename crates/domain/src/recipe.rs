//! The Recipe: everything needed to generate one image. Stored as TOML,
//! exchanged as JSON over MCP; same shape for both.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::control::Control;
use crate::mask_shape::MaskShape;

use crate::resource::{LoraRef, ModelRef, ResourceKind};
use crate::sampling::{Rng, Sampler, Scheduler};
use crate::string_enum::string_enum;

/// Current recipe format version.
pub const RECIPE_VERSION: u32 = 1;

/// Everything needed to generate one image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// Format version, see [`RECIPE_VERSION`].
    pub version: u32,
    /// Optional human name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Where the recipe came from, if imported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    /// The base model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<ModelRef>,
    /// A separately chosen VAE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae: Option<ModelRef>,
    /// LoRAs with strengths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<LoraRef>,
    /// Textual-inversion embeddings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embeddings: Vec<ModelRef>,
    /// Prompt text.
    pub prompt: Prompt,
    /// Sampling settings.
    pub sampling: Sampling,
    /// Hires fix (second pass).
    #[serde(default)]
    pub hires: Hires,
    /// Start image: image to image, inpainting, outpainting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<InputImage>,
    /// Video models: how long a clip to make.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<Video>,
    /// Follow another picture's layout: outlines, depth, pose, … (ControlNet).
    #[serde(default, alias = "outlines", skip_serializing_if = "Option::is_none")]
    pub control: Option<Control>,
    /// Borrow another picture's look (IP-Adapter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<Look>,
    /// Draw the person in these portraits (PhotoMaker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person: Option<Person>,
}

/// A picture whose look (style, colours, subject) the new one borrows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Look {
    pub image: PathBuf,
    /// How strongly, 0–1.
    pub strength: f64,
}

/// Portraits of one person to draw in a new picture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Person {
    pub images: Vec<PathBuf>,
}

impl Look {
    /// Clearly there, with room for the prompt.
    pub const STRENGTH: f64 = 0.6;
}

/// A clip's length and speed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Video {
    /// Frames to make (the model may round to its own step, e.g. 4n+1).
    pub frames: u32,
    /// Frames per second.
    pub fps: u32,
}

impl Video {
    /// Seconds of video.
    #[must_use]
    pub fn seconds(self) -> f64 {
        f64::from(self.frames) / f64::from(self.fps.max(1))
    }

    /// The same speed, about `seconds` long, in the 4n+1 frame steps video
    /// models take.
    #[must_use]
    pub fn lasting(self, seconds: f64) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let frames = (seconds.max(0.0) * f64::from(self.fps)).round() as u32;
        Self {
            frames: frames / 4 * 4 + 1,
            ..self
        }
    }
}

/// An image to start from instead of noise.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InputImage {
    /// The start image.
    pub path: PathBuf,
    /// How much to change it, 0–1 (A1111's denoising strength).
    pub strength: f64,
    /// Inpainting: a grayscale image, white where to repaint. Elsewhere the
    /// start image is kept exactly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<PathBuf>,
    /// Outpainting: pixels to add on each side of the start image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extend: Option<Extend>,
    /// Edit models: more pictures to take from ("put the hat from the second
    /// picture on her"), after the start image.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<PathBuf>,
    /// Inpainting: areas to repaint, described rather than painted; added to
    /// `mask` when both are given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapes: Vec<MaskShape>,
    /// Inpainting: repaint everything except the mask.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invert: bool,
    /// Inpainting: how wide, in pixels, the band is where the new picture
    /// fades into the old; `None` = chosen from the mask's size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feather: Option<u32>,
    /// Video: the picture the clip ends on (first-and-last-frame models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<PathBuf>,
    /// Video: the voice a speech-to-video model lip-syncs the picture to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<PathBuf>,
}

impl InputImage {
    /// Whether anything says where to repaint.
    #[must_use]
    pub fn masked(&self) -> bool {
        self.mask.is_some() || !self.shapes.is_empty()
    }
}

/// Pixels added around an image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extend {
    pub left: u32,
    pub right: u32,
    pub top: u32,
    pub bottom: u32,
}

impl Extend {
    /// The size of a `width`×`height` image after extending.
    #[must_use]
    pub const fn around(self, width: u32, height: u32) -> (u32, u32) {
        (
            width + self.left + self.right,
            height + self.top + self.bottom,
        )
    }

    /// Nothing added.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.left == 0 && self.right == 0 && self.top == 0 && self.bottom == 0
    }
}

impl std::str::FromStr for Extend {
    type Err = String;

    /// `256` (every side) or `LEFT,RIGHT,TOP,BOTTOM`, e.g. `256,256,0,0`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || format!("\"{s}\": use one number or LEFT,RIGHT,TOP,BOTTOM");
        let sides = s
            .split(',')
            .map(|n| n.trim().parse::<u32>().map_err(|_| bad()))
            .collect::<Result<Vec<_>, _>>()?;
        match sides[..] {
            [all] => Ok(Self {
                left: all,
                right: all,
                top: all,
                bottom: all,
            }),
            [left, right, top, bottom] => Ok(Self {
                left,
                right,
                top,
                bottom,
            }),
            _ => Err(bad()),
        }
    }
}

/// Usual strengths: how much of the start image may change.
impl InputImage {
    /// Image to image and inpainting (A1111's default).
    pub const STRENGTH: f64 = 0.75;
    /// Outpainting: the new margins are drawn from scratch.
    pub const EXTEND_STRENGTH: f64 = 1.0;

    /// Image to image: no mask, no extension.
    #[must_use]
    pub const fn new(path: PathBuf, strength: f64) -> Self {
        Self {
            path,
            strength,
            mask: None,
            extend: None,
            references: Vec::new(),
            shapes: Vec::new(),
            invert: false,
            feather: None,
            end: None,
            audio: None,
        }
    }
}

string_enum! {
    /// How a recipe entered the app.
    pub enum SourceKind {
        Civitai => "civitai",
        Png => "png",
    }
}

string_enum! {
    /// The tool that made the source image; decides the RNG to reproduce it.
    pub enum Tool {
        A1111 => "a1111",
        ComfyUi => "comfyui",
        Civitai => "civitai",
        Unknown => "unknown",
    }
}

impl Tool {
    /// The RNG that reproduces this tool's seeds.
    #[must_use]
    pub const fn rng(self) -> Rng {
        match self {
            // Civitai's generator: CPU noise (checked by reproducing its
            // images), except for SD 1.x, see the importer.
            Self::ComfyUi | Self::Civitai => Rng::Cpu,
            Self::A1111 | Self::Unknown => Rng::Cuda,
        }
    }
}

/// Provenance of an imported recipe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    /// Import route.
    pub kind: SourceKind,
    /// Original link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Civitai image id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_id: Option<u64>,
    /// Tool that made the source image.
    pub tool: Tool,
    /// Parts of the original that this app cannot reproduce.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_reproduced: Vec<String>,
    /// The original was one image of a batch and the metadata gives the
    /// batch's first seed, not its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<Batch>,
}

/// A batch the original image came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Batch {
    /// Images in the batch; image `n` used seed `first_seed + n`.
    pub count: u32,
    /// The seed in the metadata.
    pub first_seed: u64,
}

/// Prompt text.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    /// What to draw.
    pub positive: String,
    /// What to avoid (families with negative prompts only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative: Option<String>,
}

/// Sampling settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// Noise seed.
    pub seed: u64,
    /// Denoising steps.
    pub steps: u32,
    /// Sampling method.
    pub sampler: Sampler,
    /// Sigma schedule; `None` = the model's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<Scheduler>,
    /// CFG scale (families with CFG).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// Distilled guidance (Flux).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f64>,
    /// CLIP skip, 1 = none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_skip: Option<u32>,
    /// Noise generator.
    pub rng: Rng,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Hires fix: upscale, then a second denoising pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hires {
    /// Whether the second pass runs.
    pub enabled: bool,
    /// Upscale factor.
    pub scale: f64,
    /// Denoising strength of the second pass.
    pub denoise: f64,
    /// Second-pass steps; 0 = same as the first pass.
    pub steps: u32,
    /// Upscaler name, e.g. `Latent`.
    pub upscaler: String,
}

impl Default for Hires {
    fn default() -> Self {
        Self {
            enabled: false,
            scale: 1.5,
            denoise: 0.4,
            steps: 0,
            upscaler: "Latent".to_owned(),
        }
    }
}

/// Error converting a recipe to or from TOML.
#[derive(Debug, thiserror::Error)]
pub enum RecipeFormatError {
    /// Text is not a valid recipe.
    #[error("invalid recipe: {0}")]
    Parse(#[from] toml::de::Error),
    /// Recipe could not be written.
    #[error("cannot write recipe: {0}")]
    Write(#[from] toml::ser::Error),
    /// Recipe is from a newer app version.
    #[error("recipe version {0} is newer than this app supports ({RECIPE_VERSION})")]
    UnsupportedVersion(u32),
}

impl Recipe {
    /// Parses a TOML recipe.
    pub fn from_toml(text: &str) -> Result<Self, RecipeFormatError> {
        let recipe: Self = toml::from_str(text)?;
        if recipe.version > RECIPE_VERSION {
            return Err(RecipeFormatError::UnsupportedVersion(recipe.version));
        }
        Ok(recipe)
    }

    /// Writes the recipe as TOML.
    pub fn to_toml(&self) -> Result<String, RecipeFormatError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Every model file the recipe references, with its kind.
    pub fn model_refs(&self) -> impl Iterator<Item = (ResourceKind, &ModelRef)> {
        let ckpt = self
            .checkpoint
            .iter()
            .map(|m| (ResourceKind::Checkpoint, m));
        let vae = self.vae.iter().map(|m| (ResourceKind::Vae, m));
        let loras = self.loras.iter().map(|l| (ResourceKind::Lora, &l.model));
        let embs = self.embeddings.iter().map(|m| (ResourceKind::Embedding, m));
        ckpt.chain(vae).chain(loras).chain(embs)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::family::ModelFamily;
    use crate::sha256::Sha256;

    pub(crate) fn sample() -> Recipe {
        let hash = |c: char| Some(Sha256::parse(&c.to_string().repeat(64)).unwrap());
        Recipe {
            version: RECIPE_VERSION,
            name: Some("red coat".into()),
            source: Some(Source {
                kind: SourceKind::Civitai,
                url: Some("https://civitai.red/images/123456".into()),
                image_id: Some(123_456),
                tool: Tool::Civitai,
                not_reproduced: vec!["ADetailer".into()],
                batch: Some(Batch {
                    count: 4,
                    first_seed: 1_234_567,
                }),
            }),
            checkpoint: Some(ModelRef {
                name: "Sample checkpoint v1.0".into(),
                sha256: hash('a'),
                civitai_version_id: Some(200_001),
                family: Some(ModelFamily::Sdxl),
            }),
            vae: None,
            loras: vec![LoraRef {
                model: ModelRef {
                    name: "Soft style".into(),
                    sha256: hash('b'),
                    civitai_version_id: Some(200_002),
                    family: Some(ModelFamily::Sdxl),
                },
                weight: 0.8,
                triggers_added: vec![],
            }],
            embeddings: vec![ModelRef::named("unknown-embedding")],
            prompt: Prompt {
                positive: "masterpiece, (red coat:1.2)".into(),
                negative: Some("lowres".into()),
            },
            sampling: Sampling {
                seed: 1_234_567,
                steps: 25,
                sampler: Sampler::Euler,
                scheduler: Some(Scheduler::Karras),
                cfg: Some(4.0),
                guidance: None,
                clip_skip: Some(2),
                rng: Rng::Cuda,
                width: 832,
                height: 1216,
            },
            hires: Hires::default(),
            input: None,
            video: None,
            control: None,
            look: None,
            person: None,
        }
    }

    #[test]
    fn toml_round_trip_is_lossless() {
        let recipe = sample();
        let text = recipe.to_toml().unwrap();
        assert_eq!(Recipe::from_toml(&text).unwrap(), recipe, "\n{text}");
        assert!(text.contains("weight = 0.8"), "\n{text}");
    }

    #[test]
    fn rejects_newer_versions() {
        let mut recipe = sample();
        recipe.version = RECIPE_VERSION + 1;
        let text = recipe.to_toml().unwrap();
        assert!(matches!(
            Recipe::from_toml(&text),
            Err(RecipeFormatError::UnsupportedVersion(_))
        ));
    }

    #[test]
    fn lists_all_model_refs() {
        let kinds: Vec<_> = sample().model_refs().map(|(k, _)| k).collect();
        assert_eq!(
            kinds,
            [
                ResourceKind::Checkpoint,
                ResourceKind::Lora,
                ResourceKind::Embedding
            ]
        );
    }

    #[test]
    fn a_clip_length_lands_on_whole_frame_steps() {
        let v = Video {
            frames: 49,
            fps: 24,
        };
        assert_eq!(v.lasting(3.0).frames, 73);
        assert_eq!(v.lasting(1.0).frames, 25);
        assert_eq!(v.lasting(0.0).frames, 1);
        assert!((v.lasting(2.0).seconds() - 2.0).abs() < 0.1);
    }
}
