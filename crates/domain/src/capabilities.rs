//! What each model family supports. This table decides which recipe fields
//! exist in every front end (GUI, CLI, MCP).

use crate::control::ControlSet;
use crate::extra_file::ExtraFile;
use crate::family::ModelFamily;
use crate::recipe::Video;
use crate::sampling::{Rng, Sampler, Scheduler};

/// An image size in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

const fn size(width: u32, height: u32) -> Size {
    Size { width, height }
}

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

impl std::str::FromStr for Size {
    type Err = String;

    /// `832x1216`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || format!("size \"{s}\": use WIDTHxHEIGHT, e.g. 832x1216");
        let (w, h) = s.split_once(['x', 'X', '×']).ok_or_else(bad)?;
        Ok(size(
            w.trim().parse().map_err(|_| bad())?,
            h.trim().parse().map_err(|_| bad())?,
        ))
    }
}

/// Settings a new recipe starts with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Defaults {
    /// Denoising steps.
    pub steps: u32,
    /// Sampling method.
    pub sampler: Sampler,
    /// Sigma schedule; `None` = the model's default.
    pub scheduler: Option<Scheduler>,
    /// CFG scale, for families with CFG.
    pub cfg: Option<f64>,
    /// Distilled guidance, for families with it.
    pub guidance: Option<f64>,
    /// Noise generator the family's usual tools use.
    pub rng: Rng,
}

/// The fields and files a family supports.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // one flag per optional recipe field, by design
pub struct Capabilities {
    /// Negative prompt.
    pub negative_prompt: bool,
    /// Classifier-free guidance scale.
    pub cfg: bool,
    /// Distilled guidance (Flux).
    pub guidance: bool,
    /// Sigma scheduler choice.
    pub scheduler: bool,
    /// CLIP skip.
    pub clip_skip: bool,
    /// Choosing a separate VAE.
    pub vae_choice: bool,
    /// Textual-inversion embeddings.
    pub embeddings: bool,
    /// Instruction editing: the start picture is a reference the prompt
    /// talks about ("make her hair silver"), not noise to start from.
    pub edit: bool,
    /// Video models: the clip a new recipe makes. `None` = pictures.
    pub video: Option<Video>,
    /// The ControlNets that guide a picture's layout, when the family has them.
    pub control: Option<ControlSet>,
    /// The IP-Adapter that borrows a picture's look, when the family has one.
    pub look: Option<ExtraFile>,
    /// The PhotoMaker that draws a person from portraits, when the family has one.
    pub person: Option<ExtraFile>,
    /// Sizes the family was trained for, most common first.
    pub native_sizes: &'static [Size],
    /// Files needed besides the checkpoint.
    pub extra_files: &'static [ExtraFile],
    /// Settings a new recipe starts with.
    pub defaults: Defaults,
}

const SD1: Capabilities = Capabilities {
    negative_prompt: true,
    cfg: true,
    guidance: false,
    scheduler: true,
    clip_skip: true,
    vae_choice: true,
    embeddings: true,
    edit: false,
    video: None,
    control: Some(ControlSet::Sd15),
    look: Some(ExtraFile::LookSd15),
    person: None,
    native_sizes: &[
        size(512, 768),
        size(768, 512),
        size(512, 512),
        size(512, 640),
        size(640, 512),
        size(448, 768),
        size(768, 448),
    ],
    extra_files: &[],
    defaults: Defaults {
        steps: 25,
        sampler: Sampler::DpmPp2m,
        scheduler: Some(Scheduler::Karras),
        cfg: Some(7.0),
        guidance: None,
        rng: Rng::Cuda,
    },
};

/// SDXL's training buckets (about one megapixel), portrait first.
const SDXL_BUCKETS: &[Size] = &[
    size(832, 1216),
    size(1024, 1024),
    size(1216, 832),
    size(896, 1152),
    size(1152, 896),
    size(768, 1344),
    size(1344, 768),
    size(640, 1536),
    size(1536, 640),
];

const SDXL: Capabilities = Capabilities {
    native_sizes: SDXL_BUCKETS,
    control: Some(ControlSet::Sdxl),
    look: Some(ExtraFile::LookSdxl),
    person: Some(ExtraFile::PersonSdxl),
    defaults: Defaults {
        steps: 30,
        cfg: Some(6.0),
        ..SD1.defaults
    },
    ..SD1
};

const FLUX: Capabilities = Capabilities {
    negative_prompt: false,
    cfg: false,
    guidance: true,
    scheduler: false,
    clip_skip: false,
    vae_choice: false,
    embeddings: false,
    edit: false,
    video: None,
    control: None,
    look: None,
    person: None,
    native_sizes: &[
        size(896, 1152),
        size(1024, 1024),
        size(1152, 896),
        size(832, 1216),
        size(1216, 832),
        size(768, 1344),
        size(1344, 768),
    ],
    extra_files: &[ExtraFile::ClipL, ExtraFile::T5Xxl, ExtraFile::FluxAe],
    defaults: Defaults {
        steps: 20,
        sampler: Sampler::Euler,
        scheduler: None,
        cfg: None,
        guidance: Some(3.5),
        rng: Rng::Cpu,
    },
};

/// The families with a language-model text encoder (Krea 2, Anima, MOSS):
/// negative prompt and CFG, no CLIP skip, VAE and encoder fixed by the family.
const LLM_DIT: Capabilities = Capabilities {
    negative_prompt: true,
    cfg: true,
    guidance: false,
    scheduler: true,
    clip_skip: false,
    vae_choice: false,
    embeddings: false,
    edit: false,
    video: None,
    control: None,
    look: None,
    person: None,
    native_sizes: &[
        size(1024, 1024),
        size(832, 1216),
        size(1216, 832),
        size(896, 1152),
        size(1152, 896),
        size(768, 1344),
        size(1344, 768),
    ],
    extra_files: &[],
    defaults: Defaults {
        steps: 20,
        sampler: Sampler::Euler,
        scheduler: None,
        cfg: Some(4.0),
        guidance: None,
        rng: Rng::Cpu,
    },
};

const KREA2: Capabilities = Capabilities {
    native_sizes: &[
        size(832, 1248),
        size(1024, 1024),
        size(1248, 832),
        size(896, 1152),
        size(1152, 896),
        size(768, 1376),
        size(1376, 768),
    ],
    extra_files: &[ExtraFile::Qwen3Vl4b, ExtraFile::QwenImageVae],
    // Turbo's settings: most Krea 2 checkpoints on Civitai are Turbo.
    defaults: Defaults {
        steps: 8,
        cfg: Some(1.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const ANIMA: Capabilities = Capabilities {
    native_sizes: SDXL_BUCKETS,
    extra_files: &[ExtraFile::Qwen3Base06b, ExtraFile::QwenImageVae],
    defaults: Defaults {
        steps: 28,
        cfg: Some(4.5),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const MOSS_IMAGE: Capabilities = Capabilities {
    extra_files: &[
        ExtraFile::Qwen35_9b,
        ExtraFile::Qwen35Tokenizer,
        ExtraFile::Flux2Vae,
    ],
    defaults: Defaults {
        cfg: Some(3.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const Z_IMAGE_TURBO: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Qwen3_4b, ExtraFile::FluxAe],
    control: Some(ControlSet::ZImageTurbo),
    defaults: Defaults {
        steps: 8,
        cfg: Some(1.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

/// FLUX.2 Klein (distilled): 4 steps, no CFG; edits with reference pictures.
const FLUX2_KLEIN_4B: Capabilities = Capabilities {
    native_sizes: FLUX.native_sizes,
    extra_files: &[ExtraFile::Qwen3_4b, ExtraFile::Flux2Vae],
    edit: true,
    defaults: Defaults {
        steps: 4,
        cfg: Some(1.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const FLUX2_KLEIN_9B: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Qwen3_8b, ExtraFile::Flux2Vae],
    ..FLUX2_KLEIN_4B
};

const Z_IMAGE: Capabilities = Capabilities {
    control: Some(ControlSet::ZImage),
    defaults: Defaults {
        steps: 30,
        cfg: Some(4.0),
        ..LLM_DIT.defaults
    },
    ..Z_IMAGE_TURBO
};

/// Qwen Image's training sizes, rounded to multiples of 16.
const QWEN_IMAGE: Capabilities = Capabilities {
    native_sizes: &[
        size(1328, 1328),
        size(1056, 1584),
        size(1584, 1056),
        size(1104, 1472),
        size(1472, 1104),
        size(928, 1664),
        size(1664, 928),
    ],
    extra_files: &[ExtraFile::Qwen25Vl7b, ExtraFile::QwenImageVae],
    defaults: Defaults {
        steps: 20,
        cfg: Some(2.5),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

/// Chroma: Flux's shape without distilled guidance, so with CFG and a
/// negative prompt.
const CHROMA: Capabilities = Capabilities {
    native_sizes: FLUX.native_sizes,
    extra_files: &[ExtraFile::T5Xxl, ExtraFile::FluxAe],
    defaults: Defaults {
        steps: 26,
        cfg: Some(4.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

/// Chroma drawing pixels: no VAE.
const CHROMA_RADIANCE: Capabilities = Capabilities {
    extra_files: &[ExtraFile::T5Xxl],
    ..CHROMA
};

const ERNIE_IMAGE_TURBO: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Ministral3b, ExtraFile::Flux2Vae],
    defaults: Defaults {
        steps: 8,
        cfg: Some(1.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const ERNIE_IMAGE: Capabilities = Capabilities {
    defaults: Defaults {
        steps: 30,
        cfg: Some(5.0),
        ..LLM_DIT.defaults
    },
    ..ERNIE_IMAGE_TURBO
};

const OVIS_IMAGE: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Ovis25, ExtraFile::FluxAe],
    defaults: Defaults {
        steps: 30,
        cfg: Some(5.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const LONGCAT_IMAGE: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Qwen25Vl7b, ExtraFile::FluxAe],
    defaults: Defaults {
        steps: 30,
        cfg: Some(5.0),
        sampler: Sampler::Euler,
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const LONGCAT_IMAGE_EDIT: Capabilities = Capabilities {
    edit: true,
    ..LONGCAT_IMAGE
};

/// SD 3.5: three text encoders; the VAE comes in the checkpoint.
const SD35: Capabilities = Capabilities {
    extra_files: &[ExtraFile::ClipL, ExtraFile::ClipG, ExtraFile::T5Xxl],
    defaults: Defaults {
        steps: 28,
        cfg: Some(4.5),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

const SD35_TURBO: Capabilities = Capabilities {
    defaults: Defaults {
        steps: 4,
        cfg: Some(1.0),
        ..SD35.defaults
    },
    ..SD35
};

/// FLUX.1 Kontext: Flux that edits a reference picture.
const FLUX_KONTEXT: Capabilities = Capabilities {
    edit: true,
    defaults: Defaults {
        steps: 28,
        guidance: Some(2.5),
        ..FLUX.defaults
    },
    ..FLUX
};

/// Qwen Image Edit (and 2509, 2511): Qwen Image that edits reference pictures.
const QWEN_IMAGE_EDIT: Capabilities = Capabilities {
    edit: true,
    ..QWEN_IMAGE
};

/// Wan 2.2 TI2V 5B: text or picture to video, 24 fps, 720p-class.
const WAN22_5B: Capabilities = Capabilities {
    video: Some(Video {
        frames: 49,
        fps: 24,
    }),
    native_sizes: &[
        size(704, 1280),
        size(1280, 704),
        size(832, 480),
        size(480, 832),
        size(960, 960),
    ],
    extra_files: &[ExtraFile::Umt5Xxl, ExtraFile::Wan22Vae],
    defaults: Defaults {
        steps: 30,
        cfg: Some(5.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

/// Wan 2.1 text to video (1.3B and 14B), 16 fps, 480p.
const WAN21: Capabilities = Capabilities {
    video: Some(Video {
        frames: 33,
        fps: 16,
    }),
    native_sizes: &[
        size(832, 480),
        size(480, 832),
        size(624, 624),
        size(1280, 720),
        size(720, 1280),
    ],
    extra_files: &[ExtraFile::Umt5Xxl, ExtraFile::Wan21Vae],
    defaults: Defaults {
        steps: 30,
        cfg: Some(6.0),
        ..LLM_DIT.defaults
    },
    ..LLM_DIT
};

/// Wan 2.1 picture to video: also reads the start picture with CLIP vision.
const WAN21_I2V: Capabilities = Capabilities {
    extra_files: &[
        ExtraFile::Umt5Xxl,
        ExtraFile::Wan21Vae,
        ExtraFile::ClipVisionH,
    ],
    ..WAN21
};

impl ModelFamily {
    /// The tiny decoder that draws sharp previews for this family's latents,
    /// when there is one.
    #[must_use]
    pub fn preview_decoder(self) -> Option<ExtraFile> {
        let uses = |vae: ExtraFile| self.capabilities().extra_files.contains(&vae);
        match self {
            Self::Sd1 => Some(ExtraFile::TaeSd),
            Self::Sdxl => Some(ExtraFile::TaeSdxl),
            Self::Sd35 | Self::Sd35Turbo => Some(ExtraFile::TaeSd3),
            _ if uses(ExtraFile::FluxAe) => Some(ExtraFile::TaeFlux),
            _ if uses(ExtraFile::Flux2Vae) => Some(ExtraFile::TaeFlux2),
            _ => None,
        }
    }

    /// The capability row for this family.
    #[must_use]
    pub const fn capabilities(self) -> Capabilities {
        match self {
            Self::Sd1 => SD1,
            Self::Sdxl => SDXL,
            Self::Flux => FLUX,
            Self::Krea2 => KREA2,
            Self::Anima => ANIMA,
            Self::MossImage => MOSS_IMAGE,
            Self::ZImageTurbo => Z_IMAGE_TURBO,
            Self::ZImage => Z_IMAGE,
            Self::QwenImage => QWEN_IMAGE,
            Self::Chroma => CHROMA,
            Self::ChromaRadiance => CHROMA_RADIANCE,
            Self::ErnieImageTurbo => ERNIE_IMAGE_TURBO,
            Self::ErnieImage => ERNIE_IMAGE,
            Self::OvisImage => OVIS_IMAGE,
            Self::LongcatImage => LONGCAT_IMAGE,
            Self::LongcatImageEdit => LONGCAT_IMAGE_EDIT,
            Self::Sd35 => SD35,
            Self::Sd35Turbo => SD35_TURBO,
            Self::FluxKontext => FLUX_KONTEXT,
            Self::QwenImageEdit => QWEN_IMAGE_EDIT,
            Self::Flux2Klein4b => FLUX2_KLEIN_4B,
            Self::Flux2Klein9b => FLUX2_KLEIN_9B,
            Self::Wan22Ti2v5b => WAN22_5B,
            Self::Wan21 => WAN21,
            Self::Wan21I2v => WAN21_I2V,
        }
    }
}

impl Capabilities {
    /// Capabilities for a checkpoint whose VAE is baked in: no VAE choice.
    #[must_use]
    pub const fn with_baked_vae(self) -> Self {
        Self {
            vae_choice: false,
            ..self
        }
    }
}
