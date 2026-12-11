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
    /// Flow models: the sigma shift; `None` = the model's default.
    pub flow_shift: Option<f64>,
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
        flow_shift: None,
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

/// SD 2.x: SD 1's shape, trained at 512 and 768.
const SD2: Capabilities = Capabilities {
    control: None,
    look: None,
    native_sizes: &[
        size(768, 768),
        size(512, 512),
        size(576, 768),
        size(768, 576),
    ],
    defaults: Defaults {
        steps: 20,
        sampler: Sampler::Euler,
        scheduler: None,
        cfg: Some(7.5),
        ..SD1.defaults
    },
    ..SD1
};

/// SD-Turbo: one step, no CFG, 512.
const SD_TURBO: Capabilities = Capabilities {
    native_sizes: &[size(512, 512)],
    defaults: Defaults {
        steps: 1,
        scheduler: Some(Scheduler::Discrete),
        cfg: Some(1.0),
        ..SD2.defaults
    },
    ..SD2
};

/// SDXL-Turbo: one step, no CFG, 512.
const SDXL_TURBO: Capabilities = Capabilities {
    native_sizes: &[size(512, 512)],
    control: None,
    look: None,
    person: None,
    defaults: Defaults {
        steps: 1,
        sampler: Sampler::Euler,
        scheduler: None,
        cfg: Some(1.0),
        ..SDXL.defaults
    },
    ..SDXL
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
        flow_shift: None,
    },
};

/// FLUX.1 Fill: repaints masked areas; strong distilled guidance.
const FLUX_FILL: Capabilities = Capabilities {
    defaults: Defaults {
        guidance: Some(30.0),
        ..FLUX.defaults
    },
    ..FLUX
};

/// FLUX.1 Canny: the model follows outlines by itself.
const FLUX_CANNY: Capabilities = Capabilities {
    control: Some(ControlSet::FluxCanny),
    ..FLUX_FILL
};

const FLUX_DEPTH: Capabilities = Capabilities {
    control: Some(ControlSet::FluxDepth),
    defaults: Defaults {
        guidance: Some(10.0),
        ..FLUX.defaults
    },
    ..FLUX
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
        flow_shift: None,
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

/// Undistilled Klein: CFG, a negative prompt and more steps.
const FLUX2_KLEIN_BASE_4B: Capabilities = Capabilities {
    defaults: Defaults {
        steps: 20,
        cfg: Some(4.0),
        ..FLUX2_KLEIN_4B.defaults
    },
    ..FLUX2_KLEIN_4B
};

const FLUX2_KLEIN_BASE_9B: Capabilities = Capabilities {
    extra_files: FLUX2_KLEIN_9B.extra_files,
    ..FLUX2_KLEIN_BASE_4B
};

/// FLUX.2 dev: distilled guidance like FLUX.1, a Mistral text encoder, and
/// editing from reference pictures.
const FLUX2_DEV: Capabilities = Capabilities {
    negative_prompt: false,
    cfg: false,
    guidance: true,
    extra_files: &[ExtraFile::MistralSmall24b, ExtraFile::Flux2Vae],
    defaults: Defaults {
        steps: 20,
        cfg: None,
        guidance: Some(4.0),
        ..LLM_DIT.defaults
    },
    ..FLUX2_KLEIN_4B
};

/// FLUX.3 Image Klein: Qwen3-VL 4B and the FLUX.2 VAE; edits too.
const FLUX3_KLEIN: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Qwen3Vl4b, ExtraFile::Flux2Vae],
    defaults: Defaults {
        steps: 16,
        cfg: Some(1.0),
        ..FLUX2_KLEIN_4B.defaults
    },
    ..FLUX2_KLEIN_4B
};

const FLUX3_KLEIN_BASE: Capabilities = Capabilities {
    defaults: Defaults {
        steps: 20,
        cfg: Some(4.0),
        ..FLUX3_KLEIN.defaults
    },
    ..FLUX3_KLEIN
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
/// Qwen Image 2.1: a Qwen3-VL encoder, its own VAE, editing built in.
const QWEN_IMAGE_21: Capabilities = Capabilities {
    native_sizes: LLM_DIT.native_sizes,
    extra_files: &[ExtraFile::Qwen3Vl8b, ExtraFile::QwenImage21Vae],
    edit: true,
    defaults: Defaults {
        steps: 20,
        cfg: Some(1.0),
        ..LLM_DIT.defaults
    },
    ..QWEN_IMAGE
};

const QWEN_IMAGE_21_TURBO: Capabilities = Capabilities {
    defaults: Defaults {
        steps: 8,
        ..QWEN_IMAGE_21.defaults
    },
    ..QWEN_IMAGE_21
};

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
    defaults: Defaults {
        flow_shift: Some(3.0),
        ..WAN21.defaults
    },
    ..WAN21
};

/// Wan 2.1 VACE: Wan 2.1 with a stronger flow shift.
const WAN21_VACE: Capabilities = Capabilities {
    defaults: Defaults {
        flow_shift: Some(16.0),
        ..WAN21.defaults
    },
    ..WAN21
};

/// Wan 2.2 T2V A14B: the checkpoint is the low-noise expert; the
/// high-noise one comes with the family. 16 fps, 720p.
const WAN22_T2V_14B: Capabilities = Capabilities {
    native_sizes: &[
        size(1280, 720),
        size(720, 1280),
        size(832, 480),
        size(480, 832),
        size(960, 960),
    ],
    extra_files: &[
        ExtraFile::Umt5Xxl,
        ExtraFile::Wan21Vae,
        ExtraFile::Wan22T2vHighNoise,
    ],
    defaults: Defaults {
        steps: 20,
        cfg: Some(3.0),
        flow_shift: Some(12.0),
        ..WAN21.defaults
    },
    ..WAN21
};

/// Wan 2.2 I2V A14B: picture to video with two experts.
const WAN22_I2V_14B: Capabilities = Capabilities {
    extra_files: &[
        ExtraFile::Umt5Xxl,
        ExtraFile::Wan21Vae,
        ExtraFile::Wan22I2vHighNoise,
    ],
    defaults: Defaults {
        cfg: Some(3.5),
        flow_shift: Some(5.0),
        ..WAN22_T2V_14B.defaults
    },
    ..WAN22_T2V_14B
};

/// Wan 2.2 S2V 14B: a speaker picture talks to a voice, 16 fps.
const WAN22_S2V_14B: Capabilities = Capabilities {
    extra_files: &[ExtraFile::Umt5Xxl, ExtraFile::Wan21Vae, ExtraFile::Wav2vec2],
    defaults: Defaults {
        cfg: Some(4.5),
        flow_shift: Some(3.0),
        ..WAN22_T2V_14B.defaults
    },
    ..WAN22_T2V_14B
};

/// Wan 2.2 VACE-Fun A14B: VACE with two experts.
const WAN22_VACE_FUN_14B: Capabilities = Capabilities {
    extra_files: &[
        ExtraFile::Umt5Xxl,
        ExtraFile::Wan21Vae,
        ExtraFile::Wan22VaceHighNoise,
    ],
    ..WAN22_T2V_14B
};

/// Wan 2.1 FLF2V 14B: 720p, from a first and a last picture.
const WAN21_FLF2V: Capabilities = Capabilities {
    native_sizes: WAN22_T2V_14B.native_sizes,
    defaults: Defaults {
        cfg: Some(5.0),
        flow_shift: Some(16.0),
        ..WAN21.defaults
    },
    ..WAN21_I2V
};

/// LTX-2.3 dev: 24 fps, 768×512-class, frames in 8n+1 steps.
const LTX23: Capabilities = Capabilities {
    video: Some(Video {
        frames: 33,
        fps: 24,
    }),
    native_sizes: &[
        size(768, 512),
        size(512, 768),
        size(1216, 704),
        size(704, 1216),
        size(768, 768),
    ],
    extra_files: &[
        ExtraFile::Gemma3_12b,
        ExtraFile::Ltx23DevConnectors,
        ExtraFile::Ltx23Vae,
        ExtraFile::Ltx23AudioVae,
    ],
    defaults: Defaults {
        steps: 20,
        cfg: Some(3.0),
        flow_shift: None,
        ..WAN21.defaults
    },
    ..WAN21
};

/// LTX-2.3 distilled: eight steps, no CFG, longer clips.
const LTX23_DISTILLED: Capabilities = Capabilities {
    video: Some(Video {
        frames: 121,
        fps: 24,
    }),
    extra_files: &[
        ExtraFile::Gemma3_12b,
        ExtraFile::Ltx23DistilledConnectors,
        ExtraFile::Ltx23Vae,
        ExtraFile::Ltx23AudioVae,
    ],
    defaults: Defaults {
        steps: 8,
        cfg: Some(1.0),
        ..LTX23.defaults
    },
    ..LTX23
};

/// HunyuanVideo 1.5: Qwen2.5-VL plus a glyph encoder for written text.
const HUNYUAN_VIDEO_15: Capabilities = Capabilities {
    video: Some(Video {
        frames: 33,
        fps: 24,
    }),
    native_sizes: &[
        size(848, 480),
        size(480, 848),
        size(1280, 720),
        size(720, 1280),
        size(640, 640),
    ],
    extra_files: &[
        ExtraFile::Qwen25Vl7b,
        ExtraFile::Byt5Glyph,
        ExtraFile::HunyuanVideo15Vae,
    ],
    defaults: Defaults {
        steps: 20,
        cfg: Some(6.0),
        flow_shift: Some(9.0),
        ..WAN21.defaults
    },
    ..WAN21
};

const HUNYUAN_VIDEO_15_I2V: Capabilities = Capabilities {
    defaults: Defaults {
        flow_shift: Some(7.0),
        ..HUNYUAN_VIDEO_15.defaults
    },
    ..HUNYUAN_VIDEO_15
};

impl ModelFamily {
    /// Picture-to-video models: a clip starts from a picture, always.
    #[must_use]
    pub const fn needs_start(self) -> bool {
        matches!(
            self,
            Self::Wan21I2v
                | Self::Wan22I2v14b
                | Self::Wan22S2v14b
                | Self::Wan21Flf2v
                | Self::HunyuanVideo15I2v
        )
    }

    /// Video models that can end a clip on a given picture.
    #[must_use]
    pub const fn ends_on_picture(self) -> bool {
        matches!(
            self,
            Self::Wan22I2v14b | Self::Wan21Flf2v | Self::Ltx23 | Self::Ltx23Distilled
        )
    }

    /// Whether the model is driven by a voice (speech to video).
    #[must_use]
    pub const fn takes_audio(self) -> bool {
        matches!(self, Self::Wan22S2v14b)
    }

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
            Self::Wan21Vace => WAN21_VACE,
            Self::Wan21I2v => WAN21_I2V,
            Self::Wan22T2v14b => WAN22_T2V_14B,
            Self::Wan22I2v14b => WAN22_I2V_14B,
            Self::Wan22S2v14b => WAN22_S2V_14B,
            Self::Wan22VaceFun14b => WAN22_VACE_FUN_14B,
            Self::Wan21Flf2v => WAN21_FLF2V,
            Self::Flux2Dev => FLUX2_DEV,
            Self::QwenImage21 => QWEN_IMAGE_21,
            Self::QwenImage21Turbo => QWEN_IMAGE_21_TURBO,
            Self::Sd2 => SD2,
            Self::SdTurbo => SD_TURBO,
            Self::SdxlTurbo => SDXL_TURBO,
            Self::FluxFill => FLUX_FILL,
            Self::FluxCanny => FLUX_CANNY,
            Self::FluxDepth => FLUX_DEPTH,
            Self::Ltx23 => LTX23,
            Self::Ltx23Distilled => LTX23_DISTILLED,
            Self::HunyuanVideo15 => HUNYUAN_VIDEO_15,
            Self::HunyuanVideo15I2v => HUNYUAN_VIDEO_15_I2V,
            Self::Flux3Klein => FLUX3_KLEIN,
            Self::Flux3KleinBase => FLUX3_KLEIN_BASE,
            Self::Flux2KleinBase4b => FLUX2_KLEIN_BASE_4B,
            Self::Flux2KleinBase9b => FLUX2_KLEIN_BASE_9B,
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
