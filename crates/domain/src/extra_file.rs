//! Files a family needs besides the checkpoint (text encoders, VAE,
//! tokenizer). They are not in recipes: the checkpoint's family implies them,
//! unless the checkpoint file already bundles them.

use crate::resource::ResourceKind;
use crate::sha256::Sha256;

/// A family-implied file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtraFile {
    /// CLIP-L text encoder (Flux).
    ClipL,
    /// T5-XXL text encoder (Flux).
    T5Xxl,
    /// The Flux autoencoder (`ae`).
    FluxAe,
    /// Qwen Image VAE (Krea 2, Anima; same weights as Wan 2.1's).
    QwenImageVae,
    /// Qwen3-VL 4B text encoder (Krea 2).
    Qwen3Vl4b,
    /// Qwen3 0.6B base text encoder (Anima).
    Qwen3Base06b,
    /// FLUX.2 VAE (MOSS Image).
    Flux2Vae,
    /// Qwen3.5 9B text encoder (MOSS Image).
    Qwen35_9b,
    /// Qwen3.5 tokenizer (MOSS Image; its vocabulary isn't sd.cpp's built-in Qwen one).
    Qwen35Tokenizer,
    /// Qwen3 4B text encoder (Z-Image).
    Qwen3_4b,
    /// Qwen3 8B text encoder (FLUX.2 Klein 9B).
    Qwen3_8b,
    /// Mistral Small 3.2 24B text encoder (FLUX.2 dev).
    MistralSmall24b,
    /// Qwen3-VL 8B text encoder (Qwen Image 2.1).
    Qwen3Vl8b,
    /// Qwen Image 2.1 VAE (not the earlier Qwen Image one).
    QwenImage21Vae,
    /// Gemma 3 12B text encoder (LTX-2.3).
    Gemma3_12b,
    /// LTX-2.3 dev text connectors.
    Ltx23DevConnectors,
    /// LTX-2.3 distilled text connectors.
    Ltx23DistilledConnectors,
    /// LTX-2.3 video VAE.
    Ltx23Vae,
    /// LTX-2.3 audio VAE: the clip's soundtrack.
    Ltx23AudioVae,
    /// Wav2Vec2 Large English: hears the voice (Wan 2.2 S2V).
    Wav2vec2,
    /// ByT5 Small GlyphXL: reads text to draw (HunyuanVideo 1.5).
    Byt5Glyph,
    /// HunyuanVideo 1.5 VAE.
    HunyuanVideo15Vae,
    /// Qwen2.5-VL 7B text encoder (Qwen Image).
    Qwen25Vl7b,
    /// Ministral 3 3B text encoder (ERNIE Image).
    Ministral3b,
    /// Ovis 2.5 text encoder (Ovis Image).
    Ovis25,
    /// CLIP-G text encoder (SD 3.5).
    ClipG,
    /// UMT5-XXL text encoder (Wan).
    Umt5Xxl,
    /// Wan 2.2 VAE (TI2V 5B).
    Wan22Vae,
    /// Wan 2.1 VAE (every other Wan).
    Wan21Vae,
    /// CLIP vision H (Wan 2.1 picture to video).
    ClipVisionH,
    /// Wan 2.2 T2V A14B high-noise expert (the checkpoint is the low-noise one).
    Wan22T2vHighNoise,
    /// Wan 2.2 I2V A14B high-noise expert.
    Wan22I2vHighNoise,
    /// Wan 2.2 VACE-Fun A14B high-noise expert.
    Wan22VaceHighNoise,
    /// MiniMax H3 Image VAE.
    MiniMaxH3Vae,
    /// MiniMax H3 Qwen3-VL 32B text encoder.
    MiniMaxH3Encoder,
    /// RealESRGAN x4plus: photos and general images.
    EsrganPhoto,
    /// RealESRGAN x4plus anime 6B: anime and illustration.
    EsrganAnime,
    /// ControlNet 1.1 for SD 1.5, one per kind of guide.
    ControlSd15Canny,
    ControlSd15Lineart,
    ControlSd15Softedge,
    ControlSd15Scribble,
    ControlSd15Mlsd,
    ControlSd15Depth,
    ControlSd15Openpose,
    ControlSd15Normal,
    ControlSd15Seg,
    ControlSd15Tile,
    /// ControlNet Union for SDXL (every kind of guide).
    ControlSdxlUnion,
    /// Z-Image Turbo Fun ControlNet Union (edges, depth, pose).
    ControlZImageTurbo,
    /// Z-Image Turbo Fun ControlNet Tile.
    ControlZImageTurboTile,
    /// Z-Image (base) Fun ControlNet Union.
    ControlZImage,
    /// Z-Image (base) Fun ControlNet Tile.
    ControlZImageTile,
    /// IP-Adapter for SD 1.5.
    LookSd15,
    /// IP-Adapter for SDXL (reads pictures with CLIP vision H).
    LookSdxl,
    /// PhotoMaker v1 (SDXL).
    PersonSdxl,
    /// Tiny preview decoders (TAESD), one per latent space.
    TaeSd,
    TaeSdxl,
    TaeSd3,
    TaeFlux,
    TaeFlux2,
    /// SeedVR2 restoring upscaler (7B Sharp, or 3B on smaller cards).
    SeedVr2,
    /// SeedVR2's VAE.
    SeedVr2Vae,
}

/// Which model input a family file feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// CLIP-L text encoder.
    ClipL,
    /// CLIP-G text encoder.
    ClipG,
    /// T5-XXL text encoder.
    T5Xxl,
    /// Language-model text encoder (Qwen and friends).
    Llm,
    /// Tokenizer file for the language-model encoder.
    Tokenizer,
    /// Image encoder that reads a start picture (Wan 2.1 I2V).
    ClipVision,
    /// Second diffusion model for the first, noisiest steps (Wan 2.2 A14B).
    HighNoise,
    /// Layers between the text encoder and the model (LTX-2.3).
    EmbeddingsConnectors,
    /// Reads a voice for speech-to-video (Wan 2.2 S2V).
    AudioEncoder,
    /// Decodes a clip's soundtrack (LTX-2.3).
    AudioVae,
    /// ControlNet: guides the picture by another one's outlines.
    ControlNet,
    /// IP-Adapter: borrows another picture's look (run as a DGL script).
    IpAdapter,
    /// PhotoMaker: draws a person from portraits (run as a DGL script).
    PhotoMaker,
    /// Tiny decoder that draws sharp previews while sampling.
    PreviewDecoder,
    /// Autoencoder.
    Vae,
    /// Image upscaler.
    Upscaler,
}

impl Part {
    /// Whether this part encodes text: a checkpoint used with one holds the
    /// diffusion model only.
    #[must_use]
    pub const fn is_text_encoder(self) -> bool {
        matches!(self, Self::ClipL | Self::ClipG | Self::T5Xxl | Self::Llm)
    }
}

/// A file in a Hugging Face repository.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HfFile {
    /// `owner/name`.
    pub repo: &'static str,
    /// Path inside the repository.
    pub path: &'static str,
    /// Local file name; `None` = the path's last part.
    pub save_as: Option<&'static str>,
    /// Expected SHA256.
    pub sha256: &'static str,
    /// Size in bytes.
    pub size_bytes: u64,
}

impl HfFile {
    const fn new(
        repo: &'static str,
        path: &'static str,
        sha256: &'static str,
        size_bytes: u64,
    ) -> Self {
        Self {
            repo,
            path,
            save_as: None,
            sha256,
            size_bytes,
        }
    }

    /// Download URL.
    #[must_use]
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/main/{}",
            self.repo, self.path
        )
    }

    /// The name the file gets on disk.
    #[must_use]
    pub fn file_name(&self) -> &'static str {
        self.save_as
            .unwrap_or_else(|| self.path.rsplit('/').next().unwrap_or(self.path))
    }
}

/// What an extra file is and where it comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraSpec {
    /// Name for people.
    pub label: &'static str,
    /// Folder kind it lives in.
    pub kind: ResourceKind,
    /// The model input it feeds.
    pub part: Part,
    /// What we download when it is missing, on a card with room for it.
    pub download: HfFile,
    /// Smaller variants, biggest first, for cards with less memory.
    pub lighter: &'static [HfFile],
    /// Other variants that work too if already on disk (e.g. fp8 T5).
    pub also_accepted: &'static [&'static str],
    /// Tensor-name prefixes that show a checkpoint bundles it.
    pub bundle_prefixes: &'static [&'static str],
}

const VAE_PREFIXES: &[&str] = &["vae.", "first_stage_model."];
const LLM_PREFIXES: &[&str] = &["text_encoders.llm.", "text_encoders.qwen"];

const CLIP_L: ExtraSpec = ExtraSpec {
    label: "CLIP-L text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::ClipL,
    download: HfFile::new(
        "comfyanonymous/flux_text_encoders",
        "clip_l.safetensors",
        "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
        246_144_152,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &["text_encoders.clip_l.", "clip_l."],
};

const T5_XXL: ExtraSpec = ExtraSpec {
    label: "T5-XXL text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::T5Xxl,
    // fp16: the closest to how the reference images were made; fits 24 GB+ GPUs.
    download: HfFile::new(
        "comfyanonymous/flux_text_encoders",
        "t5xxl_fp16.safetensors",
        "6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635",
        9_787_841_024,
    ),
    lighter: &[HfFile::new(
        "comfyanonymous/flux_text_encoders",
        "t5xxl_fp8_e4m3fn.safetensors",
        "7d330da4816157540d6bb7838bf63a0f02f573fc48ca4d8de34bb0cbfd514f09",
        4_893_934_904,
    )],
    also_accepted: &[
        // t5xxl_fp8_e4m3fn_scaled.safetensors
        "a498f0485dc9536735258018417c3fd7758dc3bccc0a645feaa472b34955557a",
    ],
    bundle_prefixes: &["text_encoders.t5xxl.", "t5xxl."],
};

const FLUX_AE: ExtraSpec = ExtraSpec {
    label: "Flux VAE (ae)",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    // Byte-identical to black-forest-labs/FLUX.1-schnell's, which is gated.
    download: HfFile::new(
        "Comfy-Org/Z-Image-Turbo",
        "split_files/vae/ae.safetensors",
        "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
        335_304_388,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const QWEN_IMAGE_VAE: ExtraSpec = ExtraSpec {
    label: "Qwen Image VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/Krea-2",
        "vae/qwen_image_vae.safetensors",
        "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
        253_806_246,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const QWEN3_VL_4B: ExtraSpec = ExtraSpec {
    label: "Qwen3-VL 4B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/Krea-2",
        "text_encoders/qwen3vl_4b_bf16.safetensors",
        "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
        8_875_719_384,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/Krea-2",
        "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c",
        4_858_559_240,
    )],
    also_accepted: &[
        // qwen3vl_4b_fp8_scaled.safetensors
        "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094",
    ],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN3_BASE_06B: ExtraSpec = ExtraSpec {
    label: "Qwen3 0.6B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "circlestone-labs/Anima",
        "split_files/text_encoders/qwen_3_06b_base.safetensors",
        "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
        1_192_135_096,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const FLUX2_VAE: ExtraSpec = ExtraSpec {
    label: "FLUX.2 VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/MOSS-Image",
        "vae/flux2-vae.safetensors",
        "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
        336_211_292,
    ),
    lighter: &[],
    also_accepted: &[
        // Comfy-Org/ERNIE-Image vae/flux2-vae.safetensors
        "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5",
    ],
    bundle_prefixes: VAE_PREFIXES,
};

const QWEN35_9B: ExtraSpec = ExtraSpec {
    label: "Qwen3.5 9B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/MOSS-Image",
        "text_encoders/qwen3.5_9b_bf16.safetensors",
        "7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53",
        19_306_312_328,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/MOSS-Image",
        "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
        9_748_121_532,
    )],
    also_accepted: &[
        // qwen3.5_9b_w4a8_gptq.safetensors
        "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c",
    ],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN35_TOKENIZER: ExtraSpec = ExtraSpec {
    label: "Qwen3.5 tokenizer",
    kind: ResourceKind::TextEncoder,
    part: Part::Tokenizer,
    download: HfFile {
        save_as: Some("qwen3.5_tokenizer.json"),
        ..HfFile::new(
            "OpenMOSS-Team/MOSS-Image-Base",
            "tokenizer/tokenizer.json",
            "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
            19_989_325,
        )
    },
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const MINISTRAL_3B: ExtraSpec = ExtraSpec {
    label: "Ministral 3 3B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/ERNIE-Image",
        "text_encoders/ministral-3-3b.safetensors",
        "49a750a128863854eac7d85e1a277a7b44bf6ec3646405b84686dfeeca3708ca",
        7_717_637_511,
    ),
    lighter: &[HfFile::new(
        "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q8_0.gguf",
        "920163471715241a9d99367d507e2ad94d1ebc34d0d169d25e5d97a49ec72556",
        3_651_679_520,
    )],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const OVIS_25: ExtraSpec = ExtraSpec {
    label: "Ovis 2.5 text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/Ovis-Image",
        "split_files/text_encoders/ovis_2.5.safetensors",
        "f453ee5e7a25cb23cf2adf7aae3e5b405f22097cb67f2cfcca029688cb3f740d",
        5_140_950_080,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN3_8B: ExtraSpec = ExtraSpec {
    label: "Qwen3 8B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/flux2-klein-9B",
        "split_files/text_encoders/qwen_3_8b.safetensors",
        "f0ff9239d56269ca1d05e5f86da6a79fac111af464955681f11c7ab0ec5ef6c1",
        16_381_517_176,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/flux2-klein-9B",
        "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
        "abad16806e0cbabc54e0325d6565847443fe396d5f0be38bb3cd3fe75a1201d6",
        8_664_848_742,
    )],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const MISTRAL_SMALL_24B: ExtraSpec = ExtraSpec {
    label: "Mistral Small 3.2 24B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
        "Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf",
        "b2a40e5ef4eab8837d0462c303e8147ec754e2963e41916b551107d2b0ca6527",
        25_054_793_248,
    ),
    lighter: &[
        HfFile::new(
            "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
            "Mistral-Small-3.2-24B-Instruct-2506-Q6_K.gguf",
            "e92f341791f7da41021d9ae7fac00a1c02aa007a09cb2ecabea748f73a206217",
            19_345_952_288,
        ),
        HfFile::new(
            "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
            "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            "a3cc56310807ed0d145eaf9f018ccda9ae7ad8edb41ec870aa2454b0d4700b3c",
            14_333_922_848,
        ),
    ],
    also_accepted: &[
        // Q5_K_M
        "423446013d1d9a63eb09d84f9d4fe0a1a81b57b6530260afd07a070b4e74845a",
    ],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN3_VL_8B: ExtraSpec = ExtraSpec {
    label: "Qwen3-VL 8B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/Qwen-Image-2.1",
        "text_encoders/qwen3vl_8b_bf16.safetensors",
        "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9",
        17_534_334_616,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/Qwen-Image-2.1",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
        9_350_798_360,
    )],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN_IMAGE_21_VAE: ExtraSpec = ExtraSpec {
    label: "Qwen Image 2.1 VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/Qwen-Image-2.1",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
        675_509_688,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const GEMMA3_12B: ExtraSpec = ExtraSpec {
    label: "Gemma 3 12B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "unsloth/gemma-3-12b-it-GGUF",
        "gemma-3-12b-it-Q8_0.gguf",
        "a774cd9c6f289a6159f4a3f92a7ebca887e15073f92016d53c3593cb440a5982",
        12_510_212_576,
    ),
    lighter: &[
        HfFile::new(
            "unsloth/gemma-3-12b-it-GGUF",
            "gemma-3-12b-it-Q6_K.gguf",
            "5a99903816f50b6b7d63fe96e1ed51d6e03c795051e99146719f3e066a863069",
            9_660_811_616,
        ),
        HfFile::new(
            "unsloth/gemma-3-12b-it-GGUF",
            "gemma-3-12b-it-Q4_K_M.gguf",
            "15b8fd9d8672cd4240c178c217ca781409291f34e353d2e913b29c7602ceb3ff",
            7_300_778_336,
        ),
    ],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const LTX23_DEV_CONNECTORS: ExtraSpec = ExtraSpec {
    label: "LTX-2.3 dev text connectors",
    kind: ResourceKind::TextEncoder,
    part: Part::EmbeddingsConnectors,
    download: HfFile::new(
        "unsloth/LTX-2.3-GGUF",
        "text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
        "a5c5148788d8d9d5d1e650e4cbf3502a46a2f7f975ce70c59082732c8905a8ae",
        2_312_144_712,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const LTX23_DISTILLED_CONNECTORS: ExtraSpec = ExtraSpec {
    label: "LTX-2.3 distilled text connectors",
    download: HfFile::new(
        "unsloth/LTX-2.3-GGUF",
        "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
        "c61cbb396e2a8175d8b2da51f0fdac885a4ccd22c9f64dafa5aa2c455dc8a507",
        2_312_144_712,
    ),
    ..LTX23_DEV_CONNECTORS
};

const LTX23_VAE: ExtraSpec = ExtraSpec {
    label: "LTX-2.3 video VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "unsloth/LTX-2.3-GGUF",
        "vae/ltx-2.3-22b-dev_video_vae.safetensors",
        "8732bb70cf4343541815f45c9f90f5ff0519d679bd63483afc27bf79a08d3f4e",
        1_452_256_522,
    ),
    lighter: &[],
    also_accepted: &[
        // the distilled repackaging
        "e68d6d8f8a42942ac9b862cc315beb3bc30805a8876c7ad63ba5bf7a2b8e168a",
    ],
    bundle_prefixes: VAE_PREFIXES,
};

const LTX23_AUDIO_VAE: ExtraSpec = ExtraSpec {
    label: "LTX-2.3 audio VAE",
    kind: ResourceKind::Vae,
    part: Part::AudioVae,
    download: HfFile::new(
        "unsloth/LTX-2.3-GGUF",
        "vae/ltx-2.3-22b-dev_audio_vae.safetensors",
        "d7711812d9387ce940c2cd5d65a4f5a1e57bf6087cf618d89b56dd3c722c4dea",
        364_853_140,
    ),
    lighter: &[],
    also_accepted: &[
        // the distilled repackaging
        "3cd6a6eb8cb28f5ecc12f1f3126952b2a3d2b0b42ad3270e63cefafafe0d9b57",
    ],
    bundle_prefixes: &[],
};

const WAV2VEC2: ExtraSpec = ExtraSpec {
    label: "Wav2Vec2 Large English audio encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::AudioEncoder,
    download: HfFile::new(
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors",
        "f0017a43ea57ef6b3d4866be607844bbd8cada6d30966f7d70044ed0d63d3f9e",
        630_997_322,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const BYT5_GLYPH: ExtraSpec = ExtraSpec {
    label: "ByT5 Small GlyphXL text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::T5Xxl,
    download: HfFile::new(
        "Comfy-Org/HunyuanVideo_1.5_repackaged",
        "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
        "516910bb4c9b225370290e40585d1b0e6c8cd3583690f7eec2f7fb593990fb48",
        438_643_184,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const HUNYUAN_VIDEO_15_VAE: ExtraSpec = ExtraSpec {
    label: "HunyuanVideo 1.5 VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/HunyuanVideo_1.5_repackaged",
        "split_files/vae/hunyuanvideo15_vae_fp16.safetensors",
        "e7c3091949c27e2d55ae6d5df917b99dadfebbf308e5a50d0ade0d16c90297ae",
        2_521_292_758,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const QWEN3_4B: ExtraSpec = ExtraSpec {
    label: "Qwen3 4B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/Z-Image-Turbo",
        "split_files/text_encoders/qwen_3_4b.safetensors",
        "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
        8_044_982_048,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/Z-Image-Turbo",
        "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
        "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15",
        5_631_994_051,
    )],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const QWEN25_VL_7B: ExtraSpec = ExtraSpec {
    label: "Qwen2.5-VL 7B text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/Qwen-Image_ComfyUI",
        "split_files/text_encoders/qwen_2.5_vl_7b.safetensors",
        "cfafd739459bc86257397259f612a9aee88e5b98e85b5c0d0d1717e898b3463a",
        16_584_415_576,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/Qwen-Image_ComfyUI",
        "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4",
        9_384_670_680,
    )],
    also_accepted: &[],
    bundle_prefixes: LLM_PREFIXES,
};

const CLIP_G: ExtraSpec = ExtraSpec {
    label: "CLIP-G text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::ClipG,
    download: HfFile::new(
        "Comfy-Org/stable-diffusion-3.5-fp8",
        "text_encoders/clip_g.safetensors",
        "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4",
        1_389_382_176,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &["text_encoders.clip_g.", "clip_g."],
};

const UMT5_XXL: ExtraSpec = ExtraSpec {
    label: "UMT5-XXL text encoder",
    kind: ResourceKind::TextEncoder,
    part: Part::T5Xxl,
    download: HfFile::new(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/text_encoders/umt5_xxl_fp16.safetensors",
        "7b8850f1961e1cf8a77cca4c964a358d303f490833c6c087d0cff4b2f99db2af",
        11_366_399_385,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/text_encoders/umt5_xxl_int8_convrot.safetensors",
        "79e9ab4946df522669350682a59efd9d9cf4f5db84b2e6f7e4e56d3647247c57",
        5_690_749_617,
    )],
    also_accepted: &[
        // umt5_xxl_fp8_e4m3fn_scaled.safetensors
        "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68",
    ],
    bundle_prefixes: &["text_encoders.umt5xxl.", "text_encoders.t5xxl."],
};

const WAN22_VAE: ExtraSpec = ExtraSpec {
    label: "Wan 2.2 VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "split_files/vae/wan2.2_vae.safetensors",
        "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156",
        1_409_400_960,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const WAN21_VAE: ExtraSpec = ExtraSpec {
    label: "Wan 2.1 VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/vae/wan_2.1_vae.safetensors",
        "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
        253_815_318,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const WAN22_T2V_HIGH_NOISE: ExtraSpec = ExtraSpec {
    label: "Wan 2.2 T2V high-noise expert",
    kind: ResourceKind::Checkpoint,
    part: Part::HighNoise,
    download: HfFile::new(
        "QuantStack/Wan2.2-T2V-A14B-GGUF",
        "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q8_0.gguf",
        "e15fecd4ce8f7effe1c4d9ab2c51d37b071bf3dd8b7f1b73e9fc27ac28f6820a",
        15_404_970_496,
    ),
    lighter: &[
        HfFile::new(
            "QuantStack/Wan2.2-T2V-A14B-GGUF",
            "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q6_K.gguf",
            "504340d1d4eb9c754a824861234cedb5519155c125aa8dbb4c170716d899cd3b",
            12_002_013_696,
        ),
        HfFile::new(
            "QuantStack/Wan2.2-T2V-A14B-GGUF",
            "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
            "e0c490c6e316fd91ff52034e4ca66b825717e33ff11624585c0ccfcb5d410c59",
            9_650_090_496,
        ),
        HfFile::new(
            "QuantStack/Wan2.2-T2V-A14B-GGUF",
            "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf",
            "0a1166c9429630be04d5a9351abae7972acd18cee34ea52c130986ff1ab827b6",
            7_174_468_096,
        ),
    ],
    also_accepted: &[
        // Q5_K_M
        "fe704eb3541b09edb9cb675d58443bebccbabba0c9f5353305a6e01d9d9a2478",
    ],
    bundle_prefixes: &[],
};

const WAN22_I2V_HIGH_NOISE: ExtraSpec = ExtraSpec {
    label: "Wan 2.2 I2V high-noise expert",
    kind: ResourceKind::Checkpoint,
    part: Part::HighNoise,
    download: HfFile::new(
        "QuantStack/Wan2.2-I2V-A14B-GGUF",
        "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf",
        "619a66032c28e1b27882dfccc0bf93e51edb1491e8d4e4c6f291726abe4de8aa",
        15_406_608_896,
    ),
    lighter: &[
        HfFile::new(
            "QuantStack/Wan2.2-I2V-A14B-GGUF",
            "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf",
            "33ab8d99b5be745d2c939055f541d09108befe3467802fdbbf22ba8e4e62383c",
            12_003_652_096,
        ),
        HfFile::new(
            "QuantStack/Wan2.2-I2V-A14B-GGUF",
            "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
            "836250abfaa3411694e2c9cf3a0cc18265329d5156d81aa116d5366b0f8f02e7",
            9_651_728_896,
        ),
        HfFile::new(
            "QuantStack/Wan2.2-I2V-A14B-GGUF",
            "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf",
            "ac3a72d74330e030fe2ded047b0ef9afc21dd90afc4f300c7aa79e1b0f9dd940",
            7_176_106_496,
        ),
    ],
    also_accepted: &[
        // Q5_K_M
        "163e9e5ae7ff83a4598d55242c767384be8909749dc07240d388a24838e8bac6",
    ],
    bundle_prefixes: &[],
};

const WAN22_VACE_HIGH_NOISE: ExtraSpec = ExtraSpec {
    label: "Wan 2.2 VACE-Fun high-noise expert",
    kind: ResourceKind::Checkpoint,
    part: Part::HighNoise,
    download: HfFile::new(
        "QuantStack/Wan2.2-VACE-Fun-A14B-GGUF",
        "HighNoise/Wan2.2-VACE-Fun-A14B-high-noise-Q8_0.gguf",
        "89b43d99ff72434c6cb7ad7df0053396d879f9c407c43f896b1e80b42a384eea",
        18_663_274_400,
    ),
    lighter: &[HfFile::new(
        "QuantStack/Wan2.2-VACE-Fun-A14B-GGUF",
        "HighNoise/Wan2.2-VACE-Fun-A14B-high-noise-Q4_K_M.gguf",
        "46584a1be3a01d50cfdb7b4e326d01f9a4ef9ddeb2a85b6df8bcd5f5f874916c",
        11_639_453_600,
    )],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const CLIP_VISION_H: ExtraSpec = ExtraSpec {
    label: "CLIP vision H",
    kind: ResourceKind::TextEncoder,
    part: Part::ClipVision,
    download: HfFile::new(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/clip_vision/clip_vision_h.safetensors",
        "64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161",
        1_264_219_396,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const MINIMAX_H3_VAE: ExtraSpec = ExtraSpec {
    label: "MiniMax H3 Image VAE",
    kind: ResourceKind::Vae,
    part: Part::Vae,
    download: HfFile::new(
        "Comfy-Org/MiniMax-H3-Image",
        "vae/minimax_h3_image_vae_fp16.safetensors",
        "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af",
        1_168_505_312,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: VAE_PREFIXES,
};

const MINIMAX_H3_ENCODER: ExtraSpec = ExtraSpec {
    label: "MiniMax H3 text encoder (Qwen3-VL 32B)",
    kind: ResourceKind::TextEncoder,
    part: Part::Llm,
    download: HfFile::new(
        "Comfy-Org/MiniMax-H3-Image",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
        27_141_342_152,
    ),
    lighter: &[],
    also_accepted: &[
        // qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors (Blackwell GPUs)
        "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
    ],
    bundle_prefixes: LLM_PREFIXES,
};

/// A ControlNet 1.1 file for SD 1.5 (all 722 MB, from one repository).
const fn control_sd15(
    label: &'static str,
    path: &'static str,
    sha256: &'static str,
    size: u64,
) -> ExtraSpec {
    ExtraSpec {
        label,
        kind: ResourceKind::ControlNet,
        part: Part::ControlNet,
        download: HfFile::new(
            "comfyanonymous/ControlNet-v1-1_fp16_safetensors",
            path,
            sha256,
            size,
        ),
        lighter: &[],
        also_accepted: &[],
        bundle_prefixes: &[],
    }
}

const CONTROL_SD15_CANNY: ExtraSpec = control_sd15(
    "ControlNet canny (SD 1.5)",
    "control_v11p_sd15_canny_fp16.safetensors",
    "8932b66e15aae835b3490dbf989f56c253104cee08a88bf21283762f557c9f10",
    722_601_100,
);
const CONTROL_SD15_LINEART: ExtraSpec = control_sd15(
    "ControlNet line art (SD 1.5)",
    "control_v11p_sd15_lineart_fp16.safetensors",
    "10559106d1bb8196298b7a81565ede9279295d2b2df15165b9dbe189994def56",
    722_601_100,
);
const CONTROL_SD15_SOFTEDGE: ExtraSpec = control_sd15(
    "ControlNet soft edge (SD 1.5)",
    "control_v11p_sd15_softedge_fp16.safetensors",
    "e78fea5b4599fec2ecd7e3f14b171feb290b88200c95d569ec0ff59a19bc3478",
    722_601_100,
);
const CONTROL_SD15_SCRIBBLE: ExtraSpec = control_sd15(
    "ControlNet scribble (SD 1.5)",
    "control_v11p_sd15_scribble_fp16.safetensors",
    "99edfd25b54c18c0ab19fba8c5618f741aac1f8c3101e7fa62cce925ad87ae68",
    722_601_100,
);
const CONTROL_SD15_MLSD: ExtraSpec = control_sd15(
    "ControlNet straight lines (SD 1.5)",
    "control_v11p_sd15_mlsd_fp16.safetensors",
    "0d689682fcc9341581b788524ab813cda789acdbc16bdbecbd1b9d2221e119b7",
    722_601_100,
);
const CONTROL_SD15_DEPTH: ExtraSpec = control_sd15(
    "ControlNet depth (SD 1.5)",
    "control_v11f1p_sd15_depth_fp16.safetensors",
    "1c4a79aa52fb63f607cb9ff479ea5aa1923b6ceb21267bd14b69bd05d7b617be",
    722_601_100,
);
const CONTROL_SD15_OPENPOSE: ExtraSpec = control_sd15(
    "ControlNet pose (SD 1.5)",
    "control_v11p_sd15_openpose_fp16.safetensors",
    "4003c1da17b0e4ba444e02140e1c0d83bb24b79e4dcfd613c3a554d38f0f89c7",
    722_601_100,
);
const CONTROL_SD15_NORMAL: ExtraSpec = control_sd15(
    "ControlNet normal map (SD 1.5)",
    "control_v11p_sd15_normalbae_fp16.safetensors",
    "79864bfc3a1df58ed35bd92fc8dd1e4d7b85cac424cc427b9049ddc7647cceec",
    722_601_100,
);
const CONTROL_SD15_SEG: ExtraSpec = control_sd15(
    "ControlNet segmentation (SD 1.5)",
    "control_v11p_sd15_seg_fp16.safetensors",
    "acd4dd3df2da2f1f2b9dd00f4504cc0d98b20afb608e25f1789a95c0ccdba14a",
    722_601_100,
);
const CONTROL_SD15_TILE: ExtraSpec = control_sd15(
    "ControlNet tile (SD 1.5)",
    "control_v11f1e_sd15_tile_fp16.safetensors",
    "2f31868eedb243a77932e3c63907a6ba0a2058b6d65b5c27b89ee1b7f618ea33",
    722_601_104,
);

/// A Z-Image Fun ControlNet (full, and lite for smaller cards).
const fn control_z_image(
    label: &'static str,
    repo: &'static str,
    full: (&'static str, &'static str),
    lite: &'static [HfFile],
) -> ExtraSpec {
    ExtraSpec {
        label,
        kind: ResourceKind::ControlNet,
        part: Part::ControlNet,
        download: HfFile::new(repo, full.0, full.1, 6_712_485_600),
        lighter: lite,
        also_accepted: &[],
        bundle_prefixes: &[],
    }
}

const Z_TURBO_REPO: &str = "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1";
const Z_BASE_REPO: &str = "alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1";
const Z_LITE: u64 = 2_016_627_488;

const CONTROL_Z_IMAGE_TURBO: ExtraSpec = control_z_image(
    "ControlNet Union (Z-Image Turbo)",
    Z_TURBO_REPO,
    (
        "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
        "d1251cc7bc3486bc61d25c3be498ef394c31c85ddf4ee9137d2e933411f4a689",
    ),
    &[HfFile::new(
        Z_TURBO_REPO,
        "Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors",
        "3ea098db9bd145be525c7e2366920b6d76c5ffd46b3d7aa8169bbc943fdaee35",
        Z_LITE,
    )],
);
const CONTROL_Z_IMAGE_TURBO_TILE: ExtraSpec = control_z_image(
    "ControlNet tile (Z-Image Turbo)",
    Z_TURBO_REPO,
    (
        "Z-Image-Turbo-Fun-Controlnet-Tile-2.1-2601-8steps.safetensors",
        "4ca1f20f684be3f0c53b204b2e61a83f1ac28821c8c9a48ea7d8196ce395eb71",
    ),
    &[HfFile::new(
        Z_TURBO_REPO,
        "Z-Image-Turbo-Fun-Controlnet-Tile-2.1-lite-2601-8steps.safetensors",
        "880bf452b060abfcbccedee56f8d3dbf8aed2cb0311b599210361b414fc8f2fd",
        Z_LITE,
    )],
);
const CONTROL_Z_IMAGE: ExtraSpec = control_z_image(
    "ControlNet Union (Z-Image)",
    Z_BASE_REPO,
    (
        "Z-Image-Fun-Controlnet-Union-2.1.safetensors",
        "2393b0c58c52a12134f6ffd96ff9b6ea3c80bb233665fb2c3b9aebcee71ae3e4",
    ),
    &[HfFile::new(
        Z_BASE_REPO,
        "Z-Image-Fun-Controlnet-Union-2.1-lite.safetensors",
        "3c3e2265d1c301b444e83d668a2d12416b0b6d91cd2d18bc11eec12a7fc335cb",
        Z_LITE,
    )],
);
const CONTROL_Z_IMAGE_TILE: ExtraSpec = control_z_image(
    "ControlNet tile (Z-Image)",
    Z_BASE_REPO,
    (
        "Z-Image-Fun-Controlnet-Tile-2.1.safetensors",
        "ba1f93762c4f2751d5d72ec654e37e147bb20e90c8774ce56719eb3f25f4693e",
    ),
    &[HfFile::new(
        Z_BASE_REPO,
        "Z-Image-Fun-Controlnet-Tile-2.1-lite.safetensors",
        "b02f4b93f87096d67e8a2ca648b23908bbcdc4b0261b2c511b75bf20903f7100",
        Z_LITE,
    )],
);

const CONTROL_SDXL_UNION: ExtraSpec = ExtraSpec {
    label: "ControlNet Union (SDXL)",
    kind: ResourceKind::ControlNet,
    part: Part::ControlNet,
    download: HfFile::new(
        "xinsir/controlnet-union-sdxl-1.0",
        "diffusion_pytorch_model_promax.safetensors",
        "9fae2e50cb431bfcbe05822b59ec2228df545ef27f711dea8949e9f4ed9f7cdc",
        2_513_342_408,
    ),
    lighter: &[],
    also_accepted: &[
        // diffusion_pytorch_model.safetensors (the first release)
        "a9e13fd61f3193887791c8a0dd07a07202174dc47d5ddaea94ea1344f07c7467",
    ],
    bundle_prefixes: &[],
};

const LOOK_SD15: ExtraSpec = ExtraSpec {
    label: "IP-Adapter (SD 1.5)",
    kind: ResourceKind::IpAdapter,
    part: Part::IpAdapter,
    download: HfFile::new(
        "h94/IP-Adapter",
        "models/ip-adapter_sd15.safetensors",
        "289b45f16d043d0bf542e45831f971dcdaabe18b656f11e86d9dfba7e9ee3369",
        44_642_768,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const LOOK_SDXL: ExtraSpec = ExtraSpec {
    label: "IP-Adapter (SDXL)",
    kind: ResourceKind::IpAdapter,
    part: Part::IpAdapter,
    download: HfFile::new(
        "h94/IP-Adapter",
        "sdxl_models/ip-adapter_sdxl_vit-h.safetensors",
        "ebf05d918348aec7abb02a5e9ecef77e0aaea6914a5c4ea13f50d45eb1681831",
        698_391_064,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const PERSON_SDXL: ExtraSpec = ExtraSpec {
    label: "PhotoMaker (SDXL)",
    kind: ResourceKind::PhotoMaker,
    part: Part::PhotoMaker,
    download: HfFile::new(
        "bssrdf/PhotoMaker",
        "photomaker-v1.safetensors",
        "21b907eed072fa9fdbe7418384b50f448856d497f702114f4a43bd7d7ac7ee19",
        933_571_072,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

/// A tiny preview decoder from madebyollin's repos, saved as `<repo>.safetensors`
/// (several repos name their file alike).
const fn tae(
    label: &'static str,
    repo: &'static str,
    file: &'static str,
    save_as: &'static str,
    sha: &'static str,
    size: u64,
) -> ExtraSpec {
    let mut download = HfFile::new(repo, file, sha, size);
    download.save_as = Some(save_as);
    ExtraSpec {
        label,
        kind: ResourceKind::Vae,
        part: Part::PreviewDecoder,
        download,
        lighter: &[],
        also_accepted: &[],
        bundle_prefixes: &[],
    }
}

const TAE_SD: ExtraSpec = tae(
    "Preview decoder (SD 1.5)",
    "madebyollin/taesd",
    "diffusion_pytorch_model.safetensors",
    "taesd.safetensors",
    "db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549",
    9_793_292,
);
const TAE_SDXL: ExtraSpec = tae(
    "Preview decoder (SDXL)",
    "madebyollin/taesdxl",
    "diffusion_pytorch_model.safetensors",
    "taesdxl.safetensors",
    "ff4824aca94dd6111e0340fa749347fb74101060d9712cb5ef1ca8f1cf17502f",
    9_793_292,
);
const TAE_SD3: ExtraSpec = tae(
    "Preview decoder (SD 3)",
    "madebyollin/taesd3",
    "diffusion_pytorch_model.safetensors",
    "taesd3.safetensors",
    "6f79c1397cb9ce1dac363722dbe70147aee0ccca75e28338f8482fe515891399",
    9_848_636,
);
const TAE_FLUX: ExtraSpec = tae(
    "Preview decoder (FLUX.1)",
    "madebyollin/taef1",
    "diffusion_pytorch_model.safetensors",
    "taef1.safetensors",
    "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d",
    9_848_636,
);
const TAE_FLUX2: ExtraSpec = tae(
    "Preview decoder (FLUX.2)",
    "madebyollin/taef2",
    "taef2.safetensors",
    "taef2.safetensors",
    "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a",
    10_723_524,
);

const SEEDVR2: ExtraSpec = ExtraSpec {
    label: "SeedVR2 restoring upscaler",
    kind: ResourceKind::Upscaler,
    part: Part::Upscaler,
    download: HfFile::new(
        "Comfy-Org/SeedVR2",
        "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
        "db48be2f1cc7e36b01a2aa529810f5d9c6a971edd29be225cf1b0eb18d51c366",
        8_334_897_976,
    ),
    lighter: &[HfFile::new(
        "Comfy-Org/SeedVR2",
        "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        "c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157",
        3_458_259_704,
    )],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const SEEDVR2_VAE: ExtraSpec = ExtraSpec {
    label: "SeedVR2 VAE",
    kind: ResourceKind::Upscaler,
    part: Part::Upscaler,
    download: HfFile::new(
        "Comfy-Org/SeedVR2",
        "vae/seedvr2_ema_vae_fp16.safetensors",
        "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        501_324_814,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const ESRGAN_PHOTO: ExtraSpec = ExtraSpec {
    label: "RealESRGAN 4x+ upscaler",
    kind: ResourceKind::Upscaler,
    part: Part::Upscaler,
    // The official release file, mirrored by ControlNet's author.
    download: HfFile::new(
        "lllyasviel/Annotators",
        "RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        67_040_989,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

const ESRGAN_ANIME: ExtraSpec = ExtraSpec {
    label: "RealESRGAN 4x+ Anime6B upscaler",
    kind: ResourceKind::Upscaler,
    part: Part::Upscaler,
    // Byte-identical to the official GitHub release v0.2.2.4.
    download: HfFile::new(
        "gemasai/RealESRGAN_x4plus_anime_6B",
        "RealESRGAN_x4plus_anime_6B.pth",
        "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        17_938_799,
    ),
    lighter: &[],
    also_accepted: &[],
    bundle_prefixes: &[],
};

impl ExtraFile {
    /// Every extra file.
    pub const ALL: &'static [Self] = &[
        Self::ClipL,
        Self::T5Xxl,
        Self::FluxAe,
        Self::QwenImageVae,
        Self::Qwen3Vl4b,
        Self::Qwen3Base06b,
        Self::Flux2Vae,
        Self::Qwen35_9b,
        Self::Qwen35Tokenizer,
        Self::Qwen3_4b,
        Self::Qwen3_8b,
        Self::MistralSmall24b,
        Self::Qwen3Vl8b,
        Self::QwenImage21Vae,
        Self::Gemma3_12b,
        Self::Ltx23DevConnectors,
        Self::Ltx23DistilledConnectors,
        Self::Ltx23Vae,
        Self::Ltx23AudioVae,
        Self::Wav2vec2,
        Self::Byt5Glyph,
        Self::HunyuanVideo15Vae,
        Self::Qwen25Vl7b,
        Self::Ministral3b,
        Self::Ovis25,
        Self::ClipG,
        Self::Umt5Xxl,
        Self::Wan22Vae,
        Self::Wan21Vae,
        Self::ClipVisionH,
        Self::Wan22T2vHighNoise,
        Self::Wan22I2vHighNoise,
        Self::Wan22VaceHighNoise,
        Self::MiniMaxH3Vae,
        Self::MiniMaxH3Encoder,
        Self::EsrganPhoto,
        Self::EsrganAnime,
        Self::SeedVr2,
        Self::SeedVr2Vae,
        Self::ControlSd15Canny,
        Self::ControlSd15Lineart,
        Self::ControlSd15Softedge,
        Self::ControlSd15Scribble,
        Self::ControlSd15Mlsd,
        Self::ControlSd15Depth,
        Self::ControlSd15Openpose,
        Self::ControlSd15Normal,
        Self::ControlSd15Seg,
        Self::ControlSd15Tile,
        Self::ControlSdxlUnion,
        Self::ControlZImageTurbo,
        Self::ControlZImageTurboTile,
        Self::ControlZImage,
        Self::ControlZImageTile,
        Self::LookSd15,
        Self::LookSdxl,
        Self::PersonSdxl,
        Self::TaeSd,
        Self::TaeSdxl,
        Self::TaeSd3,
        Self::TaeFlux,
        Self::TaeFlux2,
    ];

    /// Its description and source.
    #[must_use]
    pub const fn spec(self) -> &'static ExtraSpec {
        match self {
            Self::ClipL => &CLIP_L,
            Self::T5Xxl => &T5_XXL,
            Self::FluxAe => &FLUX_AE,
            Self::QwenImageVae => &QWEN_IMAGE_VAE,
            Self::Qwen3Vl4b => &QWEN3_VL_4B,
            Self::Qwen3Base06b => &QWEN3_BASE_06B,
            Self::Flux2Vae => &FLUX2_VAE,
            Self::Qwen35_9b => &QWEN35_9B,
            Self::Qwen35Tokenizer => &QWEN35_TOKENIZER,
            Self::Qwen3_4b => &QWEN3_4B,
            Self::Qwen3_8b => &QWEN3_8B,
            Self::MistralSmall24b => &MISTRAL_SMALL_24B,
            Self::Qwen3Vl8b => &QWEN3_VL_8B,
            Self::QwenImage21Vae => &QWEN_IMAGE_21_VAE,
            Self::Gemma3_12b => &GEMMA3_12B,
            Self::Ltx23DevConnectors => &LTX23_DEV_CONNECTORS,
            Self::Ltx23DistilledConnectors => &LTX23_DISTILLED_CONNECTORS,
            Self::Ltx23Vae => &LTX23_VAE,
            Self::Ltx23AudioVae => &LTX23_AUDIO_VAE,
            Self::Wav2vec2 => &WAV2VEC2,
            Self::Byt5Glyph => &BYT5_GLYPH,
            Self::HunyuanVideo15Vae => &HUNYUAN_VIDEO_15_VAE,
            Self::Qwen25Vl7b => &QWEN25_VL_7B,
            Self::Ministral3b => &MINISTRAL_3B,
            Self::Ovis25 => &OVIS_25,
            Self::ClipG => &CLIP_G,
            Self::Umt5Xxl => &UMT5_XXL,
            Self::Wan22Vae => &WAN22_VAE,
            Self::Wan21Vae => &WAN21_VAE,
            Self::ClipVisionH => &CLIP_VISION_H,
            Self::Wan22T2vHighNoise => &WAN22_T2V_HIGH_NOISE,
            Self::Wan22I2vHighNoise => &WAN22_I2V_HIGH_NOISE,
            Self::Wan22VaceHighNoise => &WAN22_VACE_HIGH_NOISE,
            Self::MiniMaxH3Vae => &MINIMAX_H3_VAE,
            Self::MiniMaxH3Encoder => &MINIMAX_H3_ENCODER,
            Self::EsrganPhoto => &ESRGAN_PHOTO,
            Self::EsrganAnime => &ESRGAN_ANIME,
            Self::SeedVr2 => &SEEDVR2,
            Self::ControlSd15Canny => &CONTROL_SD15_CANNY,
            Self::ControlSd15Lineart => &CONTROL_SD15_LINEART,
            Self::ControlSd15Softedge => &CONTROL_SD15_SOFTEDGE,
            Self::ControlSd15Scribble => &CONTROL_SD15_SCRIBBLE,
            Self::ControlSd15Mlsd => &CONTROL_SD15_MLSD,
            Self::ControlSd15Depth => &CONTROL_SD15_DEPTH,
            Self::ControlSd15Openpose => &CONTROL_SD15_OPENPOSE,
            Self::ControlSd15Normal => &CONTROL_SD15_NORMAL,
            Self::ControlSd15Seg => &CONTROL_SD15_SEG,
            Self::ControlSd15Tile => &CONTROL_SD15_TILE,
            Self::ControlSdxlUnion => &CONTROL_SDXL_UNION,
            Self::ControlZImageTurbo => &CONTROL_Z_IMAGE_TURBO,
            Self::ControlZImageTurboTile => &CONTROL_Z_IMAGE_TURBO_TILE,
            Self::ControlZImage => &CONTROL_Z_IMAGE,
            Self::ControlZImageTile => &CONTROL_Z_IMAGE_TILE,
            Self::LookSd15 => &LOOK_SD15,
            Self::LookSdxl => &LOOK_SDXL,
            Self::PersonSdxl => &PERSON_SDXL,
            Self::TaeSd => &TAE_SD,
            Self::TaeSdxl => &TAE_SDXL,
            Self::TaeSd3 => &TAE_SD3,
            Self::TaeFlux => &TAE_FLUX,
            Self::TaeFlux2 => &TAE_FLUX2,
            Self::SeedVr2Vae => &SEEDVR2_VAE,
        }
    }
}

impl ExtraSpec {
    /// The hash of the file we download.
    #[must_use]
    pub fn sha256(&self) -> Sha256 {
        table_hash(self.download.sha256)
    }

    /// Every hash that satisfies this file.
    pub fn accepted(&self) -> impl Iterator<Item = Sha256> {
        self.variants()
            .map(|f| f.sha256)
            .chain(self.also_accepted.iter().copied())
            .map(table_hash)
    }

    /// The files we can download, biggest first.
    pub fn variants(&self) -> impl Iterator<Item = &HfFile> {
        std::iter::once(&self.download).chain(self.lighter)
    }

    /// The biggest variant that fits a card with `memory` bytes, or the
    /// smallest when none does (sd.cpp then offloads); with no card known,
    /// the biggest.
    #[must_use]
    pub fn download_for(&self, memory: Option<u64>) -> &HfFile {
        let fits = |f: &&HfFile| memory.is_none_or(|m| f.size_bytes + FIT_MARGIN <= m);
        self.variants()
            .find(fits)
            .or_else(|| self.variants().last())
            .unwrap_or(&self.download)
    }
}

/// Room a card keeps besides the file: activations, the other model parts
/// sd.cpp keeps loaded, and the engine's own margin.
pub const FIT_MARGIN: u64 = 3 << 30;

/// The table's hashes are constants checked by `table_hashes_parse`.
#[allow(clippy::missing_panics_doc)]
fn table_hash(hex: &str) -> Sha256 {
    Sha256::parse(hex).expect("table hashes are valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_the_last_path_part_unless_set() {
        assert_eq!(
            ExtraFile::Qwen3Vl4b.spec().download.file_name(),
            "qwen3vl_4b_bf16.safetensors"
        );
        assert_eq!(
            ExtraFile::Qwen35Tokenizer.spec().download.file_name(),
            "qwen3.5_tokenizer.json"
        );
    }

    #[test]
    fn table_hashes_parse() {
        for extra in ExtraFile::ALL {
            let spec = extra.spec();
            assert_eq!(
                spec.accepted().count(),
                1 + spec.lighter.len() + spec.also_accepted.len()
            );
        }
    }

    #[test]
    fn smaller_cards_get_lighter_files() {
        let spec = ExtraFile::Qwen25Vl7b.spec();
        let gib = |n: u64| Some(n << 30);
        assert_eq!(spec.download_for(gib(32)).size_bytes, 16_584_415_576);
        assert_eq!(spec.download_for(gib(16)).size_bytes, 9_384_670_680);
        assert_eq!(spec.download_for(gib(8)).size_bytes, 9_384_670_680);
        assert_eq!(spec.download_for(None).size_bytes, 16_584_415_576);
        let vae = ExtraFile::FluxAe.spec();
        assert_eq!(vae.download_for(gib(4)), &vae.download);
    }

    #[test]
    fn variants_are_biggest_first() {
        for extra in ExtraFile::ALL {
            let sizes: Vec<u64> = extra.spec().variants().map(|f| f.size_bytes).collect();
            assert!(sizes.is_sorted_by(|a, b| a > b), "{extra:?}");
        }
    }
}
