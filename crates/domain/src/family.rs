//! Model families: groups of checkpoints that share an architecture.

use crate::string_enum::string_enum;

string_enum! {
    /// An architecture family. Add a variant (and a capability row) per family supported.
    pub enum ModelFamily {
        /// Stable Diffusion 1.x.
        Sd1 => "sd1",
        /// SDXL and its fine-tune ecosystems (Pony, Illustrious, `NoobAI`).
        Sdxl => "sdxl",
        /// Flux.1 dev / schnell.
        Flux => "flux",
        /// Krea 2 (Raw and Turbo).
        Krea2 => "krea2",
        /// Anima.
        Anima => "anima",
        /// MOSS Image (Base and SFT).
        MossImage => "moss_image",
        /// Z-Image Turbo (distilled: few steps, no CFG).
        ZImageTurbo => "z_image_turbo",
        /// Z-Image (the base model).
        ZImage => "z_image",
        /// Qwen Image.
        QwenImage => "qwen_image",
        /// Chroma.
        Chroma => "chroma",
        /// Stable Diffusion 3.5 (Large and Medium).
        Sd35 => "sd3.5",
        /// Stable Diffusion 3.5 Large Turbo.
        Sd35Turbo => "sd3.5_turbo",
        /// FLUX.1 Kontext: edits pictures by instruction.
        FluxKontext => "flux_kontext",
        /// Qwen Image Edit: edits pictures by instruction.
        QwenImageEdit => "qwen_image_edit",
        /// FLUX.2 Klein 4B: fast, also edits by instruction.
        Flux2Klein4b => "flux2_klein_4b",
        /// FLUX.2 Klein 9B.
        Flux2Klein9b => "flux2_klein_9b",
        /// ERNIE Image Turbo: 8 steps, no CFG.
        ErnieImageTurbo => "ernie_image_turbo",
        /// ERNIE Image (base).
        ErnieImage => "ernie_image",
        /// Ovis Image 7B: good at text in pictures.
        OvisImage => "ovis_image",
        /// LongCat Image.
        LongcatImage => "longcat_image",
        /// LongCat Image Edit: changes a picture by instruction.
        LongcatImageEdit => "longcat_image_edit",
        /// Chroma Radiance: Chroma drawing pixels directly (no VAE).
        ChromaRadiance => "chroma_radiance",
        /// Wan 2.2 TI2V 5B: text or picture to video.
        Wan22Ti2v5b => "wan2.2_ti2v_5b",
        /// Wan 2.1 text to video (1.3B, 14B).
        Wan21 => "wan2.1",
        /// Wan 2.1 picture to video (14B, 480p and 720p).
        Wan21I2v => "wan2.1_i2v",
        /// Wan 2.2 T2V A14B: text to video with a high-noise and a low-noise expert.
        Wan22T2v14b => "wan2.2_t2v_14b",
        /// Wan 2.2 I2V A14B: picture to video with two experts.
        Wan22I2v14b => "wan2.2_i2v_14b",
        Wan22S2v14b => "wan2.2_s2v_14b",
        /// Wan 2.1 VACE (1.3B, 14B): text to video, or a clip of a reference picture.
        Wan21Vace => "wan2.1_vace",
        /// Wan 2.2 VACE-Fun A14B: VACE with two experts.
        Wan22VaceFun14b => "wan2.2_vace_fun_14b",
        /// Wan 2.1 FLF2V 14B: a clip from a first and a last picture.
        Wan21Flf2v => "wan2.1_flf2v",
        /// FLUX.2 dev: 32B, draws and edits from reference pictures.
        Flux2Dev => "flux2_dev",
        /// FLUX.2 Klein Base 4B: undistilled, with CFG and more steps.
        Flux2KleinBase4b => "flux2_klein_base_4b",
        /// FLUX.2 Klein Base 9B.
        Flux2KleinBase9b => "flux2_klein_base_9b",
        /// Qwen Image 2.1: draws and edits from reference pictures.
        QwenImage21 => "qwen_image_2.1",
        /// Qwen Image 2.1 Turbo: eight steps.
        QwenImage21Turbo => "qwen_image_2.1_turbo",
        /// Stable Diffusion 2.x (512 and 768).
        Sd2 => "sd2",
        /// SD-Turbo: SD 2.1 in one to four steps.
        SdTurbo => "sd_turbo",
        /// SDXL-Turbo: SDXL in one to four steps, at 512.
        SdxlTurbo => "sdxl_turbo",
        /// FLUX.1 Fill: inpaints and outpaints.
        FluxFill => "flux_fill",
        /// FLUX.1 Canny: follows another picture's outlines.
        FluxCanny => "flux_canny",
        /// FLUX.1 Depth: follows a depth map.
        FluxDepth => "flux_depth",
        /// LTX-2.3 dev: text or picture to video, 24 fps.
        Ltx23 => "ltx2.3",
        /// LTX-2.3 distilled: eight steps.
        Ltx23Distilled => "ltx2.3_distilled",
        /// HunyuanVideo 1.5: text to video.
        HunyuanVideo15 => "hunyuan_video_1.5",
        /// HunyuanVideo 1.5: picture to video.
        HunyuanVideo15I2v => "hunyuan_video_1.5_i2v",
        /// FLUX.3 Image Klein: draws and edits in a few steps.
        Flux3Klein => "flux3_klein",
        /// FLUX.3 Image Klein Base: undistilled, with CFG.
        Flux3KleinBase => "flux3_klein_base",
    }
}

impl ModelFamily {
    /// Maps Civitai's `baseModel` field to a family, if it is one we support.
    #[must_use]
    pub fn from_civitai_base_model(base_model: &str) -> Option<Self> {
        let b = base_model.trim();
        if b.starts_with("SD 1") {
            Some(Self::Sd1)
        } else if b.starts_with("SD 2") {
            Some(Self::Sd2)
        } else if b.starts_with("SDXL") || matches!(b, "Pony" | "Illustrious" | "NoobAI") {
            Some(Self::Sdxl)
        } else if b.starts_with("Flux.2 Klein 4B") {
            Some(Self::Flux2Klein4b)
        } else if b.starts_with("Flux.2 Klein 9B") {
            Some(Self::Flux2Klein9b)
        } else if b == "Flux.2 D" {
            Some(Self::Flux2Dev)
        } else if b.starts_with("Flux.1 Kontext") {
            Some(Self::FluxKontext)
        } else if b.starts_with("Flux.1") {
            Some(Self::Flux)
        } else if b.starts_with("Krea 2") {
            Some(Self::Krea2)
        } else if b == "Anima" {
            Some(Self::Anima)
        } else if b == "MOSS Image" {
            Some(Self::MossImage)
        } else if b == "Wan Video 2.2 TI2V-5B" {
            Some(Self::Wan22Ti2v5b)
        } else if b == "Wan Video 2.2 T2V-A14B" {
            Some(Self::Wan22T2v14b)
        } else if b == "Wan Video 2.2 I2V-A14B" {
            Some(Self::Wan22I2v14b)
        } else if b.starts_with("Wan Video") && b.ends_with("t2v") {
            Some(Self::Wan21)
        } else if b.starts_with("Wan Video 14B i2v") {
            Some(Self::Wan21I2v)
        } else if b == "ZImageTurbo" {
            Some(Self::ZImageTurbo)
        } else if b == "ZImageBase" {
            Some(Self::ZImage)
        } else if b == "Qwen 2" {
            Some(Self::QwenImage21)
        } else if b == "Qwen" {
            Some(Self::QwenImage)
        } else if b == "Chroma" {
            Some(Self::Chroma)
        } else if b.starts_with("SD 3") && b.ends_with("Turbo") {
            Some(Self::Sd35Turbo)
        } else if b.starts_with("SD 3") {
            Some(Self::Sd35)
        } else {
            None
        }
    }

    /// Maps sd.cpp's architecture name (see `picasso_engine::architecture`)
    /// to a family, for files Civitai doesn't know. Turbo and base share an
    /// architecture: the file name tells them apart.
    #[must_use]
    pub fn from_architecture(architecture: &str, file_name: &str) -> Option<Self> {
        let name = file_name.to_lowercase();
        let turbo = name.contains("turbo");
        Some(match architecture {
            "SD 1.x" | "SD 1.x Inpaint" => Self::Sd1,
            "SDXL" if is_sdxl_turbo(&name) => Self::SdxlTurbo,
            "SDXL" | "SDXL Inpaint" | "SDXL (SSD1B)" | "SDXL (Vega)" => Self::Sdxl,
            "SD 2.x" if name.contains("turbo") => Self::SdTurbo,
            "SD 2.x" | "SD 2.x Inpaint" => Self::Sd2,
            "Flux Fill" => Self::FluxFill,
            "Flux.3 Image Klein" if name.contains("base") => Self::Flux3KleinBase,
            "Flux.3 Image Klein" => Self::Flux3Klein,
            "Hunyuan Video" if name.contains("i2v") => Self::HunyuanVideo15I2v,
            "Hunyuan Video" => Self::HunyuanVideo15,
            "LTXAV" if name.contains("distilled") => Self::Ltx23Distilled,
            "LTXAV" if name.contains("2.3") || name.contains("2_3") => Self::Ltx23,
            "Flux Control" if name.contains("depth") => Self::FluxDepth,
            "Flux Control" => Self::FluxCanny,
            "Flux.2" => Self::Flux2Dev,
            "Flux.2 klein" if name.contains("base") && name.contains("9b") => {
                Self::Flux2KleinBase9b
            }
            "Flux.2 klein" if name.contains("base") => Self::Flux2KleinBase4b,
            "Flux.2 klein" if name.contains("9b") => Self::Flux2Klein9b,
            "Flux.2 klein" => Self::Flux2Klein4b,
            "Wan 2.2 TI2V" => Self::Wan22Ti2v5b,
            "Wan 2.2 I2V" => Self::Wan22I2v14b,
            "Wan 2.2 S2V" => Self::Wan22S2v14b,
            "Wan 2.x" if name.contains("vace") && is_wan22(&name) => Self::Wan22VaceFun14b,
            "Wan 2.x" if name.contains("vace") => Self::Wan21Vace,
            "Wan 2.x" if name.contains("flf2v") => Self::Wan21Flf2v,
            "Wan 2.x" if is_wan22(&name) => Self::Wan22T2v14b,
            "Wan 2.x" if name.contains("i2v") => Self::Wan21I2v,
            "Wan 2.x" => Self::Wan21,
            "Flux" => Self::Flux.by_name(&name),
            "Krea2" => Self::Krea2,
            "Anima" => Self::Anima,
            "MOSS-Image" => Self::MossImage,
            "Qwen Image" => Self::QwenImage.by_name(&name),
            "Qwen Image 2.1" if turbo => Self::QwenImage21Turbo,
            "Qwen Image 2.1" => Self::QwenImage21,
            "Chroma" => Self::Chroma,
            "Chroma Radiance" => Self::ChromaRadiance,
            "Ernie Image" if turbo => Self::ErnieImageTurbo,
            "Ernie Image" => Self::ErnieImage,
            "Ovis Image" => Self::OvisImage,
            "Longcat-Image" if name.contains("edit") => Self::LongcatImageEdit,
            "Longcat-Image" => Self::LongcatImage,
            "SD3.x" if turbo => Self::Sd35Turbo,
            "SD3.x" => Self::Sd35,
            // Most Z-Image files are Turbo fine-tunes; the base names itself.
            "Z-Image" if !turbo && (name.contains("base") || name.starts_with("z_image")) => {
                Self::ZImage
            }
            "Z-Image" => Self::ZImageTurbo,
            _ => return None,
        })
    }

    /// Corrects a family by the model's name where the family label is
    /// shared: Civitai lists Qwen Image Edit as "Qwen", and sd.cpp calls
    /// Kontext "Flux" and Qwen Image Edit "Qwen Image".
    #[must_use]
    pub fn by_name(self, name: &str) -> Self {
        let name = name.to_lowercase();
        match self {
            Self::QwenImage if name.contains("edit") => Self::QwenImageEdit,
            Self::QwenImage21 if name.contains("turbo") => Self::QwenImage21Turbo,
            Self::Flux if name.contains("kontext") => Self::FluxKontext,
            Self::Sd2 if name.contains("turbo") => Self::SdTurbo,
            Self::Sdxl if is_sdxl_turbo(&name) => Self::SdxlTurbo,
            other => other,
        }
    }

    /// Human-readable name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sd1 => "SD 1.x",
            Self::Sdxl => "SDXL",
            Self::Flux => "Flux",
            Self::Krea2 => "Krea 2",
            Self::Anima => "Anima",
            Self::MossImage => "MOSS Image",
            Self::ZImageTurbo => "Z-Image Turbo",
            Self::ZImage => "Z-Image",
            Self::QwenImage => "Qwen Image",
            Self::Chroma => "Chroma",
            Self::ChromaRadiance => "Chroma Radiance",
            Self::ErnieImageTurbo => "ERNIE Image Turbo",
            Self::ErnieImage => "ERNIE Image",
            Self::OvisImage => "Ovis Image",
            Self::LongcatImage => "LongCat Image",
            Self::LongcatImageEdit => "LongCat Image Edit",
            Self::Sd35 => "SD 3.5",
            Self::Sd35Turbo => "SD 3.5 Turbo",
            Self::FluxKontext => "FLUX.1 Kontext",
            Self::QwenImageEdit => "Qwen Image Edit",
            Self::Flux2Klein4b => "FLUX.2 Klein 4B",
            Self::Flux2Klein9b => "FLUX.2 Klein 9B",
            Self::Wan22Ti2v5b => "Wan 2.2 5B",
            Self::Wan21 => "Wan 2.1",
            Self::Wan21I2v => "Wan 2.1 I2V",
            Self::Wan22T2v14b => "Wan 2.2 T2V 14B",
            Self::Wan22I2v14b => "Wan 2.2 I2V 14B",
            Self::Wan22S2v14b => "Wan 2.2 S2V 14B",
            Self::Wan21Vace => "Wan 2.1 VACE",
            Self::Wan22VaceFun14b => "Wan 2.2 VACE-Fun 14B",
            Self::Wan21Flf2v => "Wan 2.1 FLF2V",
            Self::Flux2Dev => "FLUX.2 dev",
            Self::Flux2KleinBase4b => "FLUX.2 Klein Base 4B",
            Self::Flux2KleinBase9b => "FLUX.2 Klein Base 9B",
            Self::QwenImage21 => "Qwen Image 2.1",
            Self::QwenImage21Turbo => "Qwen Image 2.1 Turbo",
            Self::Sd2 => "SD 2",
            Self::SdTurbo => "SD-Turbo",
            Self::SdxlTurbo => "SDXL-Turbo",
            Self::FluxFill => "FLUX.1 Fill",
            Self::FluxCanny => "FLUX.1 Canny",
            Self::FluxDepth => "FLUX.1 Depth",
            Self::Ltx23 => "LTX-2.3",
            Self::Ltx23Distilled => "LTX-2.3 distilled",
            Self::HunyuanVideo15 => "HunyuanVideo 1.5",
            Self::HunyuanVideo15I2v => "HunyuanVideo 1.5 I2V",
            Self::Flux3Klein => "FLUX.3 Klein",
            Self::Flux3KleinBase => "FLUX.3 Klein Base",
        }
    }
}

/// Stability's own SDXL-Turbo (not the many SDXL models that call
/// themselves turbo but run at SDXL's sizes).
fn is_sdxl_turbo(lower_name: &str) -> bool {
    ["sdxl-turbo", "sdxl_turbo", "sd_xl_turbo"]
        .iter()
        .any(|w| lower_name.contains(w))
}

/// A Wan 2.2 file by its name ("wan2.2", "Wan2_2", "wan22").
fn is_wan22(lower_name: &str) -> bool {
    ["wan2.2", "wan2_2", "wan22", "wan_2.2", "wan-2.2"]
        .iter()
        .any(|w| lower_name.contains(w))
}

#[cfg(test)]
mod tests {
    use super::ModelFamily;

    #[test]
    fn maps_sdcpp_architectures() {
        let f = ModelFamily::from_architecture;
        assert_eq!(
            f("Z-Image", "z_image_turbo_bf16"),
            Some(ModelFamily::ZImageTurbo)
        );
        assert_eq!(f("Z-Image", "z_image_bf16"), Some(ModelFamily::ZImage));
        assert_eq!(f("Z-Image", "moodyMix_v2"), Some(ModelFamily::ZImageTurbo));
        assert_eq!(
            f("SD3.x", "sd3.5_large_turbo"),
            Some(ModelFamily::Sd35Turbo)
        );
        assert_eq!(
            f("SD3.x", "sd3.5_large_fp8_scaled"),
            Some(ModelFamily::Sd35)
        );
        assert_eq!(f("Qwen Image", "x"), Some(ModelFamily::QwenImage));
        assert_eq!(
            f("Qwen Image", "Qwen-Image-Edit-2509_bf16"),
            Some(ModelFamily::QwenImageEdit)
        );
        assert_eq!(
            f("Flux", "flux1-kontext-dev-Q4_K_S"),
            Some(ModelFamily::FluxKontext)
        );
        assert_eq!(f("Wan 2.x", "x"), Some(ModelFamily::Wan21));
        assert_eq!(f("Wan 2.x", "wan2.1_i2v_480p"), Some(ModelFamily::Wan21I2v));
        assert_eq!(f("Wan 2.2 TI2V", "x"), Some(ModelFamily::Wan22Ti2v5b));
        assert_eq!(
            f("Wan 2.x", "Wan2.2-T2V-A14B-LowNoise-Q8_0"),
            Some(ModelFamily::Wan22T2v14b)
        );
        assert_eq!(f("Wan 2.2 I2V", "x"), Some(ModelFamily::Wan22I2v14b));
        assert_eq!(f("Wan 2.2 S2V", "x"), Some(ModelFamily::Wan22S2v14b));
        assert_eq!(
            f("SDXL", "sd_xl_turbo_1.0_fp16"),
            Some(ModelFamily::SdxlTurbo)
        );
        assert_eq!(f("SDXL", "dreamshaperXL_turbo"), Some(ModelFamily::Sdxl));
        assert_eq!(f("SD 2.x", "sd_turbo"), Some(ModelFamily::SdTurbo));
        assert_eq!(ModelFamily::Sd2.by_name("SD-Turbo"), ModelFamily::SdTurbo);
        assert_eq!(
            ModelFamily::Sdxl.by_name("SDXL-Turbo"),
            ModelFamily::SdxlTurbo
        );
        assert_eq!(
            ModelFamily::Sdxl.by_name("Juggernaut XL"),
            ModelFamily::Sdxl
        );
        assert_eq!(f("SD 2.x", "v2-1_768-ema-pruned"), Some(ModelFamily::Sd2));
        assert_eq!(
            f("Flux Control", "flux1-depth-dev"),
            Some(ModelFamily::FluxDepth)
        );
        assert_eq!(
            f("Flux Control", "flux1-canny-dev"),
            Some(ModelFamily::FluxCanny)
        );
        assert_eq!(
            f("Flux Fill", "flux1-fill-dev"),
            Some(ModelFamily::FluxFill)
        );
        assert_eq!(f("LTXAV", "ltx-2.3-22b-dev-Q8_0"), Some(ModelFamily::Ltx23));
        assert_eq!(
            f("LTXAV", "ltx-2.3-22b-distilled-Q8_0"),
            Some(ModelFamily::Ltx23Distilled)
        );
        assert_eq!(
            f("Wan 2.x", "wan2.1-vace-1.3b-q8_0"),
            Some(ModelFamily::Wan21Vace)
        );
        assert_eq!(
            f("Wan 2.x", "Wan2.2-VACE-Fun-A14B-low-noise-Q8_0"),
            Some(ModelFamily::Wan22VaceFun14b)
        );
        assert_eq!(
            f("Wan 2.x", "wan2.1-flf2v-14b-720p-Q8_0"),
            Some(ModelFamily::Wan21Flf2v)
        );
        assert_eq!(
            f("Flux.2 klein", "flux-2-klein-9b"),
            Some(ModelFamily::Flux2Klein9b)
        );
        assert_eq!(
            f("Hunyuan Video", "hunyuanvideo1.5_480p_i2v_fp16"),
            Some(ModelFamily::HunyuanVideo15I2v)
        );
    }

    #[test]
    fn maps_civitai_base_models() {
        let cases = [
            ("SD 1.5", Some(ModelFamily::Sd1)),
            ("SD 2.1 768", Some(ModelFamily::Sd2)),
            ("SDXL 1.0", Some(ModelFamily::Sdxl)),
            ("Illustrious", Some(ModelFamily::Sdxl)),
            ("Pony", Some(ModelFamily::Sdxl)),
            ("NoobAI", Some(ModelFamily::Sdxl)),
            ("Flux.1 D", Some(ModelFamily::Flux)),
            ("Flux.1 Kontext", Some(ModelFamily::FluxKontext)),
            ("Pony V7", None),
            ("Krea 2 Turbo", Some(ModelFamily::Krea2)),
            ("Krea 2", Some(ModelFamily::Krea2)),
            ("Anima", Some(ModelFamily::Anima)),
            ("MOSS Image", Some(ModelFamily::MossImage)),
            ("MiniMax H3 Image", None),
            ("ZImageTurbo", Some(ModelFamily::ZImageTurbo)),
            ("Wan Video 2.2 TI2V-5B", Some(ModelFamily::Wan22Ti2v5b)),
            ("Flux.2 Klein 9B", Some(ModelFamily::Flux2Klein9b)),
            ("Flux.2 Klein 4B", Some(ModelFamily::Flux2Klein4b)),
            ("Flux.2 D", Some(ModelFamily::Flux2Dev)),
            ("Wan Video 1.3B t2v", Some(ModelFamily::Wan21)),
            ("Wan Video 14B t2v", Some(ModelFamily::Wan21)),
            ("Wan Video 14B i2v 480p", Some(ModelFamily::Wan21I2v)),
            ("Wan Video 2.2 T2V-A14B", Some(ModelFamily::Wan22T2v14b)),
            ("Wan Video 2.2 I2V-A14B", Some(ModelFamily::Wan22I2v14b)),
            ("ZImageBase", Some(ModelFamily::ZImage)),
            ("Qwen", Some(ModelFamily::QwenImage)),
            ("Qwen 2", Some(ModelFamily::QwenImage21)),
            ("Chroma", Some(ModelFamily::Chroma)),
            ("SD 3.5 Large", Some(ModelFamily::Sd35)),
            ("SD 3.5 Medium", Some(ModelFamily::Sd35)),
            ("SD 3.5", Some(ModelFamily::Sd35)),
            ("SD 3.5 Large Turbo", Some(ModelFamily::Sd35Turbo)),
            ("Other", None),
        ];
        for (base, want) in cases {
            assert_eq!(ModelFamily::from_civitai_base_model(base), want, "{base}");
        }
    }
}
