//! Which upscaler a hires fix or an upscale uses.

use crate::extra_file::ExtraFile;
use crate::recipe::Recipe;

/// A1111's name for the photo upscaler we download.
pub const PHOTO_UPSCALER: &str = "R-ESRGAN 4x+";
/// A1111's name for the anime upscaler we download.
pub const ANIME_UPSCALER: &str = "R-ESRGAN 4x+ Anime6B";

/// How a hires fix enlarges the first pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiresUpscaler {
    /// sd.cpp's built-in resize, e.g. `latent` or `lanczos`.
    Builtin(&'static str),
    /// An upscaler model file.
    Model(ExtraFile),
}

/// The upscaler an A1111 / Forge name stands for, and whether it is that
/// exact one. Model upscalers we don't offer (4x-UltraSharp, NMKD…) become the
/// RealESRGAN of the same kind: closer to the original than a plain resize.
/// `None` for names that aren't upscalers at all.
#[must_use]
pub fn hires_upscaler(name: &str) -> Option<(HiresUpscaler, bool)> {
    let key = name.trim().to_ascii_lowercase();
    let builtin = match key.as_str() {
        "latent" | "latent (bilinear)" => Some("latent"),
        "latent (antialiased)" => Some("latent_antialiased"),
        "latent (bicubic)" => Some("latent_bicubic"),
        "latent (bicubic antialiased)" => Some("latent_bicubic_antialiased"),
        "latent (nearest)" => Some("latent_nearest"),
        "latent (nearest-exact)" => Some("latent_nearest_exact"),
        "lanczos" => Some("lanczos"),
        "nearest" => Some("nearest"),
        "none" => Some("none"),
        _ => None,
    };
    if let Some(mode) = builtin {
        return Some((HiresUpscaler::Builtin(mode), true));
    }
    let anime = key.contains("anime");
    let model = if anime {
        ExtraFile::EsrganAnime
    } else {
        ExtraFile::EsrganPhoto
    };
    let exact = matches!(
        key.as_str(),
        "r-esrgan 4x+"
            | "r-esrgan 4x+ anime6b"
            | "realesrgan_x4plus"
            | "realesrgan_x4plus_anime_6b"
    );
    let is_model = exact
        || [
            "esrgan", "sharp", "nmkd", "4x", "2x", "8x", "x4", "x2", "swinir", "scunet", "dat",
            "hat",
        ]
        .iter()
        .any(|w| key.contains(w));
    is_model.then_some((HiresUpscaler::Model(model), exact))
}

/// Words in a checkpoint name that mean anime or illustration.
const ANIME_WORDS: [&str; 11] = [
    "illustrious",
    "pony",
    "noob",
    "anime",
    "animagine",
    "wai",
    "hentai",
    "manga",
    "toon",
    "2d",
    "anima",
];

/// The upscaler that suits a recipe's images: anime for anime checkpoints,
/// photo otherwise.
#[must_use]
pub fn upscaler_for(recipe: Option<&Recipe>) -> ExtraFile {
    let anime = recipe.and_then(|r| r.checkpoint.as_ref()).is_some_and(|c| {
        let name = c.name.to_ascii_lowercase();
        c.family == Some(crate::ModelFamily::Anima) || ANIME_WORDS.iter().any(|w| name.contains(w))
    });
    if anime {
        ExtraFile::EsrganAnime
    } else {
        ExtraFile::EsrganPhoto
    }
}

/// A1111's name for an upscaler file we offer.
#[must_use]
pub const fn upscaler_name(file: ExtraFile) -> &'static str {
    match file {
        ExtraFile::EsrganAnime => ANIME_UPSCALER,
        ExtraFile::SeedVr2 => "SeedVR2",
        _ => PHOTO_UPSCALER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_a1111_upscaler_names() {
        assert_eq!(
            hires_upscaler("Latent (nearest-exact)"),
            Some((HiresUpscaler::Builtin("latent_nearest_exact"), true))
        );
        assert_eq!(
            hires_upscaler("R-ESRGAN 4x+ Anime6B"),
            Some((HiresUpscaler::Model(ExtraFile::EsrganAnime), true))
        );
        assert_eq!(
            hires_upscaler("4x-UltraSharp"),
            Some((HiresUpscaler::Model(ExtraFile::EsrganPhoto), false))
        );
        assert_eq!(
            hires_upscaler("4x-AnimeSharp"),
            Some((HiresUpscaler::Model(ExtraFile::EsrganAnime), false))
        );
        assert_eq!(hires_upscaler("something else"), None);
    }
}
