//! PNG files with generation metadata: A1111's `parameters` text (read by
//! other tools and Civitai) and the exact recipe in `picasso-recipe`.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use picasso_engine::Image;
use png::text_metadata::ITXtChunk;

/// A1111's chunk keyword.
pub const PARAMETERS: &str = "parameters";
/// Our chunk keyword: the recipe as TOML.
pub const RECIPE: &str = "picasso-recipe";

/// Text found in a PNG.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PngText {
    pub parameters: Option<String>,
    pub recipe: Option<String>,
    pub width: u32,
    pub height: u32,
}

/// Writes `image` into `file`.
pub fn write(
    file: File,
    image: &Image,
    parameters: &str,
    recipe_toml: &str,
) -> Result<(), png::EncodingError> {
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width, image.height);
    encoder.set_color(match image.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        4 => png::ColorType::Rgba,
        _ => png::ColorType::Rgb,
    });
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    // PIL (A1111) writes tEXt when the text is Latin-1, iTXt otherwise; readers expect the same.
    if parameters.chars().all(|c| u32::from(c) <= 0xFF) {
        writer.write_text_chunk(&png::text_metadata::TEXtChunk::new(PARAMETERS, parameters))?;
    } else {
        writer.write_text_chunk(&ITXtChunk::new(PARAMETERS, parameters))?;
    }
    let mut recipe = ITXtChunk::new(RECIPE, recipe_toml);
    recipe.compress_text()?;
    writer.write_text_chunk(&recipe)?;
    writer.write_image_data(&image.pixels)?;
    writer.finish()
}

/// Reads the generation text of a PNG.
pub fn read(path: &Path) -> Result<PngText, png::DecodingError> {
    let decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    let reader = decoder.read_info()?;
    let info = reader.info();
    let mut out = PngText {
        width: info.width,
        height: info.height,
        ..PngText::default()
    };
    let latin1 = info
        .uncompressed_latin1_text
        .iter()
        .map(|c| (c.keyword.as_str(), Ok(c.text.clone())));
    let z = info
        .compressed_latin1_text
        .iter()
        .map(|c| (c.keyword.as_str(), c.get_text()));
    let utf8 = info
        .utf8_text
        .iter()
        .map(|c| (c.keyword.as_str(), c.get_text()));
    for (keyword, text) in latin1.chain(z).chain(utf8) {
        let slot = match keyword {
            PARAMETERS => &mut out.parameters,
            RECIPE => &mut out.recipe,
            _ => continue,
        };
        if slot.is_none() {
            *slot = text.ok();
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_text_and_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.png");
        let image = Image {
            width: 2,
            height: 1,
            channels: 3,
            pixels: vec![255, 0, 0, 0, 0, 255],
        };
        let params = "a cat, (smile:1.2)\nNegative prompt: blurry\nSteps: 20";
        let recipe = "version = 1\n[prompt]\npositive = \"ねこ\"\n";
        write(File::create(&path).unwrap(), &image, params, recipe).unwrap();
        let text = read(&path).unwrap();
        assert_eq!(text.parameters.as_deref(), Some(params));
        assert_eq!(text.recipe.as_deref(), Some(recipe));
        assert_eq!((text.width, text.height), (2, 1));
    }

    #[test]
    fn non_latin1_parameters_use_itxt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("b.png");
        let image = Image {
            width: 1,
            height: 1,
            channels: 3,
            pixels: vec![0, 0, 0],
        };
        write(File::create(&path).unwrap(), &image, "ねこ", "").unwrap();
        assert_eq!(read(&path).unwrap().parameters.as_deref(), Some("ねこ"));
    }
}
