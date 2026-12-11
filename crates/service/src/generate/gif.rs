//! A clip → looping GIF, for when the H.264 codec is off or unavailable.

use std::path::Path;

use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use picasso_engine::{Clip, Image};

/// Palette quality vs speed (1 best … 30 fastest); 10 is quick and clean.
const SPEED: i32 = 10;

/// Writes `clip` to `path` as an endlessly looping GIF.
pub fn write(path: &Path, clip: &Clip) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = GifEncoder::new_with_speed(std::io::BufWriter::new(file), SPEED);
    encoder
        .set_repeat(Repeat::Infinite)
        .map_err(|e| e.to_string())?;
    let delay = Delay::from_numer_denom_ms(1000, clip.fps.max(1));
    let frames = clip
        .frames
        .iter()
        .map(|f| Frame::from_parts(rgba(f), 0, 0, delay));
    encoder.encode_frames(frames).map_err(|e| e.to_string())
}

fn rgba(frame: &Image) -> RgbaImage {
    let channels = usize::from(frame.channels.max(1));
    let pixels = frame
        .pixels
        .chunks_exact(channels)
        .flat_map(|px| match px {
            [g] => [*g, *g, *g, 255],
            [g, a] => [*g, *g, *g, *a],
            [r, g, b] => [*r, *g, *b, 255],
            [r, g, b, a, ..] => [*r, *g, *b, *a],
            [] => [0, 0, 0, 255],
        })
        .collect();
    RgbaImage::from_raw(frame.width, frame.height, pixels).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_clip_becomes_a_looping_gif() {
        let frames = (0..4u8)
            .map(|i| Image {
                width: 32,
                height: 24,
                channels: 3,
                pixels: vec![i * 60; 32 * 24 * 3],
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.gif");
        write(
            &path,
            &Clip {
                frames,
                fps: 8,
                audio: None,
            },
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert!(bytes.windows(11).any(|w| w == b"NETSCAPE2.0"), "loops");
    }
}
