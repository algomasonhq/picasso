//! Small JPEG copies of rendered PNGs, for chat clients and thumbnails.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

use jpeg_encoder::{ColorType, Encoder};

/// JPEG quality of previews.
const QUALITY: u8 = 90;

/// `path` as a JPEG no larger than `max_side` pixels on either side.
pub fn jpeg(path: &Path, max_side: u32) -> io::Result<Vec<u8>> {
    let (rgb, width, height) = read_rgb(path)?;
    encode(&rgb, width, height, max_side)
}

/// `path` cut to the `aspect` (width, height) around its centre, as a JPEG
/// no larger than `max_side`: a thumbnail that fills its tile exactly.
pub fn thumbnail(path: &Path, aspect: (u32, u32), max_side: u32) -> io::Result<Vec<u8>> {
    let (rgb, width, height) = read_rgb(path)?;
    let (rgb, width, height) = crop(&rgb, width, height, aspect);
    encode(&rgb, width, height, max_side)
}

/// `rgb` with `mask` (255 = repaint, same size) tinted red, as a JPEG no
/// larger than `max_side`, and the share of the picture the mask covers.
pub fn masked(
    rgb: &image::RgbImage,
    mask: &image::GrayImage,
    max_side: u32,
) -> io::Result<(Vec<u8>, f64)> {
    let mut tinted = rgb.clone();
    let mut covered = 0u64;
    for (px, m) in tinted.pixels_mut().zip(mask.pixels()) {
        if m.0[0] > 127 {
            covered += 1;
            let [r, g, b] = px.0;
            px.0 = [r.midpoint(255), g / 2, b / 2];
        }
    }
    let (w, h) = tinted.dimensions();
    #[allow(clippy::cast_precision_loss)] // pixel counts
    let share = covered as f64 / (f64::from(w) * f64::from(h)).max(1.0);
    Ok((encode(tinted.as_raw(), w, h, max_side)?, share))
}

fn encode(rgb: &[u8], width: u32, height: u32, max_side: u32) -> io::Result<Vec<u8>> {
    let (rgb, width, height) = shrink(rgb, width, height, max_side.max(1));
    let side = |n: u32| u16::try_from(n).map_err(|_| invalid("image too large for JPEG"));
    let mut out = Vec::new();
    Encoder::new(&mut out, QUALITY)
        .encode(&rgb, side(width)?, side(height)?, ColorType::Rgb)
        .map_err(invalid)?;
    Ok(out)
}

/// The centre of an RGB image with the `aspect` (width, height).
fn crop(rgb: &[u8], width: u32, height: u32, aspect: (u32, u32)) -> (Vec<u8>, u32, u32) {
    let (aw, ah) = (u64::from(aspect.0.max(1)), u64::from(aspect.1.max(1)));
    let (w, h) = (u64::from(width), u64::from(height));
    let (cw, ch) = if w * ah > h * aw {
        ((h * aw / ah).max(1), h)
    } else {
        (w, (w * ah / aw).max(1))
    };
    let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
    let mut out = Vec::new();
    for y in y0..y0 + ch {
        let start = usize::try_from((y * w + x0) * 3).unwrap_or(0);
        let end = start + usize::try_from(cw * 3).unwrap_or(0);
        out.extend_from_slice(&rgb[start..end]);
    }
    #[allow(clippy::cast_possible_truncation)] // no larger than the image
    (out, cw as u32, ch as u32)
}

/// Decodes a PNG to 8-bit RGB.
fn read_rgb(path: &Path) -> io::Result<(Vec<u8>, u32, u32)> {
    let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(invalid)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| invalid("image too large"))?;
    let mut buf = vec![0; size];
    let info = reader.next_frame(&mut buf).map_err(invalid)?;
    buf.truncate(info.buffer_size());
    let rgb = match info.color_type {
        png::ColorType::Rgba => buf
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&v| [v; 3]).collect(),
        png::ColorType::GrayscaleAlpha => buf
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[v, _]| [v; 3])
            .collect(),
        png::ColorType::Rgb | png::ColorType::Indexed => buf,
    };
    Ok((rgb, info.width, info.height))
}

/// Averages pixel blocks so the longer side is at most `max_side`.
fn shrink(rgb: &[u8], width: u32, height: u32, max_side: u32) -> (Vec<u8>, u32, u32) {
    let long = width.max(height);
    if long <= max_side {
        return (rgb.to_vec(), width, height);
    }
    let (w, h, long, max) = (
        width as usize,
        height as usize,
        long as usize,
        max_side as usize,
    );
    let (tw, th) = ((w * max / long).max(1), (h * max / long).max(1));
    let mut out = Vec::with_capacity(tw * th * 3);
    for ty in 0..th {
        let (y0, y1) = span(ty, th, h);
        for tx in 0..tw {
            let (x0, x1) = span(tx, tw, w);
            let mut sum = [0u64; 3];
            for y in y0..y1 {
                for px in rgb[(y * w + x0) * 3..(y * w + x1) * 3].as_chunks::<3>().0 {
                    for (s, &v) in sum.iter_mut().zip(px) {
                        *s += u64::from(v);
                    }
                }
            }
            let n = u64::try_from((y1 - y0) * (x1 - x0)).unwrap_or(u64::MAX);
            out.extend(sum.map(|s| u8::try_from(s / n).unwrap_or(u8::MAX)));
        }
    }
    let side = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    (out, side(tw), side(th))
}

/// Source range of output index `i` of `out` when `src` maps onto it.
fn span(i: usize, out: usize, src: usize) -> (usize, usize) {
    let start = i * src / out;
    (start, ((i + 1) * src / out).max(start + 1))
}

fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::shrink;

    #[test]
    fn shrinks_by_averaging() {
        // 4×2 image: left half black, right half white.
        let px = |v: u8| [v, v, v];
        let rgb: Vec<u8> = [0, 0, 255, 255, 0, 0, 255, 255]
            .into_iter()
            .flat_map(px)
            .collect();
        let (out, w, h) = shrink(&rgb, 4, 2, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, [0, 0, 0, 255, 255, 255]);
        let (same, ..) = shrink(&rgb, 4, 2, 4);
        assert_eq!(same, rgb);
    }
}
