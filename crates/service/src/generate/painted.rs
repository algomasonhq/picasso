//! Where an inpaint repaints, at the start picture's size: the painted mask
//! file, the described shapes, or both together, turned inside out on request.

use std::path::Path;

use image::imageops::{FilterType, resize};
use image::{GrayImage, Luma};
use picasso_domain::{InputImage, MaskShape};

/// The repaint mask for a `width`×`height` picture: 255 = repaint, 0 = keep.
/// `None` when the recipe has no mask.
pub(crate) fn mask(
    input: &InputImage,
    width: u32,
    height: u32,
) -> Result<Option<GrayImage>, String> {
    if !input.masked() {
        return Ok(None);
    }
    let mut mask = match &input.mask {
        Some(path) => read(path, width, height)?,
        None => GrayImage::new(width, height),
    };
    draw(&mut mask, &input.shapes);
    if input.invert {
        image::imageops::invert(&mut mask);
    }
    Ok(Some(mask))
}

/// Adds `shapes` to `mask`, sampling each pixel at its middle.
fn draw(mask: &mut GrayImage, shapes: &[MaskShape]) {
    if shapes.is_empty() {
        return;
    }
    let (w, h) = (f64::from(mask.width()), f64::from(mask.height()));
    for (x, y, p) in mask.enumerate_pixels_mut() {
        let (u, v) = ((f64::from(x) + 0.5) / w, (f64::from(y) + 0.5) / h);
        if shapes.iter().any(|s| s.contains(u, v)) {
            *p = Luma([255]);
        }
    }
}

/// A painted mask file at the picture's size: white (or opaque) = repaint.
fn read(path: &Path, width: u32, height: u32) -> Result<GrayImage, String> {
    let decoded = super::source::read(path)?;
    let gray = if decoded.color().has_alpha() {
        let rgba = decoded.to_rgba8();
        GrayImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y).0;
            Luma([p[3].min(p[0].max(p[1]).max(p[2]))])
        })
    } else {
        decoded.to_luma8()
    };
    let sized = resize(&gray, width, height, FilterType::Nearest);
    Ok(GrayImage::from_fn(width, height, |x, y| {
        Luma([if sized.get_pixel(x, y).0[0] > 127 {
            255
        } else {
            0
        }])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(shapes: &[&str], invert: bool) -> InputImage {
        InputImage {
            shapes: shapes.iter().map(|s| s.parse().unwrap()).collect(),
            invert,
            ..InputImage::default()
        }
    }

    #[test]
    fn shapes_are_drawn_at_the_picture_size() {
        let m = mask(
            &input(&["left half", "box:0.75,0,0.25,0.25"], false),
            100,
            40,
        )
        .unwrap()
        .unwrap();
        assert_eq!(m.get_pixel(10, 30).0[0], 255, "left half");
        assert_eq!(m.get_pixel(60, 30).0[0], 0);
        assert_eq!(m.get_pixel(90, 5).0[0], 255, "top-right box");
        let pixels = m.pixels().filter(|p| p.0[0] == 255).count();
        assert_eq!(pixels, 50 * 40 + 25 * 10);
    }

    #[test]
    fn invert_keeps_the_shape_and_repaints_the_rest() {
        let m = mask(&input(&["ellipse:0.25,0.25,0.5,0.5"], true), 80, 80)
            .unwrap()
            .unwrap();
        assert_eq!(m.get_pixel(40, 40).0[0], 0, "inside kept");
        assert_eq!(m.get_pixel(2, 2).0[0], 255, "outside repainted");
    }

    #[test]
    fn no_mask_means_none() {
        assert!(mask(&input(&[], false), 10, 10).unwrap().is_none());
    }
}
