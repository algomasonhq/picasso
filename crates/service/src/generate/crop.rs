//! Inpainting part of a big picture at full detail: only a render-sized
//! window around the mask is rendered, then laid back. Rendering the whole
//! picture instead would shrink it to the model's size, and the repainted
//! area would come out soft. The window is never smaller than the render, so
//! nothing is blown up: the model sees things at the picture's own scale.

use image::GrayImage;

/// A rectangle of the picture, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Region {
    /// The whole `width`×`height` picture.
    pub const fn whole(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// Above this share of the picture, the whole picture is rendered.
const MOST: f64 = 0.6;
/// Sizes snap to this (what the models need).
const MULTIPLE: u32 = 64;

/// Where to render for `blend` (non-zero = changes) on its picture: the
/// changed box with context around it, or `None` for the whole picture
/// (nothing changed, or most of it did). `render` is the render's size.
pub fn region(blend: &GrayImage, render: (u32, u32)) -> Option<Region> {
    let (pw, ph) = blend.dimensions();
    let (x0, y0, x1, y1) = changed_box(blend)?;
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    // Context: a quarter of the box's longer side, at least 64 pixels.
    let pad = (bw.max(bh) / 4).max(64);
    let (x, width) = span(x0, bw, pad, render.0, pw);
    let (y, height) = span(y0, bh, pad, render.1, ph);
    let area = f64::from(width) * f64::from(height);
    (area <= MOST * f64::from(pw) * f64::from(ph)).then_some(Region {
        x,
        y,
        width,
        height,
    })
}

/// The render size for `region`: the same area as `render`, its shape.
pub fn render_size(region: Region, render: (u32, u32)) -> (u32, u32) {
    let area = f64::from(render.0) * f64::from(render.1);
    let aspect = f64::from(region.width) / f64::from(region.height);
    let side = |v: f64| {
        let step = f64::from(MULTIPLE);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // bounded below
        let n = ((v / step).round().max(1.0) as u32).min(4096 / MULTIPLE);
        n * MULTIPLE
    };
    (side((area * aspect).sqrt()), side((area / aspect).sqrt()))
}

/// One axis of the region: `start..start+len` grown by `pad` on each side,
/// to at least `least`, kept inside `0..limit`.
fn span(start: u32, len: u32, pad: u32, least: u32, limit: u32) -> (u32, u32) {
    let mut lo = start.saturating_sub(pad);
    let mut hi = (start + len + pad).min(limit);
    let short = least.saturating_sub(hi - lo);
    lo = lo.saturating_sub(short / 2);
    hi = (hi + short - short / 2).min(limit);
    // Still short at an edge: grow the other way.
    let short = least.saturating_sub(hi - lo);
    lo = lo.saturating_sub(short);
    (lo, hi - lo)
}

/// The longer side of the box around `mask`'s non-zero pixels, if any.
pub fn longest_side(mask: &GrayImage) -> Option<u32> {
    boxed(mask, true).map(|(x0, y0, x1, y1)| (x1 - x0).max(y1 - y0) + 1)
}

/// The longer side of the box around `mask`'s zero (kept) pixels, if any.
pub fn longest_kept_side(mask: &GrayImage) -> Option<u32> {
    boxed(mask, false).map(|(x0, y0, x1, y1)| (x1 - x0).max(y1 - y0) + 1)
}

/// The smallest box holding every non-zero pixel, inclusive.
fn changed_box(mask: &GrayImage) -> Option<(u32, u32, u32, u32)> {
    boxed(mask, true)
}

/// The smallest box holding every pixel that is non-zero (`set`) or zero.
fn boxed(mask: &GrayImage, set: bool) -> Option<(u32, u32, u32, u32)> {
    let mut found: Option<(u32, u32, u32, u32)> = None;
    for (x, y, p) in mask.enumerate_pixels() {
        if (p.0[0] != 0) != set {
            continue;
        }
        found = Some(match found {
            None => (x, y, x, y),
            Some((a, b, c, d)) => (a.min(x), b.min(y), c.max(x), d.max(y)),
        });
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn mask(w: u32, h: u32, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            Luma([u8::from((x0..x1).contains(&x) && (y0..y1).contains(&y)) * 255])
        })
    }

    #[test]
    fn a_small_mask_renders_its_area_with_context() {
        let m = mask(2048, 2048, (1240, 960, 1480, 1240));
        let r = region(&m, (1024, 1024)).expect("small");
        assert!(r.x <= 1240 - 64 && r.y <= 960 - 64, "{r:?}");
        assert!(
            r.x + r.width >= 1480 + 64 && r.y + r.height >= 1240 + 64,
            "{r:?}"
        );
        assert_eq!((r.width, r.height), (1024, 1024), "render-sized: {r:?}");
    }

    #[test]
    fn a_picture_at_the_render_size_is_rendered_whole() {
        let m = mask(1024, 1024, (270, 530, 680, 960));
        assert_eq!(region(&m, (1024, 1024)), None);
        let tiny = mask(1024, 1024, (500, 500, 520, 520));
        assert_eq!(region(&tiny, (1024, 1024)), None);
    }

    #[test]
    fn a_big_mask_or_none_renders_the_whole_picture() {
        assert_eq!(
            region(&mask(1024, 1024, (0, 0, 900, 900)), (1024, 1024)),
            None
        );
        assert_eq!(region(&GrayImage::new(64, 64), (1024, 1024)), None);
    }

    #[test]
    fn a_mask_at_the_edge_stays_inside_the_picture() {
        let m = mask(2048, 1536, (1990, 1500, 2048, 1536));
        let r = region(&m, (1024, 1024)).expect("small");
        assert_eq!(r.x + r.width, 2048);
        assert_eq!(r.y + r.height, 1536);
        assert_eq!((r.width, r.height), (1024, 1024), "{r:?}");
    }

    #[test]
    fn the_render_keeps_the_area_and_takes_the_region_shape() {
        let r = Region {
            x: 0,
            y: 0,
            width: 600,
            height: 300,
        };
        let (w, h) = render_size(r, (1024, 1024));
        assert_eq!((w % 64, h % 64), (0, 0));
        assert!(w > h * 3 / 2, "{w}x{h}");
        let area = f64::from(w) * f64::from(h);
        assert!((area / (1024.0 * 1024.0) - 1.0).abs() < 0.1, "{w}x{h}");
    }
}
