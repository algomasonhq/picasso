//! The picture a recipe starts from: loaded, extended for outpainting, masked,
//! and the result laid back onto it so untouched pixels stay exact.

use std::path::Path;

use image::imageops::{FilterType, fast_blur, resize};
use image::{GrayImage, Luma, RgbImage};
use imageproc::distance_transform::euclidean_squared_distance_transform;
use picasso_domain::{Extend, InputImage};
use picasso_engine::{Image, InitImage};

use super::crop::{self, Region};

/// How far an outpaint reaches into the kept picture: the new margins fade
/// into it across this many pixels, so no seam shows.
const OVERLAP: u32 = 64;
/// The band where an inpaint fades into the kept picture, as a share of the
/// mask's longer side, and its limits in pixels.
const SEAM_SHARE: f64 = 0.1;
const SEAM_MIN: f64 = 8.0;
const SEAM_MAX: f64 = 64.0;

/// What the engine starts from, and how to finish its result.
#[derive(Debug)]
pub struct Source {
    pub init: InitImage,
    /// `None` = keep the result as rendered (plain image to image).
    pub keep: Option<Keep>,
    /// The render's size when it isn't the recipe's: a small inpaint renders
    /// only its area, in that area's shape.
    pub size: Option<(u32, u32)>,
}

/// The full-size picture and how much of the result goes where.
#[derive(Debug)]
pub struct Keep {
    base: RgbImage,
    /// 255 = the result, 0 = the base picture.
    weight: GrayImage,
    /// The part of `base` the result covers.
    region: Region,
}

/// Loads a recipe's start picture for a `width`×`height` render.
pub fn load(input: &InputImage, width: u32, height: u32) -> Result<Source, String> {
    let picture = read(&input.path)?.to_rgb8();
    let painted = input
        .mask
        .as_deref()
        .map(|p| read_mask(p, picture.width(), picture.height()))
        .transpose()?;
    let extend = input.extend.filter(|e| !e.is_empty());
    let (base, masks) = match (extend, painted) {
        (Some(e), painted) => {
            let (canvas, mut masks) = extended(&picture, e);
            if let Some(p) = painted {
                let mut placed = GrayImage::new(canvas.width(), canvas.height());
                image::imageops::overlay(&mut placed, &p, e.left.into(), e.top.into());
                masks = masks.union(&Masks::painted(placed));
            }
            (canvas, Some(masks))
        }
        (None, Some(painted)) => {
            let masks = Masks::painted(painted);
            if let Some(region) = crop::region(&masks.blend, (width, height)) {
                return Ok(masked_area(
                    picture,
                    masks,
                    input.strength,
                    region,
                    (width, height),
                ));
            }
            (picture, Some(masks))
        }
        (None, None) => (picture, None),
    };
    Ok(from_parts(base, masks, input.strength, width, height))
}

/// A small inpaint: only `region` (mask plus context) is rendered, at
/// `render`'s area in the region's shape, then laid back onto the picture.
fn masked_area(
    picture: RgbImage,
    masks: Masks,
    strength: f64,
    region: Region,
    render: (u32, u32),
) -> Source {
    let (w, h) = crop::render_size(region, render);
    let cut = |img: &GrayImage| {
        image::imageops::crop_imm(img, region.x, region.y, region.width, region.height).to_image()
    };
    let part = image::imageops::crop_imm(&picture, region.x, region.y, region.width, region.height)
        .to_image();
    let repaint = resize(&cut(&masks.repaint), w, h, FilterType::Triangle);
    Source {
        init: InitImage {
            image: to_engine_rgb(resize(&part, w, h, FilterType::Lanczos3)),
            mask: Some(to_engine_gray(repaint)),
            strength,
        },
        keep: Some(Keep {
            base: picture,
            weight: masks.blend,
            region,
        }),
        size: Some((w, h)),
    }
}

/// Largest side of a reference picture handed to an edit model: bigger ones
/// only cost memory (the models work at about one megapixel).
const REFERENCE_SIDE: u32 = 2048;

/// An edit model's pictures: the start picture, then the extra references.
pub fn references(input: &InputImage) -> Result<Vec<Image>, String> {
    std::iter::once(&input.path)
        .chain(&input.references)
        .map(|path| {
            let picture = read(path)?;
            let fitted = if picture.width().max(picture.height()) > REFERENCE_SIDE {
                picture.resize(REFERENCE_SIDE, REFERENCE_SIDE, FilterType::Lanczos3)
            } else {
                picture
            };
            Ok(to_engine_rgb(fitted.to_rgb8()))
        })
        .collect()
}

/// Where the model repaints, and how much of its result is kept per pixel.
#[derive(Debug)]
struct Masks {
    /// 255 = repaint.
    repaint: GrayImage,
    /// 255 = the result, 0 = the picture; soft at the edges.
    blend: GrayImage,
}

impl Masks {
    /// A painted mask. The model repaints a band around it too, and the
    /// result fades across that band from all new (at the painted edge) to
    /// the kept picture, so the seam is drawn by the model, not cut.
    fn painted(mask: GrayImage) -> Self {
        let Some(longest) = crop::longest_side(&mask) else {
            return Self {
                blend: mask.clone(),
                repaint: mask,
            };
        };
        let band = (f64::from(longest) * SEAM_SHARE).clamp(SEAM_MIN, SEAM_MAX);
        let distance = euclidean_squared_distance_transform(&mask);
        let fade = |x: u32, y: u32| {
            let d = distance.get_pixel(x, y).0[0].sqrt() / band;
            // Smoothstep from 1 at the painted edge to 0 at the band's end.
            let t = (1.0 - d).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let (w, h) = mask.dimensions();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0..=255
        let blend = GrayImage::from_fn(w, h, |x, y| Luma([(fade(x, y) * 255.0).round() as u8]));
        let repaint = GrayImage::from_fn(w, h, |x, y| {
            Luma([if distance.get_pixel(x, y).0[0].sqrt() <= band {
                255
            } else {
                0
            }])
        });
        Self { repaint, blend }
    }

    fn union(self, other: &Self) -> Self {
        let max = |a: GrayImage, b: &GrayImage| {
            GrayImage::from_fn(a.width(), a.height(), |x, y| {
                Luma([a.get_pixel(x, y).0[0].max(b.get_pixel(x, y).0[0])])
            })
        };
        Self {
            repaint: max(self.repaint, &other.repaint),
            blend: max(self.blend, &other.blend),
        }
    }
}

/// A picture in memory, changed everywhere by `strength` (no mask).
/// The picture's outlines as white lines on black, at the render's size:
/// what an outlines ControlNet follows.
pub fn outlines(path: &Path, width: u32, height: u32) -> Result<Image, String> {
    let picture = read(path)?.to_luma8();
    let sized = resize(&picture, width, height, FilterType::Triangle);
    let edges = imageproc::edges::canny(&sized, OUTLINE_LOW, OUTLINE_HIGH);
    let rgb = RgbImage::from_fn(width, height, |x, y| {
        let v = edges.get_pixel(x, y).0[0];
        image::Rgb([v, v, v])
    });
    Ok(to_engine_rgb(rgb))
}

/// Canny thresholds (0–255 gradient): the usual A1111 defaults, 100/200,
/// a little lower to keep softer shapes.
const OUTLINE_LOW: f32 = 80.0;
const OUTLINE_HIGH: f32 = 160.0;

pub fn whole(picture: RgbImage, strength: f64, width: u32, height: u32) -> Source {
    from_parts(picture, None, strength, width, height)
}

fn from_parts(
    base: RgbImage,
    masks: Option<Masks>,
    strength: f64,
    width: u32,
    height: u32,
) -> Source {
    let init = to_engine_rgb(resize(&base, width, height, FilterType::Lanczos3));
    let Some(masks) = masks else {
        return Source {
            init: InitImage {
                image: init,
                mask: None,
                strength,
            },
            keep: None,
            size: None,
        };
    };
    let small = resize(&masks.repaint, width, height, FilterType::Triangle);
    let region = Region::whole(base.width(), base.height());
    Source {
        init: InitImage {
            image: init,
            mask: Some(to_engine_gray(small)),
            strength,
        },
        keep: Some(Keep {
            base,
            weight: masks.blend,
            region,
        }),
        size: None,
    }
}

impl Keep {
    /// The result at full size, untouched pixels taken from the picture.
    pub fn finish(&self, result: &Image) -> Image {
        let Region {
            x: rx,
            y: ry,
            width,
            height,
        } = self.region;
        let Some(rendered) = from_engine_rgb(result) else {
            return result.clone();
        };
        let rendered = resize(&rendered, width, height, FilterType::Lanczos3);
        let mut out = self.base.clone();
        for (x, y, new) in rendered.enumerate_pixels() {
            let a = u16::from(self.weight.get_pixel(rx + x, ry + y).0[0]);
            if a == 0 {
                continue;
            }
            let px = out.get_pixel_mut(rx + x, ry + y);
            for (c, n) in px.0.iter_mut().zip(new.0) {
                let mixed = (u16::from(*c) * (255 - a) + u16::from(n) * a + 127) / 255;
                *c = u8::try_from(mixed).unwrap_or(u8::MAX);
            }
        }
        to_engine_rgb(out)
    }
}

/// The picture with `e` added around it: margins continue the edge colours,
/// blurred. The model repaints them plus [`OVERLAP`] pixels of the picture,
/// and its result fades into the picture across that overlap.
fn extended(picture: &RgbImage, e: Extend) -> (RgbImage, Masks) {
    let (pw, ph) = picture.dimensions();
    let (w, h) = e.around(pw, ph);
    let inside =
        |x: u32, y: u32| (e.left..e.left + pw).contains(&x) && (e.top..e.top + ph).contains(&y);
    let stretched = RgbImage::from_fn(w, h, |x, y| {
        let sx = x.saturating_sub(e.left).min(pw - 1);
        let sy = y.saturating_sub(e.top).min(ph - 1);
        *picture.get_pixel(sx, sy)
    });
    let blurred = fast_blur(&stretched, margin_blur(e));
    let canvas = RgbImage::from_fn(w, h, |x, y| {
        if inside(x, y) {
            *stretched.get_pixel(x, y)
        } else {
            *blurred.get_pixel(x, y)
        }
    });
    let reach = OVERLAP.min(pw.min(ph) / 4).max(1);
    // Distance into the picture from the nearest extended side.
    let depth = |x: u32, y: u32| {
        [
            (e.left, x.wrapping_sub(e.left)),
            (e.right, (e.left + pw - 1).wrapping_sub(x)),
            (e.top, y.wrapping_sub(e.top)),
            (e.bottom, (e.top + ph - 1).wrapping_sub(y)),
        ]
        .into_iter()
        .filter(|(side, _)| *side > 0)
        .map(|(_, d)| d)
        .min()
        .unwrap_or(u32::MAX)
    };
    let repaint = GrayImage::from_fn(w, h, |x, y| {
        let new = !inside(x, y) || depth(x, y) < reach;
        Luma([if new { 255 } else { 0 }])
    });
    let blend = GrayImage::from_fn(w, h, |x, y| {
        if !inside(x, y) {
            return Luma([255]);
        }
        let left = reach.saturating_sub(depth(x, y));
        Luma([u8::try_from(left * 255 / reach).unwrap_or(u8::MAX)])
    });
    (canvas, Masks { repaint, blend })
}

/// Blur for the filled margins: enough to leave no streaks for the model to copy.
#[allow(clippy::cast_precision_loss)] // margins are far below f32's exact range
fn margin_blur(e: Extend) -> f32 {
    let widest = e.left.max(e.right).max(e.top).max(e.bottom);
    (widest as f32 / 4.0).clamp(4.0, 64.0)
}

fn read(path: &Path) -> Result<image::DynamicImage, String> {
    image::ImageReader::open(path)
        .and_then(image::ImageReader::with_guessed_format)
        .map_err(image::ImageError::IoError)
        .and_then(image::ImageReader::decode)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// A painted mask at the picture's size: white (or opaque) = repaint.
fn read_mask(path: &Path, width: u32, height: u32) -> Result<GrayImage, String> {
    let decoded = read(path)?;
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

pub fn to_engine_rgb(rgb: RgbImage) -> Image {
    Image {
        width: rgb.width(),
        height: rgb.height(),
        channels: 3,
        pixels: rgb.into_raw(),
    }
}

fn to_engine_gray(gray: GrayImage) -> Image {
    Image {
        width: gray.width(),
        height: gray.height(),
        channels: 1,
        pixels: gray.into_raw(),
    }
}

/// An engine image as RGB; `None` for odd channel counts.
pub fn from_engine_rgb(image: &Image) -> Option<RgbImage> {
    let raw = image.pixels.clone();
    match image.channels {
        3 => RgbImage::from_raw(image.width, image.height, raw),
        4 => {
            let rgba = image::RgbaImage::from_raw(image.width, image.height, raw)?;
            Some(image::buffer::ConvertBuffer::convert(&rgba))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> RgbImage {
        RgbImage::from_fn(64, 48, |x, _| {
            image::Rgb([u8::try_from(x * 4).unwrap_or(0), 50, 90])
        })
    }

    #[test]
    fn outpainting_keeps_the_middle_and_repaints_the_margins() {
        let e = Extend {
            left: 16,
            right: 16,
            top: 0,
            bottom: 0,
        };
        let (canvas, masks) = extended(&picture(), e);
        assert_eq!(canvas.dimensions(), (96, 48));
        assert_eq!(canvas.get_pixel(40, 10), picture().get_pixel(24, 10));
        let (repaint, blend) = (&masks.repaint, &masks.blend);
        assert_eq!(repaint.get_pixel(0, 0).0[0], 255, "margin repainted");
        assert_eq!(repaint.get_pixel(48, 24).0[0], 0, "middle kept");
        assert_eq!(repaint.get_pixel(17, 24).0[0], 255, "overlap repainted");
        assert_eq!(blend.get_pixel(48, 24).0[0], 0, "middle exact");
        let fading = blend.get_pixel(20, 24).0[0];
        assert!(fading > 0 && fading < 255, "overlap fades: {fading}");
    }

    #[test]
    fn finishing_keeps_unmasked_pixels_exact() {
        let base = picture();
        let mut mask = GrayImage::new(64, 48);
        for y in 0..48 {
            for x in 0..16 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let source = from_parts(base.clone(), Some(Masks::painted(mask)), 1.0, 128, 96);
        assert_eq!(source.init.image.width, 128);
        assert_eq!(source.init.mask.as_ref().map(|m| m.channels), Some(1));
        let white = Image {
            width: 128,
            height: 96,
            channels: 3,
            pixels: vec![255; 128 * 96 * 3],
        };
        let out = source.keep.expect("masked").finish(&white);
        let out = from_engine_rgb(&out).expect("rgb");
        assert_eq!(out.dimensions(), (64, 48));
        assert_eq!(out.get_pixel(60, 20), base.get_pixel(60, 20));
        assert_eq!(out.get_pixel(2, 20).0, [255, 255, 255]);
    }
}
