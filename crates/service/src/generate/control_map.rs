//! The map a ControlNet follows, made from the guide picture: edges found in
//! any picture for outlines; drawings turned white-on-black; everything cut
//! to the render's shape.

use std::path::Path;

use image::imageops::{FilterType, crop_imm, resize};
use image::{GrayImage, Rgb, RgbImage};
use picasso_domain::ControlKind;
use picasso_engine::Image;

use super::source::{read, to_engine_rgb};

/// Canny thresholds (0–255 gradient): a little under A1111's 100/200, to
/// keep softer shapes.
const EDGE_LOW: f32 = 80.0;
const EDGE_HIGH: f32 = 160.0;

/// The `width`×`height` map for `kind` from the picture at `path`, and a
/// note when the picture was changed or doesn't look like that kind of map.
pub fn control_map(
    path: &Path,
    kind: ControlKind,
    width: u32,
    height: u32,
) -> Result<(Image, Option<String>), String> {
    let picture = filled(&read(path)?.to_rgb8(), width, height);
    let look = Look::of(&picture);
    let (map, note) = match kind {
        ControlKind::Outlines if look.lines() => (white_on_black(picture, look), None),
        ControlKind::Outlines => (edges(&picture), None),
        ControlKind::Lineart
        | ControlKind::Scribble
        | ControlKind::Softedge
        | ControlKind::Lines
            if look.gray && look.bright() =>
        {
            let note = format!("{kind}: turned the dark-on-light drawing into light-on-dark");
            (white_on_black(picture, look), Some(note))
        }
        ControlKind::Depth if !look.gray => {
            let note = "depth: the picture isn't grayscale; is it a depth map?".to_owned();
            (picture, Some(note))
        }
        ControlKind::Pose if look.bright() => {
            let note =
                "pose: an OpenPose skeleton is coloured lines on black; this looks like a photo"
                    .to_owned();
            (picture, Some(note))
        }
        _ => (picture, None),
    };
    Ok((to_engine_rgb(map), note))
}

/// What the picture looks like, roughly.
#[derive(Clone, Copy, Debug)]
struct Look {
    /// Every pixel nearly gray.
    gray: bool,
    /// Mean brightness, 0–255.
    mean: f64,
    /// Share of pixels near black or near white.
    two_tone: f64,
}

impl Look {
    fn of(picture: &RgbImage) -> Self {
        let mut colored = 0u64;
        let mut sum = 0u64;
        let mut extreme = 0u64;
        for p in picture.pixels() {
            let [r, g, b] = p.0;
            let (lo, hi) = (r.min(g).min(b), r.max(g).max(b));
            if hi - lo > 24 {
                colored += 1;
            }
            let v = (u16::from(r) + u16::from(g) + u16::from(b)) / 3;
            sum += u64::from(v);
            if !(40..=215).contains(&v) {
                extreme += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)] // pixel counts
        let n = (u64::from(picture.width()) * u64::from(picture.height())).max(1) as f64;
        #[allow(clippy::cast_precision_loss)]
        Self {
            gray: (colored as f64) / n < 0.02,
            mean: sum as f64 / n,
            two_tone: extreme as f64 / n,
        }
    }

    fn bright(self) -> bool {
        self.mean > 127.0
    }

    /// Already an edge or line map: gray, almost all black or white.
    fn lines(self) -> bool {
        self.gray && self.two_tone > 0.9
    }
}

/// Light lines on a dark ground, as ControlNets expect.
fn white_on_black(mut picture: RgbImage, look: Look) -> RgbImage {
    if look.bright() {
        image::imageops::invert(&mut picture);
    }
    picture
}

/// Canny edges, white on black.
fn edges(picture: &RgbImage) -> RgbImage {
    let gray: GrayImage = image::DynamicImage::ImageRgb8(picture.clone()).to_luma8();
    let found = imageproc::edges::canny(&gray, EDGE_LOW, EDGE_HIGH);
    RgbImage::from_fn(found.width(), found.height(), |x, y| {
        let v = found.get_pixel(x, y).0[0];
        Rgb([v, v, v])
    })
}

/// `picture` cut around its centre to the render's shape, then resized to it.
fn filled(picture: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (pw, ph) = (u64::from(picture.width()), u64::from(picture.height()));
    let (w, h) = (u64::from(width.max(1)), u64::from(height.max(1)));
    // The largest piece in the render's shape.
    let (cw, ch) = if pw * h > ph * w {
        (ph * w / h, ph)
    } else {
        (pw, pw * h / w)
    };
    let cut = |v: u64| u32::try_from(v).unwrap_or(u32::MAX).max(1);
    let (cw, ch) = (cut(cw), cut(ch));
    let x = (picture.width() - cw.min(picture.width())) / 2;
    let y = (picture.height() - ch.min(picture.height())) / 2;
    let piece = crop_imm(picture, x, y, cw, ch).to_image();
    resize(&piece, width, height, FilterType::Triangle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save(img: &RgbImage) -> tempfile::NamedTempFile {
        let f = tempfile::Builder::new().suffix(".png").tempfile().unwrap();
        img.save(f.path()).unwrap();
        f
    }

    #[test]
    fn a_dark_on_light_drawing_is_inverted() {
        let mut drawing = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        for x in 0..64 {
            drawing.put_pixel(x, 32, Rgb([0, 0, 0]));
        }
        let f = save(&drawing);
        let (map, note) = control_map(f.path(), ControlKind::Scribble, 64, 64).unwrap();
        assert!(note.is_some());
        assert_eq!(map.pixels[0], 0, "background now black");
        let line = (32 * 64) * 3;
        assert_eq!(map.pixels[line], 255, "line now white");
    }

    #[test]
    fn photos_become_edges_and_edge_maps_stay() {
        let mut photo = RgbImage::from_pixel(64, 64, Rgb([20, 40, 90]));
        for y in 0..64 {
            for x in 32..64 {
                photo.put_pixel(x, y, Rgb([230, 200, 120]));
            }
        }
        let f = save(&photo);
        let (map, _) = control_map(f.path(), ControlKind::Outlines, 64, 64).unwrap();
        let white = map.pixels.chunks(3).filter(|p| p[0] == 255).count();
        assert!(white > 0 && white < 64 * 8, "a vertical edge, {white}");

        let mut edge_map = RgbImage::new(64, 64);
        edge_map.put_pixel(10, 10, Rgb([255, 255, 255]));
        let f = save(&edge_map);
        let (map, _) = control_map(f.path(), ControlKind::Outlines, 64, 64).unwrap();
        assert_eq!(map.pixels.chunks(3).filter(|p| p[0] > 0).count(), 1);
    }

    #[test]
    fn pictures_are_cut_to_the_render_shape() {
        let wide = RgbImage::from_fn(200, 100, |x, _| Rgb([u8::try_from(x).unwrap(), 0, 0]));
        let cut = filled(&wide, 50, 50);
        assert_eq!(cut.dimensions(), (50, 50));
        // The middle half of a 0..200 ramp: 50..150.
        assert!((45..=60).contains(&cut.get_pixel(0, 0).0[0]));
    }
}
