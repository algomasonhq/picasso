//! A checkpoint's usual settings, learned from the example images its author
//! published, and the sizes offered for a recipe.

use crate::capabilities::Size;
use crate::family::ModelFamily;
use crate::recipe::Recipe;
use crate::sampling::{Sampler, Scheduler};

/// How many of the examples' sizes are offered.
const MAX_SIZES: usize = 4;

/// Settings one example used, or (after [`Tuning::learn`]) the usual ones.
/// `None` fields are unknown and leave a recipe alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tuning {
    pub steps: Option<u32>,
    pub cfg: Option<f64>,
    pub guidance: Option<f64>,
    pub sampler: Option<Sampler>,
    /// `Some(None)`: the model's default schedule.
    pub scheduler: Option<Option<Scheduler>>,
    /// `None` = no CLIP skip (also when unknown: examples that don't say use none).
    pub clip_skip: Option<u32>,
    /// Sizes used, most used first.
    pub sizes: Vec<Size>,
}

impl Tuning {
    /// The usual settings across examples: median numbers, most common
    /// choices. `None` when no example says how many steps it used.
    #[must_use]
    pub fn learn(examples: &[Self]) -> Option<Self> {
        let steps = median(examples.iter().filter_map(|e| e.steps.map(f64::from)))?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // small, positive
        let steps = steps.round() as u32;
        let sizes: Vec<Size> = most_common(examples.iter().flat_map(|e| e.sizes.iter().copied()))
            .into_iter()
            .take(MAX_SIZES)
            .collect();
        Some(Self {
            steps: Some(steps),
            cfg: median(examples.iter().filter_map(|e| e.cfg)),
            guidance: median(examples.iter().filter_map(|e| e.guidance)),
            sampler: most_common(examples.iter().filter_map(|e| e.sampler))
                .first()
                .copied(),
            scheduler: most_common(examples.iter().filter_map(|e| e.scheduler))
                .first()
                .copied(),
            clip_skip: most_common(examples.iter().map(|e| e.clip_skip.filter(|c| *c > 1)))
                .first()
                .copied()
                .flatten(),
            sizes,
        })
    }
}

impl Recipe {
    /// Uses the checkpoint's usual settings. The size changes only when
    /// `fresh` or when the current one isn't among [`size_choices`].
    pub fn apply_tuning(&mut self, t: &Tuning, fresh: bool) {
        let family = self.checkpoint.as_ref().and_then(|c| c.family);
        let choices = size_choices(family, Some(t));
        let s = &mut self.sampling;
        if let Some(v) = t.steps {
            s.steps = v;
        }
        if t.cfg.is_some() {
            s.cfg = t.cfg;
        }
        if t.guidance.is_some() {
            s.guidance = t.guidance;
        }
        if let Some(v) = t.sampler {
            s.sampler = v;
        }
        if let Some(v) = t.scheduler {
            s.scheduler = v;
        }
        s.clip_skip = t.clip_skip;
        let current = Size {
            width: s.width,
            height: s.height,
        };
        if (fresh || !choices.contains(&current))
            && let Some(size) = t.sizes.first().or(choices.first())
        {
            (s.width, s.height) = (size.width, size.height);
        }
    }
}

/// Sizes to offer: the family's, plus those the checkpoint's examples use,
/// from tallest to widest.
#[must_use]
pub fn size_choices(family: Option<ModelFamily>, tuning: Option<&Tuning>) -> Vec<Size> {
    let family = family.unwrap_or(ModelFamily::Sdxl);
    let mut sizes: Vec<Size> = family.capabilities().native_sizes.to_vec();
    for size in tuning.into_iter().flat_map(|t| &t.sizes) {
        if !sizes.contains(size) {
            sizes.push(*size);
        }
    }
    sizes.sort_by(|a, b| {
        let ra = f64::from(a.width) / f64::from(a.height);
        let rb = f64::from(b.width) / f64::from(b.height);
        ra.total_cmp(&rb).then(a.width.cmp(&b.width))
    });
    sizes
}

/// Sides of a size made for a picture are multiples of this: every family
/// accepts it.
const FIT_MULTIPLE: u32 = 64;

/// The size to render a `width`×`height` picture at: its shape, at about the
/// family's native pixel count, sides in multiples of 64.
#[must_use]
pub fn size_for(family: Option<ModelFamily>, width: u32, height: u32) -> Size {
    let family = family.unwrap_or(ModelFamily::Sdxl);
    let area = family
        .capabilities()
        .native_sizes
        .iter()
        .map(|s| f64::from(s.width) * f64::from(s.height))
        .fold(512.0 * 512.0, f64::max);
    let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
    let side = |v: f64| {
        let step = f64::from(FIT_MULTIPLE);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // bounded below
        let n = ((v / step).round().max(1.0) as u32).min(4096 / FIT_MULTIPLE);
        n * FIT_MULTIPLE
    };
    Size {
        width: side((area * aspect).sqrt()),
        height: side((area / aspect).sqrt()),
    }
}

/// "Portrait 2:3", "Square", "Landscape 16:9": the shape of a size.
#[must_use]
pub fn shape_label(size: Size) -> String {
    const RATIOS: [(u32, u32); 7] = [(1, 1), (5, 4), (4, 3), (3, 2), (16, 9), (2, 1), (21, 9)];
    let (long, short) = if size.width >= size.height {
        (size.width, size.height)
    } else {
        (size.height, size.width)
    };
    let r = f64::from(long) / f64::from(short.max(1));
    let (a, b) = RATIOS
        .iter()
        .copied()
        .min_by(|x, y| {
            let dx = (f64::from(x.0) / f64::from(x.1) - r).abs();
            let dy = (f64::from(y.0) / f64::from(y.1) - r).abs();
            dx.total_cmp(&dy)
        })
        .unwrap_or((1, 1));
    if a == b {
        "Square".to_owned()
    } else if size.width > size.height {
        format!("Landscape {a}:{b}")
    } else {
        format!("Portrait {b}:{a}")
    }
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut v: Vec<f64> = values.filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[mid]
    } else {
        f64::midpoint(v[mid - 1], v[mid])
    })
}

/// Distinct values, most frequent first (ties: first seen first).
fn most_common<T: PartialEq + Copy>(values: impl Iterator<Item = T>) -> Vec<T> {
    let mut counts: Vec<(T, usize)> = Vec::new();
    for v in values {
        match counts.iter_mut().find(|(x, _)| *x == v) {
            Some((_, n)) => *n += 1,
            None => counts.push((v, 1)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    counts.into_iter().map(|(v, _)| v).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_picture_renders_in_its_shape_at_native_size() {
        use super::size_for;
        use crate::{ModelFamily, Size};
        let sd1 = size_for(Some(ModelFamily::Sd1), 3000, 2000);
        assert_eq!((sd1.width % 64, sd1.height % 64), (0, 0));
        assert!(sd1.width > sd1.height);
        assert_eq!(
            size_for(Some(ModelFamily::Sdxl), 800, 800),
            Size {
                width: 1024,
                height: 1024
            }
        );
    }

    use super::*;
    use crate::{ModelRef, Sampler};

    fn example(steps: u32, cfg: f64, sampler: Sampler, size: (u32, u32)) -> Tuning {
        Tuning {
            steps: Some(steps),
            cfg: Some(cfg),
            sampler: Some(sampler),
            scheduler: Some(None),
            sizes: vec![Size {
                width: size.0,
                height: size.1,
            }],
            ..Tuning::default()
        }
    }

    #[test]
    fn learns_the_usual_settings() {
        let t = Tuning::learn(&[
            example(7, 1.0, Sampler::EulerA, (1344, 1792)),
            example(6, 1.0, Sampler::EulerA, (1344, 1792)),
            example(6, 1.5, Sampler::Euler, (1920, 1088)),
            Tuning::default(),
        ])
        .unwrap();
        assert_eq!(t.steps, Some(6));
        assert_eq!(t.cfg, Some(1.0));
        assert_eq!(t.sampler, Some(Sampler::EulerA));
        assert_eq!(
            t.sizes[0],
            Size {
                width: 1344,
                height: 1792
            }
        );
        assert!(Tuning::learn(&[Tuning::default()]).is_none());
    }

    #[test]
    fn a_fast_merge_gets_its_own_steps_and_size() {
        let mut r = Recipe::starter(ModelRef::named("m"), ModelFamily::Sdxl, "a cat");
        let t = Tuning::learn(&[example(6, 1.5, Sampler::Euler, (896, 1152))]).unwrap();
        r.apply_tuning(&t, false);
        assert_eq!((r.sampling.steps, r.sampling.cfg), (6, Some(1.5)));
        // 832x1216 is still an SDXL size: kept unless the recipe is fresh.
        assert_eq!(r.sampling.height, 1216);
        r.apply_tuning(&t, true);
        assert_eq!((r.sampling.width, r.sampling.height), (896, 1152));
    }

    #[test]
    fn shapes_read_naturally() {
        let s = |w, h| {
            shape_label(Size {
                width: w,
                height: h,
            })
        };
        assert_eq!(s(1024, 1024), "Square");
        assert_eq!(s(832, 1216), "Portrait 2:3");
        assert_eq!(s(1344, 768), "Landscape 16:9");
        assert_eq!(s(896, 1152), "Portrait 4:5");
    }

    #[test]
    fn sizes_go_from_tall_to_wide() {
        let sizes = size_choices(Some(ModelFamily::Sdxl), None);
        assert!(sizes.first().unwrap().height > sizes.first().unwrap().width);
        assert!(sizes.last().unwrap().width > sizes.last().unwrap().height);
    }
}
