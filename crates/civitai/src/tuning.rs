//! A checkpoint's usual settings, from the example images on its Civitai page.

use picasso_domain::{Size, Tuning};

use crate::draft::fit_side;
use crate::dto::ModelVersion;
use crate::meta::GenerationMeta;
use crate::sampler_names::map_sampler;

/// What the author's examples have in common; `None` when they don't say.
#[must_use]
pub fn tuning(version: &ModelVersion) -> Option<Tuning> {
    let examples: Vec<Tuning> = version
        .images
        .iter()
        .filter_map(|i| GenerationMeta::from_value(i.meta.as_ref()?))
        .map(|m| example(&m))
        .collect();
    Tuning::learn(&examples)
}

fn example(m: &GenerationMeta) -> Tuning {
    let choice = m
        .sampler
        .as_deref()
        .map(|name| map_sampler(name, m.scheduler.as_deref()));
    let sizes = match (m.width, m.height) {
        (Some(w), Some(h)) => vec![Size {
            width: fit_side(Some(w)),
            height: fit_side(Some(h)),
        }],
        _ => Vec::new(),
    };
    Tuning {
        steps: m.steps.filter(|s| *s > 0),
        cfg: m.cfg_scale,
        guidance: m.distilled_cfg,
        sampler: choice.map(|c| c.sampler),
        scheduler: choice.map(|c| c.scheduler),
        clip_skip: m.clip_skip,
        sizes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(metas: &[serde_json::Value]) -> ModelVersion {
        let images: Vec<serde_json::Value> = metas
            .iter()
            .map(|m| serde_json::json!({"url": "u", "type": "image", "meta": m}))
            .collect();
        serde_json::from_value(serde_json::json!({
            "id": 1, "name": "v", "model": {"name": "m", "type": "Checkpoint"},
            "files": [], "images": images,
        }))
        .unwrap()
    }

    #[test]
    fn a_turbo_checkpoint_gets_its_few_steps() {
        let meta = |steps: u32| {
            serde_json::json!({"steps": steps, "cfgScale": 1, "sampler": "Euler a",
                "scheduler": "simple", "width": 1344, "height": 1792})
        };
        let t = tuning(&version(&[
            meta(7),
            meta(6),
            meta(6),
            serde_json::Value::Null,
        ]))
        .unwrap();
        assert_eq!(t.steps, Some(6));
        assert_eq!(t.cfg, Some(1.0));
        assert_eq!(t.sampler, Some(picasso_domain::Sampler::EulerA));
        assert_eq!(
            t.sizes,
            vec![Size {
                width: 1344,
                height: 1792
            }]
        );
        assert!(tuning(&version(&[])).is_none());
    }
}
