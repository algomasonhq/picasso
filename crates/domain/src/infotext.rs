//! Recipe → A1111 `parameters` text, the format other tools (and Civitai)
//! read from PNGs.

use std::fmt::Write as _;

use crate::recipe::Recipe;
use crate::sampling::{Rng, Sampler, Scheduler};

/// The A1111 infotext for a recipe.
#[must_use]
pub fn infotext(recipe: &Recipe) -> String {
    let mut out = recipe.prompt.positive.clone();
    // A1111 keeps LoRA weights only in prompt tags; other tools read them there.
    for lora in &recipe.loras {
        let _ = write!(
            out,
            " <lora:{}:{}>",
            alias(&lora.model.name),
            number(lora.weight)
        );
    }
    if let Some(neg) = recipe.prompt.negative.as_deref().filter(|n| !n.is_empty()) {
        let _ = write!(out, "\nNegative prompt: {neg}");
    }
    let s = &recipe.sampling;
    let mut fields: Vec<(&str, String)> = vec![
        ("Steps", s.steps.to_string()),
        ("Sampler", sampler_label(s.sampler).to_owned()),
    ];
    if let Some(sched) = s.scheduler {
        fields.push(("Schedule type", scheduler_label(sched).to_owned()));
    }
    if let Some(cfg) = s.cfg {
        fields.push(("CFG scale", number(cfg)));
    }
    if let Some(g) = s.guidance {
        fields.push(("Distilled CFG Scale", number(g)));
    }
    fields.push(("Seed", s.seed.to_string()));
    if s.rng == Rng::Cpu {
        // A1111's name for CPU noise; GPU noise is its default and unnamed.
        fields.push(("RNG", "CPU".to_owned()));
    }
    fields.push(("Size", format!("{}x{}", s.width, s.height)));
    if let Some(ckpt) = &recipe.checkpoint {
        if let Some(h) = &ckpt.sha256 {
            fields.push(("Model hash", h.auto_v2().to_owned()));
        }
        fields.push(("Model", ckpt.name.clone()));
    }
    if let Some(vae) = &recipe.vae {
        if let Some(h) = &vae.sha256 {
            fields.push(("VAE hash", h.auto_v2().to_owned()));
        }
        fields.push(("VAE", vae.name.clone()));
    }
    if let Some(skip) = s.clip_skip.filter(|&c| c > 1) {
        fields.push(("Clip skip", skip.to_string()));
    }
    let h = &recipe.hires;
    if h.enabled {
        fields.push(("Denoising strength", number(h.denoise)));
        fields.push(("Hires upscale", number(h.scale)));
        if h.steps > 0 {
            fields.push(("Hires steps", h.steps.to_string()));
        }
        fields.push(("Hires upscaler", h.upscaler.clone()));
    }
    let loras = hash_list(recipe.loras.iter().map(|l| &l.model));
    if !loras.is_empty() {
        fields.push(("Lora hashes", loras));
    }
    let tis = hash_list(recipe.embeddings.iter());
    if !tis.is_empty() {
        fields.push(("TI hashes", tis));
    }
    fields.push(("Version", format!("picasso {}", env!("CARGO_PKG_VERSION"))));

    out.push('\n');
    let line: Vec<String> = fields
        .into_iter()
        .map(|(k, v)| format!("{k}: {}", quote(&v)))
        .collect();
    out.push_str(&line.join(", "));
    out
}

/// `name: autov2, …` for references with a hash.
fn hash_list<'a>(refs: impl Iterator<Item = &'a crate::resource::ModelRef>) -> String {
    refs.filter_map(|m| {
        m.sha256
            .as_ref()
            .map(|h| format!("{}: {}", m.name.replace([',', ':'], " "), h.auto_v2()))
    })
    .collect::<Vec<_>>()
    .join(", ")
}

/// A name usable inside `<lora:…>` tags and hash lists.
fn alias(name: &str) -> String {
    name.replace([',', ':', '<', '>', '\n'], " ")
}

/// A1111 quotes values containing separators.
fn quote(value: &str) -> String {
    if value.contains([',', ':', '\n', '"']) {
        format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        value.to_owned()
    }
}

fn number(v: f64) -> String {
    let s = format!("{v:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// A1111's display name for a sampler.
#[must_use]
pub const fn sampler_label(s: Sampler) -> &'static str {
    match s {
        Sampler::Euler => "Euler",
        Sampler::EulerA => "Euler a",
        Sampler::Heun => "Heun",
        Sampler::Dpm2 => "DPM2",
        Sampler::DpmPp2sA => "DPM++ 2S a",
        Sampler::DpmPp2m => "DPM++ 2M",
        Sampler::DpmPp2mSde => "DPM++ 2M SDE",
        Sampler::Lms => "LMS",
        Sampler::Lcm => "LCM",
        Sampler::DdimTrailing => "DDIM",
        Sampler::Ipndm => "iPNDM",
        Sampler::IpndmV => "iPNDM_v",
        Sampler::Tcd => "TCD",
        Sampler::ResMultistep => "Res Multistep",
        Sampler::ErSde => "ER SDE",
        Sampler::EulerCfgPp => "Euler CFG++",
        Sampler::EulerACfgPp => "Euler a CFG++",
        // No A1111 equivalent: use sd.cpp's own name.
        other => other.as_str(),
    }
}

/// A1111's display name for a scheduler.
#[must_use]
pub const fn scheduler_label(s: Scheduler) -> &'static str {
    match s {
        Scheduler::Discrete => "Normal",
        Scheduler::Karras => "Karras",
        Scheduler::Exponential => "Exponential",
        Scheduler::SgmUniform => "SGM Uniform",
        Scheduler::Simple => "Simple",
        Scheduler::Beta => "Beta",
        Scheduler::KlOptimal => "KL Optimal",
        Scheduler::Ays => "Align Your Steps",
        other => other.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Hires, LoraRef, ModelRef, Prompt, Sampling, Sha256};

    fn recipe() -> Recipe {
        let sha = Sha256::parse(&"ab".repeat(32)).unwrap();
        Recipe {
            version: 1,
            name: None,
            source: None,
            checkpoint: Some(ModelRef {
                sha256: Some(sha),
                ..ModelRef::named("Model, v2")
            }),
            vae: None,
            loras: vec![LoraRef {
                model: ModelRef::named("Cat: Style"),
                weight: 0.7,
                triggers_added: Vec::new(),
            }],
            embeddings: Vec::new(),
            prompt: Prompt {
                positive: "a cat".into(),
                negative: Some("blurry".into()),
            },
            sampling: Sampling {
                seed: 42,
                steps: 25,
                sampler: Sampler::DpmPp2m,
                scheduler: Some(Scheduler::Karras),
                cfg: Some(4.0),
                guidance: None,
                clip_skip: Some(2),
                rng: Rng::Cuda,
                width: 832,
                height: 1216,
            },
            hires: Hires::default(),
            input: None,
            video: None,
            outlines: None,
            look: None,
            person: None,
        }
    }

    #[test]
    fn writes_a1111_layout() {
        let text = infotext(&recipe());
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("a cat <lora:Cat  Style:0.7>"));
        assert_eq!(lines.next(), Some("Negative prompt: blurry"));
        let params = lines.next().unwrap();
        assert!(params.starts_with(
            "Steps: 25, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 4, Seed: 42, \
             Size: 832x1216, Model hash: ababababab, "
        ));
        assert!(params.contains("Model: \"Model, v2\""));
        assert!(params.contains("Clip skip: 2"));
    }
}
