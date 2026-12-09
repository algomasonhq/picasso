//! A1111 / Forge / ComfyUI sampler and scheduler names → sd.cpp names.

use picasso_domain::{Sampler, Scheduler};

/// The sampler (and scheduler) to use for a foreign sampler name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerChoice {
    pub sampler: Sampler,
    pub scheduler: Option<Scheduler>,
    /// False when sd.cpp has no exact equivalent and the nearest was chosen.
    pub exact: bool,
}

/// Scheduler suffixes A1111 appends to sampler names, e.g. `DPM++ 2M Karras`.
const SCHEDULER_SUFFIXES: &[(&str, Scheduler)] = &[
    (" karras", Scheduler::Karras),
    (" exponential", Scheduler::Exponential),
    (" sgm uniform", Scheduler::SgmUniform),
];

/// Normalised sampler key → (sampler, exact). Keys: lowercase, no spaces or
/// underscores, `++` → `pp`, `ancestral` → `a`.
const SAMPLERS: &[(&str, Sampler, bool)] = &[
    ("euler", Sampler::Euler, true),
    ("eulera", Sampler::EulerA, true),
    ("heun", Sampler::Heun, true),
    ("dpm2", Sampler::Dpm2, true),
    ("dpm2a", Sampler::Dpm2, false),
    ("dpmpp2sa", Sampler::DpmPp2sA, true),
    ("dpmpp2m", Sampler::DpmPp2m, true),
    ("dpmpp2msde", Sampler::DpmPp2mSde, true),
    ("dpmppsde", Sampler::DpmPp2mSde, false),
    ("dpmpp3msde", Sampler::DpmPp2mSde, false),
    ("lms", Sampler::Lms, true),
    ("lcm", Sampler::Lcm, true),
    ("ipndm", Sampler::Ipndm, true),
    ("ipndmv", Sampler::IpndmV, true),
    ("tcd", Sampler::Tcd, true),
    ("ddim", Sampler::DdimTrailing, false),
    ("resmultistep", Sampler::ResMultistep, true),
    ("ersde", Sampler::ErSde, true),
    ("eulercfgpp", Sampler::EulerCfgPp, true),
    ("euleracfgpp", Sampler::EulerACfgPp, true),
    ("unipc", Sampler::DpmPp2m, false),
    ("deis", Sampler::DpmPp2m, false),
    ("restart", Sampler::Euler, false),
];

fn sampler_key(name: &str) -> String {
    name.to_ascii_lowercase()
        .replace("++", "pp")
        .replace("ancestral", "a")
        .chars()
        .filter(|c| !matches!(c, ' ' | '_' | '-'))
        .collect()
}

/// Maps a foreign sampler name plus an optional separate scheduler name.
#[must_use]
pub fn map_sampler(name: &str, scheduler: Option<&str>) -> SamplerChoice {
    let lower = name.trim().to_ascii_lowercase();
    let (base, suffix_scheduler) = SCHEDULER_SUFFIXES
        .iter()
        .find_map(|(suffix, s)| lower.strip_suffix(suffix).map(|b| (b.to_owned(), Some(*s))))
        .or_else(|| underscored_scheduler(&lower))
        .unwrap_or((lower, None));
    let key = sampler_key(&base);
    let (sampler, sampler_exact) = SAMPLERS
        .iter()
        .find(|(k, ..)| *k == key)
        .map_or((Sampler::Euler, false), |(_, s, exact)| (*s, *exact));
    let (scheduler, scheduler_exact) = match suffix_scheduler {
        Some(s) => (Some(s), true),
        None => scheduler.map_or((None, true), map_scheduler),
    };
    SamplerChoice {
        sampler,
        scheduler,
        exact: sampler_exact && scheduler_exact,
    }
}

/// Civitai's generator joins them with an underscore: `Euler_beta`,
/// `DPM++ 2M_sgm_uniform`.
fn underscored_scheduler(lower: &str) -> Option<(String, Option<Scheduler>)> {
    let named = Scheduler::ALL.iter().map(|s| (s.as_str(), *s));
    named
        .chain([("normal", Scheduler::Discrete)])
        .find_map(|(name, s)| {
            let base = lower.strip_suffix(name)?.strip_suffix('_')?;
            Some((base.to_owned(), Some(s)))
        })
}

/// Maps a separate scheduler name; `None` means "model default".
fn map_scheduler(name: &str) -> (Option<Scheduler>, bool) {
    let key = name.trim().to_ascii_lowercase().replace([' ', '-'], "_");
    match key.as_str() {
        "" | "automatic" | "auto" => (None, true),
        "normal" => (Some(Scheduler::Discrete), true),
        other => other.parse().map_or((None, false), |s| (Some(s), true)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civitai_joins_sampler_and_scheduler_with_an_underscore() {
        let c = map_sampler("Euler_beta", None);
        assert_eq!(
            (c.sampler, c.scheduler, c.exact),
            (Sampler::Euler, Some(Scheduler::Beta), true)
        );
        let c = map_sampler("DPM++ 2M_sgm_uniform", None);
        assert_eq!(
            (c.sampler, c.scheduler),
            (Sampler::DpmPp2m, Some(Scheduler::SgmUniform))
        );
        let c = map_sampler("res_multistep_beta", None);
        assert_eq!(
            (c.sampler, c.scheduler),
            (Sampler::ResMultistep, Some(Scheduler::Beta))
        );
        assert_eq!(map_sampler("res_multistep", None).scheduler, None);
    }

    fn pick(name: &str, sched: Option<&str>) -> (Sampler, Option<Scheduler>, bool) {
        let c = map_sampler(name, sched);
        (c.sampler, c.scheduler, c.exact)
    }

    #[test]
    fn maps_a1111_combined_names() {
        assert_eq!(
            pick("DPM++ 2M Karras", None),
            (Sampler::DpmPp2m, Some(Scheduler::Karras), true)
        );
        assert_eq!(pick("Euler a", None), (Sampler::EulerA, None, true));
        assert_eq!(
            pick("DPM++ 2M SDE Exponential", None),
            (Sampler::DpmPp2mSde, Some(Scheduler::Exponential), true)
        );
        assert_eq!(
            pick("DPM++ 2S a", Some("Automatic")),
            (Sampler::DpmPp2sA, None, true)
        );
    }

    #[test]
    fn maps_comfyui_names() {
        assert_eq!(
            pick("dpmpp_2m", Some("karras")),
            (Sampler::DpmPp2m, Some(Scheduler::Karras), true)
        );
        assert_eq!(
            pick("euler_ancestral", Some("normal")),
            (Sampler::EulerA, Some(Scheduler::Discrete), true)
        );
        assert_eq!(
            pick("dpmpp_2m_sde", Some("sgm_uniform")),
            (Sampler::DpmPp2mSde, Some(Scheduler::SgmUniform), true)
        );
    }

    #[test]
    fn approximates_unknown_names() {
        assert_eq!(pick("UniPC", None), (Sampler::DpmPp2m, None, false));
        assert_eq!(pick("Something New", None), (Sampler::Euler, None, false));
        assert_eq!(
            pick("euler", Some("ddim_uniform")),
            (Sampler::Euler, None, false)
        );
    }
}
