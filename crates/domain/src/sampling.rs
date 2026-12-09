//! Sampler, scheduler and RNG names, spelled exactly as stable-diffusion.cpp expects.

use crate::string_enum::string_enum;

string_enum! {
    /// Sampling method (sd.cpp `--sampling-method`).
    pub enum Sampler {
        Euler => "euler",
        EulerA => "euler_a",
        Heun => "heun",
        Dpm2 => "dpm2",
        DpmPp2sA => "dpm++2s_a",
        DpmPp2m => "dpm++2m",
        DpmPp2mV2 => "dpm++2mv2",
        DpmPp2mSde => "dpm++2m_sde",
        DpmPp2mSdeBt => "dpm++2m_sde_bt",
        Ipndm => "ipndm",
        IpndmV => "ipndm_v",
        Lcm => "lcm",
        DdimTrailing => "ddim_trailing",
        Tcd => "tcd",
        ResMultistep => "res_multistep",
        Res2s => "res_2s",
        ErSde => "er_sde",
        EulerCfgPp => "euler_cfg_pp",
        EulerACfgPp => "euler_a_cfg_pp",
        EulerGe => "euler_ge",
        Lms => "lms",
    }
}

string_enum! {
    /// Sigma schedule (sd.cpp `--scheduler`).
    pub enum Scheduler {
        Discrete => "discrete",
        Karras => "karras",
        Exponential => "exponential",
        Ays => "ays",
        Gits => "gits",
        SgmUniform => "sgm_uniform",
        Simple => "simple",
        Smoothstep => "smoothstep",
        KlOptimal => "kl_optimal",
        Lcm => "lcm",
        BongTangent => "bong_tangent",
        Beta => "beta",
    }
}

string_enum! {
    /// Noise generator; matching the source tool's RNG is what makes seeds reproduce.
    pub enum Rng {
        /// Matches A1111 / Forge (GPU Philox).
        Cuda => "cuda",
        /// Matches `ComfyUI` (CPU MT19937).
        Cpu => "cpu",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_strings() {
        for s in Sampler::ALL {
            assert_eq!(s.as_str().parse::<Sampler>().unwrap(), *s);
        }
        assert_eq!("dpm++2m".parse::<Sampler>().unwrap(), Sampler::DpmPp2m);
        assert!("DPM++ 2M".parse::<Sampler>().is_err());
    }
}
