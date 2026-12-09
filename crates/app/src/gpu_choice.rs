//! The `[gpu] use` setting: "auto", a card number (as `picasso settings`
//! lists them), "both" or "split".

use std::fmt;
use std::str::FromStr;

use picasso_service::Gpu;
use serde::Deserialize;

/// Which card(s) render, as written in the config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum GpuChoice {
    #[default]
    Auto,
    Card(usize),
    Both,
    Split,
}

impl GpuChoice {
    pub const fn gpu(self) -> Gpu {
        match self {
            Self::Auto => Gpu::Auto,
            Self::Card(n) => Gpu::Card(n),
            Self::Both => Gpu::Both,
            Self::Split => Gpu::Split,
        }
    }

    /// The `[gpu] use` value for `gpu`.
    pub fn config_value(gpu: Gpu) -> String {
        match gpu {
            Gpu::Auto => "auto".to_owned(),
            Gpu::Card(n) => n.to_string(),
            Gpu::Both => "both".to_owned(),
            Gpu::Split => "split".to_owned(),
        }
    }
}

impl FromStr for GpuChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "both" | "all" => Ok(Self::Both),
            "split" => Ok(Self::Split),
            n => n
                .parse()
                .map(Self::Card)
                .map_err(|_| format!("gpu \"{s}\": use auto, a card number, both or split")),
        }
    }
}

impl TryFrom<String> for GpuChoice {
    type Error = String;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl fmt::Display for GpuChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Card(n) => write!(f, "card {n}"),
            Self::Both => f.write_str("both (one image per card at a time)"),
            Self::Split => f.write_str("split (one model over all cards)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Gpu, GpuChoice};

    #[test]
    fn parses_setting() {
        assert_eq!("auto".parse(), Ok(GpuChoice::Auto));
        assert_eq!("1".parse(), Ok(GpuChoice::Card(1)));
        assert_eq!("Both".parse(), Ok(GpuChoice::Both));
        assert_eq!("split".parse(), Ok(GpuChoice::Split));
        assert!("fast".parse::<GpuChoice>().is_err());
        for gpu in [Gpu::Auto, Gpu::Card(1), Gpu::Both, Gpu::Split] {
            assert_eq!(
                GpuChoice::config_value(gpu)
                    .parse::<GpuChoice>()
                    .unwrap()
                    .gpu(),
                gpu
            );
        }
    }
}
