//! API tokens: the standard environment variables win over the config file.

use serde::Deserialize;

/// `[tokens]` in `config.toml`. Empty strings count as unset.
#[derive(Debug, Default, Deserialize)]
pub struct Tokens {
    /// Civitai API token; `CIVITAI_TOKEN` overrides it.
    #[serde(default)]
    pub civitai: Option<String>,
    /// Hugging Face token; `HF_TOKEN` overrides it.
    #[serde(default)]
    pub huggingface: Option<String>,
}

/// Standard variable names, shared with other tools.
pub const CIVITAI_ENV: &str = "CIVITAI_TOKEN";
pub const HUGGINGFACE_ENV: &str = "HF_TOKEN";

/// Where a token comes from, for display (never the token itself).
pub fn status(file: Option<&str>, env: &str) -> String {
    let set = |v: &str| !v.trim().is_empty();
    if std::env::var(env).is_ok_and(|v| set(&v)) {
        format!("set (from {env})")
    } else if file.is_some_and(set) {
        "set (in the config)".to_owned()
    } else {
        let flag = if env == CIVITAI_ENV {
            "--civitai-token"
        } else {
            "--hf-token"
        };
        format!("not set (picasso settings {flag} …, or {env})")
    }
}

impl Tokens {
    /// Applies `CIVITAI_TOKEN` / `HF_TOKEN` on top of the file values.
    #[must_use]
    pub fn with_env(self) -> Self {
        self.with_overrides(|name| std::env::var(name).ok())
    }

    fn with_overrides(self, env: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            civitai: pick(env(CIVITAI_ENV), self.civitai),
            huggingface: pick(env(HUGGINGFACE_ENV), self.huggingface),
        }
    }
}

fn pick(env: Option<String>, file: Option<String>) -> Option<String> {
    let set = |v: &String| !v.trim().is_empty();
    env.filter(set).or(file.filter(set))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(civitai: &str, hf: &str) -> Tokens {
        Tokens {
            civitai: Some(civitai.into()),
            huggingface: Some(hf.into()),
        }
    }

    #[test]
    fn env_wins_and_empty_values_are_unset() {
        let t = file("from-file", "").with_overrides(|name| match name {
            CIVITAI_ENV => Some("from-env".into()),
            _ => None,
        });
        assert_eq!(t.civitai.as_deref(), Some("from-env"));
        assert_eq!(t.huggingface, None);
    }

    #[test]
    fn file_used_when_env_empty() {
        let t = file("from-file", "hf").with_overrides(|_| Some(String::new()));
        assert_eq!(t.civitai.as_deref(), Some("from-file"));
        assert_eq!(t.huggingface.as_deref(), Some("hf"));
    }
}
