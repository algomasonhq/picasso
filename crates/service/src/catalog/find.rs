//! Finding a local model by what a person types: a file name, a Civitai
//! name, part of either, or a hash prefix.

use picasso_domain::{ModelRef, ResourceKind};

use super::models::ModelInfo;

/// The query matched no model or several.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FindError {
    #[error("no local {kind} matches \"{query}\" (see `picasso models --kind {kind}`)")]
    None { kind: ResourceKind, query: String },
    #[error("\"{query}\" matches several {kind}s: {}", .names.join(", "))]
    Several {
        kind: ResourceKind,
        query: String,
        names: Vec<String>,
    },
}

/// Hash prefixes shorter than this are treated as names.
const MIN_HASH_PREFIX: usize = 8;

/// The one model `query` names. Exact matches win over partial ones.
pub fn find<'a>(
    models: &'a [ModelInfo],
    kind: ResourceKind,
    query: &str,
) -> Result<&'a ModelInfo, FindError> {
    let q = query.trim().to_lowercase();
    let is_hash = q.len() >= MIN_HASH_PREFIX && q.chars().all(|c| c.is_ascii_hexdigit());
    let stem = |m: &ModelInfo| {
        m.path
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    let exact: Vec<&ModelInfo> = models
        .iter()
        .filter(|m| {
            (is_hash && m.sha256.matches_prefix(&q)) || m.name.to_lowercase() == q || stem(m) == q
        })
        .collect();
    let hits = if exact.is_empty() {
        models
            .iter()
            .filter(|m| m.name.to_lowercase().contains(&q) || stem(m).contains(&q))
            .collect()
    } else {
        exact
    };
    match hits.as_slice() {
        [one] => Ok(one),
        [] => Err(FindError::None {
            kind,
            query: query.to_owned(),
        }),
        many => Err(FindError::Several {
            kind,
            query: query.to_owned(),
            names: many.iter().map(|m| m.name.clone()).collect(),
        }),
    }
}

impl ModelInfo {
    /// A recipe reference to this file.
    #[must_use]
    pub fn to_ref(&self) -> ModelRef {
        ModelRef {
            name: self.name.clone(),
            sha256: Some(self.sha256.clone()),
            civitai_version_id: self.civitai_version_id,
            family: self.family,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use picasso_domain::Sha256;

    use super::*;

    fn model(name: &str, file: &str, hash_byte: &str) -> ModelInfo {
        ModelInfo {
            kind: ResourceKind::Lora,
            sha256: Sha256::parse(&hash_byte.repeat(32)).unwrap(),
            path: PathBuf::from(format!("/m/loras/{file}.safetensors")),
            size_bytes: 0,
            name: name.into(),
            family: None,
            base_model: None,
            trained_words: Vec::new(),
            civitai_model_id: None,
            civitai_version_id: None,
            previews: Vec::new(),
            cover: 0,
            tuning: None,
        }
    }

    #[test]
    fn finds_by_name_file_or_hash() {
        let models = [
            model("Soft style v1.0", "LoRA", "ab"),
            model("Soft Booster v4", "Soft_Booster_v4", "cd"),
        ];
        let k = ResourceKind::Lora;
        assert_eq!(find(&models, k, "lora").unwrap().name, "Soft style v1.0");
        assert_eq!(find(&models, k, "booster").unwrap().name, "Soft Booster v4");
        assert_eq!(
            find(&models, k, "cdcdcdcdcd").unwrap().name,
            "Soft Booster v4"
        );
        assert!(matches!(
            find(&models, k, "soft"),
            Err(FindError::Several { .. })
        ));
        assert!(matches!(
            find(&models, k, "nothing"),
            Err(FindError::None { .. })
        ));
    }
}
