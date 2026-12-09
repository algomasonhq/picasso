//! Looking up many local files at once (library info, model browser).

use std::collections::HashMap;

use picasso_domain::Sha256;

use crate::api::{ApiError, BULK_LIMIT, CivitaiApi};
use crate::dto::ModelVersion;

/// Civitai's version for each hash it knows. Calls the bulk endpoint in
/// batches; hashes Civitai doesn't know are absent from the map.
pub async fn versions_by_hash(
    api: &impl CivitaiApi,
    hashes: &[Sha256],
) -> Result<HashMap<Sha256, ModelVersion>, ApiError> {
    let mut found = HashMap::new();
    for batch in hashes.chunks(BULK_LIMIT) {
        let versions = api.model_versions_by_hashes(batch).await?;
        for sha in batch {
            if let Some(v) = best_match(&versions, sha) {
                found.insert(sha.clone(), v.clone());
            }
        }
    }
    Ok(found)
}

/// The response doesn't say which hash matched which version, and the same
/// file is sometimes re-uploaded inside other versions: prefer the version
/// whose *primary* file has the hash.
fn best_match<'a>(versions: &'a [ModelVersion], sha: &Sha256) -> Option<&'a ModelVersion> {
    let owning = versions
        .iter()
        .filter(|v| v.file_with_sha256(sha).is_some());
    let mut fallback = None;
    for v in owning {
        if v.sha256().as_ref() == Some(sha) {
            return Some(v);
        }
        fallback.get_or_insert(v);
    }
    fallback
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn version(id: u64, files: &[(&str, bool)]) -> ModelVersion {
        let files: Vec<_> = files
            .iter()
            .map(|(h, primary)| json!({"name": "f", "primary": primary, "hashes": {"SHA256": h}}))
            .collect();
        serde_json::from_value(json!({
            "id": id, "name": "v", "model": {"name": "m", "type": "LORA"}, "files": files
        }))
        .unwrap()
    }

    #[test]
    fn prefers_the_version_whose_primary_file_matches() {
        let a = "A".repeat(64);
        let b = "B".repeat(64);
        // Version 1 re-uploads file A as a secondary file; version 2 owns it.
        let versions = [
            version(1, &[(&b, true), (&a, false)]),
            version(2, &[(&a, true)]),
        ];
        let sha = Sha256::parse(&a).unwrap();
        assert_eq!(best_match(&versions, &sha).unwrap().id, 2);
        assert_eq!(best_match(&versions[..1], &sha).unwrap().id, 1);
        assert!(best_match(&versions, &Sha256::parse(&"C".repeat(64)).unwrap()).is_none());
    }
}
