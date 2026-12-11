//! What a recipe lacks and how to get it: files to download, and for files
//! no source knows by hash, look-alikes found online by name.

use picasso_service::domain::{Recipe, ResourceKind};
use picasso_service::{
    Availability, FoundModel, ModelQuery, ResourceStatus, Service, search_words,
};
use serde_json::{Value, json};

/// Candidates shown per unknown file.
const CANDIDATES: u32 = 3;

/// `None` when every file is on disk; else what's missing and the next step.
pub async fn missing(service: &Service, recipe: &Recipe) -> anyhow::Result<Option<Value>> {
    let statuses = service.resolve(recipe, |_| {}).await?;
    Ok(offer(service, recipe, &statuses).await)
}

/// The offer for `statuses` (from an import or a resolve).
pub async fn offer(
    service: &Service,
    recipe: &Recipe,
    statuses: &[ResourceStatus],
) -> Option<Value> {
    let absent: Vec<&ResourceStatus> = statuses
        .iter()
        .filter(|s| !matches!(s.availability, Availability::Local(_)))
        .collect();
    if absent.is_empty() {
        return None;
    }
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
    let mut files = Vec::new();
    let mut unknown = false;
    for s in &absent {
        let mut file = json!({"kind": s.kind.as_str(), "name": s.name});
        if let Some(size) = s.size_bytes {
            file["size_mb"] = json!(size / 1_000_000);
        }
        if s.availability == Availability::Unresolvable {
            unknown = true;
            // A checkpoint's family is what's unknown; don't narrow its search.
            let family = (s.kind != ResourceKind::Checkpoint)
                .then_some(family)
                .flatten();
            file["candidates"] = json!(look_alikes(service, &s.name, s.kind, family).await);
        } else {
            file["downloadable"] = json!(true);
        }
        files.push(file);
    }
    let next = match (unknown, absent.len()) {
        (false, _) => "download_missing() gets them all (or generate with download_missing=true)",
        (true, n) if n > 1 => {
            "download_missing() gets the downloadable ones; for each unknown file, download_model \
             one of its candidates (source, id) or pick a local model with list_models, then \
             change the recipe to use it"
        }
        _ => {
            "this file isn't known by its hash: download_model one of its candidates (source, id) \
             or pick a local model with list_models, then change the recipe to use it"
        }
    };
    Some(json!({ "missing": files, "next": next }))
}

async fn look_alikes(
    service: &Service,
    name: &str,
    kind: ResourceKind,
    family: Option<picasso_service::domain::ModelFamily>,
) -> Vec<Value> {
    let query = ModelQuery {
        text: search_words(name),
        kind: Some(kind),
        family,
        limit: CANDIDATES,
        ..ModelQuery::default()
    };
    let found = service.search_models(&query).await;
    found
        .models
        .iter()
        .take(CANDIDATES as usize * 2)
        .map(brief)
        .collect()
}

fn brief(m: &FoundModel) -> Value {
    let v = m.versions.first();
    json!({
        "source": m.source,
        "id": m.id,
        "name": m.name,
        "base_model": v.and_then(|v| v.base_model.clone()),
        "downloads": m.downloads,
    })
}
