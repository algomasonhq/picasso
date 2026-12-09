//! What front ends show: per-file status and import results.

use picasso_civitai::ResolvedResource;
use picasso_domain::{Recipe, ResourceKind, Sha256};
use picasso_library::{Availability, Resolution};

/// One file a recipe needs, and whether it is usable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceStatus {
    pub kind: ResourceKind,
    pub name: String,
    pub sha256: Option<Sha256>,
    pub availability: Availability,
    /// Download size, when known from Civitai.
    pub size_bytes: Option<u64>,
}

/// The result of an import.
#[derive(Clone, Debug)]
pub struct ImportReport {
    /// The recipe, with hashes of files found locally by name filled in.
    pub recipe: Recipe,
    /// Every referenced file.
    pub resources: Vec<ResourceStatus>,
    /// Import notes and validation warnings, one line each.
    pub notes: Vec<String>,
}

/// Joins local availability with Civitai's file sizes.
pub(crate) fn statuses(
    resolutions: Vec<Resolution>,
    remote: &[ResolvedResource],
    memory: Option<u64>,
) -> Vec<ResourceStatus> {
    resolutions
        .into_iter()
        .map(|r| {
            let size_bytes = r
                .extra
                .map(|e| e.spec().download_for(memory).size_bytes)
                .or_else(|| remote_size(remote, &r));
            ResourceStatus {
                kind: r.kind,
                name: r.name,
                sha256: r.sha256,
                availability: r.availability,
                size_bytes,
            }
        })
        .collect()
}

/// Civitai's size for a resolved file, matched by hash (or name if unhashed).
fn remote_size(remote: &[ResolvedResource], r: &Resolution) -> Option<u64> {
    remote
        .iter()
        .find(|rr| {
            rr.kind == r.kind
                && match (&rr.model.sha256, &r.sha256) {
                    (Some(a), Some(b)) => a == b,
                    _ => rr.model.name == r.name,
                }
        })
        .and_then(|rr| rr.remote.as_ref())
        .map(|f| f.size_bytes)
}

/// Puts hashes of files found locally by name into the recipe, so it becomes
/// fully resolved and portable.
pub(crate) fn fill_local_hashes(recipe: &mut Recipe, resolutions: &[Resolution]) {
    let fill = |kind: ResourceKind, model: &mut picasso_domain::ModelRef| {
        if model.sha256.is_some() {
            return;
        }
        if let Some(r) = resolutions.iter().find(|r| {
            r.kind == kind
                && r.name == model.name
                && matches!(r.availability, Availability::Local(_))
        }) {
            model.sha256.clone_from(&r.sha256);
        }
    };
    if let Some(m) = recipe.checkpoint.as_mut() {
        fill(ResourceKind::Checkpoint, m);
    }
    if let Some(m) = recipe.vae.as_mut() {
        fill(ResourceKind::Vae, m);
    }
    for l in &mut recipe.loras {
        fill(ResourceKind::Lora, &mut l.model);
    }
    for m in &mut recipe.embeddings {
        fill(ResourceKind::Embedding, m);
    }
}
