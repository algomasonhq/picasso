//! Pending resources → model references with SHA256, family and file info.

use picasso_domain::{ModelRef, ResourceKind};

use crate::api::{ApiError, CivitaiApi};
use crate::draft::{Lookup, PendingResource};
use crate::dto::ModelVersion;
use crate::note::ImportNote;

/// A file as Civitai offers it for download.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteFile {
    /// File name on Civitai.
    pub file_name: String,
    /// Size in bytes.
    pub size_bytes: u64,
    /// Download URL.
    pub download_url: Option<String>,
}

/// A referenced file after lookup. `model.sha256` is `None` when unresolved.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedResource {
    pub kind: ResourceKind,
    pub model: ModelRef,
    pub weight: Option<f64>,
    /// Civitai's file, when found.
    pub remote: Option<RemoteFile>,
    /// Trigger words.
    pub trained_words: Vec<String>,
    /// Civitai's base-model label.
    pub base_model: Option<String>,
}

/// Looks every pending resource up on Civitai. Failures become notes; the
/// resource stays in the list, unresolved.
pub async fn resolve_all<A: CivitaiApi>(
    api: &A,
    pending: Vec<PendingResource>,
    notes: &mut Vec<ImportNote>,
) -> Vec<ResolvedResource> {
    let mut out = Vec::with_capacity(pending.len());
    for p in pending {
        let found = match lookup(api, &p.lookup).await {
            Ok(found) => found,
            Err(e) => {
                notes.push(ImportNote::LookupFailed {
                    kind: p.kind,
                    name: p.label(),
                    error: e.to_string(),
                });
                None
            }
        };
        if found.is_none() && p.lookup != Lookup::Name && !notes.iter().any(is_failure_for(&p)) {
            notes.push(ImportNote::NotOnCivitai {
                kind: p.kind,
                name: p.label(),
            });
        }
        out.push(match found {
            Some(version) => from_version(p.kind, p.weight, &version),
            None => unresolved(&p),
        });
    }
    out
}

fn is_failure_for(p: &PendingResource) -> impl Fn(&ImportNote) -> bool + '_ {
    move |n| matches!(n, ImportNote::LookupFailed { name, .. } if *name == p.label())
}

async fn lookup<A: CivitaiApi>(api: &A, lookup: &Lookup) -> Result<Option<ModelVersion>, ApiError> {
    match lookup {
        Lookup::VersionId(id) => api.model_version(*id).await,
        Lookup::Hash(hash) => api.model_version_by_hash(hash).await,
        Lookup::Name => Ok(None),
    }
}

/// A resource found on Civitai as this version.
pub(crate) fn from_version(
    kind: ResourceKind,
    weight: Option<f64>,
    v: &ModelVersion,
) -> ResolvedResource {
    let model = ModelRef {
        name: v.display_name(),
        sha256: v.sha256(),
        civitai_version_id: Some(v.id),
        family: v.family(),
    };
    let remote = v.primary_file().map(|f| RemoteFile {
        file_name: f.name.clone(),
        size_bytes: kib_to_bytes(f.size_kb),
        download_url: f.download_url.clone(),
    });
    ResolvedResource {
        kind,
        model,
        weight,
        remote,
        trained_words: v.trigger_words(),
        base_model: v.base_model.clone(),
    }
}

fn unresolved(p: &PendingResource) -> ResolvedResource {
    ResolvedResource {
        kind: p.kind,
        model: ModelRef::named(p.label()),
        weight: p.weight,
        remote: None,
        trained_words: Vec::new(),
        base_model: None,
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // sizes are small, positive
fn kib_to_bytes(kib: f64) -> u64 {
    (kib.max(0.0) * 1024.0).round() as u64
}
