//! Local model files as the browser shows them: name, family, triggers, previews.

use std::path::PathBuf;

use picasso_civitai::dto::ModelVersion;
use picasso_domain::{ModelFamily, ResourceKind, Sha256, Tuning};
use picasso_library::IndexEntry;

use super::cache::InfoCache;
use super::sync::PREVIEWS;

/// One local model file.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub kind: ResourceKind,
    pub sha256: Sha256,
    pub path: PathBuf,
    pub size_bytes: u64,
    /// Civitai's "model version" name, or the file name.
    pub name: String,
    /// `None` when Civitai doesn't know the file.
    pub family: Option<ModelFamily>,
    /// Civitai's label, e.g. `Illustrious`.
    pub base_model: Option<String>,
    pub trained_words: Vec<String>,
    pub civitai_model_id: Option<u64>,
    pub civitai_version_id: Option<u64>,
    /// Cached example images.
    pub previews: Vec<PathBuf>,
    /// The one shown for the model: an index into `previews`.
    pub cover: usize,
    /// The settings its author's examples use (checkpoints).
    pub tuning: Option<Tuning>,
}

impl ModelInfo {
    /// The model's picture: the one the user chose, or the first.
    #[must_use]
    pub fn cover_preview(&self) -> Option<&PathBuf> {
        self.previews
            .get(self.cover)
            .or_else(|| self.previews.first())
    }
}

/// Which models to list. Files of unknown family pass a family filter
/// (they might fit; hiding the user's own files would be worse).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelFilter {
    pub kind: Option<ResourceKind>,
    pub family: Option<ModelFamily>,
}

impl ModelFilter {
    fn accepts(self, m: &ModelInfo) -> bool {
        self.kind.is_none_or(|k| k == m.kind)
            && match (self.family, m.family) {
                (Some(want), Some(have)) => want == have,
                _ => true,
            }
    }
}

/// Joins index entries with cached info, filtered and sorted
/// (kind, then known families first, then name).
pub fn list(entries: &[IndexEntry], cache: &InfoCache, filter: ModelFilter) -> Vec<ModelInfo> {
    let mut models: Vec<ModelInfo> = entries
        .iter()
        .filter(|e| !is_second_expert(e))
        .map(|e| describe(e, cache))
        .filter(|m| filter.accepts(m))
        .collect();
    models.sort_by(|a, b| {
        (a.kind as u8, a.family.is_none(), a.name.to_lowercase()).cmp(&(
            b.kind as u8,
            b.family.is_none(),
            b.name.to_lowercase(),
        ))
    });
    models
}

/// A high-noise expert: it comes with its family, never on its own.
fn is_second_expert(e: &IndexEntry) -> bool {
    if e.kind != ResourceKind::Checkpoint {
        return false;
    }
    let name = e.stem().to_lowercase().replace(['_', '-', ' '], "");
    name.contains("highnoise")
        || picasso_domain::ExtraFile::ALL
            .iter()
            .filter(|x| x.spec().part == picasso_domain::Part::HighNoise)
            .any(|x| x.spec().accepted().any(|sha| sha == e.sha256))
}

/// The family of a checkpoint Civitai doesn't know, from its tensors.
fn probed_family(e: &IndexEntry, cache: &InfoCache) -> Option<ModelFamily> {
    if e.kind != ResourceKind::Checkpoint {
        return None;
    }
    let architecture = cache.architecture(&e.sha256, &e.path)?;
    ModelFamily::from_architecture(&architecture, &e.stem())
}

fn describe(e: &IndexEntry, cache: &InfoCache) -> ModelInfo {
    let info = cache.info(&e.sha256);
    let previews = cache.previews(&e.sha256, PREVIEWS);
    ModelInfo {
        kind: e.kind,
        sha256: e.sha256.clone(),
        path: e.path.clone(),
        size_bytes: e.size,
        name: info
            .as_ref()
            .map_or_else(|| e.stem(), ModelVersion::display_name),
        family: info
            .as_ref()
            .and_then(ModelVersion::family)
            .or_else(|| probed_family(e, cache)),
        base_model: info.as_ref().and_then(|v| v.base_model.clone()),
        trained_words: info
            .as_ref()
            .map(ModelVersion::trigger_words)
            .unwrap_or_default(),
        civitai_model_id: info.as_ref().and_then(|v| v.model_id),
        civitai_version_id: info.as_ref().map(|v| v.id),
        cover: cache.cover(&e.sha256, &previews),
        previews,
        tuning: info
            .as_ref()
            .filter(|_| e.kind == ResourceKind::Checkpoint)
            .and_then(picasso_civitai::tuning),
    }
}
