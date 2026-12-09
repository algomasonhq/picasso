//! Finds model files in the configured folders.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use picasso_domain::ResourceKind;
use walkdir::WalkDir;

use crate::folders::ModelFolders;

pub(crate) use picasso_domain::MODEL_EXTENSIONS;

/// A model file on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundFile {
    pub path: PathBuf,
    pub kind: ResourceKind,
    pub size: u64,
    /// Modification time, seconds since the Unix epoch.
    pub modified: u64,
}

/// Lists model files under every folder. A file reachable from two folders is
/// listed once, under the first kind that reaches it.
#[must_use]
pub fn scan(folders: &ModelFolders) -> Vec<FoundFile> {
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    for (kind, root) in folders.iter() {
        for entry in WalkDir::new(root)
            .follow_links(true)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || !is_model_file(entry.path()) {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let path = entry.path().to_path_buf();
            if !seen.insert(path.clone()) {
                continue;
            }
            found.push(FoundFile {
                path,
                kind,
                size: meta.len(),
                modified: modified_secs(&meta),
            });
        }
    }
    found
}

/// Modification time in seconds since the Unix epoch (0 if unknown).
pub(crate) fn modified_secs(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn is_model_file(path: &Path) -> bool {
    let hidden = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'));
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| MODEL_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()));
    !hidden && (ext_ok || is_tokenizer(path))
}

/// A tokenizer file some text encoders need (`*tokenizer*.json`).
fn is_tokenizer(path: &Path) -> bool {
    let json = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let named = path
        .file_stem()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("tokenizer"));
    json && named
}
