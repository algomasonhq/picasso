//! The library index: every model file with its hash. Files are only re-hashed
//! when their size or modification time changes.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use picasso_domain::{ResourceKind, Sha256, model_file_stem};
use serde::{Deserialize, Serialize};

use crate::error::LibraryError;
use crate::folders::ModelFolders;
use crate::hasher::sha256_file;
use crate::scanner::{FoundFile, modified_secs, scan};

const INDEX_VERSION: u32 = 1;

/// One indexed file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexEntry {
    pub path: PathBuf,
    pub kind: ResourceKind,
    pub size: u64,
    pub modified: u64,
    pub sha256: Sha256,
}

impl IndexEntry {
    /// File name without extension.
    #[must_use]
    pub fn stem(&self) -> String {
        self.path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

/// All indexed model files.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Index {
    version: u32,
    entries: Vec<IndexEntry>,
}

/// Progress while hashing new or changed files.
#[derive(Clone, Copy, Debug)]
pub struct HashProgress<'a> {
    /// 1-based position among files to hash.
    pub current: usize,
    /// Files to hash in this refresh.
    pub total: usize,
    /// File being hashed.
    pub path: &'a Path,
    /// Its size in bytes.
    pub size: u64,
}

/// What a refresh did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefreshStats {
    pub files: usize,
    pub hashed: usize,
    pub reused: usize,
    pub removed: usize,
    pub failed: usize,
}

impl Index {
    /// Loads the index; a missing file is an empty index.
    pub fn load(path: &Path) -> Result<Self, LibraryError> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|source| LibraryError::CorruptIndex {
                path: path.to_path_buf(),
                source,
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(LibraryError::io(path, e)),
        }
    }

    /// Saves atomically (write to a temp file, then rename).
    pub fn save(&self, path: &Path) -> Result<(), LibraryError> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| LibraryError::io(dir, e))?;
        }
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other);
        let text = text.map_err(|e| LibraryError::io(path, e))?;
        fs::write(&tmp, text).map_err(|e| LibraryError::io(&tmp, e))?;
        fs::rename(&tmp, path).map_err(|e| LibraryError::io(path, e))
    }

    /// Re-scans the folders, hashing only new or changed files. Files that
    /// can't be read are skipped and counted in `failed`.
    pub fn refresh(
        &mut self,
        folders: &ModelFolders,
        on_progress: &mut dyn FnMut(HashProgress<'_>),
    ) -> RefreshStats {
        let found = scan(folders);
        let mut old: HashMap<PathBuf, IndexEntry> = self
            .entries
            .drain(..)
            .map(|e| (e.path.clone(), e))
            .collect();
        let mut stats = RefreshStats {
            files: found.len(),
            ..RefreshStats::default()
        };
        let (reuse, rehash): (Vec<FoundFile>, Vec<FoundFile>) = found.into_iter().partition(|f| {
            old.get(&f.path)
                .is_some_and(|e| e.size == f.size && e.modified == f.modified)
        });
        for f in reuse {
            if let Some(mut e) = old.remove(&f.path) {
                e.kind = f.kind;
                self.entries.push(e);
                stats.reused += 1;
            }
        }
        let total = rehash.len();
        for (i, f) in rehash.into_iter().enumerate() {
            old.remove(&f.path);
            on_progress(HashProgress {
                current: i + 1,
                total,
                path: &f.path,
                size: f.size,
            });
            match sha256_file(&f.path) {
                Ok(sha256) => {
                    let FoundFile {
                        path,
                        kind,
                        size,
                        modified,
                    } = f;
                    self.entries.push(IndexEntry {
                        path,
                        kind,
                        size,
                        modified,
                        sha256,
                    });
                    stats.hashed += 1;
                }
                Err(e) => {
                    tracing::warn!("cannot hash {}: {e}", f.path.display());
                    stats.failed += 1;
                }
            }
        }
        stats.removed = old.len();
        self.version = INDEX_VERSION;
        self.entries.sort_by(|a, b| a.path.cmp(&b.path));
        stats
    }

    /// Adds or replaces a file whose hash is already known (a verified
    /// download), so it isn't hashed again.
    pub fn record(
        &mut self,
        path: &Path,
        kind: ResourceKind,
        sha256: Sha256,
    ) -> Result<(), LibraryError> {
        let meta = fs::metadata(path).map_err(|e| LibraryError::io(path, e))?;
        self.entries.retain(|e| e.path != path);
        self.entries.push(IndexEntry {
            path: path.to_path_buf(),
            kind,
            size: meta.len(),
            modified: modified_secs(&meta),
            sha256,
        });
        self.entries.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(())
    }

    /// All entries, sorted by path.
    #[must_use]
    pub fn entries(&self) -> &[IndexEntry] {
        &self.entries
    }

    /// The file with this hash.
    #[must_use]
    pub fn find_by_sha256(&self, sha256: &Sha256) -> Option<&IndexEntry> {
        self.entries.iter().find(|e| &e.sha256 == sha256)
    }

    /// A file of `kind` whose name matches, ignoring case and extension.
    #[must_use]
    pub fn find_by_name(&self, kind: ResourceKind, name: &str) -> Option<&IndexEntry> {
        let wanted = model_file_stem(name).to_ascii_lowercase();
        self.entries
            .iter()
            .find(|e| e.kind == kind && e.stem().to_ascii_lowercase() == wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folders(root: &Path) -> ModelFolders {
        ModelFolders {
            checkpoint: vec![root.join("checkpoints")],
            lora: vec![root.join("loras")],
            ..ModelFolders::default()
        }
    }

    fn write(path: &Path, content: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    #[test]
    fn refresh_hashes_new_files_and_reuses_unchanged_ones() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(&root.join("checkpoints/base.safetensors"), b"checkpoint");
        write(&root.join("loras/sub/style.safetensors"), b"lora");
        write(&root.join("loras/readme.txt"), b"not a model");
        write(&root.join("loras/.hidden.safetensors"), b"hidden");

        let mut index = Index::default();
        let mut calls = 0;
        let stats = index.refresh(&folders(root), &mut |_| calls += 1);
        assert_eq!((stats.files, stats.hashed, stats.reused), (2, 2, 0));
        assert_eq!(calls, 2);

        let path = root.join("index.json");
        index.save(&path).unwrap();
        let mut index = Index::load(&path).unwrap();
        let stats = index.refresh(&folders(root), &mut |_| {});
        assert_eq!((stats.hashed, stats.reused), (0, 2));

        fs::remove_file(root.join("checkpoints/base.safetensors")).unwrap();
        let stats = index.refresh(&folders(root), &mut |_| {});
        assert_eq!((stats.files, stats.removed), (1, 1));
        let lora = index
            .find_by_name(ResourceKind::Lora, "Style.safetensors")
            .unwrap();
        assert_eq!(index.find_by_sha256(&lora.sha256), Some(lora));
    }

    #[test]
    fn missing_index_is_empty_and_corrupt_index_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.json");
        assert!(Index::load(&path).unwrap().entries().is_empty());
        fs::write(&path, "{").unwrap();
        assert!(matches!(
            Index::load(&path),
            Err(LibraryError::CorruptIndex { .. })
        ));
    }

    #[test]
    fn recorded_file_is_not_hashed_again() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = root.join("loras/new.safetensors");
        write(&path, b"lora");
        let sha = crate::sha256_file(&path).unwrap();

        let mut index = Index::default();
        index
            .record(&path, ResourceKind::Lora, sha.clone())
            .unwrap();
        let stats = index.refresh(&folders(root), &mut |_| panic!("re-hashed"));

        assert_eq!((stats.hashed, stats.reused), (0, 1));
        assert_eq!(index.find_by_sha256(&sha).unwrap().path, path);
    }
}
