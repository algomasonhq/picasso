//! Civitai info and preview images per local file, under
//! `<cache>/models/<sha256>/{info.json, preview-N.jpeg}`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use picasso_civitai::dto::ModelVersion;
use picasso_domain::Sha256;
use serde::{Deserialize, Serialize};

/// Bump when the stored fields change, to refetch everything once.
const CACHE_VERSION: u32 = 2;
/// Names the preview the user chose as the model's picture.
const COVER: &str = "cover";
/// Holds sd.cpp's architecture name for the file; empty when it can't tell.
const ARCHITECTURE: &str = "architecture";
/// Files Civitai didn't know are asked about again after this long.
const RECHECK_UNKNOWN_SECS: u64 = 7 * 24 * 3600;

#[derive(Serialize, Deserialize)]
struct InfoFile {
    version: u32,
    /// When Civitai was asked, seconds since the Unix epoch.
    checked: u64,
    /// `None`: Civitai doesn't know this file.
    civitai: Option<ModelVersion>,
}

/// On-disk cache of model info.
#[derive(Clone, Debug)]
pub struct InfoCache {
    root: PathBuf,
}

impl InfoCache {
    pub fn new(cache_dir: &Path) -> Self {
        Self {
            root: cache_dir.join("models"),
        }
    }

    /// True if we have never asked Civitai, or it didn't know the file a while ago.
    pub fn needs_lookup(&self, sha256: &Sha256) -> bool {
        match self.read(sha256) {
            Some(f) => {
                f.civitai.is_none() && now().saturating_sub(f.checked) > RECHECK_UNKNOWN_SECS
            }
            None => true,
        }
    }

    /// Civitai's info for the file, if known.
    pub fn info(&self, sha256: &Sha256) -> Option<ModelVersion> {
        self.read(sha256)?.civitai
    }

    /// Stores Civitai's answer (`None` = unknown file).
    pub fn store(&self, sha256: &Sha256, civitai: Option<&ModelVersion>) -> io::Result<()> {
        let dir = self.dir(sha256);
        fs::create_dir_all(&dir)?;
        let file = InfoFile {
            version: CACHE_VERSION,
            checked: now(),
            civitai: civitai.cloned(),
        };
        let text = serde_json::to_string_pretty(&file).map_err(io::Error::other)?;
        let tmp = dir.join("info.json.tmp");
        fs::write(&tmp, text)?;
        fs::rename(tmp, dir.join("info.json"))
    }

    /// Where preview `n` goes.
    pub fn preview_path(&self, sha256: &Sha256, n: usize) -> PathBuf {
        self.dir(sha256).join(format!("preview-{n}.jpeg"))
    }

    /// Previews on disk, in order.
    pub fn previews(&self, sha256: &Sha256, max: usize) -> Vec<PathBuf> {
        (0..max)
            .map(|n| self.preview_path(sha256, n))
            .filter(|p| p.exists())
            .collect()
    }

    /// Which of the previews is the model's picture: its place in
    /// [`Self::previews`]. The first unless the user chose another.
    pub fn cover(&self, sha256: &Sha256, previews: &[PathBuf]) -> usize {
        let Ok(chosen) = fs::read_to_string(self.dir(sha256).join(COVER)) else {
            return 0;
        };
        previews
            .iter()
            .position(|p| p.file_name().is_some_and(|n| *n == *chosen.trim()))
            .unwrap_or(0)
    }

    /// Makes `preview` (one of the model's previews) its picture everywhere.
    pub fn set_cover(&self, sha256: &Sha256, preview: &Path) -> io::Result<()> {
        let dir = self.dir(sha256);
        let name = preview
            .file_name()
            .filter(|_| preview.parent() == Some(dir.as_path()))
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::other("not one of the model's previews"))?;
        fs::write(dir.join(COVER), name)
    }

    /// sd.cpp's architecture name for the file, probed once and kept.
    pub fn architecture(&self, sha256: &Sha256, path: &Path) -> Option<String> {
        let file = self.dir(sha256).join(ARCHITECTURE);
        if let Ok(known) = fs::read_to_string(&file) {
            return Some(known).filter(|a| !a.is_empty());
        }
        let probed = picasso_engine::architecture(path);
        let saved = fs::create_dir_all(self.dir(sha256))
            .and_then(|()| fs::write(&file, probed.as_deref().unwrap_or_default()));
        if let Err(e) = saved {
            tracing::warn!("cannot cache the model's architecture: {e}");
        }
        probed
    }

    fn dir(&self, sha256: &Sha256) -> PathBuf {
        self.root.join(sha256.as_str())
    }

    fn read(&self, sha256: &Sha256) -> Option<InfoFile> {
        let text = fs::read_to_string(self.dir(sha256).join("info.json")).ok()?;
        serde_json::from_str::<InfoFile>(&text)
            .ok()
            .filter(|f| f.version == CACHE_VERSION)
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_known_and_unknown_files() {
        let dir = tempfile::tempdir().unwrap();
        let cache = InfoCache::new(dir.path());
        let sha = Sha256::parse(&"a".repeat(64)).unwrap();

        assert!(cache.needs_lookup(&sha));
        cache.store(&sha, None).unwrap();
        assert!(
            !cache.needs_lookup(&sha),
            "unknown files are not re-asked right away"
        );
        assert!(cache.info(&sha).is_none());
    }

    #[test]
    fn a_chosen_cover_is_remembered() {
        let dir = tempfile::tempdir().unwrap();
        let cache = InfoCache::new(dir.path());
        let sha = Sha256::parse(&"b".repeat(64)).unwrap();
        cache.store(&sha, None).unwrap();
        for n in 0..3 {
            fs::write(cache.preview_path(&sha, n), b"jpeg").unwrap();
        }
        let previews = cache.previews(&sha, 4);
        assert_eq!(cache.cover(&sha, &previews), 0, "the first by default");
        cache.set_cover(&sha, &previews[2]).unwrap();
        assert_eq!(cache.cover(&sha, &previews), 2);
        assert!(
            cache
                .set_cover(&sha, Path::new("/elsewhere/x.jpeg"))
                .is_err()
        );
    }
}
