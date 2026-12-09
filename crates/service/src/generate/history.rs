//! Images in the output folder, newest first. Folders are dated
//! (`YYYY-MM-DD`) and files start with the time, so names sort by age.

use std::fs;
use std::path::{Path, PathBuf};

use picasso_domain::Recipe;

use super::png;

/// One rendered image.
#[derive(Clone, Debug)]
pub struct HistoryItem {
    /// `YYYY-MM-DD/HHMMSS-seed`: the path inside the output folder, without `.png`.
    pub id: String,
    pub path: PathBuf,
    /// The recipe stored in the image; `None` if unreadable.
    pub recipe: Option<Recipe>,
}

/// The `limit` newest images in `dir`.
pub fn recent(dir: &Path, limit: usize) -> Vec<HistoryItem> {
    let mut items = Vec::new();
    for day in sorted_desc(dir, |p| p.is_dir() && is_date(p)) {
        for path in sorted_desc(&day, |p| p.extension().is_some_and(|e| e == "png")) {
            if items.len() == limit {
                return items;
            }
            items.push(item(dir, path));
        }
    }
    items
}

/// The image an id or a path names.
pub fn locate(dir: &Path, id_or_path: &str) -> PathBuf {
    let given = Path::new(id_or_path);
    if given.is_file() {
        return given.to_path_buf();
    }
    let path = dir.join(id_or_path);
    if path.extension().is_some_and(|e| e == "png") {
        path
    } else {
        path.with_extension("png")
    }
}

fn item(dir: &Path, path: PathBuf) -> HistoryItem {
    let id = path
        .strip_prefix(dir)
        .unwrap_or(&path)
        .with_extension("")
        .to_string_lossy()
        .into_owned();
    let recipe = image_recipe(&path);
    HistoryItem { id, path, recipe }
}

/// The recipe Picasso saved in an image, if it is there and readable.
#[must_use]
pub fn image_recipe(path: &Path) -> Option<Recipe> {
    png::read(path)
        .ok()
        .and_then(|t| t.recipe)
        .and_then(|toml| Recipe::from_toml(&toml).ok())
}

fn sorted_desc(dir: &Path, keep: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| keep(p))
        .collect();
    paths.sort_unstable_by(|a, b| b.cmp(a));
    paths
}

/// `YYYY-MM-DD`.
fn is_date(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        n.len() == 10
            && n.char_indices().all(|(i, c)| {
                if i == 4 || i == 7 {
                    c == '-'
                } else {
                    c.is_ascii_digit()
                }
            })
    })
}

#[cfg(test)]
mod tests {
    use super::{locate, recent};

    #[test]
    fn lists_newest_first_and_locates_ids() {
        let dir = tempfile::tempdir().unwrap();
        for (day, file) in [
            ("2026-12-06", "235959-1.png"),
            ("2026-12-07", "080000-2.png"),
            ("2026-12-07", "090000-3.png"),
            ("notes", "x.png"),
        ] {
            std::fs::create_dir_all(dir.path().join(day)).unwrap();
            std::fs::write(dir.path().join(day).join(file), b"").unwrap();
        }
        let ids: Vec<_> = recent(dir.path(), 10).into_iter().map(|i| i.id).collect();
        assert_eq!(
            ids,
            [
                "2026-12-07/090000-3",
                "2026-12-07/080000-2",
                "2026-12-06/235959-1"
            ]
        );
        assert_eq!(recent(dir.path(), 1).len(), 1);
        let path = dir.path().join("2026-12-07/080000-2.png");
        assert_eq!(locate(dir.path(), "2026-12-07/080000-2"), path);
        assert_eq!(locate(dir.path(), path.to_str().unwrap()), path);
    }
}
