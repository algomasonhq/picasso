//! Local file names for downloads. Civitai's file names are often generic
//! (`LoRA.safetensors`); those are replaced by the model's display name. A
//! name that is taken gets a hash suffix.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use picasso_domain::Sha256;

/// File stems that say nothing about the model (compared lowercase, letters and digits only).
const GENERIC_STEMS: &[&str] = &[
    "lora",
    "lycoris",
    "locon",
    "loha",
    "model",
    "models",
    "checkpoint",
    "ckpt",
    "embedding",
    "embeddings",
    "ti",
    "textualinversion",
    "vae",
    "file",
    "output",
    "untitled",
    "final",
    "weights",
    "adapter",
    "pytorchloraweights",
    "diffusionpytorchmodel",
    "pytorchmodel",
];

/// Picks `folder/<name>`, or `folder/<stem>-<hash10>.<ext>` if that is taken
/// by another file or by another download in this batch. `display_name`
/// replaces a generic remote name.
pub fn local_path(
    folder: &Path,
    remote_name: &str,
    display_name: Option<&str>,
    sha256: &Sha256,
    taken: &mut HashSet<PathBuf>,
) -> PathBuf {
    let name = Path::new(remote_name).file_name().map_or_else(
        || format!("{}.safetensors", sha256.auto_v2()),
        |n| n.to_string_lossy().into_owned(),
    );
    let name = match display_name.map(file_safe) {
        Some(display) if is_generic(&name) && !display.is_empty() => {
            let ext = name.rsplit_once('.').map_or("safetensors", |(_, e)| e);
            format!("{display}.{ext}")
        }
        _ => name,
    };
    let plain = folder.join(&name);
    // A leftover `<name>.part` is resumed simply because `<name>` is still free.
    let chosen = if !plain.exists() && !taken.contains(&plain) {
        plain
    } else {
        let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, "safetensors"));
        folder.join(format!("{stem}-{}.{ext}", sha256.auto_v2()))
    };
    taken.insert(chosen.clone());
    chosen
}

/// A stem with no letters or digits beyond a generic word, or too short to mean anything.
fn is_generic(name: &str) -> bool {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let key: String = stem
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase();
    // `Checkpoint_3334536`, `lora 12`: a generic word plus an id says nothing either.
    let word = key.trim_end_matches(|c: char| c.is_ascii_digit());
    key.len() < 3
        || word.is_empty()
        || GENERIC_STEMS.contains(&key.as_str())
        || GENERIC_STEMS.contains(&word)
}

/// `Soft style v1.0` → `Soft_style_v1.0`: letters, digits, `.`, `-`, `_`;
/// other runs become one `_`; at most 80 characters.
fn file_safe(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_alphanumeric() || matches!(c, '.' | '-' | '_') {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches(['_', '.', '-']).chars().take(80).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(c: char) -> Sha256 {
        Sha256::parse(&c.to_string().repeat(64)).unwrap()
    }

    #[test]
    fn keeps_free_names_and_suffixes_taken_ones() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path();
        std::fs::write(folder.join("Taken.safetensors"), b"x").unwrap();
        let mut taken = HashSet::new();

        let a = local_path(folder, "Detail.safetensors", None, &sha('a'), &mut taken);
        let b = local_path(folder, "Detail.safetensors", None, &sha('b'), &mut taken);
        let c = local_path(folder, "Taken.safetensors", None, &sha('c'), &mut taken);

        assert_eq!(a, folder.join("Detail.safetensors"));
        assert_eq!(b, folder.join("Detail-bbbbbbbbbb.safetensors"));
        assert_eq!(c, folder.join("Taken-cccccccccc.safetensors"));
    }

    #[test]
    fn names_generic_files_after_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let mut taken = HashSet::new();
        let mut name = |remote: &str, display: &str, c: char| {
            local_path(dir.path(), remote, Some(display), &sha(c), &mut taken)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        };
        assert_eq!(
            name("LoRA.safetensors", "Soft style v1.0", 'a'),
            "Soft_style_v1.0.safetensors"
        );
        assert_eq!(
            name("lora.safetensors", "Sample Style / Illustrious v4", 'b'),
            "Sample_Style_Illustrious_v4.safetensors"
        );
        assert_eq!(name("000123.pt", "Neg hands", 'c'), "Neg_hands.pt");
        assert_eq!(
            name("Checkpoint_200001.safetensors", "Sample-Anime v3.0", 'f'),
            "Sample-Anime_v3.0.safetensors"
        );
        assert_eq!(
            name("sampleCheckpoint_v170.safetensors", "Sample v17", 'd'),
            "sampleCheckpoint_v170.safetensors"
        );
        assert_eq!(
            name("LoRA.safetensors", "Soft style v1.0", 'e'),
            "Soft_style_v1.0-eeeeeeeeee.safetensors"
        );
    }

    #[test]
    fn strips_directories_from_remote_names() {
        let dir = tempfile::tempdir().unwrap();
        let p = local_path(
            dir.path(),
            "../../evil.safetensors",
            None,
            &sha('d'),
            &mut HashSet::new(),
        );
        assert_eq!(p, dir.path().join("evil.safetensors"));
    }
}
