//! Changing the config file in place, keeping the user's comments and layout.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

use anyhow::Context;
use toml_edit::{DocumentMut, Item, value};

/// Sets `[models] dir`.
pub fn set_models_dir(config_file: &Path, dir: &Path) -> anyhow::Result<()> {
    set(config_file, &[("models", "dir", path_value(dir)?)])
}

/// Sets each `[table] key = value`.
pub fn set(config_file: &Path, values: &[(&str, &str, Item)]) -> anyhow::Result<()> {
    edit(config_file, |doc| {
        for (table, key, item) in values {
            doc[table][key] = item.clone();
        }
    })
}

/// A path as a config value.
pub fn path_value(path: &Path) -> anyhow::Result<Item> {
    let text = path
        .to_str()
        .with_context(|| format!("{} must be valid UTF-8", path.display()))?;
    Ok(value(text))
}

fn edit(path: &Path, change: impl FnOnce(&mut DocumentMut)) -> anyhow::Result<()> {
    let text =
        fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut doc: DocumentMut = text
        .parse()
        .with_context(|| format!("invalid config {}", path.display()))?;
    change(&mut doc);
    let tmp = path.with_extension("toml.tmp");
    let _ = fs::remove_file(&tmp);
    write_private(&tmp, &doc.to_string())
        .and_then(|()| fs::rename(&tmp, path))
        .with_context(|| format!("cannot write {}", path.display()))
}

/// Creates a file only the owner can read (it can hold tokens).
pub fn write_private(path: &Path, text: &str) -> io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)?.write_all(text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_comments_and_other_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let before = "# mine\n[models]\ndir = \"~/old\" # was here\nlora = [\"~/x\"]\n\n[tokens]\ncivitai = \"\"\n";
        fs::write(&path, before).unwrap();

        set_models_dir(&path, Path::new("/new/models")).unwrap();

        let after = fs::read_to_string(&path).unwrap();
        assert!(
            after.starts_with("# mine\n[models]\ndir = \"/new/models\""),
            "{after}"
        );
        assert!(
            after.contains("lora = [\"~/x\"]") && after.contains("[tokens]"),
            "{after}"
        );
    }
}
