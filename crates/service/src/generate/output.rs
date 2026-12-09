//! Where a new image goes: `<dir>/<date>/<time>-<seed>.png` in local time.

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use jiff::ZonedDateTime;

/// Creates a new, empty image file for `seed`. Never overwrites: a name
/// already taken (same second, same seed) gets `-2`, `-3`, … appended.
pub fn create(dir: &Path, seed: u64) -> std::io::Result<(PathBuf, File)> {
    let now = ZonedDateTime::now();
    let day = dir.join(now.strftime("%Y-%m-%d").to_string());
    std::fs::create_dir_all(&day)?;
    let stem = format!("{}-{seed}", now.strftime("%H%M%S"));
    for n in 1u32.. {
        let name = if n == 1 {
            format!("{stem}.png")
        } else {
            format!("{stem}-{n}.png")
        };
        let path = day.join(name);
        match File::create_new(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!("u32 names exhausted")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dated_and_never_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let (a, _) = create(dir.path(), 7).unwrap();
        let (b, _) = create(dir.path(), 7).unwrap();
        assert_ne!(a, b);
        let day = a
            .parent()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(day.len(), 10, "{day}");
        assert!(a.file_name().unwrap().to_string_lossy().ends_with("-7.png"));
    }
}
