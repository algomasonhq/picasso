//! The `.part` file: where an unfinished download lives.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use sha2::Digest;

/// Suffix of unfinished downloads (git-ignored, skipped by the library scanner).
pub const PART_SUFFIX: &str = ".part";

/// `<dest>.part`.
#[must_use]
pub fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_owned();
    name.push(PART_SUFFIX);
    PathBuf::from(name)
}

/// Feeds the bytes already on disk into `hasher`, returning how many there were.
/// A missing file is zero bytes.
pub fn hash_existing(path: &Path, hasher: &mut sha2::Sha256) -> io::Result<u64> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut total = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(total);
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_path_appends_suffix() {
        assert_eq!(
            part_path(Path::new("/m/a.safetensors")),
            Path::new("/m/a.safetensors.part")
        );
    }
}
