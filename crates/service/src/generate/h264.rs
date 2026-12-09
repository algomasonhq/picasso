//! Cisco's OpenH264, fetched the first time a clip is saved.
//!
//! Cisco pays the H.264 patent royalties only for its own build, and only when
//! it is downloaded straight to the user's machine, never bundled. So Picasso
//! fetches it from Cisco, checks it and loads it at run time, and only while
//! the "Save videos as MP4" setting is on. Without it clips are saved as GIF.

use std::path::{Path, PathBuf};

use openh264::OpenH264API;
use picasso_domain::Sha256;
use picasso_downloader::{Downloader, Job};

/// Cisco's required credit, shown beside the setting.
pub const CREDIT: &str = "OpenH264 Video Codec provided by Cisco Systems, Inc.";

/// Cisco's builds: OS, architecture, file, SHA-256 of the `.bz2` Cisco serves.
/// Each unpacked file is also on the `openh264` crate's list of known builds.
const BUILDS: [(&str, &str, &str, &str); 4] = [
    (
        "linux",
        "x86_64",
        "libopenh264-2.7.0-linux64.8.so",
        "44ad0dd2c5af2bac84d26f89f2eb4e268708b8739323d15d33837f7221ce4980",
    ),
    (
        "windows",
        "x86_64",
        "openh264-2.7.0-win64.dll",
        "7073fda55e904ac515f787d9728c4bcf9965ec7c91c9f84eae3f260ef9b9b37c",
    ),
    (
        "macos",
        "aarch64",
        "libopenh264-2.7.0-mac-arm64.dylib",
        "c9f2338359093a3e0628e01717be373c6948994a6070a706d303f052013e2b5f",
    ),
    (
        "macos",
        "x86_64",
        "libopenh264-2.7.0-mac-x64.dylib",
        "ad0da308841f532c14eaf6aee7c2284761862c834561ad2b7af1bfaae13b9130",
    ),
];

/// This machine's build: file name and the hash of its download.
fn build() -> Option<(&'static str, &'static str)> {
    BUILDS
        .iter()
        .find(|b| b.0 == std::env::consts::OS && b.1 == std::env::consts::ARCH)
        .map(|b| (b.2, b.3))
}

/// The codec, from `dir` or freshly downloaded into it. `None`, logged, when
/// Cisco has no build for this machine or it can't be had right now.
pub(crate) async fn load(downloader: &Downloader, dir: &Path) -> Option<OpenH264API> {
    let (file, sha256) = build()?;
    let path = dir.join(file);
    if !path.exists()
        && let Err(e) = fetch(downloader, dir, file, sha256).await
    {
        tracing::warn!("OpenH264 download failed, saving the clip as GIF: {e}");
        return None;
    }
    match OpenH264API::from_blob_path(&path) {
        Ok(api) => Some(api),
        Err(e) => {
            tracing::warn!("{}: {e}; fetching it again next time", path.display());
            let _ = std::fs::remove_file(&path);
            None
        }
    }
}

async fn fetch(
    downloader: &Downloader,
    dir: &Path,
    file: &str,
    sha256: &str,
) -> Result<(), String> {
    let packed = dir.join(format!("{file}.bz2"));
    let job = Job {
        url: format!("https://ciscobinary.openh264.org/{file}.bz2"),
        token: None,
        dest: packed.clone(),
        sha256: Some(Sha256::parse(sha256).map_err(|e| e.to_string())?),
    };
    downloader
        .download(&job, |_| {})
        .await
        .map_err(|e| e.to_string())?;
    let path = dir.join(file);
    tokio::task::spawn_blocking(move || unpack(&packed, &path))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

/// `.bz2` → the library, written whole or not at all.
fn unpack(packed: &Path, path: &Path) -> std::io::Result<()> {
    let mut temporary = PathBuf::from(path);
    temporary.as_mut_os_string().push(".unpacking");
    let mut reader = bzip2::read::BzDecoder::new(std::fs::File::open(packed)?);
    let mut out = std::fs::File::create(&temporary)?;
    std::io::copy(&mut reader, &mut out)?;
    out.sync_all()?;
    std::fs::rename(&temporary, path)?;
    std::fs::remove_file(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_release_platform_has_a_build() {
        for (os, arch) in [
            ("linux", "x86_64"),
            ("windows", "x86_64"),
            ("macos", "aarch64"),
        ] {
            assert!(
                BUILDS.iter().any(|b| b.0 == os && b.1 == arch),
                "{os} {arch}"
            );
        }
        for b in BUILDS {
            assert!(Sha256::parse(b.3).is_ok(), "{}", b.2);
        }
    }

    #[test]
    fn unpacking_replaces_the_download_with_the_library() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let packed = dir.path().join("lib.so.bz2");
        let mut encoder = bzip2::write::BzEncoder::new(
            std::fs::File::create(&packed).unwrap(),
            bzip2::Compression::default(),
        );
        encoder.write_all(b"library bytes").unwrap();
        encoder.finish().unwrap();
        let path = dir.path().join("lib.so");
        unpack(&packed, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"library bytes");
        assert!(!packed.exists());
    }

    /// Fetches Cisco's real build and encodes with it.
    #[tokio::test]
    #[ignore = "downloads from Cisco"]
    async fn cisco_build_downloads_and_loads() {
        let dir = tempfile::tempdir().unwrap();
        let api = load(&Downloader::new().unwrap(), dir.path()).await;
        assert!(api.is_some());
        let again = load(&Downloader::new().unwrap(), dir.path()).await;
        assert!(again.is_some());
    }
}
