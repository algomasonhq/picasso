//! Free disk space, checked before a download run starts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use picasso_downloader::part_path;

use super::PlannedFile;

/// Room left beyond the files themselves, so the disk never fills completely.
const MARGIN: u64 = 1 << 30;

/// A folder without room for what's planned into it.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "not enough disk space in {}: the downloads need {} more, {} free",
    folder.display(),
    gb(*needed),
    gb(*available)
)]
pub struct NoSpace {
    pub folder: PathBuf,
    pub needed: u64,
    pub available: u64,
}

/// Fails when a disk can't hold what's planned onto it (bytes already in
/// `.part` files don't count again). Disks that can't be asked pass.
pub fn check(files: &[PlannedFile]) -> Result<(), NoSpace> {
    let mut per_disk: HashMap<u64, (PathBuf, u64, u64)> = HashMap::new();
    for file in files {
        let Some(size) = file.size_bytes else {
            continue;
        };
        let Some(folder) = file.job.dest.parent() else {
            continue;
        };
        let Some((disk, available)) = free_space(folder) else {
            continue;
        };
        let started = std::fs::metadata(part_path(&file.job.dest)).map_or(0, |m| m.len());
        let entry = per_disk
            .entry(disk)
            .or_insert_with(|| (folder.to_path_buf(), 0, available));
        entry.1 += size.saturating_sub(started);
    }
    for (folder, needed, available) in per_disk.into_values() {
        if needed.saturating_add(MARGIN) > available {
            return Err(NoSpace {
                folder,
                needed,
                available,
            });
        }
    }
    Ok(())
}

/// The disk a folder is on (its id) and the bytes free there. A folder not
/// made yet is on its nearest existing parent's disk.
#[cfg(unix)]
fn free_space(folder: &Path) -> Option<(u64, u64)> {
    let existing = folder.ancestors().find(|p| p.exists())?;
    let stats = rustix::fs::statvfs(existing).ok()?;
    Some((stats.f_fsid, stats.f_bavail.saturating_mul(stats.f_frsize)))
}

#[cfg(windows)]
#[allow(unsafe_code)] // two plain Win32 calls on buffers sized here
fn free_space(folder: &Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{GetDiskFreeSpaceExW, GetVolumePathNameW};
    let existing = folder.ancestors().find(|p| p.exists())?;
    let path: Vec<u16> = existing.as_os_str().encode_wide().chain([0]).collect();
    let mut volume = [0u16; 1024];
    // SAFETY: `path` ends in NUL; `volume` is as long as the length passed.
    let found = unsafe { GetVolumePathNameW(path.as_ptr(), volume.as_mut_ptr(), 1024) };
    let mut free = 0u64;
    // SAFETY: `volume` was NUL-terminated by the call above; null totals are allowed.
    let read = found != 0
        && unsafe {
            GetDiskFreeSpaceExW(
                volume.as_ptr(),
                &raw mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        } != 0;
    // The disk's id: a hash of its mount point ("C:\\", or a folder it is mounted on).
    let id = volume
        .iter()
        .take_while(|&&c| c != 0)
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, &c| {
            (h ^ u64::from(c)).wrapping_mul(0x100_0000_01b3)
        });
    read.then_some((id, free))
}

#[cfg(not(any(unix, windows)))]
fn free_space(_: &Path) -> Option<(u64, u64)> {
    None
}

#[allow(clippy::cast_precision_loss)] // display only
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use picasso_domain::{ResourceKind, Sha256};
    use picasso_downloader::Job;

    fn planned(dest: PathBuf, size: u64) -> PlannedFile {
        PlannedFile {
            kind: ResourceKind::Lora,
            name: "x".into(),
            sha256: Sha256::parse(&"a".repeat(64)).unwrap(),
            token_hint: "",
            size_bytes: Some(size),
            job: Job {
                url: String::new(),
                token: None,
                dest,
                sha256: None,
            },
        }
    }

    #[test]
    fn refuses_more_than_the_disk_holds() {
        let dir = tempfile::tempdir().unwrap();
        let small = planned(dir.path().join("new/small.safetensors"), 1);
        assert!(check(std::slice::from_ref(&small)).is_ok());
        let huge = planned(dir.path().join("huge.safetensors"), u64::MAX / 2);
        let err = check(&[small, huge]).unwrap_err();
        assert!(
            err.to_string().starts_with("not enough disk space"),
            "{err}"
        );
    }
}
