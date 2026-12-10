//! Which pieces of a part file are on disk, so a download fetched in
//! parallel pieces resumes where it stopped. Kept beside the part file as
//! `<dest>.part.chunks`: the sizes on the first line, then one `0`/`1` per piece.

use std::io;
use std::path::{Path, PathBuf};

/// The pieces of one file and which of them are written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunks {
    total: u64,
    size: u64,
    done: Vec<bool>,
}

impl Chunks {
    /// Nothing downloaded yet: `total` bytes in pieces of `size`.
    pub fn new(total: u64, size: u64) -> Self {
        let count = usize::try_from(total.div_ceil(size)).expect("piece count fits in memory");
        Self {
            total,
            size,
            done: vec![false; count],
        }
    }

    /// An older part file written front to back: its whole pieces count as done.
    pub fn from_prefix(total: u64, size: u64, prefix: u64) -> Self {
        let mut chunks = Self::new(total, size);
        for (i, done) in chunks.done.iter_mut().enumerate() {
            *done = (i as u64 + 1) * size <= prefix.min(total) || prefix >= total;
        }
        chunks
    }

    /// The saved state, if there is one for this file at this size.
    pub fn load(path: &Path, total: u64, size: u64) -> Option<Self> {
        let saved = Self::parse(&std::fs::read_to_string(path).ok()?)?;
        (saved.total == total && saved.size == size).then_some(saved)
    }

    fn parse(text: &str) -> Option<Self> {
        let (head, bits) = text.split_once('\n')?;
        let (total, size) = head.split_once(' ')?;
        let (total, size) = (total.parse().ok()?, size.parse().ok()?);
        let done: Vec<bool> = bits.trim().chars().map(|c| c == '1').collect();
        (size > 0 && done.len() == Self::new(total, size).done.len()).then_some(Self {
            total,
            size,
            done,
        })
    }

    /// Writes the state (through a temporary file, so a crash never leaves half of it).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let bits: String = self
            .done
            .iter()
            .map(|&d| if d { '1' } else { '0' })
            .collect();
        let tmp = with_suffix(path, ".tmp");
        std::fs::write(&tmp, format!("{} {}\n{bits}\n", self.total, self.size))?;
        std::fs::rename(tmp, path)
    }

    /// Pieces still to fetch, in file order.
    pub fn pending(&self) -> Vec<usize> {
        (0..self.done.len()).filter(|&i| !self.done[i]).collect()
    }

    /// First and last byte of piece `i`.
    pub fn bounds(&self, i: usize) -> (u64, u64) {
        let start = i as u64 * self.size;
        (start, (start + self.size).min(self.total) - 1)
    }

    pub fn mark(&mut self, i: usize) {
        self.done[i] = true;
    }

    /// Bytes in the pieces already written.
    pub fn done_bytes(&self) -> u64 {
        (0..self.done.len())
            .filter(|&i| self.done[i])
            .map(|i| {
                let (start, end) = self.bounds(i);
                end - start + 1
            })
            .sum()
    }
}

/// `<part>.chunks`, where a part file's piece state lives.
pub fn state_path(part: &Path) -> PathBuf {
    with_suffix(part, ".chunks")
}

/// How many bytes of the download at `part` are already on disk.
pub fn saved_bytes(part: &Path) -> u64 {
    let state = std::fs::read_to_string(state_path(part)).ok();
    match state.as_deref().and_then(Chunks::parse) {
        Some(chunks) => chunks.done_bytes(),
        None => std::fs::metadata(part).map_or(0, |m| m.len()),
    }
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cover_the_file_and_the_last_is_short() {
        let chunks = Chunks::new(25, 10);
        assert_eq!(chunks.pending(), [0, 1, 2]);
        assert_eq!(chunks.bounds(0), (0, 9));
        assert_eq!(chunks.bounds(2), (20, 24));
    }

    #[test]
    fn a_front_to_back_part_counts_its_whole_pieces() {
        let chunks = Chunks::from_prefix(25, 10, 14);
        assert_eq!(chunks.pending(), [1, 2]);
        assert_eq!(chunks.done_bytes(), 10);
        assert!(Chunks::from_prefix(25, 10, 25).pending().is_empty());
    }

    #[test]
    fn state_round_trips_and_ignores_other_sizes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.part.chunks");
        let mut chunks = Chunks::new(25, 10);
        chunks.mark(2);
        chunks.save(&path).unwrap();
        assert_eq!(Chunks::load(&path, 25, 10), Some(chunks));
        assert_eq!(Chunks::load(&path, 26, 10), None);
        assert_eq!(saved_bytes(&dir.path().join("a.part")), 5);
    }
}
