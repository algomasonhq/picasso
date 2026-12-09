//! Library errors.

use std::path::PathBuf;

/// A failure reading or writing library state.
#[derive(Debug, thiserror::Error)]
pub enum LibraryError {
    /// File system error.
    #[error("{path}: {source}")]
    Io {
        /// File involved.
        path: PathBuf,
        /// Cause.
        source: std::io::Error,
    },
    /// The index file is not valid JSON for this version.
    #[error("library index {path} is unreadable ({source}); delete it to rebuild")]
    CorruptIndex {
        /// Index file.
        path: PathBuf,
        /// Cause.
        source: serde_json::Error,
    },
}

impl LibraryError {
    pub(crate) fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}
