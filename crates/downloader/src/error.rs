//! Download failures.

use std::path::PathBuf;

use picasso_domain::Sha256;

/// Why a download stopped. A partial file is kept (and resumed next time)
/// except after a hash mismatch.
#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    /// Network failure; the part file is kept for resuming.
    #[error("network error: {0}")]
    Http(#[from] reqwest::Error),
    /// The server refused. 401/403 usually mean a token is needed.
    #[error("{host} answered HTTP {status}")]
    Status {
        /// HTTP status code.
        status: u16,
        /// Host that answered (no path: signed URLs carry secrets).
        host: String,
    },
    /// Redirect loop or a redirect without a usable `Location`.
    #[error("bad redirect from {host}")]
    Redirect {
        /// Host that sent it.
        host: String,
    },
    /// A piece's request was refused mid-download: the signed link expired.
    /// Retrying follows the original link again for a fresh one.
    #[error("the download link from {host} expired")]
    Expired {
        /// Host that refused.
        host: String,
    },
    /// A piece ended before all its bytes arrived.
    #[error("connection to {host} ended early")]
    Short {
        /// Host that sent too little.
        host: String,
    },
    /// Writing or reading the local file failed.
    #[error("{}: {source}", path.display())]
    Io {
        /// File involved.
        path: PathBuf,
        /// Cause.
        source: std::io::Error,
    },
    /// Downloaded bytes don't match the expected hash; the part file was deleted.
    #[error("downloaded file is corrupt (SHA256 {actual}, expected {expected}); deleted it")]
    HashMismatch {
        /// Hash we were promised.
        expected: Sha256,
        /// Hash we got.
        actual: Sha256,
    },
}

impl DownloadError {
    pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> Self {
        let path = path.into();
        move |source| Self::Io { path, source }
    }

    /// True for failures that may pass on their own: a dropped or timed-out
    /// connection, a busy server (408, 429, 5xx).
    #[must_use]
    pub fn is_transient(&self) -> bool {
        match self {
            Self::Http(e) => !e.is_builder() && !e.is_redirect(),
            Self::Status { status, .. } => matches!(status, 408 | 429 | 500..=599),
            Self::Expired { .. } | Self::Short { .. } => true,
            _ => false,
        }
    }

    /// True when the server wants credentials.
    #[must_use]
    pub fn needs_token(&self) -> bool {
        matches!(
            self,
            Self::Status {
                status: 401 | 403,
                ..
            }
        )
    }
}
