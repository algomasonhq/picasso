//! What to download and how far it got.

use std::path::PathBuf;

use picasso_domain::Sha256;

/// One file to fetch.
#[derive(Clone)]
pub struct Job {
    /// Where to start; redirects are followed.
    pub url: String,
    /// Bearer token, sent only to the host of `url` (never to redirect targets).
    pub token: Option<String>,
    /// Final path. The data goes to `<dest>.part` until it is verified.
    pub dest: PathBuf,
    /// Expected hash; a mismatch deletes the part file.
    pub sha256: Option<Sha256>,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("url", &self.url)
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .field("dest", &self.dest)
            .field("sha256", &self.sha256)
            .finish()
    }
}

/// Bytes on disk so far, and the total once the server has told us.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// Bytes written, including any resumed part.
    pub done: u64,
    /// Full size, if known.
    pub total: Option<u64>,
}
