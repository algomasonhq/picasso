//! Resumable, hash-verified downloads of large model files.
//!
//! Data goes to `<dest>.part`, resumes with HTTP `Range`, is checked against
//! the expected SHA256, then renamed into place.

mod download;
mod error;
mod fetch;
mod job;
mod part;

pub use download::Downloader;
pub use error::DownloadError;
pub use job::{Job, Progress};
pub use part::{PART_SUFFIX, part_path};
