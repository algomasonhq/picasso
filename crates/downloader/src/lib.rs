//! Resumable, hash-verified downloads of large model files.
//!
//! Data goes to `<dest>.part`, fetched in pieces over several connections
//! when the server serves byte ranges (one stream otherwise), resumes where
//! it stopped, is checked against the expected SHA256, then renamed into place.

mod chunks;
mod download;
mod error;
mod fetch;
mod job;
mod part;
mod segmented;

pub use chunks::saved_bytes;
pub use download::Downloader;
pub use error::DownloadError;
pub use job::{Job, Progress};
pub use part::{PART_SUFFIX, part_path};
