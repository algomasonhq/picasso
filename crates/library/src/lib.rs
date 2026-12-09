//! Local model folders: scanning, hashing, index and have/missing resolution.

mod error;
mod folders;
mod hasher;
mod index;
mod resolver;
mod safetensors;
mod scanner;

pub use error::LibraryError;
pub use folders::{ModelFolders, subfolder};
pub use hasher::sha256_file;
pub use index::{HashProgress, Index, IndexEntry, RefreshStats};
pub use resolver::{Availability, Resolution, resolve, resolve_extra};
pub use safetensors::tensor_names;
pub use scanner::{FoundFile, scan};
