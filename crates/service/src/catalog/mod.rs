//! The model catalog: local files enriched with Civitai info and previews.

mod cache;
mod find;
mod models;
mod sync;

pub use cache::InfoCache;
pub use find::{FindError, find};
pub use models::{ModelFilter, ModelInfo, list};
pub use sync::sync;
