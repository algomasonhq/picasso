//! Recipe → PNG on the GPU.

pub mod control_map;
mod crop;
pub(crate) mod gif;
mod gpu;
pub mod h264;
mod history;
mod inputs;
pub(crate) mod mp4;
mod output;
pub(crate) mod painted;
pub mod playback;
pub mod png;
pub mod preview;
pub mod sound;
pub mod source;
mod teardown;
mod worker;

pub use gpu::{Gpu, uses as device_uses};
pub use history::{HistoryItem, image_recipe, locate, recent};
pub use inputs::{Inputs, inputs, missing};
pub use output::create;
pub use teardown::release_gpus;
pub(crate) use teardown::track;
pub use worker::GpuPool;

use std::path::PathBuf;

/// Progress while an image renders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerateProgress {
    /// e.g. `loading`, `sampling`, `decoding`.
    pub stage: String,
    pub completed: i64,
    /// 0 when unknown.
    pub total: i64,
    /// While sampling: a rough look at the picture so far.
    pub preview: Option<std::sync::Arc<picasso_engine::Image>>,
}

impl GenerateProgress {
    /// A stage with no count yet.
    #[must_use]
    pub fn stage(name: &str) -> Self {
        Self {
            stage: name.to_owned(),
            completed: 0,
            total: 0,
            preview: None,
        }
    }
}

impl From<picasso_engine::Progress> for GenerateProgress {
    fn from(p: picasso_engine::Progress) -> Self {
        Self {
            stage: p.stage,
            completed: p.completed,
            total: p.total,
            preview: p.preview,
        }
    }
}

/// A finished image.
#[derive(Clone, Debug)]
pub struct GenerateReport {
    /// The picture (a clip's first frame), with the recipe inside.
    pub path: PathBuf,
    /// Video models: the clip, next to the picture.
    pub video: Option<PathBuf>,
    pub seed: u64,
    /// Whether model weights were read from disk (false = the model was already warm).
    pub loaded_weights: bool,
    /// Anything the engine approximated, and the seed found for a batch image.
    pub notes: Vec<String>,
    /// The recipe as rendered (a batch image's own seed settled).
    pub recipe: picasso_domain::Recipe,
    /// LoRAs left out because they fit nothing in the model.
    pub left_out: Vec<picasso_domain::ModelRef>,
}
