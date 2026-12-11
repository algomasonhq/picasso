//! Single entry point for all front ends: import, resolve, download, generate, history.

mod browse;
mod catalog;
mod downloads;
mod edit;
mod error;
mod generate;
pub mod nodes;
mod original;
mod render;
mod report;
mod restore;
mod scripted;
mod service;
mod settings;
mod upscale;

pub use browse::{
    Fit, Found, FoundFile, FoundModel, FoundVersion, License, ModelQuery, ModelSource, SearchSort,
    Wanted, search_words,
};
pub use catalog::{FindError, ModelFilter, ModelInfo};
pub use downloads::{DownloadEvent, DownloadReport, FileOutcome, Outcome};
pub use edit::{Changed, RecipeChanges, SeedChoice};
pub use error::ServiceError;
pub use generate::h264::CREDIT as H264_CREDIT;
pub use generate::playback::Playback;
pub use generate::sound::{ffmpeg, write_wav};
pub use generate::{
    GenerateProgress, GenerateReport, Gpu, HistoryItem, device_uses, image_recipe, release_gpus,
};
pub use picasso_domain as domain;
pub use picasso_engine::{Audio, KEEP_FREE_GIB};
pub use picasso_engine::{BACKEND, Builtin, GpuInfo, Image, Param, builtins, gpus};
pub use picasso_library::{Availability, ModelFolders, RefreshStats};
pub use render::video_path;
pub use report::{ImportReport, ResourceStatus};
pub use service::{OnScan, ScanProgress, Service};
pub use settings::Settings;
pub use upscale::{Upscale, UpscaleMethod, UpscaleReport};
