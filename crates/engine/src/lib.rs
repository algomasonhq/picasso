//! Safe wrapper over stable-diffusion.cpp: Recipe to image on the GPU.
//!
//! All `unsafe` code lives in `ffi`; the rest is plain Rust.

mod audio;
mod backend;
mod catalog;
mod engine;
mod error;
mod ffi;
mod from_recipe;
mod image;
mod probe;
mod request;
mod setup;

pub use audio::Audio;
pub use backend::{BACKEND, DRIVER_HINT};
pub use catalog::{Builtin, Param, builtin, builtins};
pub use engine::{Canceller, Clip, Engine, Generated};
pub use error::{EngineError, Status};
pub use ffi::{Dgl, DglCancel, DglInput, GpuInfo, Progress, gpus};
pub use from_recipe::image_request;
pub use image::Image;
pub use probe::architecture;
pub use request::{ControlHint, HiresPass, ImageRequest, InitImage, Lora};
pub use setup::{Checkpoint, Embedding, KEEP_FREE_GIB, ModelSetup, keep_free, set_keep_free};
