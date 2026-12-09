//! The only place that touches sd.cpp directly. Everything here is a thin,
//! RAII-safe layer over the C API; policy lives outside.

#![allow(unsafe_code)]

mod context;
mod devices;
mod dgl;
mod log;
mod options;
mod progress;
mod status;
mod upscaler;

pub use context::{CancelHandle, Context};
pub use devices::{GpuInfo, gpus};
pub use dgl::{Dgl, DglCancel, DglInput};
pub use log::route_logs_to_tracing;
pub use options::Options;
pub use progress::Progress;
pub use upscaler::Upscaler;
