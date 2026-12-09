//! What a model file is, without loading its weights.

use std::path::Path;

use crate::ffi::{Context, Options};

/// sd.cpp's name for the architecture of the diffusion model in `path`
/// (e.g. `SDXL`, `Z-Image`, `SD3.x`); `None` when it can't tell.
#[must_use]
pub fn architecture(path: &Path) -> Option<String> {
    let mut options = Options::context();
    options.set_path("model_path", path).ok()?;
    Context::new(&options).ok()?.architecture()
}
