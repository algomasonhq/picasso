//! A loaded image upscaler model (`sd_upscaler_t`), e.g. Real-ESRGAN.

use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;

use picasso_sdcpp_sys as sys;

use super::context::OwnedResult;
use super::options::Options;
use super::progress::{Progress, Sink, trampoline};
use super::status::check;
use crate::error::EngineError;
use crate::image::Image;

/// An upscaler model kept in memory between images.
#[derive(Debug)]
pub struct Upscaler(NonNull<sys::sd_upscaler_t>);

// SAFETY: used from one thread at a time (`&mut self` for every call).
unsafe impl Send for Upscaler {}

impl Upscaler {
    /// Loads the model file.
    pub fn load(model: &Path) -> Result<Self, EngineError> {
        let mut options = Options::upscaler();
        options.set_path("model_path", model)?;
        let mut raw: *mut sys::sd_upscaler_t = std::ptr::null_mut();
        // SAFETY: valid options; `raw` receives an owned upscaler on success.
        let code = unsafe { sys::sd_upscaler_create(options.as_ptr(), &raw mut raw) };
        check(code, || format!("loading upscaler {}", model.display()))?;
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| EngineError::BadResult("no upscaler".into()))
    }

    /// Upscales one RGB image by the model's own factor (e.g. 4).
    pub fn upscale(
        &mut self,
        image: &Image,
        mut on_progress: impl FnMut(Progress),
    ) -> Result<Image, EngineError> {
        let mut options = Options::upscale();
        options.set_image("image", image)?;
        let mut sink: Sink<'_> = &mut on_progress;
        let data = (&raw mut sink).cast::<c_void>();
        // SAFETY: idle upscaler; the registration is cleared below, before `sink` drops.
        let code = unsafe {
            sys::sd_upscaler_set_progress_callback(
                self.0.as_ptr(),
                Some(trampoline),
                data,
                std::ptr::null(),
            )
        };
        check(code, || "registering progress".to_owned())?;
        let mut result: *mut sys::sd_result_t = std::ptr::null_mut();
        // SAFETY: valid upscaler and options; `result` receives an owned result.
        let code = unsafe { sys::sd_upscale(self.0.as_ptr(), options.as_ptr(), &raw mut result) };
        let outcome = check(code, || "upscaling".to_owned());
        // SAFETY: idle again; clears the registration so `sink` may be dropped.
        unsafe {
            sys::sd_upscaler_set_progress_callback(
                self.0.as_ptr(),
                None,
                std::ptr::null_mut(),
                std::ptr::null(),
            );
        }
        let result = OwnedResult(result);
        outcome?;
        result
            .images()?
            .into_iter()
            .next()
            .ok_or_else(|| EngineError::BadResult("no upscaled image".into()))
    }
}

impl Drop for Upscaler {
    fn drop(&mut self) {
        // SAFETY: we own the upscaler and free it once.
        unsafe { sys::sd_upscaler_free(self.0.as_ptr()) };
    }
}
