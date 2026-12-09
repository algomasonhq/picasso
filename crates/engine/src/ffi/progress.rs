//! Progress events from sd.cpp, delivered to a Rust closure.

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use picasso_sdcpp_sys as sys;

use super::context::tensor_image;
use crate::image::Image;

/// One progress event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    /// What is running, e.g. `loading` or `sampling`.
    pub stage: String,
    /// Units done so far.
    pub completed: i64,
    /// Units in total; 0 when unknown.
    pub total: i64,
    /// While sampling: a rough look at the picture so far.
    pub preview: Option<Arc<Image>>,
}

/// Registration that asks for a preview after every step: from the tiny
/// decoder when one is loaded, else a cheap latent projection.
#[must_use]
pub const fn previews(tae: bool) -> sys::sd_progress_options_t {
    sys::sd_progress_options_t {
        console_progress: false,
        preview: sys::sd_preview_options_t {
            mode: if tae {
                c"tae".as_ptr()
            } else {
                c"proj".as_ptr()
            },
            interval: 1,
            denoised: true,
            noisy: false,
        },
    }
}

/// The closure type the trampoline calls; passed to sd.cpp as `userdata`.
pub type Sink<'a> = &'a mut dyn FnMut(Progress);

/// C entry point; `data` points to a [`Sink`] that outlives the registration.
pub unsafe extern "C" fn trampoline(
    event: *const sys::sd_generation_progress_t,
    data: *mut c_void,
) {
    if event.is_null() || data.is_null() {
        return;
    }
    // SAFETY: sd.cpp passes a valid event borrowed for this call; `data` is the
    // `&mut Sink` registered by `Context::generate`, alive for the whole run.
    let (event, sink) = unsafe { (&*event, &mut *data.cast::<Sink<'_>>()) };
    // SAFETY: borrowed NUL-terminated string or NULL.
    let stage = unsafe { text(event.stage) };
    let preview = if stage == "sampling" {
        // SAFETY: a sampling event's payload is NULL or an
        // `sd_sampling_progress_t` borrowed for this call.
        unsafe { preview(event.stage_data.cast()) }
    } else {
        None
    };
    let progress = Progress {
        stage,
        completed: event.completed,
        total: event.total,
        preview,
    };
    // A panic must not unwind into C++.
    let _ = catch_unwind(AssertUnwindSafe(|| sink(progress)));
}

/// The first denoised preview frame of a sampling event, if any.
///
/// # Safety
/// `data` is NULL or a valid `sd_sampling_progress_t` borrowed for the call.
unsafe fn preview(data: *const sys::sd_sampling_progress_t) -> Option<Arc<Image>> {
    // SAFETY: caller's contract.
    let sampling = unsafe { data.as_ref() }?;
    let frames = sampling.denoised;
    if frames.frame_count < 1 || frames.frames.is_null() {
        return None;
    }
    // SAFETY: `frames` holds `frame_count` borrowed tensors; the first is valid.
    let tensor = unsafe { *frames.frames };
    // SAFETY: NULL or a tensor alive for this call.
    unsafe { tensor_image(tensor) }.ok().map(Arc::new)
}

/// Copies a borrowed C string; empty for NULL.
///
/// # Safety
/// `ptr` is NULL or a valid NUL-terminated string.
pub unsafe fn text(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}
