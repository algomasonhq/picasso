//! Turns sd.cpp status codes into [`EngineError`]s.

use std::ffi::CStr;

use picasso_sdcpp_sys as sys;

use crate::error::{EngineError, Status};

/// `Ok` for `SD_STATUS_OK`, otherwise an error carrying sd.cpp's last message.
pub fn check(code: sys::sd_status_t, action: impl FnOnce() -> String) -> Result<(), EngineError> {
    if code == sys::SD_STATUS_OK {
        return Ok(());
    }
    Err(EngineError::Sd {
        action: action(),
        status: status(code),
        detail: last_error(),
    })
}

fn status(code: sys::sd_status_t) -> Status {
    match code {
        sys::SD_STATUS_INVALID_ARGUMENT => Status::InvalidArgument,
        sys::SD_STATUS_UNKNOWN_KEY => Status::UnknownKey,
        sys::SD_STATUS_TYPE_MISMATCH => Status::TypeMismatch,
        sys::SD_STATUS_OUT_OF_RANGE => Status::OutOfRange,
        sys::SD_STATUS_UNSUPPORTED => Status::Unsupported,
        sys::SD_STATUS_OUT_OF_MEMORY => Status::OutOfMemory,
        sys::SD_STATUS_LOAD_FAILED => Status::LoadFailed,
        sys::SD_STATUS_GENERATION_FAILED => Status::GenerationFailed,
        sys::SD_STATUS_BUSY => Status::Busy,
        sys::SD_STATUS_CANCELLED => Status::Cancelled,
        // C enums are signed on MSVC and unsigned elsewhere; i64 holds both.
        other => Status::Other(i64::from(other)),
    }
}

/// sd.cpp's thread-local last error; empty when there is none.
pub fn last_error() -> String {
    // SAFETY: returns NULL or a NUL-terminated string valid until the next API call
    // on this thread; we copy it immediately.
    let ptr = unsafe { sys::sd_get_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: non-null, NUL-terminated, see above.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .trim()
        .to_owned()
}
