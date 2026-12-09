//! Routes sd.cpp's log lines to `tracing` (target `sdcpp`).

use std::ffi::{c_char, c_void};
use std::sync::Once;

use picasso_sdcpp_sys as sys;

use super::progress::text;

/// Installs the log bridge once per process.
pub fn route_logs_to_tracing() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: static functions and no user data; sd.cpp's output thread serialises its calls.
        unsafe {
            sys::sd_set_log_callback(Some(on_log), std::ptr::null_mut(), true);
            // ggml logs to stderr until sd.cpp hooks it at the first model load;
            // device discovery happens before that.
            sys::ggml_log_set(Some(on_ggml_log), std::ptr::null_mut());
        }
    });
}

unsafe extern "C" fn on_log(level: sys::sd_log_level_t, line: *const c_char, _data: *mut c_void) {
    // SAFETY: sd.cpp passes NULL or a NUL-terminated line borrowed for this call.
    let line = unsafe { text(line) };
    let line = line.trim_end();
    if line.is_empty() {
        return;
    }
    match level {
        sys::SD_LOG_ERROR => tracing::error!(target: "sdcpp", "{line}"),
        sys::SD_LOG_WARN => tracing::warn!(target: "sdcpp", "{line}"),
        sys::SD_LOG_INFO => tracing::info!(target: "sdcpp", "{line}"),
        sys::SD_LOG_VERBOSE => tracing::debug!(target: "sdcpp", "{line}"),
        _ => tracing::trace!(target: "sdcpp", "{line}"),
    }
}

unsafe extern "C" fn on_ggml_log(
    level: sys::ggml_log_level,
    line: *const c_char,
    _data: *mut c_void,
) {
    // SAFETY: ggml passes NULL or a NUL-terminated line borrowed for this call.
    let line = unsafe { text(line) };
    let line = line.trim_end();
    if line.is_empty() {
        return;
    }
    match level {
        sys::GGML_LOG_LEVEL_ERROR => tracing::error!(target: "ggml", "{line}"),
        sys::GGML_LOG_LEVEL_WARN => tracing::warn!(target: "ggml", "{line}"),
        _ => tracing::debug!(target: "ggml", "{line}"),
    }
}
