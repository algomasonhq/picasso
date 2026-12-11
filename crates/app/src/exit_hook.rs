//! Frees the GPUs when the process exits without unwinding to `main`.
//!
//! On macOS, Cmd+Q ends the process from inside the window's event loop, so
//! nothing the window owns is dropped. The GPU backend's own cleanup (run at
//! exit) then finds buffers still in use and aborts, and macOS reports that
//! Picasso quit unexpectedly. This hook runs first and frees them.

use std::time::Duration;

/// How long quitting waits for a busy GPU (a model mid-load can't stop).
const PATIENCE: Duration = Duration::from_secs(3);

/// Installs the hook. Call after the GPU backend has started (listing the
/// GPUs starts it): exit hooks run newest first, and this one must run before
/// the backend's.
#[allow(unsafe_code)] // a plain libc call
pub fn install() {
    let _ = picasso_service::gpus();
    // SAFETY: `release` is a plain function that lives as long as the process.
    unsafe { libc::atexit(release) };
}

#[allow(unsafe_code)] // a plain libc call
extern "C" fn release() {
    if !picasso_service::release_gpus(PATIENCE) {
        // Still busy: skip the backend's cleanup rather than let it abort.
        // SAFETY: ends the process; nothing runs after it.
        unsafe { libc::_exit(0) };
    }
}
