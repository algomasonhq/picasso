//! A loaded model context (`sd_ctx_t`): generate images, cancel from any thread.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Weak};

use picasso_sdcpp_sys as sys;

use super::options::Options;
use super::progress::{Progress, Sink, previews, trampoline};
use super::status::check;
use crate::audio::Audio;
use crate::error::EngineError;
use crate::image::Image;

struct Raw(NonNull<sys::sd_ctx_t>);

// SAFETY: the context may be used from any one thread at a time (guaranteed by
// `&mut Context`), and `sd_cancel_generation` is meant to be called from another
// thread while a generation runs.
unsafe impl Send for Raw {}
// SAFETY: see above; the only `&Raw` operation is cancel.
unsafe impl Sync for Raw {}

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: we own the context; it is idle because `Context` is gone.
        unsafe { sys::sd_ctx_free(self.0.as_ptr()) };
    }
}

/// A model context. Components load lazily on first use and stay loaded.
pub struct Context {
    raw: Arc<Raw>,
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

impl Context {
    /// Creates a context from model options. Files are read on first generation.
    pub fn new(options: &Options) -> Result<Self, EngineError> {
        let mut out: *mut sys::sd_ctx_t = std::ptr::null_mut();
        // SAFETY: valid options; `out` receives the new context.
        let code = unsafe { sys::sd_ctx_create(options.as_ptr(), &raw mut out) };
        check(code, || "creating the model context".to_owned())?;
        let raw = NonNull::new(out).ok_or_else(|| EngineError::BadResult("no context".into()))?;
        Ok(Self {
            raw: Arc::new(Raw(raw)),
        })
    }

    /// Replaces the model configuration; components still valid are kept.
    pub fn set_model(&mut self, options: &Options) -> Result<(), EngineError> {
        // SAFETY: idle context (we hold `&mut`), valid options.
        let code = unsafe { sys::sd_ctx_set_model_options(self.ptr(), options.as_ptr()) };
        check(code, || "changing the model".to_owned())
    }

    /// sd.cpp's name for the model's architecture (e.g. `Z-Image`), read
    /// from the file's tensor names; `None` when it can't tell.
    #[must_use]
    pub fn architecture(&self) -> Option<String> {
        // SAFETY: valid context; the result is a static C string.
        let name = unsafe { sys::sd_get_model_version_name(self.ptr()) };
        if name.is_null() {
            return None;
        }
        // SAFETY: non-null, NUL-terminated, static.
        let name = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy();
        (name != "Unknown").then(|| name.into_owned())
    }

    /// A handle that can cancel a running generation from another thread.
    #[must_use]
    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle(Arc::downgrade(&self.raw))
    }

    /// Generates the images the options describe.
    /// With `tae`, previews come from the loaded tiny decoder (sharp, full
    /// size); without, from a latent projection (rough, small).
    pub fn generate(
        &mut self,
        options: &Options,
        tae: bool,
        on_progress: impl FnMut(Progress),
    ) -> Result<Vec<Image>, EngineError> {
        self.run(options, on_progress, Kind::Image { tae })?
            .images()
    }

    /// Generates the clip the (video) options describe: its frames, speed
    /// and soundtrack (models that make sound).
    pub fn generate_video(
        &mut self,
        options: &Options,
        on_progress: impl FnMut(Progress),
    ) -> Result<(Vec<Image>, u32, Option<Audio>), EngineError> {
        self.run(options, on_progress, Kind::Video)?.video()
    }

    fn run(
        &mut self,
        options: &Options,
        mut on_progress: impl FnMut(Progress),
        kind: Kind,
    ) -> Result<OwnedResult, EngineError> {
        let mut sink: Sink<'_> = &mut on_progress;
        let data = (&raw mut sink).cast::<c_void>();
        // Pictures get a rough look after every step; clips don't.
        let previews = match kind {
            Kind::Image { tae } => previews(tae),
            Kind::Video => previews(false),
        };
        let registration = match kind {
            Kind::Image { .. } => &raw const previews,
            Kind::Video => std::ptr::null(),
        };
        // SAFETY: idle context. `sink` outlives the registration, which is cleared
        // below before it goes out of scope. Options are copied by sd.cpp.
        let code = unsafe {
            sys::sd_ctx_set_progress_callback(self.ptr(), Some(trampoline), data, registration)
        };
        check(code, || "registering progress".to_owned())?;
        // A cancel aimed at an earlier run must not stop this one.
        // SAFETY: valid context.
        unsafe { sys::sd_cancel_generation(self.ptr(), sys::SD_CANCEL_RESET) };

        let mut result: *mut sys::sd_result_t = std::ptr::null_mut();
        // SAFETY: valid context and options of the matching kind; `result`
        // receives an owned result.
        let code = unsafe {
            match kind {
                Kind::Image { .. } => {
                    sys::sd_generate_image(self.ptr(), options.as_ptr(), &raw mut result)
                }
                Kind::Video => {
                    sys::sd_generate_video(self.ptr(), options.as_ptr(), &raw mut result)
                }
            }
        };
        let outcome = check(code, || "generating".to_owned());

        // SAFETY: idle again; clears the registration so `sink` may be dropped.
        unsafe {
            sys::sd_ctx_set_progress_callback(
                self.ptr(),
                None,
                std::ptr::null_mut(),
                std::ptr::null(),
            );
        }
        let result = OwnedResult(result);
        outcome?;
        Ok(result)
    }

    fn ptr(&self) -> *mut sys::sd_ctx_t {
        self.raw.0.as_ptr()
    }
}

/// Cancels the generation running on a [`Context`], if any.
#[derive(Clone, Debug)]
pub struct CancelHandle(Weak<Raw>);

impl std::fmt::Debug for Raw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("sd_ctx_t")
    }
}

impl CancelHandle {
    /// Asks the running generation to stop as soon as possible.
    pub fn cancel(&self) {
        if let Some(raw) = self.0.upgrade() {
            // SAFETY: the context is alive (we hold a strong ref); cancel is thread-safe.
            unsafe { sys::sd_cancel_generation(raw.0.as_ptr(), sys::SD_CANCEL_ALL) };
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    /// Pictures; `tae` when a tiny decoder is loaded for previews.
    Image {
        tae: bool,
    },
    Video,
}

pub(super) struct OwnedResult(pub(super) *mut sys::sd_result_t);

impl OwnedResult {
    /// The clip's frames (RGB), frames per second and sound.
    fn video(&self) -> Result<(Vec<Image>, u32, Option<Audio>), EngineError> {
        if self.0.is_null() {
            return Err(EngineError::BadResult("no result".into()));
        }
        // SAFETY: valid result; the video is borrowed until the result is freed.
        let video = unsafe { sys::sd_result_get_video(self.0) };
        // SAFETY: NULL or a valid video owned by the result.
        let Some(video) = (unsafe { video.as_ref() }) else {
            return Err(EngineError::BadResult("no video".into()));
        };
        let tensor = video.data;
        // SAFETY: valid tensor for the queries below.
        let (kind, rank) = unsafe { (sys::sd_tensor_type(tensor), sys::sd_tensor_rank(tensor)) };
        if kind != sys::SD_TENSOR_U8.cast_signed() || rank != 4 {
            return Err(EngineError::BadResult(format!(
                "video tensor type {kind}, rank {rank}"
            )));
        }
        // Shape is [channels, width, height, frames], channels most contiguous.
        // SAFETY: axes < rank.
        let dims = unsafe { [0, 1, 2, 3].map(|axis| sys::sd_tensor_dim(tensor, axis)) };
        let [channels, width, height, frames] = dims.map(|d| usize::try_from(d).unwrap_or(0));
        let frame_len = channels * width * height;
        // SAFETY: valid tensor.
        let (data, bytes) = unsafe {
            (
                sys::sd_tensor_data(tensor),
                sys::sd_tensor_byte_size(tensor),
            )
        };
        if data.is_null() || bytes != frame_len * frames || !(1..=4).contains(&channels) {
            return Err(EngineError::BadResult(format!(
                "video {channels}x{width}x{height}x{frames}, {bytes} bytes"
            )));
        }
        // SAFETY: `data` points to `bytes` readable bytes owned by the result.
        let all = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) };
        let to_u32 = |n: usize| u32::try_from(n).unwrap_or(0);
        let images = all
            .chunks_exact(frame_len.max(1))
            .map(|pixels| Image {
                width: to_u32(width),
                height: to_u32(height),
                channels: u8::try_from(channels).unwrap_or(0),
                pixels: pixels.to_vec(),
            })
            .collect();
        let audio = audio(&video.audio)?;
        Ok((images, u32::try_from(video.fps).unwrap_or(0), audio))
    }

    pub(super) fn images(&self) -> Result<Vec<Image>, EngineError> {
        if self.0.is_null() {
            return Err(EngineError::BadResult("no result".into()));
        }
        // SAFETY: valid result.
        let count = unsafe { sys::sd_result_get_image_count(self.0) };
        (0..count).map(|i| self.image(i)).collect()
    }

    fn image(&self, index: usize) -> Result<Image, EngineError> {
        // SAFETY: valid result and index < count; the tensor is borrowed until free.
        let tensor = unsafe { sys::sd_result_get_image(self.0, index) };
        // SAFETY: NULL or a tensor owned by the result, alive for this call.
        unsafe { tensor_image(tensor) }
            .map_err(|e| EngineError::BadResult(format!("image {index}: {e}")))
    }
}

/// Copies a U8 [channels, width, height] tensor into an [`Image`].
///
/// # Safety
/// `tensor` is NULL or a valid tensor that stays alive for the call.
pub(super) unsafe fn tensor_image(tensor: *const sys::sd_tensor_t) -> Result<Image, String> {
    if tensor.is_null() {
        return Err("missing".into());
    }
    // SAFETY: valid tensor for the queries below (caller's contract).
    let (kind, rank) = unsafe { (sys::sd_tensor_type(tensor), sys::sd_tensor_rank(tensor)) };
    if kind != sys::SD_TENSOR_U8.cast_signed() || rank != 3 {
        return Err(format!("tensor type {kind}, rank {rank}"));
    }
    // Shape is [channels, width, height], channels most contiguous.
    // SAFETY: axes < rank.
    let dims = unsafe { [0, 1, 2].map(|axis| sys::sd_tensor_dim(tensor, axis)) };
    let [channels, width, height] = dims.map(|d| u32::try_from(d).unwrap_or(0));
    let len = usize::try_from(u64::from(channels) * u64::from(width) * u64::from(height))
        .unwrap_or(usize::MAX);
    // SAFETY: valid tensor.
    let (data, bytes) = unsafe {
        (
            sys::sd_tensor_data(tensor),
            sys::sd_tensor_byte_size(tensor),
        )
    };
    if data.is_null() || bytes != len || !(1..=4).contains(&channels) {
        return Err(format!("{channels}x{width}x{height}, {bytes} bytes"));
    }
    // SAFETY: `data` points to `bytes` readable bytes owned by the tensor.
    let pixels = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) }.to_vec();
    Ok(Image {
        width,
        height,
        channels: u8::try_from(channels).unwrap_or(0),
        pixels,
    })
}

impl Drop for OwnedResult {
    fn drop(&mut self) {
        // SAFETY: NULL or an owned result, freed once.
        unsafe { sys::sd_result_free(self.0) };
    }
}

/// A result's sound: F32 `[channels, samples]`; `None` when there is none.
fn audio(audio: &sys::sd_audio_t) -> Result<Option<Audio>, EngineError> {
    let tensor = audio.data;
    if tensor.is_null() {
        return Ok(None);
    }
    // SAFETY: non-null tensor owned by the result, alive for this call.
    let (kind, rank) = unsafe { (sys::sd_tensor_type(tensor), sys::sd_tensor_rank(tensor)) };
    if kind != sys::SD_TENSOR_F32.cast_signed() || rank != 2 {
        return Err(EngineError::BadResult(format!(
            "audio tensor type {kind}, rank {rank}"
        )));
    }
    // SAFETY: axes < rank.
    let [channels, samples] = unsafe { [0, 1].map(|axis| sys::sd_tensor_dim(tensor, axis)) }
        .map(|d| usize::try_from(d).unwrap_or(0));
    if channels == 0 || samples == 0 {
        return Ok(None);
    }
    // SAFETY: valid tensor.
    let (data, bytes) = unsafe {
        (
            sys::sd_tensor_data(tensor),
            sys::sd_tensor_byte_size(tensor),
        )
    };
    let count = channels * samples;
    if data.is_null() || bytes != count * std::mem::size_of::<f32>() || data.align_offset(4) != 0 {
        return Err(EngineError::BadResult(format!(
            "audio {channels}x{samples}, {bytes} bytes"
        )));
    }
    // SAFETY: `data` points to `count` aligned f32 values owned by the result.
    let all = unsafe { std::slice::from_raw_parts(data.cast::<f32>(), count) };
    Ok(Some(Audio {
        sample_rate: audio.sample_rate,
        channels: u16::try_from(channels).unwrap_or(1),
        samples: all.to_vec(),
    }))
}
