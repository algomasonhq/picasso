//! Owned sd.cpp option objects (`sd_opt_t`). sd.cpp copies every value it is
//! given, so nothing here has to outlive the setter call.

use std::ffi::CString;
use std::path::Path;
use std::ptr::NonNull;

use picasso_sdcpp_sys as sys;

use super::status::check;
use crate::audio::Audio;
use crate::error::EngineError;
use crate::image::Image;

/// Options for one purpose (model context or image generation).
#[derive(Debug)]
pub struct Options {
    raw: NonNull<sys::sd_opt_t>,
    purpose: &'static str,
}

impl Options {
    /// Options for creating or reconfiguring a model context.
    #[must_use]
    pub fn context() -> Self {
        // SAFETY: plain constructor; NULL only on allocation failure.
        Self::wrap(unsafe { sys::sd_ctx_opt_create() }, "model options")
    }

    /// Options for one image generation.
    #[must_use]
    pub fn image() -> Self {
        // SAFETY: plain constructor; NULL only on allocation failure.
        Self::wrap(unsafe { sys::sd_img_gen_opt_create() }, "image options")
    }

    /// Options for one video generation.
    #[must_use]
    pub fn video() -> Self {
        // SAFETY: plain constructor; NULL only on allocation failure.
        Self::wrap(unsafe { sys::sd_vid_gen_opt_create() }, "video options")
    }

    /// Options for loading an image upscaler model.
    #[must_use]
    pub fn upscaler() -> Self {
        // SAFETY: plain constructor; NULL only on allocation failure.
        Self::wrap(unsafe { sys::sd_upscaler_opt_create() }, "upscaler options")
    }

    /// Options for one upscale run.
    #[must_use]
    pub fn upscale() -> Self {
        // SAFETY: plain constructor; NULL only on allocation failure.
        Self::wrap(unsafe { sys::sd_upscale_opt_create() }, "upscale options")
    }

    fn wrap(raw: *mut sys::sd_opt_t, purpose: &'static str) -> Self {
        let raw = NonNull::new(raw).expect("sd.cpp could not allocate an options object");
        Self { raw, purpose }
    }

    pub(super) const fn as_ptr(&self) -> *const sys::sd_opt_t {
        self.raw.as_ptr()
    }

    pub fn set_str(&mut self, key: &'static str, value: &str) -> Result<(), EngineError> {
        let v = cstring(value, key)?;
        let k = key_cstring(key);
        // SAFETY: valid option object and NUL-terminated strings; sd.cpp copies them.
        let code = unsafe { sys::sd_opt_set_string(self.raw.as_ptr(), k.as_ptr(), v.as_ptr()) };
        self.check(code, key)
    }

    pub fn set_path(&mut self, key: &'static str, path: &Path) -> Result<(), EngineError> {
        self.set_str(key, &path.to_string_lossy())
    }

    pub fn set_int(&mut self, key: &'static str, value: i64) -> Result<(), EngineError> {
        let k = key_cstring(key);
        // SAFETY: valid option object and key.
        let code = unsafe { sys::sd_opt_set_int(self.raw.as_ptr(), k.as_ptr(), value) };
        self.check(code, key)
    }

    pub fn set_float(&mut self, key: &'static str, value: f64) -> Result<(), EngineError> {
        let k = key_cstring(key);
        // SAFETY: valid option object and key.
        let code = unsafe { sys::sd_opt_set_float(self.raw.as_ptr(), k.as_ptr(), value) };
        self.check(code, key)
    }

    pub fn set_bool(&mut self, key: &'static str, value: bool) -> Result<(), EngineError> {
        let k = key_cstring(key);
        // SAFETY: valid option object and key.
        let code = unsafe { sys::sd_opt_set_bool(self.raw.as_ptr(), k.as_ptr(), value) };
        self.check(code, key)
    }

    /// One picture (RGB or one-channel).
    pub fn set_image(&mut self, key: &'static str, image: &Image) -> Result<(), EngineError> {
        let tensor = Tensor::of(key, image)?;
        let k = key_cstring(key);
        // SAFETY: valid options, key and tensor; the options retain the tensor.
        let code = unsafe { sys::sd_opt_set_tensor(self.raw.as_ptr(), k.as_ptr(), tensor.0) };
        self.check(code, key)
    }

    /// Several pictures, in order.
    pub fn set_images(&mut self, key: &'static str, images: &[Image]) -> Result<(), EngineError> {
        let tensors = images
            .iter()
            .map(|i| Tensor::of(key, i))
            .collect::<Result<Vec<_>, _>>()?;
        let raw: Vec<*const sys::sd_tensor_t> = tensors.iter().map(|t| t.0.cast_const()).collect();
        let k = key_cstring(key);
        // SAFETY: valid options and key; `raw` holds `raw.len()` live tensors,
        // which the options retain.
        let code = unsafe {
            sys::sd_opt_set_tensors(self.raw.as_ptr(), k.as_ptr(), raw.as_ptr(), raw.len())
        };
        self.check(code, key)
    }

    /// Sound tracks, in order.
    pub fn set_audios(&mut self, key: &'static str, audios: &[Audio]) -> Result<(), EngineError> {
        let tensors = audios
            .iter()
            .map(|a| Tensor::audio(key, a))
            .collect::<Result<Vec<_>, _>>()?;
        let items: Vec<sys::sd_audio_t> = audios
            .iter()
            .zip(&tensors)
            .map(|(a, t)| sys::sd_audio_t {
                sample_rate: a.sample_rate,
                data: t.0.cast_const(),
            })
            .collect();
        let k = key_cstring(key);
        // SAFETY: valid options and key; `items` holds `items.len()` entries
        // pointing at live tensors, which the options retain.
        let code = unsafe {
            sys::sd_opt_set_audios(self.raw.as_ptr(), k.as_ptr(), items.as_ptr(), items.len())
        };
        self.check(code, key)
    }

    /// LoRA files with multipliers.
    pub fn set_loras(
        &mut self,
        key: &'static str,
        loras: &[(&Path, f32)],
    ) -> Result<(), EngineError> {
        let paths = loras
            .iter()
            .map(|(p, _)| cstring(&p.to_string_lossy(), "LoRA path"))
            .collect::<Result<Vec<_>, _>>()?;
        let items: Vec<sys::sd_lora_t> = loras
            .iter()
            .zip(&paths)
            .map(|((_, multiplier), path)| sys::sd_lora_t {
                is_high_noise: false,
                multiplier: *multiplier,
                path: path.as_ptr(),
            })
            .collect();
        let k = key_cstring(key);
        // SAFETY: `items` and the strings it points to live until the call returns;
        // sd.cpp copies them.
        let code = unsafe {
            sys::sd_opt_set_loras(self.raw.as_ptr(), k.as_ptr(), items.as_ptr(), items.len())
        };
        self.check(code, key)
    }

    /// Embedding trigger names with their files.
    pub fn set_embeddings(
        &mut self,
        key: &'static str,
        embeddings: &[(&str, &Path)],
    ) -> Result<(), EngineError> {
        let strings = embeddings
            .iter()
            .map(|(name, path)| {
                Ok((
                    cstring(name, "embedding name")?,
                    cstring(&path.to_string_lossy(), "embedding path")?,
                ))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let items: Vec<sys::sd_embedding_t> = strings
            .iter()
            .map(|(name, path)| sys::sd_embedding_t {
                name: name.as_ptr(),
                path: path.as_ptr(),
            })
            .collect();
        let k = key_cstring(key);
        // SAFETY: as in `set_loras`.
        let code = unsafe {
            sys::sd_opt_set_embeddings(self.raw.as_ptr(), k.as_ptr(), items.as_ptr(), items.len())
        };
        self.check(code, key)
    }

    fn check(&self, code: sys::sd_status_t, key: &str) -> Result<(), EngineError> {
        check(code, || format!("setting {key} in {}", self.purpose))
    }
}

impl Drop for Options {
    fn drop(&mut self) {
        // SAFETY: we own the object and free it once.
        unsafe { sys::sd_opt_free(self.raw.as_ptr()) };
    }
}

fn cstring(value: &str, what: &'static str) -> Result<CString, EngineError> {
    CString::new(value).map_err(|_| EngineError::Nul(what))
}

fn key_cstring(key: &'static str) -> CString {
    CString::new(key).expect("option keys are literals without NUL")
}

/// A pixel tensor we hold one reference to.
/// An owned sd.cpp tensor, freed on drop.
pub(super) struct Tensor(pub(super) *mut sys::sd_tensor_t);

impl Tensor {
    pub(super) fn of(key: &str, image: &Image) -> Result<Self, EngineError> {
        let shape = [
            i64::from(image.channels),
            i64::from(image.width),
            i64::from(image.height),
        ];
        // SAFETY: `shape` has rank 3 and `pixels` holds exactly the bytes it
        // describes (checked by sd.cpp); the tensor copies them.
        let tensor = unsafe {
            sys::sd_tensor_create(
                sys::SD_TENSOR_U8.cast_signed(),
                shape.len(),
                shape.as_ptr(),
                image.pixels.as_ptr().cast(),
                image.pixels.len(),
            )
        };
        if tensor.is_null() {
            return Err(EngineError::BadResult(format!(
                "{key}: {}x{}x{} image does not match its {} bytes",
                image.channels,
                image.width,
                image.height,
                image.pixels.len()
            )));
        }
        Ok(Self(tensor))
    }
}

impl Tensor {
    /// Interleaved samples as sd.cpp's F32 `[channels, samples]`.
    pub(super) fn audio(key: &str, audio: &Audio) -> Result<Self, EngineError> {
        let channels = usize::from(audio.channels.max(1));
        let shape = [
            i64::from(audio.channels.max(1)),
            i64::try_from(audio.samples.len() / channels).unwrap_or(0),
        ];
        let bytes = std::mem::size_of_val(audio.samples.as_slice());
        // SAFETY: `shape` has rank 2 and `samples` holds the floats it
        // describes (checked by sd.cpp); the tensor copies them.
        let tensor = unsafe {
            sys::sd_tensor_create(
                sys::SD_TENSOR_F32.cast_signed(),
                shape.len(),
                shape.as_ptr(),
                audio.samples.as_ptr().cast(),
                bytes,
            )
        };
        if tensor.is_null() {
            return Err(EngineError::BadResult(format!(
                "{key}: {} channels do not divide {} samples",
                audio.channels,
                audio.samples.len()
            )));
        }
        Ok(Self(tensor))
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: we own one reference and release it once.
        unsafe { sys::sd_tensor_free(self.0) };
    }
}
