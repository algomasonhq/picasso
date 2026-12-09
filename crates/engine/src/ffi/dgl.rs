//! Runs sd.cpp DGL scripts (`sd_dgl_ctx_t`): the add-ons and workflows that
//! have no fixed C API, e.g. SeedVR2 or IP-Adapter. One context keeps loaded
//! models between runs.

use std::ffi::{CString, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, PoisonError};

use picasso_sdcpp_sys as sys;

use super::context::tensor_image;
use super::options::Tensor;
use super::progress::{Progress, Sink, previews, trampoline};
use super::status::check;
use crate::error::EngineError;
use crate::image::Image;

/// A value handed to the script's `fn main(...)` by name.
#[derive(Debug, Clone)]
pub enum DglInput {
    /// A string parameter: a path, a prompt.
    Text(String),
    /// A picture parameter (U8 [channels, width, height]).
    Picture(Image),
}

/// A DGL context; models stay loaded until it is dropped.
#[derive(Debug)]
pub struct Dgl {
    raw: Arc<Raw>,
}

#[derive(Debug)]
struct Raw(NonNull<sys::sd_dgl_ctx_t>);

// SAFETY: runs need `&mut Dgl`; only `sd_dgl_ctx_cancel`, which is
// thread-safe, is called through a shared reference.
unsafe impl Send for Raw {}
// SAFETY: see above.
unsafe impl Sync for Raw {}

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: we own the context and free it once, when nothing runs.
        unsafe { sys::sd_dgl_ctx_free(self.0.as_ptr()) };
    }
}

/// Stops the running script of a [`Dgl`] from another thread.
#[derive(Debug, Clone, Default)]
pub struct DglCancel(Arc<Mutex<Option<std::sync::Weak<Raw>>>>);

impl DglCancel {
    pub fn cancel(&self) {
        let slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(raw) = slot.as_ref().and_then(std::sync::Weak::upgrade) {
            // SAFETY: the context is alive (strong ref held); cancel is thread-safe.
            unsafe { sys::sd_dgl_ctx_cancel(raw.0.as_ptr()) };
        }
    }
}

impl Dgl {
    /// A new context, or an error when sd.cpp cannot make one.
    pub fn new() -> Result<Self, EngineError> {
        // SAFETY: plain constructor; NULL on failure.
        let raw = NonNull::new(unsafe { sys::sd_dgl_ctx_create() })
            .ok_or_else(|| EngineError::BadResult("no DGL context".into()))?;
        Ok(Self {
            raw: Arc::new(Raw(raw)),
        })
    }

    /// Lets `cancel` stop this context's runs.
    pub fn attach(&self, cancel: &DglCancel) {
        *cancel.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::downgrade(&self.raw));
    }

    /// Checks a script's syntax and types against the inputs' names and kinds,
    /// without loading anything.
    pub fn check(source: &str, inputs: &[(&str, DglInput)]) -> Result<(), EngineError> {
        let source = c_string(source)?;
        let bound = Bound::new(inputs)?;
        // SAFETY: NUL-terminated source; `bound` keeps every input alive.
        let code = unsafe {
            sys::sd_dgl_check_inputs(source.as_ptr(), bound.inputs.as_ptr(), bound.inputs.len())
        };
        check(code, || "checking the script".to_owned())
    }

    /// Runs `source` with `inputs` bound to `fn main(...)`'s parameters, and
    /// returns the pictures it returns (a picture, a list of them, a clip's
    /// frames, or a dict's `image` / `images` / `video` field).
    pub fn run(
        &mut self,
        source: &str,
        inputs: &[(&str, DglInput)],
        mut on_progress: impl FnMut(Progress),
    ) -> Result<Vec<Image>, EngineError> {
        let source = c_string(source)?;
        let bound = Bound::new(inputs)?;
        let ctx = self.raw.0.as_ptr();
        let mut sink: Sink<'_> = &mut on_progress;
        let data = (&raw mut sink).cast::<c_void>();
        let previews = previews(false);
        // SAFETY: idle context; the registration is cleared below, before `sink` drops.
        let code = unsafe {
            sys::sd_dgl_ctx_set_progress_callback(ctx, Some(trampoline), data, &raw const previews)
        };
        check(code, || "registering progress".to_owned())?;
        let mut result: *mut sys::sd_dgl_result_t = std::ptr::null_mut();
        // SAFETY: valid context, source and inputs; `result` receives an owned result.
        let code = unsafe {
            sys::sd_dgl_run(
                ctx,
                source.as_ptr(),
                bound.inputs.as_ptr(),
                bound.inputs.len(),
                &raw mut result,
            )
        };
        let outcome = check(code, || "running the script".to_owned());
        // SAFETY: idle again; clears the registration so `sink` may be dropped.
        unsafe {
            sys::sd_dgl_ctx_set_progress_callback(
                ctx,
                None,
                std::ptr::null_mut(),
                std::ptr::null(),
            );
        }
        let result = DglResult(result);
        outcome?;
        result.pictures()
    }
}

/// Inputs in the C layout, with the strings and tensors they point to.
struct Bound {
    inputs: Vec<sys::sd_dgl_input_t>,
    _names: Vec<CString>,
    _texts: Vec<CString>,
    _tensors: Vec<Tensor>,
}

impl Bound {
    fn new(inputs: &[(&str, DglInput)]) -> Result<Self, EngineError> {
        let mut names = Vec::new();
        let mut texts = Vec::new();
        let mut tensors = Vec::new();
        let mut raw = Vec::new();
        for (name, value) in inputs {
            let name = c_string(name)?;
            // SAFETY: an all-zero input is a valid C value; every field is set below.
            let mut input: sys::sd_dgl_input_t = unsafe { std::mem::zeroed() };
            input.name = name.as_ptr();
            match value {
                DglInput::Text(text) => {
                    let text = c_string(text)?;
                    input.kind = sys::SD_DGL_INPUT_STRING;
                    input.value.string = text.as_ptr();
                    texts.push(text);
                }
                DglInput::Picture(image) => {
                    let tensor = Tensor::of(&name.to_string_lossy(), image)?;
                    input.kind = sys::SD_DGL_INPUT_TENSOR;
                    input.value.tensor = tensor.0;
                    tensors.push(tensor);
                }
            }
            names.push(name);
            raw.push(input);
        }
        Ok(Self {
            inputs: raw,
            _names: names,
            _texts: texts,
            _tensors: tensors,
        })
    }
}

struct DglResult(*mut sys::sd_dgl_result_t);

impl DglResult {
    fn pictures(&self) -> Result<Vec<Image>, EngineError> {
        if self.0.is_null() {
            return Err(EngineError::BadResult("no result".into()));
        }
        // SAFETY: valid result; values are borrowed until it is freed.
        let root = unsafe { sys::sd_dgl_result_root(self.0) };
        let mut out = Vec::new();
        // SAFETY: `root` is borrowed from the live result.
        unsafe { collect(root, &mut out) }?;
        if out.is_empty() {
            return Err(EngineError::BadResult(
                "the script returned no picture".into(),
            ));
        }
        Ok(out)
    }
}

impl Drop for DglResult {
    fn drop(&mut self) {
        // SAFETY: NULL or an owned result, freed once.
        unsafe { sys::sd_dgl_result_free(self.0) };
    }
}

/// Dict fields a script's pictures are looked for in, in order.
const PICTURE_FIELDS: [&std::ffi::CStr; 4] = [c"image", c"images", c"video", c"output"];

/// Gathers the pictures in `value`: a U8 picture, a clip's frames, a list,
/// or a dict's picture field.
///
/// # Safety
/// `value` is NULL or borrowed from a live result.
unsafe fn collect(
    value: *const sys::sd_dgl_value_t,
    out: &mut Vec<Image>,
) -> Result<(), EngineError> {
    if value.is_null() {
        return Ok(());
    }
    // SAFETY: valid value (caller's contract).
    let kind = unsafe { sys::sd_dgl_value_kind(value) };
    match kind {
        sys::SD_DGL_VALUE_TENSOR => {
            // SAFETY: a tensor value; borrowed with the result.
            let tensor = unsafe { sys::sd_dgl_value_tensor(value) };
            // SAFETY: valid tensor.
            let rank = unsafe { sys::sd_tensor_rank(tensor) };
            if rank == 4 {
                out.extend(frames(tensor)?);
            } else {
                // SAFETY: valid tensor alive for the call.
                out.push(unsafe { tensor_image(tensor) }.map_err(EngineError::BadResult)?);
            }
        }
        sys::SD_DGL_VALUE_LIST => {
            // SAFETY: a list value.
            let count = unsafe { sys::sd_dgl_value_count(value) };
            for i in 0..count {
                // SAFETY: index < count; borrowed with the result.
                unsafe { collect(sys::sd_dgl_value_at(value, i), out) }?;
            }
        }
        sys::SD_DGL_VALUE_DICT => {
            for field in PICTURE_FIELDS {
                // SAFETY: a dict value and a NUL-terminated name.
                let found = unsafe { sys::sd_dgl_value_field(value, field.as_ptr()) };
                if !found.is_null() {
                    // SAFETY: borrowed with the result.
                    return unsafe { collect(found, out) };
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// A U8 [channels, width, height, frames] clip, frame by frame.
fn frames(tensor: *const sys::sd_tensor_t) -> Result<Vec<Image>, EngineError> {
    // SAFETY: valid rank-4 tensor (checked by the caller).
    let dims = unsafe { [0, 1, 2, 3].map(|axis| sys::sd_tensor_dim(tensor, axis)) };
    let [channels, width, height, count] = dims.map(|d| usize::try_from(d).unwrap_or(0));
    // SAFETY: valid tensor.
    let (kind, data, bytes) = unsafe {
        (
            sys::sd_tensor_type(tensor),
            sys::sd_tensor_data(tensor),
            sys::sd_tensor_byte_size(tensor),
        )
    };
    let frame = channels * width * height;
    if kind != sys::SD_TENSOR_U8.cast_signed()
        || data.is_null()
        || bytes != frame * count
        || frame == 0
    {
        return Err(EngineError::BadResult(format!(
            "clip {channels}x{width}x{height}x{count}, {bytes} bytes"
        )));
    }
    // SAFETY: `data` holds `bytes` readable bytes owned by the result.
    let all = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) };
    let to_u32 = |n: usize| u32::try_from(n).unwrap_or(0);
    Ok(all
        .chunks_exact(frame)
        .map(|pixels| Image {
            width: to_u32(width),
            height: to_u32(height),
            channels: u8::try_from(channels).unwrap_or(0),
            pixels: pixels.to_vec(),
        })
        .collect())
}

fn c_string(text: &str) -> Result<CString, EngineError> {
    CString::new(text).map_err(|_| EngineError::BadResult("text holds a NUL byte".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_are_checked_against_their_inputs() {
        let ok = "fn main(prompt) { return prompt }";
        let inputs = [("prompt", DglInput::Text("a fox".into()))];
        assert!(Dgl::check(ok, &inputs).is_ok());
        assert!(Dgl::check("fn main(other) { return other }", &inputs).is_err());
    }

    #[test]
    fn a_script_returns_the_picture_it_is_given() {
        let picture = Image {
            width: 4,
            height: 2,
            channels: 3,
            pixels: (0..24).collect(),
        };
        let mut dgl = Dgl::new().unwrap();
        let inputs = [("picture", DglInput::Picture(picture.clone()))];
        let out = dgl
            .run(
                "fn main(picture) { return { image = picture } }",
                &inputs,
                |_| {},
            )
            .unwrap();
        assert_eq!(out, vec![picture]);
    }
}
