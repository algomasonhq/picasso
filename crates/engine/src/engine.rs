//! A warm engine: keeps the model loaded between images and reconfigures it
//! only when the [`ModelSetup`] changes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::EngineError;
use crate::ffi::{
    CancelHandle, Context, Dgl, DglCancel, DglInput, Progress, Upscaler, route_logs_to_tracing,
};
use crate::image::Image;
use crate::request::ImageRequest;
use crate::setup::ModelSetup;

/// Stage name sd.cpp reports while reading weights.
const LOADING_STAGE: &str = "loading";

/// Generates images, keeping the model loaded. One image at a time.
#[derive(Debug, Default)]
pub struct Engine {
    loaded: Option<(ModelSetup, Context)>,
    upscaler: Option<(PathBuf, Upscaler)>,
    /// Runs DGL scripts (add-ons); models stay loaded between scripts.
    dgl: Option<Dgl>,
    cancel: Arc<Mutex<Option<CancelHandle>>>,
    dgl_cancel: DglCancel,
}

/// A finished image, or clip.
#[derive(Debug)]
pub struct Generated {
    /// The picture; a clip's first frame.
    pub image: Image,
    /// Video models: every frame, and frames per second.
    pub clip: Option<Clip>,
    /// Whether model weights were read from disk for this image.
    pub loaded_weights: bool,
}

/// A generated clip.
#[derive(Debug, Clone)]
pub struct Clip {
    pub frames: Vec<Image>,
    pub fps: u32,
    /// The soundtrack, from models that make sound.
    pub audio: Option<crate::Audio>,
}

/// Stops the engine's running generation from another thread.
#[derive(Clone, Debug)]
pub struct Canceller(Arc<Mutex<Option<CancelHandle>>>, DglCancel);

impl Canceller {
    /// Asks the running generation or script, if any, to stop.
    pub fn cancel(&self) {
        if let Some(handle) = &*self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            handle.cancel();
        }
        self.1.cancel();
    }
}

impl Engine {
    #[must_use]
    pub fn new() -> Self {
        route_logs_to_tracing();
        Self::default()
    }

    #[must_use]
    pub fn canceller(&self) -> Canceller {
        Canceller(Arc::clone(&self.cancel), self.dgl_cancel.clone())
    }

    /// Generates one image; reconfigures the model first if `setup` changed.
    pub fn generate(
        &mut self,
        setup: &ModelSetup,
        request: &ImageRequest,
        mut on_progress: impl FnMut(&Progress),
    ) -> Result<Generated, EngineError> {
        let image_options = request.options()?;
        let tae = setup.has_preview_decoder();
        let context = self.context_for(setup)?;
        let mut loaded_weights = false;
        let progress = |p: Progress| {
            loaded_weights |= p.stage == LOADING_STAGE;
            on_progress(&p);
        };
        let (images, clip) = if request.video.is_some() {
            let (frames, fps, audio) = context.generate_video(&image_options, progress)?;
            (frames.clone(), Some(Clip { frames, fps, audio }))
        } else {
            (context.generate(&image_options, tae, progress)?, None)
        };
        let image = images
            .into_iter()
            .next()
            .ok_or_else(|| EngineError::BadResult("no image".into()))?;
        Ok(Generated {
            image,
            clip,
            loaded_weights,
        })
    }

    /// Enlarges `image` with an upscaler model (by the model's own factor),
    /// keeping the model loaded for the next call.
    pub fn upscale(
        &mut self,
        model: &Path,
        image: &Image,
        mut on_progress: impl FnMut(&Progress),
    ) -> Result<Image, EngineError> {
        let upscaler = match &mut self.upscaler {
            Some((path, upscaler)) if path == model => upscaler,
            slot => {
                // Free the old model before loading the new one.
                *slot = None;
                &mut slot.insert((model.to_path_buf(), Upscaler::load(model)?)).1
            }
        };
        upscaler.upscale(&rgb(image), |p| on_progress(&p))
    }

    /// Runs a DGL script and returns the pictures it made. The image model
    /// and upscaler are let go first so the script has the card's memory.
    pub fn run_script(
        &mut self,
        source: &str,
        inputs: &[(&str, DglInput)],
        mut on_progress: impl FnMut(&Progress),
    ) -> Result<Vec<Image>, EngineError> {
        self.loaded = None;
        self.upscaler = None;
        *self.cancel.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let dgl = match &mut self.dgl {
            Some(dgl) => dgl,
            slot => {
                let dgl = Dgl::new()?;
                dgl.attach(&self.dgl_cancel);
                slot.insert(dgl)
            }
        };
        dgl.run(source, inputs, |p| on_progress(&p))
    }

    fn context_for(&mut self, setup: &ModelSetup) -> Result<&mut Context, EngineError> {
        match &mut self.loaded {
            Some((current, _)) if current == setup => {}
            Some((current, context)) => {
                context.set_model(&setup.options()?)?;
                *current = setup.clone();
            }
            None => {
                // The script context's models make room for the image model.
                self.dgl = None;
                let context = Context::new(&setup.options()?)?;
                *self.cancel.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some(context.cancel_handle());
                self.loaded = Some((setup.clone(), context));
            }
        }
        Ok(&mut self.loaded.as_mut().expect("set above").1)
    }
}

/// The image without its alpha channel: upscalers take RGB.
fn rgb(image: &Image) -> std::borrow::Cow<'_, Image> {
    if image.channels == 3 {
        return std::borrow::Cow::Borrowed(image);
    }
    let channels = usize::from(image.channels.max(1));
    let pixels = image
        .pixels
        .chunks_exact(channels)
        .flat_map(|px| match px {
            [g] | [g, _] => [*g, *g, *g],
            [r, g, b, ..] => [*r, *g, *b],
            [] => [0; 3],
        })
        .collect();
    std::borrow::Cow::Owned(Image {
        width: image.width,
        height: image.height,
        channels: 3,
        pixels,
    })
}
