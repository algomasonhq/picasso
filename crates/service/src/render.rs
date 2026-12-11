//! Recipe → PNG: resolve files, render on the GPU, save with the recipe
//! embedded.

use std::path::PathBuf;

use picasso_domain::{ControlKind, ModelFamily, ModelRef, Part, Recipe, ResourceKind, infotext};
use picasso_engine::{Clip, ControlHint, Generated, Image};
use picasso_library::{Availability, Index, resolve, resolve_extra};

use crate::downloads::Outcome;
use crate::error::ServiceError;
use crate::generate::source::{self, Keep};
use crate::generate::{GenerateProgress, GenerateReport, create, inputs, missing, mp4, png};
use crate::scripted::guided;
use crate::service::{OnScan, Service};

/// What gets rendered: engine inputs plus their notes.
pub(crate) type Prepared = crate::generate::Inputs;

impl Service {
    /// Renders a recipe on the GPU and saves it as a numbered PNG in the output
    /// folder, with the recipe embedded. The model stays loaded for the next call.
    pub async fn generate(
        &self,
        recipe: &Recipe,
        on_scan: impl OnScan,
        mut on_progress: impl FnMut(GenerateProgress),
    ) -> Result<GenerateReport, ServiceError> {
        let mut recipe = recipe.clone();
        settle_video(&mut recipe);
        let mut prepared = self.prepare(&recipe, on_scan).await?;
        let keep = self.start_from(&recipe, &mut prepared).await?;
        follow_control(&recipe, &mut prepared).await?;
        let mut left_out = Vec::new();
        let mut generated = match guided(&mut recipe, &mut prepared) {
            Some((family, guide)) => {
                prepared.request.seed = engine_seed(recipe.sampling.seed);
                self.render_guided(&prepared, family, &guide, &mut on_progress)
                    .await?
            }
            None => {
                self.render_fitting(&mut recipe, &mut prepared, &mut left_out, &mut on_progress)
                    .await?
            }
        };
        if let Some(keep) = keep {
            generated.image =
                tokio::task::spawn_blocking(move || keep.finish(&generated.image)).await?;
        }
        let path = self.save(&recipe, &generated).await?;
        Ok(GenerateReport {
            video: generated.clip.as_ref().and_then(|_| video_path(&path)),
            path,
            seed: recipe.sampling.seed,
            loaded_weights: generated.loaded_weights,
            notes: prepared.notes,
            recipe,
            left_out,
        })
    }

    /// Renders, leaving out each LoRA that matches nothing in the model (one
    /// made for another kind of model, which other apps silently ignore).
    /// Each is dropped from `recipe` too, noted, and added to `left_out`.
    async fn render_fitting(
        &self,
        recipe: &mut Recipe,
        prepared: &mut Prepared,
        left_out: &mut Vec<ModelRef>,
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<Generated, ServiceError> {
        loop {
            let error = match self
                .render(prepared, recipe.sampling.seed, &mut *on_progress)
                .await
            {
                Err(ServiceError::Engine(error)) => error,
                done => return done,
            };
            let loras = &mut prepared.request.loras;
            let Some(index) = error
                .unfit_lora()
                .and_then(|path| loras.iter().position(|l| l.path == path))
            else {
                return Err(error.into());
            };
            // Recipe LoRAs and engine LoRAs are in the same order when all are on disk.
            let name = if recipe.loras.len() == loras.len() {
                let lora = recipe.loras.remove(index);
                left_out.push(lora.model.clone());
                lora.model.name
            } else {
                loras[index].path.display().to_string()
            };
            loras.remove(index);
            tracing::info!("LoRA {name} fits nothing in the model; rendering without it");
            prepared.notes.push(format!(
                "Left out the LoRA \"{name}\": it is made for another kind of model and changes nothing here."
            ));
        }
    }

    /// Resolves the recipe's files and builds the engine inputs.
    pub(crate) async fn prepare(
        &self,
        recipe: &Recipe,
        on_scan: impl OnScan,
    ) -> Result<Prepared, ServiceError> {
        let (index, _) = self.refreshed_index(on_scan).await?;
        let resolutions = resolve(recipe, &index);
        let missing = missing(&resolutions);
        if !missing.is_empty() {
            return Err(ServiceError::MissingFiles(missing));
        }
        // Embedding trigger words come from Civitai; without them, file names still work.
        let embedding_hashes = resolutions
            .iter()
            .filter(|r| r.kind == ResourceKind::Embedding)
            .filter_map(|r| r.sha256.clone())
            .collect();
        if let Err(e) = crate::catalog::sync(
            self.civitai(),
            self.downloader(),
            &self.info_cache,
            embedding_hashes,
        )
        .await
        {
            tracing::warn!("embedding info not updated: {e}");
        }
        let mut prepared =
            inputs(recipe, &resolutions, &self.info_cache).ok_or(ServiceError::NoCheckpoint)?;
        let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
        if let Some(path) = self.preview_decoder(family, &index).await {
            prepared.setup.text_parts.push((Part::PreviewDecoder, path));
        }
        Ok(prepared)
    }

    /// The family's tiny preview decoder, fetched quietly the first time
    /// (unless another download is running). Without it previews are rough.
    async fn preview_decoder(&self, family: Option<ModelFamily>, index: &Index) -> Option<PathBuf> {
        let wanted = resolve_extra(family?.preview_decoder()?, index);
        if let Availability::Local(path) = &wanted.availability {
            return Some(path.clone());
        }
        let _one_run = self.download_lock.try_lock().ok()?;
        let fetched = self.fetch(None, &[wanted], &mut |_| {}).await;
        match fetched.ok()?.into_iter().next()?.outcome {
            Outcome::Downloaded(path) => Some(path),
            Outcome::Failed(why) | Outcome::Skipped(why) => {
                tracing::warn!("preview decoder not downloaded: {why}");
                None
            }
        }
    }

    /// Loads the recipe's start picture into the request, if it has one.
    /// Returns how to lay the result back onto it.
    async fn start_from(
        &self,
        recipe: &Recipe,
        prepared: &mut Prepared,
    ) -> Result<Option<Keep>, ServiceError> {
        let Some(input) = recipe.input.clone() else {
            return Ok(None);
        };
        let caps = recipe
            .checkpoint
            .as_ref()
            .and_then(|c| c.family)
            .map(picasso_domain::ModelFamily::capabilities);
        if caps.is_some_and(|c| c.edit) {
            let refs = tokio::task::spawn_blocking(move || source::references(&input))
                .await?
                .map_err(|e| ServiceError::Io(format!("start picture: {e}")))?;
            prepared.request.references = refs;
            return Ok(None);
        }
        let (w, h) = (recipe.sampling.width, recipe.sampling.height);
        let loaded = tokio::task::spawn_blocking(move || source::load(&input, w, h))
            .await?
            .map_err(|e| ServiceError::Io(format!("start picture: {e}")))?;
        let mut init = loaded.init;
        if caps.is_some_and(|c| c.video.is_some()) {
            // A clip starts at the picture and moves on from there.
            init.strength = 1.0;
            init.mask = None;
            prepared.request.init = Some(init);
            end_frame(recipe, prepared).await?;
            voice(recipe, prepared).await?;
            return Ok(None);
        }
        if let Some((w, h)) = loaded.size {
            (prepared.request.width, prepared.request.height) = (w, h);
        }
        let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
        if family == Some(ModelFamily::FluxFill) && init.mask.is_some() {
            // Fill models draw the masked area from scratch.
            init.strength = 1.0;
        }
        prepared.request.init = Some(init);
        Ok(loaded.keep)
    }

    pub(crate) async fn render(
        &self,
        prepared: &Prepared,
        seed: u64,
        mut on_progress: impl FnMut(GenerateProgress),
    ) -> Result<Generated, ServiceError> {
        let mut request = prepared.request.clone();
        request.seed = engine_seed(seed);
        Ok(self
            .gpu()?
            .generate(prepared.setup.clone(), request, |p| {
                if let Some(preview) = &p.preview {
                    tracing::trace!(preview.width, preview.height, step = p.completed, "preview");
                }
                on_progress(GenerateProgress::from(p));
            })
            .await?)
    }

    /// Writes the PNG and tells every front end about it.
    async fn save(&self, recipe: &Recipe, generated: &Generated) -> Result<PathBuf, ServiceError> {
        let recipe_toml = recipe
            .to_toml()
            .map_err(|e| ServiceError::Io(e.to_string()))?;
        self.save_png(
            recipe.sampling.seed,
            generated.image.clone(),
            generated.clip.clone(),
            infotext(recipe),
            recipe_toml,
        )
        .await
    }

    /// Writes a numbered PNG with its generation text into the output folder.
    pub(crate) async fn save_png(
        &self,
        seed: u64,
        image: Image,
        clip: Option<Clip>,
        parameters: String,
        recipe_toml: String,
    ) -> Result<PathBuf, ServiceError> {
        let dir = self.settings().output_dir.clone();
        let h264 = match &clip {
            Some(_) if self.settings().mp4 => {
                crate::generate::h264::load(
                    self.downloader(),
                    &self.settings().cache_dir.join("codecs"),
                )
                .await
            }
            _ => None,
        };
        let path = tokio::task::spawn_blocking(move || {
            let (path, file) = create(&dir, seed)
                .map_err(|e| ServiceError::Io(format!("{}: {e}", dir.display())))?;
            // The clip first, so whoever hears of the picture finds it.
            if let Some(clip) = &clip {
                save_clip(&path, clip, h264)?;
            }
            png::write(file, &image, &parameters, &recipe_toml)
                .map_err(|e| ServiceError::Io(format!("{}: {e}", path.display())))?;
            Ok::<_, ServiceError>(path)
        })
        .await??;
        // Nobody listening is fine.
        let _ = self.generated.send(path.clone());
        Ok(path)
    }
}

/// Loads the picture a clip ends on, when the recipe has one and the model
/// can end on a picture; otherwise says why it's left out.
async fn end_frame(recipe: &Recipe, prepared: &mut Prepared) -> Result<(), ServiceError> {
    let Some(end) = recipe.input.as_ref().and_then(|i| i.end.clone()) else {
        return Ok(());
    };
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
    if !family.is_some_and(ModelFamily::ends_on_picture) {
        let what = family.map_or("this model", ModelFamily::label);
        prepared.notes.push(format!(
            "{what} can't end a clip on a picture; end_image left out"
        ));
        return Ok(());
    }
    let (w, h) = (recipe.sampling.width, recipe.sampling.height);
    let frame = tokio::task::spawn_blocking(move || source::frame(&end, w, h))
        .await?
        .map_err(|e| ServiceError::Io(format!("end picture: {e}")))?;
    prepared.request.end_frame = Some(frame);
    Ok(())
}

/// Loads the voice a speech-to-video model lip-syncs to, when the recipe
/// has one and the model takes one; otherwise says why it's left out.
async fn voice(recipe: &Recipe, prepared: &mut Prepared) -> Result<(), ServiceError> {
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
    let audio = recipe.input.as_ref().and_then(|i| i.audio.clone());
    let takes = family.is_some_and(ModelFamily::takes_audio);
    let Some(audio) = audio else {
        if takes {
            prepared.notes.push(
                "no voice given (input audio): the clip will have no one speaking".to_owned(),
            );
        }
        return Ok(());
    };
    if !takes {
        let what = family.map_or("this model", ModelFamily::label);
        prepared.notes.push(format!(
            "{what} doesn't take a voice; the audio is left out"
        ));
        return Ok(());
    }
    let ffmpeg = crate::generate::sound::ffmpeg();
    let sound = tokio::task::spawn_blocking(move || {
        crate::generate::sound::read(&audio, ffmpeg.as_deref())
    })
    .await?
    .map_err(|e| ServiceError::Io(format!("voice: {e}")))?;
    if let Some(video) = &prepared.request.video {
        let clip = f64::from(video.frames) / f64::from(video.fps.max(1));
        if sound.seconds() + 0.05 < clip {
            prepared.notes.push(format!(
                "the voice is {:.1} s, the clip {clip:.1} s: the rest is silent",
                sound.seconds()
            ));
        }
    }
    prepared.request.audio = Some(sound);
    Ok(())
}

/// Loads the guide picture the ControlNet follows, when the recipe asks and
/// the family has a ControlNet for it; otherwise says why it's left out.
async fn follow_control(recipe: &Recipe, prepared: &mut Prepared) -> Result<(), ServiceError> {
    let Some(control) = recipe.control.clone() else {
        return Ok(());
    };
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family);
    let set = family.and_then(|f| f.capabilities().control);
    let Some(set) = set.filter(|s| s.follows(control.kind)) else {
        let kinds = set.map_or_else(String::new, |s| {
            let names: Vec<_> = s.kinds().map(ControlKind::as_str).collect();
            format!(" (it follows {})", names.join(", "))
        });
        let what = family.map_or("this model", ModelFamily::label);
        prepared.notes.push(format!(
            "{what} has no {} ControlNet{kinds}; left out",
            control.kind
        ));
        return Ok(());
    };
    let (w, h) = (recipe.sampling.width, recipe.sampling.height);
    let (image, kind) = (control.image.clone(), control.kind);
    let (map, note) = tokio::task::spawn_blocking(move || {
        crate::generate::control_map::control_map(&image, kind, w, h)
    })
    .await?
    .map_err(|e| ServiceError::Io(format!("{kind} picture: {e}")))?;
    prepared.notes.extend(note);
    prepared.request.control = Some(ControlHint {
        image: map,
        strength: control.strength,
        kind: set.engine_type(control.kind),
    });
    Ok(())
}

/// A video model makes a clip (its default length unless one is set); any
/// other model makes a picture.
fn settle_video(recipe: &mut Recipe) {
    let Some(family) = recipe.checkpoint.as_ref().and_then(|c| c.family) else {
        return;
    };
    let default = family.capabilities().video;
    recipe.video = default.map(|d| recipe.video.unwrap_or(d));
}

/// The clip saved beside `picture` (its first frame), if there is one.
#[must_use]
pub fn video_path(picture: &std::path::Path) -> Option<PathBuf> {
    VIDEO_EXTENSIONS
        .iter()
        .map(|extension| picture.with_extension(extension))
        .find(|video| video.exists())
}

const VIDEO_EXTENSIONS: [&str; 2] = ["mp4", "gif"];

impl Service {
    /// The frames of a saved clip (MP4 or GIF), for playing in the app. An
    /// MP4 needs the OpenH264 codec, fetched like for saving one.
    pub async fn play(
        &self,
        video: &std::path::Path,
    ) -> Result<crate::generate::playback::Playback, ServiceError> {
        use crate::generate::playback;
        let is_mp4 = video
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));
        let h264 = if is_mp4 {
            let dir = self.settings().cache_dir.join("codecs");
            Some(
                crate::generate::h264::load(self.downloader(), &dir)
                    .await
                    .ok_or_else(|| {
                        ServiceError::Io("the H.264 codec isn't available to play MP4".into())
                    })?,
            )
        } else {
            None
        };
        let video = video.to_path_buf();
        tokio::task::spawn_blocking(move || match h264 {
            Some(h264) => playback::read_mp4(&video, h264),
            None => playback::read_gif(&video),
        })
        .await
        .map_err(|e| ServiceError::Io(e.to_string()))?
        .map_err(ServiceError::Io)
    }
}

/// Saves `clip` beside its first frame: MP4 with the codec, GIF without.
fn save_clip(
    picture: &std::path::Path,
    clip: &Clip,
    h264: Option<openh264::OpenH264API>,
) -> Result<(), ServiceError> {
    let is_mp4 = h264.is_some();
    let (video, written) = if let Some(h264) = h264 {
        let video = picture.with_extension("mp4");
        let written = mp4::write(&video, clip, h264);
        (video, written)
    } else {
        let video = picture.with_extension("gif");
        let written = crate::generate::gif::write(&video, clip);
        (video, written)
    };
    written.map_err(|e| ServiceError::Io(format!("{}: {e}", video.display())))?;
    if let Some(audio) = &clip.audio {
        save_sound(picture, &video, audio, is_mp4)?;
    }
    Ok(())
}

/// A clip's soundtrack: a WAV beside it, and inside the MP4 when ffmpeg is
/// installed (the WAV then goes).
fn save_sound(
    picture: &std::path::Path,
    video: &std::path::Path,
    audio: &picasso_engine::Audio,
    is_mp4: bool,
) -> Result<(), ServiceError> {
    use crate::generate::sound;
    let wav = picture.with_extension("wav");
    sound::write_wav(&wav, audio).map_err(ServiceError::Io)?;
    if let Some(ffmpeg) = sound::ffmpeg().filter(|_| is_mp4) {
        match sound::mux(&ffmpeg, video, &wav) {
            Ok(()) => {
                let _ = std::fs::remove_file(&wav);
            }
            Err(e) => tracing::warn!("{e}; the sound stays beside it as WAV"),
        }
    }
    Ok(())
}

/// Seeds above `i64::MAX` keep their low 63 bits; such seeds are rare.
fn engine_seed(seed: u64) -> i64 {
    i64::try_from(seed).unwrap_or_else(|_| i64::try_from(seed & (u64::MAX >> 1)).unwrap_or(0))
}
