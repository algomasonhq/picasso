//! Text to image renders that need sd.cpp features only DGL scripts reach
//! (IP-Adapter, PhotoMaker): the script is built from the prepared request,
//! so the result matches an ordinary render apart from the added guidance.

mod look;
mod person;

use std::fmt::Write as _;

use picasso_domain::{Look, ModelFamily, Part, Person, Recipe};
use picasso_engine::{Checkpoint, Generated, ImageRequest, ModelSetup};

use crate::error::ServiceError;
use crate::generate::GenerateProgress;
use crate::render::Prepared;
use crate::restore::path_text;
use crate::service::Service;

/// What guides a scripted render besides the prompt.
pub(crate) enum Guide {
    Look(Look),
    Person(Person),
}

impl Guide {
    const fn name(&self) -> &'static str {
        match self {
            Self::Look(_) => "Borrowing a look",
            Self::Person(_) => "Drawing a person",
        }
    }
}

impl Service {
    pub(crate) async fn render_guided(
        &self,
        prepared: &Prepared,
        family: ModelFamily,
        guide: &Guide,
        on_progress: &mut impl FnMut(GenerateProgress),
    ) -> Result<Generated, ServiceError> {
        match guide {
            Guide::Look(look) => self.render_look(prepared, family, look, on_progress).await,
            Guide::Person(person) => {
                self.render_person(prepared, family, person, on_progress)
                    .await
            }
        }
    }
}

/// The guide to render with, when the recipe has one this model can use:
/// text to image with a family that has it. A guide that can't be used is
/// dropped from the recipe with a note, as are the parts scripts leave out.
pub(crate) fn guided(recipe: &mut Recipe, prepared: &mut Prepared) -> Option<(ModelFamily, Guide)> {
    let family = recipe.checkpoint.as_ref().and_then(|c| c.family)?;
    let caps = family.capabilities();
    let guide = match (recipe.person.clone(), recipe.look.clone()) {
        (Some(person), look) => {
            if look.is_some() {
                recipe.look = None;
                prepared.notes.push(
                    "Drawing a person and borrowing a look don't mix; the look is left out.".into(),
                );
            }
            (caps.person.is_some(), Guide::Person(person), "SDXL")
        }
        (None, Some(look)) => (caps.look.is_some(), Guide::Look(look), "SD 1.5 and SDXL"),
        (None, None) => return None,
    };
    let (fits, guide, families) = guide;
    let plain = recipe.input.is_none() && recipe.control.is_none();
    if !(fits && plain) {
        let name = guide.name();
        prepared.notes.push(if fits {
            format!("{name} works for text to image only; left out.")
        } else {
            format!("{name} works with {families} models; left out.")
        });
        recipe.look = None;
        recipe.person = None;
        return None;
    }
    let mut dropped = Vec::new();
    if !prepared.setup.embeddings.is_empty() {
        dropped.push("embeddings");
    }
    if prepared.request.hires.take().is_some() {
        dropped.push("the hires pass");
    }
    if !dropped.is_empty() {
        prepared.notes.push(format!(
            "{}: {} are left out.",
            guide.name(),
            dropped.join(" and ")
        ));
    }
    Some((family, guide))
}

/// A DGL script being written: `var` literals and `main`'s body.
struct Script {
    vars: String,
    body: String,
    family: &'static str,
    rng: &'static str,
}

impl Script {
    /// Starts `fn main(params)` with `model`, `text` (LoRAs applied) and
    /// `vae` bound.
    fn new(
        setup: &ModelSetup,
        family: ModelFamily,
        request: &ImageRequest,
        params: &str,
    ) -> Result<Self, ServiceError> {
        let family = if family == ModelFamily::Sdxl {
            "sdxl"
        } else {
            "sd1"
        };
        let checkpoint = match &setup.checkpoint {
            Checkpoint::Full(path) | Checkpoint::DiffusionOnly(path) => path,
        };
        let mut script = Self {
            vars: String::from("var {\n"),
            body: format!("fn main({params}) {{\n"),
            family,
            rng: setup.rng.as_str(),
        };
        script.var("checkpoint", &path_text(checkpoint)?);
        script.var(
            "vae_path",
            &path_text(setup.vae.as_deref().unwrap_or(checkpoint))?,
        );
        script.line(&format!(
            "model_0 = load_unet(checkpoint, family = \"{family}\")"
        ));
        script.line(&format!(
            "text_0 = load_text_encoder(checkpoint, family = \"{family}\")"
        ));
        // Bindings are immutable: each LoRA makes the next model and encoder.
        for (i, lora) in request.loras.iter().enumerate() {
            let next = i + 1;
            let w = lora.weight;
            script.var(&format!("lora_{i}_path"), &path_text(&lora.path)?);
            script.line(&format!("lora_{i} = load_lora(lora_{i}_path)"));
            script.line(&format!(
                "model_{next} = apply_lora(model_{i}, lora_{i}, weight = {w})"
            ));
            script.line(&format!(
                "text_{next} = apply_lora(text_{i}, lora_{i}, weight = {w})"
            ));
        }
        let last = request.loras.len();
        script.line(&format!("model = model_{last}"));
        script.line(&format!("text = text_{last}"));
        // SDXL's VAE overflows in half precision without the scale.
        let scale = if family == "sdxl" {
            ", conv_scale = 0.03125"
        } else {
            ""
        };
        script.line(&format!(
            "vae = load_vae(vae_path, family = \"{family}\"{scale})"
        ));
        Ok(script)
    }

    /// A string literal in `var` (resource paths must be literals).
    fn var(&mut self, name: &str, value: &str) {
        let literal = serde_json::to_string(value).unwrap_or_default();
        let _ = writeln!(self.vars, "    {name} = {literal}");
    }

    fn line(&mut self, line: &str) {
        let _ = writeln!(self.body, "    {line}");
    }

    /// `encode_prompt` with the request's size and clip skip.
    fn encode(request: &ImageRequest, prompt: &str) -> String {
        format!(
            "encode_prompt(text, {prompt}, width = {}, height = {}, clip_skip = {})",
            request.width,
            request.height,
            request.clip_skip.map_or(-1, i64::from)
        )
    }

    /// Samples with the predictors bound to `positive` and `negative`,
    /// decodes, and returns the finished script.
    fn finish(mut self, request: &ImageRequest) -> String {
        let (w, h) = (request.width, request.height);
        self.line(&format!(
            "guided = cfg(positive, negative, scale = {})",
            request.cfg.unwrap_or(7.0)
        ));
        self.line(&format!(
            "base = tensor::zeros(latent_shape(vae, width = {w}, height = {h}))"
        ));
        self.line(&format!(
            "sigmas = make_sigmas(guided, latent = base, scheduler = \"{}\", steps = {})",
            request.scheduler.map_or("discrete", |s| s.as_str()),
            request.steps
        ));
        self.line(&format!(
            "rng = make_rng(\"{}\", seed = {})",
            self.rng, request.seed
        ));
        self.line("start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])");
        self.line(&format!(
            "latent = sample(start, sigmas, predict = guided, method = \"{}\", rng = rng)",
            request.sampler.as_str()
        ));
        self.line("return { image = vae_decode(vae, unet_to_vae_latents(vae, latent)) }");
        format!("{}}}\n\n{}}}\n", self.vars, self.body)
    }
}

/// The path of an extra file the setup carries for `part`.
fn part_path(setup: &ModelSetup, part: Part) -> Result<String, ServiceError> {
    let (_, path) = setup
        .text_parts
        .iter()
        .find(|(p, _)| *p == part)
        .ok_or(ServiceError::NoCheckpoint)?;
    path_text(path)
}

#[cfg(test)]
mod test_support {
    use picasso_domain::{Rng, Sampler, Scheduler};
    use picasso_engine::{Checkpoint, ImageRequest, Lora, ModelSetup};

    pub fn request() -> ImageRequest {
        ImageRequest {
            prompt: "a fox".into(),
            negative: "blurry".into(),
            width: 1024,
            height: 1024,
            seed: 42,
            steps: 25,
            sampler: picasso_domain::Sampler::DpmPp2m,
            scheduler: Some(Scheduler::Karras),
            cfg: Some(6.0),
            guidance: None,
            clip_skip: Some(2),
            loras: vec![Lora {
                path: "loras/a \"b\".safetensors".into(),
                weight: 0.7,
            }],
            hires: None,
            init: None,
            references: Vec::new(),
            video: None,
            control: None,
            end_frame: None,
            audio: None,
            flow_shift: None,
        }
    }

    pub fn setup(parts: Vec<(picasso_domain::Part, std::path::PathBuf)>) -> ModelSetup {
        let _ = Sampler::Euler;
        ModelSetup {
            checkpoint: Checkpoint::Full("sdxl.safetensors".into()),
            vae: None,
            text_parts: parts,
            embeddings: Vec::new(),
            rng: Rng::Cuda,
            device: None,
        }
    }

    pub fn picture() -> picasso_engine::Image {
        picasso_engine::Image {
            width: 64,
            height: 64,
            channels: 3,
            pixels: vec![0; 64 * 64 * 3],
        }
    }
}
