//! Command-line arguments.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use picasso_service::domain::{
    Control, ControlKind, Extend, InputImage, Look, MaskShape, Person, ResourceKind, Rng, Sampler,
    Scheduler, Size,
};
use picasso_service::{RecipeChanges, SeedChoice};

/// Generate images from Civitai recipes or your own, on your GPU.
#[derive(Debug, Parser)]
#[command(name = "picasso", version, about)]
pub struct Cli {
    /// Config file (default: ~/.config/picasso/config.toml).
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// What to do; without one, the window opens.
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// What to do.
#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)] // parsed once per run
pub enum Command {
    /// Import a Civitai image's settings and files as a recipe.
    Import {
        /// Image link, e.g. https://civitai.com/images/<id> (.com, .red or .green).
        url: String,
        /// Where to save the recipe (default: ./recipe-<image id>.toml).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Overwrite the output file if it exists.
        #[arg(long)]
        force: bool,
    },
    /// Import the settings of a PNG made by Picasso as a recipe.
    ImportPng {
        /// PNG file.
        png: PathBuf,
        /// Where to save the recipe (default: ./<png name>.toml).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Overwrite the output file if it exists.
        #[arg(long)]
        force: bool,
    },
    /// Render a recipe on the GPU. Images go to the output folder (see `picasso settings`).
    Generate {
        /// Recipe file(s); rendered in order with the model kept loaded.
        #[arg(required = true)]
        recipes: Vec<PathBuf>,
        #[command(flatten)]
        overrides: Overrides,
        /// Images to make; each uses the next seed.
        #[arg(short = 'n', long, default_value_t = 1)]
        count: u32,
        /// Save the recipe as changed by the options above.
        #[arg(long, value_name = "RECIPE")]
        save: Option<PathBuf>,
        /// Also copy the image here (one image only).
        #[arg(short, long, value_name = "PNG")]
        output: Option<PathBuf>,
    },
    /// Make a picture bigger. Saved as a new PNG in the output folder.
    Upscale {
        /// The picture (a Picasso PNG keeps its recipe).
        image: PathBuf,
        /// 2 or 4.
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(2..=4))]
        scale: u32,
        /// Also redraw lightly with the picture's own recipe, for new detail.
        #[arg(long)]
        detail: bool,
        /// Restore with SeedVR2 instead: fixes blur, noise and lost detail on
        /// any picture (bigger download, slower).
        #[arg(long, conflicts_with = "detail")]
        restore: bool,
        /// Also copy the result here.
        #[arg(short, long, value_name = "PNG")]
        output: Option<PathBuf>,
    },
    /// Show which files a recipe needs and whether they are on disk.
    Resolve {
        /// Recipe file.
        recipe: PathBuf,
    },
    /// Download the files a recipe is missing (resumes interrupted downloads).
    Download {
        /// Recipe file.
        recipe: PathBuf,
    },
    /// Render a small test with one model of each family on disk, to catch a
    /// family an sd.cpp update broke. Fails when any family does.
    Check {
        /// Only this family (repeatable), e.g. `sdxl` (see `picasso models`).
        #[arg(long)]
        family: Vec<String>,
        /// Steps per test, at most.
        #[arg(long, default_value_t = 8)]
        steps: u32,
    },
    /// List local models (names, families and trigger words from Civitai).
    Models {
        /// Only this kind: checkpoint, lora, embedding or vae.
        #[arg(long)]
        kind: Option<ResourceKind>,
        /// Only models that fit this recipe's checkpoint family.
        #[arg(long, value_name = "RECIPE")]
        compatible_with: Option<PathBuf>,
    },
    /// Show settings, or change them.
    Settings {
        /// New models folder (holds checkpoints/, loras/, embeddings/, vae/, text_encoders/).
        #[arg(long, value_name = "PATH")]
        models_dir: Option<PathBuf>,
        /// Civitai API token (civitai.com → Account settings → API keys); "" removes it.
        #[arg(long, value_name = "TOKEN")]
        civitai_token: Option<String>,
        /// Hugging Face token (huggingface.co → Settings → Access Tokens); "" removes it.
        #[arg(long, value_name = "TOKEN")]
        hf_token: Option<String>,
        /// Which card renders: auto, a card number (as listed below), both or split.
        #[arg(long, value_name = "CARD")]
        gpu: Option<String>,
        /// GB a card always leaves free for other programs, e.g. `1=8` (repeatable).
        #[arg(long, value_name = "CARD=GB")]
        keep_free: Vec<String>,
    },
    /// Re-index the model folders.
    Scan,
    /// Serve the tools to LLM clients over MCP (stdio unless --http).
    Mcp {
        /// Serve streamable HTTP at http://ADDR/mcp instead (default 127.0.0.1:7861).
        #[arg(long, value_name = "ADDR", num_args = 0..=1, default_missing_value = "127.0.0.1:7861")]
        http: Option<std::net::SocketAddr>,
    },
}

/// Changes to a recipe for one `generate` run; the file stays as it is.
#[derive(Debug, Default, clap::Args)]
pub struct Overrides {
    /// Seed number, or "random".
    #[arg(long)]
    pub seed: Option<SeedChoice>,
    /// Prompt text.
    #[arg(long)]
    pub prompt: Option<String>,
    /// Negative prompt text.
    #[arg(long)]
    pub negative: Option<String>,
    #[arg(long)]
    pub steps: Option<u32>,
    #[arg(long)]
    pub cfg: Option<f64>,
    /// Distilled guidance (Flux).
    #[arg(long)]
    pub guidance: Option<f64>,
    #[arg(long)]
    pub sampler: Option<Sampler>,
    #[arg(long)]
    pub scheduler: Option<Scheduler>,
    /// Noise generator: cuda (A1111, Forge, Civitai SD 1.x) or cpu (ComfyUI, Civitai otherwise).
    #[arg(long)]
    pub rng: Option<Rng>,
    /// Image size, e.g. 832x1216.
    #[arg(long, value_name = "WxH")]
    pub size: Option<Size>,
    /// Another local checkpoint (file name, Civitai name, part of either, or hash).
    /// Add-ons made for another family are removed.
    #[arg(long, value_name = "NAME")]
    pub checkpoint: Option<String>,
    /// Add a local LoRA or change its weight, e.g. `--lora booster:0.6` (repeatable).
    #[arg(long, value_name = "NAME[:WEIGHT]")]
    pub lora: Vec<String>,
    /// Remove a LoRA from the recipe (repeatable).
    #[arg(long, value_name = "NAME")]
    pub no_lora: Vec<String>,
    /// Start from this picture instead of noise (image to image). The size
    /// follows its shape unless --size is given.
    #[arg(long, value_name = "IMAGE")]
    pub input: Option<PathBuf>,
    /// How much of the start picture may change, 0–1 (default 0.75; 1 with --extend).
    #[arg(long, requires = "input")]
    pub strength: Option<f64>,
    /// Inpaint: repaint only where this black-and-white picture is white.
    #[arg(long, value_name = "IMAGE", requires = "input")]
    pub mask: Option<PathBuf>,
    /// Inpaint an area described instead of painted (repeatable, added
    /// together): box:X,Y,W,H or ellipse:X,Y,W,H as shares 0–1 of the
    /// picture, or a side: left, right:0.3, top half, bottom third.
    #[arg(long, value_name = "SHAPE", requires = "input")]
    pub mask_shape: Vec<MaskShape>,
    /// Inpaint everything except the mask.
    #[arg(long, requires = "input")]
    pub mask_invert: bool,
    /// Width in pixels of the band where the new picture fades into the old
    /// (default: from the mask's size).
    #[arg(long, value_name = "PIXELS", requires = "input")]
    pub mask_feather: Option<u32>,
    /// Edit models: another picture the prompt can refer to (repeatable).
    #[arg(long, value_name = "IMAGE", requires = "input")]
    pub reference: Vec<PathBuf>,
    /// Outpaint: add pixels around the picture, e.g. 256 or LEFT,RIGHT,TOP,BOTTOM.
    #[arg(long, value_name = "PIXELS", requires = "input")]
    pub extend: Option<Extend>,
    /// Follow this picture's layout (ControlNet; SD 1.5, SDXL, Z-Image).
    /// With the default --control-type outlines any picture works.
    #[arg(long, value_name = "IMAGE", alias = "outlines")]
    pub control: Option<PathBuf>,
    /// What the control picture shows: outlines (default), lineart,
    /// softedge, scribble, lines, depth, pose, normal, segment, tile.
    #[arg(long, value_name = "KIND", requires = "control")]
    pub control_type: Option<ControlKind>,
    /// How closely to follow it, 0–1 (default 0.8).
    #[arg(long, requires = "control", alias = "outline-strength")]
    pub control_strength: Option<f64>,
    /// Borrow this picture's look: style, colours, subject (IP-Adapter;
    /// SD 1.5 and SDXL models, text to image).
    #[arg(long, value_name = "IMAGE")]
    pub look: Option<PathBuf>,
    /// How strongly to borrow the look, 0–1 (default 0.6).
    #[arg(long, requires = "look")]
    pub look_strength: Option<f64>,
    /// Draw the person in this portrait (PhotoMaker; SDXL models, text to
    /// image). Repeat for up to 4 portraits of the same person.
    #[arg(long, value_name = "IMAGE")]
    pub person: Vec<PathBuf>,
}

impl Overrides {
    /// The overrides as service changes.
    pub fn changes(&self) -> RecipeChanges {
        RecipeChanges {
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            seed: self.seed,
            steps: self.steps,
            cfg: self.cfg,
            guidance: self.guidance,
            sampler: self.sampler,
            scheduler: self.scheduler,
            rng: self.rng,
            size: self.size,
            checkpoint: self.checkpoint.clone(),
            loras: self.lora.iter().map(|a| lora_arg(a)).collect(),
            remove_loras: self.no_lora.clone(),
            input: self.input_image(),
            control: self.control.clone().map(|image| Control {
                image,
                kind: self.control_type.unwrap_or_default(),
                strength: self
                    .control_strength
                    .unwrap_or(Control::STRENGTH)
                    .clamp(0.0, 1.0),
            }),
            look: self.look.clone().map(|image| Look {
                image,
                strength: self.look_strength.unwrap_or(Look::STRENGTH).clamp(0.0, 1.0),
            }),
            person: (!self.person.is_empty()).then(|| Person {
                images: self.person.clone(),
            }),
        }
    }

    fn input_image(&self) -> Option<InputImage> {
        let path = self.input.clone()?;
        let usual = if self.extend.is_some() {
            InputImage::EXTEND_STRENGTH
        } else {
            InputImage::STRENGTH
        };
        Some(InputImage {
            path,
            strength: self.strength.unwrap_or(usual).clamp(0.0, 1.0),
            mask: self.mask.clone(),
            extend: self.extend,
            references: self.reference.clone(),
            shapes: self.mask_shape.clone(),
            invert: self.mask_invert,
            feather: self.mask_feather,
            end: None,
            audio: None,
        })
    }
}

/// `name:0.6` → (`name`, 0.6); no weight = 1.0.
fn lora_arg(arg: &str) -> (String, f64) {
    arg.rsplit_once(':')
        .and_then(|(name, w)| Some((name.to_owned(), w.trim().parse().ok()?)))
        .unwrap_or_else(|| (arg.to_owned(), 1.0))
}

#[cfg(test)]
mod tests {
    use super::lora_arg;

    #[test]
    fn splits_lora_weight() {
        let pair = |n: &str, w| (n.to_owned(), w);
        assert_eq!(lora_arg("booster:0.6"), pair("booster", 0.6));
        assert_eq!(lora_arg("booster"), pair("booster", 1.0));
        assert_eq!(lora_arg("Anima/SDXL: v4"), pair("Anima/SDXL: v4", 1.0));
    }
}
