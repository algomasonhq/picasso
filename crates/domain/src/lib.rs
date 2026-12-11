//! Recipe, resources, model families and capability rules. Pure, no I/O.

mod capabilities;
mod control;
mod extra_file;
mod family;
mod infotext;
mod mask_shape;
mod recipe;
mod recipe_edit;
mod resource;
mod sampling;
mod sha256;
mod starter;
mod string_enum;
mod tuning;
mod upscaler;
mod validate;

pub use capabilities::{Capabilities, Defaults, Size};
pub use control::{Control, ControlKind, ControlSet};
pub use extra_file::{ExtraFile, ExtraSpec, FIT_MARGIN, HfFile, Part};
pub use family::ModelFamily;
pub use infotext::{infotext, sampler_label, scheduler_label};
pub use mask_shape::{MaskShape, Side};
pub use recipe::{
    Batch, Extend, Hires, InputImage, Look, Person, Prompt, RECIPE_VERSION, Recipe,
    RecipeFormatError, Sampling, Source, SourceKind, Tool, Video,
};
pub use recipe_edit::LoraMatchError;
pub use resource::{LoraRef, MODEL_EXTENSIONS, ModelRef, ResourceKind, model_file_stem};
pub use sampling::{Rng, Sampler, Scheduler};
pub use sha256::{AUTO_V2_LEN, InvalidSha256, Sha256};
pub use string_enum::UnknownName;
pub use tuning::{Tuning, shape_label, size_choices, size_for};
pub use upscaler::{
    ANIME_UPSCALER, HiresUpscaler, PHOTO_UPSCALER, hires_upscaler, upscaler_for, upscaler_name,
};
pub use validate::{SIDE_MULTIPLE, SIDE_RANGE, Validated, ValidationError, Warning, validate};
