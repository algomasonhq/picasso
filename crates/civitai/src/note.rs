//! Things an import could not do exactly, reported to the user.

use picasso_domain::{ResourceKind, ValidationError};

/// A non-fatal import finding, shown to the user as one line.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ImportNote {
    /// No exact sd.cpp equivalent for the sampler.
    #[error("sampler \"{original}\" isn't available; using {used}")]
    SamplerApproximated {
        /// Name in the metadata.
        original: String,
        /// sd.cpp sampler (and scheduler) used instead.
        used: String,
    },
    /// Resource of a type we don't use (e.g. ControlNet).
    #[error("resource type \"{0}\" isn't supported and was skipped")]
    UnsupportedResourceType(String),
    /// Civitai doesn't know the file.
    #[error("{kind} \"{name}\" wasn't found on Civitai")]
    NotOnCivitai {
        /// Resource kind.
        kind: ResourceKind,
        /// Name or hash.
        name: String,
    },
    /// The lookup itself failed (network, server).
    #[error("{kind} \"{name}\" couldn't be looked up: {error}")]
    LookupFailed {
        /// Resource kind.
        kind: ResourceKind,
        /// Name or hash.
        name: String,
        /// Error text.
        error: String,
    },
    /// A setting was missing and a default was used.
    #[error("{0} not in the metadata; using a default")]
    MissingSetting(&'static str),
    /// The metadata has no readable prompt (e.g. a ComfyUI workflow that builds it).
    #[error(
        "no prompt in the metadata (the workflow builds it in a way Picasso can't read); write one"
    )]
    NoPrompt,
    /// The uploader removed the prompt and settings; only the models are known.
    #[error(
        "the uploader didn't share the prompt or settings: the models are theirs, the settings are the checkpoint's usual ones; write a prompt"
    )]
    NoSettings,
    /// No checkpoint could be identified.
    #[error("no checkpoint found in the metadata; pick one")]
    NoCheckpoint,
    /// More than one checkpoint listed (e.g. a refiner).
    #[error("extra checkpoint \"{0}\" ignored (only one is used)")]
    ExtraCheckpoint(String),
    /// The checkpoint's architecture isn't supported yet.
    #[error("base model \"{0}\" isn't supported yet")]
    UnsupportedBaseModel(String),
    /// An extra-network tag A1111 removes from the prompt without loading anything.
    #[error("{0} ignored, as A1111 does: it loads only lower-case <lora:…> and <lyco:…> tags")]
    TagSkipped(String),
    /// The image doesn't say how strong its LoRAs were.
    #[error(
        "the image doesn't say how strong its LoRAs were: those without a weight are set to {0}; move them to taste"
    )]
    LoraWeightsGuessed(f64),
    /// Known not to reproduce exactly; the reason says why.
    #[error("expect the same idea, not the same picture: {0}")]
    Approximate(&'static str),
    /// The recipe still needs a fix only the user can make.
    #[error("recipe needs attention: {0}")]
    Invalid(ValidationError),
}
