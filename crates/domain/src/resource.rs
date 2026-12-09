//! References from a recipe to model files.

use serde::{Deserialize, Serialize};

use crate::family::ModelFamily;
use crate::sha256::Sha256;
use crate::string_enum::string_enum;

/// File extensions that hold model weights.
pub const MODEL_EXTENSIONS: &[&str] = &["safetensors", "sft", "ckpt", "pt", "pth", "bin", "gguf"];

/// A file name without its model-file extension; other dots belong to the
/// name (`sample-base-v1.0`).
#[must_use]
pub fn model_file_stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, ext)) if MODEL_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)) => stem,
        _ => name,
    }
}

string_enum! {
    /// What a model file is used for.
    pub enum ResourceKind {
        /// Full model.
        Checkpoint => "checkpoint",
        /// LoRA / `LyCORIS` add-on.
        Lora => "lora",
        /// Textual-inversion embedding.
        Embedding => "embedding",
        /// Standalone VAE.
        Vae => "vae",
        /// Text encoder some families need besides the checkpoint (CLIP-L, T5-XXL).
        TextEncoder => "text_encoder",
        /// Image upscaler (ESRGAN and friends).
        Upscaler => "upscaler",
        /// ControlNet: guides a picture by another (outlines, pose, …).
        ControlNet => "controlnet",
        /// IP-Adapter: borrows the look of a picture.
        IpAdapter => "ip_adapter",
        /// PhotoMaker: draws the person in given portraits.
        PhotoMaker => "photomaker",
    }
}

/// A model file referenced by a recipe. `sha256` is the identity; the rest is
/// for display and lookups. A reference without `sha256` is unresolved.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelRef {
    /// Display name.
    pub name: String,
    /// File identity; `None` if it could not be determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// Civitai model-version id, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub civitai_version_id: Option<u64>,
    /// Architecture family, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<ModelFamily>,
}

impl ModelRef {
    /// A reference known only by name.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            sha256: None,
            civitai_version_id: None,
            family: None,
        }
    }
}

/// A LoRA reference with its strength.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraRef {
    /// The file.
    #[serde(flatten)]
    pub model: ModelRef,
    /// Strength, usually 0.0–1.5.
    pub weight: f64,
    /// Trigger words the app inserted into the prompt (removed again with the LoRA).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers_added: Vec<String>,
}
