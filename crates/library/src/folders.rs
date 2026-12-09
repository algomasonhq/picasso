//! Where model files live, per kind. Several folders per kind are allowed, so
//! existing A1111 / ComfyUI folders can be reused as they are.

use std::path::{Path, PathBuf};

use picasso_domain::ResourceKind;
use serde::{Deserialize, Serialize};

/// Model folders by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFolders {
    #[serde(default)]
    pub checkpoint: Vec<PathBuf>,
    #[serde(default)]
    pub lora: Vec<PathBuf>,
    #[serde(default)]
    pub embedding: Vec<PathBuf>,
    #[serde(default)]
    pub vae: Vec<PathBuf>,
    #[serde(default)]
    pub text_encoder: Vec<PathBuf>,
    #[serde(default)]
    pub upscaler: Vec<PathBuf>,
    #[serde(default)]
    pub controlnet: Vec<PathBuf>,
    #[serde(default)]
    pub ipadapter: Vec<PathBuf>,
    #[serde(default)]
    pub photomaker: Vec<PathBuf>,
}

impl ModelFolders {
    /// Folders for one kind.
    #[must_use]
    pub fn for_kind(&self, kind: ResourceKind) -> &[PathBuf] {
        match kind {
            ResourceKind::Checkpoint => &self.checkpoint,
            ResourceKind::Lora => &self.lora,
            ResourceKind::Embedding => &self.embedding,
            ResourceKind::Vae => &self.vae,
            ResourceKind::TextEncoder => &self.text_encoder,
            ResourceKind::Upscaler => &self.upscaler,
            ResourceKind::ControlNet => &self.controlnet,
            ResourceKind::IpAdapter => &self.ipadapter,
            ResourceKind::PhotoMaker => &self.photomaker,
        }
    }

    /// The standard layout under one models folder (ComfyUI's names), so an
    /// existing ComfyUI `models/` folder works as is.
    #[must_use]
    pub fn under(root: &Path) -> Self {
        let mut folders = Self::default();
        for kind in ResourceKind::ALL {
            folders
                .for_kind_mut(*kind)
                .push(root.join(subfolder(*kind)));
        }
        folders
    }

    /// These folders, then `extra`'s. Downloads go to the first folder of a kind.
    #[must_use]
    pub fn then(mut self, extra: &Self) -> Self {
        for kind in ResourceKind::ALL {
            let more = extra.for_kind(*kind).iter().cloned();
            self.for_kind_mut(*kind).extend(more);
        }
        self
    }

    /// Every folder, mutably (e.g. to expand `~`).
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut PathBuf> {
        [
            &mut self.checkpoint,
            &mut self.lora,
            &mut self.embedding,
            &mut self.vae,
            &mut self.text_encoder,
            &mut self.upscaler,
        ]
        .into_iter()
        .flatten()
    }

    fn for_kind_mut(&mut self, kind: ResourceKind) -> &mut Vec<PathBuf> {
        match kind {
            ResourceKind::Checkpoint => &mut self.checkpoint,
            ResourceKind::Lora => &mut self.lora,
            ResourceKind::Embedding => &mut self.embedding,
            ResourceKind::Vae => &mut self.vae,
            ResourceKind::TextEncoder => &mut self.text_encoder,
            ResourceKind::Upscaler => &mut self.upscaler,
            ResourceKind::ControlNet => &mut self.controlnet,
            ResourceKind::IpAdapter => &mut self.ipadapter,
            ResourceKind::PhotoMaker => &mut self.photomaker,
        }
    }

    /// Every (kind, folder) pair.
    pub fn iter(&self) -> impl Iterator<Item = (ResourceKind, &PathBuf)> {
        ResourceKind::ALL
            .iter()
            .flat_map(move |kind| self.for_kind(*kind).iter().map(move |p| (*kind, p)))
    }
}

/// Subfolder of the models folder for a kind (ComfyUI's names).
#[must_use]
pub const fn subfolder(kind: ResourceKind) -> &'static str {
    match kind {
        ResourceKind::Checkpoint => "checkpoints",
        ResourceKind::Lora => "loras",
        ResourceKind::Embedding => "embeddings",
        ResourceKind::Vae => "vae",
        ResourceKind::TextEncoder => "text_encoders",
        ResourceKind::Upscaler => "upscale_models",
        ResourceKind::ControlNet => "controlnet",
        ResourceKind::IpAdapter => "ipadapter",
        ResourceKind::PhotoMaker => "photomaker",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_folders_come_first_then_extras() {
        let extra = ModelFolders {
            lora: vec!["/more/loras".into()],
            ..ModelFolders::default()
        };
        let folders = ModelFolders::under(Path::new("/m")).then(&extra);
        assert_eq!(
            folders.lora,
            [PathBuf::from("/m/loras"), PathBuf::from("/more/loras")]
        );
        assert_eq!(folders.text_encoder, [PathBuf::from("/m/text_encoders")]);
    }
}
