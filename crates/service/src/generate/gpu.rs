//! Which cards render.

use picasso_engine::GpuInfo;

/// The GPU setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gpu {
    /// The card with the most free memory (other programs may be using
    /// the bigger one).
    #[default]
    Auto,
    /// One card, by its position in [`picasso_engine::gpus`].
    Card(usize),
    /// Every card, each with its own copy of the model, rendering in parallel.
    Both,
    /// One model spread over every card (diffusion model and text encoder
    /// split by layers): for models too big for one card. One image at a time.
    Split,
}

impl Gpu {
    /// sd.cpp backends to start a worker on, one per worker; `[None]` lets
    /// sd.cpp choose (no GPU listed).
    #[must_use]
    pub fn devices(self, gpus: &[GpuInfo]) -> Vec<Option<String>> {
        let biggest = roomiest(gpus);
        if self == Self::Split && gpus.len() > 1 {
            return vec![Some(split(gpus))];
        }
        let picked: Vec<&GpuInfo> = match self {
            Self::Auto => biggest.into_iter().collect(),
            // A card that's gone (unplugged, renumbered) falls back to auto.
            Self::Card(i) => gpus.get(i).or(biggest).into_iter().collect(),
            Self::Both | Self::Split => gpus.iter().collect(),
        };
        if picked.is_empty() {
            return vec![None];
        }
        picked
            .into_iter()
            .map(|g| Some(g.backend.clone()))
            .collect()
    }
}

impl Gpu {
    /// Memory of the card a model must fit on: the smallest card in use,
    /// or every card together when one model is split over them; `None`
    /// with no card.
    #[must_use]
    pub fn memory(self, gpus: &[GpuInfo]) -> Option<u64> {
        let biggest = roomiest(gpus).map(|g| g.memory);
        match self {
            Self::Auto => biggest,
            Self::Card(i) => gpus.get(i).map(|g| g.memory).or(biggest),
            Self::Both => gpus.iter().map(|g| g.memory).min(),
            Self::Split => Some(gpus.iter().map(|g| g.memory).sum()).filter(|&m| m > 0),
        }
    }
}

/// The card with the most free memory; the bigger one when even.
fn roomiest(gpus: &[GpuInfo]) -> Option<&GpuInfo> {
    gpus.iter().max_by_key(|g| (g.free, g.memory))
}

/// `diffusion=cuda1&cuda0`: the diffusion model's layers spread over the
/// cards, biggest first (it holds the inputs). sd.cpp's auto-fit places the
/// text encoders and VAE, on another card when they don't fit. Splitting the
/// text encoder too crashes in sd.cpp (SDXL CLIP: illegal memory access).
fn split(gpus: &[GpuInfo]) -> String {
    let mut by_memory: Vec<&GpuInfo> = gpus.iter().collect();
    by_memory.sort_by_key(|g| std::cmp::Reverse(g.memory));
    let all: Vec<&str> = by_memory.iter().map(|g| g.backend.as_str()).collect();
    let list = all.join("&");
    format!("diffusion={list}")
}

/// Whether a worker's backend string uses `backend` (`cuda0`).
#[must_use]
pub fn uses(device: &str, backend: &str) -> bool {
    device.split([',', '=', '&']).any(|part| part == backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(backend: &str, gib: u64) -> GpuInfo {
        GpuInfo {
            backend: backend.into(),
            name: backend.into(),
            memory: gib << 30,
            free: gib << 30,
            pci_bus: String::new(),
        }
    }

    #[test]
    fn auto_avoids_a_card_another_program_fills() {
        let mut gpus = [gpu("cuda0", 32), gpu("cuda1", 24)];
        gpus[0].free = 1 << 30;
        assert_eq!(Gpu::Auto.devices(&gpus), [Some("cuda1".to_owned())]);
        assert_eq!(Gpu::Auto.memory(&gpus), Some(24 << 30));
    }

    #[test]
    fn picks_devices() {
        let gpus = [gpu("cuda0", 24), gpu("cuda1", 32)];
        assert_eq!(Gpu::Auto.devices(&gpus), [Some("cuda1".to_owned())]);
        assert_eq!(Gpu::Card(0).devices(&gpus), [Some("cuda0".to_owned())]);
        assert_eq!(Gpu::Both.devices(&gpus).len(), 2);
        assert_eq!(Gpu::Card(5).devices(&gpus), [Some("cuda1".to_owned())]);
        assert_eq!(Gpu::Auto.devices(&[]), [None]);
        assert_eq!(Gpu::Auto.memory(&gpus), Some(32 << 30));
        assert_eq!(Gpu::Both.memory(&gpus), Some(24 << 30));
        assert_eq!(Gpu::Split.memory(&gpus), Some(56 << 30));
        assert_eq!(Gpu::Auto.memory(&[]), None);
        let split = "diffusion=cuda1&cuda0".to_owned();
        assert_eq!(Gpu::Split.devices(&gpus), [Some(split.clone())]);
        assert!(super::uses(&split, "cuda0") && !super::uses(&split, "cuda2"));
        assert_eq!(Gpu::Split.devices(&gpus[..1]), [Some("cuda0".to_owned())]);
    }
}
