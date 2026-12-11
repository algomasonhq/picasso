//! ControlNet: a picture (or a map made from one) that guides the layout of
//! the new picture: its outlines, depth, a person's pose, …

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::extra_file::ExtraFile;
use crate::string_enum::string_enum;

string_enum! {
    /// What the guide picture shows.
    #[derive(Default)]
    pub enum ControlKind {
        /// Edges: made in the app from any picture (canny), or an edge map.
        #[default]
        Outlines => "outlines",
        /// Clean line art (a drawing's lines, white on black).
        Lineart => "lineart",
        /// Soft edges (HED / PiDi style).
        Softedge => "softedge",
        /// A rough sketch, white lines on black.
        Scribble => "scribble",
        /// Straight lines (MLSD): rooms, buildings.
        Lines => "lines",
        /// A depth map: near is bright.
        Depth => "depth",
        /// An OpenPose skeleton.
        Pose => "pose",
        /// A normal map.
        Normal => "normal",
        /// A segmentation map (ADE20K colours).
        Segment => "segment",
        /// The picture itself, redrawn with new detail (tile).
        Tile => "tile",
    }
}

impl ControlKind {
    /// sd.cpp's name for it (union ControlNets pick their branch by it).
    #[must_use]
    pub const fn engine_type(self) -> &'static str {
        match self {
            Self::Outlines => "canny",
            Self::Lineart => "lineart",
            Self::Softedge => "softedge",
            Self::Scribble => "scribble",
            Self::Lines => "mlsd",
            Self::Depth => "depth",
            Self::Pose => "openpose",
            Self::Normal => "normal",
            Self::Segment => "segment",
            Self::Tile => "tile",
        }
    }

    /// Whether any ordinary picture works as the guide (the app makes or
    /// needs no map); otherwise the picture must already be that map.
    #[must_use]
    pub const fn takes_any_picture(self) -> bool {
        matches!(self, Self::Outlines | Self::Tile)
    }

    /// What to give, for people and agents.
    #[must_use]
    pub const fn hint(self) -> &'static str {
        match self {
            Self::Outlines => "any picture (edges are found in the app) or an edge map",
            Self::Lineart => "line art, white lines on black",
            Self::Softedge => "a soft-edge (HED) map",
            Self::Scribble => "a sketch, white lines on black",
            Self::Lines => "a straight-line (MLSD) map",
            Self::Depth => "a depth map, near = bright",
            Self::Pose => "an OpenPose skeleton picture",
            Self::Normal => "a normal map",
            Self::Segment => "a segmentation map",
            Self::Tile => "any picture; it is redrawn with new detail",
        }
    }
}

/// A picture guiding the new one's layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Control {
    pub image: PathBuf,
    /// What it shows; recipes from before kinds existed held outlines.
    #[serde(default)]
    pub kind: ControlKind,
    /// How closely to follow it, 0–1.
    pub strength: f64,
}

impl Control {
    /// Close, with room for the prompt.
    pub const STRENGTH: f64 = 0.8;
}

/// The ControlNets made for one model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlSet {
    /// SD 1.5: one ControlNet 1.1 file per kind.
    Sd15,
    /// SDXL: one union ControlNet for every kind.
    Sdxl,
    /// Z-Image Turbo: the Fun union ControlNet, and its tile one.
    ZImageTurbo,
    /// Z-Image (base): the same, for the base model.
    ZImage,
    /// FLUX.1 Canny: the model itself follows outlines; no extra file.
    FluxCanny,
    /// FLUX.1 Depth: the model itself follows a depth map.
    FluxDepth,
}

impl ControlSet {
    /// The file that follows `kind`, if the family has one.
    #[must_use]
    pub const fn file(self, kind: ControlKind) -> Option<ExtraFile> {
        use ControlKind as K;
        use ExtraFile as F;
        Some(match (self, kind) {
            (Self::Sd15, K::Outlines) => F::ControlSd15Canny,
            (Self::Sd15, K::Lineart) => F::ControlSd15Lineart,
            (Self::Sd15, K::Softedge) => F::ControlSd15Softedge,
            (Self::Sd15, K::Scribble) => F::ControlSd15Scribble,
            (Self::Sd15, K::Lines) => F::ControlSd15Mlsd,
            (Self::Sd15, K::Depth) => F::ControlSd15Depth,
            (Self::Sd15, K::Pose) => F::ControlSd15Openpose,
            (Self::Sd15, K::Normal) => F::ControlSd15Normal,
            (Self::Sd15, K::Segment) => F::ControlSd15Seg,
            (Self::Sd15, K::Tile) => F::ControlSd15Tile,
            (Self::Sdxl, _) => F::ControlSdxlUnion,
            (Self::ZImageTurbo, K::Tile) => F::ControlZImageTurboTile,
            (Self::ZImage, K::Tile) => F::ControlZImageTile,
            (Self::ZImageTurbo | Self::ZImage, K::Normal | K::Segment)
            | (Self::FluxCanny | Self::FluxDepth, _) => return None,
            (Self::ZImageTurbo, _) => F::ControlZImageTurbo,
            (Self::ZImage, _) => F::ControlZImage,
        })
    }

    /// Whether the family can follow `kind`: with a ControlNet file, or by
    /// itself.
    #[must_use]
    pub const fn follows(self, kind: ControlKind) -> bool {
        match self {
            Self::FluxCanny => matches!(kind, ControlKind::Outlines),
            Self::FluxDepth => matches!(kind, ControlKind::Depth),
            _ => self.file(kind).is_some(),
        }
    }

    /// sd.cpp's type for `kind` with this family's ControlNet: Z-Image's
    /// reads it from the map, so it is given none.
    #[must_use]
    pub const fn engine_type(self, kind: ControlKind) -> &'static str {
        match self {
            Self::ZImageTurbo | Self::ZImage => "none",
            Self::Sd15 | Self::Sdxl | Self::FluxCanny | Self::FluxDepth => kind.engine_type(),
        }
    }

    /// Every kind the family can follow.
    pub fn kinds(self) -> impl Iterator<Item = ControlKind> {
        ControlKind::ALL
            .iter()
            .copied()
            .filter(move |k| self.follows(*k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_outlines_recipes_read_as_outlines() {
        let c: Control = toml::from_str("image = \"a.png\"\nstrength = 0.7").unwrap();
        assert_eq!(c.kind, ControlKind::Outlines);
    }

    #[test]
    fn families_cover_their_kinds() {
        assert_eq!(ControlSet::Sd15.kinds().count(), ControlKind::ALL.len());
        assert_eq!(ControlSet::Sdxl.kinds().count(), ControlKind::ALL.len());
        let z: Vec<_> = ControlSet::ZImageTurbo.kinds().collect();
        assert!(z.contains(&ControlKind::Pose) && !z.contains(&ControlKind::Normal));
    }

    #[test]
    fn every_kind_has_an_engine_name() {
        for k in ControlKind::ALL {
            assert!(!k.engine_type().is_empty());
        }
    }
}
