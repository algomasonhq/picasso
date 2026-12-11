//! Sound going into a model (a voice to lip-sync) or coming out of one (a
//! clip's soundtrack).

/// Samples as 32-bit floats in −1…1, channels interleaved.
#[derive(Clone, PartialEq)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Audio {
    /// Length in seconds.
    #[must_use]
    pub fn seconds(&self) -> f64 {
        let frames = self.samples.len() / usize::from(self.channels.max(1));
        #[allow(clippy::cast_precision_loss)] // sample counts stay far below 2^52
        let frames = frames as f64;
        frames / f64::from(self.sample_rate.max(1))
    }
}

impl std::fmt::Debug for Audio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Audio")
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("seconds", &self.seconds())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_counts_frames_not_samples() {
        let audio = Audio {
            sample_rate: 4,
            channels: 2,
            samples: vec![0.0; 16],
        };
        assert!((audio.seconds() - 2.0).abs() < f64::EPSILON);
    }
}
