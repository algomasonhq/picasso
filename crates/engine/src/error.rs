//! Engine errors.

use std::fmt;

/// sd.cpp status codes we report by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    InvalidArgument,
    UnknownKey,
    TypeMismatch,
    OutOfRange,
    Unsupported,
    OutOfMemory,
    LoadFailed,
    GenerationFailed,
    Busy,
    Cancelled,
    Other(i64),
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::InvalidArgument => "invalid argument",
            Self::UnknownKey => "unknown option",
            Self::TypeMismatch => "wrong option type",
            Self::OutOfRange => "value out of range",
            Self::Unsupported => "not supported",
            Self::OutOfMemory => "out of memory",
            Self::LoadFailed => "model failed to load",
            Self::GenerationFailed => "generation failed",
            Self::Busy => "engine busy",
            Self::Cancelled => "cancelled",
            Self::Other(code) => return write!(f, "status {code}"),
        };
        f.write_str(s)
    }
}

/// An engine failure.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// sd.cpp refused or failed; `detail` is its last error message.
    #[error("{action}: {status}{}", detail_suffix(.detail))]
    Sd {
        action: String,
        status: Status,
        detail: String,
    },
    /// A text value contained a NUL byte.
    #[error("{0} contains a NUL byte")]
    Nul(&'static str),
    /// sd.cpp returned no image or one in an unexpected layout.
    #[error("unexpected result: {0}")]
    BadResult(String),
    /// Cancelled before it started.
    #[error("cancelled")]
    Cancelled,
}

impl EngineError {
    /// The LoRA that matched nothing in the model (made for another kind of
    /// model), when that is why the run failed.
    #[must_use]
    pub fn unfit_lora(&self) -> Option<std::path::PathBuf> {
        let Self::Sd { detail, .. } = self else {
            return None;
        };
        let (_, rest) = detail.split_once("LoRA '")?;
        let (path, _) = rest.split_once("' has no matching model weights")?;
        Some(path.into())
    }

    /// True when the run stopped because it was cancelled.
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(
            self,
            Self::Cancelled
                | Self::Sd {
                    status: Status::Cancelled,
                    ..
                }
        )
    }
}

fn detail_suffix(detail: &str) -> String {
    if detail.is_empty() {
        String::new()
    } else {
        format!(" ({detail})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(detail: &str) -> EngineError {
        EngineError::Sd {
            action: "generating".into(),
            status: Status::GenerationFailed,
            detail: detail.into(),
        }
    }

    #[test]
    fn a_lora_without_matching_weights_is_named() {
        let error = failed(
            "line 44, column 15: LoRA '/m/loras/more-detail.safetensors' has no matching model weights",
        );
        assert_eq!(
            error.unfit_lora(),
            Some("/m/loras/more-detail.safetensors".into())
        );
        assert_eq!(failed("out of memory").unfit_lora(), None);
    }
}
