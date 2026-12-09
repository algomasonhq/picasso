//! SHA256 file identity: the key that ties recipes to files on disk and on Civitai.

use serde::{Deserialize, Serialize};

/// Length of Civitai/A1111 "`AutoV2`" short hashes: the first 10 hex chars of the SHA256.
pub const AUTO_V2_LEN: usize = 10;

/// A lowercase, 64-character hex SHA256.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256(String);

/// Error for text that is not a 64-character hex SHA256.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not a SHA256 hash: \"{0}\"")]
pub struct InvalidSha256(pub String);

impl Sha256 {
    /// Parses a SHA256 in any letter case.
    pub fn parse(text: &str) -> Result<Self, InvalidSha256> {
        let t = text.trim();
        if t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(Self(t.to_ascii_lowercase()))
        } else {
            Err(InvalidSha256(text.to_owned()))
        }
    }

    /// The full lowercase hex string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The `AutoV2` short form used by A1111 and Civitai metadata.
    #[must_use]
    pub fn auto_v2(&self) -> &str {
        &self.0[..AUTO_V2_LEN]
    }

    /// True if `short` (any case) is a prefix of this hash, e.g. an `AutoV2` hash.
    #[must_use]
    pub fn matches_prefix(&self, short: &str) -> bool {
        !short.is_empty() && self.0.starts_with(&short.to_ascii_lowercase())
    }
}

impl TryFrom<String> for Sha256 {
    type Error = InvalidSha256;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<Sha256> for String {
    fn from(value: Sha256) -> Self {
        value.0
    }
}

impl std::fmt::Display for Sha256 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::fmt::Debug for Sha256 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sha256({}…)", self.auto_v2())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "3C5E1A0B7D924F68A1E2C3B4D5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718";

    #[test]
    fn parses_and_lowercases() {
        let h = Sha256::parse(HASH).unwrap();
        assert_eq!(h.as_str(), HASH.to_ascii_lowercase());
        assert_eq!(h.auto_v2(), "3c5e1a0b7d");
    }

    #[test]
    fn rejects_short_and_non_hex() {
        assert!(Sha256::parse("3c5e1a0b7d").is_err());
        assert!(Sha256::parse(&"g".repeat(64)).is_err());
    }

    #[test]
    fn matches_auto_v2_prefix_in_any_case() {
        let h = Sha256::parse(HASH).unwrap();
        assert!(h.matches_prefix("3C5E1A0B7D"));
        assert!(!h.matches_prefix("0123456789"));
        assert!(!h.matches_prefix(""));
    }
}
