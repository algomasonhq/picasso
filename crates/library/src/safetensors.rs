//! Reads tensor names from a `.safetensors` header (8-byte length + JSON),
//! without touching the weights.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Headers larger than this are treated as corrupt.
const MAX_HEADER: u64 = 100 * 1024 * 1024;

/// Tensor names in the file. Not a safetensors file → empty list.
pub fn tensor_names(path: &Path) -> io::Result<Vec<String>> {
    let is_safetensors = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("sft"));
    if !is_safetensors {
        return Ok(Vec::new());
    }
    let mut file = File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header too large",
        ));
    }
    let mut header = Vec::new();
    file.take(len).read_to_end(&mut header)?;
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(io::Error::other)?;
    Ok(map
        .into_iter()
        .map(|(k, _)| k)
        .filter(|k| k != "__metadata__")
        .collect())
}

#[cfg(test)]
pub(crate) fn write_test_file(path: &Path, names: &[&str]) {
    let header: serde_json::Map<String, serde_json::Value> = names
        .iter()
        .map(|n| {
            (
                (*n).to_owned(),
                serde_json::json!({"dtype": "F16", "shape": [0], "data_offsets": [0, 0]}),
            )
        })
        .collect();
    let json = serde_json::to_vec(&header).unwrap();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend(json);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_names_and_skips_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.safetensors");
        write_test_file(&path, &["__metadata__", "vae.decoder.conv_in.weight"]);
        assert_eq!(tensor_names(&path).unwrap(), ["vae.decoder.conv_in.weight"]);
        assert!(tensor_names(&dir.path().join("m.gguf")).unwrap().is_empty());
    }
}
