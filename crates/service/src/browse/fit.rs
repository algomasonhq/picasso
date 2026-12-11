//! Which of a model's files to download for this card: models often come
//! as several files of one model (fp16, fp8, GGUF Q8…Q2).

use picasso_domain::FIT_MARGIN;

use super::FoundFile;

/// Files we can load.
const LOADABLE: &[&str] = &[".safetensors", ".gguf", ".sft", ".ckpt"];

/// The file to download for a card with `memory` bytes: the main file if it
/// fits, else the biggest loadable file that fits, else the smallest (sd.cpp
/// then keeps part of it in RAM). Unknown memory: the main file, else the
/// biggest. A 32-bit file with a 16-bit twin is never picked: renders run
/// in 16 bits, so it would only cost twice the download.
#[must_use]
pub fn for_card(files: &[FoundFile], memory: Option<u64>) -> Option<&FoundFile> {
    let loadable: Vec<&FoundFile> = files
        .iter()
        .filter(|f| LOADABLE.iter().any(|x| f.name.to_lowercase().ends_with(x)))
        .collect();
    let loadable: Vec<&FoundFile> = loadable
        .iter()
        .copied()
        .filter(|f| !has_half_twin(f, &loadable))
        .collect();
    // Civitai marks a version's main file; repositories list variants.
    let main = files.iter().find(|f| f.primary);
    let size = |f: &&FoundFile| f.size_bytes.unwrap_or(0);
    let Some(memory) = memory else {
        return main.or_else(|| loadable.iter().copied().max_by_key(size));
    };
    let fits = |f: &FoundFile| f.size_bytes.is_some_and(|s| s + FIT_MARGIN <= memory);
    if main.is_some_and(fits) {
        return main;
    }
    loadable
        .iter()
        .copied()
        .filter(|f| fits(f))
        .max_by_key(size)
        .or_else(|| loadable.iter().copied().min_by_key(size))
        .or(main)
}

/// Whether a 16-bit copy of `file` is among `files`: `x.safetensors` next
/// to `x_fp16.safetensors` (or `.fp16`, `-fp16`, bf16), or a name with
/// fp32/f32 next to the same name with fp16/bf16/f16.
fn has_half_twin(file: &FoundFile, files: &[&FoundFile]) -> bool {
    let name = file.name.to_lowercase();
    let Some((stem, ext)) = name.rsplit_once('.') else {
        return false;
    };
    let mut twins = Vec::new();
    for half in ["fp16", "bf16"] {
        for sep in ['_', '.', '-'] {
            twins.push(format!("{stem}{sep}{half}.{ext}"));
        }
    }
    for (full, halves) in [("fp32", ["fp16", "bf16"]), ("f32", ["f16", "bf16"])] {
        if name.contains(full) {
            twins.extend(halves.iter().map(|h| name.replacen(full, h, 1)));
        }
    }
    files.iter().any(|f| twins.contains(&f.name.to_lowercase()))
}

/// Whether `file` fits a card with `memory` bytes; `None` when either is unknown.
#[must_use]
pub fn fits(file: &FoundFile, memory: Option<u64>) -> Option<bool> {
    Some(file.size_bytes? + FIT_MARGIN <= memory?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn file(name: &str, gib: u64, primary: bool) -> FoundFile {
        FoundFile {
            name: name.to_owned(),
            size_bytes: Some(gib * GIB),
            sha256: None,
            url: String::new(),
            primary,
        }
    }

    #[test]
    fn biggest_quantization_that_fits() {
        let files = [
            file("model-F16.gguf", 23, false),
            file("model-Q8_0.gguf", 12, false),
            file("model-Q4_K_S.gguf", 6, false),
            file("README.md", 0, false),
        ];
        let pick = |m| for_card(&files, Some(m * GIB)).unwrap().name.as_str();
        assert_eq!(pick(32), "model-F16.gguf");
        assert_eq!(pick(24), "model-Q8_0.gguf");
        assert_eq!(pick(12), "model-Q4_K_S.gguf");
        assert_eq!(pick(6), "model-Q4_K_S.gguf");
        assert_eq!(for_card(&files, None).unwrap().name, "model-F16.gguf");
    }

    #[test]
    fn never_a_32_bit_file_with_a_16_bit_twin() {
        let files = [
            file("sd_xl_turbo_1.0.safetensors", 13, false),
            file("sd_xl_turbo_1.0_fp16.safetensors", 7, false),
        ];
        assert_eq!(
            for_card(&files, Some(32 * GIB)).unwrap().name,
            "sd_xl_turbo_1.0_fp16.safetensors"
        );
        assert_eq!(
            for_card(&files, None).unwrap().name,
            "sd_xl_turbo_1.0_fp16.safetensors"
        );
        let gguf = [file("m-F32.gguf", 20, false), file("m-F16.gguf", 10, false)];
        assert_eq!(for_card(&gguf, Some(32 * GIB)).unwrap().name, "m-F16.gguf");
        // A lone 32-bit file is still offered.
        let lone = [file("only.safetensors", 13, false)];
        assert_eq!(
            for_card(&lone, Some(32 * GIB)).unwrap().name,
            "only.safetensors"
        );
    }

    #[test]
    fn main_file_when_it_fits_or_memory_is_unknown() {
        let files = [
            file("fp16.safetensors", 12, true),
            file("fp32.safetensors", 24, false),
        ];
        assert_eq!(
            for_card(&files, Some(32 * GIB)).unwrap().name,
            "fp16.safetensors"
        );
        assert_eq!(for_card(&files, None).unwrap().name, "fp16.safetensors");
        let big = [
            file("fp16.safetensors", 24, true),
            file("fp8.safetensors", 12, false),
        ];
        assert_eq!(
            for_card(&big, Some(16 * GIB)).unwrap().name,
            "fp8.safetensors"
        );
    }
}
