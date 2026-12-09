//! A1111 / Forge `parameters` text (as stored in PNGs) → the same metadata
//! shape Civitai's API returns, so one import path handles both.

use serde_json::{Map, Value, json};

/// Parses infotext. The last line holds `Key: value, …` pairs; the lines
/// before it are the prompt, then `Negative prompt: …`.
#[must_use]
pub fn parse_infotext(text: &str) -> Value {
    let mut lines: Vec<&str> = text.trim_end().lines().collect();
    let params = lines
        .last()
        .map(|l| pairs(l))
        .filter(|p| p.len() >= 3)
        .inspect(|_| {
            lines.pop();
        })
        .unwrap_or_default();

    let mut prompt = Vec::new();
    let mut negative: Option<Vec<&str>> = None;
    for line in lines {
        match (&mut negative, line.strip_prefix("Negative prompt:")) {
            (None, Some(rest)) => negative = Some(vec![rest.trim_start()]),
            (Some(neg), _) => neg.push(line),
            (None, None) => prompt.push(line),
        }
    }

    let mut m = Map::new();
    m.insert("prompt".into(), prompt.join("\n").into());
    if let Some(neg) = negative {
        m.insert("negativePrompt".into(), neg.join("\n").into());
    }
    let mut hashes = Map::new();
    let mut resources = Vec::new();
    for (key, value) in params {
        match key.as_str() {
            "Steps" => insert(&mut m, "steps", value),
            "Sampler" => insert(&mut m, "sampler", value),
            "CFG scale" => insert(&mut m, "cfgScale", value),
            "Seed" => insert(&mut m, "seed", value),
            "VAE hash" => insert(&mut hashes, "vae", value),
            "Lora hashes" => resources.extend(named_hashes(&value, "lora")),
            "TI hashes" => resources.extend(named_hashes(&value, "embed")),
            _ => insert(&mut m, &key, value),
        }
    }
    if !hashes.is_empty() {
        m.insert("hashes".into(), hashes.into());
    }
    if !resources.is_empty() {
        m.insert("resources".into(), resources.into());
    }
    Value::Object(m)
}

fn insert(m: &mut Map<String, Value>, key: &str, value: String) {
    m.insert(key.to_owned(), value.into());
}

/// `name: hash, name2: hash2` → resource entries.
fn named_hashes(value: &str, kind: &str) -> Vec<Value> {
    value
        .split(',')
        .filter_map(|item| {
            let (name, hash) = item.rsplit_once(':')?;
            let (name, hash) = (name.trim(), hash.trim());
            (!name.is_empty() && !hash.is_empty())
                .then(|| json!({"type": kind, "name": name, "hash": hash}))
        })
        .collect()
}

/// `Key: value, Key2: "quoted, value"` → pairs, in order.
fn pairs(line: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = line.trim();
    while !rest.is_empty() {
        let Some((key, after)) = rest.split_once(':') else {
            break;
        };
        let key = key.trim();
        if key.is_empty() || key.contains(['"', '\n']) {
            break;
        }
        let after = after.trim_start();
        let (value, remaining) = if let Some(quoted) = after.strip_prefix('"') {
            match closing_quote(quoted) {
                Some(end) => (unescape(&quoted[..end]), &quoted[end + 1..]),
                None => break,
            }
        } else {
            let end = after.find(',').unwrap_or(after.len());
            (after[..end].trim().to_owned(), &after[end..])
        };
        out.push((key.to_owned(), value));
        rest = remaining.trim_start().trim_start_matches(',').trim_start();
    }
    out
}

fn closing_quote(s: &str) -> Option<usize> {
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        match (escaped, c) {
            (true, _) => escaped = false,
            (false, '\\') => escaped = true,
            (false, '"') => return Some(i),
            _ => {}
        }
    }
    None
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            out.extend(chars.next());
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::GenerationMeta;

    const TEXT: &str = "a cat, <lora:catStyle:0.7>\nsitting\nNegative prompt: blurry, (bad:1.2)\nSteps: 25, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 4.5, Seed: 42, Size: 832x1216, Model hash: 3c5e1a0b7d, Model: \"Model, v2\", VAE hash: 9a8b7c6d5e, Clip skip: 2, RNG: CPU, Lora hashes: \"catStyle: 4f3e2d1c0b\", TI hashes: \"badhand: cfb3080ab6\", Version: v1.10";

    #[test]
    fn reads_a1111_parameters() {
        let v = parse_infotext(TEXT);
        let meta = GenerationMeta::from_value(&v).unwrap();
        assert_eq!(
            meta.prompt.as_deref(),
            Some("a cat, <lora:catStyle:0.7>\nsitting")
        );
        assert_eq!(meta.negative_prompt.as_deref(), Some("blurry, (bad:1.2)"));
        assert_eq!(
            (meta.steps, meta.seed, meta.cfg_scale),
            (Some(25), Some(42), Some(4.5))
        );
        assert_eq!(meta.sampler.as_deref(), Some("DPM++ 2M"));
        assert_eq!(meta.scheduler.as_deref(), Some("Karras"));
        assert_eq!(
            (meta.width, meta.height, meta.clip_skip),
            (Some(832), Some(1216), Some(2))
        );
        assert_eq!(meta.model_name.as_deref(), Some("Model, v2"));
        assert_eq!(meta.rng.as_deref(), Some("CPU"));
        assert_eq!(meta.model_hash.as_deref(), Some("3c5e1a0b7d"));
        assert_eq!(
            meta.hashes.get("vae").and_then(Value::as_str),
            Some("9a8b7c6d5e")
        );
        let kinds: Vec<_> = meta
            .resources
            .iter()
            .map(|r| (r.kind.clone().unwrap(), r.hash.clone().unwrap()))
            .collect();
        assert_eq!(
            kinds,
            [
                ("lora".into(), "4f3e2d1c0b".into()),
                ("embed".into(), "cfb3080ab6".into())
            ]
        );
    }

    #[test]
    fn prompt_only_text_has_no_settings() {
        let v = parse_infotext("just a prompt");
        assert_eq!(v["prompt"], "just a prompt");
        assert!(v.get("steps").is_none());
    }

    #[test]
    fn quoted_values_unescape() {
        let p = pairs(r#"A: 1, B: "x, \"y\"", C: 3"#);
        assert_eq!(p[1], ("B".into(), "x, \"y\"".into()));
        assert_eq!(p.len(), 3);
    }
}
