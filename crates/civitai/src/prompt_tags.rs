//! A1111 extra-network tags (`<lora:name:0.8>`). Recipes list LoRAs separately,
//! so tags are taken out of the prompt text — exactly as A1111 does it:
//! every `<word:args>` tag is removed (only the tag; the commas around it stay,
//! because they reach the text encoder), and only `lora` / `lyco` tags, spelled
//! in lower case, load a LoRA. A1111 skips `<Lora:…>` as an unknown network.

/// A LoRA named inside the prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraTag {
    pub name: String,
    pub weight: f64,
}

/// A prompt with its extra-network tags taken out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extracted {
    /// The prompt as A1111 feeds it to the text encoder.
    pub text: String,
    /// LoRAs the tags load.
    pub loras: Vec<LoraTag>,
    /// Tags removed without effect, e.g. `<Lora:x:1>` (A1111 matches names exactly).
    pub skipped: Vec<String>,
}

/// Network names A1111 loads as LoRAs.
const LORA_NETWORKS: &[&str] = &["lora", "lyco"];

/// Removes extra-network tags from `prompt`.
#[must_use]
pub fn extract_lora_tags(prompt: &str) -> Extracted {
    let mut out = String::with_capacity(prompt.len());
    let mut tags = Vec::new();
    let mut skipped = Vec::new();
    let mut removed = false;
    let mut rest = prompt;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some((network, args, len)) = parse_tag(after) else {
            out.push('<');
            rest = after;
            continue;
        };
        removed = true;
        if LORA_NETWORKS.contains(&network) {
            tags.extend(lora(args));
        } else {
            skipped.push(format!("<{}", &after[..len]));
        }
        rest = &after[len..];
    }
    if !removed {
        return Extracted {
            text: prompt.to_owned(),
            ..Extracted::default()
        };
    }
    out.push_str(rest);
    Extracted {
        // Whitespace is not a token; trimming it changes nothing the model sees.
        text: out.trim().to_owned(),
        loras: tags,
        skipped,
    }
}

/// `name:args>` (A1111's `<(\w+):([^>]+)>`) → network, args and bytes used.
fn parse_tag(text: &str) -> Option<(&str, &str, usize)> {
    let name_len = text
        .find(|c: char| !(c.is_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    let network = &text[..name_len];
    let after = text[name_len..].strip_prefix(':')?;
    let args_len = after.find('>')?;
    if network.is_empty() || args_len == 0 {
        return None;
    }
    Some((network, &after[..args_len], name_len + 1 + args_len + 1))
}

fn lora(args: &str) -> Option<LoraTag> {
    let mut parts = args.split(':');
    let name = parts.next()?.trim();
    if name.is_empty() {
        return None;
    }
    let weight = parts
        .next()
        .and_then(|w| w.trim().parse().ok())
        .unwrap_or(1.0);
    Some(LoraTag {
        name: name.to_owned(),
        weight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_tags_and_keeps_text() {
        let Extracted {
            text, loras: tags, ..
        } = extract_lora_tags("a cat, <lora:catStyle:0.7>, sitting <lyco:fur>\nBREAK night");
        assert_eq!(text, "a cat, , sitting \nBREAK night");
        assert_eq!(
            tags,
            [
                LoraTag {
                    name: "catStyle".into(),
                    weight: 0.7
                },
                LoraTag {
                    name: "fur".into(),
                    weight: 1.0
                }
            ]
        );
    }

    #[test]
    fn removes_but_ignores_networks_a1111_does_not_load() {
        let e = extract_lora_tags("man <Lora: gabi: 0.8>, <hypernet:x:1> suit <LORA:y>");
        assert_eq!(e.text, "man ,  suit");
        assert!(e.loras.is_empty());
        assert_eq!(
            e.skipped,
            ["<Lora: gabi: 0.8>", "<hypernet:x:1>", "<LORA:y>"]
        );
    }

    #[test]
    fn keeps_text_that_only_looks_like_a_tag() {
        let e = extract_lora_tags("a <b> c < lora:x> d <:x>");
        assert_eq!(e.text, "a <b> c < lora:x> d <:x>");
        assert!(e.loras.is_empty() && e.skipped.is_empty());
    }

    #[test]
    fn keeps_trailing_commas() {
        let e = extract_lora_tags("masterpiece, 1girl, <lora:style:0.8>");
        assert_eq!(e.text, "masterpiece, 1girl,");
    }

    #[test]
    fn leaves_prompts_without_tags_alone() {
        let e = extract_lora_tags("masterpiece, (red coat:1.2)");
        assert_eq!(e.text, "masterpiece, (red coat:1.2)");
        assert!(e.loras.is_empty());
    }
}
