//! Civitai search → found models.

use picasso_civitai::dto::{ModelHit, VersionHit};
use picasso_civitai::{Client, ModelSearch};
use picasso_domain::{ModelFamily, ResourceKind};
use serde_json::Value;

use super::{FoundFile, FoundModel, FoundVersion, License, ModelQuery, ModelSource, SearchSort};

/// Preview width asked of Civitai's image CDN.
const PREVIEW_WIDTH: u32 = 450;

/// One page of Civitai results, and the cursor of the next.
pub async fn search(
    client: &Client,
    query: &ModelQuery,
) -> Result<(Vec<FoundModel>, Option<String>), String> {
    let search = ModelSearch {
        query: query.text.clone(),
        types: query
            .kind
            .map(types)
            .unwrap_or_default()
            .iter()
            .map(|t| (*t).to_owned())
            .collect(),
        base_models: match (&query.base_model, query.family) {
            (Some(b), _) => vec![b.clone()],
            (None, Some(f)) => base_models(f).iter().map(|b| (*b).to_owned()).collect(),
            (None, None) => Vec::new(),
        },
        sort: match query.sort {
            SearchSort::Popular => "Most Downloaded",
            SearchSort::Newest => "Newest",
            SearchSort::Liked => "Highest Rated",
        }
        .to_owned(),
        nsfw: query.nsfw,
        limit: query.limit.clamp(1, 50),
        cursor: query.page.clone(),
    };
    let page = client
        .search_models(&search)
        .await
        .map_err(|e| e.to_string())?;
    let next = page.metadata.next_cursor.as_ref().map(|c| match c {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    });
    let models = page
        .items
        .into_iter()
        .map(|m| found(m, query.nsfw))
        // A family without Civitai labels (SD 3.5) is filtered here.
        .filter(|m| {
            query
                .family
                .is_none_or(|f| m.versions.iter().any(|v| v.family == Some(f)))
        })
        .collect();
    Ok((models, next))
}

/// One model by its Civitai id.
pub async fn model(client: &Client, id: &str) -> Result<FoundModel, String> {
    let id: u64 = id
        .trim()
        .parse()
        .map_err(|_| format!("\"{id}\" is not a Civitai model id"))?;
    let hit = client
        .model(id)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Civitai has no model {id}"))?;
    Ok(found(hit, true))
}

fn found(m: ModelHit, nsfw: bool) -> FoundModel {
    let preview = m
        .model_versions
        .iter()
        .flat_map(|v| &v.images)
        .find(|i| nsfw || i.nsfw_level.unwrap_or(1) <= 2)
        .and_then(|i| i.sized_url(PREVIEW_WIDTH));
    let early = |a: &Option<String>| a.as_deref() == Some("EarlyAccess");
    let gated = (early(&m.availability)
        || m.model_versions
            .first()
            .is_some_and(|v| early(&v.availability)))
    .then(|| {
        "early access: Civitai may refuse the download until it is public, or ask you to pay for it"
            .to_owned()
    });
    FoundModel {
        source: ModelSource::Civitai,
        id: m.id.to_string(),
        page_url: format!("https://civitai.com/models/{}", m.id),
        kind: kind(&m.kind),
        creator: m.creator.and_then(|c| c.username),
        downloads: m.stats.download_count,
        likes: m.stats.thumbs_up_count,
        nsfw: m.nsfw,
        preview,
        license: license(&m.allow_commercial_use),
        gated,
        versions: m.model_versions.into_iter().map(version).collect(),
        name: m.name,
    }
}

fn version(v: VersionHit) -> FoundVersion {
    let family = v
        .base_model
        .as_deref()
        .and_then(ModelFamily::from_civitai_base_model);
    FoundVersion {
        id: v.id.to_string(),
        files: v
            .files
            .iter()
            .filter(|f| {
                f.kind
                    .as_deref()
                    .is_none_or(|k| k == "Model" || k == "Pruned Model")
            })
            .filter_map(|f| {
                Some(FoundFile {
                    name: f.name.clone(),
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a size
                    size_bytes: (f.size_kb > 0.0).then_some((f.size_kb * 1024.0) as u64),
                    sha256: f.sha256(),
                    url: f.download_url.clone()?,
                    primary: f.primary,
                })
            })
            .collect(),
        name: v.name,
        base_model: v.base_model,
        family,
        trigger_words: v.trained_words,
    }
}

/// `allowCommercialUse`: `"None"`, or a list of allowed uses.
fn license(allowed: &Value) -> License {
    let uses: Vec<&str> = match allowed {
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        Value::String(s) => vec![s.as_str()],
        _ => return License::default(),
    };
    let commercial = !uses.is_empty() && !uses.contains(&"None");
    License {
        name: Some(if commercial {
            format!("Civitai licence (allows: {})", uses.join(", "))
        } else {
            "Civitai licence".to_owned()
        }),
        commercial: Some(commercial),
    }
}

fn kind(civitai_type: &str) -> Option<ResourceKind> {
    Some(match civitai_type {
        "Checkpoint" => ResourceKind::Checkpoint,
        "LORA" | "LoCon" | "DoRA" => ResourceKind::Lora,
        "TextualInversion" => ResourceKind::Embedding,
        "VAE" => ResourceKind::Vae,
        "Upscaler" => ResourceKind::Upscaler,
        "Controlnet" => ResourceKind::ControlNet,
        _ => return None,
    })
}

/// Civitai model types for a kind of file.
const fn types(kind: ResourceKind) -> &'static [&'static str] {
    match kind {
        ResourceKind::Checkpoint => &["Checkpoint"],
        ResourceKind::Lora => &["LORA", "LoCon", "DoRA"],
        ResourceKind::Embedding => &["TextualInversion"],
        ResourceKind::Vae => &["VAE"],
        ResourceKind::Upscaler => &["Upscaler"],
        ResourceKind::ControlNet => &["Controlnet"],
        _ => &[],
    }
}

/// Civitai base-model labels of a family (none: filtered after the search).
const fn base_models(family: ModelFamily) -> &'static [&'static str] {
    use ModelFamily as F;
    match family {
        F::Sd1 => &["SD 1.4", "SD 1.5", "SD 1.5 LCM", "SD 1.5 Hyper"],
        F::Sdxl => &[
            "SDXL 1.0",
            "SDXL Lightning",
            "SDXL Hyper",
            "SDXL Turbo",
            "Pony",
            "Illustrious",
            "NoobAI",
        ],
        F::Flux => &["Flux.1 D", "Flux.1 S", "Flux.1 Krea"],
        F::FluxKontext => &["Flux.1 Kontext"],
        F::Flux2Klein4b => &["Flux.2 Klein 4B"],
        F::Flux2Klein9b => &["Flux.2 Klein 9B"],
        F::Flux2Dev => &["Flux.2 D"],
        F::Sd2 => &["SD 2.0", "SD 2.1", "SD 2.1 768"],
        F::QwenImage21 | F::QwenImage21Turbo => &["Qwen 2"],
        F::ZImageTurbo => &["ZImageTurbo"],
        F::ZImage => &["ZImageBase"],
        F::QwenImage | F::QwenImageEdit => &["Qwen"],
        F::Chroma => &["Chroma"],
        F::Krea2 => &["Krea 2"],
        F::Anima => &["Anima"],
        F::MossImage => &["MOSS Image"],
        F::Wan22Ti2v5b => &["Wan Video 2.2 TI2V-5B"],
        F::Wan22T2v14b => &["Wan Video 2.2 T2V-A14B"],
        F::Wan22I2v14b => &["Wan Video 2.2 I2V-A14B"],
        F::Wan21 => &["Wan Video 14B t2v", "Wan Video 1.3B t2v"],
        F::Wan21I2v => &["Wan Video 14B i2v 480p", "Wan Video 14B i2v 720p"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_map_back_to_their_labels() {
        for family in ModelFamily::ALL {
            for label in base_models(*family) {
                assert_eq!(
                    ModelFamily::from_civitai_base_model(label).map(|f| f.by_name("")),
                    Some(match *family {
                        ModelFamily::QwenImageEdit => ModelFamily::QwenImage,
                        ModelFamily::QwenImage21Turbo => ModelFamily::QwenImage21,
                        f => f,
                    }),
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn commercial_use_reads_both_shapes() {
        assert_eq!(license(&serde_json::json!("None")).commercial, Some(false));
        assert_eq!(
            license(&serde_json::json!(["Image", "Sell"])).commercial,
            Some(true)
        );
        assert_eq!(license(&serde_json::json!([])).commercial, Some(false));
    }

    #[test]
    fn a_search_item_becomes_a_find() {
        // Made-up item in Civitai's shape.
        let item: ModelHit = serde_json::from_value(serde_json::json!({
            "id": 7, "name": "Test Lora", "type": "LORA", "nsfw": false,
            "creator": {"username": "someone"},
            "stats": {"downloadCount": 10, "thumbsUpCount": 2},
            "allowCommercialUse": ["Image"],
            "modelVersions": [{
                "id": 70, "name": "v1", "baseModel": "SDXL 1.0", "trainedWords": ["tok"],
                "files": [{"name": "t.safetensors", "sizeKB": 1024.0, "type": "Model", "primary": true,
                           "hashes": {"SHA256": "0000000000000000000000000000000000000000000000000000000000000001"},
                           "downloadUrl": "https://example.invalid/d/70"}],
                "images": [{"url": "https://example.invalid/i/original=true/a.jpeg", "type": "image", "nsfwLevel": 1}]
            }]
        }))
        .unwrap();
        let m = found(item, false);
        assert_eq!(m.kind, Some(ResourceKind::Lora));
        assert_eq!(m.versions[0].family, Some(ModelFamily::Sdxl));
        assert_eq!(m.versions[0].files[0].size_bytes, Some(1024 * 1024));
        assert!(m.preview.unwrap().contains("width=450"));
    }
}
