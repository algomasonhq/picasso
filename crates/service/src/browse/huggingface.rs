//! Hugging Face search → found models. Searches list repositories; their
//! files (with sizes and hashes) come from the repository's file tree.

use std::time::Duration;

use picasso_domain::{ModelFamily, ResourceKind, Sha256};
use serde::Deserialize;
use serde_json::Value;

use super::{FoundFile, FoundModel, FoundVersion, License, ModelQuery, ModelSource, SearchSort};

const API: &str = "https://huggingface.co/api";
/// Model files we can load.
const EXTENSIONS: &[&str] = &[".safetensors", ".gguf", ".sft"];

#[derive(Debug, Deserialize)]
struct Repo {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    /// `false`, `"auto"` or `"manual"`.
    #[serde(default)]
    gated: Value,
    #[serde(default, rename = "cardData")]
    card: Option<Card>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Card {
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    license_name: Option<String>,
    /// A repository id or a list of them.
    #[serde(default)]
    base_model: Value,
}

#[derive(Debug, Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<Lfs>,
}

#[derive(Debug, Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(concat!("picasso/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())
}

async fn get<T: serde::de::DeserializeOwned>(
    token: Option<&str>,
    url: &str,
    query: &[(&str, String)],
) -> Result<T, String> {
    let mut request = client()?.get(url).query(query);
    if let Some(t) = token {
        request = request.bearer_auth(t);
    }
    let response = request.send().await.map_err(|e| e.to_string())?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("HTTP {status}"));
    }
    response.json().await.map_err(|e| e.to_string())
}

/// Bytes at `url` (a preview picture), at most 8 MB.
pub async fn fetch(url: &str) -> Result<Vec<u8>, String> {
    let response = client()?.get(url).send().await.map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status()));
    }
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;
    if bytes.len() > 8_000_000 {
        return Err("picture too big".to_owned());
    }
    Ok(bytes.to_vec())
}

const EXPAND: &[&str] = &["gated", "cardData", "downloads", "likes", "tags"];

/// Repositories matching the query (files not listed: see `model`).
pub async fn search(token: Option<&str>, query: &ModelQuery) -> Result<Vec<FoundModel>, String> {
    // Families are matched after the search: ask for more.
    let limit = query.limit.clamp(1, 50) * if query.family.is_some() { 3 } else { 1 };
    let mut params = vec![
        ("limit", limit.to_string()),
        (
            "sort",
            match query.sort {
                SearchSort::Popular => "downloads",
                SearchSort::Newest => "lastModified",
                SearchSort::Liked => "likes",
            }
            .to_owned(),
        ),
        ("direction", "-1".to_owned()),
    ];
    if !query.text.trim().is_empty() {
        params.push(("search", query.text.trim().to_owned()));
    }
    params.extend(
        filters(query.kind)
            .iter()
            .map(|f| ("filter", (*f).to_owned())),
    );
    params.extend(EXPAND.iter().map(|e| ("expand[]", (*e).to_owned())));
    let repos: Vec<Repo> = get(token, &format!("{API}/models"), &params).await?;
    Ok(repos
        .into_iter()
        .map(|r| found(r, query.kind))
        .filter(|m| {
            query
                .family
                .is_none_or(|f| m.versions.iter().any(|v| v.family == Some(f)))
        })
        .take(query.limit.clamp(1, 50) as usize)
        .collect())
}

/// One repository with its loadable files.
pub async fn model(token: Option<&str>, repo: &str) -> Result<FoundModel, String> {
    let repo = repo.trim().trim_matches('/');
    let params: Vec<_> = EXPAND
        .iter()
        .map(|e| ("expand[]", (*e).to_owned()))
        .collect();
    let info: Repo = get(token, &format!("{API}/models/{repo}"), &params).await?;
    let tree: Vec<TreeEntry> = get(
        token,
        &format!("{API}/models/{repo}/tree/main"),
        &[("recursive", "true".to_owned())],
    )
    .await?;
    let mut m = found(info, None);
    let files = tree
        .into_iter()
        .filter(|e| e.kind == "file" && EXTENSIONS.iter().any(|x| e.path.ends_with(x)))
        .map(|e| file(repo, e))
        .collect();
    if let Some(v) = m.versions.first_mut() {
        v.files = files;
    }
    Ok(m)
}

fn file(repo: &str, e: TreeEntry) -> FoundFile {
    let (sha256, size) = match &e.lfs {
        Some(l) => (Sha256::parse(&l.oid).ok(), l.size),
        None => (None, e.size),
    };
    FoundFile {
        url: format!("https://huggingface.co/{repo}/resolve/main/{}", e.path),
        name: e.path,
        size_bytes: Some(size),
        sha256,
        primary: false,
    }
}

fn found(r: Repo, asked: Option<ResourceKind>) -> FoundModel {
    let card = r.card.unwrap_or_default();
    let base = match &card.base_model {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => a.first().and_then(Value::as_str).map(str::to_owned),
        _ => None,
    };
    let license = match (card.license_name.as_deref(), card.license.as_deref()) {
        (Some(name), _) | (None, Some(name)) => License::named(name),
        (None, None) => License::default(),
    };
    let gated = match &r.gated {
        Value::String(_) | Value::Bool(true) => Some(
            "gated: accept its licence on its Hugging Face page and add a Hugging Face token \
             (Settings, or HF_TOKEN)"
                .to_owned(),
        ),
        _ => None,
    };
    let family = base
        .as_deref()
        .and_then(family_of)
        .or_else(|| family_of(&r.id));
    FoundModel {
        source: ModelSource::HuggingFace,
        page_url: format!("https://huggingface.co/{}", r.id),
        name: r.id.rsplit('/').next().unwrap_or(&r.id).to_owned(),
        creator: r.id.split_once('/').map(|(o, _)| o.to_owned()),
        kind: asked.or_else(|| kind_of(&r.tags)),
        downloads: r.downloads,
        likes: r.likes,
        nsfw: r.tags.iter().any(|t| t == "not-for-all-audiences"),
        preview: None,
        license,
        gated,
        versions: vec![FoundVersion {
            id: "main".to_owned(),
            name: "main".to_owned(),
            base_model: base,
            family,
            trigger_words: Vec::new(),
            files: Vec::new(),
        }],
        id: r.id,
    }
}

/// Hub tag filters for a kind of file.
const fn filters(kind: Option<ResourceKind>) -> &'static [&'static str] {
    match kind {
        Some(ResourceKind::Lora) => &["lora"],
        Some(ResourceKind::ControlNet) => &["controlnet"],
        Some(ResourceKind::Checkpoint) => &["text-to-image"],
        _ => &[],
    }
}

fn kind_of(tags: &[String]) -> Option<ResourceKind> {
    let has = |t: &str| tags.iter().any(|x| x == t);
    if has("lora") {
        Some(ResourceKind::Lora)
    } else if has("controlnet") {
        Some(ResourceKind::ControlNet)
    } else if has("text-to-image") || has("image-to-image") || has("text-to-video") {
        Some(ResourceKind::Checkpoint)
    } else {
        None
    }
}

/// The family of a base-model repository (or a repository named after one).
fn family_of(repo: &str) -> Option<ModelFamily> {
    use ModelFamily as F;
    let r = repo.to_lowercase();
    let has = |s: &str| r.contains(s);
    Some(if has("sdxl-turbo") || has("sdxl_turbo") {
        F::SdxlTurbo
    } else if has("stable-diffusion-xl")
        || has("sdxl")
        || has("illustrious")
        || has("pony")
        || has("animagine")
    {
        F::Sdxl
    } else if has("stable-diffusion-v1")
        || has("stable-diffusion-1")
        || has("sd15")
        || has("sd-1-5")
    {
        F::Sd1
    } else if has("stable-diffusion-3.5") && has("turbo") {
        F::Sd35Turbo
    } else if has("stable-diffusion-3.5") {
        F::Sd35
    } else if has("flux-3-image-klein-base") {
        F::Flux3KleinBase
    } else if has("flux-3-image-klein") {
        F::Flux3Klein
    } else if has("ltx-2.3") && has("distilled") {
        F::Ltx23Distilled
    } else if has("ltx-2.3") {
        F::Ltx23
    } else if has("hunyuanvideo") || has("hunyuan-video") {
        F::HunyuanVideo15
    } else if has("flux.1-fill") {
        F::FluxFill
    } else if has("flux.1-canny") {
        F::FluxCanny
    } else if has("flux.1-depth") {
        F::FluxDepth
    } else if has("sd-turbo") {
        F::SdTurbo
    } else if has("stable-diffusion-2") {
        F::Sd2
    } else if has("flux.1-kontext") || has("flux-kontext") {
        F::FluxKontext
    } else if has("qwen-image-2.1") && has("turbo") {
        F::QwenImage21Turbo
    } else if has("qwen-image-2.1") {
        F::QwenImage21
    } else if has("flux.2-dev") || has("flux2-dev") {
        F::Flux2Dev
    } else if has("klein-base-9b") {
        F::Flux2KleinBase9b
    } else if has("klein-base") {
        F::Flux2KleinBase4b
    } else if has("flux.2-klein-9b") {
        F::Flux2Klein9b
    } else if has("flux.2-klein") {
        F::Flux2Klein4b
    } else if has("flux.1") || has("flux1") {
        F::Flux
    } else if has("z-image-turbo") {
        F::ZImageTurbo
    } else if has("z-image") {
        F::ZImage
    } else if has("qwen-image-edit") {
        F::QwenImageEdit
    } else if has("qwen-image") {
        F::QwenImage
    } else if has("wan2.2-ti2v-5b") {
        F::Wan22Ti2v5b
    } else if has("vace") && has("wan2.2") {
        F::Wan22VaceFun14b
    } else if has("vace") {
        F::Wan21Vace
    } else if has("flf2v") {
        F::Wan21Flf2v
    } else if has("wan2.2-t2v-a14b") {
        F::Wan22T2v14b
    } else if has("wan2.2-i2v-a14b") {
        F::Wan22I2v14b
    } else if has("wan2.2-s2v") {
        F::Wan22S2v14b
    } else if has("chroma") {
        F::Chroma
    } else {
        return None;
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_models_name_their_family() {
        assert_eq!(
            family_of("stabilityai/stable-diffusion-xl-base-1.0"),
            Some(ModelFamily::Sdxl)
        );
        assert_eq!(
            family_of("black-forest-labs/FLUX.1-dev"),
            Some(ModelFamily::Flux)
        );
        assert_eq!(
            family_of("stabilityai/sdxl-turbo"),
            Some(ModelFamily::SdxlTurbo)
        );
        assert_eq!(
            family_of("Tongyi-MAI/Z-Image-Turbo"),
            Some(ModelFamily::ZImageTurbo)
        );
        assert_eq!(family_of("someone/unrelated"), None);
    }

    #[test]
    fn a_gated_repository_says_how_to_get_it() {
        // Made-up repository in the hub's shape.
        let repo: Repo = serde_json::from_value(serde_json::json!({
            "id": "someone/test-model", "downloads": 5, "likes": 1, "gated": "auto",
            "cardData": {"license": "other", "license_name": "test-non-commercial-license",
                         "base_model": "black-forest-labs/FLUX.1-dev"},
            "tags": ["lora"]
        }))
        .unwrap();
        let m = found(repo, None);
        assert!(m.gated.is_some());
        assert_eq!(m.license.commercial, Some(false));
        assert_eq!(m.kind, Some(ResourceKind::Lora));
        assert_eq!(m.versions[0].family, Some(ModelFamily::Flux));
    }

    #[test]
    fn tree_entries_keep_their_lfs_hash() {
        let e: TreeEntry = serde_json::from_value(serde_json::json!({
            "type": "file", "path": "dir/model.safetensors", "size": 12,
            "lfs": {"oid": "0000000000000000000000000000000000000000000000000000000000000002", "size": 999}
        }))
        .unwrap();
        let f = file("someone/repo", e);
        assert_eq!(f.size_bytes, Some(999));
        assert!(f.sha256.is_some());
        assert!(f.url.ends_with("/resolve/main/dir/model.safetensors"));
    }
}
