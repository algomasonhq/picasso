//! Missing files → download jobs (where from, where to, which hash).
//! Recipe files come from Civitai; family extras from Hugging Face.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use picasso_civitai::CivitaiApi;
use picasso_domain::{ExtraFile, Recipe, ResourceKind, Sha256};
use picasso_downloader::Job;
use picasso_library::{Availability, ModelFolders, Resolution};

use super::naming::local_path;

/// A file we know how to fetch.
#[derive(Debug)]
pub struct PlannedFile {
    pub kind: ResourceKind,
    pub name: String,
    pub sha256: Sha256,
    /// Shown when the server refuses: which token to set.
    pub token_hint: &'static str,
    /// Size in bytes, when the source says.
    pub size_bytes: Option<u64>,
    pub job: Job,
}

/// A file we can't fetch, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub kind: ResourceKind,
    pub name: String,
    pub reason: String,
}

/// Everything a download run will do.
#[derive(Debug, Default)]
pub struct Plan {
    pub files: Vec<PlannedFile>,
    pub skipped: Vec<Skipped>,
}

/// What decides which files to fetch besides the recipe.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fetching<'a> {
    pub tokens: Tokens<'a>,
    /// Memory of the card the model runs on: picks the family files' variant.
    pub memory: Option<u64>,
}

/// API tokens for the download sources.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tokens<'a> {
    pub civitai: Option<&'a str>,
    pub huggingface: Option<&'a str>,
}

const CIVITAI_TOKEN_HINT: &str = "add a Civitai token in Settings (or `picasso settings \
     --civitai-token …`, or CIVITAI_TOKEN); get one at civitai.com → Account settings → API keys";
const CIVITAI_REFUSED_HINT: &str = "Civitai refused it with your token: the model may be in \
     Early Access or need its terms accepted on its civitai.com page; if the token is old, make \
     a new one (civitai.com → Account settings → API keys)";
const HF_TOKEN_HINT: &str = "add a Hugging Face token in Settings (or `picasso settings \
     --hf-token …`, or HF_TOKEN) and accept the model's license on huggingface.co";
const HF_REFUSED_HINT: &str = "Hugging Face refused it with your token: accept the model's \
     license on its huggingface.co page, or make a new token if this one expired";

/// The hint for a Civitai (or else Hugging Face) download.
pub(crate) const fn source_hint(civitai: bool, token: Option<&str>) -> &'static str {
    if civitai {
        token_hint(token, CIVITAI_TOKEN_HINT, CIVITAI_REFUSED_HINT)
    } else {
        token_hint(token, HF_TOKEN_HINT, HF_REFUSED_HINT)
    }
}

/// What to tell the user when a source refuses a download: get a token, or,
/// with one already sent, why it may still be refused.
const fn token_hint(
    token: Option<&str>,
    missing: &'static str,
    refused: &'static str,
) -> &'static str {
    if token.is_some() { refused } else { missing }
}

/// Plans a download for every missing file among `resolutions`.
pub async fn plan(
    api: &impl CivitaiApi,
    recipe: Option<&Recipe>,
    resolutions: &[Resolution],
    folders: &ModelFolders,
    fetching: Fetching<'_>,
) -> Plan {
    let tokens = fetching.tokens;
    let mut plan = Plan::default();
    let mut names_used = HashSet::new();
    for r in resolutions {
        let planned = match (&r.availability, &r.sha256) {
            (Availability::Local(_), _) => continue,
            (Availability::Missing, Some(sha)) => match folders.for_kind(r.kind).first() {
                Some(folder) => {
                    let source = match r.extra {
                        Some(extra) => Ok(huggingface(extra, tokens.huggingface, fetching.memory)),
                        None => civitai(api, recipe, r.kind, sha, tokens.civitai).await,
                    };
                    source.map(|s| s.into_planned(r, sha, folder, &mut names_used))
                }
                None => Err(format!("no {} folder in the config", r.kind)),
            },
            _ => Err("unknown file; pick a replacement".to_owned()),
        };
        match planned {
            Ok(file) => plan.files.push(file),
            Err(reason) => plan.skipped.push(Skipped {
                kind: r.kind,
                name: r.name.clone(),
                reason,
            }),
        }
    }
    plan
}

/// Where a file comes from.
struct Source {
    url: String,
    file_name: String,
    /// Name the file after the model when `file_name` is generic (Civitai).
    rename_generic: bool,
    token: Option<String>,
    token_hint: &'static str,
    size_bytes: Option<u64>,
    /// The file's own hash when it's another variant than the one resolved.
    sha256: Option<Sha256>,
}

impl Source {
    fn into_planned(
        self,
        r: &Resolution,
        sha256: &Sha256,
        folder: &Path,
        names_used: &mut HashSet<PathBuf>,
    ) -> PlannedFile {
        let sha256 = self.sha256.as_ref().unwrap_or(sha256);
        PlannedFile {
            kind: r.kind,
            name: r.name.clone(),
            sha256: sha256.clone(),
            token_hint: self.token_hint,
            size_bytes: self.size_bytes,
            job: Job {
                url: self.url,
                token: self.token,
                dest: local_path(
                    folder,
                    &self.file_name,
                    self.rename_generic.then_some(r.name.as_str()),
                    sha256,
                    names_used,
                ),
                sha256: Some(sha256.clone()),
            },
        }
    }
}

async fn civitai(
    api: &impl CivitaiApi,
    recipe: Option<&Recipe>,
    kind: ResourceKind,
    sha256: &Sha256,
    token: Option<&str>,
) -> Result<Source, String> {
    let version_id = recipe.and_then(|recipe| {
        recipe
            .model_refs()
            .find(|(k, m)| *k == kind && m.sha256.as_ref() == Some(sha256))
            .and_then(|(_, m)| m.civitai_version_id)
    });
    let version = match version_id {
        Some(id) => api.model_version(id).await,
        None => api.model_version_by_hash(sha256.as_str()).await,
    };
    let version = version
        .map_err(|e| e.to_string())?
        .ok_or("not on Civitai")?;
    let file = version
        .file_with_sha256(sha256)
        .ok_or("Civitai no longer has a file with this hash")?;
    Ok(Source {
        url: file
            .download_url
            .clone()
            .ok_or("Civitai offers no download for it")?,
        file_name: file.name.clone(),
        rename_generic: true,
        token: token.map(str::to_owned),
        token_hint: token_hint(token, CIVITAI_TOKEN_HINT, CIVITAI_REFUSED_HINT),
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a file size
        size_bytes: (file.size_kb > 0.0).then_some((file.size_kb * 1024.0) as u64),
        sha256: None,
    })
}

/// The family file's variant that fits the card.
fn huggingface(extra: ExtraFile, token: Option<&str>, memory: Option<u64>) -> Source {
    let file = extra.spec().download_for(memory);
    Source {
        url: file.url(),
        file_name: file.file_name().to_owned(),
        rename_generic: false,
        token: token.map(str::to_owned),
        token_hint: token_hint(token, HF_TOKEN_HINT, HF_REFUSED_HINT),
        size_bytes: Some(file.size_bytes),
        sha256: Sha256::parse(file.sha256).ok(),
    }
}
