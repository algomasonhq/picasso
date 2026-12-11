//! Finding models to download: search Civitai and Hugging Face by words,
//! type, family and base model; say whether a find fits the current
//! checkpoint, whether it is gated, and what its licence allows.

mod civitai;
mod download;
mod fit;
mod huggingface;

use picasso_domain::{ModelFamily, ResourceKind, Sha256};
use serde::Serialize;

pub use download::Wanted;

/// Where a model is published.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSource {
    Civitai,
    #[serde(rename = "huggingface")]
    HuggingFace,
}

impl ModelSource {
    /// Parses `civitai` / `huggingface` (or `hf`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "civitai" => Some(Self::Civitai),
            "huggingface" | "hugging_face" | "hf" => Some(Self::HuggingFace),
            _ => None,
        }
    }
}

/// How results are ordered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchSort {
    #[default]
    Popular,
    Newest,
    Liked,
}

/// What to look for.
#[derive(Clone, Debug, Default)]
pub struct ModelQuery {
    /// Words; empty = the most popular.
    pub text: String,
    pub kind: Option<ResourceKind>,
    /// Only models made for this family.
    pub family: Option<ModelFamily>,
    /// Civitai base-model label (e.g. `Illustrious`), finer than a family.
    pub base_model: Option<String>,
    /// `None` = both.
    pub source: Option<ModelSource>,
    pub sort: SearchSort,
    /// Include adult models.
    pub nsfw: bool,
    /// Results per source (1–50).
    pub limit: u32,
    /// Civitai's cursor for the next page.
    pub page: Option<String>,
}

/// A model found.
#[derive(Clone, Debug, Serialize)]
pub struct FoundModel {
    pub source: ModelSource,
    /// Civitai model id, or Hugging Face `owner/name`.
    pub id: String,
    pub name: String,
    pub kind: Option<ResourceKind>,
    pub creator: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub nsfw: bool,
    /// A small preview picture's URL.
    pub preview: Option<String>,
    /// Its web page.
    pub page_url: String,
    pub license: License,
    /// Why a download may be refused until something is done, if so.
    pub gated: Option<String>,
    /// Newest first. Hugging Face lists files only on `model_files`.
    pub versions: Vec<FoundVersion>,
}

/// One version of a model (Hugging Face: the repository's files).
#[derive(Clone, Debug, Serialize)]
pub struct FoundVersion {
    /// Civitai version id, or `main`.
    pub id: String,
    pub name: String,
    /// Civitai base-model label or Hugging Face base model repository.
    pub base_model: Option<String>,
    pub family: Option<ModelFamily>,
    pub trigger_words: Vec<String>,
    pub files: Vec<FoundFile>,
}

/// A downloadable file.
#[derive(Clone, Debug, Serialize)]
pub struct FoundFile {
    pub name: String,
    pub size_bytes: Option<u64>,
    /// Needed to download (the file is checked against it).
    pub sha256: Option<Sha256>,
    pub url: String,
    /// The version's main file.
    pub primary: bool,
}

/// What a model's licence allows, in brief.
#[derive(Clone, Debug, Default, Serialize)]
pub struct License {
    /// The licence's name, when given.
    pub name: Option<String>,
    /// `Some(false)` = not for commercial use.
    pub commercial: Option<bool>,
}

impl License {
    /// From a licence name: non-commercial ones say so in their name.
    #[must_use]
    pub fn named(name: &str) -> Self {
        let n = name.to_lowercase();
        let non_commercial = n.contains("non-commercial")
            || n.contains("noncommercial")
            || n.contains("-nc")
            || n.contains("_nc");
        Self {
            name: Some(name.to_owned()),
            commercial: if non_commercial { Some(false) } else { None },
        }
    }

    /// One line for people.
    #[must_use]
    pub fn summary(&self) -> String {
        let name = self.name.as_deref().unwrap_or("licence not stated");
        match self.commercial {
            Some(false) => format!("{name}: not for commercial use"),
            Some(true) => format!("{name}: commercial use allowed"),
            None => name.to_owned(),
        }
    }
}

/// Whether a find works with the current checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "fit", content = "family")]
pub enum Fit {
    /// Made for the current checkpoint's family.
    Fits,
    /// Made for another family; it won't work with the current checkpoint.
    OtherFamily(ModelFamily),
    /// A checkpoint: it replaces the current one.
    Checkpoint,
    /// No family known on one side.
    Unknown,
}

impl Fit {
    /// How a `kind` file made for `made_for` fits a recipe whose checkpoint
    /// is of family `current`.
    #[must_use]
    pub fn of(
        kind: Option<ResourceKind>,
        made_for: Option<ModelFamily>,
        current: Option<ModelFamily>,
    ) -> Self {
        match (kind, made_for, current) {
            (Some(ResourceKind::Checkpoint), ..) => Self::Checkpoint,
            (_, Some(a), Some(b)) if a == b => Self::Fits,
            (_, Some(a), Some(_)) => Self::OtherFamily(a),
            _ => Self::Unknown,
        }
    }

    /// One line for people, given the current checkpoint's family.
    #[must_use]
    pub fn summary(self, current: Option<ModelFamily>) -> String {
        let here = current.map_or("the current checkpoint", ModelFamily::label);
        match self {
            Self::Fits => format!("works with {here}"),
            Self::OtherFamily(f) => format!("made for {}; won't work with {here}", f.label()),
            Self::Checkpoint => "a checkpoint: use it instead of the current one".to_owned(),
            Self::Unknown => "family unknown".to_owned(),
        }
    }
}

/// Results of a search.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Found {
    pub models: Vec<FoundModel>,
    /// Pass as `page` for more Civitai results.
    pub next_page: Option<String>,
    /// Sources that failed, and why.
    pub errors: Vec<String>,
}

impl crate::Service {
    /// Searches Civitai and Hugging Face (or one of them).
    pub async fn search_models(&self, query: &ModelQuery) -> Found {
        let want = |s| query.source.is_none_or(|q| q == s);
        let (civitai, hf) = tokio::join!(
            async {
                if want(ModelSource::Civitai) {
                    Some(civitai::search(&self.civitai, query).await)
                } else {
                    None
                }
            },
            async {
                if want(ModelSource::HuggingFace) && query.page.is_none() {
                    Some(huggingface::search(self.hf_token(), query).await)
                } else {
                    None
                }
            }
        );
        let mut found = Found::default();
        match civitai {
            Some(Ok((models, next))) => {
                found.models.extend(models);
                found.next_page = next;
            }
            Some(Err(e)) => found.errors.push(format!("Civitai: {e}")),
            None => {}
        }
        match hf {
            Some(Ok(models)) => found.models.extend(models),
            Some(Err(e)) => found.errors.push(format!("Hugging Face: {e}")),
            None => {}
        }
        found
    }

    /// One model with every version and file.
    ///
    /// # Errors
    /// The source can't be reached or doesn't have it.
    pub async fn model_files(
        &self,
        source: ModelSource,
        id: &str,
    ) -> Result<FoundModel, crate::ServiceError> {
        let found = match source {
            ModelSource::Civitai => civitai::model(&self.civitai, id).await,
            ModelSource::HuggingFace => huggingface::model(self.hf_token(), id).await,
        };
        found.map_err(crate::ServiceError::Io)
    }

    /// A find's preview picture.
    ///
    /// # Errors
    /// The picture can't be fetched.
    pub async fn preview_bytes(&self, url: &str) -> Result<Vec<u8>, crate::ServiceError> {
        huggingface::fetch(url)
            .await
            .map_err(crate::ServiceError::Io)
    }

    /// The file a GUI download takes from a find: the one that fits this
    /// card (see [`fit::for_card`]).
    ///
    /// # Errors
    /// The source can't be reached or offers no file.
    pub async fn main_file(&self, found: &FoundModel) -> Result<Wanted, crate::ServiceError> {
        let full;
        let model = if found.versions.iter().any(|v| !v.files.is_empty()) {
            found
        } else {
            full = self.model_files(found.source, &found.id).await?;
            &full
        };
        let version = model.versions.first();
        let files = version.map(|v| v.files.as_slice()).unwrap_or_default();
        let file = fit::for_card(files, self.card_memory()).ok_or_else(|| {
            crate::ServiceError::Io(format!("{} offers no model file", found.name))
        })?;
        let kind = found.kind.ok_or_else(|| {
            crate::ServiceError::Io(format!("what kind of file {} is isn't known", found.name))
        })?;
        Ok(Wanted {
            source: found.source,
            kind,
            name: found.name.clone(),
            file: file.clone(),
        })
    }

    /// Of a version's files, the one to download for this card.
    #[must_use]
    pub fn file_for_card<'a>(&self, files: &'a [FoundFile]) -> Option<&'a FoundFile> {
        fit::for_card(files, self.card_memory())
    }

    /// Whether `file` fits this card; `None` when unknown.
    #[must_use]
    pub fn fits_card(&self, file: &FoundFile) -> Option<bool> {
        fit::fits(file, self.card_memory())
    }

    fn hf_token(&self) -> Option<&str> {
        self.settings().huggingface_token.as_deref()
    }
}

/// A file or model name as search words: no extension, version tags or
/// separators ("my_style_v2.safetensors" → "my style").
#[must_use]
pub fn search_words(name: &str) -> String {
    const EXTENSIONS: [&str; 7] = ["safetensors", "ckpt", "pt", "pth", "bin", "gguf", "sft"];
    let stem = name
        .rsplit_once('.')
        .filter(|(_, ext)| EXTENSIONS.contains(&ext.to_lowercase().as_str()))
        .map_or(name, |(s, _)| s);
    stem.split(|c: char| c == '_' || c == '-' || c.is_whitespace())
        .filter(|w| !w.is_empty())
        .filter(|w| {
            let w = w.to_lowercase();
            !(w.starts_with('v') && w[1..].chars().all(|c| c.is_ascii_digit() || c == '.'))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_become_search_words() {
        assert_eq!(search_words("my_style_v2.safetensors"), "my style");
        assert_eq!(search_words("Cool Look v1.5"), "Cool Look");
        assert_eq!(search_words("detail-tweaker"), "detail tweaker");
        assert_eq!(search_words("SDXL 1.0 base"), "SDXL 1.0 base");
    }

    #[test]
    fn non_commercial_licences_say_so() {
        assert_eq!(
            License::named("flux-1-dev-non-commercial-license").commercial,
            Some(false)
        );
        assert_eq!(License::named("cc-by-nc-4.0").commercial, Some(false));
        assert_eq!(License::named("apache-2.0").commercial, None);
    }

    #[test]
    fn fit_compares_families() {
        let lora = Some(ResourceKind::Lora);
        let (xl, sd1) = (Some(ModelFamily::Sdxl), Some(ModelFamily::Sd1));
        assert_eq!(Fit::of(lora, xl, xl), Fit::Fits);
        assert_eq!(Fit::of(lora, sd1, xl), Fit::OtherFamily(ModelFamily::Sd1));
        assert_eq!(
            Fit::of(Some(ResourceKind::Checkpoint), sd1, xl),
            Fit::Checkpoint
        );
        assert_eq!(Fit::of(lora, None, xl), Fit::Unknown);
        assert!(Fit::of(lora, sd1, xl).summary(xl).contains("won't work"));
    }
}
