//! Downloading a file found by a search: into the first folder of its kind,
//! checked against its hash, added to the library.

use std::collections::HashSet;

use picasso_domain::ResourceKind;
use picasso_downloader::Job;

use super::{FoundFile, ModelSource};
use crate::downloads::{
    DownloadEvent, DownloadReport, FileOutcome, Outcome, PlannedFile, check_space, local_path, run,
    token_hint,
};
use crate::{Service, ServiceError};

/// A file to download and what it is.
#[derive(Clone, Debug)]
pub struct Wanted {
    pub source: ModelSource,
    pub kind: ResourceKind,
    /// Name for people (and for the file, when its own name is generic).
    pub name: String,
    pub file: FoundFile,
}

impl Service {
    /// Downloads a found file, unless the library has it already.
    ///
    /// # Errors
    /// No hash to check it against, no folder for its kind, or no room.
    pub async fn download_found(
        &self,
        wanted: Wanted,
        mut on_event: impl FnMut(DownloadEvent),
    ) -> Result<DownloadReport, ServiceError> {
        let sha256 = wanted.file.sha256.clone().ok_or_else(|| {
            ServiceError::Io(format!(
                "{}: the source lists no SHA256 for it, so it can't be checked; not downloaded",
                wanted.file.name
            ))
        })?;
        let _one_run = self.download_lock.lock().await;
        let (index, _) = self.refreshed_index(|_| {}).await?;
        if let Some(entry) = index.find_by_sha256(&sha256) {
            return Ok(report(&wanted, Outcome::Downloaded(entry.path.clone())));
        }
        let folder = self
            .settings()
            .folders
            .for_kind(wanted.kind)
            .first()
            .cloned()
            .ok_or_else(|| ServiceError::Io(format!("no {} folder in the config", wanted.kind)))?;
        let token = match wanted.source {
            ModelSource::Civitai => self.settings().civitai_token.clone(),
            ModelSource::HuggingFace => self.settings().huggingface_token.clone(),
        };
        let civitai = wanted.source == ModelSource::Civitai;
        let file_name = wanted
            .file
            .name
            .rsplit('/')
            .next()
            .unwrap_or(&wanted.file.name);
        let planned = PlannedFile {
            kind: wanted.kind,
            name: wanted.name.clone(),
            sha256: sha256.clone(),
            token_hint: token_hint(civitai, token.as_deref()),
            size_bytes: wanted.file.size_bytes,
            job: Job {
                url: wanted.file.url.clone(),
                dest: local_path(
                    &folder,
                    file_name,
                    civitai.then_some(wanted.name.as_str()),
                    &sha256,
                    &mut HashSet::new(),
                ),
                token,
                sha256: Some(sha256),
            },
        };
        let files = [planned];
        check_space(&files)?;
        let results = run(&self.downloader, &files, &mut on_event).await;
        self.record(&files, &results).await?;
        let outcome = results.into_iter().next().map_or_else(
            || Outcome::Failed("not run".to_owned()),
            |r| r.map_or_else(Outcome::Failed, Outcome::Downloaded),
        );
        Ok(report(&wanted, outcome))
    }
}

fn report(wanted: &Wanted, outcome: Outcome) -> DownloadReport {
    DownloadReport {
        files: vec![FileOutcome {
            kind: wanted.kind,
            name: wanted.name.clone(),
            outcome,
        }],
    }
}
