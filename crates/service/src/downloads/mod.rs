//! Downloading the files a recipe is missing.

mod naming;
mod plan;
mod run;
mod space;

use std::path::PathBuf;

use picasso_domain::ResourceKind;

pub(crate) use naming::local_path;
pub(crate) use plan::source_hint as token_hint;
pub use plan::{Fetching, PlannedFile, Tokens, plan};
pub use run::{DownloadEvent, run};
pub use space::{NoSpace, check as check_space};

/// How one file ended up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// On disk and verified.
    Downloaded(PathBuf),
    /// Tried and failed (a resumable part file may remain).
    Failed(String),
    /// Not tried.
    Skipped(String),
}

/// One file of a download run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileOutcome {
    pub kind: ResourceKind,
    pub name: String,
    pub outcome: Outcome,
}

/// Result of downloading a recipe's missing files. Empty if nothing was missing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DownloadReport {
    pub files: Vec<FileOutcome>,
}

impl DownloadReport {
    /// True when every file is on disk now.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.files
            .iter()
            .all(|f| matches!(f.outcome, Outcome::Downloaded(_)))
    }
}
