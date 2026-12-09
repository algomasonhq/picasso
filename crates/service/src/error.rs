//! Service errors: one enum front ends can display directly.

/// A failed service operation.
#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    /// Not a Civitai image link.
    #[error(transparent)]
    Link(#[from] picasso_civitai::LinkError),
    /// Import produced no recipe.
    #[error(transparent)]
    Import(#[from] picasso_civitai::ImportError),
    /// Civitai client setup failed.
    #[error(transparent)]
    Api(#[from] picasso_civitai::ApiError),
    /// Downloader setup failed.
    #[error(transparent)]
    Download(#[from] picasso_downloader::DownloadError),
    /// Library index problem.
    #[error(transparent)]
    Library(#[from] picasso_library::LibraryError),
    /// A model name matched no local file or several.
    #[error(transparent)]
    Find(#[from] crate::catalog::FindError),
    /// A disk can't hold the downloads.
    #[error(transparent)]
    NoSpace(#[from] crate::downloads::NoSpace),
    /// Files the recipe needs are not on disk.
    #[error("missing files (download them first): {}", .0.join(", "))]
    MissingFiles(Vec<String>),
    /// A recipe that can't be fixed automatically (size, steps…).
    #[error(transparent)]
    Invalid(#[from] picasso_domain::ValidationError),
    /// A LoRA to remove matched none or several.
    #[error(transparent)]
    LoraMatch(#[from] picasso_domain::LoraMatchError),
    /// A checkpoint whose family Picasso doesn't know.
    #[error("the model family of \"{0}\" is unknown; pick another checkpoint")]
    UnknownFamily(String),
    /// The recipe has no checkpoint.
    #[error("the recipe has no checkpoint")]
    NoCheckpoint,
    /// Rendering failed.
    #[error("{}", engine_message(.0))]
    Engine(#[from] picasso_engine::EngineError),
    /// The GPU backend sees no card.
    #[error(
        "no GPU found for this build ({}): {}",
        picasso_engine::BACKEND,
        picasso_engine::DRIVER_HINT
    )]
    NoGpu,
    /// Writing or reading an image or recipe failed.
    #[error("{0}")]
    Io(String),
    /// A background task panicked or was cancelled.
    #[error("internal task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
}

/// Engine errors in words people can act on; the rest as sd.cpp put them.
fn engine_message(e: &picasso_engine::EngineError) -> String {
    use picasso_engine::{EngineError, Status};
    match e {
        EngineError::Sd {
            status: Status::OutOfMemory,
            ..
        } => "the GPU ran out of memory: try a smaller size, close other programs using the \
              GPU, or use both cards (Settings → GPU → split)"
            .to_owned(),
        EngineError::Sd {
            status: Status::LoadFailed,
            detail,
            ..
        } => format!(
            "a model file could not be loaded (damaged, or a format this version can't read): {detail}"
        ),
        other => other.to_string(),
    }
}
