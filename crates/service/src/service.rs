//! The single entry point for every front end (CLI, MCP, GUI).

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use picasso_civitai::{Client, Imported, import_image, import_infotext, parse_image_link};
use picasso_domain::{Recipe, ResourceKind, Sha256};
use picasso_downloader::Downloader;
use picasso_library::{Availability, Index, RefreshStats, Resolution, resolve};

use crate::catalog::{InfoCache, ModelFilter, ModelInfo};
use crate::downloads::{
    DownloadEvent, DownloadReport, Fetching, FileOutcome, Outcome, PlannedFile, Tokens,
    check_space, plan, run,
};
use crate::error::ServiceError;
use crate::generate::{GpuPool, HistoryItem, locate, png, preview, recent};
use crate::report::{ImportReport, ResourceStatus, fill_local_hashes, statuses};
use crate::settings::Settings;

/// Progress while the library hashes new or changed files.
#[derive(Clone, Debug)]
pub struct ScanProgress {
    /// 1-based position among files to hash.
    pub current: usize,
    /// Files to hash.
    pub total: usize,
    /// File being hashed.
    pub path: PathBuf,
    /// Its size in bytes.
    pub size: u64,
}

/// Callback for scan progress; runs on a background thread.
pub trait OnScan: FnMut(ScanProgress) + Send + 'static {}
impl<F: FnMut(ScanProgress) + Send + 'static> OnScan for F {}

/// Download rounds: recipe files first, then what their family implies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Round {
    RecipeFiles,
    FamilyExtras,
}

/// Picasso's operations.
#[derive(Debug)]
pub struct Service {
    settings: Settings,
    pub(crate) civitai: Client,
    pub(crate) downloader: Downloader,
    pub(crate) info_cache: InfoCache,
    gpu: OnceLock<Arc<GpuPool>>,
    /// One index read-modify-write at a time (images render concurrently).
    index_lock: tokio::sync::Mutex<()>,
    /// One download run at a time, so two never write the same file.
    pub(crate) download_lock: tokio::sync::Mutex<()>,
    /// Every finished image, whichever front end asked for it.
    pub(crate) generated: tokio::sync::broadcast::Sender<PathBuf>,
}

impl Service {
    /// Creates the service.
    pub fn new(settings: Settings) -> Result<Self, ServiceError> {
        let civitai = Client::new(settings.civitai_token.clone())?;
        let downloader = Downloader::new()?;
        settings.apply_keep_free(&picasso_engine::gpus());
        Ok(Self {
            info_cache: InfoCache::new(&settings.cache_dir),
            settings,
            civitai,
            downloader,
            gpu: OnceLock::new(),
            index_lock: tokio::sync::Mutex::new(()),
            download_lock: tokio::sync::Mutex::new(()),
            generated: tokio::sync::broadcast::channel(16).0,
        })
    }

    /// The settings in use.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Paths of images as they are saved, from any front end (the GUI
    /// shows what an MCP client renders).
    #[must_use]
    pub fn generated_images(&self) -> tokio::sync::broadcast::Receiver<PathBuf> {
        self.generated.subscribe()
    }

    pub(crate) fn civitai(&self) -> &Client {
        &self.civitai
    }

    pub(crate) fn downloader(&self) -> &Downloader {
        &self.downloader
    }

    /// Re-indexes the model folders.
    pub async fn scan(&self, on_progress: impl OnScan) -> Result<RefreshStats, ServiceError> {
        Ok(self.refreshed_index(on_progress).await?.1)
    }

    /// Imports a Civitai image link into a recipe and checks its files.
    pub async fn import_civitai(
        &self,
        link: &str,
        on_progress: impl OnScan,
    ) -> Result<ImportReport, ServiceError> {
        let link = parse_image_link(link)?;
        let imported = import_image(&self.civitai, &link).await?;
        self.finish_import(imported, on_progress).await
    }

    /// Checks an imported recipe's files and fills in hashes of local files found by name.
    async fn finish_import(
        &self,
        imported: Imported,
        on_progress: impl OnScan,
    ) -> Result<ImportReport, ServiceError> {
        let (index, _) = self.refreshed_index(on_progress).await?;
        let mut recipe = imported.recipe;
        if imported
            .notes
            .contains(&picasso_civitai::ImportNote::NoSettings)
        {
            // Nothing to reproduce: start somewhere new.
            recipe.sampling.seed = crate::SeedChoice::Random.resolve();
        }
        let resolutions = resolve(&recipe, &index);
        fill_local_hashes(&mut recipe, &resolutions);
        let mut notes: Vec<String> = imported.notes.iter().map(ToString::to_string).collect();
        notes.extend(imported.warnings.iter().map(ToString::to_string));
        Ok(ImportReport {
            recipe,
            resources: statuses(resolutions, &imported.resources, self.card_memory()),
            notes,
        })
    }

    /// Checks which files a recipe needs and whether they are on disk.
    pub async fn resolve(
        &self,
        recipe: &Recipe,
        on_progress: impl OnScan,
    ) -> Result<Vec<ResourceStatus>, ServiceError> {
        let (index, _) = self.refreshed_index(on_progress).await?;
        Ok(statuses(resolve(recipe, &index), &[], self.card_memory()))
    }

    /// Local models with Civitai names, families, trigger words and previews.
    /// Files not seen before are looked up on Civitai in one go; without a
    /// connection the list still works, with file names only.
    pub async fn models(
        &self,
        filter: ModelFilter,
        on_scan: impl OnScan,
    ) -> Result<Vec<ModelInfo>, ServiceError> {
        let (index, _) = self.refreshed_index(on_scan).await?;
        let hashes = index.entries().iter().map(|e| e.sha256.clone()).collect();
        if let Err(e) =
            crate::catalog::sync(&self.civitai, &self.downloader, &self.info_cache, hashes).await
        {
            tracing::warn!("model info not updated: {e}");
        }
        let cache = self.info_cache.clone();
        Ok(tokio::task::spawn_blocking(move || {
            crate::catalog::list(index.entries(), &cache, filter)
        })
        .await?)
    }

    /// Makes `preview` the picture of the model with this hash, wherever the
    /// model is shown.
    pub async fn set_cover(&self, sha256: Sha256, preview: PathBuf) -> Result<(), ServiceError> {
        let cache = self.info_cache.clone();
        tokio::task::spawn_blocking(move || cache.set_cover(&sha256, &preview))
            .await?
            .map_err(|e| ServiceError::Io(e.to_string()))
    }

    /// The one local model of `kind` that `query` names (file name, Civitai
    /// name, part of either, or a hash prefix).
    pub async fn find_model(
        &self,
        kind: ResourceKind,
        query: &str,
        on_scan: impl OnScan,
    ) -> Result<ModelInfo, ServiceError> {
        let filter = ModelFilter {
            kind: Some(kind),
            family: None,
        };
        let models = self.models(filter, on_scan).await?;
        Ok(crate::catalog::find(&models, kind, query)?.clone())
    }

    /// Downloads every missing file of `recipe` into the first folder of its
    /// kind, verifies it and adds it to the library. Family extras (Flux text
    /// encoders…) come second, once the checkpoint is on disk and we can see
    /// whether it bundles them.
    pub async fn download_missing(
        &self,
        recipe: &Recipe,
        on_scan: impl OnScan,
        mut on_event: impl FnMut(DownloadEvent),
    ) -> Result<DownloadReport, ServiceError> {
        // Dropping this future stops the downloads; parts stay resumable.
        let _one_run = self.download_lock.lock().await;
        let mut files = self
            .download_round(recipe, Round::RecipeFiles, on_scan, &mut on_event)
            .await?;
        // Round one recorded its downloads, so nothing needs hashing here.
        let extras = self
            .download_round(recipe, Round::FamilyExtras, |_| {}, &mut on_event)
            .await?;
        files.extend(extras);
        Ok(DownloadReport { files })
    }

    async fn download_round(
        &self,
        recipe: &Recipe,
        round: Round,
        on_scan: impl OnScan,
        on_event: &mut impl FnMut(DownloadEvent),
    ) -> Result<Vec<FileOutcome>, ServiceError> {
        let (index, _) = self.refreshed_index(on_scan).await?;
        let resolutions = resolve(recipe, &index);
        let checkpoint_ready = resolutions.iter().any(|r| {
            r.kind == ResourceKind::Checkpoint && matches!(r.availability, Availability::Local(_))
        });
        let (wanted, waiting): (Vec<_>, Vec<_>) = resolutions
            .into_iter()
            .filter(|r| r.extra.is_some() == (round == Round::FamilyExtras))
            .partition(|r| r.extra.is_none() || checkpoint_ready);

        let fetched = self.fetch(Some(recipe), &wanted, on_event).await?;
        let waiting = waiting
            .into_iter()
            .filter(|r| !matches!(r.availability, Availability::Local(_)))
            .map(|r| FileOutcome {
                kind: r.kind,
                name: r.name,
                outcome: Outcome::Skipped("needs the checkpoint first".to_owned()),
            });
        Ok(fetched.into_iter().chain(waiting).collect())
    }

    /// Downloads the missing files among `wanted` and adds them to the index.
    pub(crate) async fn fetch(
        &self,
        recipe: Option<&Recipe>,
        wanted: &[Resolution],
        on_event: &mut impl FnMut(DownloadEvent),
    ) -> Result<Vec<FileOutcome>, ServiceError> {
        let fetching = Fetching {
            tokens: Tokens {
                civitai: self.settings.civitai_token.as_deref(),
                huggingface: self.settings.huggingface_token.as_deref(),
            },
            memory: self.card_memory(),
        };
        let plan = plan(
            &self.civitai,
            recipe,
            wanted,
            &self.settings.folders,
            fetching,
        )
        .await;
        check_space(&plan.files)?;
        let results = run(&self.downloader, &plan.files, on_event).await;
        self.record(&plan.files, &results).await?;
        let downloaded = plan
            .files
            .iter()
            .zip(results)
            .map(|(f, result)| FileOutcome {
                kind: f.kind,
                name: f.name.clone(),
                outcome: result.map_or_else(Outcome::Failed, Outcome::Downloaded),
            });
        let skipped = plan.skipped.into_iter().map(|s| FileOutcome {
            kind: s.kind,
            name: s.name,
            outcome: Outcome::Skipped(s.reason),
        });
        Ok(downloaded.chain(skipped).collect())
    }

    /// Stops the image being rendered now, if any.
    pub fn cancel_generation(&self) {
        if let Some(gpu) = self.gpu.get() {
            gpu.cancel();
        }
    }

    /// Imports a PNG: the exact recipe when Picasso made it, otherwise its
    /// A1111 / Forge settings, with files identified on Civitai by hash.
    pub async fn import_png(
        &self,
        path: &Path,
        on_scan: impl OnScan,
    ) -> Result<ImportReport, ServiceError> {
        let file = path.to_path_buf();
        let text = tokio::task::spawn_blocking(move || png::read(&file))
            .await?
            .map_err(|e| ServiceError::Io(format!("{}: {e}", path.display())))?;
        let recipe = match (text.recipe, text.parameters) {
            (Some(toml), _) => {
                Recipe::from_toml(&toml).map_err(|e| ServiceError::Io(e.to_string()))?
            }
            (None, Some(parameters)) => {
                let size = Some((text.width, text.height));
                let imported = import_infotext(&self.civitai, &parameters, size).await?;
                return self.finish_import(imported, on_scan).await;
            }
            (None, None) => {
                return Err(ServiceError::Io(
                    "this PNG has no generation settings".into(),
                ));
            }
        };
        let resources = self.resolve(&recipe, on_scan).await?;
        Ok(ImportReport {
            recipe,
            resources,
            notes: Vec::new(),
        })
    }

    /// The `limit` newest images in the output folder, with their recipes.
    pub async fn history(&self, limit: usize) -> Result<Vec<HistoryItem>, ServiceError> {
        let dir = self.settings.output_dir.clone();
        Ok(tokio::task::spawn_blocking(move || recent(&dir, limit)).await?)
    }

    /// Moves a generated image to the system trash (so it can be restored).
    /// Only images inside the output folder are accepted.
    pub async fn delete_image(&self, path: &Path) -> Result<(), ServiceError> {
        let file = path.to_path_buf();
        let out = self.settings.output_dir.clone();
        tokio::task::spawn_blocking(move || {
            let inside = file
                .canonicalize()
                .ok()
                .zip(out.canonicalize().ok())
                .is_some_and(|(f, o)| f.starts_with(o));
            if !inside {
                return Err(ServiceError::Io(format!(
                    "{}: not an image Picasso made",
                    file.display()
                )));
            }
            // A clip goes with its first frame.
            if let Some(video) = crate::render::video_path(&file) {
                trash::delete(&video)
                    .map_err(|e| ServiceError::Io(format!("{}: {e}", video.display())))?;
            }
            trash::delete(&file).map_err(|e| ServiceError::Io(format!("{}: {e}", file.display())))
        })
        .await?
    }

    /// The image a history id (`YYYY-MM-DD/HHMMSS-seed`) or a path names.
    #[must_use]
    pub fn image_path(&self, id_or_path: &str) -> PathBuf {
        locate(&self.settings.output_dir, id_or_path)
    }

    /// An image as a JPEG no larger than `max_side` pixels on either side.
    pub async fn preview(&self, path: &Path, max_side: u32) -> Result<Vec<u8>, ServiceError> {
        let file = path.to_path_buf();
        tokio::task::spawn_blocking(move || preview::jpeg(&file, max_side))
            .await?
            .map_err(|e| ServiceError::Io(format!("{}: {e}", path.display())))
    }

    /// The start picture with where `input` repaints tinted red, as a JPEG no
    /// larger than `max_side`, and the share of the picture repainted.
    ///
    /// # Errors
    /// The picture or mask file can't be read, or there is no mask.
    pub async fn mask_preview(
        &self,
        input: &picasso_domain::InputImage,
        max_side: u32,
    ) -> Result<(Vec<u8>, f64), ServiceError> {
        let input = input.clone();
        tokio::task::spawn_blocking(move || {
            let picture = crate::generate::source::read(&input.path)?.to_rgb8();
            let (w, h) = picture.dimensions();
            let mask = crate::generate::painted::mask(&input, w, h)?
                .ok_or_else(|| "give mask, mask_shapes or both".to_owned())?;
            preview::masked(&picture, &mask, max_side).map_err(|e| e.to_string())
        })
        .await?
        .map_err(ServiceError::Io)
    }

    /// The centre of an image cut to `aspect` (width, height), as a JPEG no
    /// larger than `max_side`: for tiles that show the whole thumbnail.
    pub async fn thumbnail(
        &self,
        path: &Path,
        aspect: (u32, u32),
        max_side: u32,
    ) -> Result<Vec<u8>, ServiceError> {
        let file = path.to_path_buf();
        tokio::task::spawn_blocking(move || preview::thumbnail(&file, aspect, max_side))
            .await?
            .map_err(|e| ServiceError::Io(format!("{}: {e}", path.display())))
    }

    /// How many images render at once (one per card in use).
    pub fn parallel_images(&self) -> Result<usize, ServiceError> {
        Ok(self.gpu()?.width())
    }

    /// Memory of the card models must fit on (see `Gpu::memory`).
    pub(crate) fn card_memory(&self) -> Option<u64> {
        let gpus = self.settings.usable(&picasso_engine::gpus());
        self.settings.gpu.memory(&gpus)
    }

    pub(crate) fn gpu(&self) -> Result<&GpuPool, ServiceError> {
        if let Some(gpu) = self.gpu.get() {
            return Ok(gpu.as_ref());
        }
        let gpus = picasso_engine::gpus();
        if gpus.is_empty() {
            return Err(ServiceError::NoGpu);
        }
        let devices = self.settings.gpu.devices(&self.settings.usable(&gpus));
        let pool =
            GpuPool::start(devices).map_err(|e| ServiceError::Io(format!("GPU thread: {e}")))?;
        let pool = self.gpu.get_or_init(|| Arc::new(pool));
        crate::generate::track(pool);
        Ok(pool.as_ref())
    }

    /// Adds verified downloads to the index without hashing them again.
    pub(crate) async fn record(
        &self,
        files: &[PlannedFile],
        results: &[Result<PathBuf, String>],
    ) -> Result<(), ServiceError> {
        let done: Vec<(PathBuf, ResourceKind, Sha256)> = files
            .iter()
            .zip(results)
            .filter_map(|(f, r)| Some((r.as_ref().ok()?.clone(), f.kind, f.sha256.clone())))
            .collect();
        if done.is_empty() {
            return Ok(());
        }
        let path = self.settings.index_path.clone();
        let _guard = self.index_lock.lock().await;
        tokio::task::spawn_blocking(move || {
            let mut index = Index::load(&path)?;
            for (file, kind, sha256) in done {
                index.record(&file, kind, sha256)?;
            }
            index.save(&path)?;
            Ok(())
        })
        .await?
    }

    /// Loads, refreshes and saves the index on a blocking thread (hashing is CPU and disk bound).
    pub(crate) async fn refreshed_index(
        &self,
        mut on_progress: impl OnScan,
    ) -> Result<(Index, RefreshStats), ServiceError> {
        let folders = self.settings.folders.clone();
        let path = self.settings.index_path.clone();
        let _guard = self.index_lock.lock().await;
        tokio::task::spawn_blocking(move || {
            let mut index = Index::load(&path)?;
            let stats = index.refresh(&folders, &mut |p| {
                on_progress(ScanProgress {
                    current: p.current,
                    total: p.total,
                    path: p.path.to_path_buf(),
                    size: p.size,
                });
            });
            index.save(&path)?;
            Ok((index, stats))
        })
        .await?
    }
}
