//! Service calls as iced tasks: progress arrives as messages, then the result.

use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use iced::Task;
use iced::futures::SinkExt;
use iced::futures::channel::mpsc::Sender;
use iced::task;
use iced::widget::image::Handle;
use picasso_service::domain::{Recipe, Sha256, Source};
use picasso_service::{ModelFilter, SeedChoice, Service};
use tokio::sync::broadcast::error::RecvError;

use crate::message::{Folder, Message, Tool};

/// Images kept in the history strip.
pub const HISTORY: usize = 60;
/// Longest side of a history thumbnail, in pixels.
const THUMBNAIL: u32 = 300;
/// How long a toast stays.
const TOAST: Duration = Duration::from_secs(6);

/// Runs `work` with a sender for progress messages; its result is the last message.
fn streamed<F, Fut>(work: F) -> Task<Message>
where
    F: FnOnce(Sender<Message>) -> Fut + Send + 'static,
    Fut: Future<Output = Message> + Send + 'static,
{
    Task::stream(iced::stream::channel(
        64,
        async move |mut sender: Sender<Message>| {
            let done = work(sender.clone()).await;
            let _ = sender.send(done).await;
        },
    ))
}

/// A progress callback that drops updates when the window is behind.
fn reporter<T: 'static>(
    sender: &Sender<Message>,
    wrap: fn(T) -> Message,
) -> impl FnMut(T) + Send + 'static {
    let mut sender = sender.clone();
    move |item| {
        let _ = sender.try_send(wrap(item));
    }
}

/// Every local model, with Civitai info.
pub fn catalog(service: Arc<Service>) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let models = service.models(ModelFilter::default(), scan).await;
        Message::Catalog(models.map_err(|e| e.to_string()))
    })
}

/// The newest images in the output folder.
pub fn history(service: Arc<Service>) -> Task<Message> {
    Task::perform(
        async move { service.history(HISTORY).await.unwrap_or_default() },
        Message::History,
    )
}

/// Every image in the output folder, for the gallery.
pub fn gallery(service: Arc<Service>) -> Task<Message> {
    Task::perform(
        async move { service.history(usize::MAX).await.unwrap_or_default() },
        Message::GalleryLoaded,
    )
}

/// Moves an image to the trash.
pub fn delete_image(service: Arc<Service>, path: PathBuf) -> Task<Message> {
    Task::perform(
        async move {
            let result = service.delete_image(&path).await.map_err(|e| e.to_string());
            (path, result)
        },
        |(path, result)| Message::ImageDeleted(path, result),
    )
}

/// Remembers which example image is a model's picture.
pub fn set_cover(service: Arc<Service>, sha: Sha256, preview: PathBuf) -> Task<Message> {
    Task::future(async move {
        if let Err(e) = service.set_cover(sha, preview).await {
            tracing::warn!("model picture not saved: {e}");
        }
    })
    .discard()
}

/// A small copy of an image for the history strip.
pub fn thumbnail(service: Arc<Service>, path: PathBuf) -> Task<Message> {
    Task::perform(
        async move {
            let bytes = service.thumbnail(&path, (2, 3), THUMBNAIL).await.ok();
            (path, bytes.map(Handle::from_bytes))
        },
        |(path, handle)| Message::Thumbnail(path, handle),
    )
}

/// Which files `recipe` needs and whether they are on disk.
pub fn resolve(service: Arc<Service>, recipe: Recipe, seq: u64) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let files = service.resolve(&recipe, scan).await;
        Message::Resolved(seq, files.map_err(|e| e.to_string()))
    })
}

/// Renders `recipe`.
/// Makes `count` pictures, each after the first with a random seed; each
/// arrives as it is done. Stops at the first failure (or cancel).
pub fn generate(service: Arc<Service>, recipe: Recipe, count: usize) -> Task<Message> {
    streamed(async move |mut sender| {
        let mut recipe = recipe;
        let mut made = 1;
        loop {
            let scan = reporter(&sender, Message::Scanning);
            let progress = reporter(&sender, Message::Progress);
            let result = service.generate(&recipe, scan, progress).await;
            let next = result.as_ref().ok().map(|report| {
                // As rendered: a LoRA that didn't fit stays out.
                let mut next = report.recipe.clone();
                next.sampling.seed = SeedChoice::Random.resolve();
                next
            });
            let message = Message::Generated(result.map(Box::new).map_err(|e| e.to_string()));
            match next {
                Some(next) if made < count => {
                    let _ = sender.send(message).await;
                    recipe = next;
                    made += 1;
                }
                _ => return message,
            }
        }
    })
}

/// Enlarges a picture.
pub fn upscale(service: Arc<Service>, job: picasso_service::Upscale) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let events = reporter(&sender, Message::Download);
        let progress = reporter(&sender, Message::Progress);
        let result = service.upscale(job, scan, events, progress).await;
        Message::Tool(Tool::Upscaled(
            result.map(|r| (r.path, r.notes)).map_err(|e| e.to_string()),
        ))
    })
}

/// Downloads what `recipe` is missing.
pub fn download(service: Arc<Service>, recipe: Recipe) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let events = reporter(&sender, Message::Download);
        let result = service.download_missing(&recipe, scan, events).await;
        Message::Downloaded(result.map_err(|e| e.to_string()))
    })
}

/// Downloads a model found online.
pub fn download_found(service: Arc<Service>, found: picasso_service::FoundModel) -> Task<Message> {
    streamed(async move |sender| {
        let events = reporter(&sender, Message::Download);
        let result = match service.main_file(&found).await {
            Ok(wanted) => service.download_found(wanted, events).await,
            Err(e) => Err(e),
        };
        Message::Downloaded(result.map_err(|e| e.to_string()))
    })
}

/// Imports a Civitai image link.
pub fn import_link(service: Arc<Service>, link: String) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let result = service.import_civitai(&link, scan).await;
        Message::Imported(result.map(Box::new).map_err(|e| e.to_string()), None)
    })
}

/// Imports the settings saved in a PNG.
pub fn import_png(service: Arc<Service>, path: PathBuf) -> Task<Message> {
    streamed(async move |sender| {
        let scan = reporter(&sender, Message::Scanning);
        let result = service.import_png(&path, scan).await;
        Message::Imported(result.map(Box::new).map_err(|e| e.to_string()), Some(path))
    })
}

/// The Civitai image a recipe came from, if there is one to show.
pub fn original(service: Arc<Service>, source: Source) -> Task<Message> {
    Task::perform(
        async move {
            service.original_image(&source).await.unwrap_or_else(|e| {
                tracing::warn!("original image: {e}");
                None
            })
        },
        Message::Original,
    )
}

/// Every image the service saves, whoever asked for it.
pub fn saved_images(service: &Service) -> Task<Message> {
    let mut saved = service.generated_images();
    Task::stream(iced::stream::channel(
        16,
        async move |mut sender: Sender<Message>| {
            loop {
                match saved.recv().await {
                    Ok(path) => {
                        if sender.send(Message::ImageSaved(path)).await.is_err() {
                            return;
                        }
                    }
                    Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => return,
                }
            }
        },
    ))
}

/// Serves MCP over HTTP until the handle is aborted.
pub fn mcp(service: Arc<Service>, address: SocketAddr) -> (Task<Message>, task::Handle) {
    Task::perform(picasso_mcp::serve_http(service, address), |result| {
        Message::McpStopped(match result {
            Ok(()) => "stopped".to_owned(),
            Err(e) => e.to_string(),
        })
    })
    .abortable()
}

/// Asks for a PNG to import.
pub fn pick_png() -> Task<Message> {
    Task::perform(
        async {
            rfd::AsyncFileDialog::new()
                .set_title("Import a PNG with its settings")
                .add_filter("PNG image", &["png"])
                .pick_file()
                .await
                .map(|f| f.path().to_path_buf())
        },
        Message::PngChosen,
    )
}

/// Asks for a picture to start from.
pub fn pick_picture() -> Task<Message> {
    Task::perform(picture_dialog(), |v| Message::Tool(Tool::StartChosen(v)))
}

/// Asks for an extra picture for the Edit tab.
pub fn pick_reference() -> Task<Message> {
    Task::perform(picture_dialog(), |v| {
        Message::Tool(Tool::ReferenceChosen(v))
    })
}

/// Asks for the voice a speech-to-video model lip-syncs to.
pub fn pick_voice() -> Task<Message> {
    Task::perform(
        async {
            let any = if picasso_service::ffmpeg().is_some() {
                &[
                    "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "mp4", "mov",
                ][..]
            } else {
                &["wav"][..]
            };
            rfd::AsyncFileDialog::new()
                .set_title("Choose a voice recording")
                .add_filter("Sound", any)
                .pick_file()
                .await
                .map(|f| f.path().to_path_buf())
        },
        |v| Message::Tool(Tool::VoiceChosen(v)),
    )
}

async fn picture_dialog() -> Option<PathBuf> {
    rfd::AsyncFileDialog::new()
        .set_title("Choose a picture")
        .add_filter("Picture", &["png", "jpg", "jpeg", "webp"])
        .pick_file()
        .await
        .map(|f| f.path().to_path_buf())
}

/// Asks for a folder.
pub fn pick_folder(which: Folder, start: PathBuf) -> Task<Message> {
    Task::perform(
        async move {
            rfd::AsyncFileDialog::new()
                .set_directory(start)
                .pick_folder()
                .await
                .map(|f| f.path().to_path_buf())
        },
        move |picked| Message::FolderChosen(which, picked),
    )
}

/// Clears toast `id` after a while.
pub fn expire_toast(id: u64) -> Task<Message> {
    Task::perform(tokio::time::sleep(TOAST), move |()| Message::ClearToast(id))
}
