//! The desktop window: recipe on the left, image on the right, history below.
//! A thin front end over [`picasso_service::Service`], like the CLI and MCP.

mod app;
mod batch;
mod browser;
mod editor;
mod finder;
mod footer;
mod gallery;
mod history;
mod import;
mod jobs;
mod mask;
mod message;
mod nodes;
mod photo;
mod preview;
mod prompt_box;
mod recipe_panel;
mod settings;
mod start_pane;
mod style;
mod viewer;
mod widgets;
mod workspace;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use picasso_service::{Gpu, Service, Settings};

/// What the Settings window edits.
#[derive(Clone, Debug, PartialEq, Eq)]
// Each bool is its own on/off setting, saved as such in the config file.
#[allow(clippy::struct_excessive_bools)]
pub struct Preferences {
    /// Holds `checkpoints/`, `loras/`, … (downloads go here).
    pub models_dir: PathBuf,
    /// Where images are saved.
    pub output_dir: PathBuf,
    /// Which card(s) render.
    pub gpu: Gpu,
    /// GB each card keeps free for other programs, by card number.
    pub keep_free: Vec<u32>,
    /// Saved Civitai token ("" = none).
    pub civitai_token: String,
    /// Saved Hugging Face token ("" = none).
    pub huggingface_token: String,
    /// Environment variables that override the saved tokens, if set.
    pub token_overrides: Vec<&'static str>,
    /// Serve MCP over HTTP while the window is open.
    pub mcp: bool,
    /// Show the strip of recent images under the picture.
    pub history: bool,
    /// Pictures per Generate.
    pub images: usize,
    /// Show the node editor (advanced).
    pub nodes: bool,
    /// Save clips as MP4 (Cisco's OpenH264, fetched on first use); else GIF.
    pub mp4: bool,
}

/// Reads and writes [`Preferences`] (the app's config file).
pub trait PreferencesStore: Send + Sync + std::fmt::Debug {
    /// The current preferences.
    fn load(&self) -> anyhow::Result<Preferences>;
    /// Saves them and returns the service settings they amount to.
    fn save(&self, preferences: &Preferences) -> anyhow::Result<Settings>;
    /// Saves only how many pictures Generate makes.
    fn save_images(&self, images: usize) -> anyhow::Result<()>;
}

/// Everything the window needs.
#[derive(Debug)]
pub struct Launch {
    pub service: Service,
    pub store: Arc<dyn PreferencesStore>,
    /// Where MCP is served when it is on.
    pub mcp_address: SocketAddr,
}

/// Opens the window and returns when it is closed.
pub fn run(launch: Launch) -> iced::Result {
    application(launch).run()
}

/// The window as an iced program, for [`run`] and headless drivers.
///
/// # Panics
///
/// If iced boots the program twice (it boots it once).
pub fn application(launch: Launch) -> iced::Application<impl iced::Program + 'static> {
    let launch = std::sync::Mutex::new(Some(launch));
    iced::application(
        move || {
            let launch = launch
                .lock()
                .expect("boot runs once")
                .take()
                .expect("boot runs once");
            app::App::boot(launch)
        },
        app::App::update,
        app::App::view,
    )
    .title("Picasso")
    .theme(|_: &app::App| style::theme())
    .subscription(app::App::subscription)
    .window(window())
}

/// The main window: its size, its icon, and on Linux the app id that ties it
/// to the menu entry (`StartupWMClass=picasso`), so docks show the right icon.
fn window() -> iced::window::Settings {
    iced::window::Settings {
        size: iced::Size::new(1360.0, 860.0),
        icon: iced::window::icon::from_file_data(include_bytes!("../assets/icon.png"), None).ok(),
        #[cfg(target_os = "linux")]
        platform_specific: iced::window::settings::PlatformSpecific {
            application_id: "picasso".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_window_has_its_icon() {
        assert!(super::window().icon.is_some());
    }
}
