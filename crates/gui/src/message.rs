//! Everything that can happen in the window.

use std::path::PathBuf;

use iced::widget::text_editor;
use picasso_service::UpscaleMethod;

use crate::mask::Brush;
use crate::workspace::{Tab, UseAs};
use picasso_service::domain::{ModelFamily, ResourceKind, Rng, Sampler, Scheduler, Sha256, Size};
use picasso_service::{
    DownloadEvent, DownloadReport, GenerateProgress, GenerateReport, HistoryItem, ImportReport,
    ModelInfo, ResourceStatus, ScanProgress,
};

/// A recipe number field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Number {
    Seed,
    Steps,
    Cfg,
    Guidance,
    ClipSkip,
    HiresScale,
    HiresDenoise,
}

/// A prompt box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptBox {
    Positive,
    Negative,
}

/// A folder in the Settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Folder {
    Models,
    Output,
}

/// A Settings field that takes text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsText {
    Folder(Folder),
    CivitaiToken,
    HuggingfaceToken,
}

#[derive(Debug, Clone)]
pub enum Message {
    // Loading
    Catalog(Result<Vec<ModelInfo>, String>),
    History(Vec<HistoryItem>),
    Thumbnail(PathBuf, Option<iced::widget::image::Handle>),
    Resolved(u64, Result<Vec<ResourceStatus>, String>),
    Scanning(ScanProgress),
    ImageSaved(PathBuf),
    Original(Option<PathBuf>),
    McpStopped(String),

    // Recipe fields
    Prompt(PromptBox, text_editor::Action),
    /// Open a prompt in the large editor.
    ExpandPrompt(PromptBox),
    NumberChanged(Number, String),
    RandomSeed,
    ToggleSeedLock,
    SizePicked(Size),
    SamplerPicked(Sampler),
    SchedulerPicked(Option<Scheduler>),
    RngPicked(Rng),
    VaePicked(Option<Sha256>),
    ToggleAdvanced,
    LoraWeight(usize, f32),
    RemoveLora(usize),
    RemoveEmbedding(usize),
    New,

    // Model browser
    OpenBrowser(ResourceKind),
    /// Browse for a file to put in place of the add-on at this index.
    Replace(ResourceKind, usize),
    BrowserSearch(String),
    BrowserFamily(Option<ModelFamily>),
    Carousel(Sha256, isize),
    Pick(Sha256),
    Finder(crate::finder::Finder),
    /// Search online for a model of this kind by name.
    FindOnline(ResourceKind, String),

    // Import
    ToggleImportMenu,
    OpenImportLink,
    ImportLinkChanged(String),
    ImportLink,
    ImportPng,
    PngChosen(Option<PathBuf>),
    FileDropped(PathBuf),
    Imported(Result<Box<ImportReport>, String>, Option<PathBuf>),

    // Downloads
    DownloadMissing,
    Download(DownloadEvent),
    Downloaded(Result<DownloadReport, String>),
    CancelDownloads,

    // Rendering
    Generate,
    Progress(GenerateProgress),
    Generated(Result<Box<GenerateReport>, String>),
    Cancel,
    ShowShot(usize),

    // Gallery and images
    OpenGallery,
    GalleryLoaded(Vec<HistoryItem>),
    GalleryMore,
    /// Show this image large (`None`: back to the grid).
    GalleryOpen(Option<usize>),
    /// Newer (-1) or older (+1) image.
    GalleryStep(isize),
    GalleryHover(Option<usize>),
    /// The history thumbnail under the mouse.
    ShotHover(Option<usize>),
    /// Load an image's recipe in the window.
    UseImage(PathBuf),
    OpenImage(PathBuf),
    RevealImage(PathBuf),
    DeleteImage(PathBuf),
    ImageDeleted(PathBuf, Result<(), String>),

    // Settings
    OpenSettings,
    SettingsText(SettingsText, String),
    SettingsGpu(GpuOption),
    /// Card number, GB it keeps free.
    SettingsKeepFree(usize, u32),
    SettingsMcp(bool),
    SettingsHistory(bool),
    SettingsNodes(bool),
    SettingsMp4(bool),
    /// The node editor.
    Nodes(crate::nodes::NodeMsg),
    /// The full-screen photo viewer.
    Photo(crate::photo::PhotoMsg),
    SettingsPage(SettingsPage),
    SettingsSearch(String),
    BrowseFolder(Folder),
    FolderChosen(Folder, Option<PathBuf>),
    SaveSettings,

    /// Tabs, start pictures and their tools.
    Tool(Tool),

    // Window
    CloseModal,
    ClearToast(u64),
    Escape,
    /// Left (-1) or right (+1) arrow, outside text boxes.
    Arrow(isize),
    /// The Delete key, outside text boxes.
    DeleteKey,
}

/// Tabs, start pictures and their tools.
#[derive(Debug, Clone)]
pub enum Tool {
    Tab(Tab),
    /// Open this image in a tab as its start picture.
    SendTo(Tab, PathBuf),
    ChooseStart,
    StartChosen(Option<PathBuf>),
    ClearStart,
    /// Edit: ask for another picture the instruction can refer to.
    AddReference,
    ReferenceChosen(Option<PathBuf>),
    RemoveReference(usize),
    /// Video, speech-to-video: ask for the voice recording.
    PickVoice,
    VoiceChosen(Option<PathBuf>),
    RemoveVoice,
    Strength(f32),
    /// Image: keep the picture's outlines, or not.
    KeepOutlines(bool),
    /// Image, used as a layout: what to follow.
    ControlKind(picasso_service::domain::ControlKind),
    /// Image: what the picture is for.
    UseAs(UseAs),
    /// Video: how many seconds the clip runs.
    Seconds(f32),
    BrushSize(f32),
    Erase(bool),
    /// Inpaint: keep the painted area and repaint the rest.
    KeepPainted(bool),
    MaskStroke(Brush),
    MaskUndo,
    MaskClear,
    Grow(Grow),
    UpscaleMethod(UpscaleMethod),
    UpscaleScale(u32),
    Upscale,
    /// The new picture and notes.
    Upscaled(Result<(PathBuf, Vec<String>), String>),
    /// Make the picture bigger when it is done (hires fix).
    WhenDone(bool),
    /// Pictures per Generate, as typed.
    BatchSize(String),
    /// Show picture N of the batch big.
    Zoom(usize),
    /// Show all the pictures of the batch.
    Grid,
    /// Show the start picture beside the result, or not.
    Compare(bool),
}

/// Ways to give an outpaint more room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grow {
    Left,
    Right,
    Up,
    Down,
    Wider,
    Taller,
    Reset,
}

/// A page of the Settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsPage {
    General,
    Models,
    Accounts,
    Performance,
    Connections,
    About,
}

/// A GPU choice as the Settings window lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuOption {
    pub gpu: picasso_service::Gpu,
    pub label: String,
}

impl std::fmt::Display for GpuOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}
