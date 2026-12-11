//! Import ▾: a Civitai link or a PNG (also by dropping it on the window),
//! and downloading what the imported recipe is missing.

use std::path::PathBuf;

use iced::widget::{button, column, container, mouse_area, row, space, stack, text, text_input};
use iced::{Element, Length, Padding, Task};
use picasso_service::{DownloadEvent, DownloadReport, ImportReport, Outcome};

use crate::app::{App, Downloads, Modal};
use crate::editor::Form;
use crate::jobs;
use crate::message::Message;
use crate::style;
use crate::widgets::{self, ghost};

/// Focus target of the link box.
pub const LINK_INPUT: &str = "import-link";

/// The "Import from Civitai" dialog.
#[derive(Debug, Default)]
pub struct LinkDialog {
    pub link: String,
    pub error: Option<String>,
}

impl App {
    /// Messages of importing and downloading.
    pub fn import_update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::ToggleImportMenu => {
                self.import_menu = !self.import_menu;
                Task::none()
            }
            Message::OpenImportLink => {
                self.import_menu = false;
                self.modal = Some(Modal::ImportLink(LinkDialog::default()));
                iced::widget::operation::focus(crate::import::LINK_INPUT)
            }
            Message::ImportLinkChanged(link) => {
                if let Some(Modal::ImportLink(d)) = &mut self.modal {
                    d.link = link;
                    d.error = None;
                }
                Task::none()
            }
            Message::ImportLink => self.import_link(),
            Message::ImportPng => {
                self.import_menu = false;
                jobs::pick_png()
            }
            Message::PngChosen(Some(path)) | Message::FileDropped(path) => self.import_png(path),
            Message::Imported(result, png) => self.imported(result, png),

            Message::DownloadMissing => self.download_missing(),
            Message::Download(event) => {
                self.download_event(event);
                Task::none()
            }
            Message::Downloaded(result) => self.downloaded(result),
            _ => Task::none(),
        }
    }

    pub fn import_link(&mut self) -> Task<Message> {
        let Some(Modal::ImportLink(dialog)) = &mut self.modal else {
            return Task::none();
        };
        let link = dialog.link.trim().to_owned();
        if link.is_empty() || self.importing {
            return Task::none();
        }
        dialog.error = None;
        self.importing = true;
        jobs::import_link(self.service.clone(), link)
    }

    pub fn import_png(&mut self, path: PathBuf) -> Task<Message> {
        if self.importing {
            return Task::none();
        }
        self.importing = true;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let reading = self.say(format!("Reading {}…", name.unwrap_or_default()));
        Task::batch([reading, jobs::import_png(self.service.clone(), path)])
    }

    pub fn imported(
        &mut self,
        result: Result<Box<ImportReport>, String>,
        png: Option<PathBuf>,
    ) -> Task<Message> {
        self.importing = false;
        self.scanning = None;
        let report = match result {
            Ok(report) => report,
            Err(e) => {
                if let Some(Modal::ImportLink(dialog)) = &mut self.modal {
                    dialog.error = Some(e);
                    return Task::none();
                }
                return self.say(format!("Import failed: {e}"));
            }
        };
        self.modal = None;
        let ImportReport {
            recipe,
            resources,
            notes,
        } = *report;
        let missing = resources
            .iter()
            .filter(|r| !matches!(r.availability, picasso_service::Availability::Local(_)))
            .count();
        let line = format!(
            "Imported · {}, {missing} missing",
            widgets::count(resources.len(), "file")
        );
        self.form = Form::load(Some(&recipe));
        self.files = resources;
        self.notes = notes;
        self.shown = None;
        self.shown_line = None;
        let original = match (png, recipe.source.clone()) {
            (Some(path), _) => {
                self.original = Some(iced::widget::image::Handle::from_path(path));
                Task::none()
            }
            (None, Some(source)) => {
                self.original = None;
                jobs::original(self.service.clone(), source)
            }
            (None, None) => Task::none(),
        };
        // Nothing to make yet: the cursor waits in the prompt box.
        let write = if recipe.prompt.positive.trim().is_empty() {
            iced::widget::operation::focus(crate::prompt_box::PROMPT_EDITOR)
        } else {
            Task::none()
        };
        self.recipe = Some(recipe);
        Task::batch([original, write, self.say(line)])
    }

    pub fn download_missing(&mut self) -> Task<Message> {
        let Some(recipe) = self.recipe.clone() else {
            return Task::none();
        };
        if self.downloads.is_some() {
            return Task::none();
        }
        self.downloads = Some(Downloads::new());
        let (job, handle) = jobs::download(self.service.clone(), recipe).abortable();
        self.download_job = Some(handle);
        job
    }

    pub fn download_event(&mut self, event: DownloadEvent) {
        let Some(downloads) = self.downloads.as_mut() else {
            return;
        };
        match event {
            DownloadEvent::Started { id, name, .. } => {
                downloads.insert(name.clone(), (0, None));
                self.download_names.insert(id, name);
            }
            DownloadEvent::Progress { id, done, total } => {
                if let Some(name) = self.download_names.get(&id) {
                    downloads.insert(name.clone(), (done, total));
                }
            }
            // Kept at its full size so the overall progress doesn't go back.
            DownloadEvent::Finished { id, .. } => {
                if let Some(name) = self.download_names.get(&id)
                    && let Some((done, total)) = downloads.get_mut(name)
                {
                    *done = total.unwrap_or(*done);
                }
            }
        }
    }

    pub fn downloaded(&mut self, result: Result<DownloadReport, String>) -> Task<Message> {
        self.downloads = None;
        self.download_names.clear();
        self.scanning = None;
        let line = match result {
            Ok(report) => {
                let problems: Vec<String> = report
                    .files
                    .iter()
                    .filter_map(|f| match &f.outcome {
                        Outcome::Downloaded(_) => None,
                        Outcome::Failed(why) | Outcome::Skipped(why) => {
                            Some(format!("{}: {why}", f.name))
                        }
                    })
                    .collect();
                if problems.is_empty() {
                    "Downloads finished.".to_owned()
                } else {
                    format!("Not downloaded: {}", problems.join("; "))
                }
            }
            Err(e) if e == "cancelled" => {
                "Downloads stopped. They pick up where they left off next time.".to_owned()
            }
            Err(e) => format!("Download failed: {e}"),
        };
        Task::batch([
            self.refresh_files(),
            jobs::catalog(self.service.clone()),
            self.say(line),
        ])
    }
}

/// The Import ▾ menu over the page; clicking elsewhere closes it.
pub fn with_menu(page: Element<'_, Message>) -> Element<'_, Message> {
    let item = |caption: &'static str, on: Message| {
        button(text(caption))
            .width(Length::Fill)
            .padding([8, 10])
            .style(style::bare)
            .on_press(on)
    };
    let menu = container(
        column![
            item("From Civitai link…", Message::OpenImportLink),
            item("From PNG with settings…", Message::ImportPng),
        ]
        .width(230),
    )
    .padding(4)
    .style(style::dialog);
    stack![
        page,
        mouse_area(container(space()).width(Length::Fill).height(Length::Fill))
            .on_press(Message::ToggleImportMenu),
        container(menu).padding(Padding {
            top: 44.0,
            left: 128.0,
            ..Padding::ZERO
        }),
    ]
    .into()
}

/// The Civitai link dialog.
pub fn link_dialog(dialog: &LinkDialog, importing: bool) -> Element<'_, Message> {
    let status: Element<'_, Message> = match &dialog.error {
        Some(e) => text(e).size(12).color(style::BAD).into(),
        None => widgets::dim(
            "Fills the recipe with the prompt, settings, checkpoint, LoRAs and embeddings of that image. Anything missing can be downloaded afterwards.",
        )
        .into(),
    };
    container(
        column![
            row![
                text("Import from Civitai").size(15),
                space().width(Length::Fill),
                ghost("✕", Message::CloseModal),
            ]
            .align_y(iced::Center),
            widgets::label("Image link"),
            text_input("https://civitai.com/images/…", &dialog.link)
                .id(LINK_INPUT)
                .on_input(Message::ImportLinkChanged)
                .on_submit(Message::ImportLink)
                .padding([7, 9])
                .style(style::input(true)),
            status,
            row![
                space().width(Length::Fill),
                widgets::action(text("Cancel"), Some(Message::CloseModal)),
                widgets::primary(
                    if importing { "Importing…" } else { "Import" },
                    (!importing).then_some(Message::ImportLink),
                ),
            ]
            .spacing(8),
        ]
        .spacing(10),
    )
    .padding(16)
    .width(560)
    .style(style::dialog)
    .into()
}
