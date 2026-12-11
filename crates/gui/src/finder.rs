//! "Find online" in the model browser: Civitai and Hugging Face results as
//! cards, each with a Download button; a downloaded model can then be used
//! or added like one already on disk.

use std::collections::HashMap;
use std::sync::Arc;

use iced::widget::image::Handle;
use iced::widget::{Column, button, column, container, grid, row, scrollable, space, stack, text};
use iced::{Element, Length, Task};
use picasso_service::domain::{ModelFamily, ResourceKind};
use picasso_service::{Fit, Found, FoundModel, ModelQuery, ModelSource, Service};

use crate::app::{App, Modal};
use crate::browser::Browser;
use crate::message::Message;
use crate::style;
use crate::widgets;

/// Results per search.
const PAGE: u32 = 24;

/// The online half of the browser.
#[derive(Debug, Default)]
pub struct Online {
    pub searching: bool,
    pub results: Vec<FoundModel>,
    pub next_page: Option<String>,
    pub errors: Vec<String>,
    /// Preview pictures by URL (`None` = couldn't load).
    pub previews: HashMap<String, Option<Handle>>,
    /// Which find is downloading.
    pub downloading: Option<String>,
    /// Bumped per search, so a slow old answer is dropped.
    pub seq: u64,
}

/// Finder messages.
#[derive(Clone, Debug)]
pub enum Finder {
    /// Switch between models on disk and online.
    Online(bool),
    Search,
    More,
    Found(u64, bool, Found),
    Preview(String, Option<Handle>),
    Download(String),
}

impl App {
    pub fn finder_update(&mut self, message: Finder) -> Task<Message> {
        let family = self.family();
        let service = self.service.clone();
        let downloading = self.downloads.is_some();
        let Some(Modal::Browser(b)) = &mut self.modal else {
            return Task::none();
        };
        match message {
            Finder::Online(on) => {
                b.online = on.then(Online::default);
                if on {
                    return search(b, family, service, false);
                }
                Task::none()
            }
            Finder::Search => search(b, family, service, false),
            Finder::More => search(b, family, service, true),
            Finder::Found(seq, more, found) => {
                let Some(online) = b.online.as_mut().filter(|o| o.seq == seq) else {
                    return Task::none();
                };
                online.searching = false;
                online.next_page = found.next_page;
                online.errors = found.errors;
                let fresh: Vec<String> = found
                    .models
                    .iter()
                    .filter_map(|m| m.preview.clone())
                    .filter(|u| !online.previews.contains_key(u))
                    .collect();
                if more {
                    online.results.extend(found.models);
                } else {
                    online.results = found.models;
                }
                Task::batch(fresh.into_iter().map(|url| preview(service.clone(), url)))
            }
            Finder::Preview(url, bytes) => {
                if let Some(online) = b.online.as_mut() {
                    online.previews.insert(url, bytes);
                }
                Task::none()
            }
            Finder::Download(id) => {
                let Some(online) = b.online.as_mut() else {
                    return Task::none();
                };
                let Some(found) = online.results.iter().find(|m| m.id == id).cloned() else {
                    return Task::none();
                };
                if downloading {
                    return self.say("Another download is running; wait for it or stop it.");
                }
                online.downloading = Some(id);
                self.downloads = Some(crate::app::Downloads::new());
                let (job, handle) = crate::jobs::download_found(service, found).abortable();
                self.download_job = Some(handle);
                job
            }
        }
    }

    /// The online results: a grid of cards.
    pub fn finder<'a>(&'a self, b: &'a Browser, online: &'a Online) -> Element<'a, Message> {
        let cards: Vec<Element<'a, Message>> = online
            .results
            .iter()
            .map(|m| self.found_card(b, online, m))
            .collect();
        let mut body = Column::new().spacing(12).padding(18);
        for e in &online.errors {
            body = body.push(text(e).size(12).color(style::WARN));
        }
        if cards.is_empty() {
            let line = if online.searching {
                "Searching Civitai and Hugging Face…"
            } else {
                "Nothing found. Try other words."
            };
            body = body.push(widgets::dim(line));
        } else {
            body = body.push(
                grid(cards)
                    .fluid(260)
                    .spacing(16)
                    .height(grid::aspect_ratio(230, 470)),
            );
            if online.next_page.is_some() {
                let more = if online.searching {
                    "Loading…"
                } else {
                    "More results"
                };
                body = body.push(
                    container(
                        button(text(more).size(13))
                            .padding([6, 16])
                            .style(style::secondary)
                            .on_press_maybe(
                                (!online.searching).then_some(Message::Finder(Finder::More)),
                            ),
                    )
                    .center_x(Length::Fill),
                );
            }
        }
        scrollable(body).height(Length::Fill).into()
    }

    fn found_card<'a>(
        &'a self,
        b: &'a Browser,
        online: &'a Online,
        m: &'a FoundModel,
    ) -> Element<'a, Message> {
        let version = m.versions.first();
        let file = version.and_then(|v| v.files.iter().find(|f| f.primary).or(v.files.first()));
        let on_disk = file
            .and_then(|f| f.sha256.as_ref())
            .filter(|sha| self.model(sha).is_some());
        let picture: Element<'a, Message> =
            match m.preview.as_ref().and_then(|u| online.previews.get(u)) {
                Some(Some(handle)) => widgets::cover(handle.clone(), Length::Fill, Length::Fill),
                Some(None) | None if m.preview.is_none() => placeholder(source_name(m.source)),
                Some(None) => placeholder("no picture"),
                None => placeholder("…"),
            };
        let family = version.and_then(|v| v.family);
        let overlay = column![
            row![
                badge(source_name(m.source), style::DIM),
                space().width(Length::Fill),
                badge(family.map_or("?", ModelFamily::label), style::DIM),
            ],
            space().height(Length::Fill),
        ]
        .padding(8)
        .height(Length::Fill);
        let fit = Fit::of(m.kind, family, self.family());
        let mut details = Column::new()
            .spacing(3)
            .push(text(&m.name).size(14))
            .push(widgets::dim(byline(m, file.and_then(|f| f.size_bytes))).size(11));
        if let Fit::OtherFamily(_) = fit {
            details = details.push(text(fit.summary(self.family())).size(11).color(style::WARN));
        }
        let licence = m.license.summary();
        details = details.push(text(licence).size(11).color(
            if m.license.commercial == Some(false) {
                style::WARN
            } else {
                style::DIM
            },
        ));
        if let Some(gate) = &m.gated {
            details = details.push(text(gate).size(11).color(style::WARN));
        }
        let (cta, color, press): (String, _, _) = if let Some(sha) = on_disk {
            let pick = if b.kind == m.kind.unwrap_or(b.kind) {
                Some(Message::Pick(sha.clone()))
            } else {
                None
            };
            ("✓ On disk — click to use".to_owned(), style::OK, pick)
        } else if online.downloading.as_deref() == Some(m.id.as_str()) && self.downloads.is_some() {
            (self.download_line(), style::DIM, None)
        } else {
            (
                "↓ Download".to_owned(),
                style::ACCENT,
                Some(Message::Finder(Finder::Download(m.id.clone()))),
            )
        };
        details = details
            .push(space().height(Length::Fill))
            .push(text(cta).size(12).color(color));
        let body = button(details.height(Length::Fill))
            .width(Length::Fill)
            .height(150)
            .padding([10, 12])
            .style(style::bare)
            .on_press_maybe(press.clone());
        let picture = button(picture)
            .padding(0)
            .style(style::bare)
            .on_press_maybe(press);
        container(column![stack![picture, overlay].height(Length::Fill), body])
            .style(style::card(on_disk.is_some()))
            .clip(true)
            .into()
    }
}

impl App {
    /// "Downloading… 42% of 2.1 GB".
    fn download_line(&self) -> String {
        let Some(downloads) = &self.downloads else {
            return String::new();
        };
        let done: u64 = downloads.values().map(|(d, _)| d).sum();
        let total: Option<u64> = downloads.values().map(|(_, t)| *t).sum();
        match total.filter(|t| *t > 0) {
            Some(t) => format!("Downloading… {}% of {}", done * 100 / t, widgets::bytes(t)),
            None => "Downloading…".to_owned(),
        }
    }
}

fn search(
    b: &mut Browser,
    family: Option<ModelFamily>,
    service: Arc<Service>,
    more: bool,
) -> Task<Message> {
    let Some(online) = b.online.as_mut() else {
        return Task::none();
    };
    if more && online.next_page.is_none() {
        return Task::none();
    }
    online.searching = true;
    online.seq += 1;
    if !more {
        online.results.clear();
        online.next_page = None;
    }
    let family = if b.kind == ResourceKind::Checkpoint {
        b.family
    } else {
        family
    };
    let query = ModelQuery {
        text: b.query.clone(),
        kind: Some(b.kind),
        family,
        page: if more { online.next_page.clone() } else { None },
        limit: PAGE,
        ..ModelQuery::default()
    };
    let seq = online.seq;
    Task::perform(
        async move { service.search_models(&query).await },
        move |found| Message::Finder(Finder::Found(seq, more, found)),
    )
}

fn preview(service: Arc<Service>, url: String) -> Task<Message> {
    Task::perform(
        async move {
            let bytes = service.preview_bytes(&url).await.ok();
            (url, bytes.and_then(|b| card_picture(&b)))
        },
        |(url, bytes)| Message::Finder(Finder::Preview(url, bytes)),
    )
}

/// Shape of a card's picture (width : height).
const PICTURE_SHAPE: (u32, u32) = (17, 25);

/// The picture cut to the card's shape: a cover fit then never spills.
fn card_picture(bytes: &[u8]) -> Option<Handle> {
    let picture = image::load_from_memory(bytes).ok()?.to_rgba8();
    let (w, h) = picture.dimensions();
    let (sw, sh) = PICTURE_SHAPE;
    let (cw, ch) = if u64::from(w) * u64::from(sh) > u64::from(h) * u64::from(sw) {
        (h * sw / sh, h)
    } else {
        (w, w * sh / sw)
    };
    let cut = image::imageops::crop_imm(&picture, (w - cw) / 2, (h - ch) / 2, cw, ch).to_image();
    Some(Handle::from_rgba(cw, ch, cut.into_raw()))
}

fn placeholder(line: &str) -> Element<'_, Message> {
    container(widgets::dim(line))
        .center(Length::Fill)
        .style(style::frame)
        .into()
}

fn badge(label: &str, color: iced::Color) -> Element<'_, Message> {
    container(text(label).size(11).color(color))
        .padding([2, 8])
        .style(style::badge)
        .into()
}

const fn source_name(source: ModelSource) -> &'static str {
    match source {
        ModelSource::Civitai => "Civitai",
        ModelSource::HuggingFace => "Hugging Face",
    }
}

/// "by someone · SDXL 1.0 · 170 MB · 44k downloads"
fn byline(m: &FoundModel, size: Option<u64>) -> String {
    let mut parts = Vec::new();
    if let Some(by) = &m.creator {
        parts.push(format!("by {by}"));
    }
    if let Some(base) = m.versions.first().and_then(|v| v.base_model.as_deref()) {
        parts.push(base.rsplit('/').next().unwrap_or(base).to_owned());
    }
    if let Some(size) = size {
        parts.push(widgets::bytes(size));
    }
    parts.push(match m.downloads {
        d if d >= 1_000_000 => format!("{}.{}M downloads", d / 1_000_000, d % 1_000_000 / 100_000),
        d if d >= 1_000 => format!("{}k downloads", d / 1_000),
        d => format!("{d} downloads"),
    });
    parts.join(" · ")
}
