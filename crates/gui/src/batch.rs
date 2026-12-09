//! Several pictures per Generate, each with its own random seed. They show as a
//! grid while they arrive; a click shows one big, a click on it (or Esc)
//! goes back to all of them, and the arrow keys step through them.

use std::path::{Path, PathBuf};

use iced::widget::{Column, Row, button, container, image, row, space, text};
use iced::{ContentFit, Element, Length};

use crate::app::App;
use crate::message::{Message, Tool};
use crate::{style, widgets};

/// A saved count: at least one.
pub fn allowed(images: usize) -> usize {
    images.max(1)
}

/// A typed count, if usable: any whole number from 1.
fn parse(text: &str) -> Option<usize> {
    text.trim().parse().ok().filter(|n| *n >= 1)
}

/// Pictures side by side in a grid of `count`: as square as it gets.
fn columns(count: usize) -> usize {
    let count = count.max(1);
    let root = count.isqrt();
    if root * root == count { root } else { root + 1 }
}

/// One finished picture.
#[derive(Clone, Debug)]
pub struct Made {
    pub path: PathBuf,
    pub seed: u64,
    /// Seed, steps, sampler and time.
    pub line: String,
}

/// The pictures of a tab's last Generate.
#[derive(Clone, Debug, Default)]
pub struct Results {
    pub made: Vec<Made>,
    /// How many were asked for (fewer once a run stops early).
    pub asked: usize,
    /// Showing all of them rather than one big.
    pub grid: bool,
}

impl Results {
    pub fn start(asked: usize) -> Self {
        Self {
            made: Vec::new(),
            asked,
            grid: asked > 1,
        }
    }

    pub fn is_batch(&self) -> bool {
        self.asked > 1
    }

    pub fn remaining(&self) -> usize {
        self.asked.saturating_sub(self.made.len())
    }

    /// The run stopped: only what was made counts.
    pub fn stop(&mut self) {
        self.asked = self.made.len();
        self.grid &= self.is_batch();
    }

    fn position(&self, path: &Path) -> Option<usize> {
        self.made.iter().position(|m| m.path == path)
    }
}

impl App {
    pub fn batch_update(&mut self, tool: &Tool) {
        match tool {
            Tool::BatchSize(typed) => {
                self.batch_text.clone_from(typed);
                if let Some(n) = parse(typed).filter(|n| *n != self.batch_size) {
                    self.batch_size = n;
                    if let Err(e) = self.store.save_images(n) {
                        tracing::warn!("pictures per Generate not saved: {e}");
                    }
                }
            }
            Tool::Zoom(i) => self.zoom(*i),
            Tool::Grid => self.results.grid = true,
            _ => {}
        }
    }

    /// Shows picture `i` of the batch big.
    fn zoom(&mut self, i: usize) {
        if let Some(made) = self.results.made.get(i) {
            self.shown = Some(made.path.clone());
            self.shown_line = Some(made.line.clone());
            self.results.grid = false;
        }
    }

    /// Which batch picture is shown big, if one is.
    fn zoomed(&self) -> Option<usize> {
        if !self.results.is_batch() || self.results.grid {
            return None;
        }
        self.results.position(self.shown.as_deref()?)
    }

    /// Whether the batch grid fills the result pane.
    pub fn showing_grid(&self) -> bool {
        self.results.is_batch() && self.results.grid
    }

    /// Arrow keys: the next or previous batch picture. False when no batch
    /// picture is shown big.
    pub fn step_zoom(&mut self, step: isize) -> bool {
        let Some(i) = self.zoomed() else {
            return false;
        };
        let count = self.results.made.len();
        let next = i.saturating_add_signed(step).min(count.saturating_sub(1));
        self.zoom(next);
        true
    }

    /// Esc: back to all the pictures. False when no batch picture is shown big.
    pub fn unzoom(&mut self) -> bool {
        let zoomed = self.zoomed().is_some();
        self.results.grid |= zoomed;
        zoomed
    }

    /// All the pictures of the batch, and room for those still coming.
    pub fn batch_grid(&self) -> Element<'_, Message> {
        let results = &self.results;
        let columns = columns(results.asked);
        let mut grid = Column::new().spacing(6);
        let mut cells = Row::new().spacing(6);
        for i in 0..results.asked {
            cells = cells.push(self.cell(i));
            if (i + 1) % columns == 0 || i + 1 == results.asked {
                for _ in (i % columns + 1)..columns {
                    cells = cells.push(space().width(Length::Fill));
                }
                grid = grid.push(cells.height(Length::Fill));
                cells = Row::new().spacing(6);
            }
        }
        container(grid)
            .padding(6)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(style::frame)
            .into()
    }

    fn cell(&self, i: usize) -> Element<'_, Message> {
        let Some(made) = self.results.made.get(i) else {
            let waiting = if i == self.results.made.len() && self.rendering.is_some() {
                "Rendering…"
            } else {
                "Waiting"
            };
            return container(widgets::dim(waiting).size(12))
                .center(Length::Fill)
                .into();
        };
        button(
            image(image::Handle::from_path(&made.path))
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(ContentFit::Contain),
        )
        .padding(0)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(style::ghost)
        .on_press(Message::Tool(Tool::Zoom(i)))
        .into()
    }

    /// Under the grid: the seeds of the pictures.
    pub fn batch_line(&self) -> Option<String> {
        let made = &self.results.made;
        let (first, last) = (made.first()?, made.last()?);
        Some(if made.len() == 1 {
            format!("Seed {}", first.seed)
        } else {
            format!("Seeds {}–{}", first.seed, last.seed)
        })
    }

    /// The big picture of a batch goes back to the grid when clicked.
    pub fn zoomed_click(&self) -> Option<Message> {
        self.zoomed().map(|_| Message::Tool(Tool::Grid))
    }

    /// "All 4" above the picture shown big, with where it is in the batch.
    pub fn back_to_grid(&self) -> Option<Element<'_, Message>> {
        let i = self.zoomed()?;
        let count = self.results.made.len();
        Some(
            row![
                button(text(format!("▦ All {count}")).size(12))
                    .padding([2, 6])
                    .style(style::ghost)
                    .on_press(Message::Tool(Tool::Grid)),
                widgets::dim(format!("{} of {count} · ← → to step", i + 1)).size(12),
            ]
            .spacing(8)
            .align_y(iced::Center)
            .into(),
        )
    }

    /// How many pictures Generate makes, as a number box.
    pub fn batch_input(&self) -> Element<'_, Message> {
        widgets::number(
            &self.batch_text,
            parse(&self.batch_text).is_some(),
            50.0,
            |t| Message::Tool(Tool::BatchSize(t)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_run_keeps_what_was_made() {
        let mut results = Results::start(4);
        assert!(results.is_batch() && results.grid);
        results.made.push(Made {
            path: "a.png".into(),
            seed: 1,
            line: String::new(),
        });
        assert_eq!(results.remaining(), 3);
        results.stop();
        assert!(
            !results.is_batch() && !results.grid,
            "one picture shows big"
        );
    }

    #[test]
    fn counts_are_checked_and_laid_out() {
        assert_eq!(parse(" 6 "), Some(6));
        assert_eq!(parse("0"), None);
        assert_eq!(parse("40"), Some(40));
        assert_eq!(allowed(0), 1);
        let layout = [1, 2, 4, 5, 6, 9, 10, 40].map(columns);
        assert_eq!(layout, [1, 2, 2, 3, 3, 3, 4, 7]);
    }
}
