//! Live download progress on stderr: one line per finished file, plus a
//! status line for the files in flight.

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use picasso_service::DownloadEvent;

use crate::output::human_size;

/// Renders [`DownloadEvent`]s.
#[derive(Debug, Default)]
pub struct DownloadView {
    active: BTreeMap<usize, Active>,
}

#[derive(Debug)]
struct Active {
    name: String,
    started: Instant,
    first: Option<u64>,
    done: u64,
    total: Option<u64>,
}

impl DownloadView {
    /// Updates the display for one event.
    pub fn handle(&mut self, event: DownloadEvent) {
        match event {
            DownloadEvent::Started { id, name, .. } => {
                self.active.insert(
                    id,
                    Active {
                        name,
                        started: Instant::now(),
                        first: None,
                        done: 0,
                        total: None,
                    },
                );
            }
            DownloadEvent::Progress { id, done, total } => {
                if let Some(a) = self.active.get_mut(&id) {
                    a.first.get_or_insert(done);
                    (a.done, a.total) = (done, total);
                }
            }
            DownloadEvent::Finished { id, result } => {
                let name = self.active.remove(&id).map(|a| a.name).unwrap_or_default();
                clear_line();
                match result {
                    Ok(path) => eprintln!("  ✓ {name} → {}", path.display()),
                    Err(why) => eprintln!("  ✗ {name}: {why}"),
                }
            }
        }
        self.draw();
    }

    fn draw(&self) {
        if self.active.is_empty() {
            return;
        }
        let line: Vec<String> = self.active.values().map(Active::status).collect();
        eprint!("\r\x1b[K  ↓ {}", line.join("  |  "));
        let _ = std::io::stderr().flush();
    }
}

impl Active {
    fn status(&self) -> String {
        let name: String = self.name.chars().take(28).collect();
        let pct = self.total.filter(|t| *t > 0).map_or(String::new(), |t| {
            #[allow(clippy::cast_precision_loss)]
            let pct = self.done as f64 * 100.0 / t as f64;
            format!(" {pct:.0}%")
        });
        let secs = self.started.elapsed().as_secs_f64();
        let fresh = self.done - self.first.unwrap_or(self.done);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let speed = if secs > 0.5 {
            (fresh as f64 / secs) as u64
        } else {
            0
        };
        format!("{name}{pct} {}/s", human_size(speed))
    }
}

fn clear_line() {
    eprint!("\r\x1b[K");
}
