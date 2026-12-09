//! The status bar: GPU, loaded model, MCP, model indexing.

use iced::widget::{Row, container, text};
use iced::{Element, Length};

use crate::app::{App, Mcp};
use crate::message::Message;
use crate::style;

impl App {
    pub fn footer(&self) -> Element<'_, Message> {
        let gpu = if self.rendering.is_some() {
            ("● rendering", style::ACCENT)
        } else if self.has_gpu {
            ("● GPU ready", style::OK)
        } else {
            ("● no GPU found", style::BAD)
        };
        let mut parts = vec![
            text(gpu.0).size(11).color(gpu.1).into(),
            status(format!("Loaded: {}", self.loaded.as_deref().unwrap_or("—"))),
            status(match &self.mcp {
                Mcp::Off => "MCP: off".to_owned(),
                Mcp::Serving(_) => format!("MCP: http://{}/mcp", self.mcp_address),
                Mcp::Failed(why) => format!("MCP stopped: {why}"),
            }),
        ];
        if let Some(scan) = &self.scanning {
            let name = scan
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            parts.push(status(format!(
                "Indexing models {}/{}: {name}",
                scan.current, scan.total
            )));
        }
        container(Row::with_children(parts).spacing(18))
            .padding([4, 14])
            .width(Length::Fill)
            .into()
    }
}

fn status<'a>(line: String) -> Element<'a, Message> {
    text(line).size(11).color(style::DIM).into()
}
