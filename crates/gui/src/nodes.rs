//! The node editor: a pipeline built from stable-diffusion.cpp's DGL
//! built-ins, one node per call. Inputs are typed in or wired from earlier
//! nodes; the graph becomes a script that runs on the GPU.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use iced::widget::{
    Column, column, container, image, pick_list, row, scrollable, space, text, text_input,
};
use iced::{ContentFit, Element, Font, Length, Task};
use picasso_service::nodes::{Arg, Graph, Node};
use picasso_service::{Param, Service, builtins};

use crate::app::{App, Modal};
use crate::message::Message;
use crate::style;
use crate::widgets::{self, action, ghost, primary};

/// Functions listed for one search.
const MATCHES: usize = 14;

/// The editor's state; kept while the window is open.
#[derive(Debug)]
pub struct NodeEditor {
    pub graph: Graph,
    filter: String,
    running: bool,
    result: Option<PathBuf>,
    status: String,
}

impl Default for NodeEditor {
    fn default() -> Self {
        Self {
            graph: Graph::text_to_image(),
            filter: String::new(),
            running: false,
            result: None,
            status: "Fill in the three model paths, then Run.".into(),
        }
    }
}

/// Node editor messages.
#[derive(Clone, Debug)]
pub enum NodeMsg {
    Open,
    Filter(String),
    Add(&'static str),
    Remove(u32),
    /// Node, parameter, typed text.
    Value(u32, String, String),
    Link(u32, String, Wire),
    Browse(u32, String),
    Browsed(u32, String, Option<PathBuf>),
    StartOver,
    Clear,
    Run,
    Ran(Result<PathBuf, String>),
}

/// An earlier node's result (or one field of it) offered as an input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wire {
    node: u32,
    field: Option<String>,
    label: String,
}

impl fmt::Display for Wire {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label)
    }
}

impl App {
    pub fn nodes_update(&mut self, msg: NodeMsg) -> Task<Message> {
        let editor = &mut self.node_editor;
        match msg {
            NodeMsg::Open => self.modal = Some(Modal::Nodes),
            NodeMsg::Filter(f) => editor.filter = f,
            NodeMsg::Add(function) => {
                editor.graph.add(function);
                editor.filter.clear();
            }
            NodeMsg::Remove(id) => editor.graph.remove(id),
            NodeMsg::Value(id, param, v) => editor.graph.set(id, &param, Some(Arg::Value(v))),
            NodeMsg::Link(id, param, w) => editor.graph.set(
                id,
                &param,
                Some(Arg::Link {
                    node: w.node,
                    field: w.field,
                }),
            ),
            NodeMsg::Browse(id, param) => return browse(id, param),
            NodeMsg::Browsed(id, param, Some(path)) => {
                editor
                    .graph
                    .set(id, &param, Some(Arg::Value(path.display().to_string())));
            }
            NodeMsg::Browsed(..) => {}
            NodeMsg::StartOver => *editor = NodeEditor::default(),
            NodeMsg::Clear => editor.graph = Graph::default(),
            NodeMsg::Run => return self.run_graph(),
            NodeMsg::Ran(result) => {
                editor.running = false;
                match result {
                    Ok(path) => {
                        editor.status = format!("Saved {}", path.display());
                        editor.result = Some(path);
                    }
                    Err(e) => editor.status = e,
                }
            }
        }
        Task::none()
    }

    fn run_graph(&mut self) -> Task<Message> {
        let editor = &mut self.node_editor;
        if let Err(e) = editor.graph.script() {
            editor.status = e;
            return Task::none();
        }
        editor.running = true;
        editor.status = "Running…".into();
        let graph = editor.graph.clone();
        let service: Arc<Service> = self.service.clone();
        Task::perform(
            async move {
                service
                    .run_graph(&graph, |_| {})
                    .await
                    .map_err(|e| e.to_string())
            },
            |r| Message::Nodes(NodeMsg::Ran(r)),
        )
    }

    pub fn nodes_view(&self) -> Element<'_, Message> {
        let e = &self.node_editor;
        let header = row![
            text("Nodes").size(16),
            widgets::dim(
                "Each node calls one stable-diffusion.cpp function; it reads only nodes above it."
            )
            .size(12),
            space().width(Length::Fill),
            action(
                text("Start over").size(12),
                Some(Message::Nodes(NodeMsg::StartOver))
            ),
            action(text("Clear").size(12), Some(Message::Nodes(NodeMsg::Clear))),
            ghost("✕", Message::CloseModal),
        ]
        .spacing(10)
        .align_y(iced::Center);
        let mut cards = Column::new().spacing(10);
        for (i, node) in e.graph.nodes.iter().enumerate() {
            cards = cards.push(card(node, &e.graph.nodes[..i]));
        }
        let left = scrollable(cards.padding([0, 12])).height(Length::Fill);
        let body = row![
            container(left).width(Length::FillPortion(3)),
            container(side(e)).width(Length::FillPortion(2)),
        ]
        .spacing(16);
        container(column![header, body].spacing(12))
            .padding(16)
            .width(Length::FillPortion(96))
            .height(Length::FillPortion(94))
            .style(style::dialog)
            .into()
    }
}

/// Search, Run, the result and the script.
fn side(e: &NodeEditor) -> Element<'_, Message> {
    let query = e.filter.to_lowercase();
    let mut found = Column::new().spacing(2);
    if !query.is_empty() {
        for b in builtins()
            .iter()
            .filter(|b| b.name.contains(&query))
            .take(MATCHES)
        {
            found = found.push(
                ghost(
                    format!("{}  → {}", b.name, b.returns),
                    Message::Nodes(NodeMsg::Add(b.name.as_str())),
                )
                .width(Length::Fill),
            );
        }
    }
    let script = e.graph.script().unwrap_or_else(|why| format!("# {why}"));
    let mut col = column![
        text_input(
            "Add a node: search functions (sample, load_lora, image::…)",
            &e.filter
        )
        .on_input(|f| Message::Nodes(NodeMsg::Filter(f)))
        .size(13),
        found,
        row![
            primary(
                if e.running { "Running…" } else { "Run" },
                (!e.running).then_some(Message::Nodes(NodeMsg::Run)),
            ),
            widgets::dim(e.status.as_str()).size(12),
        ]
        .spacing(10)
        .align_y(iced::Center),
    ]
    .spacing(10);
    if let Some(path) = &e.result {
        col = col.push(
            image(image::Handle::from_path(path))
                .height(320)
                .content_fit(ContentFit::Contain),
        );
    }
    col.push(
        scrollable(
            text(script)
                .size(11)
                .font(Font::MONOSPACE)
                .color(style::DIM),
        )
        .height(Length::Fill),
    )
    .into()
}

/// One node: its inputs, typed or wired.
fn card<'a>(node: &'a Node, earlier: &'a [Node]) -> Element<'a, Message> {
    let id = node.id;
    let mut col = column![
        row![
            text(format!("{} · {}", node.binding(), node.function)).size(13),
            space().width(Length::Fill),
            ghost("✕", Message::Nodes(NodeMsg::Remove(id))),
        ]
        .align_y(iced::Center)
    ]
    .spacing(6);
    let Some(builtin) = node.builtin() else {
        return container(col.push(widgets::dim("Unknown function")))
            .padding(10)
            .style(style::card(false))
            .into();
    };
    let wires = wires(earlier);
    let mut hidden = Vec::new();
    for param in &builtin.params {
        if param.optional && node.arg(&param.name).is_none() {
            hidden.push(param.name.clone());
            continue;
        }
        col = col.push(input(node, param, builtin.resource, &wires));
    }
    if !hidden.is_empty() {
        col = col.push(
            pick_list(hidden, None::<String>, move |p| {
                Message::Nodes(NodeMsg::Value(id, p, String::new()))
            })
            .placeholder("More inputs…")
            .text_size(12),
        );
    }
    container(col)
        .padding(10)
        .width(Length::Fill)
        .style(style::card(false))
        .into()
}

/// One input row.
fn input<'a>(
    node: &'a Node,
    param: &'a Param,
    resource: bool,
    wires: &[Wire],
) -> Element<'a, Message> {
    let id = node.id;
    let name = param.name.clone();
    let label = text(format!("{}: {}", param.name, param.kind))
        .size(12)
        .width(170);
    let typed = match node.arg(&param.name) {
        Some(Arg::Value(v)) => v.as_str(),
        _ => "",
    };
    let placeholder = param.default.clone().unwrap_or_else(|| {
        if param.is_plain() {
            String::new()
        } else {
            "=expression".into()
        }
    });
    let n = name.clone();
    let field = text_input(&placeholder, typed)
        .on_input(move |v| Message::Nodes(NodeMsg::Value(id, n.clone(), v)))
        .size(12);
    let mut r = row![label].spacing(8).align_y(iced::Center);
    if param.is_plain() {
        r = r.push(field);
        if resource && param.name == "path" {
            r = r.push(action(
                text("Browse…").size(12),
                Some(Message::Nodes(NodeMsg::Browse(id, name))),
            ));
        }
        return r.into();
    }
    let selected = match node.arg(&param.name) {
        Some(Arg::Link { node, field }) => wires
            .iter()
            .find(|w| w.node == *node && w.field == *field)
            .cloned(),
        _ => None,
    };
    let n = name.clone();
    r.push(
        pick_list(wires.to_vec(), selected, move |w| {
            Message::Nodes(NodeMsg::Link(id, n.clone(), w))
        })
        .placeholder("from node…")
        .text_size(12)
        .width(Length::FillPortion(3)),
    )
    .push(container(field).width(Length::FillPortion(2)))
    .into()
}

/// Every earlier result and dict field, newest first.
fn wires(earlier: &[Node]) -> Vec<Wire> {
    let mut out = Vec::new();
    for node in earlier.iter().rev() {
        out.push(Wire {
            node: node.id,
            field: None,
            label: format!("{} · {}", node.binding(), node.function),
        });
        for field in node
            .builtin()
            .map(|b| b.fields.as_slice())
            .unwrap_or_default()
        {
            out.push(Wire {
                node: node.id,
                field: Some(field.clone()),
                label: format!("{}.{field}", node.binding()),
            });
        }
    }
    out
}

fn browse(id: u32, param: String) -> Task<Message> {
    Task::perform(
        async move {
            rfd::AsyncFileDialog::new()
                .set_title("Choose a model file")
                .add_filter("Model", &["safetensors", "gguf", "ckpt", "pt", "bin"])
                .pick_file()
                .await
                .map(|f| f.path().to_path_buf())
        },
        move |path| Message::Nodes(NodeMsg::Browsed(id, param.clone(), path)),
    )
}
