//! Node graphs that become DGL scripts: each node calls one sd.cpp built-in,
//! its inputs typed in or wired from earlier nodes.

use std::fmt::Write as _;
use std::path::PathBuf;

use picasso_engine::{Builtin, builtin};

use crate::error::ServiceError;
use crate::generate::GenerateProgress;
use crate::service::Service;

/// A graph of built-in calls, in order: a node reads only earlier ones.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    next_id: u32,
}

/// One call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    pub function: String,
    /// The inputs that are set, by parameter name.
    pub args: Vec<(String, Arg)>,
}

/// Where an input comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    /// Typed in. Strings are quoted for you; text starting with `=` is used
    /// as a DGL expression, e.g. `=n3[0]`.
    Value(String),
    /// Another node's result, or one field of it.
    Link { node: u32, field: Option<String> },
}

impl Node {
    /// The catalog entry of the node's function.
    #[must_use]
    pub fn builtin(&self) -> Option<&'static Builtin> {
        builtin(&self.function)
    }

    /// The input set for `param`.
    #[must_use]
    pub fn arg(&self, param: &str) -> Option<&Arg> {
        self.args.iter().find(|(p, _)| p == param).map(|(_, a)| a)
    }

    /// The node's name in the script.
    #[must_use]
    pub fn binding(&self) -> String {
        format!("n{}", self.id)
    }
}

impl Graph {
    /// Adds a call to `function` at the end; returns its id.
    pub fn add(&mut self, function: &str) -> u32 {
        self.next_id += 1;
        let id = self.next_id;
        self.nodes.push(Node {
            id,
            function: function.to_owned(),
            args: Vec::new(),
        });
        id
    }

    /// Removes a node and every wire from it.
    pub fn remove(&mut self, id: u32) {
        self.nodes.retain(|n| n.id != id);
        for node in &mut self.nodes {
            node.args
                .retain(|(_, a)| !matches!(a, Arg::Link { node, .. } if *node == id));
        }
    }

    /// Sets (or with `None` clears) one input.
    pub fn set(&mut self, id: u32, param: &str, arg: Option<Arg>) {
        let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) else {
            return;
        };
        node.args.retain(|(p, _)| p != param);
        if let Some(arg) = arg {
            node.args.push((param.to_owned(), arg));
        }
    }

    /// The DGL script: resource paths in `var`, one binding per node, and
    /// the last node's result returned as the picture.
    ///
    /// # Errors
    /// A node with an unknown function or a required input left unset.
    pub fn script(&self) -> Result<String, String> {
        let last = self.nodes.last().ok_or("Add a node first.")?;
        let mut vars = String::from("var {\n");
        let mut body = String::from("fn main() {\n");
        for node in &self.nodes {
            let builtin = node
                .builtin()
                .ok_or_else(|| format!("{}: no such function", node.function))?;
            let mut args = Vec::new();
            for param in &builtin.params {
                // An emptied box counts as unset.
                let set = node
                    .arg(&param.name)
                    .filter(|a| !matches!(a, Arg::Value(t) if t.trim().is_empty()));
                let Some(arg) = set else {
                    if param.optional {
                        continue;
                    }
                    return Err(format!(
                        "{} ({}): set \"{}\"",
                        node.binding(),
                        node.function,
                        param.name
                    ));
                };
                let value = match arg {
                    Arg::Link { node, field } => match field {
                        Some(f) => format!("n{node}.{f}"),
                        None => format!("n{node}"),
                    },
                    // Files a loader reads must be literals, which `var` holds.
                    Arg::Value(text) if builtin.resource && param.kind == "string" => {
                        let name = format!("{}_{}", node.binding(), param.name);
                        let _ = writeln!(vars, "    {name} = {}", literal(text));
                        name
                    }
                    Arg::Value(text) => value(text, &param.kind),
                };
                args.push(format!("{} = {value}", param.name));
            }
            let _ = writeln!(
                body,
                "    {} = {}({})",
                node.binding(),
                node.function,
                args.join(", ")
            );
        }
        let _ = writeln!(body, "    return {{ image = {} }}\n}}", last.binding());
        Ok(format!("{vars}}}\n\n{body}"))
    }

    /// Plain text to image with an SD 1.5 or SDXL checkpoint: a starting
    /// point to change.
    #[must_use]
    pub fn text_to_image() -> Self {
        let mut g = Self::default();
        let value = |v: &str| Some(Arg::Value(v.to_owned()));
        let link = |node: u32| Some(Arg::Link { node, field: None });
        let unet = g.add("load_unet");
        g.set(unet, "path", value(""));
        let text = g.add("load_text_encoder");
        g.set(text, "path", value(""));
        let vae = g.add("load_vae");
        g.set(vae, "path", value(""));
        let prompt = g.add("encode_prompt");
        g.set(prompt, "encoder", link(text));
        g.set(prompt, "text", value("a lighthouse on a cliff at dusk"));
        let negative = g.add("encode_prompt");
        g.set(negative, "encoder", link(text));
        g.set(negative, "text", value("blurry"));
        let pos = g.add("predictor");
        g.set(pos, "model", link(unet));
        g.set(pos, "condition", link(prompt));
        let neg = g.add("predictor");
        g.set(neg, "model", link(unet));
        g.set(neg, "condition", link(negative));
        let guided = g.add("cfg");
        g.set(guided, "positive", link(pos));
        g.set(guided, "negative", link(neg));
        g.set(guided, "scale", value("7"));
        let shape = g.add("latent_shape");
        g.set(shape, "vae", link(vae));
        g.set(shape, "width", value("1024"));
        g.set(shape, "height", value("1024"));
        let base = g.add("tensor::zeros");
        g.set(base, "shape", link(shape));
        let sigmas = g.add("make_sigmas");
        g.set(sigmas, "predict", link(guided));
        g.set(sigmas, "latent", link(base));
        g.set(sigmas, "steps", value("25"));
        let rng = g.add("make_rng");
        g.set(rng, "seed", value("42"));
        let noise = g.add("tensor::randn_like");
        g.set(noise, "like", link(base));
        g.set(noise, "rng", link(rng));
        let start = g.add("add_noise");
        g.set(start, "predict", link(guided));
        g.set(start, "base", link(base));
        g.set(start, "noise", link(noise));
        g.set(start, "sigma", value(&format!("=n{sigmas}[0]")));
        let latent = g.add("sample");
        g.set(latent, "start", link(start));
        g.set(latent, "sigmas", link(sigmas));
        g.set(latent, "predict", link(guided));
        g.set(latent, "rng", link(rng));
        let to_vae = g.add("unet_to_vae_latents");
        g.set(to_vae, "vae", link(vae));
        g.set(to_vae, "latent", link(latent));
        let image = g.add("vae_decode");
        g.set(image, "vae", link(vae));
        g.set(image, "latent", link(to_vae));
        g
    }
}

/// A typed-in value as DGL source.
fn value(text: &str, kind: &str) -> String {
    if let Some(expression) = text.strip_prefix('=') {
        return expression.to_owned();
    }
    if kind == "string" {
        literal(text)
    } else {
        text.to_owned()
    }
}

fn literal(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_default()
}

impl Service {
    /// Runs a graph and saves its picture, with the script as its text.
    ///
    /// # Errors
    /// The graph doesn't make a script, or the script fails.
    pub async fn run_graph(
        &self,
        graph: &Graph,
        mut on_progress: impl FnMut(GenerateProgress),
    ) -> Result<PathBuf, ServiceError> {
        let source = graph.script().map_err(ServiceError::Io)?;
        let done = self
            .gpu()?
            .script(source.clone(), Vec::new(), |p| {
                on_progress(GenerateProgress::from(p));
            })
            .await?;
        self.save_png(0, done.image, None, source, String::new())
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picasso_engine::Dgl;

    #[test]
    fn the_starting_graph_makes_a_script_that_checks() {
        let mut graph = Graph::text_to_image();
        for id in [1, 2, 3] {
            graph.set(id, "path", Some(Arg::Value("sdxl.safetensors".into())));
        }
        let source = graph.script().unwrap();
        Dgl::check(&source, &[]).unwrap_or_else(|e| panic!("{e}\n{source}"));
    }

    #[test]
    fn unset_inputs_and_removed_nodes_are_reported() {
        let mut graph = Graph::text_to_image();
        assert!(graph.script().unwrap_err().contains("set \"path\""));
        for id in [1, 2, 3] {
            graph.set(id, "path", Some(Arg::Value("m.safetensors".into())));
        }
        graph.remove(3);
        let error = graph.script().unwrap_err();
        assert!(error.contains("set \"vae\""), "{error}");
    }
}
