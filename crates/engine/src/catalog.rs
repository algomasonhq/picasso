//! sd.cpp's DGL built-in functions, read from its generated catalog, for
//! tools that build scripts (the node editor).

use std::sync::OnceLock;

/// The catalog sd.cpp generates from its registry.
const SOURCE: &str = include_str!("../../sdcpp-sys/stable-diffusion.cpp/docs/dgl-builtins.md");

/// One built-in function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Builtin {
    pub name: String,
    /// Loads a file: its path must be a literal (in the script's `var`).
    pub resource: bool,
    pub params: Vec<Param>,
    /// The return type as the catalog writes it (`tensor`, `dict`, …).
    pub returns: String,
    /// Named fields of a returned dict.
    pub fields: Vec<String>,
}

/// One parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    /// Type as written: `string`, `int`, `tensor`, `list<int>`, …
    pub kind: String,
    pub optional: bool,
    /// The default, as DGL source.
    pub default: Option<String>,
}

impl Param {
    /// Whether values are typed in rather than wired from another node.
    #[must_use]
    pub fn is_plain(&self) -> bool {
        matches!(self.kind.as_str(), "string" | "int" | "number" | "bool")
    }
}

/// Every built-in, by name.
#[must_use]
pub fn builtins() -> &'static [Builtin] {
    static CATALOG: OnceLock<Vec<Builtin>> = OnceLock::new();
    CATALOG.get_or_init(|| parse(SOURCE))
}

/// The built-in called `name`.
#[must_use]
pub fn builtin(name: &str) -> Option<&'static Builtin> {
    builtins().iter().find(|b| b.name == name)
}

fn parse(source: &str) -> Vec<Builtin> {
    source
        .lines()
        .take_while(|line| !line.starts_with("## "))
        .filter_map(row)
        .collect()
}

/// `| \`name\` (resource) | params | returns |`
fn row(line: &str) -> Option<Builtin> {
    let cells: Vec<&str> = line
        .strip_prefix('|')?
        .split(" | ")
        .map(str::trim)
        .collect();
    let [head, params, returns] = cells.as_slice() else {
        return None;
    };
    let name = ticked(head).next()?.to_owned();
    if name == "Function" {
        return None;
    }
    let returns = returns.trim_end_matches('|').trim();
    let mut parts = returns.split("<br>");
    let kind = parts.next().unwrap_or_default();
    Some(Builtin {
        resource: head.contains("(resource)"),
        params: ticked(params).filter_map(param).collect(),
        returns: ticked(kind).next().unwrap_or(kind).to_owned(),
        fields: parts
            .filter_map(|f| ticked(f).next())
            .filter_map(|f| f.split(':').next())
            .filter(|f| !f.contains('.'))
            .map(str::to_owned)
            .collect(),
        name,
    })
}

/// The `quoted` pieces of a cell.
fn ticked(cell: &str) -> impl Iterator<Item = &str> {
    cell.split('`').skip(1).step_by(2)
}

/// `name?: kind = default`
fn param(text: &str) -> Option<Param> {
    let (name, rest) = text.split_once(':')?;
    let (kind, default) = match rest.split_once('=') {
        Some((kind, default)) => (kind, Some(default.trim().to_owned())),
        None => (rest, None),
    };
    let optional = name.ends_with('?');
    Some(Param {
        name: name.trim_end_matches('?').trim().to_owned(),
        kind: kind.trim().to_owned(),
        optional,
        default,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_catalog() {
        assert!(builtins().len() > 100);
        let sample = builtin("sample").unwrap();
        assert!(!sample.resource);
        assert_eq!(sample.returns, "tensor");
        let method = sample.params.iter().find(|p| p.name == "method").unwrap();
        assert!(method.optional);
        assert_eq!(method.default.as_deref(), Some("\"euler\""));
        let unet = builtin("load_unet").unwrap();
        assert!(unet.resource);
        assert_eq!(unet.params[0].name, "path");
        assert!(!unet.params[0].optional);
        let encode = builtin("encode_prompt").unwrap();
        assert_eq!(encode.returns, "dict");
        assert!(encode.fields.contains(&"crossattn".to_owned()));
    }
}
