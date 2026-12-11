//! MCP server front end: the service's operations as tools for LLM clients,
//! over stdio or streamable HTTP.

mod browse;
mod generate;
mod jobs;
mod offers;
mod params;
mod progress;
mod server;
mod transport;
mod views;

pub use server::PicassoMcp;
pub use transport::{serve_http, serve_stdio};
