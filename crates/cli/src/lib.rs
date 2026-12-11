//! Command-line front end.

mod args;
mod commands;
mod output;
mod progress;

pub use args::{Cli, Command};
use picasso_service::Service;

/// Runs one command against the service.
pub async fn run(command: Command, service: &Service) -> anyhow::Result<()> {
    match command {
        Command::Import { url, output, force } => {
            commands::import::run(service, &url, output, force).await
        }
        Command::ImportPng { png, output, force } => {
            commands::import_png::run(service, &png, output, force).await
        }
        Command::Generate {
            recipes,
            overrides,
            count,
            save,
            output,
        } => {
            let plan = commands::generate::Plan {
                count,
                save,
                output,
            };
            commands::generate::run(service, &recipes, &overrides, plan).await
        }
        Command::Upscale {
            image,
            scale,
            detail,
            restore,
            output,
        } => commands::upscale::run(service, image, scale, (detail, restore), output).await,
        Command::Resolve { recipe } => commands::resolve::run(service, &recipe).await,
        Command::Download { recipe } => commands::download::run(service, &recipe).await,
        Command::Models {
            kind,
            compatible_with,
        } => commands::models::run(service, kind, compatible_with.as_deref()).await,
        Command::Scan => commands::scan::run(service).await,
        Command::Check { family, steps } => commands::check::run(service, &family, steps).await,
        // Settings live in the config file, and the MCP server is its own
        // front end; the app runs both.
        Command::Settings { .. } | Command::Mcp { .. } => {
            anyhow::bail!("handled by the app")
        }
    }
}
