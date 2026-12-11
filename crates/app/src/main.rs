//! Binary entry point: wires config, logging and the chosen front end.
//! `picasso` alone opens the window; `picasso <command>` runs the CLI.

mod config;
mod config_edit;
#[cfg(unix)]
mod exit_hook;
mod gpu_choice;
mod gui_store;
mod paths;
mod settings_cmd;
mod tokens;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use picasso_cli::{Cli, Command};
use picasso_service::Service;

use crate::gui_store::ConfigStore;
use crate::paths::Paths;

fn main() -> ExitCode {
    init_logging();
    let cli = Cli::parse();
    let result = match cli.command {
        None => window(cli.config),
        Some(command) => terminal(cli.config, command),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// Opens the window (iced runs its own async runtime).
fn window(config_file: Option<PathBuf>) -> anyhow::Result<ExitCode> {
    hide_own_console();
    let paths = Paths::detect()?;
    let file = config_file.unwrap_or_else(|| paths.config_file.clone());
    let config = config::load_or_create(&file, &paths)?;
    let mcp_address = config.mcp.address;
    let service = Service::new(config.settings(&paths))?;
    #[cfg(unix)]
    exit_hook::install();
    picasso_gui::run(picasso_gui::Launch {
        service,
        store: Arc::new(ConfigStore { file, paths }),
        mcp_address,
    })?;
    Ok(ExitCode::SUCCESS)
}

/// Windows gives a console program its own console window when it is opened
/// from the Start menu or Explorer. The window doesn't need it, so it goes;
/// a console the user started Picasso from (shared with their shell) stays.
#[cfg(windows)]
#[allow(unsafe_code)] // two plain Win32 calls
fn hide_own_console() {
    use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    let mut processes = [0u32; 2];
    // SAFETY: the buffer holds as many entries as the length passed.
    let attached = unsafe { GetConsoleProcessList(processes.as_mut_ptr(), 2) };
    if attached == 1 {
        // SAFETY: detaching from a console has no preconditions.
        unsafe { FreeConsole() };
    }
}

#[cfg(not(windows))]
const fn hide_own_console() {}

/// Runs a CLI command.
fn terminal(config_file: Option<PathBuf>, command: Command) -> anyhow::Result<ExitCode> {
    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(async {
        tokio::spawn(force_quit_on_second_ctrl_c());
        // Ctrl-C drops `run`: downloads stop (resumable), renders are cancelled
        // and the GPU threads finish before the process exits.
        tokio::select! {
            result = run(config_file, command) => result.map(|()| ExitCode::SUCCESS),
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\ncancelled");
                Ok(ExitCode::from(130))
            }
        }
    })
}

/// Stopping can take a moment (a model mid-load finishes loading first); a
/// second Ctrl-C quits at once.
async fn force_quit_on_second_ctrl_c() {
    for _ in 0..2 {
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
    }
    eprintln!("quit");
    std::process::exit(130);
}

async fn run(config_file: Option<PathBuf>, command: Command) -> anyhow::Result<()> {
    let paths = Paths::detect()?;
    let config_file = config_file.unwrap_or_else(|| paths.config_file.clone());
    if let Command::Settings {
        models_dir,
        civitai_token,
        hf_token,
        gpu,
        keep_free,
    } = command
    {
        let change = settings_cmd::Change {
            models_dir,
            civitai_token,
            hf_token,
            gpu,
            keep_free,
        };
        return settings_cmd::run(&config_file, &paths, change);
    }
    let config = config::load_or_create(&config_file, &paths)?;
    let service = Service::new(config.settings(&paths))?;
    match command {
        Command::Mcp { http: None } => picasso_mcp::serve_stdio(Arc::new(service)).await,
        Command::Mcp { http: Some(addr) } => picasso_mcp::serve_http(Arc::new(service), addr).await,
        command => picasso_cli::run(command, &service).await,
    }
}

/// Logs go to stderr; level from `RUST_LOG` (default: warnings).
fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}
