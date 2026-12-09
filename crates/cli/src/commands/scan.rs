//! `picasso scan`

use picasso_service::Service;

use crate::output::print_scan_progress;

pub async fn run(service: &Service) -> anyhow::Result<()> {
    let folders = &service.settings().folders;
    let configured = folders.iter().count();
    if configured == 0 {
        println!("No model folders configured; add them under [models] in the config file.");
        return Ok(());
    }
    let stats = service.scan(print_scan_progress).await?;
    println!(
        "{} model files · {} hashed · {} unchanged · {} gone · {} unreadable",
        stats.files, stats.hashed, stats.reused, stats.removed, stats.failed
    );
    Ok(())
}
