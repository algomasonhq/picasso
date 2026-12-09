//! `picasso resolve <recipe>`

use std::path::Path;

use picasso_service::Service;

use super::recipe_file;
use crate::output::{print_resources, print_scan_progress};

pub async fn run(service: &Service, recipe_path: &Path) -> anyhow::Result<()> {
    let recipe = recipe_file::load(recipe_path)?;
    let resources = service.resolve(&recipe, print_scan_progress).await?;
    println!("{}", recipe_path.display());
    print_resources(&resources);
    Ok(())
}
