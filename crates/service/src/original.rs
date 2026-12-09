//! The image an imported recipe came from, for side-by-side comparison.

use std::path::PathBuf;

use picasso_civitai::CivitaiApi;
use picasso_domain::{Source, SourceKind};
use picasso_downloader::Job;

use crate::error::ServiceError;
use crate::service::Service;

impl Service {
    /// The Civitai image `source` names, downloaded once into the cache.
    /// `None` when there is nothing to show (not from Civitai, a video, or
    /// the image is gone).
    pub async fn original_image(&self, source: &Source) -> Result<Option<PathBuf>, ServiceError> {
        let Some(id) = source
            .image_id
            .filter(|_| source.kind == SourceKind::Civitai)
        else {
            return Ok(None);
        };
        let dir = self.settings().cache_dir.join("originals");
        if let Some(cached) = cached(&dir, id) {
            return Ok(Some(cached));
        }
        let Some(url) = self.civitai().image(id).await?.and_then(|item| item.url) else {
            return Ok(None);
        };
        let Some(extension) = still_image_extension(&url) else {
            return Ok(None);
        };
        let job = Job {
            url,
            token: None,
            dest: dir.join(format!("{id}.{extension}")),
            sha256: None,
        };
        Ok(Some(self.downloader().download(&job, |_| {}).await?))
    }
}

fn cached(dir: &std::path::Path, id: u64) -> Option<PathBuf> {
    IMAGE_EXTENSIONS
        .iter()
        .map(|e| dir.join(format!("{id}.{e}")))
        .find(|p| p.is_file())
}

const IMAGE_EXTENSIONS: [&str; 4] = ["jpeg", "jpg", "png", "webp"];

/// The URL's extension if it is a still image (Civitai also hosts videos).
fn still_image_extension(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?.to_ascii_lowercase();
    let extension = path.rsplit_once('.')?.1.to_owned();
    IMAGE_EXTENSIONS.into_iter().find(|e| *e == extension)
}

#[cfg(test)]
mod tests {
    use super::still_image_extension;

    #[test]
    fn keeps_still_images_only() {
        let base = "https://image.civitai.com/x/abc/original=true/";
        assert_eq!(
            still_image_extension(&format!("{base}1.jpeg")),
            Some("jpeg")
        );
        assert_eq!(
            still_image_extension(&format!("{base}1.PNG?x=1")),
            Some("png")
        );
        assert_eq!(still_image_extension(&format!("{base}1.mp4")), None);
        assert_eq!(still_image_extension(base), None);
    }
}
