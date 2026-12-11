//! Deleting an image moves it to the trash, and only images Picasso made.

use picasso_service::{Gpu, Service, Settings};

fn service(root: &std::path::Path) -> Service {
    Service::new(Settings {
        folders: picasso_library::ModelFolders::under(&root.join("models")),
        index_path: root.join("index.json"),
        cache_dir: root.join("cache"),
        civitai_token: None,
        huggingface_token: None,
        output_dir: root.join("out"),
        gpu: Gpu::Card(0),
        keep_free: Vec::new(),
        mp4: false,
    })
    .unwrap()
}

#[tokio::test]
async fn files_outside_the_output_folder_are_refused() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("out")).unwrap();
    let other = root.path().join("keep.png");
    std::fs::write(&other, b"x").unwrap();
    assert!(service(root.path()).delete_image(&other).await.is_err());
    assert!(other.exists());
}

/// Touches the real trash, so it runs only when asked (`--ignored`).
#[tokio::test]
#[ignore = "moves a file to the user's trash"]
async fn an_image_goes_to_the_trash() {
    let root = tempfile::tempdir().unwrap();
    let day = root.path().join("out/2026-12-08");
    std::fs::create_dir_all(&day).unwrap();
    let image = day.join("120000-1.png");
    std::fs::write(&image, b"x").unwrap();
    service(root.path()).delete_image(&image).await.unwrap();
    assert!(!image.exists());
}
