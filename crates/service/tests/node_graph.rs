//! The node editor's starting graph renders on the GPU.

use picasso_service::nodes::{Arg, Graph};
use picasso_service::{Gpu, Service, Settings};

/// Needs a GPU and an SDXL checkpoint at `PICASSO_TEST_SDXL`.
#[tokio::test]
#[ignore = "needs a GPU and an SDXL checkpoint"]
async fn the_starting_graph_renders() {
    let Ok(checkpoint) = std::env::var("PICASSO_TEST_SDXL") else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let service = Service::new(Settings {
        folders: picasso_library::ModelFolders::under(&root.path().join("models")),
        index_path: root.path().join("index.json"),
        cache_dir: root.path().join("cache"),
        civitai_token: None,
        huggingface_token: None,
        output_dir: root.path().join("out"),
        gpu: Gpu::Card(1),
        keep_free: Vec::new(),
        mp4: false,
    })
    .unwrap();
    let mut graph = Graph::text_to_image();
    for id in [1, 2, 3] {
        graph.set(id, "path", Some(Arg::Value(checkpoint.clone())));
    }
    let path = service.run_graph(&graph, |_| {}).await.unwrap();
    let picture = image::open(&path).unwrap();
    assert_eq!((picture.width(), picture.height()), (1024, 1024));
    std::fs::copy(&path, std::env::temp_dir().join("picasso-node-graph.png")).ok();
}
