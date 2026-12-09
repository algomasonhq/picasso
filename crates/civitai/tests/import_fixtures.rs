//! Imports every recorded Civitai image offline, through a fake API backed by
//! `fixtures/civitai`. One test per metadata shape seen in the wild; the
//! fixtures keep those shapes with made-up ids, hashes, names and prompts.

#![allow(clippy::unused_async_trait_impl, clippy::float_cmp)] // fake API must match the async trait; weights are exact literals

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use picasso_civitai::dto::{ImageItem, ImagesPage, LinkedResource, ModelVersion};
use picasso_civitai::{
    ApiError, CivitaiApi, ImportError, ImportNote, Imported, import_image, parse_image_link,
};
use picasso_domain::{ModelFamily, ResourceKind, Rng, Sampler, Scheduler, Tool, Warning};

struct FakeApi {
    images: HashMap<u64, ImageItem>,
    versions: HashMap<u64, ModelVersion>,
    by_hash: HashMap<String, ModelVersion>,
    linked: HashMap<u64, Vec<LinkedResource>>,
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/civitai")
}

fn json_files(dir: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&fs::read_to_string(path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

impl FakeApi {
    fn load() -> Self {
        let dir = fixtures();
        let images = json_files(&dir)
            .flat_map(|p| read::<ImagesPage>(&p).items)
            .map(|i| (i.id, i))
            .collect();
        let versions = json_files(&dir.join("model_versions"))
            .map(|p| read::<ModelVersion>(&p))
            .map(|v| (v.id, v))
            .collect();
        let by_hash = json_files(&dir.join("by_hash"))
            .map(|p| {
                let stem = p
                    .file_stem()
                    .unwrap()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                (stem, read::<ModelVersion>(&p))
            })
            .collect();
        let linked = json_files(&dir.join("linked"))
            .map(|p| {
                let id = p.file_stem().unwrap().to_string_lossy().parse().unwrap();
                (id, read::<Vec<LinkedResource>>(&p))
            })
            .collect();
        Self {
            images,
            versions,
            by_hash,
            linked,
        }
    }
}

impl CivitaiApi for FakeApi {
    async fn image(&self, id: u64) -> Result<Option<ImageItem>, ApiError> {
        Ok(self.images.get(&id).cloned())
    }

    async fn model_version(&self, id: u64) -> Result<Option<ModelVersion>, ApiError> {
        Ok(self.versions.get(&id).cloned())
    }

    async fn model_version_by_hash(&self, hash: &str) -> Result<Option<ModelVersion>, ApiError> {
        Ok(self.by_hash.get(&hash.to_ascii_lowercase()).cloned())
    }

    async fn model_versions_by_hashes(
        &self,
        hashes: &[picasso_domain::Sha256],
    ) -> Result<Vec<ModelVersion>, ApiError> {
        Ok(hashes
            .iter()
            .filter_map(|h| self.by_hash.get(h.as_str()).cloned())
            .collect())
    }

    async fn image_resources(&self, image_id: u64) -> Result<Vec<LinkedResource>, ApiError> {
        Ok(self.linked.get(&image_id).cloned().unwrap_or_default())
    }

    /// Like Civitai's search: versions of that kind with a file of that name.
    async fn versions_by_file_name(
        &self,
        kind: ResourceKind,
        file_name: &str,
    ) -> Result<Vec<u64>, ApiError> {
        let stem = |s: &str| s.trim_end_matches(".safetensors").to_ascii_lowercase();
        let mut ids: Vec<u64> = self
            .versions
            .values()
            .filter(|v| kind_of(v) == Some(kind))
            .filter(|v| v.files.iter().any(|f| stem(&f.name) == stem(file_name)))
            .map(|v| v.id)
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }
}

fn kind_of(v: &ModelVersion) -> Option<ResourceKind> {
    match v.model.kind.as_str() {
        "Checkpoint" => Some(ResourceKind::Checkpoint),
        "LORA" | "LoCon" | "DoRA" => Some(ResourceKind::Lora),
        "TextualInversion" => Some(ResourceKind::Embedding),
        "VAE" => Some(ResourceKind::Vae),
        _ => None,
    }
}

async fn import(id: u64) -> Result<Imported, ImportError> {
    let link = parse_image_link(&format!("https://civitai.red/images/{id}")).unwrap();
    import_image(&FakeApi::load(), &link).await
}

fn tool(i: &Imported) -> Tool {
    i.recipe.source.as_ref().unwrap().tool
}

fn has_note(i: &Imported, pred: impl Fn(&ImportNote) -> bool) -> bool {
    i.notes.iter().any(pred)
}

#[tokio::test]
async fn civitai_generator_image_imports_completely() {
    let i = import(100_002).await.unwrap();
    let r = &i.recipe;
    assert_eq!(tool(&i), Tool::Civitai);
    let ckpt = r.checkpoint.as_ref().unwrap();
    assert_eq!(ckpt.name, "Yarrow Pebble 24 v16.0");
    assert_eq!(ckpt.family, Some(ModelFamily::Sdxl));
    assert!(
        ckpt.sha256.as_ref().unwrap().matches_prefix("adde56c3db"),
        "the checkpoint keeps its file hash"
    );
    let weights: Vec<f64> = r.loras.iter().map(|l| l.weight).collect();
    assert_eq!(weights, [0.8, 0.4, 0.7]);
    assert_eq!(r.embeddings.len(), 2);
    assert!(r.vae.as_ref().unwrap().name.starts_with("Amber Dune 26"));
    let s = &r.sampling;
    assert_eq!(
        (s.seed, s.steps, s.sampler, s.cfg),
        (2_381_788_389, 25, Sampler::Euler, Some(4.0))
    );
    assert_eq!(
        (s.width, s.height, s.clip_skip, s.rng),
        (832, 1216, Some(2), Rng::Cpu)
    );
    assert!(r.prompt.positive.contains("BREAK"), "prompt kept verbatim");
    assert!(
        r.model_refs().all(|(_, m)| m.sha256.is_some()),
        "{:#?}",
        i.notes
    );
    assert!(i.warnings.is_empty(), "{:?}", i.warnings);
    assert!(i.resources.iter().all(|res| res.remote.is_some()));
}

#[tokio::test]
async fn civitai_resources_without_workflow_key() {
    let i = import(100_014).await.unwrap();
    assert_eq!(tool(&i), Tool::Civitai);
    let s = &i.recipe.sampling;
    assert_eq!(
        (s.sampler, s.scheduler),
        (Sampler::DpmPp2m, Some(Scheduler::Karras))
    );
    assert_eq!(i.recipe.loras[0].weight, 0.9);
    assert_eq!(
        i.recipe.checkpoint.as_ref().unwrap().family,
        Some(ModelFamily::Sdxl)
    );
}

#[tokio::test]
async fn second_generator_image() {
    let i = import(100_015).await.unwrap();
    assert_eq!(i.recipe.loras.len(), 1);
    assert!(i.recipe.checkpoint.as_ref().unwrap().sha256.is_some());
}

#[tokio::test]
async fn a1111_forge_image_resolves_checkpoint_by_hash() {
    let i = import(100_013).await.unwrap();
    let r = &i.recipe;
    assert_eq!(tool(&i), Tool::A1111);
    assert_eq!(r.sampling.rng, Rng::Cuda);
    assert_eq!(r.sampling.sampler, Sampler::EulerA);
    let ckpt = r.checkpoint.as_ref().unwrap();
    assert_eq!(ckpt.name, "Cobalt Raven 54 v28.0");
    assert_eq!(ckpt.family, Some(ModelFamily::Sdxl));
    // Two listed LoRAs plus one only named in an inline prompt tag, which
    // Civitai's own resource list missed.
    assert_eq!(r.loras.len(), 3);
    assert!(r.loras.iter().any(|l| l.model.name == "kestrel_violet_62"));
    assert!(
        !r.prompt.positive.contains("<lora:"),
        "tags removed from the prompt"
    );
    // LoRAs listed by name only stay unresolved, to be matched locally.
    assert!(r.loras.iter().all(|l| l.model.sha256.is_none()));
    // One LoRA's "name" is a full SHA256 Civitai doesn't know.
    assert!(has_note(&i, |n| matches!(
        n,
        ImportNote::NotOnCivitai {
            kind: ResourceKind::Lora,
            ..
        }
    )));
    // Hires fix with a model upscaler.
    assert!(r.hires.enabled);
    assert!((r.hires.scale - 2.0).abs() < 1e-9);
    let not_reproduced = &r.source.as_ref().unwrap().not_reproduced;
    assert!(
        not_reproduced.iter().any(|n| n.contains("R-ESRGAN 2x")),
        "{not_reproduced:?}"
    );
}

#[tokio::test]
async fn sibling_a1111_images_differ_only_in_loras() {
    let a = import(100_012).await.unwrap();
    let b = import(100_011).await.unwrap();
    // listed LoRAs + the one recovered from the prompt tags
    assert_eq!(a.recipe.loras.len(), 5);
    assert_eq!(b.recipe.loras.len(), 4);
    assert_eq!(a.recipe.checkpoint, b.recipe.checkpoint);
}

#[tokio::test]
async fn comfyui_image_uses_cpu_rng() {
    for id in [100_006, 100_005] {
        let i = import(id).await.unwrap();
        assert_eq!(tool(&i), Tool::ComfyUi, "{id}");
        assert_eq!(i.recipe.sampling.rng, Rng::Cpu);
        let s = &i.recipe.sampling;
        assert_eq!(
            (s.sampler, s.scheduler),
            (Sampler::DpmPp2m, Some(Scheduler::Karras))
        );
        let ckpt = i.recipe.checkpoint.as_ref().unwrap();
        assert!(ckpt.name.starts_with("Yarrow Pebble 50"), "{}", ckpt.name);
        assert_eq!(ckpt.family, Some(ModelFamily::Sdxl));
    }
}

#[tokio::test]
async fn civitai_generator_uses_gpu_noise_for_sd1() {
    // Reproduced only with GPU noise (Illustrious images need CPU noise).
    let i = import(100_010).await.unwrap();
    assert_eq!(tool(&i), Tool::Civitai);
    assert_eq!(i.recipe.sampling.rng, Rng::Cuda);
    let ckpt = i.recipe.checkpoint.as_ref().unwrap();
    assert_eq!(ckpt.family, Some(ModelFamily::Sd1));
}

#[tokio::test]
async fn batch_images_render_the_recorded_seed_without_a_note() {
    let i = import(100_016).await.unwrap();
    assert!(i.notes.iter().all(|n| !n.to_string().contains("batch")));
    assert_eq!(i.recipe.sampling.seed, 3_909_047_060);
}

#[tokio::test]
async fn civitai_generator_flux_cfg_is_guidance() {
    // Civitai's generator shows Flux guidance as "CFG scale"; 7 reproduces
    // the image, sd.cpp's default 3.5 doesn't.
    let i = import(100_009).await.unwrap();
    let s = &i.recipe.sampling;
    assert_eq!((s.cfg, s.guidance), (None, Some(7.0)));
    let ckpt = i.recipe.checkpoint.as_ref().unwrap();
    assert_eq!(ckpt.family, Some(ModelFamily::Flux));
    assert_eq!(s.rng, Rng::Cpu);
}

#[tokio::test]
async fn stripped_image_keeps_its_models_and_takes_the_checkpoints_settings() {
    // The uploader removed the prompt and settings; Civitai still lists the
    // checkpoint and two LoRAs (a third id no longer exists).
    let i = import(100_004).await.unwrap();
    let r = &i.recipe;
    assert_eq!(
        r.checkpoint.as_ref().unwrap().civitai_version_id,
        Some(200_013)
    );
    assert_eq!(r.loras.len(), 2);
    assert!(r.prompt.positive.is_empty());
    assert_eq!(i.notes.first(), Some(&ImportNote::NoSettings));
    assert!(
        !i.notes
            .iter()
            .any(|n| matches!(n, ImportNote::MissingSetting(_)))
    );
    // The checkpoint's own examples: 30 steps, CFG 7, Euler a, 1024x1360.
    let s = &r.sampling;
    assert_eq!(
        (s.steps, s.cfg, s.sampler),
        (30, Some(7.0), Sampler::EulerA)
    );
    assert_eq!((s.width, s.height), (1024, 1360));
}

#[tokio::test]
async fn stripped_image_takes_its_models_from_the_image_page() {
    // No settings, and the public API lists no models; the image page lists
    // the checkpoint and four LoRAs.
    let i = import(100_001).await.unwrap();
    let r = &i.recipe;
    assert_eq!(
        r.checkpoint.as_ref().unwrap().civitai_version_id,
        Some(200_016)
    );
    assert_eq!(r.loras.len(), 4);
    assert!(r.prompt.positive.is_empty());
    assert_eq!(i.notes.first(), Some(&ImportNote::NoSettings));
}

#[tokio::test]
async fn unknown_image_is_an_error() {
    let err = import(1).await.unwrap_err();
    assert!(matches!(err, ImportError::ImageNotFound(1)), "{err}");
}

#[tokio::test]
async fn krea2_imports_with_its_family() {
    let i = import(100_007).await.unwrap();
    let r = &i.recipe;
    assert_eq!(
        r.checkpoint.as_ref().unwrap().family,
        Some(ModelFamily::Krea2)
    );
    assert!(r.vae.is_none(), "Krea 2's VAE comes with the family");
    assert_eq!(r.loras.len(), 2);
    assert_eq!((r.sampling.width, r.sampling.height), (1776, 2368));
}

/// The Krea 2 fixture with its checkpoint hash and base model changed to a
/// family we don't support.
#[tokio::test]
async fn unsupported_base_model_imports_with_notes() {
    let i = import(100_008).await.unwrap();
    assert_eq!(i.recipe.checkpoint.as_ref().unwrap().family, None);
    assert!(has_note(
        &i,
        |n| matches!(n, ImportNote::UnsupportedBaseModel(b) if b == "MiniMax H3 Image")
    ));
    assert!(
        i.warnings
            .iter()
            .any(|w| matches!(w, Warning::UnknownFamily(_)))
    );
}

/// Hits the real API with any image made on Civitai's generator, e.g.
/// `CIVITAI_TEST_IMAGE=https://civitai.com/images/<id> cargo test -p picasso-civitai -- --ignored`.
#[tokio::test]
#[ignore = "needs network and CIVITAI_TEST_IMAGE"]
async fn live_import_of_a_link() {
    let client = picasso_civitai::Client::new(std::env::var("CIVITAI_TOKEN").ok()).unwrap();
    let link =
        std::env::var("CIVITAI_TEST_IMAGE").expect("CIVITAI_TEST_IMAGE: a Civitai image link");
    let link = parse_image_link(&link).unwrap();
    let i = import_image(&client, &link).await.unwrap();
    assert!(i.recipe.checkpoint.unwrap().sha256.is_some());
}

#[tokio::test]
async fn civitai_generator_noise_follows_enhanced_compatibility() {
    // Off: GPU noise (Illustrious images made so reproduce only with it).
    let off = import(100_015).await.unwrap();
    assert_eq!(off.recipe.sampling.rng, Rng::Cuda);
    // On: CPU noise.
    let on = import(100_002).await.unwrap();
    assert_eq!(on.recipe.sampling.rng, Rng::Cpu);
}

#[tokio::test]
async fn comfyui_image_naming_files_only_finds_them_on_civitai() {
    let i = import(100_003).await.unwrap();
    let r = &i.recipe;
    let ckpt = r.checkpoint.as_ref().unwrap();
    assert_eq!(
        ckpt.civitai_version_id,
        Some(200_017),
        "found by its file name"
    );
    assert_eq!(ckpt.family, Some(ModelFamily::Anima));
    assert_eq!(r.loras.len(), 1, "the LoRA is listed once");
    let lora = &r.loras[0];
    assert_eq!(
        lora.model.civitai_version_id,
        Some(200_019),
        "linked on the image page"
    );
    assert_eq!(lora.weight, 1.0);
    assert!(
        !has_note(&i, |n| matches!(n, ImportNote::UnsupportedBaseModel(_))),
        "{:?}",
        i.notes
    );
}
