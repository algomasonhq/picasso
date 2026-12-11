# Picasso — Specification (v1)

Status: draft for review · 2026-12-07 · nothing implemented yet.

---

## 1. Goal

A single Linux binary that generates images on an NVIDIA GPU with as little thinking as possible:

1. Pick a checkpoint (or import a Civitai image to get its whole setup).
2. Missing files are shown; one click downloads them.
3. Generate. Tweak. Generate again.

The same operations are available from a **CLI**, an **MCP server** (so LLMs can generate), and later an **iced GUI**.

**Long-term goal (decided 2026-12-08):** support everything stable-diffusion.cpp supports — all its image families, instruction editing, video, super-resolution and adapters — added in stages (ROADMAP phases 10–15). The first release covers the most-used families that run on GPUs with **less than 24 GB VRAM**; more follow release by release. Performance and ease for laymen come first.

### Non-goals (first release)

- Extensions. (A node editor over sd.cpp's DGL built-ins exists for advanced users, off by default: Settings ▸ General ▸ Show the node editor.)
- Searching or browsing Civitai (only models you have, or that an import references).
- Training.
- Windows / macOS / AMD (the engine stays backend-agnostic; see Phase 9).
- Variations (subseeds). Batches are in: a "Batch size" number box next to Steps (any count), each with its own random seed, shown as a grid; a click shows one big.

## 2. Principles

- **The app decides, the user clicks.** Fields the model doesn't use don't exist on screen. Choices are pre-filtered to what's compatible. Things that stop fitting are removed automatically with a one-line notice.
- **Everything is a Recipe.** Import, manual setup, history, CLI and MCP all produce or consume the same `Recipe`.
- **One process owns the GPU.** GUI, CLI-in-GUI-mode and MCP are front ends over one `service`; there is one generation queue.
- **Files are identified by SHA256, not by path.** Recipes stay portable between machines and folder layouts.
- **Small units.** One responsibility per file; traits only at real boundaries (metadata source, model store, downloader, generator). No trait for things with a single implementation and no seam to test.

## 3. Architecture

Cargo workspace. Arrows are the only allowed dependencies.

```
app ──► cli, mcp, gui ──► service ──► civitai, library, downloader, engine ──► domain
                                                           engine ──► sdcpp-sys
```

| Crate | Responsibility | Knows about |
|---|---|---|
| `domain` | `Recipe`, `Resource`, `ModelFamily`, capability table, validation. Pure, no I/O. | nothing |
| `civitai` | Parse links, call Civitai API, map image metadata → `Recipe`. | domain |
| `library` | Scan model folders, hash files, keep the index, resolve have/missing, cache Civitai model info + preview images. | domain |
| `downloader` | Resumable, verified downloads with progress events. | domain |
| `sdcpp-sys` | `bindgen` + `cmake` build of stable-diffusion.cpp at a pinned commit, CUDA on. Raw FFI only. | — |
| `engine` | Safe wrapper over `sdcpp-sys`; `Recipe` → sd.cpp options; keeps the loaded model warm; progress, preview and cancel. | domain, sdcpp-sys |
| `service` | The only entry point for front ends: import, resolve, download, generate, list models, history. Owns the job queue. | all of the above |
| `cli` | `clap` commands → service calls → terminal output. | service |
| `mcp` | `rmcp` server (stdio + streamable HTTP) → service calls. | service |
| `gui` | iced app (milestone 5). | service |
| `app` | `main.rs`: config, logging, wiring, picks the front end from argv. | everything |

Indicative file layout (small unit files):

```
crates/
  domain/src/      recipe.rs  resource.rs  family.rs  capabilities.rs  sampler.rs  validate.rs  error.rs
  civitai/src/     link.rs  client.rs  dto/{image.rs,model_version.rs}  meta_map.rs  sampler_names.rs  tool_detect.rs  error.rs
  library/src/     scanner.rs  hasher.rs  index.rs  resolver.rs  model_info_cache.rs  error.rs
  downloader/src/  job.rs  http_range.rs  verify.rs  progress.rs  error.rs
  sdcpp-sys/       build.rs  wrapper.h  src/lib.rs
  engine/src/      context.rs  options.rs  generate.rs  progress.rs  png_meta.rs  error.rs
  service/src/     service.rs  queue.rs  import.rs  resolve.rs  download.rs  generate.rs  history.rs  events.rs
  cli/src/         commands/{import.rs,resolve.rs,download.rs,generate.rs,models.rs,scan.rs}  output.rs
  mcp/src/         server.rs  tools/{import.rs,models.rs,download.rs,generate.rs,capabilities.rs,history.rs}
  app/src/         main.rs  config.rs  paths.rs  logging.rs
```

### Main dependencies

tokio, reqwest (rustls), serde, toml, serde_json, sha2, clap, rmcp, png, directories, tracing, thiserror (libraries), anyhow (only in `app`/`cli`), bindgen + cmake (build). iced in milestone 5. Versions are pinned in the workspace `Cargo.toml`.

## 4. Domain

### 4.1 Recipe (TOML on disk, same shape as JSON over MCP)

```toml
version = 1
name = "red coat in the rain"

[source]                      # present only when imported
kind = "civitai"              # civitai | png
url = "https://civitai.red/images/123456"
image_id = 123456
tool = "a1111"                # a1111 | comfyui | civitai | unknown
not_reproduced = ["ADetailer"]

[checkpoint]
name = "aurora_xl_v3"
sha256 = "…64 hex…"
civitai_version_id = 123456   # optional

[vae]                         # optional; only if the family/checkpoint needs one chosen
name = "sdxl_vae_fp16"
sha256 = "…"

[[loras]]
name = "detailBoost"
sha256 = "…"
weight = 0.8
triggers_added = []           # trigger words the app inserted (removed again with the LoRA)

[[embeddings]]
name = "negEmbedXL"
sha256 = "…"

[prompt]
positive = "masterpiece, 1girl, (red coat:1.2), …"
negative = "lowres, bad hands, …"   # only if the family supports it

[sampling]
seed = 1234567890
steps = 30
sampler = "dpm++2m"
scheduler = "karras"
cfg = 5.0                     # families with CFG
# guidance = 3.5              # families with distilled guidance (Flux)
clip_skip = 2
rng = "cuda"                  # cuda (= A1111, Civitai's generator for SD 1.x) | cpu (= ComfyUI, Civitai's generator otherwise)
width = 832
height = 1216

[hires]
enabled = false
scale = 1.5
denoise = 0.4
steps = 0                     # 0 = same as sampling.steps
upscaler = "Latent"
```

Extra components (Flux text encoders etc.) are not in the recipe: they come from the family (§4.2) and are resolved like any other file.

### 4.2 Model families and the capability table

Each family has one row. It decides what fields exist in GUI, CLI and MCP, what sizes are offered, and which extra files must be present. Adding a family that sd.cpp supports = adding a row.

| Family | Negative | CFG | Guidance | Scheduler | Clip skip | VAE choice | Embeddings | Native sizes | Extra required files |
|---|---|---|---|---|---|---|---|---|---|
| SD1.x | ✓ | ✓ | – | ✓ | ✓ | ✓ | ✓ | 512×768, 768×512, 512×512 | – |
| SDXL (incl. Pony, Illustrious, NoobAI) | ✓ | ✓ | – | ✓ | ✓ | ✓ | ✓ | 832×1216, 1024×1024, 1216×832, 896×1152 | – |
| Flux | – | – | ✓ | – | – | – | – | 896×1152, 1024×1024, 1152×896 | clip_l, t5xxl, ae (unless bundled) |
| Krea 2 (incl. Turbo) | ✓ | ✓ | – | ✓ | – | – | – | 832×1248, 1024×1024, 1248×832, 768×1376 | Qwen3-VL 4B text encoder, Qwen Image VAE |
| Anima | ✓ | ✓ | – | ✓ | – | – | – | 832×1216, 1024×1024, 1216×832 | Qwen3 0.6B text encoder, Qwen Image VAE |
| MOSS Image | ✓ | ✓ | – | ✓ | – | – | – | 1024×1024, 832×1216, 1216×832 | Qwen3.5 9B text encoder + its tokenizer.json, FLUX.2 VAE |

Extra files come from Hugging Face (Comfy-Org repos and the model authors'), each with a pinned SHA256 and size; other published quantizations of the same encoder (fp8, int8) are accepted when already on disk. A file inside the checkpoint (bundled VAE or encoder) is used instead of downloading. Each extra file feeds one sd.cpp input: `clip_l_path`, `t5xxl_path`, `llm_path`, `tokenizer` or the VAE.

Not supported yet: everything else sd.cpp supports, added in ROADMAP phases 11–15 (first Z-Image Turbo, Qwen Image, Chroma, SD 3.5). Their images still import, with a note, and render with any supported checkpoint the user picks.

**Fitting the GPU.** When a model is published in several file versions (full, fp8, GGUF Q8 / Q5 / Q4), Picasso downloads the best one that fits the card's VRAM (Settings ▸ Models, on by default), and offloads to RAM only when nothing fits.

Per-checkpoint overrides on top of the family row: `baked_vae` (hides VAE choice), recommended settings from Civitai (applied only to fresh recipes).

Family detection, in order: sd.cpp's own family probe on the checkpoint file → Civitai `baseModel` from the hash lookup → user choice (rare).

### 4.3 Validation

`domain::validate(recipe, capabilities) -> (Recipe, Vec<Warning>)` never fails on unsupported fields: it **drops them and returns warnings** (e.g. "negative prompt ignored: Flux has none"). It fails only on things that can't be fixed automatically (no checkpoint, size out of range).

Changing the checkpoint runs the same function: incompatible LoRAs/embeddings are removed and reported.

## 5. Civitai import

1. **Parse link.** Accept `civitai.com`, `civitai.red`, `civitai.green` `/images/{id}` links; extract the id. API calls always go to `https://civitai.com/api/v1`.
2. **Fetch image:** `GET /api/v1/images?imageId={id}&withMeta=true` with `Authorization: Bearer <token>` (header, never `?token=`). Civitai's browsing-level filter is inconsistent (the same image appears or not depending on params), so try `browsingLevel=31`, then no param, then `nsfw=X`, and take the first hit (see `PHASE1.md`). Settings may sit at `meta` or nested at `meta.meta`; handle both. Follow redirects (image CDN redirects).
3. **Detect the tool** that made it (A1111 parameter keys, ComfyUI workflow keys, `civitaiResources` from Civitai's generator) → `source.tool` → `rng` (`a1111` → `cuda`, or `cpu` with `RNG: CPU`; `comfyui` → `cpu`; `civitai` → by its `enhancedCompatibility` switch: off → `cuda`, on → `cpu`; without the switch (Flux and newer families) `cuda` for SD 1.x (`ecosystem: SD1` / base model `SD 1.x`), else `cpu`; each checked by reproducing generator images). Generator images known not to reproduce (before 2025; Anima, Krea 2 Turbo and MOSS Image) get a note saying so.
4. **Map `meta` → Recipe.** `meta` is free-form; known keys: `prompt`, `negativePrompt`, `seed`, `steps`, `sampler`, `cfgScale`, `clipSkip`, `Size`, `resources`, `additionalResources`, `civitaiResources`. Unknown keys are ignored, except a known list of features we can't reproduce (ADetailer, ControlNet, Hires upscaler models we don't have…) which go into `not_reproduced`.
   - **Prompt tags** are handled exactly as A1111 does: every `<word:args>` tag is removed (only the tag; the commas around it stay), and only lower-case `lora` / `lyco` tags load a LoRA. Others (`<Lora:…>`, `<hypernet:…>`) are reported as ignored, since A1111 ignores them too.
   - **Flux guidance:** Forge's `Distilled CFG Scale` → `guidance`. Civitai's generator shows Flux guidance as `cfgScale`, so for a Flux checkpoint from the generator `cfgScale` becomes `guidance`.
   - **Batches:** Civitai's generator stores the batch's first seed on every image of a batch (`quantity` > 1); image k's own seed is first + k (A1111-style, checked on Illustrious batches). The recipe keeps `source.batch = { count, first_seed }`. Rendering always makes one image with the recorded seed; with no note about the batch (no automatic multi-seed search: decided 2026-12-08).
5. **Sampler names.** A1111 combined names are split into sampler + scheduler (`"DPM++ 2M Karras"` → `dpm++2m` + `karras`). Mapping lives in one table (`sampler_names.rs`). Names sd.cpp doesn't support map to the nearest one plus a warning.
6. **Resolve resources** into SHA256 + version id:
   - `civitaiResources[].modelVersionId` → `GET /api/v1/model-versions/{id}`;
   - `resources[].hash` (A1111 AutoV2 etc.) → `GET /api/v1/model-versions/by-hash/{hash}`;
   - names only (ComfyUI images: `additionalResources`, `Model`; folder prefixes like `styles\foo.safetensors` dropped): first the versions Civitai links to the image (`/api/trpc/image.getGenerationData` — the site's own API, best effort, may change), matched by file name or as the only unresolved one of their kind, else added; then a Civitai model search by the file name, used only when exactly one version has that file;
   - otherwise match by name against the local library;
   - otherwise mark **unresolvable** (✗, offer "pick a replacement").
   - A checkpoint known only by name takes its family from its LoRAs' base model when they agree. Model-file stems drop only real extensions (`sample-base-v1.0` keeps `.0`).
7. **Validate** against the checkpoint's capabilities (§4.3) and return recipe + have/missing + warnings.

If `meta` is missing (uploader stripped it; the API sends `null` or `{"id": …, "meta": null}`) the import fails with a clear message; nothing is guessed.

## 6. Library

- **Models folder:** one setting (`[models] dir`, `picasso settings --models-dir`, GUI Settings) holding `checkpoints/`, `loras/`, `embeddings/`, `vae/`, `text_encoders/` (ComfyUI's layout, so a ComfyUI `models/` folder works as is). Downloads go there. Optional extra folders per kind are searched after it. Changing it keeps comments in the config file (`toml_edit`).
- **Index** at `~/.local/share/picasso/index.json`: path, size, mtime, sha256, kind, family, Civitai version id. Hashing only runs when size/mtime change; runs in the background with progress.
- **Civitai info for local files:** bulk `POST /api/v1/model-versions/by-hash` (≤100 SHA256 per call) → name, base model, trained words, recommended settings, preview image URLs. The response doesn't say which hash matched, and files are sometimes re-uploaded inside other versions, so a hash maps to the version whose *primary* file has it. Cached under `~/.cache/picasso/models/{sha256}/` (`info.json` + up to 4 previews resized by Civitai's CDN to 450 px via the `width=450` URL segment). Unknown files are re-asked after 7 days. Files Civitai doesn't know get a placeholder card.
- **Family extras** (Flux: CLIP-L, T5-XXL, AE) are implied by the checkpoint's family, not stored in recipes. Each has a fixed SHA256 + Hugging Face source (`domain::extra_file`); other variants are accepted by hash (fp8 T5). A checkpoint that bundles one (tensor-name prefixes read from the safetensors header, as sd.cpp does: `text_encoders.clip_l.`, `text_encoders.t5xxl.`, `vae.`/`first_stage_model.`) doesn't need it.
- **Browser contents:** local files + files referenced by any imported recipe (shown as "↓ size").

## 7. Downloader

- Sources: Civitai version file `downloadUrl` (`/api/download/models/{versionId}`) with the Civitai token; Hugging Face `resolve/main` URLs with the HF token (the Flux AE repo is gated).
- Redirects are followed by hand; the token goes only to the first host, never to the signed CDN URL.
- Local name: Civitai's file name; a generic one (`LoRA.safetensors`, `model.safetensors`, digits only…) is replaced by the model's name (`Soft_style_v1.0.safetensors`); `<stem>-<autov2>.<ext>` when taken. Hugging Face files keep their names.
- One download run at a time (two sessions never write the same file). Cancelling stops the transfers; `.part` files resume next time.
- Recipe files download first; family extras second, once the checkpoint is on disk and its bundled parts are known.
- A resumed file that fails verification is restarted from scratch once automatically.
- Writes `name.part` in the destination folder, resumes with HTTP `Range`, verifies SHA256 against Civitai's hash, then renames. A mismatch deletes the part file and reports.
- Two downloads at a time; progress events (bytes, total, speed) go to the service event stream.
- **Disk space** is checked before a run: the files' total size (minus `.part` bytes already there) plus 1 GiB must fit on each destination file system, else the run is refused with the folder, the size needed and the size free.
- A missing or rejected token says which one and how to set it (Settings, `picasso settings --civitai-token/--hf-token`, or the env var), and for Hugging Face that the model's license may need accepting.
- Runs alongside generation (separate from the GPU queue).

## 8. Engine

- **GPU backend** is a build-time choice: cargo features `cuda` (the app's default), `rocm`, `vulkan`, `metal`, `opencl`, or none for a CPU-only build (CI). `sdcpp-sys/build/backend.rs` holds one table row per backend (CMake switch, system libraries, frameworks, toolkit env vars); at most one may be on. CUDA links cuBLAS and the CUDA runtime statically (only the driver's `libcuda` is loaded from the system); NCCL and OpenMP are off. Nothing above the engine names a backend: devices come from ggml's own list (`cuda0`, `Vulkan0`, …), and messages use `engine::BACKEND` / `DRIVER_HINT`. Vulkan renders match CUDA on the test image.
- `sdcpp-sys` pins one stable-diffusion.cpp commit. sd.cpp just broke its C API (opaque option objects + string-keyed setters, `sd_ctx_create` / `sd_generate_image`), so existing community bindings are not relied on; we own the thin layer and bump the pin deliberately.
- **Warm model:** the context stays loaded while the checkpoint/VAE/extra files/embeddings/RNG are unchanged. Prompt, seed, size and sampler changes start sampling at once. LoRA changes don't re-read the checkpoint, but sd.cpp re-applies LoRAs to the weights in memory (≈5 s for three SDXL LoRAs).
- **Queue:** FIFO, shared by all front ends. Each job: progress (stage, step n/N), cancel. Previews later.
- **Cancel:** per image. Dropping the request that waits for an image cancels just that image: still queued, it is skipped; rendering, sd.cpp stops at the next step. MCP clients cancel with `notifications/cancelled` (or by disconnecting); in the CLI, Ctrl-C cancels and exits once the GPU is released (≈0.5 s; a second Ctrl-C quits at once).
- **GPU setting** (`[gpu] use` in config): `auto` (the card with the most VRAM, default), a card number, `both` or `split`. Cards are numbered in PCI bus order, as `nvidia-smi` and `picasso settings` show them (CUDA's own order differs: it puts the fastest card first).
  - One card: one worker, one job at a time.
  - Both: one worker per card, each with its own warm model; idle workers take the next job, so two images generate at once.
  - Split: one worker whose diffusion model is spread over all cards by layers (sd.cpp `diffusion=cuda1&cuda0` with CUDA, biggest card first; no NCCL needed), for models too big for one card; sd.cpp's auto-fit places the text encoders and VAE (on another card when they don't fit). Output matches a single-card render (mean difference 0.55/255 on the test image). The text encoder is not split: that crashes in sd.cpp for SDXL's CLIP (illegal memory access).
- **SDXL VAE:** separate SDXL VAEs overflow FP16 (pure white images) unless their convolutions are scaled; we always set sd.cpp's `force_sdxl_vae_conv_scale` (it only does that for the bundled VAE by default).
- **v-prediction:** sd.cpp detects it from the checkpoint's `v_pred` key; nothing to pass. A `ztsnr` key (NoobAI v-pred) rescales the noise schedule to zero terminal SNR, as A1111 and Forge do; upstream sd.cpp ignores the key, so this is our patch `crates/sdcpp-sys/patches/0001-zero-terminal-snr.patch`.
- **Errors** reach the user in plain words: no GPU for this build (with the driver check for its backend), GPU out of memory (smaller size, close other GPU programs, or split), a model file that can't be loaded.
- **No-CFG families (Flux):** CFG is sent as 1.0. sd.cpp's default (7) would add a negative pass, doubling the time and burning the image.
- **Output:** PNG in the output folder, `{date}/{HHMMSS}-{seed}.png` in local time (`-2`, `-3` … on a clash; never overwrites), with an A1111-format `parameters` text chunk (so Civitai and other tools read it, LoRA weights as `<lora:name:w>` tags, `RNG: CPU` when CPU noise; importing removes only the tag text, exactly like A1111, so the commas around it stay as A1111 fed them to the text encoder) plus a `picasso-recipe` chunk containing the full recipe TOML (lossless re-import). sd.cpp's own result carries its internal script, not settings, so we write the metadata ourselves.

## 9. CLI (milestones 1–3)

```
picasso import <civitai-url> [-o recipe.toml]       # prints recipe summary + have/missing
picasso import-png <image.png> [-o recipe.toml]
picasso resolve <recipe.toml>                        # have / missing / unresolvable table
picasso download <recipe.toml>                       # downloads everything missing
picasso generate <recipe.toml>... [-n COUNT]
        [--seed N|random] [--steps N] [--cfg X] [--guidance X] [--prompt TEXT] [--negative TEXT]
        [--sampler S] [--scheduler S] [--rng cuda|cpu] [--size WxH]
        [--checkpoint NAME|SHA] [--lora NAME[:WEIGHT]]... [--no-lora NAME]...
        [--save recipe.toml] [-o out.png]
picasso models [--kind checkpoint|lora|embedding|vae] [--compatible-with recipe.toml]
picasso scan                                         # re-index model folders
picasso check [--family F]... [--steps N]             # small test render per family on disk; fails if any breaks
picasso settings [--models-dir PATH] [--gpu auto|N|both|split] [--keep-free CARD=GB]...  # show / change settings
picasso mcp [--http [ADDR]]                          # stdio; or http://ADDR/mcp (default 127.0.0.1:7861)
picasso                                              # no subcommand: opens the window
```

Overrides go through the same validation as the GUI: dropped fields print a warning, never a failure.

`[gpu] use` picks the card(s) (auto = most free memory after the reserve); `[gpu] keep_free = [GB per card]` is what each card always leaves free for other programs (default 4 GB; GUI Settings ▸ Performance, `picasso settings --keep-free 1=8`). It becomes sd.cpp's `max_vram` per card (free memory minus the reserve), and model-fit choices (quantization, "fits this card") use the memory left after it.

`picasso check` is the test to run after bumping the sd.cpp pin: for each family it renders the smallest checkpoint on disk with the family's starter recipe (seed 1, longest side 768, at most `--steps`, 9 frames for video, a made-up start picture and tone where the family needs them) and fails on an error or a one-colour picture. Look at the pictures too: it can't tell a bad picture from a good one.

## 10. MCP

Transports: stdio (`picasso mcp`, for clients that start Picasso, e.g. `claude mcp add picasso -- picasso mcp`) and streamable HTTP at `/mcp` (`picasso mcp --http`, localhost only: other `Host` headers are refused). The GUI hosts the HTTP server in-process at `[mcp] address` (same queue, same loaded model, images appear in its history); `[mcp] serve = false` (Settings: "Let AI assistants use Picasso") turns it off. Each session remembers its **last recipe** (from import, get_recipe or generate); all sessions share the GPU.

| Tool | Input | Output |
|---|---|---|
| `get_capabilities` | `checkpoint` (name, part of it, or sha prefix) | family, fields it uses, native sizes, default settings, valid sampler and scheduler names |
| `list_models` | optional `kind`, optional `compatible_with` checkpoint | name, kind, file, sha256, family, base model, size, trigger words |
| `import_civitai` | `url` | recipe (JSON), each file on disk / missing / unknown, notes; an `offer` when files are missing: sizes, `download_missing`, and for unknown files look-alikes found online (`download_model`) |
| `download_missing` | optional recipe (default: last) | downloaded / failed / skipped per file; byte progress as MCP progress notifications |
| `generate` | optional `recipe`, else changes on the last recipe (`prompt`, `negative`, `seed` number or "random", `steps`, `cfg`, `guidance`, `sampler`, `scheduler`, `size` "WxH", `checkpoint`, `loras` [{name, weight}], `remove_loras`, `start_image` + `strength`, `mask`, `extend`, `references`, `end_image` (video: the picture a first-and-last-frame model ends on), `audio` (video: the voice a speech-to-video model lip-syncs the start picture to; WAV, or any format with ffmpeg), `control_image` + `control_type` + `control_strength`, `mask_shapes` + `mask_invert` + `mask_feather`, `look` + `look_strength`, `person` [paths]), or `fresh` + `checkpoint` + `prompt` for a new recipe with the family defaults; `count` 1–8; `wait_seconds` (default and limit 240); `download_missing` (fetch missing files first; otherwise the call lists them with the same offer as an import) | per image: JPEG preview (MCP image content, longest side ≤ 1568 px) plus id, PNG path and seed; the effective recipe; notes (dropped fields, removed add-ons). Still running after `wait_seconds`: the job id and its progress |
| `preview_mask` | `start_image`, `mask` and/or `mask_shapes`, `mask_invert` | the picture with the repainted area tinted red; share repainted |
| `search_models` | `query`, `kind`, `family` (default: the session checkpoint's, for LoRAs/embeddings/ControlNets), `base_model`, `source`, `sort`, `nsfw`, `limit`, `page` | Civitai and Hugging Face finds: kind, family, main file and size, licence (non-commercial flagged), gated/early-access note, whether it fits the session checkpoint |
| `model_files` | `source`, `id` | every version and file of a find |
| `download_model` | `source`, `id`, `version`, `file`, `kind`, `wait_seconds` | downloads into the kind's folder, checked against its SHA256 and indexed; a job id after `wait_seconds` |
| `wait_job` / `job_status` / `cancel_job` / `list_jobs` | `job` id (`wait_job`: `seconds`, default 240) | the job's result once done, else status and progress; jobs are shared by the server's sessions |
| `history` | `limit` (default 10) | newest images: id (`YYYY-MM-DD/HHMMSS-seed`), path, recipe summary |
| `get_recipe` | image id or PNG path | recipe (also from A1111 / Forge PNGs), file status and the missing-files `offer` |

Errors (missing files, unknown names, invalid sizes) come back as tool results with `isError`, worded for the LLM to act on; unknown sampler/scheduler names list the valid ones.

## 11. GUI (milestone 5)

Layout: recipe on the left, image on the right, history strip, Import ▾ menu (Civitai link popup, PNG, or a PNG dropped on the window), near-fullscreen model browser with cards and example-image carousels, fields driven by §4.2.

- Starts with the newest image's recipe. Clicking a history image loads its recipe (and its Civitai original, when it came from one).
- Adding a LoRA appends its trigger words to the prompt (skipping those already there); removing it, or a checkpoint change that drops it, takes those words out again. Placeholder trigger words such as "none" are ignored.
- Changing the checkpoint to another family fills that family's CFG/guidance when unset and moves to a native size unless the current one is native to both.
- Generate is blocked, with the reason next to the button, while there is no checkpoint, files are missing or downloading, or a render runs. Ctrl+Enter generates; Escape closes dialogs.
- The seed stays fixed (🔒) by default; unlocked, each Generate picks a new one.
- A LoRA or embedding that can't be found shows ✗ with **Pick another**: the model browser opens on that kind, and the pick takes its place (same position and weight; the old trigger words leave the prompt, the new ones join).
- With no recipe and no image (first run), the preview offers **Import a Civitai link** first, then Open a PNG…, then starting from a local checkpoint when there are any.
- The footer shows "● no GPU found" and Generate says why when the build's backend finds no card.
- Settings: models and output folders, graphics card, tokens (env vars shown as overriding), MCP on/off. Saving rebuilds the service and restarts MCP; refused while rendering or downloading.

## 11a. Tabs, image tools and settings page (phase 10 onwards)

Replaces the single-page tool layout above.

- **Tabs, A1111 style:** Text to image · Image to image · Inpaint · Outpaint · Edit · Upscale · Video. Each tab keeps its own input, recipe and result, so switching never loses work. Tabs a user never uses can be hidden (Settings ▸ Layout).
- **Stage:** tabs that take an image show **Input | Result** side by side. Input comes from a drop, a paste (Ctrl V), history or **Send to**.
- **Send to** under every result: copies the image *and* its prompt and settings into the target tab (Image to image, Inpaint, Outpaint, Edit, Upscale, Video).
- **Image to image:** one slider "How much to change" (A little … A lot) instead of a denoising number; size follows the input, snapped to the family's sizes.
- **Inpaint:** paint on the input (Brush, Erase, Size, Undo, Clear). The carried-over prompt is used and can be edited — no separate prompt for the painted area. Unpainted pixels are kept exactly (paste back with a feathered edge). An inpainting variant of the checkpoint is used when the user has one.
- **Outpaint:** shape buttons (Wider, Taller, All sides, 16:9 …) or drag an edge (64 px steps); same machinery as Inpaint.
- **Upscale:** no prompt. Methods: *Sharpen* (ESRGAN only), *Sharpen + new detail* (ESRGAN, then a low-strength pass with the image's checkpoint), *Best quality* (SeedVR2, later). Scale 2× / 4×. The upscaler is picked for the image (anime vs photo) and downloaded once.
- **Hires fix** ("When done: make it 2× bigger, with new detail") on Text to image; Civitai imports that used Hires fix fill it in.
- **Edit** (phase 12): instruction editing ("make her hair silver") with an edit model; the picker shows only edit-capable models; optional extra reference images.
- **Video** (phase 13): text or image to video; only video models in the picker; MP4 result with a player.
- **History strip** at the bottom is a setting (Settings ▸ Layout), on by default; the Gallery has everything either way. History thumbnails carry a badge for the tool that made them.
- **Settings** is a large page-like dialog with a search box and categories on the left. Everyday: General, Layout, Models, Accounts. Advanced: Performance (GPU, VRAM meter, offload, keep-loaded, flash attention, tiled VAE, inference cache, live TAESD preview), Generation (noise for new recipes, seed behaviour, trigger words, Hires defaults), Connections (MCP), Advanced (backend, weight-type override, threads, cache, logs, reset), About. Expert-only rows carry an ADV tag.
- **Wording:** noise is "GPU" / "CPU", without tool names; imports set it automatically.

## 12. Config and storage (XDG)

Standard XDG variables move these locations; there are no `PICASSO_*` environment variables. `--config` picks another config file.

| What | Where |
|---|---|
| Config | `~/.config/picasso/config.toml` (models folder, tokens, `[output] dir` (default `~/Pictures/picasso`), `[gpu] use`, `[mcp] serve` (default true) and `address` (default `127.0.0.1:7861`)); created owner-only (0600) |
| Tokens | `[tokens] civitai`, `huggingface` in the config (GUI Settings or `picasso settings --civitai-token/--hf-token` edit them); the standard `CIVITAI_TOKEN` / `HF_TOKEN` env vars override. Never logged. |
| Library index | `~/.local/share/picasso/index.json` |
| Model info + previews | `~/.cache/picasso/models/` |
| Recipes | wherever the user saves them; the GUI keeps none of its own: each image's PNG carries its recipe |
| Images | output folder (default `~/Pictures/picasso`) |

## 13. Errors, logging, tests

- Each library crate has its own `thiserror` enum; `anyhow` only at the binary edge.
- `tracing`; tokens and URLs with tokens are never logged.
- Unit tests with recorded JSON fixtures: link parsing, meta mapping, sampler-name splitting, tool detection, validation/capabilities, recipe TOML round-trip.
- Engine: one smoke test behind a `gpu` feature (tiny model, few steps).
- `scripts/check.sh` runs fmt, clippy (pedantic, `-D warnings`) and tests with CUDA; `--cpu` does the same with a CPU-only sd.cpp (`.github/workflows/check.yml`).

## 13a. Packaging

- `scripts/release.sh [backend]` builds `dist/picasso-<version>-linux-<arch>-<backend>.tar.xz`: the stripped binary, `install.sh`, a `.desktop` entry, the icon, the README, the LICENSE and `THIRD-PARTY-NOTICES.txt` (every Rust crate and C/C++ library built in, from `scripts/notices.py`). `scripts/release-linux.sh` runs it inside Ubuntu 22.04 (`packaging/linux/Dockerfile`) so the binary needs glibc 2.35, not the build machine's. CUDA release builds carry code for every card since Turing (sm_75, 80, 86, 89, 120, plus PTX); day-to-day builds only Ada and Blackwell.
- Windows: `scripts/release-windows.ps1` builds with MSVC and CUDA, embeds the icon, version details and manifest (`crates/app/build.rs`, `packaging/windows/`), puts cuBLAS's DLLs beside `picasso.exe` (Windows has no static cuBLAS), and writes a zip plus, with Inno Setup, a per-user installer. One console-subsystem exe serves both: opened from the Start menu it drops the console Windows gave it; from a terminal it is the CLI.
- macOS: `scripts/release-macos.sh` builds Metal for Apple Silicon into `Picasso.app` (`packaging/macos/Info.plist`, `.icns`), signs it (ad hoc, or Developer ID with the hardened runtime and the library-validation exception Cisco's OpenH264 needs), and notarizes the `.dmg` when given a notarytool profile.
- ggml's CPU code is built for x86-64-v3 (AVX2/FMA/F16C), never `-march=native`, so a build runs on other machines than the one that made it.
- The window carries the icon (`crates/gui/assets/icon.png`) and, on Linux, the app id `picasso` that matches the menu entry. `scripts/icons.py` renders every icon file from `packaging/linux/picasso.svg`.
- `install.sh` installs for the current user without root (`~/.local/bin`, the XDG applications and icon folders); `--remove` uninstalls and leaves settings, models and images.
- The CUDA binary needs only the NVIDIA driver (`libcuda.so.1` / `nvcuda.dll`, 570 or newer: releases are built with CUDA 12.8, the oldest toolkit that knows RTX 50 cards, because a toolkit newer than the driver can fail at start-up) and the C/C++ runtime from the system. The driver is not linked: `sdcpp-sys/shim/cuda_driver.c` loads it on first use, so without it the program still starts and says what to install.
- H.264 comes from Cisco's own OpenH264 build, never bundled: Cisco pays the patent royalties only for its binary downloaded to the user's machine. `generate/h264.rs` fetches it from ciscobinary.openh264.org the first time a clip is saved, checks the hash, and loads it at run time. The "Save videos as MP4" setting (on by default, `[output] mp4`) controls it and shows Cisco's required credit; off, or when the download fails, clips are saved as GIF.
- Sound, with ffmpeg as an optional separate tool (found on `PATH`, never bundled): a speech-to-video voice is read as WAV in Rust, other formats through ffmpeg (`generate/sound.rs`). A clip that comes with a soundtrack (LTX-2.3, with its audio VAE) is saved beside it as WAV; with ffmpeg and MP4, the sound goes into the MP4 and the WAV goes. `get_capabilities` says whether a family takes a voice or makes sound, and whether ffmpeg is installed.
- Clips play in the app: the full-screen viewer reads the MP4 (H.264 through OpenH264, `generate/playback.rs`) or GIF next to a clip's first frame and plays it with pause; "Play video" under the picture opens it there.

## 14. Milestones

1. **Import (no GPU):** domain, civitai, `picasso import`, `picasso resolve` against a scanned library.
2. **Library + downloads:** scanning, hashing, Civitai info cache, `picasso download`.
3. **Generate:** sdcpp-sys, engine, queue, `picasso generate` for SD1.x + SDXL; PNG metadata; `import-png`.
4. **MCP:** stdio + HTTP, all tools in §10.
5. **GUI:** iced.
6. **More families:** Flux (+ extra files), then Krea 2, Anima and MOSS Image, one capability row each.
7–9. Reproduction gaps, first run and robustness, shipping: see `ROADMAP.md`.

## 15. Risks and unknowns

| Risk | Mitigation |
|---|---|
| ~~`civitai.red` ids via `civitai.com/api`~~ | Verified in Phase 0. |
| ~~Mature images and browsing-level params~~ | Fallback query sequence, Phase 1. |
| A1111 LoRAs listed by name only (no hash) can't be found on Civitai: the public API has no lookup for them and the site's internal API refuses outside callers. | Mark unresolvable; "pick a replacement" in the browser. |
| sd.cpp C API churn (just had a breaking change). | Own `sdcpp-sys`, pinned commit, upgrade deliberately. |
| Reproduction is close, not guaranteed pixel-identical (different GPU math than PyTorch, unsupported features). | Same RNG mode as the source tool; show "not reproduced" list; side-by-side compare. |
| Civitai `meta` is free-form and often incomplete. | Tolerant mapping, fixtures from real images, clear "no metadata" error. |
| Flux and similar families need extra files not listed in the image metadata. | Family row lists them; resolver treats them as normal missing files. |
| Exact sd.cpp sampler/scheduler identifiers. | Read from sd.cpp at build/run time; mapping table checked against it in M3. |
