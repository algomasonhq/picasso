# Picasso — Roadmap

Companion to `SPEC.md`. Each phase ends with a "done when" check that must pass before the next starts.
Sizes are relative: S (a few sessions), M, L.

## Phase 0 — Foundation and risk spikes (S)

- `git init`, Cargo workspace, empty crates from SPEC §3, rustfmt + `clippy -D warnings`, a single `check` script (fmt, clippy, test).
- `fixtures/` folder for recorded Civitai JSON.
- **Spike A:** call `civitai.com/api/v1/images?imageId=…` with a real `civitai.red` image id (with token). Confirms the import path.
- **Spike B:** build stable-diffusion.cpp with CUDA on this machine, generate one SDXL image with its own CLI. Confirms GPU, drivers, build toolchain.

**Done when:** both spikes pass. If A fails, stop and decide together how `.red` links are handled.

## Phase 1 — Import, no GPU (M) — done

- `domain`: Recipe + TOML round-trip, families, capability table (SD1.x, SDXL, Flux), `validate`.
- `civitai`: link parser, client, DTOs, tool detection, sampler-name table, meta → Recipe, resource resolution (version id / hash / name).
- `library` (minimal): scan folders, SHA256 hashing, index file.
- CLI: `picasso import`, `picasso resolve`.

**Done when:** 10 real Civitai images (A1111, ComfyUI, Civitai-generator, one with no metadata) import into correct recipes; `resolve` lists have / missing / unresolvable correctly.

## Phase 2 — Library and downloads (M) — done

- Incremental hashing (size/mtime), background progress.
- Bulk by-hash lookup → model info + preview images cache.
- `downloader`: `.part` files, HTTP Range resume, SHA256 verify, 2 parallel.
- Hugging Face downloads (Flux text encoders etc.) with `HF_TOKEN` / `[tokens] huggingface`.
- CLI: `picasso download`, `picasso models`, `picasso scan`.

**Done when:** import → download → resolve shows all ✓; a download killed halfway resumes; a corrupted file is caught.

## Phase 3 — Generate (L) — done

- `sdcpp-sys` (pinned commit, CUDA), `engine` safe wrapper, Recipe → sd.cpp options.
- Warm model (no reload when only prompt/seed/LoRA change), single GPU queue, progress, cancel.
- PNG writer: A1111 `parameters` + `picasso-recipe` chunks; `picasso import-png`.
- `picasso generate` with overrides; SD1.x + SDXL.
- v-prediction checkpoints (e.g. NoobAI V-Pred): sd.cpp detects them from the `v_pred` key itself.
- RNG for Civitai-generator images: `cpu` (it runs ComfyUI); `cuda` gave a different composition.

**Done when:** an A1111-made Civitai image reproduces visually close; our PNG re-imports to an identical recipe; a seed-only change starts without reloading the model.

## Phase 4 — MCP (S–M) — done

- `rmcp` server, stdio + streamable HTTP, tools from SPEC §10, progress notifications.

**Done when:** an LLM client (e.g. Claude Code over stdio) goes import → download → generate end to end, and gets the image back.

## Phase 5 — GUI (L) — done

- iced app: recipe panel with capability-driven fields, preview + Original/Mine/Side-by-side, history strip, model browser (cards + carousel), Import ▾ popup, settings.
- MCP over HTTP served from the running GUI (shared queue and loaded model).

**Done when:** every planned flow works for real; an LLM generating via MCP shows up in the GUI's history.

## Phase 6 — More model families (M)

- Flux.1 already done in Phase 4. Add the image families Civitai users post now and our pinned sd.cpp supports: Krea 2 (incl. Turbo), Anima, MOSS Image. Left out, with reasons in SPEC §4.2: MiniMax H3 Image, Qwen Image 2.1, SD 3.x, Chroma, Z-Image.
- Per family: capability row, extra files (text encoders, VAE) as normal missing files, sampler check, one Civitai image reproduced.

**Done when:** each added family imports, resolves its extra files, and generates.

## Phase 7 — Reproduction gaps (M)

- "Pick a replacement": a resource Civitai can't find (A1111 LoRA listed by name only) gets a replace action in the model browser.
- Batch uploads: each image gets its own seed, not the batch's first.
- Civitai generator images from 2023–24 (neither noise mode reproduces them) and the SD 1.x contrast residual: find the cause or explain it in the app.

**Done when:** every known gap is fixed or shown to the user with a one-line reason.

## Phase 8 — First run and robustness (M)

- Empty start (no models, no history): import is the obvious first action.
- Tokens: a missing or rejected Civitai / Hugging Face token says so and points to Settings, where it can be entered.
- Disk-space check before downloads; plain messages for out-of-GPU-memory, no GPU, driver mismatch.
- Keyboard shortcuts, PNG drop and the file dialog checked in a real window.
- Memory stays flat over many renders and model switches.

**Done when:** a fresh user account gets from nothing to a reproduced image with only clicks.

## Phase 9 — Ship (S–M)

- GPU backend is a build-time choice (`cuda` today; `vulkan`, `rocm`, `metal` and the rest of ggml's backends selectable, built and tested on their own machines later). Nothing above the engine assumes CUDA.
- Release build, one binary; `.desktop` entry and icon; release tarball with an install script.
- CI running `scripts/check.sh` (GPU tests skipped); version tags.
- README, short user guide, connecting Claude Code / Desktop to the MCP server.

**Done when:** a tagged release installs on a clean Linux box with a supported GPU and generates.

## Plan from 2026-12-08: everything stable-diffusion.cpp supports, in stages

Release 1 = phases 10–11: the most-used families on GPUs under 24 GB VRAM. Later releases add the rest. UI per SPEC §11a.

## Phase 10 — Tabs and image tools (L)

- Tab bar with per-tab state and **Send to**; Input | Result stage.
- Image to image, Inpaint, Outpaint, Upscale (ESRGAN: Sharpen, Sharpen + new detail), Hires fix — for every family already supported.
- Settings page with categories and search; history strip as a setting (on by default).

**Done when:** a generated image can go Text to image → Inpaint → Outpaint → Upscale by clicks only, and each tab keeps its own state.

**Status:** tabs, Send to, mask brush, outpaint room picker, Upscale (Sharpen / + new detail), "When done: Make bigger", Settings page with search, history toggle, batches with a grid and click-to-zoom are in. Verified on the GPU with SDXL through the CLI; the GUI chain is checked headless. **Done.**

## Phase 11 — Popular families under 24 GB (M–L)

- Z-Image Turbo, Qwen Image, Chroma, SD 3.5 (then HiDream, FLUX.2 Klein as they fit).
- Pick the file version that fits the GPU (full / fp8 / GGUF Q8–Q4); offload only when nothing fits.

**Done when:** each family imports, downloads a version that fits a 12–16 GB card, and generates. → **Release 1.**

**Status:** Z-Image Turbo/Base, Qwen Image, Chroma, SD 3.5 (+ Turbo) and FLUX.2 Klein 4B/9B have capability rows, Civitai names and their encoders/VAEs. Extra files come in variants; the one downloaded fits the chosen GPU's memory (fp8/int8 encoders on smaller cards). Checkpoints without a family label are probed with sd.cpp once and cached. Switching a recipe to a family that samples differently brings that family's steps, sampler, schedule and CFG. Verified on the GPU: Z-Image Turbo (a Civitai image reproduced closely), SD 3.5 Medium (fp8, 14 s at 1024²), Chroma1-HD Q8_0 GGUF with a LoRA (Civitai 99557720, 88 s at 832×1216). Qwen Image fp8 (Civitai 119684075, 64 s at 832×1216).

## Phase 12 — Edit tab (M)

- Qwen Image Edit, FLUX.1 Kontext, then FLUX.2 / LongCat / the rest of sd.cpp's edit models; optional reference images.

**Status:** Edit tab for FLUX.1 Kontext, Qwen Image Edit, FLUX.2 Klein and LongCat Image Edit: the start picture plus optional reference pictures (`ref_images`); CLI `--reference`, MCP `references`. Verified on the GPU: FLUX.1 Kontext dev (Q4_K_S GGUF), 30 s at 1024².

## Phase 13 — Video tab (L)

- Wan 2.2 (5B, 14B GGUF), then LTX-2, HunyuanVideo, LingBot, MiniMax-H3. MP4 output and player.

**Status:** Wan 2.2 TI2V 5B and Wan 2.1 (T2V, I2V) through `sd_generate_video`. Clips are written as H.264 MP4 (Cisco's OpenH264 build, downloaded on first use and loaded at run time, + muxide), or as GIF when that is turned off, beside a first-frame PNG that carries the recipe; "Play video" opens it. Verified on the GPU: Wan 2.2 TI2V 5B (Q8_0 GGUF), 49 frames at 704×1280 in 91 s. Video tab with an optional start picture and a length slider. Wan 2.2 A14B (two experts), LTX-2, HunyuanVideo, LingBot and MiniMax-H3 are not in yet.

## Phase 14 — Add-ons (M–L)

- ADetailer (DGL; YOLOv8 detectors pre-converted and hosted), ControlNet, IP-Adapter, PhotoMaker, PuLID, LCM, TAESD live preview, SeedVR2 / Kandinsky ImageSR upscaling.

**Status:** Sharp live previews (tiny TAESD decoders for SD 1.5/SDXL/SD 3/FLUX.1/FLUX.2, fetched quietly once; latent projection otherwise). DGL scripts run in the engine. Upscale ▸ Restore (SeedVR2). Image tab: Keep the outlines (ControlNet canny for SD 1.5, Union for SDXL); Use it as ▸ Its look (IP-Adapter, SD 1.5/SDXL) and ▸ The person in it (PhotoMaker v1, SDXL); also `--outlines`, `--look`, `--person` and the MCP equivalents. All verified on the GPU. LCM works as an ordinary LoRA. After the first release: ADetailer (sd.cpp runs it as a DGL script; its YOLOv8 detectors ship as PyTorch `.pt` and need converting to safetensors, and an in-app converter that needs no Python is parked on branch `wip/yolo-converter`). Skipped: PuLID and PhotoMaker v2, which need a Python/insightface step and so can't ship in the single binary.

## Phase 15 — Long tail and node editor (L)

- Remaining sd.cpp families.
- ComfyUI-like node editor that builds sd.cpp DGL scripts: creative workflows without custom-node downloads.

**Status:** sd.cpp architecture names for the Wan, SDXL/SD 1.x variants and FLUX.2 Klein map to families. Added ERNIE Image (+Turbo), Ovis Image, LongCat Image (+Edit), Chroma Radiance. Node editor (Settings ▸ General ▸ Show the node editor, then the Nodes button): a list of nodes, one sd.cpp DGL built-in each (the catalog is read from sd.cpp's `dgl-builtins.md`, so new built-ins appear on their own); inputs are typed in, wired from an earlier node's result or one of its fields, or written as `=expression`; model paths have Browse. It shows the script as it is built, runs it on the GPU and saves the picture with the script as its text. Starts from a text-to-image graph (verified on the GPU with SDXL).

## Later (not committed)

Civitai search in the model browser · variations (subseeds) · Windows / macOS builds.

## Plan from 2026-12-11: MCP first, everything sd.cpp does

Worked in order; each item is ticked with how it was verified. Later, not in this plan: ADetailer and the depth/pose map extractors.

- [x] 1. Inpaint/outpaint: pixels outside the mask stay byte-identical, seams blend, outpaint matches the edges; before/after slider in the viewer.
  - Big pictures inpaint a render-sized window at full detail; the model repaints a band around the mask and the result fades across it. Verified on the GPU (SDXL, CLI): beyond the band 0 pixels changed at 1024² and 2048²; outpaint keeps the first 960 of 1024 columns exact and continues the room. Viewer: results of a start picture show a draggable before/after divider (wheel zoom, drag pan, double click fit/1:1); checked headless with a real brush-painted inpaint rendered on the GPU.
- [x] 2. Masks the MCP can make: box, ellipse, sides ("left half"), feather, invert.
  - `generate` takes `mask_shapes` (box, ellipse, left/right/top/bottom with amount), `mask_invert`, `mask_feather`; new `preview_mask` tool shows the mask in red with the share covered; CLI `--mask-shape/--mask-invert/--mask-feather`; GUI "Keep painted" toggle. Verified through the HTTP MCP server on the GPU (SDXL): inverted ellipse kept the chair (no change inside 0.8 of its radius) on a new beach terrace; "left 0.3" drew a bookshelf, 0 pixels changed beyond x=380 of 1024; GUI keep-painted render checked headless.
- [x] 3. ControlNet: every ControlNet sd.cpp supports, all controllable over MCP; canny made in-app; depth/pose take a ready-made map.
  - Recipes carry a `control` (old `outlines` recipes still load): outlines, lineart, softedge, scribble, lines (MLSD), depth, pose, normal, segment, tile. ControlNet files per family: SD 1.5 (one ControlNet 1.1 per type), SDXL (Union promax), Z-Image Turbo and Z-Image (Fun Union 2.1 + Tile). Edges are found in the app for any picture; dark-on-light drawings are inverted; maps are cut to the render's shape. MCP `control_image`/`control_type`/`control_strength`, `get_capabilities` lists `control_types`; CLI `--control/--control-type/--control-strength`; GUI Image tab ▸ Use it as ▸ Its layout with a type picker. Verified through the HTTP MCP server on the GPU: SDXL pose, scribble and depth; SD 1.5 pose; Z-Image Turbo outlines and pose (downloads fetched by `download_missing`); GUI layout render checked headless. One ControlNet per render (sd.cpp's generation path); custom ControlNet files come with the model browser (item 5); Flux Canny/Depth are families (item 8).
- [x] 4. MCP jobs: long renders return a job id; status, wait, cancel, list.
  - `generate` and `upscale` run as jobs shared by the server's sessions; a call waits `wait_seconds` (default 240) and otherwise returns the job id with its progress. New tools `wait_job`, `job_status`, `cancel_job`, `list_jobs`; a client cancelling a waiting call stops its job. Verified through the HTTP MCP server on the GPU: a 3-image SDXL job started with `wait_seconds: 0`, polled mid-sampling, then collected with `wait_job`; an 8-image job cancelled after 6 s (one image saved, the next render started at once); a Wan 2.2 5B video returned its job id after 20 s and `wait_job` delivered the 45-frame MP4 at 79 s.
- [x] 5. Model browser: search/filter Civitai + Hugging Face by type, family and base model; download from the GUI and MCP; check it fits the current model; gated-model and license messages.
  - MCP `search_models` (words, kind, family — by default the session checkpoint's for add-ons — Civitai base model, source, sort, nsfw, paging), `model_files`, `download_model` (a job; SHA256-checked, indexed). Each find says whether it works with the current checkpoint, its licence (non-commercial flagged) and whether it's gated or early access. GUI browser: "On disk / Find online" with result cards (preview, family, size, downloads, licence, fit), Download with progress on the card, then "On disk — click to use". Verified live: SDXL LoRA search fit the session's Juggernaut; downloaded Pixel Art XL from Civitai and two LoRAs from Hugging Face, rendered with and without the LoRA (clearly different); a gated FLUX.1-dev download started with the HF token and was cancelled as a job; GUI headless: online checkpoint search with previews, a 2.1 GB checkpoint downloaded from its card and shown as on disk.
- [x] 6. Recipes offer to download whatever is missing, in the GUI and MCP.
  - MCP `import_civitai` and `get_recipe` add an `offer` when files are missing: what, how big, `download_missing()`, and for files no source knows by hash, look-alikes of the same family found on Civitai and Hugging Face by name (`download_model`). `generate` refuses with the same offer, or with `download_missing=true` fetches first and renders. GUI: "Pick a replacement" opens the browser with the file's name searched, online when nothing on disk matches; an unknown checkpoint gets "Find it online". Verified live: with a LoRA of the test image moved away, the import offered it (254 MB), `generate(download_missing=true)` fetched a byte-identical file and rendered; an unknown "watercolor_style_v2" LoRA got six SDXL look-alikes over MCP; the GUI banner opened the online replacement search for it (headless).
- [x] 7. VRAM fit: pick GGUF quantization and offload automatically from the card's memory.
  - Downloads from the browser (GUI and MCP `download_model` without `file`) take, of a model's files, the main one if it fits the card, else the biggest variant that fits (fp16 → fp8 → GGUF Q8…Q2), else the smallest; family files already pick their variant the same way. `search_models`/`model_files` show the file chosen for this card and whether each fits ("part of it stays in RAM" otherwise). What doesn't fit is offloaded by sd.cpp under the per-card `max_vram` budget set for every model. Verified: unit tests for 32/24/12/6 GB cards; live on the 32 GB card, a Z-Image Turbo GGUF repository with Q2…Q8 files picked Q8_0 (6.6 GB), downloaded it and rendered a clean picture from it over MCP.
- [ ] 8. Families in waves, each with a capability row, a file catalog, a recipe and a real render test: Wan 2.2 14B (t2v/i2v/s2v), VACE, first/last-frame video, FLUX.2 dev, FLUX.3 Klein, Qwen Image 2.1, Qwen Edit 2509/2511, SD2/SD-Turbo/SDXL-Turbo, Flux Fill/Canny/Depth, LTX-2.x, HunyuanVideo 1.5, then the rest of sd.cpp's list.
  - Wave 1 progress: Wan 2.2 T2V 14B and I2V 14B (high-noise expert fetched with the family, picked by card memory; `end_image` for first/last-frame clips), verified over MCP with real downloads: a 33-frame 832×480 T2V clip, and an I2V clip that starts and ends on two given pictures. Flow shift per family from sd.cpp's recipes. S2V needs audio input; it comes with the video item (10).
  - Verified by real renders: VACE 1.3B (text and reference to video), Qwen Image 2.1 (legible sign text), FLUX.2 dev (Q8 GGUF over MCP, Mistral encoder fetched by download_missing), Qwen Image Edit 2511 (door and bicycle recoloured, rest unchanged; sd.cpp's zero-timestep setting passed for 2511 files). Rows added, not yet rendered: LTX-2.3 (+ distilled), HunyuanVideo 1.5 (t2v, i2v), FLUX.3 Klein (+ base), FLUX.2 Klein base, Flux Fill/Canny/Depth, SD 2.x, SD-Turbo, SDXL-Turbo, FLF2V, VACE-Fun.
- [x] 9. Viewer: mouse-wheel zoom around the cursor, click-and-drag panning, a full-screen photo viewer (arrow keys, zoom, fit/1:1) in the gallery and viewport.
  - "⛶ Full screen" in the gallery and under the viewport opens the picture on black, full window: ‹ › and the arrow keys step through the set, wheel / + / − zoom about the cursor or centre, 0 fits, 1 is actual size, drag moves, Esc goes back (the gallery then shows the picture it ended on). Checked headless on real history pictures (open, 1:1, Fit, next, close) and by unit tests for zoom keys and requests.
- [ ] 10. Video: ffmpeg as a separate optional tool, and video playback in the viewer.
- [ ] 11. A per-family render test run against new sd.cpp versions.

### Waiting on Rocky

(nothing yet)
