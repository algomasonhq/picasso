# Picasso

Make images like the ones you see on Civitai, on your own GPU.

Paste a Civitai image link: Picasso reads its settings, finds the checkpoint,
LoRAs, embeddings and VAE it used, downloads what you are missing, and renders
it. From there, change the prompt, the seed or the add-ons and keep going.
Every image Picasso saves carries its recipe, so any of them can be opened
again later.

It runs as a desktop app, as a command-line tool, and as an MCP server so AI
assistants (Claude, and other MCP clients) can make images with it.
Rendering is done by [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp),
built into the binary; there is no Python, ComfyUI or web UI involved.

## What you need

- One of:
  - **Linux** x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12,
    Fedora 36 and later) and an NVIDIA GPU;
  - **Windows** 10 or 11, 64-bit, and an NVIDIA GPU;
  - **macOS** 13 or newer on Apple Silicon (M1 and later), using Metal.
- NVIDIA cards: RTX 20 / GTX 16 series or newer, with driver 570 or newer
  (`nvidia-smi` shows the version). For AMD and Intel cards see
  [Other GPUs](#other-gpus).
- A 64-bit CPU with AVX2 (any PC from about 2013 on).
- Disk space for models: a checkpoint is 2–13 GB, and some families need
  large text encoders too (up to ~19 GB). Picasso checks free space before it
  downloads.
- A free [Civitai API token](https://civitai.com/user/account) for most model
  downloads, and a [Hugging Face token](https://huggingface.co/settings/tokens)
  for the text encoders and VAEs of newer families.

## Install

**Linux:** download `picasso-<version>-linux-x86_64-cuda.tar.xz`, then:

```sh
tar xf picasso-*-linux-x86_64-cuda.tar.xz
cd picasso-*/
./install.sh            # ~/.local/bin/picasso, a menu entry and an icon
./install.sh --remove   # uninstall (models, images and settings are kept)
```

No root needed. CUDA libraries are linked in; only the NVIDIA driver is used
from the system.

**Windows:** run `picasso-<version>-windows-x86_64-cuda-setup.exe` (no
administrator rights needed; it adds Picasso to the Start menu), or unzip
`picasso-<version>-windows-x86_64-cuda.zip` anywhere and open `picasso.exe`.
From a terminal, `picasso.exe <command>` is the command line.

**macOS:** open `Picasso-<version>-macos-arm64.dmg` and drag Picasso into
Applications. The first time, macOS says it can't check the app (it isn't
notarized by Apple): open **System Settings → Privacy & Security** and click
**Open Anyway** next to Picasso. For the command line, link it onto your path:
`ln -s /Applications/Picasso.app/Contents/MacOS/picasso /usr/local/bin/picasso`.

Videos are saved as MP4 with OpenH264 Video Codec provided by Cisco Systems,
Inc., which Picasso downloads from Cisco the first time it saves a video
(Cisco covers the H.264 patent fees only for its own copy, fetched that way).
Turn off **Settings → Save videos as MP4** to never download it; videos are
then saved as GIF. The licenses of everything built into Picasso are in
`THIRD-PARTY-NOTICES.txt`.

## First run

Open **Picasso** from the app menu (or run `picasso`).

1. **Import a Civitai link**, e.g. `https://civitai.com/images/<id>`
   (civitai.com, .red and .green links all work), or open a PNG made by
   Picasso, A1111 or Forge. You can also drop a PNG on the window.
2. If files are missing, click **Download missing**. Add your tokens in
   **Settings** when asked.
3. Click **Generate** (or press Ctrl+Enter).

Images go to `~/Pictures/picasso`. Click one in the history strip to get its
recipe back. If an image used a LoRA that can't be found, its row offers
**Pick another**.

## Command line

Without a command, `picasso` opens the window.

```sh
picasso import https://civitai.com/images/<id>        # → recipe-<id>.toml
picasso resolve recipe-<id>.toml                      # which files are on disk
picasso download recipe-<id>.toml                     # fetch the missing ones
picasso generate recipe-<id>.toml                     # render it
picasso generate recipe.toml --seed random -n 4       # four new images
picasso generate recipe.toml --prompt "…" --size 832x1216 --lora detail:0.6 -o out.png
picasso import-png image.png                          # a PNG's recipe
picasso models --kind lora --compatible-with recipe.toml
picasso scan                                          # re-index the model folders
picasso settings                                      # show settings
picasso settings --models-dir ~/models --civitai-token … --hf-token …
picasso mcp                                           # MCP over stdio
```

`picasso <command> --help` lists every option.

## Use it from an AI assistant (MCP)

Picasso offers these tools: `import_civitai`, `download_missing`, `generate`,
`get_recipe`, `history`, `list_models`, `get_capabilities`.

Claude Code, starting Picasso itself:

```sh
claude mcp add picasso -- picasso mcp
```

Or, while the Picasso window is open, connect to it (same queue, same loaded
model, and the images show up in the window):

```sh
claude mcp add --transport http picasso http://127.0.0.1:7861/mcp
```

The window's MCP server listens on localhost only; turn it off in Settings
("Let AI assistants use Picasso"). `picasso mcp --http` runs the same server
without the window.

## Settings and files

| What | Where |
|---|---|
| Settings | `~/.config/picasso/config.toml` (owner-only) |
| Tokens | Settings, or `picasso settings --civitai-token/--hf-token`; the `CIVITAI_TOKEN` and `HF_TOKEN` environment variables override them |
| Models | your models folder: `checkpoints/`, `loras/`, `embeddings/`, `vae/`, `text_encoders/`, ComfyUI's layout (an existing ComfyUI models folder works as is) |
| Images | `~/Pictures/picasso` (each PNG holds its recipe) |
| Index and cache | `~/.local/share/picasso/`, `~/.cache/picasso/` |

The usual `XDG_*` variables move these folders. `--config` picks another
settings file. On Windows they are under `%APPDATA%\picasso` (settings) and
`%LOCALAPPDATA%\picasso` (models, index, cache); on macOS under
`~/Library/Application Support/picasso` and `~/Library/Caches/picasso`.
Images go to the Pictures folder everywhere.

## Supported models

| Family | Notes |
|---|---|
| SD 1.x | |
| SDXL, Pony, Illustrious, NoobAI | |
| Flux.1 | downloads clip_l, t5xxl and the Flux VAE when the checkpoint lacks them |
| Krea 2, Krea 2 Turbo | downloads the Qwen3-VL 4B text encoder and the Qwen Image VAE |
| Anima | downloads the Qwen3 0.6B text encoder and the Qwen Image VAE |
| MOSS Image | downloads the Qwen3.5 9B text encoder, its tokenizer and the FLUX.2 VAE |

Images made with other base models still import (prompt, size, seed and
LoRAs are kept, with a note); pick a supported checkpoint to render them.

Images made in a batch on Civitai only record the batch's first seed; Picasso
renders one image with that seed.

## Other GPUs

The GPU backend is chosen when Picasso is built. Release builds are CUDA
(Linux, Windows) and Metal (macOS); ROCm (AMD), Vulkan (any vendor) and
OpenCL builds come from source with one feature:

| Backend | Build with | Needs |
|---|---|---|
| CUDA (default) | `cargo build --release -p picasso` | CUDA toolkit; `CUDACXX`, `CUDAARCHS` (default `89;120`) |
| ROCm | `--no-default-features --features rocm` | ROCm; `ROCM_PATH`, `AMDGPU_TARGETS` |
| Vulkan | `--no-default-features --features vulkan` | Vulkan SDK; `VULKAN_SDK` |
| Metal | `--no-default-features --features metal` | macOS, Xcode command-line tools |
| OpenCL | `--no-default-features --features opencl` | OpenCL headers and loader |
| CPU only | `--no-default-features` | nothing (slow; used by CI) |

Vulkan has been tested on Linux with an NVIDIA card. Metal and the Windows
CUDA build have release scripts but have not been tried on a Mac or a
Windows PC yet. ROCm and OpenCL are wired up but not yet built or tested.

## Building from source

```sh
git submodule update --init --recursive   # stable-diffusion.cpp
cargo build --release -p picasso          # target/release/picasso
scripts/check.sh                          # format, lint, tests (CUDA)
scripts/check.sh --cpu                    # same, without a GPU toolkit
scripts/release.sh [cuda|vulkan|…]        # dist/picasso-<version>-linux-<arch>-<backend>.tar.xz
```

Needs a recent Rust toolchain (edition 2024), CMake, Ninja, a C++17
compiler and libclang (for the bindings).

Release packages are built by GitHub Actions (`.github/workflows/release.yml`):
pushing a tag like `v0.1.0` builds all three and attaches them to a draft
release. Locally, each is built on its own system (`scripts/setup-windows.ps1`
and `scripts/setup-macos.sh` install the tools once):

| Package | Command | Notes |
|---|---|---|
| Linux | `scripts/release-linux.sh` | inside Ubuntu 22.04 with Docker, so it runs on glibc 2.35 and newer |
| Windows | `powershell -ExecutionPolicy Bypass -File scripts\release-windows.ps1` | Visual Studio 2022 C++ tools, CUDA 12.8, LLVM, Ninja, Python; Inno Setup 6 for the installer. Clone with `git -c core.autocrlf=false clone --recursive …` so the stable-diffusion.cpp patches apply |
| macOS | `scripts/release-macos.sh [--sign "Developer ID Application: …" --notarize PROFILE]` | Apple Silicon; without `--sign` it is signed ad hoc, and other Macs need System Settings → Privacy & Security → Open Anyway the first time |

CUDA release builds carry code for every GeForce/RTX card since Turing; everyday builds
only for RTX 40 and 50 (`CUDAARCHS` changes that).

`scripts/icons.py` redraws the icon files from `packaging/linux/picasso.svg`.

## More

- [docs/SPEC.md](docs/SPEC.md): design, recipe format, MCP tools.
- [docs/ROADMAP.md](docs/ROADMAP.md): what's done and what's next.

## License

Apache License 2.0; see `LICENSE`.
