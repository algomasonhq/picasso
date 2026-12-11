# stable-diffusion.cpp coverage

What the pinned stable-diffusion.cpp (`da1c031`, 2026-12-07) supports, and what Picasso exposes.
Source: `crates/sdcpp-sys/stable-diffusion.cpp/docs/models/README.md`. Phases refer to `ROADMAP.md`.
After bumping the pin, run `picasso check` (one test render per family on disk) and look at the pictures.

| Area | sd.cpp | Picasso today | Planned |
|---|---|---|---|
| Image families | SD 1.x/2.x/SDXL (+Turbo, distilled), SD 3/3.5, FLUX.1/.2/.3, Krea2, Anima, MOSS-Image, Qwen Image (+2.1), Z-Image (+L2P), Chroma (+Radiance), PixArt, HiDream-O1, ERNIE-Image, Fibo 2.0, Ideogram4, Iris-3B, Lens, LLaDA-Image, LongCat, Mage-Flow, Ming-Image, MiniMax-H3-Image, MiniT2I, Nucleus, Ovis, P-H3, PiD, SeFi, SenseNova U1.5, Boogu | SD 1.x, SDXL (Pony, Illustrious, NoobAI), Flux.1, Krea 2, Anima, MOSS | Phase 11: Z-Image Turbo, Qwen Image, Chroma, SD 3.5 (then HiDream, FLUX.2 Klein); rest Phase 15 |
| img2img / inpaint / outpaint | init image + strength, mask | – | Phase 10 |
| Hires fix | yes | recipe field, imported | Phase 10 (GUI + render) |
| Instruction editing | Qwen Image Edit, FLUX.1 Kontext, FLUX.2/.3, LongCat Edit, Mage-Flow-Edit, Boogu Edit, Fibo 2.0 Edit, LLaDA, MiniMax-H3 refs, Qwen Image 2.1, Instruct-Pix2Pix, CosXL-Edit | – | Phase 12 |
| Video | Wan 2.1/2.2 (+VACE, S2V), LTX-2.3/2.5, HunyuanVideo 1.5, LingBot-Video, MiniMax-H3 | – | Phase 13 |
| Super-resolution | ESRGAN / MoSR, SeedVR2, Kandinsky ImageSR 2.0, RelayVSR | – | ESRGAN Phase 10; others Phase 14 |
| Add-ons | LoRA, embeddings, ADetailer (DGL), ControlNet (incl. Z-Image via DGL), IP-Adapter, PhotoMaker, PuLID-Flux, LCM, AnimateDiff, TAESD | LoRA, embeddings | Phase 14 |
| Scripting | DGL generation scripts | – | Phase 15: node editor that writes DGL |
| Speed / memory | flash attention, tiled VAE, offload, GGUF/fp8/int8 weights, inference caching, SageAttention, RPC | partial (engine defaults) | Phase 10 settings page; Phase 11 VRAM-fit file versions |

ADetailer detectors: sd.cpp reads YOLOv8 *detection* checkpoints converted to safetensors (`scripts/convert_yolov8_to_safetensors.py`); segmentation and YOLOv9 models are not supported. Plan: convert the common ones (face_yolov8n/s/m/n_v2, hand_yolov8n/s from Bingsu/adetailer) once and host them; an in-app converter only if needed.
