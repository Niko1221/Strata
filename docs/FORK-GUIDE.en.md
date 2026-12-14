# Strata-3060Ti fork setup guide

This fork is a working copy of [Strata](https://github.com/Niko1221/Strata) for an 8 GiB VRAM machine
(RTX 3060 Ti): its own qwen4/q36 engines, its own Qwen-Image-2.1 runner and model profiles. It installs
and runs on Windows 10/11 x64; below is everything a person needs right after cloning the repository.
Русская версия: [FORK-GUIDE.ru.md](FORK-GUIDE.ru.md).

## 1. What this fork is

On top of upstream it adds:

- `terminal/fork_setup.py` — the front door: checks the model files, writes the serve config and starts
  the local engines (Abiray Qwen4 q4_lite and KAT/Qwen3.6 q36).
- `engine-image/strata-image.exe` — our own Qwen-Image-2.1 runner on CUDA (no ggml, no
  stable-diffusion.cpp): DiT Q8_0/BF16 with block streaming through slots, TE Qwen3VL 8-bit layer by
  layer, Wan-layout VAE, FlowMatch dynamic sigmas, CFG, a frame animator.
- Image profiles (`quality`, `viggle4`/`viggle4_q8`, `chatr_bf16`, opt-in `viggle4_q5`) and the server
  bridge `terminal/serve/images.py`.
- q36/q4_lite speed-ups and helper scripts (KV types, prefill, SSD tiers) — see `LOCAL.en.md`.

## 2. Requirements

- Windows 10/11 x64.
- NVIDIA: a CUDA 13.x driver; builds target sm_86. Building needs MSVC 2022 and CUDA Toolkit 13.3
  (the fork's bat files use `F:/CUDA/cuda-13.3`, `F:/Program Files/Microsoft Visual Studio/18/...`).
- Python 3.10+ — `START-HERE.bat` installs 3.12 into the user profile when missing.
- Memory: 32 GiB RAM and 8 GiB VRAM — the profiles are built for this configuration (DiT/TE streaming).
  Disk: ~17 GB for the Q8+ image models and ~50 GB for the chat models.
- AMD/HIP: supported upstream, not tested by this fork.

## 3. Quick start

1. Clone the fork and open the repository root.
2. Run `START-HERE.bat`. The first run creates `terminal/.venv`, installs `requirements.txt`, finds the
   local engines/models, writes the serve config into the temp directory and starts the server.
3. Check without starting: `START-HERE.bat --check` (model and image profile), `--list` — what is installed.
4. Chat model: `--model abiray` (Qwen4 q4_lite, default) or `--model kat` (KAT q36). Window:
   `--context 204800` (auto for the machine), port `--port 8080`, expert SSD tier `--ssd`.
5. Image generation: `--images auto|on|off` (auto enables when the exe and the files are there) and the
   `--images-profile quality|viggle4|viggle4_q8|chatr_bf16` profile.
6. Open `http://127.0.0.1:8080` (web UI) — the API is OpenAI-compatible: `http://127.0.0.1:8080/v1`.

## 4. Where the models live

The paths are hard-coded in `terminal/fork_setup.py` (`MODELS`, `QWEN4_TOKENIZER`, `Q36_TOKENIZER`) and in
`terminal/tools/image/sakura.py` (`MODELS_DIR = D:/Strata/models/webmp3`); the engine executables go
through `STRATA_FORK_STRATA_EXE`, `STRATA_FORK_Q36_EXE`, `engine-image/strata-image.exe`.

```
D:/Strata/
  models/
    Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf        # qwen4exp, q4_lite (31 GB)
    katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf   # qwen35moe/q36 (~18 GB)
    webmp3/
      Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf            # DiT Q8_0
      Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf  # TE 8-bit
      viggle4/qwen_image_2.1_turbo_Q8_0.gguf              # Viggle 4-step DMD Q8_0
      chatr/qwen-image-2.1-step90000-BF16.gguf            # ChatR base BF16
      unsloth_vae/qwen_image_2.1_vae_bf16.safetensors     # Wan-layout VAE (Unsloth)
  packs/qwen4-abiray-iq4/tokenizer, packs/qwen36-iq4xs/tokenizer
```

To move the models, edit `MODELS_DIR`/the paths in those two files; the file names and sizes must match
the `FILES` entries in `sakura.py` (which also carry SHA-256), otherwise `--check`/`images_ready` will
report what is missing.

## 5. Supported types and quants

- Chat: GGUF of the `qwen4exp` architecture (q4_lite engine) and `qwen35moe`/q36 (q36 engine). Quants —
  whatever the engine accepts (in use: IQ4_XS; KAT/Huihui/Abiray files). Tokenizers live in `packs/`.
- Image DiT: Qwen-Image-2.1 GGUF — Q4_K_M, Q5_K_M, Q8_0, BF16. Support is broad, but this bench ships
  and recommends **only Q8_0/BF16**: the lower quants lose quality (Q5/Q8 against a Q4 probe gave
  PSNR 20.2/19.0 dB, SSIM 0.85/0.83 at the same composition; lower is worse). The `viggle4_q5` profile
  stays opt-in for users who have the files.
- Text encoder: Qwen3VL GGUF, 4-bit and 8-bit. The 8-bit one is recommended (8.11 GB, streams layer by
  layer, 0.635 GB VRAM) and it is the uncensored one.
- VAE: **Wan-layout** safetensors (`qwen_image_2.1_vae_bf16`, the Unsloth copy). The Comfy-Org file with
  diffusers names does not fit.

## 6. The models we run

| File | Size | SHA-256 (first 8) | Where from | Uncensored |
| --- | --- | --- | --- | --- |
| `Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf` | 7 591 580 704 | `58983d62` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF) and the [Uncensored repo](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) — the same file | the DiT is neutral; the TE makes it uncensored |
| `Sakura-TextEncoder-…-Uncensored-8bit-8.11GiB.gguf` | 8 709 519 552 | `1522b6e7` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) | **yes** |
| `viggle4/qwen_image_2.1_turbo_Q8_0.gguf` | 7 591 582 496 | `1261d1bf` | [Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF) | not stated |
| `chatr/qwen-image-2.1-step90000-BF16.gguf` | 14 230 297 376 | `027501fd` | [botp/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/botp/Qwen-Image-2.1-Uncensored-Omni-Quantized) | **yes** (uncensored fine-tune) |
| `unsloth_vae/qwen_image_2.1_vae_bf16.safetensors` | 675 508 656 | `71879ffd` | Unsloth, Qwen-Image-2.1 (VAE) | not about censorship |
| `Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf` | ~31 GB | — | HF Abiray (Qwen4-35B-A3B Uncensored, i1) | yes (in the name) |
| `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf` | ~18 GB | — | HF, the KAT-Coder provider (i1) | not stated |

See each repository card for the license (Qwen Research License for Qwen-Image-2.1 derivatives; every
file has its own LICENSE/NOTICE). Full SHA-256 values live in `terminal/tools/image/sakura.py` (`FILES`).

## 7. Image: profiles, numbers, API

Profiles (Q8+/BF16 by default):

| Profile | DiT | TE | Steps | 512² | 768×1152 | VRAM (driver) |
| --- | --- | --- | --- | --- | --- | --- |
| `quality` | Sakura Q8 (streamed) | 8-bit | 8 | 8.65 s (hit) / ~11 s (miss) | 23.1 s | 2.3–4.8 GB |
| `viggle4` = `viggle4_q8` | Viggle Q8 (streamed, 4-step DMD) | 8-bit | 4, dynamic | 8.65 s (hit) / ~11 s (miss) | 12.3–12.4 s | 2.3–2.8 GB |
| `chatr_bf16` | ChatR BF16 (streamed) | 8-bit | 35, dynamic, CFG 5 | ~4 min (237 s) | — | 3.2–3.9 GB |
| `viggle4_q5` (opt-in) | Viggle Q5_K_M (resident) | 4-bit | 4 | ~6.7 s | 12.5 s | 6.2–6.9 GB |

API: `POST /v1/images/generations` with `{"prompt": "...", "size": "768x1152"}` (one picture per request,
`size` up to 2048). On 8 GiB the text engine unloads during generation (`gpu_policy: auto`) and comes
back on the next chat request.

Animations: `python terminal/tools/image/animate.py --prompt "..." --frames 8 --fps 4 --motion vary
--profile viggle4 --cond-cache D:/Strata/cache/cond -o out.apng` (`--gif` builds a GIF instead of APNG).
`--cond-cache` caches the prompt's text embeddings: repeated frames skip the TE (-20% on a series).

The web UI's Images tab has an **Animate** block (Frames, FPS, Motion, APNG/GIF): the same
`animate.py` through `POST /v1/images/animations`, one GPU job at a time.

## 8. Chat q36/q4

- `--model abiray` — Qwen4 q4_lite: prefill 4096, KV fp16 up to 32k and q4_0 above, reserve 512 MiB,
  speculation `--spec 2`.
- `--model kat` — q36: chunk 128, prefill 2048, KV q4_0, `--mtp 0`, `--att-mb 256`, reserve 512 MiB,
  no CUDA Graph on the wide windows.
- Windows: with 32 GiB RAM and 8 GiB VRAM the practical q36 limit is 200k (verified); 160k/200k run with
  `--no-graph` and the SSD tier when RAM is short (`--ssd`).
- API: OpenAI-compatible (`/v1/chat/completions`), the web UI on the same port.

## 9. Settings

The switch registry is `terminal/data/settings-register.json`, the description is `docs/SETTINGS.md`.
The fork flags/env used most:

- `STRATA_DIT_SLOTS` (2..8) and `STRATA_DIT_AHEAD` (1..4) — streamed DiT slots/prefetch depth (default
  6/2; 6 slots: +5.5% at 768×1152).
- `STRATA_IMAGE_COND_CACHE` — the TE cond cache directory (same as `--cond-cache`).
- `STRATA_Q36_SUPER_CHUNK`, `STRATA_Q36_NO_MMQ`, `--fa`, `--kv-type`, `--att-mb`, `--vram-reserve-mib` —
  q36 speed-ups (see `LOCAL.en.md` and `docs/research/`).

## 10. Diagnostics

- Memory: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` under load (idle PCIe/clocks are
  low — not a defect).
- "Does not fit" on 8 GiB: run `--check`, confirm streaming (the profile picks streamed for Q8), close
  other processes; for chat — `--mtp 0`, `STRATA_MMQ_KQ=0`, `--vram-reserve-mib 512`.
- The first image run is slow: it reads 17 GB of weights from the SSD; `strata-image --warm` (or a server
  start with `--images on`) warms the page cache (~27 s once).
- A repeated prompt is slow: enable `--cond-cache` (0.3 MB per prompt).
- Building the image runner: `glm/scripts/build_strata_image_2026-12-11.bat` (nvcc, CUDA 13.3, sm_86);
  the main engine: `terminal/build-strata.bat`.

## 11. Appendix: smoke checks

```
START-HERE.bat --check            # the model and the image profile are ready
START-HERE.bat --list             # what is installed and where
strata-image --warm --te ... --dit ... --vae ...        # warm-up (rc=0, WARM OK)
strata-image ... --cond-cache DIR -o a.png              # the first run writes the cache, a repeat reads it
```

Expected Q8+TE8 numbers on this machine: 512² 8.65 s (hit) / ~11 s (miss), 768×1152 12.3–12.4 s
(Viggle) and 23.1 s (Sakura, 8 steps), 1024² 27.9 s; ChatR 512² ~4 min. Measured on an RTX 3060 Ti
8 GiB, 32 GiB RAM, Windows 11 22631, CUDA 13.3.
