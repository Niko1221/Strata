# Hakua / Strata

![Strata Hakua / はくあ v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

**Release:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · upstream base: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [release notes](_docs/RELEASE_NOTES_v0.13.7.md) · [日本語](README.ja.md)

> Windows x64 builds are **unsigned manual builds**. Check the SHA-256 of any downloaded file before running it. Model weights are not included.

## What's new in v0.13.7

v0.13.7 merges the upstream **v0.2.40** catalog list, model picker and Advanced-mode feature settings into Hakua while keeping every fork-only feature and setting.

### Upstream catalog list

- **DeepSeek-V4.1-Flash-1214** uses the official Hugging Face 5-shard **GSQ-RCO** builds: `IQ1_S` (1.50 bpw, 96.71 GiB, default), `IQ1_M` (1.75 bpw, 112.73 GiB) and `IQ2_XXS` (2.00 bpw, 129.27 GiB), with the upstream DSpark-3 drafter, Engram and Vision file names.
- Catalog rows and family metadata from upstream v0.2.40 are present for DeepSeek-V4.1, Muse-Glimmer 1.5 30B, NemoChonk Nano 95B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Hy4-Flash, Ling-3.2-Air, Qwen3.6-35B-A3B / Ornith-1.5, and Inkling 2 Mini.
- Hakua additions stay in the same catalog: `muse-glimmer`, `deepseek41`, Qwen4 `trunk40` splits, DSV4.1 `trunk` / `engram` / `mtp` splits, and the Universal GGUF family.

### Model picker

- The shared chat **model picker** lists local native models and API models together, groups rows by family, and opens the Models page on the exact row selected (upstream `#7014`).
- **Muse MoE / DeepSeek V4.1** is selectable next to the other native families. The picker and Models page show GPU placement and check the DeepSeek pack before loading.
- Qwen4, Ling, NemoChonk, Glimmer and DeepSeek pickers expose the same source-specific context, effort, drafting and vision choices as the upstream v0.2.40 Models page.

### Advanced-mode feature settings

- Upstream **Advanced** engine fields are in the settings catalog: `adv.rope`, `adv.ropeBase`, `adv.tensorSplit`, `adv.numa`, `adv.grammar` and `adv.logLevel`.
- Per-model serving fields from upstream are available where the model uses them: Effort defaults, MTP / DSpark drafting, Loop (2 steps), N-gram / vision options, concurrent requests, KV cache format, layer split, GPU order and memory reserves.
- Hakua-only settings remain untouched: multi-GPU roles and model placement, serving policy, native QSA indexer, DSV4.1 Engram corrector, refusal projection, auto/activation steering, and local-memory read/write permissions.

## Local features

- Open **Muse MoE / DeepSeek V4.1** in Models. Choose **MoE-4** or **DeepSeek V4.1 Flash · 1214**. The app shows which GPUs will run the model and checks the DeepSeek pack before loading.
- Supported Qwen3.8 Dense models use the native CUDA engine for PQ2_0 and PTQ1_0 weights and for Spin8 or F16-K / Turbo-V caches. The Windows build runs without an external llama-server.
- Keep using saved skills and [Hakua Memory 0.5.1](https://github.com/zapabob/hakua-memory/releases/tag/v0.5.1) (contradiction guard on the local harness). [RustXNG 1.2.0](https://github.com/RustXNG/RustXNG/releases/tag/v1.2.0) starts locally on demand. Web searches go to the selected search providers.
- Speech supports [speech.cpp 0.20.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.0) and [Irodori CPU for Windows 0.2.0](https://github.com/zapabob/irodori-CPU-windows/releases/tag/v0.2.0). Select a v5 PDD GGUF in the voice settings. In-app read-aloud serves **Ogg Opus** when `ffmpeg` is on PATH (else WAVE); set `STRATA_TTS_WAV=1` to keep WAVE. CLI: `strata tts --engine irodori --status`.
- Tools for long or multi-card sets: `tools/hakua/muse_moe4_split.py`, `tools/evolution/qwen4_split_fast.py`, `tools/hakua/dsv41_split_gguf.py` and `tools/hakua/nemochonk_splitter.py`. See [tools/hakua/README.md](tools/hakua/README.md).

## Install and overwrite

Start with the [Windows install guide](docs/HAKUA_INSTALL.md). This PC's existing desktop installation is at `C:\Strata\Apps\Strata-app-0.13.1-stage97`; the v0.13.7 Host, Control and desktop shell are built from this tree and overwritten into that folder. Restart Strata from the desktop shortcut after an update.

- **Upstream installers** remain on [Niko1221/Strata](https://github.com/Niko1221/Strata/releases). This fork's unsigned Windows release assets are on [zapabob/Strata releases](https://github.com/zapabob/Strata/releases): [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130,567,120 bytes, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) and [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS). The installer carries the app shell, Host, Control, Harness, Node and notices; GPU engines are separate components.
- Verify a downloaded archive or installer with PowerShell `Get-FileHash -Algorithm SHA256`. Compare the full value against the release's `SHA256SUMS`. An unsigned installer has no Authenticode publisher check; do not bypass SmartScreen warnings.
- Back up settings and chats before a manual overwrite. Model files and chats live outside the program files.
- See [release notes](_docs/RELEASE_NOTES_v0.13.7.md) for what this release builds and what was verified on this PC.

## Models

`strata.exe --families` on Windows (or `./strata --families` on Ubuntu) reports the compiled families. Pass one of those names to `--family`. NemoChonk uses `nemochonk` for GGUF and `ncx` for its `.strata` packs. Qwen4 Lite requires a build reporting `q4_lite` for `--geometry`. See [docs/MODELS.md](docs/MODELS.md) and [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) for sizes, hardware limits and sources.

<details>
<summary><b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1_S (1.50 bpw, 96.71 GiB), IQ1_M (1.75 bpw, 112.73 GiB), IQ2_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4_NL GGUF 103.0 GiB, Q8_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-DeepSeek-V4.1-Flash-1214-Q8_0` 0.48 GiB / `-BF16` 0.91 GiB).

Runs from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2_XS (10.23 GiB), IQ2_S (10.99 GiB), IQ3_XXS (11.76 GiB), IQ3_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4_K_XL (14.61 GiB), UD-IQ4_XS, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 |
| **Meta** | INT4-Q4_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB). Hakua adds MoE-4 / CMoE Top-2 conversion, the QSA sparse attention indexer and the DSV4.1 Engram corrector. See [docs/MUSE_MOE4.md](docs/MUSE_MOE4.md).

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><b>Mistral 5 NemoChonk Nano 95B A7B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB). Hakua's **NemoChonkSplitter** produces `dense`, `experts`, `shared`, `mtp` and `dflash2` roles. See [docs/NEMOCHONK.md](docs/NEMOCHONK.md).

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata)

</details>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS. Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory. Hakua's `qwen4_split_fast.py` splits fused Qwen4 GGUFs into `trunk40` roles. See [docs/QWEN4_35B.md](docs/QWEN4_35B.md).

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next, Hy4-Flash, Ling-3.2-Air, Qwen3.6-35B-A3B / Ornith-1.5, Inkling 2 Mini</b></summary>

The remaining upstream v0.2.40 catalog rows and sidecars are listed with sizes, memory requirements and links in [docs/MODELS.md](docs/MODELS.md). Hardware backends and limits are in [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md).

</details>

## Build from source

From this checkout, run commands inside a shell prepared by `C:\Strata\Dev\env.cmd` (it sets Rust, Node, Python, Visual Studio and CUDA 13.5).

```powershell
# Host (Node web UI + engine host)
cd app\host
npm run typecheck
npm run build

# Desktop shell (Tauri)
cd ..\desktop\src-tauri
cargo build --release --features native-only

# Unified CUDA 13.5 engine (existing Ninja build tree)
cmake --build C:\Strata\Dev\output\muse-opt-build --config Release --parallel 5
```

The engine build tree is configured for `sm_86` and `sm_120a`. `tools/packaging/package_engine.py` packages a built tree as an engine component. `tools/bump_hakua_product_version.py --check` verifies that VERSION, package files, CMake, installer and docs agree.

Hakua's engine shares the upstream v0.2.40 families and Hakua's Muse/DSV4.1 engines in one `strata.exe`; `strata-dsv41.exe`, `strata-glimmer.exe` and `strata-muse-glimmer.exe` are compatibility components.

## Verify on this PC

```powershell
# Host targeted tests (catalog, model picker, NativeSettings, dsv41, engine tab)
cd app\host
node scripts\test.mjs tests\model-picker.test.mjs tests\chat-model-picker.test.mjs tests\qwen4-family-picker.test.mjs tests\native-settings.test.mjs tests\native-settings-file.test.mjs tests\native-settings-response.test.mjs tests\engine-tab.test.mjs tests\dsv41-catalog.test.mjs tests\catalog-registered.test.mjs tests\french-catalog.test.mjs tests\languages-and-catalog.test.mjs tests/glimmer-catalog.test.mjs tests/nemochonk-catalog.test.mjs

# Repository checks
python tools\bump_hakua_product_version.py --check
python tools\release_manifest.py --check
python tools\check --only docs
python tools\check --only host-build
```

The results from this release build are recorded in [_docs/2026-12-24_hakua-0137-release_Cursor.md](_docs/2026-12-24_hakua-0137-release_Cursor.md).

## Hakua fork vs upstream Strata

This tree is **[zapabob/Strata](https://github.com/zapabob/Strata)** (`main`). It merges **[Niko1221/Strata](https://github.com/Niko1221/Strata)** through **v0.2.40** (`715c2c3b1`) and keeps Hakua-only paths: Muse MoE tooling, DSV4.1 split packs, the Universal GGUF runner, local RustXNG / Hakua Memory / CPU TTS, and Hakua's multi-GPU placement and serving settings.

| Topic | Upstream | Hakua |
| --- | --- | --- |
| Release | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) | **[v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb)** (unsigned manual Windows build) |
| Catalog | v0.2.40 families and rows | Same rows + `muse-glimmer`, `deepseek41`, `universal`, MoE-4 and role splits |
| Model picker | Shared chat picker, Models page rows | Same picker + Muse MoE / DeepSeek V4.1 entry and GPU placement panel |
| Advanced settings | `adv.*` engine fields + model serving fields | Same fields + GPU roles, serving policy, QSA / Engram, steering, memory switches |
| Web search / read-aloud | — | RustXNG 1.2.0; speech.cpp + Irodori; Ogg Opus when `ffmpeg` is on PATH |

## Documentation

- [Windows install and overwrite](docs/HAKUA_INSTALL.md)
- [Model list](docs/MODELS.md) · [AI reference](docs/AI_REFERENCE.md) · [Multi-GPU](docs/MULTI_GPU.md)
- [Terminal launch](docs/TERMINAL_LAUNCH.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Source install](docs/SOURCE_INSTALL.md)
- [Hakua release history](docs/HAKUA_RELEASE.md) · [Hakua Memory harness](terminal/serve/MEMORY_HARNESS.md) · [MIT license](LICENSE)

Keep local OpenAI or Anthropic servers on `127.0.0.1` unless you need network access. Model licenses are separate from this repository's MIT license.
