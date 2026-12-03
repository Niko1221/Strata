<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.2 — Qwen3.8FN Looped CUDA, RH + ShinkaEvolve (1.23x-1.31x), 1-Click GUI Adapter Download, Memory Documents & RustXNG v0.40.1" width="900">
</p>

<h1 align="center">Hakua / Strata 0.10.2</h1>

<p align="center">
  <b>Local AI for Windows — Looped Qwen3.8-Flash-Next CUDA with RH-ShinkaEvolve optimization, 1-click GUI adapter download, private memory documents, and local RustXNG search.</b>
</p>

<p align="center">
  <a href="https://github.com/zapabob/Strata/releases/tag/v0.10.2"><img src="https://img.shields.io/badge/release-v0.10.2-a78bfa?style=flat-square" alt="Release v0.10.2"></a>
  <a href="https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Windows_x64-setup.exe-0ab887?style=flat-square" alt="Download Windows x64 installer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-60a5fa?style=flat-square" alt="MIT License"></a>
  <a href="https://github.com/RustXNG/RustXNG"><img src="https://img.shields.io/badge/RustXNG-v0.40.1-f97316?style=flat-square" alt="RustXNG v0.40.1"></a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.pl.md">Polski</a>
</p>

---

**Hakua / Strata** is a Windows-focused fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). Run supported local language models in a desktop app for chat, local file analysis, and tool-using agents — with your persona, memory, skills, recurrent adapters, and web search all kept under your control. Prefer the shell? See the [Terminal guide](docs/TERMINAL.md).

## What's New in 0.10.2

| Area | Verified content / limit |
| --- | --- |
| **CUDA engine archive (`0.10.2`)** | Rebuilt `strata.exe` with `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, verified under an isolated `PATH=C:\Windows\System32`. The archive is named `0.10.2`; the app-side engine source version remains `0.9.0`. |
| **Q38 Dense (`qwen35`)** | Multi-architecture support for RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`); native PrismML `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`); opt-in `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, fused `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA) with an RH-inspired evolution heuristic calibrated empirically on both GPUs. The default path stays byte-identical. |
| **Inkling MoE storage integrity** | `InkColdStore` rejects truncated reads and propagates I/O errors through `ink_hybrid.cuh`; the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`. |
| **Measured vs pending** | Standalone CUDA 13.5 kernel microbenchmarks only (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`), not end-to-end generation: RTX 3080 `PQ2_0 __dp4a` 1.29x, `PTQ1_0` 1.04x, GQA Split-K 22.75x, layer proxy 4.00x; RTX 5060 Ti `Add+RMS+Q8_1` 2.08x, `PTQ1_0` 1.03x, GQA Split-K+`exp2f` 17.28x, layer proxy 3.25x. Host argument passing 2/2 and `InkColdStore` integrity 0 failures. Full generation on `Offrail-27B-12G.gguf` and final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## Install or Overwrite-Update (Windows x64)

1. Finish any active generation requests and **quit Strata from the system tray**.
2. Run the per-user installer with your usual Windows account — your model library, profiles, settings, and chat history stay in place.
3. Verify downloads against `SHA256SUMS.txt`. This unsigned release uses manual app updates via GitHub Releases; model weights are downloaded separately.

- **[Windows x64 Installer (`Strata-0.10.2-windows-x64-setup.exe`)](https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe)**
- **[Offline Bundle (`Strata-0.10.2-windows-x64.tar.7z`) & SHA-256 Checksums](https://github.com/zapabob/Strata/releases/tag/v0.10.2)** *(includes the setup installer and native CUDA 0.9.0 components)*
- **[Windows Installation Guide](docs/HAKUA_INSTALL.md)** · **[Looped CUDA Guide](docs/QWEN38_FN_LOOPED_CUDA.md)** · **[Model Catalogue](docs/MODELS.md)** · **[Release Verification Record](docs/HAKUA_RELEASE.md)**

## Key Hakua Features

### Looped Qwen3.8-Flash-Next in the GUI

Open **Models**, pick a `Qwen3.8-Flash-Next` model, expand **Native engine settings**, and click **Download adapter (268 MB)**. Once SHA-256 verified, set **Looped Qwen3.8-Flash-Next passes** to `2 passes (64L · recommended)` (or `3..8`) and reload the model.

### Memory Documents & Scoped Agent Recall

- **Memory documents**: Drop `SOUL.md` (persona) and `MEMORY.md` (reference notes) into **Settings → Context and memory → Memory documents** (UTF-8 up to 64 KiB each; up to 4,000 characters each injected into local chats and local native-agent requests).
- **Scoped Agent memory**: Turn on **Agent memory** in **Settings → Tools**, choose a registered workspace in Hakua's memory chat, and opt in per turn. Hakua summary saving remains independent.

### Tribute & Attribution to RustXNG & Community

- **RustXNG v0.40.1**: Local private meta-search by **sahenjp** and the RustXNG contributors (AGPL-3.0-or-later corresponding source included). [RustXNG](https://github.com/RustXNG/RustXNG) · [GitLab mirror](https://gitlab.com/sahenjp/rustxng-mirror)
- **Looped Qwen3.8-Flash-Next**: Credit to **Tamanekokko** ([`Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing)), **alesha-pro** ([`Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)), and **Niko1221** ([`Strata`](https://github.com/Niko1221/Strata)).

---

<sub>Component versions: Desktop & Terminal `0.10.2` · Control `0.7.2` · CUDA Engine `0.9.0` · RustXNG `0.40.1`. Strata is MIT-licensed; model weights and third-party components carry their own licenses. See [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md) for verification scope and limits.</sub>
