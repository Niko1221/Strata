# Hakua / Strata 0.11.1

Hakua is a Windows-focused fork of [Strata](https://github.com/Niko1221/Strata). Use supported local models for chat, file analysis and agent tasks. The desktop app and Terminal share the model library, and you control when an agent reads your memory documents.

[Windows x64 installer](https://github.com/zapabob/Strata/releases/download/v0.11.1/Strata-0.11.1-windows-x64-setup.exe) — [Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.1) — [日本語](README.ja.md) — [中文](README.zh-CN.md) — [Deutsch](README.de.md) — [Francais](README.fr.md) — [Espanol](README.es.md) — [Portugues](README.pt-BR.md) — [Polski](README.pl.md)

## What changed

This release makes **Qwen4-35B-A3B (Uncensored)** runnable. It is a `qwen4exp` model whose geometry is not Flash-Next's, so Strata runs it on its own `q4_lite` engine shape instead of overloading the shipped Flash-Next engine.

| Area | What is in place |
| --- | --- |
| **Qwen4-35B-A3B (Uncensored) runnable** | The `qwen4exp` reader splits the file's 41 blocks into a 40-layer trunk plus its in-file MTP block — the exact reason the geometry guard refused it before. Seven quants (Q3_K_M, Q4_K_M, IQ4_XS, Q5_K_M, Q6_K, Q8_0, BF16) are listed in `strata launch --plan` and in the app's Models page. Text only: this repository has no vision projector. |
| **CUDA engine rebuilt** | The engine is compiled for the RTX 3080 (`sm_86`) with CUDA 13.5, one architecture at a time. A Blackwell (`sm_120`) build is still blocked by reproducible `ptxas`/`cl.exe` access violations on the three heaviest kernel files, so the RTX 5060 Ti path is not covered here. |
| **Engine component swapped in place** | The freshly built `strata.exe` replaces the binary in the installed engine component folders; the existing 0.11.0 app, Control and profiles are untouched. |

**Not done yet:** a full chat turn on the model. The repository carries no signed `strata-q4-lite` component and no SHA-256 pins are measured, so neither has been claimed. End-to-end generation remains unqualified (`releaseQualified=false`). See [docs/QWEN4_35B.md](docs/QWEN4_35B.md).

Hakua keeps direct loading of supported local GGUF files, chat-specific model selection, explicit GPU roles, and per-turn permission to read Agent memory. Qwen3.6 accepts more GGUFs with per-layer attention metadata. Inkling keeps adaptive placement and SSD expert storage. [Ergo](docs/ERGO_12GB_VRAM.md) remains an opt-in source build.

The desktop and Terminal include Hakua Memory 0.4.0. Existing profiles keep their memory stores. Reading notes and saving a generated summary each require their own permission for the current turn on supported backends.

BasinKV is available as an experimental option for compatible Qwen3.6-class local GGUFs on Windows CUDA SM120a. It keeps a bounded full-attention cache on the GPU and uses system RAM for longer history. [Install and select BasinKV](docs/BASINKV.md).

LuiKui (Ling-3.2-Air) model support and the Ling-3.2-Air model catalog and serving API from 0.11.0 remain: image input, thinking and the optional MTP draft layer, each needing its own Ling engine, model and, for image input, vision files.

## Install or update on Windows

1. Finish active requests and quit Strata from the system tray.
2. Download the x64 setup and check its SHA-256 against the release's `SHA256SUMS.txt`.
3. Run the setup with your usual Windows account. Reopen Strata and check Settings → About. The installer updates the per-user app in place and uses the existing profile and model directories.
4. Use the separate engine component for your model and GPU if needed. The [installation guide](docs/HAKUA_INSTALL.md) covers offline setup and engine files. Obtain model weights separately from their publishers.

App and Terminal 0.11.1 — Control 0.8.0 — CUDA engine 0.10.0. The [release record](docs/HAKUA_RELEASE.md) describes the packages and what was tested. See the [Terminal guide](docs/TERMINAL.md) for command-line use.

## Trying Qwen4-35B-A3B (Uncensored) on the command line

A shape other than Flash-Next runs on its own engine component, which the update feed carries. From a source checkout you can build one yourself with `-DSTRATA_GEOMETRY=q4_lite`; the commands are in [QWEN4_35B.md](docs/QWEN4_35B.md).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

The `block_count` in these GGUFs is 41: 40 trunk layers plus one in-file MTP block. The reader subtracts the draft block and the kernels run the trunk, so drafting is off.

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.