# Hakua / Strata 0.11.0

Hakua is a Windows-focused fork of [Strata](https://github.com/Niko1221/Strata). Use supported local models for chat, file analysis and agent tasks. The desktop app and Terminal share the model library, and you control when an agent reads your memory documents.

[Windows x64 installer](https://github.com/zapabob/Strata/releases/download/v0.11.0/Strata-0.11.0-windows-x64-setup.exe) · [Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.0) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

## What changed

This release follows Strata 0.2.25. It adds the Ling-3.2-Air model catalog and serving API, including options for image input, thinking and the optional MTP draft layer. Ling needs its own engine, model and, for image input, vision files. The desktop app uses the reported context limit of the running engine.

Hakua keeps direct loading of supported local GGUF files, chat-specific model selection, explicit GPU roles, and per-turn permission to read Agent memory. Qwen3.6 accepts more GGUFs with per-layer attention metadata. Inkling keeps adaptive placement and SSD expert storage. [Ergo](docs/ERGO_12GB_VRAM.md) remains an opt-in source build.

The desktop and Terminal include Hakua Memory 0.4.0. Existing profiles keep their memory stores. Reading notes and saving a generated summary each require their own permission for the current turn on supported backends.

BasinKV is available as an experimental option for compatible Qwen3.6-class local GGUFs on Windows CUDA SM120a. It keeps a bounded full-attention cache on the GPU and uses system RAM for longer history. [Install and select BasinKV](docs/BASINKV.md).

## Install or update on Windows

1. Finish active requests and quit Strata from the system tray.
2. Download the x64 setup and check its SHA-256 against the release's `SHA256SUMS.txt`.
3. Run the setup with your usual Windows account. Reopen Strata and check Settings → About. The installer updates the per-user app in place and uses the existing profile and model directories.
4. Use the separate engine component for your model and GPU if needed. The [installation guide](docs/HAKUA_INSTALL.md) covers offline setup and engine files. Obtain model weights separately from their publishers.

App and Terminal 0.11.0 · Control 0.8.0 · CUDA engine 0.10.0. The [release record](docs/HAKUA_RELEASE.md) describes the packages and what was tested. See the [Terminal guide](docs/TERMINAL.md) for command-line use.

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.
