# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Run supported language models locally on Windows. Use the desktop app for chat, attach local files, or give an agent access to a workspace and the tools you select. For setup from a shell, use the [Terminal guide](docs/TERMINAL.md).

## Install or update

Finish active requests, quit Strata from the tray and run the per-user Windows x64 installer. This unsigned release uses manual app updates. The offline bundle includes the native CUDA components. Download model weights separately. [Windows installer](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [Offline bundle and SHA-256 checksums](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Installation guide](docs/HAKUA_INSTALL.md)

## Changes in 0.10.0

Manage `SOUL.md` and `MEMORY.md` from Settings → Context and memory. Drop either file into the editor, review the draft, then save it to Strata's private profile copy. You can create, edit and delete either document. The files are UTF-8 and limited to 64 KiB each. Local chats and local native-agent requests receive up to 4,000 characters from each file.

Agent memory can now be read from Hakua's in-app memory chat. Enable it in Settings → Tools, choose a workspace and opt in for each turn. Hakua memory summaries have a separate save choice, and the two stores keep their own records.

This build carries forward [Strata 0.2.24](https://github.com/Niko1221/Strata/releases/tag/v0.2.24), including workspace search, local SQLite memory and visual browser support. Archived chats remain available by default. Settings → Tools offers seven-day retention as an option.

The CUDA engine adds the Hy4-Flash GGUF path and updated Inkling KV selection and growth. Model availability depends on the component, format and hardware. Consult the [model catalogue](docs/MODELS.md) and [release verification](docs/HAKUA_RELEASE.md) before choosing a configuration.

## Hakua features

### Memory documents

Drop `SOUL.md` (persona) and `MEMORY.md` (reference notes) into Settings → Context and memory → Memory documents. Review each draft and save it. Names are case-insensitive. Create, edit and delete operate on the Strata profile copy. The editor stores up to 64 KiB of UTF-8 per file. Local chats and agent requests to a local native model use up to 4,000 characters from each.

### Agent memory in Hakua chat

Enable Agent memory in Settings → Tools. In the Hakua memory chat, choose a registered workspace and allow a read for that turn. Hakua may use matching workspace notes to answer. Choose separately whether Hakua saves a summary. Each store manages its own records and deletions.

### Models and tools

Use the Models screen to select a native model, import a compatible local file or connect an Inkling2-OS endpoint. Hakua retains dedicated model profiles, GPU-role selection, the optional Inkling loop guard and per-model settings. In Skills, import or edit a procedure, enable learning, or let the agent find saved skills on demand. [Workflow guide](docs/WORKFLOW_SKILLS.md)

Web search can use the bundled RustXNG 0.40.1 service. It runs locally and sends queries to enabled providers. Credit goes to sahenjp and the RustXNG contributors. The package includes the corresponding AGPL source. Strata uses the MIT licence. Model weights and third-party components have their own terms. [RustXNG project](https://github.com/RustXNG/RustXNG) · [RustXNG source mirror](https://gitlab.com/sahenjp/rustxng-mirror) · [Strata licence](LICENSE)
