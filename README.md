<p align="center">
  <img src="docs/media/hakua-v0100-release-cute.jpg" alt="Hakua / Strata v0.10.0 — SOUL.md & MEMORY.md Profile Document Editor, Scoped Agent Recall, Strata 0.2.24 + CUDA, RustXNG v0.40.1" width="900">
</p>

<h1 align="center">Hakua / Strata 0.10.0</h1>

<p align="center">
  <b>Local AI for Windows — private memory documents, scoped workspace recall, CUDA engines, and local web search in one desktop app.</b>
</p>

<p align="center">
  <a href="https://github.com/zapabob/Strata/releases/tag/v0.10.0"><img src="https://img.shields.io/badge/release-v0.10.0-a78bfa?style=flat-square" alt="Release v0.10.0"></a>
  <a href="https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Windows_x64-setup.exe-0ab887?style=flat-square" alt="Download Windows x64 installer"></a>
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

**Hakua / Strata** is a Windows-focused fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). Run supported local language models in a desktop app for chat, local file analysis, and tool-using agents — with your persona, memory, skills, and web search all kept under your control. Prefer the shell? See the [Terminal guide](docs/TERMINAL.md).

## What's New in 0.10.0

| Feature | Highlights |
| --- | --- |
| **`SOUL.md` & `MEMORY.md` Editor** | Manage private persona (`SOUL.md`) and reference notes (`MEMORY.md`) in **Settings → Context and memory → Memory documents**. Drag and drop either file, review the draft, and save to Strata's private profile copy (UTF-8, up to 64 KiB each; up to 4,000 characters each provided to local chats and local native-agent requests). |
| **Scoped Agent Memory Recall** | Read workspace notes from **Agent memory** directly inside Hakua's in-app memory chat. Enable Agent memory in **Settings → Tools**, pick a registered workspace, and opt in per turn. Hakua summary saving remains a separate toggle, and the two stores keep independent records. |
| **Strata 0.2.24 + CUDA 0.9.0** | Carries forward [Strata 0.2.24](https://github.com/Niko1221/Strata/releases/tag/v0.2.24) (workspace search, local SQLite memory, visual browser with separate toggles, archived chats retained by default with optional 7-day auto-delete), plus the CUDA 0.9.0 Hy4-Flash GGUF path and updated Inkling2 KV selection/growth. |
| **Control 0.7.1 & RustXNG 0.40.1** | Backward-compatible Control 0.7.1 update for the private-memory request path, bundled with SHA-256 verified **RustXNG v0.40.1** local web search. |

## Install or Overwrite-Update (Windows x64)

1. Finish any active generation requests and **quit Strata from the system tray**.
2. Run the per-user installer with your usual Windows account — your model library, profiles, settings, and chat history stay in place.
3. Verify downloads against `SHA256SUMS.txt`. This unsigned release uses manual app updates via GitHub Releases; model weights are downloaded separately.

- **[Windows x64 Installer (`Strata-0.10.0-windows-x64-setup.exe`)](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe)**
- **[Offline Bundle (`Strata-0.10.0-windows-x64.tar.7z`) & SHA-256 Checksums](https://github.com/zapabob/Strata/releases/tag/v0.10.0)** *(includes the setup installer and native CUDA 0.9.0 components)*
- **[Windows Installation Guide](docs/HAKUA_INSTALL.md)** · **[Model Catalogue](docs/MODELS.md)** · **[Release Verification Record](docs/HAKUA_RELEASE.md)**

## Key Hakua Features

### Memory Documents (`SOUL.md` & `MEMORY.md`)

Open **Settings → Context and memory → Memory documents** to create, edit, review, or delete `SOUL.md` (persona) and `MEMORY.md` (reference notes). Drag-and-drop is case-insensitive and edits only Strata's private profile copy (up to 64 KiB UTF-8 per file; up to 4,000 characters from each injected into local chats and local native-agent requests).

### Scoped Agent Memory in Hakua Chat

Turn on **Agent memory** in **Settings → Tools**. Inside Hakua's memory chat, select a registered workspace and opt in to allow a read for that turn so Hakua can reference matching workspace notes. Choose separately whether Hakua saves a turn summary; each store manages its own records and deletions.

### Models, Engines & Workflow Skills

- **Models & Hardware**: Choose a native model, import a compatible local `.strata` or `.gguf` file, or connect an **Inkling2-OS** endpoint from the **Models** screen. Retains dedicated model profiles, GPU-role selection, per-model context settings, and the opt-in Inkling loop guard.
- **Skills & Learning**: In **Skills**, import or edit `SKILL.md` procedures, enable workflow learning from completed tasks, or let the agent discover saved skills on demand. [Workflow guide](docs/WORKFLOW_SKILLS.md)

### Tribute & Attribution to RustXNG

Web search can run locally via the bundled **RustXNG v0.40.1** meta-search service (built from GitLab and SHA-256 verified, sending queries only to the providers you enable). Heartfelt credit and thanks to **sahenjp** and the RustXNG contributors. The release package includes the corresponding AGPL-3.0-or-later source archive.

- [RustXNG Project](https://github.com/RustXNG/RustXNG) · [RustXNG Source Mirror](https://gitlab.com/sahenjp/rustxng-mirror) · [Strata MIT License](LICENSE)

---

<sub>Component versions: Desktop & Terminal `0.10.0` · Control `0.7.1` · CUDA Engine `0.9.0` · RustXNG `0.40.1`. Strata is MIT-licensed; model weights and third-party components carry their own licenses. See [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md) for verification scope and limits.</sub>
