# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakua / Strata is the Windows-focused fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). It runs local models for chat, coding and agent workflows. On compatible models, the native runtime can place mixture-of-experts weights across GPU memory, system RAM and SSD storage.

## Install on Windows

Download the per-user setup program from [Hakua Releases](https://github.com/zapabob/Strata/releases/latest). CUDA engines and model weights are separate downloads. Follow the [Windows guide](docs/HAKUA_INSTALL.md) to install the engine for your model. To use an Inkling 2 Mini SC117 pack, choose the matching SQ-10, SQ-15 or SQ-20 profile under **Models** and set a context length that fits your available memory.

## Inkling 2 Mini CHiPS

To use the CHiPS model through Inkling2-OS 1.5.2, add **Inkling2 CUDA Engine (local)** as a custom OpenAI Chat Completions connection at `http://127.0.0.1:18083/v1`. Select the CHiPS model and send a chat message. With the Inkling2 sign-in bridge registered, the first request loads the model from its existing location. [Setup for the idle bridge](docs/HAKUA_INSTALL.md#connect-to-inkling2-os)

To run the file directly in Strata, install its [Inkling CUDA companion](docs/HAKUA_INSTALL.md#inkling-2-mini-chips), then open **Models → Use local model files → Check files → Prepare and load**. The earlier 0.8.10 validation used the complete CHiPS SQv2 pack in desktop chat on an RTX 5060 Ti 16 GB. [CHiPS model files](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated) · [Verification record](_docs/2026-11-29_strata-v089-chips-gui_Codex.md)

## Reuse agent workflows

Open **Settings → Tools** and enable **Find skills on demand** to omit the full skill catalogue from agent requests. The agent can search and open one skill as needed. In **Skills**, enable learning from completed work and automatic application independently. A saved workflow is an editable `SKILL.md`. Automatic application uses skill names, trigger phrases and workspace scope. The **Skills** and **Helper assistants** switches are separate from file operations and `/goal`. See the [workflow guide](docs/WORKFLOW_SKILLS.md).

When the Harness stops responding, the desktop ends the turn and lets you send another message in the same chat. The DS4 launch and adapter paths remain available. See the [release record](docs/HAKUA_RELEASE.md) for verification scope and component compatibility. Hakua uses the [MIT licence](LICENSE). Models and bundled components have separate terms.
