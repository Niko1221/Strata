# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakua / Strata is a Windows desktop app for running local language models. Use it to chat, work on code or give an agent access to tools you choose. Compatible mixture-of-experts models can place weights in GPU memory, system RAM and SSD storage. Hakua is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata).

## Install or update on Windows

Close Strata, including its tray icon, and run the Windows x64 installer under your usual Windows account. An update uses your existing model library, chats and settings. The offline bundle includes the installer and the standard and Inkling CUDA components. Download model weights separately. [Windows installer](https://github.com/zapabob/Strata/releases/download/v0.8.14/Strata-0.8.14-windows-x64-setup.exe) · [Checksums and offline bundle](https://github.com/zapabob/Strata/releases/tag/v0.8.14) · [Installation guide](docs/HAKUA_INSTALL.md)

## CUDA acceleration for Inkling

0.8.14 adds the Abiray Unbound v3.1 GGUFs to the Inkling model list and lets a foreground Inkling launch reserve a game card or split the model across up to four NVIDIA cards with `--gpu-roles`. The 0.8.13 engine grouped transfers between split GPUs when they pass through system memory. In an isolated transfer test on an RTX 5060 Ti and RTX 3080, CUDA 13.5 cut the median one-row transfer from 521 to 128 microseconds. With the fqoir Inkling GGUF, adaptive transfer selection logged `Evolved GPU 0/1 transfer` and produced the same output hash as the un-evolved run on an 8,171-token Pagoda input. With K/V reserved in VRAM, the two-GPU run recovered the exact midpoint code at 321.79 input and 31.01 output tokens/s; one RTX 5060 Ti reached 506.90 and 47.13 tokens/s. Automatic placement kept both cards, and CUDA Graph decode captured on a different K/V configuration. HTML was incomplete at the 8,192-token output limit. These measurements were made on the 0.8.13 build and were not repeated for 0.8.14. [Measurement conditions](docs/HAKUA_RELEASE.md#0813-windows-candidate)

## Choose a model and context

For a catalogue model such as **Qwen3.8-Flash-Next → Swift IQ2_XS**, open **Models**, choose a context length and review the download size before continuing. Version 0.8.12 fixes the shared installer error `name 'ready_dir' is not defined` when the model files have yet to be downloaded. For Inkling SC117, select the SQ-10, SQ-15 or SQ-20 profile that matches your weights.

For **Inkling 2 Mini CHiPS**, install the Inkling CUDA component, open **Models → Use local model files**, select your complete `.strata` file, then choose **Check files → Prepare and load**. To change its context later, select the same custom model and load it again. Strata reuses the original file or folder. The Inkling selector offers up to **1M (1,048,576 tokens)**. Whether a request fits depends on the runtime, available memory and input length. [CHiPS setup](docs/HAKUA_INSTALL.md#inkling-2-mini-chips) · [Model files](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated) · [Release verification](docs/HAKUA_RELEASE.md)

For **fqoir’s GSQ-RCO-IQ3_S OpenUncensored**, download the 11.43 GB GGUF and launch it with `start-inkling-gguf.ps1`. In Strata, open **Settings → Models**, add a custom OpenAI Chat Completions connection at `http://127.0.0.1:18512/v1`, then choose the model in your chat. The launcher uses llama.cpp on your own GPU. [GGUF and image projector](https://huggingface.co/fqoir/Inkling-2-Mini-GSQ-RCO-IQ3_S-OpenUncensored-GGUF) · [Launch command and GPU selection](docs/HAKUA_INSTALL.md#inkling-gsq-rco-iq3_s-gguf)

For **Abiray's Unbound v3.1 GSQ-RCO GGUFs**, choose `Unbound-v3.1-IQ3_S`, `IQ3_XXS`, `Q2_K_XL` or `IQ2_S` in the Inkling model list. These four files keep ISTA-DASLab's GSQ-RCO experts and add the Unbound v3.1 attention matrices. Strata pins the exact bytes to one publisher commit. Generation quality on the native path is not measured yet; use the local llama.cpp connection if answers look wrong. [Model sizes and limits](docs/MODELS.md#inkling-2-mini) · [Foreground card roles](docs/MULTI_GPU.md)

At a 32K context setting, an RTX 5060 Ti 16 GB generated **44.06 tokens/s**. Adding an RTX 3080 10 GB gave **8.92 tokens/s** with the release launcher. Both configurations counted from 1 to 50 correctly in all three timed runs and identified both test images. On this PC, use the 5060 Ti alone for short chats. [Hardware and long-input results](docs/HAKUA_RELEASE.md)

With **1M** selected on the two GPUs, the fqoir model copied a code from the middle of **690, 2,612 and 10,291 input tokens**. Reading the longest prompt took 28 minutes 4 seconds. A full million-token prompt is still untested. [Input lengths and timings](docs/HAKUA_RELEASE.md)

If Inkling2-OS 1.5.2 manages your model, add a custom OpenAI Chat Completions connection named **Inkling2 CUDA Engine (local)** at `http://127.0.0.1:18083/v1` and choose the model it advertises. The first chat request starts the model on an idle bridge. [Connect to Inkling2-OS](docs/HAKUA_INSTALL.md#connect-to-inkling2-os)

## Reuse an agent workflow

Enable **Settings → Tools → Find skills on demand** to let the agent look up a saved procedure as needed. In **Skills**, you can enable learning from completed work and automatic application separately. Saved procedures are editable `SKILL.md` files. Helper assistants, file operations and `/goal` have their own settings. If the Harness ends a stalled turn, you can send another message in the same chat. [Workflow guide](docs/WORKFLOW_SKILLS.md)

Hakua uses the [MIT licence](LICENSE). Model weights and bundled components have their own terms. See the [release record](docs/HAKUA_RELEASE.md) for hardware measurements, DS4 support and component versions.
