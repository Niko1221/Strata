# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata is a Windows desktop app for running local language models. Use it to chat, work on code or give an agent access to tools you choose. Compatible mixture-of-experts models can place weights in GPU memory, system RAM and SSD storage. Hakua is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata).

## Respect & Gratitude to RustXNG

We extend our deepest respect and gratitude to **[RustXNG](https://github.com/RustXNG/RustXNG)** by **sahenjp** (and its GitLab mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). RustXNG's fast, privacy-respecting Rust metasearch engine with 40 engines, per-engine circuit breakers, cross-engine ranking, and local Content/MCP APIs makes local AI agent web search possible without external API keys or tracking. Hakua 0.8.15 bundles RustXNG **v0.40.1** (built from `sahenjp/rustxng-mirror`, commit `86d190c3`, SHA-256 verified with complete AGPL corresponding source) and enables it directly for Strata's AI agent.

## Install or update on Windows

Close Strata, including its tray icon, and run the Windows x64 installer under your usual Windows account. An update uses your existing model library, chats and settings. The offline bundle includes the installer and the standard and Inkling CUDA components. Download model weights separately. [Windows installer](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) · [Checksums and offline bundle](https://github.com/zapabob/Strata/releases/tag/v0.8.15) · [Installation guide](docs/HAKUA_INSTALL.md)

## Inkling-2-Mini v0.8.15: Cyber & Unbound v3.1, Loop Entropy Guard, Projective Orthogonalization & ShinkaEvolve

- **Catalog lineup**: Adds all four [sergiogmn Cyber GGUFs](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) (`Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0`) alongside the four [Abiray Unbound v3.1 GSQ-RCO GGUFs](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF), each pinned by commit, byte size and SHA-256.
- **Looped-Transformer Thinking-Loop Entropy Guard (`STRATA_INK_LOOP_GUARD`) & Projective Zero-Inner-Product Output Orthogonalization (`STRATA_INK_OUTPUT_ORTHO`)**: Opt-in C++20 candidate-space controller grounded in `zapabob/elastic-looped-transformer` (normalized entropy floor, top-2 margin, $\Delta^2 H$ curvature, 4-gram cycle detector, and exact $\langle v', u \rangle = 0$ projection). Configurable directly from **Settings → Serving** in the GUI (`off / auto / elt / strict` and `off / mean / prev / loop`). Defaults to `off` (byte-identical); `0.0%` prefill overhead, `1.3 µs/token` decode cost, `0.0 KL` on normal tokens.
- **SakanaAI ShinkaEvolve-inspired Pareto optimizer**: `tools/evolution/inkling_loop_evolve.py` emits holdout-certified stabilization + throughput presets (`_docs/2026-12-02_inkling-loop-evolve-receipt.json`).
- **Multi-GPU & historical 0.8.13 measurements**: Retains `--gpu-roles` (0.8.14) and CUDA 13.5 batched split-GPU transfers (0.8.13: RTX 5060 Ti + RTX 3080 median 1-row transfer `521 → 128 µs`; Pagoda 8,171-token midpoint `321.79 / 31.01 tokens/s` dual-GPU, `506.90 / 47.13 tokens/s` single 5060 Ti). Those GPU measurements were not repeated for 0.8.15. [Measurement conditions](docs/HAKUA_RELEASE.md#0815-windows-candidate)

## Reuse an agent workflow

Enable **Settings → Tools → Find skills on demand** to let the agent look up a saved procedure as needed. In **Skills**, you can enable learning from completed work and automatic application separately. Saved procedures are editable `SKILL.md` files. [Workflow guide](docs/WORKFLOW_SKILLS.md)

Hakua uses the [MIT licence](LICENSE). RustXNG is licensed under AGPL-3.0-or-later (corresponding source bundled). Model weights and other components carry their own licences. See the [release record](docs/HAKUA_RELEASE.md) for hardware measurements and component versions.
