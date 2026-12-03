<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.2" width="900">
</p>

# Hakua / Strata 0.10.2

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **Español** · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Novedades en 0.10.2:** Gestiona `SOUL.md` y `MEMORY.md` desde **Configuración → Contexto y memoria → Documentos de memoria** (arrastrar y soltar, revisar borrador, hasta 64 KiB UTF-8 por archivo y hasta 4.000 caracteres por archivo en chats y agentes locales), y permite por turno la lectura de notas de un espacio de trabajo desde la memoria del agente en el chat de Hakua.

Esta versión mantiene Strata 0.2.24 (búsqueda en el espacio de trabajo, memoria local SQLite, navegador visual y chats archivados conservados por defecto) junto con el motor CUDA 0.9.0 (Hy4-Flash GGUF y caché KV de Inkling).

Hakua / Strata es la bifurcación para Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) para ejecutar modelos locales en chat, programación y agentes, distribuyendo expertos MoE entre VRAM, RAM y SSD.


## What's New in 0.10.2

| Area | Verified content / limit |
| --- | --- |
| **CUDA engine archive (`0.10.2`)** | Rebuilt `strata.exe` with `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, verified under an isolated `PATH=C:\Windows\System32`. The archive is named `0.10.2`; the app-side engine source version remains `0.9.0`. |
| **Q38 Dense (`qwen35`)** | Multi-architecture support for RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`); native PrismML `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`); opt-in `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, fused `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA) with an RH-inspired evolution heuristic calibrated empirically on both GPUs. The default path stays byte-identical. |
| **Inkling MoE storage integrity** | `InkColdStore` rejects truncated reads and propagates I/O errors through `ink_hybrid.cuh`; the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`. |
| **Measured vs pending** | Standalone CUDA 13.5 kernel microbenchmarks only (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`), not end-to-end generation: RTX 3080 `PQ2_0 __dp4a` 1.29x, `PTQ1_0` 1.04x, GQA Split-K 22.75x, layer proxy 4.00x; RTX 5060 Ti `Add+RMS+Q8_1` 2.08x, `PTQ1_0` 1.03x, GQA Split-K+`exp2f` 17.28x, layer proxy 3.25x. Host argument passing 2/2 and `InkColdStore` integrity 0 failures. Full generation on `Offrail-27B-12G.gguf` and final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## Respeto y gratitud hacia RustXNG

Expresamos nuestro más profundo respeto y agradecimiento a **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (y a su espejo en GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Su rápido motor de metabúsqueda en Rust con 40 motores, disyuntores por motor, clasificación cruzada y APIs locales Content/MCP permite que los agentes de IA locales busquen en la web sin claves API externas ni rastreo. Hakua 0.10.2 incluye **RustXNG v0.40.1** (compilado desde GitLab, verificado por SHA-256, con código fuente AGPL incluido).

## Primeros pasos (v0.10.2)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.2) · [Windows](docs/HAKUA_INSTALL.md)

## Flujos de trabajo y licencias

Activa las habilidades `SKILL.md` en **Configuración → Herramientas** ([Guía](docs/WORKFLOW_SKILLS.md)). Consulta el [registro de versiones](docs/HAKUA_RELEASE.md). Hakua usa [licencia MIT](LICENSE) y RustXNG usa AGPL-3.0-or-later.
