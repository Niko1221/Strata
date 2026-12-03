<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.2" width="900">
</p>

# Hakua / Strata 0.10.2

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · **Deutsch** · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Neu in 0.10.2:** Verwalten Sie `SOUL.md` und `MEMORY.md` direkt unter **Einstellungen → Kontext und Speicher → Speicherdokumente** (Drag-and-Drop, Entwurf prüfen, bis 64 KiB UTF-8 je Datei, bis 4.000 Zeichen für lokale Chats und native Agenten) und aktivieren Sie pro Zug einen arbeitsbereichsbezogenen Abruf aus dem Agent-Speicher direkt im Hakua-Speicherchat.

Diese Version führt zudem Strata 0.2.24 (Arbeitsbereichssuche, lokaler SQLite-Speicher, visueller Browser, standardmäßig erhaltene archivierte Chats) sowie den CUDA-0.9.0-Pfad mit Hy4-Flash-GGUF und Inkling-KV-Cache fort.

Hakua / Strata ist der auf Windows ausgerichtete Fork von [Niko1221/Strata](https://github.com/Niko1221/Strata) für lokale Sprachmodelle, Programmieraufgaben und Agentenabläufe. Bei kompatiblen MoE-Modellen verteilt die native Engine Expertengewichte auf VRAM, RAM und SSD.


## What's New in 0.10.2

| Area | Verified content / limit |
| --- | --- |
| **CUDA engine archive (`0.10.2`)** | Rebuilt `strata.exe` with `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, verified under an isolated `PATH=C:\Windows\System32`. The archive is named `0.10.2`; the app-side engine source version remains `0.9.0`. |
| **Q38 Dense (`qwen35`)** | Multi-architecture support for RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`); native PrismML `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`); opt-in `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, fused `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA) with an RH-inspired evolution heuristic calibrated empirically on both GPUs. The default path stays byte-identical. |
| **Inkling MoE storage integrity** | `InkColdStore` rejects truncated reads and propagates I/O errors through `ink_hybrid.cuh`; the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`. |
| **Measured vs pending** | Standalone CUDA 13.5 kernel microbenchmarks only (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`), not end-to-end generation: RTX 3080 `PQ2_0 __dp4a` 1.29x, `PTQ1_0` 1.04x, GQA Split-K 22.75x, layer proxy 4.00x; RTX 5060 Ti `Add+RMS+Q8_1` 2.08x, `PTQ1_0` 1.03x, GQA Split-K+`exp2f` 17.28x, layer proxy 3.25x. Host argument passing 2/2 and `InkColdStore` integrity 0 failures. Full generation on `Offrail-27B-12G.gguf` and final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## Respekt und Dank an RustXNG

Unser besonderer Respekt und Dank gilt **[RustXNG](https://github.com/RustXNG/RustXNG)** von **sahenjp** (sowie dem GitLab-Mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Mit 40 Suchmaschinen, Circuit-Breakern pro Engine, Cross-Engine-Ranking und lokalen Content-/MCP-APIs ermöglicht RustXNG datenschutzfreundliche Websuche für lokale KI-Agenten ohne externe API-Schlüssel. Hakua 0.10.2 bündelt **RustXNG v0.40.1** (aus dem GitLab-Mirror gebaut, SHA-256-geprüft, inklusive AGPL-Quellcode).

## Einstieg (v0.10.2)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.2) · [Windows](docs/HAKUA_INSTALL.md)

## Arbeitsabläufe & Lizenz

Unter **Einstellungen → Werkzeuge** lassen sich `SKILL.md`-Arbeitsabläufe bedarfsgesteuert nutzen ([Anleitung](docs/WORKFLOW_SKILLS.md)). Einzelheiten zu Prüfungen und Grenzen stehen im [Veröffentlichungsprotokoll](docs/HAKUA_RELEASE.md). Hakua steht unter der [MIT-Lizenz](LICENSE), RustXNG unter AGPL-3.0-or-later.
