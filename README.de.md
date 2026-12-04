<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · **Deutsch** · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Neu in 0.10.4:** 0.10.4 ist ein erneuter Schnitt der geprüften 0.10.3-Inhalte (keine Produktcode-Änderung). Der App-Host leitet `PTQ1_0`-Dense-Modelle (z. B. `Offrail-27B-12G.gguf`) direkt über den nativen Q38-Pfad statt über PrismML, und Control akzeptiert `PTQ1_0` in den Dense-CODECS. Die lokale Überinstallation `0.10.2 → 0.10.4` wurde vollständig verifiziert (Hash-Prüfung der Komponente, bestandene Selbstprüfung, erhaltene Profile). Beenden Sie Strata vor dem Update über das Tray-Symbol.

Diese Version führt zudem Strata 0.2.24 (Arbeitsbereichssuche, lokaler SQLite-Speicher, visueller Browser, standardmäßig erhaltene archivierte Chats) sowie den CUDA-0.9.0-Pfad mit Hy4-Flash-GGUF und Inkling-KV-Cache fort.

Hakua / Strata ist der auf Windows ausgerichtete Fork von [Niko1221/Strata](https://github.com/Niko1221/Strata) für lokale Sprachmodelle, Programmieraufgaben und Agentenabläufe. Bei kompatiblen MoE-Modellen verteilt die native Engine Expertengewichte auf VRAM, RAM und SSD.


## What's New in 0.10.4

| Area | Verified content / limit |
| --- | --- |
| **Verified overwrite install (re-cut)** | The installer and offline bundle are rebuilt from the same verified source as 0.10.3 (no product code change); the local overwrite install `0.10.2 → 0.10.4` completed with installer exit 0, `strata-desktop.exe` and the registry at `0.10.4`, the `0.10.4-windows-x86_64-cuda-cuda13` engine component staged and hash-verified, profile settings preserved and the self-test passed. Quit Strata from the tray before updating — the 0.10.3 attempt was blocked because the app was still running. |
| **PTQ1_0 native dense routing** | The app host routes `PTQ1_0` dense models (e.g. `Offrail-27B-12G.gguf`) through the native Q38 dense path instead of PrismML, and Control accepts `PTQ1_0` in dense CODECS. Verified by host typecheck, focused host tests and the release-integrity gate. |
| **CUDA engine archive (`0.10.4`)** | The engine source is unchanged since 0.10.2; the `0.10.4` archive re-packages the verified engine binary with a `0.10.4` component manifest. `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`, `PTQ1_0` (`type=143`) decoding and the opt-in `STRATA_Q38_RH_OPT=1` kernel path remain; the app-side engine source version stays `0.9.0`. |
| **Measured vs pending** | This re-cut re-ran the host typecheck, the focused host tests and the release-integrity gate; the 0.10.2 kernel microbenchmarks (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) were not re-run. End-to-end generation on `Offrail-27B-12G.gguf` remains unqualified. Final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | Looped `Qwen3.8-Flash-Next` CUDA, multi-architecture Q38 Dense (`SM 8.6` / `SM 12.0`), `InkColdStore` storage integrity, `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## Respekt und Dank an RustXNG

Unser besonderer Respekt und Dank gilt **[RustXNG](https://github.com/RustXNG/RustXNG)** von **sahenjp** (sowie dem GitLab-Mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Mit 40 Suchmaschinen, Circuit-Breakern pro Engine, Cross-Engine-Ranking und lokalen Content-/MCP-APIs ermöglicht RustXNG datenschutzfreundliche Websuche für lokale KI-Agenten ohne externe API-Schlüssel. Hakua 0.10.4 bündelt **RustXNG v0.40.1** (aus dem GitLab-Mirror gebaut, SHA-256-geprüft, inklusive AGPL-Quellcode).

## Einstieg (v0.10.4)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## Arbeitsabläufe & Lizenz

Unter **Einstellungen → Werkzeuge** lassen sich `SKILL.md`-Arbeitsabläufe bedarfsgesteuert nutzen ([Anleitung](docs/WORKFLOW_SKILLS.md)). Einzelheiten zu Prüfungen und Grenzen stehen im [Veröffentlichungsprotokoll](docs/HAKUA_RELEASE.md). Hakua steht unter der [MIT-Lizenz](LICENSE), RustXNG unter AGPL-3.0-or-later.
