<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **Español** · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Novedades en 0.10.4:** 0.10.4 reempaqueta el contenido verificado de 0.10.3 (sin cambios de código de producto). El host enruta los modelos densos `PTQ1_0` (p. ej. `Offrail-27B-12G.gguf`) por la vía nativa Q38 en lugar de PrismML, y Control acepta `PTQ1_0` en los CODECS densos. La sobreinstalación local `0.10.2 → 0.10.4` quedó verificada de extremo a extremo (hashes del componente, autoprueba superada, perfiles conservados). Salga de Strata desde la bandeja antes de actualizar.

Esta versión mantiene Strata 0.2.24 (búsqueda en el espacio de trabajo, memoria local SQLite, navegador visual y chats archivados conservados por defecto) junto con el motor CUDA 0.9.0 (Hy4-Flash GGUF y caché KV de Inkling).

Hakua / Strata es la bifurcación para Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) para ejecutar modelos locales en chat, programación y agentes, distribuyendo expertos MoE entre VRAM, RAM y SSD.


## What's New in 0.10.4

| Area | Verified content / limit |
| --- | --- |
| **Verified overwrite install (re-cut)** | The installer and offline bundle are rebuilt from the same verified source as 0.10.3 (no product code change); the local overwrite install `0.10.2 → 0.10.4` completed with installer exit 0, `strata-desktop.exe` and the registry at `0.10.4`, the `0.10.4-windows-x86_64-cuda-cuda13` engine component staged and hash-verified, profile settings preserved and the self-test passed. Quit Strata from the tray before updating — the 0.10.3 attempt was blocked because the app was still running. |
| **PTQ1_0 native dense routing** | The app host routes `PTQ1_0` dense models (e.g. `Offrail-27B-12G.gguf`) through the native Q38 dense path instead of PrismML, and Control accepts `PTQ1_0` in dense CODECS. Verified by host typecheck, focused host tests and the release-integrity gate. |
| **CUDA engine archive (`0.10.4`)** | The engine source is unchanged since 0.10.2; the `0.10.4` archive re-packages the verified engine binary with a `0.10.4` component manifest. `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`, `PTQ1_0` (`type=143`) decoding and the opt-in `STRATA_Q38_RH_OPT=1` kernel path remain; the app-side engine source version stays `0.9.0`. |
| **Measured vs pending** | This re-cut re-ran the host typecheck, the focused host tests and the release-integrity gate; the 0.10.2 kernel microbenchmarks (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) were not re-run. End-to-end generation on `Offrail-27B-12G.gguf` remains unqualified. Final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | Looped `Qwen3.8-Flash-Next` CUDA, multi-architecture Q38 Dense (`SM 8.6` / `SM 12.0`), `InkColdStore` storage integrity, `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## Respeto y gratitud hacia RustXNG

Expresamos nuestro más profundo respeto y agradecimiento a **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (y a su espejo en GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Su rápido motor de metabúsqueda en Rust con 40 motores, disyuntores por motor, clasificación cruzada y APIs locales Content/MCP permite que los agentes de IA locales busquen en la web sin claves API externas ni rastreo. Hakua 0.10.4 incluye **RustXNG v0.40.1** (compilado desde GitLab, verificado por SHA-256, con código fuente AGPL incluido).

## Primeros pasos (v0.10.4)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## Flujos de trabajo y licencias

Activa las habilidades `SKILL.md` en **Configuración → Herramientas** ([Guía](docs/WORKFLOW_SKILLS.md)). Consulta el [registro de versiones](docs/HAKUA_RELEASE.md). Hakua usa [licencia MIT](LICENSE) y RustXNG usa AGPL-3.0-or-later.
