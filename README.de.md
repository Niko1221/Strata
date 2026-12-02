# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata ist der auf Windows ausgerichtete Fork von [Niko1221/Strata](https://github.com/Niko1221/Strata) für lokale Sprachmodelle, Programmieraufgaben und Agentenabläufe. Bei kompatiblen MoE-Modellen verteilt die native Engine Expertengewichte auf VRAM, RAM und SSD.

## Respekt und Dank an RustXNG

Unser besonderer Respekt und Dank gilt **[RustXNG](https://github.com/RustXNG/RustXNG)** von **sahenjp** (sowie dem GitLab-Mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Mit 40 Suchmaschinen, Circuit-Breakern pro Engine, Cross-Engine-Ranking und lokalen Content-/MCP-APIs ermöglicht RustXNG datenschutzfreundliche Websuche für lokale KI-Agenten ohne externe API-Schlüssel. Hakua 0.8.15 bündelt **RustXNG v0.40.1** (aus dem GitLab-Mirror gebaut, SHA-256-geprüft, inklusive AGPL-Quellcode).

## Einstieg (v0.8.15)

Lade den [Windows-x64-Installer](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) oder das [Offline-Paket mit Prüfsummen](https://github.com/zapabob/Strata/releases/tag/v0.8.15) herunter. Version 0.8.15 ergänzt die vier **sergiogmn Cyber GGUFs** neben den vier **Abiray Unbound v3.1 GSQ-RCO GGUFs**, führt in **Einstellungen → Serving** den optionalen **Loop-Entropie-Schutz (`STRATA_INK_LOOP_GUARD`)** und die **projektive Null-Skalarprodukt-Orthogonalisierung (`STRATA_INK_OUTPUT_ORTHO`)** ein (`0,0 %` Prefill-Overhead, `1,3 µs/Token`, `0,0 KL` bei normalen Tokens) und enthält einen von SakanaAI ShinkaEvolve inspirierten Pareto-Optimierer. [Windows-Anleitung](docs/HAKUA_INSTALL.md) · [Modellübersicht](docs/MODELS.md)

## Arbeitsabläufe & Lizenz

Unter **Einstellungen → Werkzeuge** lassen sich `SKILL.md`-Arbeitsabläufe bedarfsgesteuert nutzen ([Anleitung](docs/WORKFLOW_SKILLS.md)). Einzelheiten zu Prüfungen und Grenzen stehen im [Veröffentlichungsprotokoll](docs/HAKUA_RELEASE.md). Hakua steht unter der [MIT-Lizenz](LICENSE), RustXNG unter AGPL-3.0-or-later.
