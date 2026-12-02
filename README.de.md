# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Diese Version integriert Strata 0.2.24. Arbeitsbereiche lassen sich durchsuchen. Lokaler SQLite-Speicher und visueller Browser sind einzeln einschaltbar. Archivierte Chats bleiben standardmäßig erhalten. Der CUDA-Pfad unterstützt Hy4-Flash im GGUF-Format und den wachsenden KV-Cache von Inkling.

Hakua / Strata ist der auf Windows ausgerichtete Fork von [Niko1221/Strata](https://github.com/Niko1221/Strata) für lokale Sprachmodelle, Programmieraufgaben und Agentenabläufe. Bei kompatiblen MoE-Modellen verteilt die native Engine Expertengewichte auf VRAM, RAM und SSD.

## Respekt und Dank an RustXNG

Unser besonderer Respekt und Dank gilt **[RustXNG](https://github.com/RustXNG/RustXNG)** von **sahenjp** (sowie dem GitLab-Mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Mit 40 Suchmaschinen, Circuit-Breakern pro Engine, Cross-Engine-Ranking und lokalen Content-/MCP-APIs ermöglicht RustXNG datenschutzfreundliche Websuche für lokale KI-Agenten ohne externe API-Schlüssel. Hakua 0.10.0 bündelt **RustXNG v0.40.1** (aus dem GitLab-Mirror gebaut, SHA-256-geprüft, inklusive AGPL-Quellcode).

## Einstieg (v0.10.0)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## Arbeitsabläufe & Lizenz

Unter **Einstellungen → Werkzeuge** lassen sich `SKILL.md`-Arbeitsabläufe bedarfsgesteuert nutzen ([Anleitung](docs/WORKFLOW_SKILLS.md)). Einzelheiten zu Prüfungen und Grenzen stehen im [Veröffentlichungsprotokoll](docs/HAKUA_RELEASE.md). Hakua steht unter der [MIT-Lizenz](LICENSE), RustXNG unter AGPL-3.0-or-later.
