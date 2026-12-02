<p align="center">
  <img src="docs/media/hakua-v0100-release-cute.jpg" alt="Hakua / Strata v0.10.0" width="900">
</p>

# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · **Deutsch** · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Neu in 0.10.0:** Verwalten Sie `SOUL.md` und `MEMORY.md` direkt unter **Einstellungen → Kontext und Speicher → Speicherdokumente** (Drag-and-Drop, Entwurf prüfen, bis 64 KiB UTF-8 je Datei, bis 4.000 Zeichen für lokale Chats und native Agenten) und aktivieren Sie pro Zug einen arbeitsbereichsbezogenen Abruf aus dem Agent-Speicher direkt im Hakua-Speicherchat.

Diese Version führt zudem Strata 0.2.24 (Arbeitsbereichssuche, lokaler SQLite-Speicher, visueller Browser, standardmäßig erhaltene archivierte Chats) sowie den CUDA-0.9.0-Pfad mit Hy4-Flash-GGUF und Inkling-KV-Cache fort.

Hakua / Strata ist der auf Windows ausgerichtete Fork von [Niko1221/Strata](https://github.com/Niko1221/Strata) für lokale Sprachmodelle, Programmieraufgaben und Agentenabläufe. Bei kompatiblen MoE-Modellen verteilt die native Engine Expertengewichte auf VRAM, RAM und SSD.

## Respekt und Dank an RustXNG

Unser besonderer Respekt und Dank gilt **[RustXNG](https://github.com/RustXNG/RustXNG)** von **sahenjp** (sowie dem GitLab-Mirror **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Mit 40 Suchmaschinen, Circuit-Breakern pro Engine, Cross-Engine-Ranking und lokalen Content-/MCP-APIs ermöglicht RustXNG datenschutzfreundliche Websuche für lokale KI-Agenten ohne externe API-Schlüssel. Hakua 0.10.0 bündelt **RustXNG v0.40.1** (aus dem GitLab-Mirror gebaut, SHA-256-geprüft, inklusive AGPL-Quellcode).

## Einstieg (v0.10.0)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## Arbeitsabläufe & Lizenz

Unter **Einstellungen → Werkzeuge** lassen sich `SKILL.md`-Arbeitsabläufe bedarfsgesteuert nutzen ([Anleitung](docs/WORKFLOW_SKILLS.md)). Einzelheiten zu Prüfungen und Grenzen stehen im [Veröffentlichungsprotokoll](docs/HAKUA_RELEASE.md). Hakua steht unter der [MIT-Lizenz](LICENSE), RustXNG unter AGPL-3.0-or-later.
