# Hakua / Strata

**Release:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · upstream base: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [Deutsch](README.de.md) · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua ist ein Strata-Fork für Windows mit lokalen Modellen, Multi-GPU-Platzierung und eigenen Werkzeugen. Die unsigned Windows-Builds werden manuell über GitHub Releases verteilt. Modelldateien sind nicht enthalten.

## Neuerungen in v0.13.7

- **Upstream v0.2.40 übernommen:** Katalogliste, Modellauswahl (Model Picker) und die erweiterten Einstellungen im Fortgeschrittenenmodus wurden mit allen Hakua-Funktionen zusammengeführt.
- **DeepSeek-V4.1-Flash-1214:** offizielle 5-Shard-GSQ-RCO-Builds `IQ1_S` (Standard), `IQ1_M` und `IQ2_XXS` mit DSpark-3, Engram und Vision.
- **Erhaltene Hakua-Funktionen:** Muse-Glimmer MoE-4/QSA/Engram, DSV4.1- und Qwen4-Split-Werkzeuge, RustXNG 1.2.0, Hakua Memory, speech.cpp + Irodori, GPU-Rollen und Serving-Policy.

## Installation und Prüfung

- [Windows-Installationsanleitung](docs/HAKUA_INSTALL.md) · [Modellliste](docs/MODELS.md) · [Release Notes](_docs/RELEASE_NOTES_v0.13.7.md)
- **Unsignierter Windows-Installer:** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130.567.120 Bytes, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) und [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS).
- Dieses Release ist ein **unsigned Build**. Prüfe Downloads vor dem Start mit `Get-FileHash -Algorithm SHA256` gegen `SHA256SUMS` und umgehe keine SmartScreen-Warnung.
- Vor einem manuellen Überschreiben Einstellungen und Chats sichern; Modelldateien und Chats liegen außerhalb der Programmordner.

## Dokumentation

[Terminal](docs/TERMINAL_LAUNCH.md) · [Fehlerbehebung](docs/TROUBLESHOOTING.md) · [Quellinstallation](docs/SOURCE_INSTALL.md) · [Hakua-Release-Verlauf](docs/HAKUA_RELEASE.md) · [MIT-Lizenz](LICENSE)
