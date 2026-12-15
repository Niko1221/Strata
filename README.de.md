# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> Diese Übersetzung ist eine Zusammenfassung. Alle Details stehen im [englischen README](README.md).

Der Windows-orientierte Strata-Fork für lokale Chats, Dateianalyse und Agentenaufgaben.

## Neuerungen in 0.12.6

- **Portabler All-Engines-Rebuild mit CUDA 13.5.37 + C++20 + AVX-512 + Memory-Safety-Hardening**: 8 GPU-Architekturen (`sm_75..sm_120` + `compute_120` PTX), MSVC-Härtung (`/GS /guard:cf /CETCOMPAT`) und Laufzeit-Dispatch (`AVX-512 ⇔ AVX2 ⇔ Scalar`).
- **Natives `Q8_0` Engram (`fmt=4`) & Live-2-GPU-Verifikation von `DeepSeek-V4.1-Flash-1214` (332,28 GiB)**: Verifiziert auf RTX 5060 Ti 16GB + RTX 3080 10GB mit 0 NaN, 0 OOM und nur `20,38 ms/tok` SATA-Engram-Wartezeit.
- **Standalone Hardware-Bridge-SDK ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge))**: `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ Pseudo-PCIe 4.0` (bis `3,34×` effektive Bandbreite) + N-GPU-Ring-Fabric.
- **Qwen4-Paper-Implementierungen, Lean 4.37.0 (15/15 Theoreme), 1M-NIAH / Pagoda / Pelican-Benchmark & offizielles All-in-One-Paket (`SHA256SUMS`)**.

## Installation und Update

Laufende Anfragen abschließen, Strata über den Infobereich beenden und die `SHA256SUMS`-Prüfsumme vergleichen.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [Installationsanleitung](docs/HAKUA_INSTALL.md)
