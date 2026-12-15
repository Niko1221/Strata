# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Diese Übersetzung ist eine Zusammenfassung. Alle Details stehen im [englischen README](README.md).

Der Windows-orientierte Strata-Fork für lokale Chats, Dateianalyse und Agentenaufgaben.

## Neuerungen in 0.12.5

- **All-Engines-Release-Paket (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`)**: Enthält sämtliche Strata-Engines zusammen — Zero-ggml CUDA 13.5 `strata-dsv41.exe`, `strata.exe` (Qwen4 / Q4-Lite), Dense (`strata_dense` / `strata-q38.exe`), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe` und `strata-q36.exe` plus Host/UI und SafeConstellations.
- **Physikalische `strata-dsv41.exe`-Optimierungen (`27bdea234`)**: L2-Persisting-Cache (bis 16 MiB auf RTX 5060 Ti 32 MiB L2) + High-Priority-CUDA-Streams, Roofline-Bandbreiten-Layer-Split (RTX 5060 Ti 448 GB/s 19 Layer + RTX 3080 760 GB/s 21 Layer), Direct Engram I/O (`DS4_EG_DIRECT=1` + 1 GiB Cache) und **First-Load-Only Knapsack-Cache (`hakua_knapsack_profile.bin`)**.
- **Verstecktes lokales Kamera- & Mikrofon-Panel (`Ctrl+Shift+M`)**: Im Standard-UI unsichtbar, nur explizites Start/Stop mit OS-Berechtigung, `Capture -> Chat` (Vision `mmproj`), Echtzeit-Pegelanzeige, `Voice -> Draft` und lokale Aufnahme.
- **Zero-ggml + Pseudo-P2P/SI (SLI) + Hakua-Guards**: Bewahrt mHC 4-Stream-Guard, Light-Cone v2.3 sowie Qwen4 2-GPU 131K (~3.200 tok/s Prefill / ~150 tok/s Decode).

## Installation und Update

Laufende Anfragen abschließen, Strata über den Infobereich beenden und die SHA-256-Prüfsumme vergleichen.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [Installationsanleitung](docs/HAKUA_INSTALL.md)
