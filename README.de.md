# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Diese Übersetzung ist eine Zusammenfassung. Alle Details stehen im [englischen README](README.md).

Der Windows-orientierte Strata-Fork für lokale Chats, Dateianalyse und Agentenaufgaben.

## Neuerungen in 0.12.4

- **Zero-ggml-Original-CPU-Engine + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`**: Vollständige Entfernung von `ggml-base` / `ggml-cpu` zugunsten von Stratas eigener `strata_quant`- (AVX2/FMA/F16C) und `strata_kernels_cpu`-Engine für DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`, `sm_86;120a`).
- **Windows-natives Pseudo-P2P / Pseudo-SI (SLI) Multi-GPU-Fabric (`ds4_main.cpp`)**: Bindet `win_pseudo_p2p_si.hpp` und `--p2p-si-info` direkt ein und vereint heterogene GPUs automatisch (live verifiziert: RTX 5060 Ti 16GB 24 Layer + RTX 3080 10GB 16 Layer = 40 Layer, 21,29 GiB nutzbarer VRAM).
- **Hakua-spezifische Evolutionäre Optimierungen (`ds4_pcie.cuh`, `ds4_main.cpp`)**: L1-Bypass-PCIe-Streaming (`__ldcg`/`__stcs`) + adaptives Backoff (`64ns → 500ns`), Hakua mHC 4-Stream-Guard + Light-Cone v2.3, 1536 MiB WDDM-Reserve, physische CPU-Kerne, `lfulru`-Cache und `--mmap-experts on`.
- **Qwen4 2-GPU 131K Live-Benchmark**: **~3.200 tok/s Prefill** · **~150 tok/s Decode** (ohne NaN), inklusive SafeConstellations, Hakua-memory 0.5.1, speech.cpp 0.18.1 und RustXNG 0.40.1.

## Installation und Update

Laufende Anfragen abschließen, Strata über den Infobereich beenden und die SHA-256-Prüfsumme vergleichen.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [Installationsanleitung](docs/HAKUA_INSTALL.md)
