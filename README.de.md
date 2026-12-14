# Hakua / Strata 0.11.22

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Diese Übersetzung ist eine Zusammenfassung. Alle Details stehen im [englischen README](README.md).

Der Windows-orientierte Strata-Fork für lokale Chats, Dateianalyse und Agentenaufgaben.

## Neuerungen in 0.11.22

- **1. HC-4-Stream-Residual Soft-Clamp & Non-Finite-Guard (`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`)**: Erweitert die doppelt-stochastische 4-Lane-Mischung (`STRATA_HP_RESIDUAL=1`) um Bit-Identität im Normalbereich (`|x| <= 32768`), C¹-Soft-Clamp (`< 60000`, unterhalb von FP16-Max `65504`), L2-Deckelung und sofortige `NaN/±Inf`-Filterung. `STRATA_HP_RESIDUAL_MIX_NUM` erlaubt feine Synchronisation gegen 4-Lane-Drift.
- **2. Light-Cone v2.3 Auto-Reset bei konsekutivem Fail-Open (`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`)**: Geräteseitige Überwachung (ohne D2H-Sync, CUDA-Graph-kompatibel) setzt `d_has_prev_q` bei nicht-finiten Queries sofort und nach 2 aufeinanderfolgenden Voll-Fail-Open-Schritten automatisch zurück, damit der Lichtkegel sauber rekonvergiert.
- **3. Strikte FP32-GDN-Zustandserhaltung (`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`)**: Ersetzt approximatives `__expf` in Haupt- und Q4-Engine durch striktes IEEE-754-`expf(min(gate, 0))` samt Nicht-Finit-Schutz (`STRATA_GDN_STRICT_FP32=1` standardmäßig aktiv).
- **2-GPU Windows-natives Pseudo-P2P/SI & sm_86 Blackwell-Kompatibilität**: Gemessene **267,45 tok/s** (`dual_layer_suffix`, 64/64 exact IDs) auf RTX 5060 Ti 16GB + RTX 3080 10GB mit SSD-PLE (`--ple-io direct`, inkl. BF16 n-gram & BF16 mmproj).

## Installation und Update

Laufende Anfragen abschließen, Strata über den Infobereich beenden und die SHA-256-Prüfsumme vergleichen.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.22) - [English](README.md) - [日本語](README.ja.md) - [Installationsanleitung](docs/HAKUA_INSTALL.md)
