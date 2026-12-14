# Hakua / Strata 0.11.22

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> To tłumaczenie jest skrótem. Pełny opis zmian znajduje się w [angielskim README](README.md).

Fork Strata zorientowany na Windows do lokalnego czatu, analizy plików i pracy agentów.

## Co nowego w 0.11.22

- **1. Miękkie ograniczanie i ochrona przed wartościami nieskończonymi/NaN dla 4-strumieniowych rezyduów HC (`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`)**: Zachowuje zgodność bitową w normalnym zakresie (`|x| <= 32768`), stosuje gładki soft-clamp C¹ (`< 60000`, poniżej limitu FP16 `65504`), limit normy L2 oraz natychmiastowe odcinanie `NaN/±Inf`. `STRATA_HP_RESIDUAL_MIX_NUM` pozwala dostroić synchronizację między strumieniami.
- **2. Wykrywanie kolejnych fail-open i auto-reset w Light-Cone v2.3 (`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`)**: Monitorowanie w całości na GPU (zero synchronizacji D2H, zgodne z CUDA Graph) natychmiast resetuje `d_has_prev_q` przy niefinitywnym zapytaniu oraz po 2 kolejnych krokach pełnego fail-open.
- **3. Ścisły stan rekurencyjny GDN w FP32 (`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`)**: Zastępuje przybliżone `__expf` ścisłym IEEE 754 `expf(min(gate, 0))` z ochroną stanu przed `NaN/Inf` w silniku głównym i Q4 Lite (`STRATA_GDN_STRICT_FP32=1` domyślnie włączone).
- **Natywne Windows Pseudo-P2P/SI dla 2 GPU i warstwa zgodności Blackwell dla sm_86**: Zmierzone **267,45 tok/s** (`dual_layer_suffix`, 64/64 exact IDs) na RTX 5060 Ti 16 GB + RTX 3080 10 GB z tabelą PLE na SSD (`--ple-io direct`, obsługa BF16 n-gram i BF16 mmproj).

## Instalacja i aktualizacja

Zakończ trwające zapytania, zamknij Strata z zasobnika systemowego i zweryfikuj sumy kontrolne SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.22) - [English](README.md) - [日本語](README.ja.md) - [Instrukcja instalacji](docs/HAKUA_INSTALL.md)
