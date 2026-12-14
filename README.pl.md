# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> To tłumaczenie jest skrótem. Pełne szczegóły znajdują się w [angielskim README](README.md).

Fork Strata dla systemu Windows do lokalnego czatu, analizy plików i zadań agentowych.

## Co nowego w 0.12.4

- **Oryginalny silnik CPU bez ggml + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`**: całkowite usunięcie zależności `ggml-base` / `ggml-cpu` na rzecz `strata_quant` (AVX2/FMA/F16C) oraz `strata_kernels_cpu` dla DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`, `sm_86;120a`).
- **Windows Pseudo-P2P / Pseudo-SI (SLI) Multi-GPU Fabric (`ds4_main.cpp`)**: integracja `win_pseudo_p2p_si.hpp` i `--p2p-si-info`, automatycznie łącząca heterogeniczne GPU (zweryfikowano: RTX 5060 Ti 16GB 24 warstwy + RTX 3080 10GB 16 warstw = 40 warstw, 21,29 GiB użytecznego VRAM).
- **Ewolucyjne optymalizacje Hakua (`ds4_pcie.cuh`, `ds4_main.cpp`)**: streaming PCIe z pominięciem L1 (`__ldcg`/`__stcs`) + adaptacyjny backoff (`64ns → 500ns`), ochrona mHC 4-stream + Light-Cone v2.3, rezerwa WDDM 1536 MiB, fizyczne rdzenie CPU, cache `lfulru` oraz `--mmap-experts on`.
- **Zmierzona wydajność Qwen4 2-GPU 131K**: **~3 200 tok/s Prefill** · **~150 tok/s Decode** (zero NaN), wraz z SafeConstellations, Hakua-memory 0.5.1, speech.cpp 0.18.1 i RustXNG 0.40.1.

## Instalacja i aktualizacja

Zakończ bieżące zapytania, zamknij Strata z zasobnika systemowego i zweryfikuj sumę kontrolną SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [Instrukcja instalacji](docs/HAKUA_INSTALL.md)
