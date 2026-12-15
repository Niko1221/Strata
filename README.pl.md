# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> To tłumaczenie jest skrótem. Pełne szczegóły znajdują się w [angielskim README](README.md).

Fork Strata dla systemu Windows do lokalnego czatu, analizy plików i zadań agentowych.

## Co nowego w 0.12.5

- **Pakiet Wszystkich Silników (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`)**: zawiera komplet silników Strata — `strata-dsv41.exe` (zero-ggml CUDA 13.5), `strata.exe` (Qwen4 / Q4-Lite), Dense (`strata_dense` / `strata-q38.exe`), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe`, `strata-q36.exe` oraz Host/UI i SafeConstellations.
- **Optymalizacje fizyczne `strata-dsv41.exe` (`27bdea234`)**: trwały cache L2 (do 16 MiB na RTX 5060 Ti 32 MiB L2) + strumienie CUDA wysokiego priorytetu, podział warstw Roofline ważony przepustowością (RTX 5060 Ti 448 GB/s 19 warstw + RTX 3080 760 GB/s 21 warstw), Engram Direct I/O (`DS4_EG_DIRECT=1` + 1 GiB cache) oraz **cache Knapsack tylko przy pierwszym ładowaniu (`hakua_knapsack_profile.bin`)**.
- **Ukryty lokalny panel Kamery i Mikrofonu (`Ctrl+Shift+M`)**: niewidoczny domyślnie, jawny Start/Stop z uprawnieniami OS, `Capture -> Chat` (Vision `mmproj`), miernik poziomu audio na żywo, `Voice -> Draft` i nagrywanie lokalne.
- **Zero-ggml + Pseudo-P2P/SI (SLI) + Ochrona Hakua**: zachowuje mHC 4-stream, Light-Cone v2.3 oraz Qwen4 2-GPU 131K (~3 200 tok/s Prefill / ~150 tok/s Decode).

## Instalacja i aktualizacja

Zakończ bieżące zapytania, zamknij Strata z zasobnika systemowego i zweryfikuj sumę kontrolną SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [Instrukcja instalacji](docs/HAKUA_INSTALL.md)
