# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta traducción es un resumen. Consulta el [README en inglés](README.md) para ver todos los detalles.

El fork de Strata para Windows enfocado en chat local, análisis de archivos y tareas de agente.

## Novedades en 0.12.4

- **Motor CPU original sin ggml + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`**: elimina por completo `ggml-base` / `ggml-cpu` y enlaza directamente `strata_quant` (AVX2/FMA/F16C) y `strata_kernels_cpu` para DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`, `sm_86;120a`).
- **Fabric Multi-GPU Windows Pseudo-P2P / Pseudo-SI (SLI) (`ds4_main.cpp`)**: integra `win_pseudo_p2p_si.hpp` y `--p2p-si-info`, unificando GPUs heterogéneas automáticamente (verificado: RTX 5060 Ti 16GB 24 capas + RTX 3080 10GB 16 capas = 40 capas, 21.29 GiB VRAM útil).
- **Optimizaciones evolutivas Hakua (`ds4_pcie.cuh`, `ds4_main.cpp`)**: streaming PCIe sin contaminación L1 (`__ldcg`/`__stcs`) + backoff adaptativo (`64ns → 500ns`), guardia mHC 4-stream + Light-Cone v2.3, reserva WDDM 1536 MiB, núcleos físicos CPU, caché `lfulru` y `--mmap-experts on`.
- **Rendimiento real Qwen4 2-GPU 131K**: **~3,200 tok/s Prefill** · **~150 tok/s Decode** (cero NaN), junto con SafeConstellations, Hakua-memory 0.5.1, speech.cpp 0.18.1 y RustXNG 0.40.1.

## Instalación y actualización

Finaliza las solicitudes en curso, cierra Strata desde la bandeja del sistema y verifica la suma SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [Guía de instalación](docs/HAKUA_INSTALL.md)
