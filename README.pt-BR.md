# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta tradução é um resumo. Veja o [README em inglês](README.md) para todos os detalhes.

O fork do Strata para Windows focado em chat local, análise de arquivos e tarefas de agente.

## Novidades em 0.12.4

- **Motor CPU original sem ggml + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`**: remove totalmente `ggml-base` / `ggml-cpu` e usa diretamente `strata_quant` (AVX2/FMA/F16C) e `strata_kernels_cpu` para DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`, `sm_86;120a`).
- **Fabric Multi-GPU Windows Pseudo-P2P / Pseudo-SI (SLI) (`ds4_main.cpp`)**: integra `win_pseudo_p2p_si.hpp` e `--p2p-si-info`, unificando GPUs heterogêneas automaticamente (verificado: RTX 5060 Ti 16GB 24 camadas + RTX 3080 10GB 16 camadas = 40 camadas, 21,29 GiB de VRAM utilizável).
- **Otimizações evolutivas Hakua (`ds4_pcie.cuh`, `ds4_main.cpp`)**: streaming PCIe sem poluição de L1 (`__ldcg`/`__stcs`) + backoff adaptativo (`64ns → 500ns`), guarda mHC 4-stream + Light-Cone v2.3, reserva WDDM de 1536 MiB, núcleos físicos da CPU, cache `lfulru` e `--mmap-experts on`.
- **Desempenho real Qwen4 2-GPU 131K**: **~3.200 tok/s Prefill** · **~150 tok/s Decode** (zero NaN), com SafeConstellations, Hakua-memory 0.5.1, speech.cpp 0.18.1 e RustXNG 0.40.1.

## Instalação e atualização

Conclua as solicitações em andamento, feche o Strata na bandeja do sistema e verifique a soma SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [Guia de instalação](docs/HAKUA_INSTALL.md)
