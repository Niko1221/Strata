# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Cette traduction est un résumé. Voir le [README anglais](README.md) pour tous les détails.

Le fork Windows de Strata pour le chat local, l'analyse de fichiers et les tâches d'agent.

## Nouveautés de 0.12.4

- **Moteur CPU original sans ggml + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`** : suppression complète de `ggml-base` / `ggml-cpu` au profit de `strata_quant` (AVX2/FMA/F16C) et `strata_kernels_cpu` pour DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`, `sm_86;120a`).
- **Fabric Multi-GPU Windows Pseudo-P2P / Pseudo-SI (SLI) (`ds4_main.cpp`)** : intégration de `win_pseudo_p2p_si.hpp` et `--p2p-si-info`, unifiant automatiquement les GPU hétérogènes (vérifié : RTX 5060 Ti 16 Go 24 couches + RTX 3080 10 Go 16 couches = 40 couches, 21,29 GiB VRAM utilisable).
- **Optimisations évolutives Hakua (`ds4_pcie.cuh`, `ds4_main.cpp`)** : streaming PCIe sans pollution L1 (`__ldcg`/`__stcs`) + backoff adaptatif (`64ns → 500ns`), garde mHC 4 flux + Light-Cone v2.3, réserve WDDM 1536 MiB, threads sur cœurs physiques, cache `lfulru` et `--mmap-experts on`.
- **Performances Qwen4 2-GPU 131K mesurées** : **~3 200 tok/s Prefill** · **~150 tok/s Decode** (zéro NaN), avec SafeConstellations, Hakua-memory 0.5.1, speech.cpp 0.18.1 et RustXNG 0.40.1.

## Installation et mise à jour

Terminez les requêtes en cours, quittez Strata depuis la barre système et vérifiez la somme SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [Guide d'installation](docs/HAKUA_INSTALL.md)
