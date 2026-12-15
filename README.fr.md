# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Cette traduction est un résumé. Voir le [README anglais](README.md) pour tous les détails.

Le fork Windows de Strata pour le chat local, l'analyse de fichiers et les tâches d'agent.

## Nouveautés de 0.12.5

- **Pack Tous Moteurs (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`)** : regroupe tous les moteurs Strata — `strata-dsv41.exe` (sans ggml CUDA 13.5), `strata.exe` (Qwen4 / Q4-Lite), Dense (`strata_dense` / `strata-q38.exe`), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe`, `strata-q36.exe`, plus Host/UI et SafeConstellations.
- **Optimisations physiques `strata-dsv41.exe` (`27bdea234`)** : cache L2 persistant (jusqu'à 16 MiB sur RTX 5060 Ti 32 MiB L2) + flux CUDA haute priorité, répartition Roofline pondérée par bande passante (RTX 5060 Ti 448 GB/s 19 couches + RTX 3080 760 GB/s 21 couches), Engram Direct I/O (`DS4_EG_DIRECT=1` + cache 1 GiB) et **cache Knapsack exécuté uniquement au premier chargement (`hakua_knapsack_profile.bin`)**.
- **Tiroir multimodal Caméra & Micro local caché (`Ctrl+Shift+M`)** : invisible par défaut, Start/Stop explicite avec autorisation OS, `Capture -> Chat` (Vision `mmproj`), vu-mètre micro temps réel, `Voice -> Draft` et enregistrement local.
- **Zero-ggml + Pseudo-P2P/SI (SLI) + Gardes Hakua** : préserve mHC 4-stream, Light-Cone v2.3 et Qwen4 2-GPU 131K (~3 200 tok/s Prefill / ~150 tok/s Decode).

## Installation et mise à jour

Terminez les requêtes en cours, quittez Strata depuis la barre système et vérifiez la somme SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [Guide d'installation](docs/HAKUA_INSTALL.md)
