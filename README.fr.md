# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> Cette traduction est un résumé. Consultez le [README anglais](README.md) pour tous les détails.

Fork Windows de Strata pour le chat local, l'analyse de fichiers et les tâches d'agents.

## Nouveautés de la version 0.12.6

- **Recompilation portable de tous les moteurs en CUDA 13.5.37 + C++20 + AVX-512 + durcissement mémoire** : 8 architectures GPU (`sm_75..sm_120` + PTX `compute_120`), `/GS /guard:cf /CETCOMPAT` et dispatch dynamique `AVX-512 ⇔ AVX2 ⇔ Scalar`.
- **Engram `Q8_0` natif (`fmt=4`) & vérification réelle sur 2 GPU de `DeepSeek-V4.1-Flash-1214` (332,28 GiB)** : zéro NaN, zéro OOM et seulement `20,38 ms/tok` d'attente Engram sur SATA (RTX 5060 Ti 16GB + RTX 3080 10GB).
- **SDK matériel autonome ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge))** : `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ Pseudo-PCIe 4.0` (jusqu'à `3,34×`) et anneau N-GPU.
- **Implémentations papier Qwen4, Lean 4.37.0 (15/15 théorèmes), suite 1M NIAH / Pagoda / Pelican et archive All-in-One officielle (`SHA256SUMS`)**.

## Installation et mise à jour

Terminez les requêtes en cours, quittez Strata depuis la zone de notification et vérifiez `SHA256SUMS`.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [Guide d'installation](docs/HAKUA_INSTALL.md)
