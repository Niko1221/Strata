# Hakua / Strata 0.12.1a

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Cette traduction est un résumé. Consultez le [README anglais](README.md) pour tous les détails.

Fork de Strata axé sur Windows pour le chat local, l'analyse de fichiers et les tâches d'agents.

## Nouveautés de la 0.11.22

- **1. Soft-clamp et garde anti-non-finis pour les résiduels HC à 4 voies (`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`)** : Préserve l'identité bit à bit dans la plage normale (`|x| <= 32768`), applique un écrêtage lisse C¹ (`< 60000`, sous le max FP16 `65504`), un plafond L2 et filtre immédiatement `NaN/±Inf`. `STRATA_HP_RESIDUAL_MIX_NUM` permet d'ajuster la synchronisation inter-voies contre la dérive.
- **2. Détection de fail-open consécutifs et réinitialisation automatique Light-Cone v2.3 (`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`)** : Suivi entièrement sur GPU (zéro synchro D2H, compatible CUDA Graph) réinitialisant `d_has_prev_q` immédiatement sur requête non finie ou après 2 étapes consécutives en fail-open complet.
- **3. État récurrent GDN strictement FP32 (`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`)** : Remplace `__expf` approché par `expf(min(gate, 0))` IEEE 754 strict avec protection contre les valeurs non finies dans le moteur principal et Q4 Lite (`STRATA_GDN_STRICT_FP32=1` par défaut).
- **Pseudo-P2P/SI Windows natif bi-GPU et compatibilité Blackwell sm_86** : **267,45 tok/s** mesurés (`dual_layer_suffix`, 64/64 exact IDs) sur RTX 5060 Ti 16 Go + RTX 3080 10 Go avec PLE sur SSD (`--ple-io direct`, support n-gram BF16 et mmproj BF16).

## Installation et mise à jour

Terminez les requêtes en cours, quittez Strata depuis la zone de notification et vérifiez les empreintes SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.1a) - [English](README.md) - [日本語](README.ja.md) - [Guide d'installation](docs/HAKUA_INSTALL.md)
