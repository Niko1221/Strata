<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · **Français** · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Nouveautés 0.10.4 :**
- **Mise à jour par écrasement vérifiée (re-cut 0.10.4) :** l'installateur et l'archive hors ligne sont reconstruits à partir des mêmes sources vérifiées que 0.10.3 (aucun changement de code produit) ; la surinstallation locale `0.10.2 → 0.10.4` s'est terminée avec succès (composant `0.10.4-windows-x86_64-cuda-cuda13` vérifié par hachage, auto-test réussi, profils conservés). Quittez Strata depuis la zone de notification avant la mise à jour.
- **Routage natif dense `PTQ1_0` :** l'hôte route les modèles denses `PTQ1_0` (p. ex. `Offrail-27B-12G.gguf`) vers le chemin natif Q38 au lieu de PrismML ; Control accepte `PTQ1_0` dans les CODECS denses.
- **Archive moteur CUDA 13.5 (`0.10.4`) :** compile `--loop-adapter`, `--loop-passes` et `--loop-cd-omega`, vérifiée sous un `PATH=C:\Windows\System32` isolé.
- **Moteur Q38 Dense (`qwen35`) :** prise en charge multi-architecture **RTX 3080 (`SM 8.6`)** + **RTX 5060 Ti (`SM 12.0`)**, support natif de PrismML **`PTQ1_0`** (`type=143`, ex. `Offrail-27B-12G.gguf`), et mode optionnel `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, `Add+RMSNorm+Q8_1` fusionné, FA4 `exp2f` GQA et heuristique évolutive inspirée de RH calibrée empiriquement sur RTX 5060 Ti + RTX 3080 — il s’agit d’une heuristique empirique et non d’une garantie de théorie des nombres ; le chemin par défaut reste strictement identique octet pour octet).
- **Intégrité du stockage Inkling MoE et configuration :** `InkColdStore` rejette les lectures tronquées et propage les erreurs d’E/S via `ink_hybrid.cuh` ; l’hôte transmet `STRATA_INK_SCRATCH_DIRS` tout en préservant `user_args`.
- **Mesuré vs en attente :** microbenchmarks de noyaux CUDA 13.5 autonomes (hors génération bout en bout sur modèle complet, `_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) vérifiés — **RTX 3080 (`SM 8.6`)** : `PQ2_0` `__dp4a` **1.29×**, `PTQ1_0` **1.04×**, `GQA` Split-K **22.75×**, proxy de couche **4.00×** ; **RTX 5060 Ti (`SM 12.0`)** : `Add+RMS+Q8_1` **2.08×**, `PTQ1_0` **1.03×**, `GQA` Split-K+`exp2f` **17.28×**, proxy de couche **3.25×**. Transmission hôte (`2/2`) et intégrité `InkColdStore` (`0` échec) vérifiées ; l’inférence complète sur `Offrail-27B-12G.gguf` et les sommes SHA-256 finales 0.10.4 sont publiées dans la [fiche de version](docs/HAKUA_RELEASE.md).

Cette version conserve les documents `SOUL.md` / `MEMORY.md`, le rappel ciblé de la mémoire d’agent, Strata 0.2.24, Control `0.7.2` et CUDA `0.9.0`. Hakua / Strata est la branche Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata).

## Respect et gratitude envers RustXNG

Nous exprimons tout notre respect et notre profonde gratitude à **[RustXNG](https://github.com/RustXNG/RustXNG)** par **sahenjp** (ainsi qu’à son miroir GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Hakua 0.10.4 intègre **RustXNG v0.40.1** (vérifié par SHA-256, avec code source AGPL inclus) pour une recherche web locale sans clé API externe.

## Premiers pas (v0.10.4)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## Procédures et licences

Activez la recherche de compétences `SKILL.md` dans **Paramètres → Outils** ([Guide](docs/WORKFLOW_SKILLS.md)). Consultez la [fiche de version](docs/HAKUA_RELEASE.md). Hakua est sous [licence MIT](LICENSE) ; RustXNG est sous AGPL-3.0-or-later.
