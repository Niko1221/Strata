# Hakua / Strata

> La version de test Windows `Strata-0.13.6a-windows-x64-setup.exe` n’est pas encore publiée.

> **Release :** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b) (Control) · [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · Détails : [English](README.md) / [日本語](README.ja.md)

> **Hakua 0.13.0 est publiée comme version manuelle non signée pour Windows x64, et le paquet tout-en-un All-Engines 0.13.0a est publié lui aussi.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Bonjour, je suis Hakua (はくあ), votre guide aux oreilles de chat. Cette variante de Strata vise surtout Windows. Pour discuter en local ou connecter une aide à la programmation, commencez par un modèle adapté à votre machine.


### Nouveautés de v0.13.5 (Parité oracle du runner universel + reconstruction de l'engine unifiée)
- **Runner GGUF universel natif pur (C11 multi-ISA + C++20 + CUDA 13.5)** : Transformers Dense/MoE, QSA, Mamba-2 et **couches hybrides GDN (Gated DeltaNet)**, les 27 formats de quantification GGUF (I/K-quants mixtes GSQ-RCO, MXFP4, NVFP4, TQ1_0/TQ2_0) avec **zéro dépendance llama.cpp**. Dispatch ISA à l'exécution AVX-512 / AVX2+FMA+F16C / scalaire, plus les outils oracle `--dump-logits` / `--dump-hidden`.
- **Parité oracle des logits avec llama.cpp v1.2.0 atteinte** : l'hybride Qwen3.5-2B (18 couches GDN + 6 d'attention à porte, Q8_0) atteint **corrélation 0,9998 avec des logits argmax identiques** (« The capital of France is » → « Paris »), Pythia-70m gptneox/Q2_K **corrélation 1,00000**, et parité ISA AVX2↔scalaire avec un Jaccard top-100 de 1,000 sur le même binaire.
- **Correction du flux de couches post_attention_norm** : la norme post-attention normalise désormais la somme résiduelle (l'entrée du FFN), conformément à la sémantique llama.cpp / Strata-q36 — auparavant elle enveloppait le delta du mixer, cassant toute architecture à post-norm (famille qwen35).
- **Engine unifiée à 11 familles reconstruite depuis les sources** : `strata --families` rapporte `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1 (dsv41) revient dans le build CUDA 13.5 (`86;120a`).
- **Physique mesurée de Muse-Glimmer Top-2** : le planificateur Roofline rééquilibre automatiquement la répartition des couches entre GPU (19/33 → 26/26 pour 760+448 Go/s), atteignant **45,5 tok/s de décodage** avec le routeur Top-2 à qualité garantie — au-delà du plafond de bande passante dense 4/4 d'environ 37 tok/s.


## Windows x64 · installation manuelle uniquement (non signée)

**Hakua 0.13.0 est publiée.** La [version 0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) contient le programme d’installation Windows x64 et `SHA256SUMS` ; les paquets All-Engines de la ligne 0.12.7 sont sur [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) et [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), et le paquet All-in-One 0.13.0 sur [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Les paquets tout-en-un All-Engines sont publiés.** v0.12.7a et v0.12.7b contiennent les exécutables du moteur avec l’environnement d’exécution CUDA 13.5 ; v0.13.0a est l’All-in-One 0.13.0 avec le composant moteur 0.1.84, le programme d’installation de l’application de bureau et le ZIP portable.

Ce que cette version ajoute :

- **Un seul moteur pour toutes les familles.** `strata.exe --families` affiche `qwen4exp qwen35moe nemochonk muse-glimmer`. NemoChonk et Muse-Glimmer sont aiguillés dans ce seul moteur ; l’exécutable séparé `strata-nemochonk` a disparu.
- **Muse-Glimmer 1.5 30B.** Une nouvelle famille : 52 blocs, 6656 cachés, 32 têtes de requête et 2 têtes KV avec une taille de tête de 128, RoPE 500000, trois couches à fenêtre glissante (fenêtre 2048) pour une couche d’attention complète, et des logits à plafond doux. Sur le petit modèle de test, le forward CUDA (C++20, CUDA 13.5) rejoint la référence CPU : pire écart relatif de logits 2,74e-09 sur la RTX 5060 Ti (sm_120) et 2,79e-09 sur la RTX 3080 (sm_86). Les matrices quantifiées restent dans leurs blocs GGUF via `iq_mmvq` : 0,00303 de pire écart relatif sur le jeu de test Q8_0/Q5_K, sur les deux cartes. Un vrai modèle Q4_K de 15,69 Go a tourné sur les deux cartes.
- **Les grands modèles sur des cartes plus petites.** Muse-Glimmer et NemoChonk répartissent les poids entre VRAM, RAM épinglée, RAM et un fichier de débordement NVMe. `--print-placement` affiche la table de décision : matrices, octets, coût par GiB et millisecondes modélisées par jeton pour chaque niveau. Le planificateur NemoChonk évalue aussi une voie CPU. Les prix viennent de coûts mesurés par niveau : 25 GB/s en PCIe, 6 GB/s pour une lecture NVMe séquentielle, et une voie experte CPU mesurée à 19,1 s par jeton d’attente pendant que les copies tournent.
- **Un planificateur de premier chargement.** Le planificateur de sac à dos partagé choisit une répartition une fois et l’enregistre dans `knapsack_profile.bin` à côté du modèle. Les chargements suivants la relisent ; `STRATA_KNAPSACK_REFRESH=1` la recalcule.
- **Poids MXFP4.** Les noyaux CUDA de quantification lisent le type 39 de ggml (MXFP4), avec une voie logicielle pour les cartes RTX 30. Le test de parité a trouvé 0 valeur fausse sur la RTX 5060 Ti et sur la RTX 3080, et la déquantification est exacte au bit près pour les 256 octets d’exposant E8M0.
- **Outils pour les fichiers de modèles.** Les découpeurs GGUF en flux coupent les fichiers DSV41 en parties trunk, Engram et MTP (reprises possibles) et les fichiers NemoChonk en parties dense, experts, shared, MTP et DFlash2 ; `--delete-consumed` supprime un fragment une fois tous ses octets écrits. Un expertifieur dense-vers-MoE exact transforme les blocs feed-forward d’un GGUF dense en piles d’experts pour la répartition.
- **Trouver des modèles.** `strata models remote` et la boîte de dialogue « Browse HF Hub » de l’écran Models listent les dépôts GGUF de Hugging Face que le moteur peut exécuter. Rien n’est téléchargé ; la liste est mise en cache.

Aussi dans cette ligne :

- Control 0.8.2 avec hakua-memory 0.5.1, la dernière version PyPI (les portées Memory45 et le schéma Ebbinghaus lus par le harnais sont inchangés depuis 0.4.0).
- Irodori TTS pour Windows v0.2.0, compilé depuis les sources à `208be31a` avec clang 22.1.8 (le worker répond au protocole JSONL 4).
- Le planificateur KV certifié dans `strata::plan` : un plan n’est accepté que si `2 * joint bound` reste sous la marge observée sur la table recalculée (les hypothèses des preuves Lean `KVReload`). Le chemin de production Qwen4 charge encore chaque page sélectionnée.
- Le routage optionnel à 16 experts de `research/moe-routing` : `moe_topk_select` et `moe_topk_denom` dans la configuration du modèle sélectionnent plus d’experts et peuvent diviser par les N premiers. La valeur par défaut reste 8 sélectionnés, divisés par 8.
- Un moteur Windows CUDA 13.5 compilé sans ggml. llama.cpp n’est utilisé que comme oracle externe dans les tests, jamais lié ni copié dans le moteur. Il couvre `sm_70` à `sm_121` : `sm_70`, `sm_86`, `sm_120` et `sm_121` ont leurs propres tables de commutation par défaut mesurées, et ce moteur Windows est compilé pour `sm_86` et `sm_120`. Lors du balayage PQ2 (9 dispositions, 8 répétitions chacune, test exact des rangs signés de Wilcoxon avec correction de Holm), la meilleure disposition `2x8x1` a pris 98,9 us sur la RTX 5060 Ti contre 214,7 us pour celle par défaut `4x4x1`, et 91,0 us contre 114,0 us sur la RTX 3080 (p = 0,0078) ; quatre dispositions invalides ont été écartées.
- Volta (V100) : CUDA 12 est le moteur officiel. CUDA 13.5 ne fonctionne que par la solution communautaire `volta-forever`, qui n’est pas prise en charge (un rapport d’utilisateur, non reproduit indépendamment).

0.13.0 est une version manuelle : les mises à jour viennent de sa page de version, pas d’un flux de mise à jour automatique. Le [guide d’installation Hakua](docs/HAKUA_INSTALL.md) décrit encore des versions plus anciennes.

Avant d’installer :

1. N’utilisez que le programme d’installation Hakua 0.13.0 pour Windows x64 ou le ZIP portable. Dans PowerShell, remplacez le nom de fichier d’exemple dans `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Comparez le SHA-256 complet avec la valeur publiée par Hakua pour ce fichier. Arrêtez-vous si la valeur manque ou diffère.
2. Une empreinte qui correspond n’identifie pas l’éditeur. Le programme d’installation n’a pas de signature Authenticode. Si Microsoft Defender SmartScreen vous avertit, arrêtez-vous et vérifiez la source. Ne contournez pas l’avertissement.
3. Terminez les requêtes en cours, quittez Strata depuis la zone de notification et arrêtez les serveurs inclus. Sauvegardez les réglages et l’historique de discussion hors du dossier d’installation avant une mise à jour manuelle.

Téléchargez les poids des modèles séparément. Les installateurs du projet original pour Windows, Linux et macOS concernent Strata 0.2.34, pas Hakua.

## Application ou terminal ?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projet original · Strata 0.2.34](docs/INSTALL.md)

Avec Strata Terminal installé, affichez le plan avant de télécharger quoi que ce soit. Vérifiez le GPU, l’espace disque libre et la taille du contexte. La dernière commande liste les connexions des clients ; elle ne démarre pas de serveur.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modèles et mémoire

- [Projet original](docs/MODELS.md) : Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md) : ISTA-DASLab → Unsloth → Gyro

Choisissez un paquet compatible. Pour les fichiers GGUF locaux, vérifiez le moteur autant que le format du fichier. Hakua sépare, pour chaque tour, l’autorisation de lire les notes de celle d’enregistrer un résumé. Laissez les deux désactivées pour un essai privé.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Résultats antérieurs

L’illustration date de 0.12.6. Cette version décrivait CUDA 13.5 et le streaming Engram Q8_0 de DeepSeek. Le graphique à deux GPU ci-dessous ne concerne que Qwen4. Ni l’un ni l’autre n’établit la vitesse ou la prise en charge matérielle de cette ligne de versions.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Aide et code source

Gardez le serveur sur 127.0.0.1 pour les clients OpenAI ou Anthropic locaux. Les licences des modèles sont distinctes.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
