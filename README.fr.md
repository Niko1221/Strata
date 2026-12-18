# Hakua / Strata 0.13.0

> **Hakua 0.13.0 est publiée comme version manuelle non signée pour Windows x64, et le paquet tout-en-un All-Engines 0.13.0a est publié lui aussi.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Bonjour, je suis Hakua (はくあ), votre guide aux oreilles de chat. Cette variante de Strata vise surtout Windows. Pour discuter en local ou connecter une aide à la programmation, commencez par un modèle adapté à votre machine.

## Windows x64 · installation manuelle uniquement (non signée)

**Hakua 0.13.0 est publiée.** La [version 0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) contient le programme d’installation Windows x64 et `SHA256SUMS` ; les paquets All-Engines de la ligne 0.12.7 sont sur [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) et [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), et le paquet All-in-One 0.13.0 sur [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Les paquets tout-en-un All-Engines sont publiés.** v0.12.7a et v0.12.7b contiennent les huit exécutables du moteur (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) avec l’environnement d’exécution CUDA 13.5 ; v0.13.0a est l’All-in-One 0.13.0 avec le composant moteur 0.1.84, le programme d’installation de l’application de bureau et le ZIP portable.

Ce que contient cette ligne de version :

- Control 0.8.2 avec hakua-memory 0.5.1, la dernière version publiée sur PyPI (les portées Memory45 et le schéma Ebbinghaus lus par le harnais sont inchangés depuis la 0.4.0).
- Irodori TTS pour Windows v0.2.0, compilé depuis les sources à `208be31a` avec clang 22.1.8 (le worker répond au protocole JSONL 4).
- Un planificateur KV certifié natif dans `strata::plan` : les plans entiers ne sont acceptés que si `2 * joint bound` reste sous la marge observée sur la table recalculée (les hypothèses des preuves Lean `KVReload`). Le chemin Qwen4 de production récupère encore chaque page sélectionnée.
- Un routage optionnel à 16 experts venu de `research/moe-routing` : `moe_topk_select` et `moe_topk_denom` dans la configuration du modèle sélectionnent plus d’experts et peuvent diviser par les N premiers. La valeur par défaut reste 8 experts sélectionnés, divisés par 8.
- Un moteur Windows CUDA 13.5 compilé sans ggml. llama.cpp n’est utilisé que comme oracle externe dans les tests, jamais lié ni copié dans le moteur.
- Une couverture CUDA de `sm_70` à `sm_121`. La vérification dépend de la génération : `sm_70`, `sm_86`, `sm_120` et `sm_121` ont leurs propres tables de commutation par défaut mesurées, tandis que les autres générations passent par le chemin partagé avec bien moins de mesures. Le moteur Windows de cette version est compilé pour `sm_86` et `sm_120`.
- Un balayage du noyau PQ2 (`engine/tests/pq2_sweep.py`, 9 dispositions, 8 répétitions chacune, test exact de Wilcoxon des rangs signés avec correction de Holm). Sur la RTX 5060 Ti, la meilleure disposition, `2x8x1`, a pris 98.9 us contre 214.7 us pour la disposition par défaut `4x4x1`. Sur la RTX 3080, la disposition réglée a pris 91.0 us contre 114.0 us (p = 0.0078). Quatre dispositions invalides ont été exclues.
- Volta (V100) : CUDA 12 est le moteur officiel. CUDA 13.5 ne fonctionne que par le contournement communautaire `volta-forever`, non pris en charge (un signalement d’utilisateur, non reproduit indépendamment).

La 0.13.0 est une version manuelle : les mises à jour viennent de sa page de version, pas d’un flux de mise à jour automatique. Le [guide d’installation Hakua](docs/HAKUA_INSTALL.md) décrit encore des versions plus anciennes.

Avant l’installation :

1. N’utilisez que le programme d’installation Windows x64 ou le ZIP portable de Hakua 0.13.0. Dans PowerShell, remplacez le nom de fichier d’exemple dans `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Comparez la somme SHA-256 complète avec la valeur publiée par Hakua pour ce fichier. Arrêtez-vous si la valeur manque ou diffère.
2. Une somme identique ne prouve pas l’identité de l’éditeur. Le programme d’installation n’a pas de signature Authenticode. Si Microsoft Defender SmartScreen vous avertit, arrêtez-vous et vérifiez la source. Ne contournez pas l’avertissement.
3. Terminez les requêtes en cours, quittez Strata depuis la zone de notification et arrêtez les serveurs intégrés. Sauvegardez les réglages et l’historique des conversations hors du dossier d’installation avant une mise à jour manuelle.

Téléchargez les poids des modèles séparément. Les programmes d’installation Windows, Linux et macOS du projet d’origine concernent Strata 0.2.32, pas Hakua.

## Application ou terminal ?


[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projet d’origine · Strata 0.2.32](docs/INSTALL.md)

Si Strata Terminal est installé, consultez le plan avant tout téléchargement. Vérifiez le GPU, l’espace disque libre et la taille du contexte. La dernière commande liste les connexions des clients ; elle ne démarre pas de serveur.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modèles et mémoire

- [Projet d’origine](docs/MODELS.md) : Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md) : ISTA-DASLab → Unsloth → Gyro

Choisissez un paquet compatible. Pour les fichiers GGUF locaux, vérifiez le moteur autant que le format de fichier. À chaque tour, Hakua sépare l’autorisation de lire les notes de celle d’enregistrer un résumé. Pour un essai privé, désactivez les deux.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Résultats antérieurs

L’illustration date de la version 0.12.6. Cette version documentait CUDA 13.5 et la lecture en flux d’Engram Q8_0 pour DeepSeek. Le graphique à deux GPU ci-dessous concerne uniquement Qwen4. Rien de cela n’établit la vitesse ni la compatibilité matérielle de cette ligne de version.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Aide et code source

Pour les clients OpenAI ou Anthropic locaux, gardez le serveur sur 127.0.0.1. Les modèles ont leurs propres licences.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
