# Hakua / Strata 0.12.7

> **Version candidate à l’intégration, non publiée. Aucun téléchargement ni résultat de mesure pour la 0.12.7 ici.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Bonjour, je suis Hakua (はくあ), votre guide aux oreilles de chat. Cette variante de Strata vise surtout Windows. Pour discuter en local ou connecter une aide à la programmation, choisissez d’abord un modèle adapté à la mémoire disponible.

## Application ou terminal ?

Sous Windows x64, suivez le guide Hakua de votre version. Avant la mise à jour, quittez l’application depuis la zone de notification et vérifiez la somme SHA-256 du programme d’installation. Téléchargez les poids séparément. Les paquets Windows, Linux et macOS du guide d’origine concernent Strata 0.2.32, pas Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projet d’origine · Strata 0.2.32](docs/INSTALL.md)

Si Strata Terminal est installé, consultez le plan avant tout téléchargement : GPU, espace libre et longueur du contexte. La dernière commande indique les connexions possibles sans démarrer le serveur.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modèles et mémoire

- [Projet d’origine](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Choisissez un paquet compatible. Pour un fichier GGUF local, vérifiez aussi le moteur. À chaque tour, Hakua distingue la lecture des notes de l’enregistrement du résumé. Pour un essai privé, désactivez les deux.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Résultats antérieurs

L’illustration vient de la version 0.12.6, qui documentait CUDA 13.5 et la lecture en flux d’Engram Q8_0 pour DeepSeek. Le graphique à deux GPU concerne uniquement Qwen4. Rien de cela ne garantit les performances ni la compatibilité matérielle de cette version candidate.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Aide et code source

Pour les clients locaux compatibles avec OpenAI ou Anthropic, limitez le serveur à 127.0.0.1. Les modèles ont leurs propres licences.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
