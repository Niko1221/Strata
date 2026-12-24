# Hakua / Strata

**Version :** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · base amont : [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua est un fork de Strata pour Windows avec des modèles locaux, la répartition multi-GPU et des outils dédiés. Les builds Windows non signés sont distribués manuellement via GitHub Releases. Les poids des modèles ne sont pas inclus.

## Nouveautés de la v0.13.7

- **Intégration de l'amont v0.2.40 :** la liste du catalogue, le sélecteur de modèles et les réglages avancés du mode avancé sont fusionnés sans perdre aucune fonction de Hakua.
- **DeepSeek-V4.1-Flash-1214 :** builds officiels GSQ-RCO en 5 fragments `IQ1_S` (par défaut), `IQ1_M` et `IQ2_XXS`, avec DSpark-3, Engram et Vision.
- **Fonctions Hakua conservées :** Muse-Glimmer MoE-4/QSA/Engram, outils de découpe DSV4.1 et Qwen4, RustXNG 1.2.0, Hakua Memory, speech.cpp + Irodori, rôles GPU et politique de service.

## Installation et vérification

- [Guide d'installation Windows](docs/HAKUA_INSTALL.md) · [Liste des modèles](docs/MODELS.md) · [Notes de version](_docs/RELEASE_NOTES_v0.13.7.md)
- **Installateur Windows non signé :** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130 567 120 octets, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) et [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS).
- Cette version est **non signée**. Vérifiez les téléchargements avec `Get-FileHash -Algorithm SHA256` par rapport à `SHA256SUMS` et ne contournez pas les avertissements SmartScreen.
- Sauvegardez les réglages et les conversations avant un écrasement manuel ; les modèles et les chats sont stockés hors des dossiers du programme.

## Documentation

[Terminal](docs/TERMINAL_LAUNCH.md) · [Dépannage](docs/TROUBLESHOOTING.md) · [Installation depuis les sources](docs/SOURCE_INSTALL.md) · [Historique des versions Hakua](docs/HAKUA_RELEASE.md) · [Licence MIT](LICENSE)
