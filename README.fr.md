<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.1" width="900">
</p>

# Hakua / Strata 0.10.1

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · **Français** · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Nouveautés 0.10.1 :** Gérez vos fichiers privés `SOUL.md` et `MEMORY.md` dans **Paramètres → Contexte et mémoire → Documents de mémoire** (glisser-déposer, prévisualisation, jusqu’à 64 Kio UTF-8 chacun, jusqu’à 4 000 caractères transmis aux chats et agents locaux) et autorisez tour par tour la lecture ciblée de la mémoire d’agent d’un espace de travail depuis le chat Hakua.

Cette version reprend Strata 0.2.24 (recherche dans l’espace de travail, mémoire SQLite locale, navigateur visuel, discussions archivées conservées par défaut) et le moteur CUDA 0.9.0 (Hy4-Flash GGUF et cache KV Inkling).

Hakua / Strata est la branche Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) pour exécuter des modèles locaux en chat, programmation et tâches d’agent, avec répartition des experts MoE entre VRAM, RAM et SSD.

## Respect et gratitude envers RustXNG

Nous exprimons tout notre respect et notre profonde gratitude à **[RustXNG](https://github.com/RustXNG/RustXNG)** par **sahenjp** (ainsi qu’à son miroir GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Grâce à ses 40 moteurs de recherche, ses disjoncteurs par moteur, son classement croisé et ses API locales Content/MCP, RustXNG offre aux agents IA locaux une recherche web rapide et respectueuse de la vie privée sans clé API externe. Hakua 0.10.1 intègre **RustXNG v0.40.1** (compilé depuis le miroir GitLab, vérifié par SHA-256, avec code source AGPL inclus).

## Premiers pas (v0.10.1)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.1/Strata-0.10.1-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.1) · [Windows](docs/HAKUA_INSTALL.md)

## Procédures et licences

Activez la recherche de compétences `SKILL.md` dans **Paramètres → Outils** ([Guide](docs/WORKFLOW_SKILLS.md)). Consultez la [fiche de version](docs/HAKUA_RELEASE.md). Hakua est sous [licence MIT](LICENSE) ; RustXNG est sous AGPL-3.0-or-later.
