# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Cette version intègre Strata 0.2.24. Elle ajoute la recherche dans l’espace de travail, la mémoire SQLite locale et le navigateur visuel. La mémoire et le navigateur s’activent séparément. Les discussions archivées sont conservées par défaut. Le moteur CUDA prend en charge Hy4-Flash au format GGUF et le cache KV extensible d’Inkling.

Hakua / Strata est la branche Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) pour exécuter des modèles locaux en chat, programmation et tâches d’agent, avec répartition des experts MoE entre VRAM, RAM et SSD.

## Respect et gratitude envers RustXNG

Nous exprimons tout notre respect et notre profonde gratitude à **[RustXNG](https://github.com/RustXNG/RustXNG)** par **sahenjp** (ainsi qu’à son miroir GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Grâce à ses 40 moteurs de recherche, ses disjoncteurs par moteur, son classement croisé et ses API locales Content/MCP, RustXNG offre aux agents IA locaux une recherche web rapide et respectueuse de la vie privée sans clé API externe. Hakua 0.10.0 intègre **RustXNG v0.40.1** (compilé depuis le miroir GitLab, vérifié par SHA-256, avec code source AGPL inclus).

## Premiers pas (v0.10.0)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## Procédures et licences

Activez la recherche de compétences `SKILL.md` dans **Paramètres → Outils** ([Guide](docs/WORKFLOW_SKILLS.md)). Consultez la [fiche de version](docs/HAKUA_RELEASE.md). Hakua est sous [licence MIT](LICENSE) ; RustXNG est sous AGPL-3.0-or-later.
