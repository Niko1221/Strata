# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata est la branche Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) pour exécuter des modèles locaux en chat, programmation et tâches d’agent, avec répartition des experts MoE entre VRAM, RAM et SSD.

## Respect et gratitude envers RustXNG

Nous exprimons tout notre respect et notre profonde gratitude à **[RustXNG](https://github.com/RustXNG/RustXNG)** par **sahenjp** (ainsi qu’à son miroir GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Grâce à ses 40 moteurs de recherche, ses disjoncteurs par moteur, son classement croisé et ses API locales Content/MCP, RustXNG offre aux agents IA locaux une recherche web rapide et respectueuse de la vie privée sans clé API externe. Hakua 0.8.15 intègre **RustXNG v0.40.1** (compilé depuis le miroir GitLab, vérifié par SHA-256, avec code source AGPL inclus).

## Premiers pas (v0.8.15)

Téléchargez l’[installateur Windows x64](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) ou le [pack hors ligne](https://github.com/zapabob/Strata/releases/tag/v0.8.15). La version 0.8.15 ajoute les quatre **sergiogmn Cyber GGUF** aux côtés des quatre **Abiray Unbound v3.1 GSQ-RCO GGUF**, intègre dans **Paramètres → Serving** le **garde-fou d’entropie de boucle (`STRATA_INK_LOOP_GUARD`)** et l’**orthogonalisation projective à produit scalaire nul (`STRATA_INK_OUTPUT_ORTHO`)** (`0,0 %` de surcoût prefill, `1,3 µs/token`, `0,0 KL` sur les tokens normaux), ainsi qu’un optimiseur Pareto inspiré de SakanaAI ShinkaEvolve. [Guide Windows](docs/HAKUA_INSTALL.md) · [Documentation des modèles](docs/MODELS.md)

## Procédures et licences

Activez la recherche de compétences `SKILL.md` dans **Paramètres → Outils** ([Guide](docs/WORKFLOW_SKILLS.md)). Consultez la [fiche de version](docs/HAKUA_RELEASE.md). Hakua est sous [licence MIT](LICENSE) ; RustXNG est sous AGPL-3.0-or-later.
