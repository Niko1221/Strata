# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata es la bifurcación para Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) para ejecutar modelos locales en chat, programación y agentes, distribuyendo expertos MoE entre VRAM, RAM y SSD.

## Respeto y gratitud hacia RustXNG

Expresamos nuestro más profundo respeto y agradecimiento a **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (y a su espejo en GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Su rápido motor de metabúsqueda en Rust con 40 motores, disyuntores por motor, clasificación cruzada y APIs locales Content/MCP permite que los agentes de IA locales busquen en la web sin claves API externas ni rastreo. Hakua 0.8.15 incluye **RustXNG v0.40.1** (compilado desde GitLab, verificado por SHA-256, con código fuente AGPL incluido).

## Primeros pasos (v0.8.15)

Descarga el [instalador de Windows x64](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) o el [paquete sin conexión](https://github.com/zapabob/Strata/releases/tag/v0.8.15). La versión 0.8.15 añade los cuatro **sergiogmn Cyber GGUF** junto con los cuatro **Abiray Unbound v3.1 GSQ-RCO GGUF**, incorpora en **Configuración → Serving** el **protector de entropía de bucles (`STRATA_INK_LOOP_GUARD`)** y la **ortogonalización proyectiva de producto interno cero (`STRATA_INK_OUTPUT_ORTHO`)** (`0,0 %` de sobrecarga en prefill, `1,3 µs/token`, `0,0 KL` en tokens normales), e incluye un optimizador Pareto inspirado en SakanaAI ShinkaEvolve. [Guía de Windows](docs/HAKUA_INSTALL.md) · [Modelos](docs/MODELS.md)

## Flujos de trabajo y licencias

Activa las habilidades `SKILL.md` en **Configuración → Herramientas** ([Guía](docs/WORKFLOW_SKILLS.md)). Consulta el [registro de versiones](docs/HAKUA_RELEASE.md). Hakua usa [licencia MIT](LICENSE) y RustXNG usa AGPL-3.0-or-later.
