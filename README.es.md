# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Esta versión integra Strata 0.2.24. Incorpora búsqueda en el espacio de trabajo, memoria local SQLite y un navegador visual. La memoria y el navegador se activan por separado. Los chats archivados se conservan de forma predeterminada. El motor CUDA admite Hy4-Flash en formato GGUF y la ampliación de la caché KV de Inkling.

Hakua / Strata es la bifurcación para Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) para ejecutar modelos locales en chat, programación y agentes, distribuyendo expertos MoE entre VRAM, RAM y SSD.

## Respeto y gratitud hacia RustXNG

Expresamos nuestro más profundo respeto y agradecimiento a **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (y a su espejo en GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Su rápido motor de metabúsqueda en Rust con 40 motores, disyuntores por motor, clasificación cruzada y APIs locales Content/MCP permite que los agentes de IA locales busquen en la web sin claves API externas ni rastreo. Hakua 0.10.0 incluye **RustXNG v0.40.1** (compilado desde GitLab, verificado por SHA-256, con código fuente AGPL incluido).

## Primeros pasos (v0.10.0)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## Flujos de trabajo y licencias

Activa las habilidades `SKILL.md` en **Configuración → Herramientas** ([Guía](docs/WORKFLOW_SKILLS.md)). Consulta el [registro de versiones](docs/HAKUA_RELEASE.md). Hakua usa [licencia MIT](LICENSE) y RustXNG usa AGPL-3.0-or-later.
