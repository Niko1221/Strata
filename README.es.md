<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.1" width="900">
</p>

# Hakua / Strata 0.10.1

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **Español** · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Novedades en 0.10.1:** Gestiona `SOUL.md` y `MEMORY.md` desde **Configuración → Contexto y memoria → Documentos de memoria** (arrastrar y soltar, revisar borrador, hasta 64 KiB UTF-8 por archivo y hasta 4.000 caracteres por archivo en chats y agentes locales), y permite por turno la lectura de notas de un espacio de trabajo desde la memoria del agente en el chat de Hakua.

Esta versión mantiene Strata 0.2.24 (búsqueda en el espacio de trabajo, memoria local SQLite, navegador visual y chats archivados conservados por defecto) junto con el motor CUDA 0.9.0 (Hy4-Flash GGUF y caché KV de Inkling).

Hakua / Strata es la bifurcación para Windows de [Niko1221/Strata](https://github.com/Niko1221/Strata) para ejecutar modelos locales en chat, programación y agentes, distribuyendo expertos MoE entre VRAM, RAM y SSD.

## Respeto y gratitud hacia RustXNG

Expresamos nuestro más profundo respeto y agradecimiento a **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (y a su espejo en GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Su rápido motor de metabúsqueda en Rust con 40 motores, disyuntores por motor, clasificación cruzada y APIs locales Content/MCP permite que los agentes de IA locales busquen en la web sin claves API externas ni rastreo. Hakua 0.10.1 incluye **RustXNG v0.40.1** (compilado desde GitLab, verificado por SHA-256, con código fuente AGPL incluido).

## Primeros pasos (v0.10.1)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.1/Strata-0.10.1-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.1) · [Windows](docs/HAKUA_INSTALL.md)

## Flujos de trabajo y licencias

Activa las habilidades `SKILL.md` en **Configuración → Herramientas** ([Guía](docs/WORKFLOW_SKILLS.md)). Consulta el [registro de versiones](docs/HAKUA_RELEASE.md). Hakua usa [licencia MIT](LICENSE) y RustXNG usa AGPL-3.0-or-later.
