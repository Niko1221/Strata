# Hakua / Strata

**Versión:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · base upstream: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua es un fork de Strata para Windows con modelos locales, asignación multi-GPU y herramientas propias. Las compilaciones de Windows no están firmadas y se publican manualmente en GitHub Releases. No incluyen pesos de modelos.

## Novedades de v0.13.7

- **Integración de upstream v0.2.40:** la lista de catálogo, el selector de modelos y los ajustes avanzados del modo avanzado se fusionaron sin perder ninguna función de Hakua.
- **DeepSeek-V4.1-Flash-1214:** builds oficiales GSQ-RCO de 5 fragmentos `IQ1_S` (predeterminado), `IQ1_M` e `IQ2_XXS`, con DSpark-3, Engram y Vision.
- **Funciones de Hakua conservadas:** Muse-Glimmer MoE-4/QSA/Engram, herramientas de split DSV4.1 y Qwen4, RustXNG 1.2.0, Hakua Memory, speech.cpp + Irodori, roles de GPU y política de servicio.

## Instalación y verificación

- [Guía de instalación para Windows](docs/HAKUA_INSTALL.md) · [Lista de modelos](docs/MODELS.md) · [Notas de la versión](_docs/RELEASE_NOTES_v0.13.7.md)
- **Instalador de Windows sin firma:** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130.567.120 bytes, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) y [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS).
- Esta versión es **unsigned**. Verifica las descargas antes de ejecutarlas con `Get-FileHash -Algorithm SHA256` frente a `SHA256SUMS` y no omitas las advertencias de SmartScreen.
- Guarda una copia de los ajustes y chats antes de sobrescribir manualmente; los modelos y chats viven fuera de las carpetas del programa.

## Documentación

[Terminal](docs/TERMINAL_LAUNCH.md) · [Solución de problemas](docs/TROUBLESHOOTING.md) · [Instalación desde código](docs/SOURCE_INSTALL.md) · [Historial de versiones de Hakua](docs/HAKUA_RELEASE.md) · [Licencia MIT](LICENSE)
