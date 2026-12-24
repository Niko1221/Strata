# Hakua / Strata

**Versão:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · base upstream: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) (`715c2c3b1`) · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua é um fork do Strata para Windows com modelos locais, distribuição multi-GPU e ferramentas próprias. As compilações do Windows não são assinadas e são publicadas manualmente no GitHub Releases. Os pesos dos modelos não são incluídos.

## Novidades da v0.13.7

- **Mesclagem do upstream v0.2.40:** lista do catálogo, seletor de modelos e configurações avançadas do modo avançado foram integrados sem perder nenhum recurso do Hakua.
- **DeepSeek-V4.1-Flash-1214:** builds oficiais GSQ-RCO em 5 fragmentos `IQ1_S` (padrão), `IQ1_M` e `IQ2_XXS`, com DSpark-3, Engram e Vision.
- **Recursos do Hakua preservados:** Muse-Glimmer MoE-4/QSA/Engram, ferramentas de divisão DSV4.1 e Qwen4, RustXNG 1.2.0, Hakua Memory, speech.cpp + Irodori, funções de GPU e política de serviço.

## Instalação e verificação

- [Guia de instalação para Windows](docs/HAKUA_INSTALL.md) · [Lista de modelos](docs/MODELS.md) · [Notas da versão](_docs/RELEASE_NOTES_v0.13.7.md)
- **Instalador do Windows não assinado:** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe) (NSIS 3.13, 130.567.120 bytes, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) e [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS).
- Esta versão é **não assinada**. Verifique os downloads antes de executar com `Get-FileHash -Algorithm SHA256` contra o `SHA256SUMS` e não ignore avisos do SmartScreen.
- Faça backup das configurações e conversas antes de sobrescrever manualmente; modelos e conversas ficam fora das pastas do programa.

## Documentação

[Terminal](docs/TERMINAL_LAUNCH.md) · [Solução de problemas](docs/TROUBLESHOOTING.md) · [Instalação pelo código-fonte](docs/SOURCE_INSTALL.md) · [Histórico de versões do Hakua](docs/HAKUA_RELEASE.md) · [Licença MIT](LICENSE)
