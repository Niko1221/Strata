# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Esta versão incorpora o Strata 0.2.24. Ela oferece busca no espaço de trabalho, memória SQLite local e navegador visual. A memória e o navegador podem ser ativados separadamente. As conversas arquivadas são preservadas por padrão. O mecanismo CUDA inclui Hy4-Flash em GGUF e expansão do cache KV do Inkling.

Hakua / Strata é o fork para Windows do [Niko1221/Strata](https://github.com/Niko1221/Strata) para rodar modelos locais em chat, programação e fluxos com agentes, distribuindo especialistas MoE entre VRAM, RAM e SSD.

## Respeito e gratidão ao RustXNG

Registramos nosso mais profundo respeito e gratidão ao **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (e ao espelho no GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Com 40 mecanismos de busca, circuit breakers por mecanismo, ranqueamento cruzado e APIs locais Content/MCP, o RustXNG viabiliza pesquisa web rápida e privada para agentes de IA locais sem chaves de API externas. O Hakua 0.10.0 inclui o **RustXNG v0.40.1** (compilado do GitLab, verificado por SHA-256, com código-fonte AGPL incluído).

## Como começar (v0.10.0)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## Fluxos de trabalho e licenças

Ative habilidades `SKILL.md` em **Configurações → Ferramentas** ([Guia](docs/WORKFLOW_SKILLS.md)). Veja o [registro de versões](docs/HAKUA_RELEASE.md). O Hakua usa a [licença MIT](LICENSE) e o RustXNG usa AGPL-3.0-or-later.
