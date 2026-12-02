<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.1" width="900">
</p>

# Hakua / Strata 0.10.1

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · **Português** · [Polski](README.pl.md)

**Novidades na 0.10.1:** Gerencie `SOUL.md` e `MEMORY.md` em **Configurações → Contexto e memória → Documentos de memória** (arraste e solte, revise o rascunho, até 64 KiB UTF-8 cada e até 4.000 caracteres cada para chats e agentes locais) e habilite por turno a leitura da memória de agente de um espaço de trabalho no chat do Hakua.

Esta versão mantém o Strata 0.2.24 (busca no espaço de trabalho, memória SQLite local, navegador visual e conversas arquivadas preservadas por padrão) além do motor CUDA 0.9.0 (Hy4-Flash GGUF e cache KV do Inkling).

Hakua / Strata é o fork para Windows do [Niko1221/Strata](https://github.com/Niko1221/Strata) para rodar modelos locais em chat, programação e fluxos com agentes, distribuindo especialistas MoE entre VRAM, RAM e SSD.

## Respeito e gratidão ao RustXNG

Registramos nosso mais profundo respeito e gratidão ao **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (e ao espelho no GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Com 40 mecanismos de busca, circuit breakers por mecanismo, ranqueamento cruzado e APIs locais Content/MCP, o RustXNG viabiliza pesquisa web rápida e privada para agentes de IA locais sem chaves de API externas. O Hakua 0.10.1 inclui o **RustXNG v0.40.1** (compilado do GitLab, verificado por SHA-256, com código-fonte AGPL incluído).

## Como começar (v0.10.1)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.1/Strata-0.10.1-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.1) · [Windows](docs/HAKUA_INSTALL.md)

## Fluxos de trabalho e licenças

Ative habilidades `SKILL.md` em **Configurações → Ferramentas** ([Guia](docs/WORKFLOW_SKILLS.md)). Veja o [registro de versões](docs/HAKUA_RELEASE.md). O Hakua usa a [licença MIT](LICENSE) e o RustXNG usa AGPL-3.0-or-later.
