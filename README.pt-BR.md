# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata é o fork para Windows do [Niko1221/Strata](https://github.com/Niko1221/Strata) para rodar modelos locais em chat, programação e fluxos com agentes, distribuindo especialistas MoE entre VRAM, RAM e SSD.

## Respeito e gratidão ao RustXNG

Registramos nosso mais profundo respeito e gratidão ao **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (e ao espelho no GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). Com 40 mecanismos de busca, circuit breakers por mecanismo, ranqueamento cruzado e APIs locais Content/MCP, o RustXNG viabiliza pesquisa web rápida e privada para agentes de IA locais sem chaves de API externas. O Hakua 0.8.15 inclui o **RustXNG v0.40.1** (compilado do GitLab, verificado por SHA-256, com código-fonte AGPL incluído).

## Como começar (v0.8.15)

Baixe o [instalador Windows x64](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) ou o [pacote offline](https://github.com/zapabob/Strata/releases/tag/v0.8.15). A versão 0.8.15 adiciona os quatro **sergiogmn Cyber GGUFs** ao lado dos quatro **Abiray Unbound v3.1 GSQ-RCO GGUFs**, oferece em **Configurações → Serving** o **guardião de entropia de loops (`STRATA_INK_LOOP_GUARD`)** e a **ortogonalização projetiva de produto interno zero (`STRATA_INK_OUTPUT_ORTHO`)** (`0,0%` de custo em prefill, `1,3 µs/token`, `0,0 KL` em tokens normais), e traz um otimizador Pareto inspirado no SakanaAI ShinkaEvolve. [Guia do Windows](docs/HAKUA_INSTALL.md) · [Modelos](docs/MODELS.md)

## Fluxos de trabalho e licenças

Ative habilidades `SKILL.md` em **Configurações → Ferramentas** ([Guia](docs/WORKFLOW_SKILLS.md)). Veja o [registro de versões](docs/HAKUA_RELEASE.md). O Hakua usa a [licença MIT](LICENSE) e o RustXNG usa AGPL-3.0-or-later.
