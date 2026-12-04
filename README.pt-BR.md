<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · **Português** · [Polski](README.pl.md)

**Novidades na 0.10.4:**
- **Sobreinstalação verificada (re-cut 0.10.4):** o instalador e o pacote offline foram reconstruídos a partir das mesmas fontes verificadas da 0.10.3 (sem alterações no código do produto); a sobreinstalação local `0.10.2 → 0.10.4` foi concluída com sucesso (componente `0.10.4-windows-x86_64-cuda-cuda13` verificado por SHA-256, autoteste aprovado, perfis preservados). Encerre o Strata pela bandeja antes de atualizar.
- **Roteamento nativo denso `PTQ1_0`:** o host encaminha modelos densos `PTQ1_0` (ex.: `Offrail-27B-12G.gguf`) pelo caminho nativo Q38 em vez do PrismML; o Control aceita `PTQ1_0` nos CODECS densos.
- **Pacote do motor CUDA 13.5 (`0.10.4`):** inclui `--loop-adapter`, `--loop-passes` e `--loop-cd-omega` compilados e verificados com `PATH=C:\Windows\System32` isolado.
- **Motor Q38 Dense (`qwen35`):** suporte multi-arquitetura para **RTX 3080 (`SM 8.6`)** + **RTX 5060 Ti (`SM 12.0`)**, suporte nativo a PrismML **`PTQ1_0`** (`type=143`, ex. `Offrail-27B-12G.gguf`) e modo opcional `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, `Add+RMSNorm+Q8_1` fundido, FA4 `exp2f` GQA e heurística evolutiva inspirada em RH ajustada empiricamente na RTX 5060 Ti + RTX 3080 — heurística empírica, não garantia de teoria dos números; quando desativado, o caminho padrão permanece idêntico byte a byte).
- **Integridade de armazenamento Inkling MoE e configuração:** `InkColdStore` rejeita leituras truncadas e propaga falhas de E/S por `ink_hybrid.cuh`; o host encaminha `STRATA_INK_SCRATCH_DIRS` e preserva `user_args`.
- **Medido vs pendente:** microbenchmarks de kernels CUDA 13.5 isolados (não geração E2E de modelo completo, `_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) verificados — **RTX 3080 (`SM 8.6`)**: `PQ2_0` `__dp4a` **1.29×**, `PTQ1_0` **1.04×**, `GQA` Split-K **22.75×**, proxy de camada **4.00×**; **RTX 5060 Ti (`SM 12.0`)**: `Add+RMS+Q8_1` **2.08×**, `PTQ1_0` **1.03×**, `GQA` Split-K+`exp2f` **17.28×**, proxy de camada **3.25×**. Encaminhamento do host (`2/2`) e integridade do `InkColdStore` (`0` falhas) verificados; a geração E2E no `Offrail-27B-12G.gguf` e os hashes SHA-256 finais da 0.10.4 estão registrados no [registro de versões](docs/HAKUA_RELEASE.md).

Esta versão mantém os documentos `SOUL.md` e `MEMORY.md`, a leitura por turno da memória de agente por espaço de trabalho, o Strata 0.2.24, Control `0.7.2` e CUDA `0.9.0`. Hakua / Strata é o fork para Windows do [Niko1221/Strata](https://github.com/Niko1221/Strata).

## Respeito e gratidão ao RustXNG

Registramos nosso mais profundo respeito e gratidão ao **[RustXNG](https://github.com/RustXNG/RustXNG)** de **sahenjp** (e ao espelho no GitLab **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**, AGPL-3.0-or-later). O Hakua 0.10.4 inclui o **RustXNG v0.40.1** (verificado por SHA-256, com código-fonte AGPL incluído) para pesquisa web local sem chaves de API externas.

## Como começar (v0.10.4)

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## Fluxos de trabalho e licenças

Ative habilidades `SKILL.md` em **Configurações → Ferramentas** ([Guia](docs/WORKFLOW_SKILLS.md)). Veja o [registro de versões](docs/HAKUA_RELEASE.md). O Hakua usa a [licença MIT](LICENSE) e o RustXNG usa AGPL-3.0-or-later.
