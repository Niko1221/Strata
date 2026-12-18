# Hakua / Strata 0.13.0

> **A Hakua 0.13.0 foi publicada como uma versão manual para Windows x64, sem assinatura. O ZIP All-Engines tudo-em-um da 0.13.0 está em preparação.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Olá, sou a Hakua (はくあ), a guia de orelhas de gato desta variante do Strata com foco no Windows. Quer conversar localmente ou conectar um assistente de programação? Comece com um modelo que caiba na sua máquina.

## Windows x64 · apenas instalação manual (sem assinatura)

**A Hakua 0.13.0 foi publicada.** A [versão v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) traz o instalador para Windows x64 e o `SHA256SUMS`; os pacotes All-Engines da linha 0.12.7 estão em [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) e [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), e o pacote All-in-One da 0.13.0 em [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Os pacotes All-Engines tudo-em-um foram publicados.** v0.12.7a e v0.12.7b trazem os oito executáveis do motor (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) com o runtime CUDA 13.5; v0.13.0a é o All-in-One da 0.13.0 com o componente de motor 0.1.84, o instalador do aplicativo desktop e o ZIP portátil.

O que esta linha de versões traz:

- Control 0.8.2 com hakua-memory 0.5.1, a versão mais recente do PyPI (os escopos do Memory45 e o esquema Ebbinghaus que o harness lê não mudaram desde a 0.4.0).
- Irodori TTS para Windows v0.2.0, compilado a partir do código-fonte em `208be31a` com clang 22.1.8 (o worker responde ao protocolo JSONL 4).
- Um planejador de KV certificado nativo em `strata::plan`: planos inteiros só são aceitos quando `2 * joint bound` está abaixo da margem observada na tabela recalculada (as hipóteses das provas Lean `KVReload`). O caminho de produção do Qwen4 ainda busca todas as páginas selecionadas.
- Roteamento opcional de 16 especialistas de `research/moe-routing`: `moe_topk_select` e `moe_topk_denom` na configuração do modelo selecionam mais especialistas e podem dividir pelos primeiros N. O padrão continua com 8 selecionados, divididos por 8.
- Um motor CUDA 13.5 para Windows compilado sem ggml. O llama.cpp é usado apenas como oráculo externo nos testes, nunca vinculado ou copiado para o motor.
- Cobertura CUDA de `sm_70` a `sm_121`. A verificação varia por geração: `sm_70`, `sm_86`, `sm_120` e `sm_121` têm tabelas de seleção padrão medidas próprias, enquanto outras gerações executam o caminho compartilhado com muito menos medições. O motor Windows daqui é compilado para `sm_86` e `sm_120`.
- Uma varredura de kernels PQ2 (`engine/tests/pq2_sweep.py`, 9 layouts, 8 repetições cada, teste exato de postos sinalizados de Wilcoxon com correção de Holm). Na RTX 5060 Ti, o melhor layout, `2x8x1`, levou 98.9 us contra 214.7 us do `4x4x1` padrão. Na RTX 3080, o layout ajustado levou 91.0 us contra 114.0 us (p = 0.0078). Quatro layouts inválidos foram excluídos.
- Volta (V100): o CUDA 12 é o motor oficial. O CUDA 13.5 funciona apenas pelo contorno comunitário `volta-forever`, que não tem suporte (um relato de usuário, não reproduzido de forma independente).

A 0.13.0 é uma versão manual: as atualizações vêm da página de versões dela, não de um feed de atualização automática. O [guia de instalação do Hakua](docs/HAKUA_INSTALL.md) ainda descreve versões mais antigas.

Antes de instalar:

1. Use apenas o instalador ou o ZIP portátil da Hakua 0.13.0 para Windows x64. No PowerShell, substitua o nome de arquivo de exemplo em `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compare o SHA-256 completo com o valor publicado pela Hakua para esse arquivo. Pare se o valor estiver ausente ou for diferente.
2. Um hash correspondente não identifica o publicador. O instalador não tem assinatura Authenticode. Se o Microsoft Defender SmartScreen avisar, pare e verifique a origem. Não contorne o aviso.
3. Termine as solicitações ativas, encerre o Strata pela bandeja e pare os servidores incluídos. Faça backup das configurações e do histórico de conversas fora da pasta de instalação antes de atualizar manualmente.

Baixe os pesos dos modelos separadamente. Os instaladores originais para Windows, Linux e macOS são do Strata 0.2.32, não do Hakua.

## Aplicativo ou terminal?


[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projeto original · Strata 0.2.32](docs/INSTALL.md)

Com o Strata Terminal instalado, confira o plano antes de baixar qualquer coisa. Verifique a GPU, o espaço livre em disco e o tamanho do contexto. O último comando lista as conexões dos clientes; ele não inicia um servidor.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelos e memória

- [Projeto original](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Escolha um pacote compatível. Para arquivos GGUF locais, confira o motor além do formato do arquivo. O Hakua separa a permissão para ler notas da permissão para salvar um resumo a cada interação. Deixe as duas desativadas para um teste privado.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Trabalhos anteriores

A ilustração é da versão 0.12.6. Essa versão documentou CUDA 13.5 e a leitura em fluxo de Engram Q8_0 para DeepSeek. O gráfico com duas GPUs abaixo trata apenas do Qwen4. Nenhum dos dois comprova velocidade nem suporte de hardware para esta linha de versões.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ajuda e código-fonte

Mantenha o servidor em 127.0.0.1 para clientes locais compatíveis com OpenAI ou Anthropic. As licenças dos modelos são separadas.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
