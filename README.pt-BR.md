# Hakua / Strata

> A versão de teste `Strata-0.13.6a-windows-x64-setup.exe` para Windows ainda não foi publicada.

> **Release:** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b) (Control) · [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · Detalhes: [English](README.md) / [日本語](README.ja.md)

> **A Hakua 0.13.0 foi publicada como uma versão manual para Windows x64, sem assinatura, e o pacote All-Engines tudo-em-um 0.13.0a também.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Olá, sou a Hakua (はくあ), a guia de orelhas de gato desta variante do Strata com foco no Windows. Quer conversar localmente ou conectar um assistente de programação? Comece com um modelo que caiba na sua máquina.


### Novidades da v0.13.5 (paridade oráculo do runner universal + reconstrução da engine unificada)
- **Runner GGUF universal puramente nativo (C11 multi-ISA + C++20 + CUDA 13.5)**: Transformers Dense/MoE, QSA, Mamba-2 e **camadas híbridas GDN (Gated DeltaNet)**, os 27 formatos de quantização GGUF (I/K-quants mistos GSQ-RCO, MXFP4, NVFP4, TQ1_0/TQ2_0) com **zero dependências de llama.cpp**. Despacho ISA em tempo de execução AVX-512 / AVX2+FMA+F16C / escalar, além das ferramentas de oráculo `--dump-logits` / `--dump-hidden`.
- **Paridade de oráculo de logits com llama.cpp v1.2.0 alcançada**: o híbrido Qwen3.5-2B (18 camadas GDN + 6 de atenção com porta, Q8_0) atinge **correlação 0,9998 com logits argmax idênticos** («The capital of France is» → « Paris»), Pythia-70m gptneox/Q2_K **correlação 1,00000**, e paridade ISA AVX2↔escalar com Jaccard top-100 de 1,000 no mesmo binário.
- **Correção do fluxo de camadas post_attention_norm**: a norma pós-atenção agora normaliza a soma residual (a entrada do FFN), conforme a semântica de llama.cpp / Strata-q36 — antes envolvia o delta do mixer, quebrando toda arquitetura com pós-norm (família qwen35).
- **Engine unificada de 11 famílias reconstruída do código-fonte**: `strata --families` informa `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1 (dsv41) retorna ao build CUDA 13.5 (`86;120a`).
- **Física medida do Muse-Glimmer Top-2**: o planejador Roofline reequilibra automaticamente a divisão de camadas entre GPUs (19/33 → 26/26 para 760+448 GB/s), alcançando **45,5 tok/s de decodificação** com o roteador Top-2 com qualidade garantida — além do teto de banda densa 4/4 de ~37 tok/s.


## Windows x64 · apenas instalação manual (sem assinatura)

**A Hakua 0.13.0 foi publicada.** A [versão v0.13.0](https://github.com/zapabob/Strata/releases/tag/v0.13.0) traz o instalador para Windows x64 e o `SHA256SUMS`; os pacotes All-Engines da linha 0.12.7 estão em [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) e [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), e o pacote All-in-One da 0.13.0 em [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**Os pacotes All-Engines tudo-em-um foram publicados.** v0.12.7a e v0.12.7b trazem os executáveis do motor com o runtime CUDA 13.5; v0.13.0a é o All-in-One da 0.13.0 com o componente de motor 0.1.84, o instalador do aplicativo desktop e o ZIP portátil.

O que esta versão adiciona:

- **Um motor para todas as famílias.** `strata.exe --families` imprime `qwen4exp qwen35moe nemochonk muse-glimmer`. NemoChonk e Muse-Glimmer são despachados dentro deste único motor; o executável separado `strata-nemochonk` não existe mais.
- **Muse-Glimmer 1.5 30B.** Uma nova família: 52 blocos, 6656 ocultos, 32 cabeças de consulta e 2 de KV com tamanho de cabeça 128, RoPE 500000, três camadas de janela deslizante (janela 2048) para cada camada de atenção completa, e logits com limite suave. No pequeno modelo de teste, o forward CUDA (C++20, CUDA 13.5) concorda com a referência de CPU: pior diferença relativa de logits 2.74e-09 na RTX 5060 Ti (sm_120) e 2.79e-09 na RTX 3080 (sm_86). As matrizes quantizadas ficam nos seus blocos GGUF via `iq_mmvq`: 0.00303 de pior diferença relativa no fixture Q8_0/Q5_K, nas duas placas. Um modelo Q4_K real de 15.69 GB rodou nas duas placas.
- **Modelos grandes em placas menores.** Muse-Glimmer e NemoChonk distribuem os pesos entre VRAM, RAM fixada, RAM e um arquivo de transbordo em NVMe. `--print-placement` mostra a tabela de decisão: matrizes, bytes, custo por GiB e milissegundos modelados por token para cada nível. O planejador do NemoChonk também precifica uma via de CPU. Os preços vêm de custos medidos por nível: 25 GB/s por PCIe, 6 GB/s para uma leitura sequencial de NVMe, e uma via de especialistas em CPU medida em 19.1 s de espera por token enquanto as cópias rodam.
- **Um planejador de primeiro carregamento.** O planejador de mochila compartilhado escolhe uma colocação uma vez e a salva em `knapsack_profile.bin` ao lado do modelo. Os carregamentos seguintes a leem de volta; `STRATA_KNAPSACK_REFRESH=1` a recalcula.
- **Pesos MXFP4.** Os kernels CUDA de quantização leem o tipo 39 do ggml (MXFP4), com um caminho de software para placas RTX 30. O teste de paridade encontrou 0 valores ruins na RTX 5060 Ti e na RTX 3080, e a desquantização é exata bit a bit para todos os 256 bytes de expoente E8M0.
- **Ferramentas para arquivos de modelos.** Os divisores GGUF em streaming cortam arquivos DSV41 em partes trunk, Engram e MTP (retomáveis) e arquivos NemoChonk em partes dense, experts, shared, MTP e DFlash2; `--delete-consumed` remove um fragmento quando todos os seus bytes foram gravados. Um expertificador denso-para-MoE exato transforma os blocos feed-forward de um GGUF denso em pilhas de especialistas para a colocação.
- **Encontrar modelos.** `strata models remote` e o diálogo "Browse HF Hub" da tela Models listam repositórios GGUF do Hugging Face que o motor consegue executar. Nada é baixado; a lista fica em cache.

Também nesta linha:

- Control 0.8.2 com hakua-memory 0.5.1, a versão mais recente do PyPI (os escopos do Memory45 e o esquema Ebbinghaus que o harness lê não mudaram desde a 0.4.0).
- Irodori TTS para Windows v0.2.0, compilado a partir do código-fonte em `208be31a` com clang 22.1.8 (o worker responde ao protocolo JSONL 4).
- O planejador de KV certificado em `strata::plan`: um plano só é aceito quando `2 * joint bound` está abaixo da margem observada na tabela recalculada (as hipóteses das provas Lean `KVReload`). O caminho de produção do Qwen4 ainda busca todas as páginas selecionadas.
- Roteamento opcional de 16 especialistas de `research/moe-routing`: `moe_topk_select` e `moe_topk_denom` na configuração do modelo selecionam mais especialistas e podem dividir pelos primeiros N. O padrão continua com 8 selecionados, divididos por 8.
- Um motor CUDA 13.5 para Windows compilado sem ggml. O llama.cpp é usado apenas como oráculo externo nos testes, nunca vinculado ou copiado para o motor. Ele cobre de `sm_70` a `sm_121`: `sm_70`, `sm_86`, `sm_120` e `sm_121` têm tabelas de seleção padrão medidas próprias, e este motor Windows é compilado para `sm_86` e `sm_120`. Na varredura PQ2 (9 layouts, 8 repetições cada, teste exato de postos sinalizados de Wilcoxon com correção de Holm), o melhor layout `2x8x1` levou 98.9 us na RTX 5060 Ti contra 214.7 us do padrão `4x4x1`, e 91.0 us contra 114.0 us na RTX 3080 (p = 0.0078); quatro layouts inválidos foram excluídos.
- Volta (V100): o CUDA 12 é o motor oficial. O CUDA 13.5 funciona apenas pelo contorno comunitário `volta-forever`, que não tem suporte (um relato de usuário, não reproduzido de forma independente).

A 0.13.0 é uma versão manual: as atualizações vêm da página de versões dela, não de um feed de atualização automática. O [guia de instalação do Hakua](docs/HAKUA_INSTALL.md) ainda descreve versões mais antigas.

Antes de instalar:

1. Use apenas o instalador ou o ZIP portátil da Hakua 0.13.0 para Windows x64. No PowerShell, substitua o nome de arquivo de exemplo em `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compare o SHA-256 completo com o valor publicado pela Hakua para esse arquivo. Pare se o valor estiver ausente ou for diferente.
2. Um hash correspondente não identifica o publicador. O instalador não tem assinatura Authenticode. Se o Microsoft Defender SmartScreen avisar, pare e verifique a origem. Não contorne o aviso.
3. Termine as solicitações ativas, encerre o Strata pela bandeja e pare os servidores incluídos. Faça backup das configurações e do histórico de conversas fora da pasta de instalação antes de atualizar manualmente.

Baixe os pesos dos modelos separadamente. Os instaladores do projeto original para Windows, Linux e macOS são do Strata 0.2.34, não do Hakua.

## Aplicativo ou terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projeto original · Strata 0.2.34](docs/INSTALL.md)

Com o Strata Terminal instalado, confira o plano antes de baixar qualquer coisa. Verifique a GPU, o espaço livre em disco e o tamanho do contexto. O último comando lista as conexões dos clientes; ele não inicia um servidor.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelos e memória

- [Projeto original](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Escolha um pacote compatível. Para arquivos GGUF locais, confira o motor além do formato do arquivo. A Hakua separa a permissão para ler notas da permissão para salvar um resumo em cada turno. Deixe as duas desligadas para um teste privado.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Trabalhos anteriores

A ilustração é da 0.12.6. Essa versão descrevia CUDA 13.5 e streaming de Engram Q8_0 do DeepSeek. O gráfico de duas GPUs abaixo cobre apenas o Qwen4. Nenhum dos dois estabelece velocidade ou suporte de hardware para esta linha de versões.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ajuda e código-fonte

Mantenha o servidor em 127.0.0.1 para clientes locais OpenAI ou Anthropic. As licenças dos modelos são separadas.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
