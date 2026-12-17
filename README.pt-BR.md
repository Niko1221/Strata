# Hakua / Strata 0.12.7

> **Candidata à integração, ainda não publicada. Não há downloads nem resultados de desempenho da 0.12.7 aqui.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Olá, sou a Hakua (はくあ), sua guia de orelhas de gato. Esta variante do Strata tem foco no Windows. Para conversar localmente ou conectar um assistente de programação, comece com um modelo que caiba na memória do computador.

## Aplicativo ou terminal?

No Windows x64, consulte o guia da sua versão do Hakua. Antes de atualizar, encerre o aplicativo pela bandeja e confira o SHA-256 do instalador. Baixe os pesos separadamente. Os instaladores para Windows, Linux e macOS do guia original são do Strata 0.2.32, não do Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Projeto original · Strata 0.2.32](docs/INSTALL.md)

Com o Strata Terminal instalado, confira o plano antes de baixar: GPU, espaço livre e tamanho do contexto. O último comando lista conexões sem iniciar o servidor.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Modelos e memória

- [Projeto original](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Escolha um pacote compatível. Para arquivos GGUF locais, confira também o motor. A cada interação, você autoriza separadamente a leitura de notas e a gravação do resumo. Para um teste privado, desative as duas opções.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Resultados anteriores

A ilustração é da versão 0.12.6, que documentou CUDA 13.5 e a leitura em fluxo de Engram Q8_0 para DeepSeek. O gráfico com duas GPUs trata apenas do Qwen4. Esses dados não comprovam desempenho nem compatibilidade de hardware desta candidata.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Ajuda e código-fonte

Para clientes locais compatíveis com OpenAI ou Anthropic, restrinja o servidor a 127.0.0.1. Os modelos têm licenças próprias.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
