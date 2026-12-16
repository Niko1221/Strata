# Hakua / Strata 0.12.7

> **Integration candidate, not a release. No 0.12.7 downloads or benchmark results are announced here.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hi, I’m Hakua (はくあ), the cat-eared guide in this Windows-focused fork of Strata. Want to chat locally or connect a coding assistant? Start with a model that fits your machine.

## Desktop or terminal?

For Windows x64, follow the Hakua guide for your exact version. Before updating, quit from the tray and check the installer’s SHA-256. Get the weights separately. The Windows, Linux and macOS installers in the upstream guide belong to Strata 0.2.32, not Hakua.

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Upstream · Strata 0.2.32](docs/INSTALL.md)

With Strata Terminal installed, preview the plan before downloading anything. Check the GPU, free disk space and context size. The last command lists client connections; it does not start a server.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Models and memory

- [Upstream](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Choose a compatible pack. For local GGUF files, check the engine as well as the file format. Hakua separates permission to read notes from permission to save a summary for each turn. Leave both off for a private test.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Earlier work

The illustration is from 0.12.6. That version described CUDA 13.5 and DeepSeek Q8_0 Engram streaming. The two-GPU chart below covers Qwen4 only. Neither establishes speed or hardware support for this candidate.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Help and source

Keep the server on 127.0.0.1 for local OpenAI or Anthropic clients. Model licenses are separate.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
