# Hakua / Strata 0.13.0

> **Hakua 0.13.0 is published as an unsigned Windows x64 manual release, and so is the 0.13.0a All-Engines all-in-one package.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hi, I’m Hakua (はくあ), the cat-eared guide in this Windows-focused fork of Strata. Want to chat locally or connect a coding assistant? Start with a model that fits your machine.

## Windows x64 · manual installation only (unsigned)

**Hakua 0.13.0 is published.** The [v0.13.0 release](https://github.com/zapabob/Strata/releases/tag/v0.13.0) has the Windows x64 setup and `SHA256SUMS`; the All-Engines packages of the 0.12.7 line are on [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) and [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), and the 0.13.0 All-in-One package on [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**The All-Engines all-in-one packages are published.** v0.12.7a and v0.12.7b carry the eight engine executables (`strata`, `strata-q36`, `strata-hy4`, `strata-ling32`, `strata-inkling`, `strata-dsv41`, `strata_q38`, `strata-ergo`) with the CUDA 13.5 runtime; v0.13.0a is the 0.13.0 All-in-One with the 0.1.84 engine component, the desktop installer and the portable ZIP.

What this release line carries:

- Control 0.8.2 with hakua-memory 0.5.1, the latest PyPI release (Memory45 scopes and the Ebbinghaus schema the harness reads are unchanged from 0.4.0).
- Irodori TTS for Windows v0.2.0, built from source at `208be31a` with clang 22.1.8 (the worker answers JSONL protocol 4).
- A native certified-KV planner in `strata::plan`: integer plans are accepted only when `2 * joint bound` is below the margin observed on the recomputed table (the hypotheses of the Lean `KVReload` proofs). The production Qwen4 path still fetches every selected page.
- Opt-in 16-expert routing from `research/moe-routing`: `moe_topk_select` and `moe_topk_denom` in the model config select more experts and may divide by the first N. The default stays 8 selected, divided by 8.
- A CUDA 13.5 Windows engine built without ggml. llama.cpp is used only as an external oracle in tests, never linked or copied into the engine.
- CUDA coverage from `sm_70` to `sm_121`. Verification differs by generation: `sm_70`, `sm_86`, `sm_120` and `sm_121` have measured default switch tables of their own, while other generations run the shared path with far fewer measurements. The Windows engine here is built for `sm_86` and `sm_120`.
- A PQ2 kernel sweep (`engine/tests/pq2_sweep.py`, 9 layouts, 8 repetitions each, exact Wilcoxon signed-rank test with Holm correction). On the RTX 5060 Ti the best layout, `2x8x1`, took 98.9 us against 214.7 us for the default `4x4x1`. On the RTX 3080 the tuned layout took 91.0 us against 114.0 us (p = 0.0078). Four invalid layouts were excluded.
- Volta (V100): CUDA 12 is the official engine. CUDA 13.5 works only through the community `volta-forever` workaround, which is unsupported (one user report, not independently reproduced).

0.13.0 is a manual release: updates come from its release page, not from an automatic update feed. The [Hakua install guide](docs/HAKUA_INSTALL.md) still describes older versions.

Before you install:

1. Use only the Hakua 0.13.0 Windows x64 installer or portable ZIP. In PowerShell, replace the example filename in `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compare the full SHA-256 with the value published by Hakua for that file. Stop if the value is missing or differs.
2. A matching hash does not identify the publisher. The installer has no Authenticode signature. If Microsoft Defender SmartScreen warns you, stop and verify the source. Do not bypass the warning.
3. Finish active requests, quit Strata from the tray and stop bundled servers. Back up settings and chat history outside the install folder before updating manually.

Download model weights separately. The upstream Windows, Linux and macOS installers are for Strata 0.2.32, not Hakua.

## Desktop or terminal?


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

The illustration is from 0.12.6. That version described CUDA 13.5 and DeepSeek Q8_0 Engram streaming. The two-GPU chart below covers Qwen4 only. Neither establishes speed or hardware support for this release line.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Help and source

Keep the server on 127.0.0.1 for local OpenAI or Anthropic clients. Model licenses are separate.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
