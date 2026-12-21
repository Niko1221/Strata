# Hakua / Strata

> The Windows build `Strata-0.13.1-windows-x64-setup.exe` is an unpublished test candidate.

## Windows build and upstream changes

Hakua uses one version for the app, Terminal, Control and native engines. The three-way merge
uses [Strata v0.2.36.1](https://github.com/Niko1221/Strata/releases/tag/v0.2.36.1)
and its [v0.2.36 app and Terminal](https://github.com/Niko1221/Strata/releases/tag/v0.2.36).
Find model packs and hardware requirements in the [model list](docs/MODELS.md),
[NemoChonk guide](docs/NEMOCHONK.md) and [upstream setup guide](docs/INSTALL.md).
The local tests below cover the listed devices and builds only.

## Local Windows CUDA build

The [December 22 engineering log](_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) covers QSA, the tokenizer and the two-GPU checks. With QSA enabled, a development MoE-4 runner processed 366.87 prompt tokens/s and generated 163.42 tokens/s on a repetitive prompt. Python generation reached 25.73 tokens/s. Full-vocabulary scores matched Dense at 65 measured positions. On a separate [64-token Japanese probe](docs/muse-ppl-20261222.json), Q4_K Dense and MoE-4 both reached perplexity 6.5572 with identical logits. Matched comparisons against other engines remain open.

### MoE-4 practical benchmarks

One QSA-enabled run per task on a Ryzen 5 5500F, RTX 3080 and RTX 5060 Ti. All generated IDs matched Dense. The HTML file contains model-generated JavaScript.

[Matched measurements](docs/bench-results/muse-20261222/verification.json) · [Pagoda Bench](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907) · [π > 3.05](docs/bench-results/muse-20261222/pi-proof.txt)

The [experimental Muse-Glimmer 1.5 30B MoE-4 Q4_K](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF) runs all four expert slices. The practical runs below missed both targets of 2,000 tokens/s prefill and 150 tokens/s decode. A 2.2× speedup over other engines remains unverified.

Input and output are token counts. Rates are in tokens/s. Prefill includes the first prediction. Decode counts the remaining tokens including the stop token. Loading time is excluded.

| Task | Input | Output | Dense prefill | Dense decode | MoE prefill | MoE decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pagoda | 1,691 | 8,984 | 263.89 | 19.69 | 268.12 | 19.71 |
| Pelican on a bicycle | 162 | 2,293 | 284.16 | 23.53 | 282.57 | 23.44 |
| Proof of π > 3.05 | 219 | 796 | 237.50 | 23.97 | 237.79 | 23.90 |
| Python parking fee | 235 | 106 | 287.43 | 19.63 | 284.78 | 19.51 |

All [12,181 output IDs](docs\bench-results\muse-20261222/generated-ids.json) including the startup probe matched Dense. The five last-prompt logit rows were bit-identical. The [Japanese proof](docs\bench-results\muse-20261222/pi-proof.txt) uses an inscribed regular dodecagon and bounds on square roots without assuming a decimal expansion of π. The [Python response](docs\bench-results\muse-20261222/python-response.txt) passed all 22 boundary tests. The images below are local captures. No official score is claimed.

#### Pagoda Bench

![Pagoda Bench browser capture](docs/bench-results/muse-20261222/pagoda.png)

8,984 output tokens at 19.71 tok/s decode. The five-story pagoda and garden rendered without console errors. The garden changes on reload. The night view shows 9,711 voxels and the washed-out daytime view shows 9,732. Both fall below the requested range of 15,000 to 30,000. The code also imports RenderPass and OutputPass outside the allowed list. [Daytime view](docs/bench-results/muse-20261222/pagoda-day.png)

[HTML](docs/bench-results/muse-20261222/pagoda.html) · [Raw response](docs/bench-results/muse-20261222/pagoda-raw.txt)

#### Pelican on a bicycle

![Pelican riding a bicycle](docs/bench-results/muse-20261222/pelican.png)

2,293 output tokens at 23.44 tok/s decode. A white bird with a long orange bill sits on a red bicycle. Both wheels are visible. The front basket floats beside the handlebars. The SVG contains 76 elements.

[SVG](docs/bench-results/muse-20261222/pelican.svg) · [Raw response](docs/bench-results/muse-20261222/pelican-raw.txt)

### Load DeepSeek V4.1 Flash 1214 from Muse MoE

Use one local model picker for Muse and DeepSeek. The unified CUDA executable reads a prepared DeepSeek pack through its own runtime, tokenizer and DSE1 Engram data. Muse QSA and Julietta settings stay with Muse. The pack is a separate download from the Muse weights.

From a source checkout, set these paths to your own files and run the file check first. The example uses a local pack named `hakua-ds4-local-c25`.

```powershell
$env:STRATA_MUSE_ENGINE = (Resolve-Path .\strata.exe).Path
$env:STRATA_MUSE_DSV41_1214 = (Resolve-Path .\hakua-ds4-local-c25).Path
python terminal/strata.py muse info --preset dsv41-1214
python terminal/strata.py muse chat --preset dsv41-1214 --gpus 0,1
```

In the app, choose **Models → Muse MoE / DeepSeek V4.1 → DeepSeek V4.1 Flash · 1214**. Confirm the GPU order and the file report before loading. For desktop setup and the limits of this check, see [the DeepSeek pack guide](docs/MUSE_MOE4.md#deepseek-v41-flash-1214-packs).

### QSA Indexer

Use [tamanekokoro’s QSA Indexer, revision fc97aa68](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer/tree/fc97aa68ff2d75d56dc8699d5e116ee38484d62c). It is a separate download. The same index works with Muse Q4_K Dense, Q4_K MoE-4 and Q8_0 MoE-4. Run this once from the [Strata source tree](https://github.com/zapabob/Strata) with Python and the Hugging Face CLI installed.

```powershell
hf download tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer model-qsa-indexer.safetensors --revision fc97aa68ff2d75d56dc8699d5e116ee38484d62c --local-dir .\muse-index
python tools/evolution/pack_muse_qsa.py .\muse-index\model-qsa-indexer.safetensors .\muse-index\muse.qsa
$env:STRATA_MUSE_QSA_INDEX = (Resolve-Path .\muse-index\muse.qsa).Path
```

Launch Strata from that PowerShell session, or put `muse.qsa` beside the GGUF. For a persistent GUI setting, set the user environment variable to the absolute path and restart the app. QSA is on by default. Check that the `Muse QSA loaded` lines add up to 13 layers. At position 2,051 the first sparse selection keeps 512 of 513 complete four-token pages. Short prompts do not exercise pruning.

The packer verifies the original file. The packed file is 110,762,504 bytes and its SHA-256 is `6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba`.

### Muse models and measurements

[Convert Muse Q8_0 and train its Julietta router](docs/MUSE_MOE4.md#q8_0-on-four-experts).
The Q8 path uses all four experts and can check draft tokens one at a time.
Allow RAM for the 29.62 GB model on this two-card configuration.

[Run Muse-Glimmer 1.5 30B](docs/MUSE_MOE4.md#resident-text-chat) in the
desktop app or Terminal. The compact Q4_K model keeps all four experts
active. QSA selects attention pages. The separate Julietta top-3 probe
changes the first FFN layer and has not matched Dense logits.

[Earlier two-GPU tests with QSA off](docs/CUDA_MUSE_135.md#resident-30b-on-21-december)
on a 10 GiB RTX 3080 and 16 GiB RTX 5060 Ti measured 174.21 tokens/s
prefill and 26.70 tokens/s decode for the MoE-4 development runner.
Dense reached 173.14 and 26.59. Both answered a Japanese arithmetic
prompt correctly and matched each other on all five recorded prompt
logit rows. The current MoE targets are 2,000 and 150 tokens/s.
Both remain open. [Practical trials with QSA](docs/MUSE_MOE4.md#practical-generation-tasks)
passed arithmetic and 22 Python checks. The first Pagoda trials stopped early. Both models completed the new run above.
The [Basalt, Maya and Yasakani comparison](docs/GREEDY_READBACK.md)
covers greedy selection only.

[Reproduce the layer comparison with llama.cpp](docs/MUSE_ORACLE.md). The two small CPU fixtures pass. A 30B prompt matched between Dense and MoE-4 at every layer. Two positions missed the independent reference tolerance.

[Build one engine](docs/MUSE_MOE4.md#build-one-windows-cuda-engine) for Muse-Glimmer and DeepSeek-V4.1-Flash-1214. Check `strata.exe --families` for `muse-glimmer` and `deepseek41`. For a local DeepSeek pack, use `strata.exe --dsv41 --pack <directory> --pack-info`. This reads the pack description without loading weights.

[Verify both model files](docs/MUSE_MOE4.md#windows-model-reads) before
loading them. The [earlier comparison](docs/MUSE_RESEARCH.ja.md) used
different copies and predates the embedding, RoPE and normalization fixes.
The updated runner is a development build. General quality, hardware
stability and release readiness remain open.

### Split a verified compact MoE-4 model

Use an empty destination on a healthy disk. Keep both numbered GGUF files together. Keep the JSON receipt and original header for restoration.

```powershell
python tools/hakua/muse_moe4_split.py model.gguf shards
python tools/hakua/muse_moe4_split.py --restore shards/model.split.json restored.gguf
```

### Compare greedy decoding

The CUDA candidates for Muse, Q38 and the NemoChonk reference runner can select a single token on the GPU. Set the corresponding environment variable to `1` for the full-score baseline, then remove it to compare. Use `STRATA_MUSE_FULL_LOGITS`, `STRATA_Q38_FULL_LOGITS` or `STRATA_NEMO_FULL_LOGITS`. For Muse, set `STRATA_MUSE_SERIAL_PREFILL=1` to disable overlap between the two cards. Compare token IDs with the same prompts before timing. See [engine coverage](docs/GREEDY_READBACK.md).

## Published Windows builds

> **Hakua 0.13.0 is published as an unsigned Windows x64 manual release, and so is the 0.13.0a All-Engines all-in-one package.**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

Hi, I’m Hakua (はくあ), the cat-eared guide in this Windows-focused fork of Strata. Want to chat locally or connect a coding assistant? Start with a model that fits your machine.

## Windows x64 · manual installation only (unsigned)

**Hakua 0.13.0 is published.** The [v0.13.0 release](https://github.com/zapabob/Strata/releases/tag/v0.13.0) has the Windows x64 setup and `SHA256SUMS`; the All-Engines packages of the 0.12.7 line are on [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) and [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b), and the 0.13.0 All-in-One package on [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a).

**The All-Engines all-in-one packages are published.** v0.12.7a and v0.12.7b carry the engine executables with the CUDA 13.5 runtime; v0.13.0a is the 0.13.0 All-in-One with the 0.1.84 engine component, the desktop installer and the portable ZIP.

What this release adds:

- **One engine for every family.** `strata.exe --families` prints `qwen4exp qwen35moe nemochonk muse-glimmer`. NemoChonk and Muse-Glimmer dispatch inside the one engine; the separate `strata-nemochonk` executable is gone.
- **Muse-Glimmer 1.5 30B.** A new family: 52 blocks, 6656 hidden, 32 query and 2 KV heads at head size 128, RoPE 500000, three sliding-window layers (window 2048) to one full-attention layer, and soft-capped logits. On the tiny test model, the CUDA forward (C++20, CUDA 13.5) matches the CPU reference with a worst relative logit difference of 2.74e-09 on the RTX 5060 Ti (sm_120) and 2.79e-09 on the RTX 3080 (sm_86). Quantized matrices stay in their GGUF blocks through `iq_mmvq`: 0.00303 worst relative difference on the Q8_0/Q5_K fixture, on both cards. A real Q4_K model of 15.69 GB ran on both cards.
- **Big models on smaller cards.** Muse-Glimmer and NemoChonk spread weights over VRAM, pinned RAM, RAM and an NVMe spill file. `--print-placement` shows the decision table: matrices, bytes, cost per GiB and modeled ms per token for each tier. The NemoChonk planner also prices a CPU lane. The prices come from measured tier costs: 25 GB/s over PCIe, 6 GB/s for a sequential NVMe read, and a CPU expert lane measured waiting 19.1 s per token while copies run.
- **A first-load planner.** The shared knapsack planner chooses a placement once and saves it in `knapsack_profile.bin` beside the model. Later loads read it back; `STRATA_KNAPSACK_REFRESH=1` recomputes it.
- **MXFP4 weights.** The CUDA quant kernels read ggml type 39 (MXFP4), with a software path for RTX 30 cards. The parity test found 0 bad values on the RTX 5060 Ti and on the RTX 3080, and dequantization is bit-exact for all 256 E8M0 exponent bytes.
- **Model-file tools.** Streaming GGUF splitters cut DSV41 files into trunk, Engram and MTP parts (resumable) and NemoChonk files into dense, experts, shared, MTP and DFlash2 parts; `--delete-consumed` removes a shard once all its bytes are written. An exact dense-to-MoE expertifier turns a dense GGUF's feed-forward blocks into expert stacks for placement.
- **Finding models.** `strata models remote` and the Models screen's "Browse HF Hub" dialog list Hugging Face GGUF repositories the engine can run. Nothing is downloaded; the list is cached.

Also in this line:

- Control 0.8.2 with hakua-memory 0.5.1, the latest PyPI release (Memory45 scopes and the Ebbinghaus schema the harness reads are unchanged from 0.4.0).
- Irodori TTS for Windows v0.2.0, built from source at `208be31a` with clang 22.1.8 (the worker answers JSONL protocol 4).
- The certified-KV planner in `strata::plan`: a plan is accepted only when `2 * joint bound` is below the margin observed on the recomputed table (the hypotheses of the Lean `KVReload` proofs). The production Qwen4 path still fetches every selected page.
- Opt-in 16-expert routing from `research/moe-routing`: `moe_topk_select` and `moe_topk_denom` in the model config select more experts and may divide by the first N. The default stays 8 selected, divided by 8.
- A CUDA 13.5 Windows engine built without ggml. llama.cpp is used only as an external oracle in tests, never linked or copied into the engine. It covers `sm_70` to `sm_121`: `sm_70`, `sm_86`, `sm_120` and `sm_121` have measured default switch tables of their own, and this Windows engine is built for `sm_86` and `sm_120`. On the PQ2 sweep (9 layouts, 8 repetitions each, exact Wilcoxon signed-rank test with Holm correction), the best layout `2x8x1` took 98.9 us on the RTX 5060 Ti against 214.7 us for the default `4x4x1`, and 91.0 us against 114.0 us on the RTX 3080 (p = 0.0078); four invalid layouts were excluded.
- Volta (V100): CUDA 12 is the official engine. CUDA 13.5 works only through the community `volta-forever` workaround, which is unsupported (one user report, not independently reproduced).

0.13.0 is a manual release: updates come from its release page, not from an automatic update feed. The [Hakua install guide](docs/HAKUA_INSTALL.md) still describes older versions.

Before you install:

1. Use only the Hakua 0.13.0 Windows x64 installer or portable ZIP. In PowerShell, replace the example filename in `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compare the full SHA-256 with the value published by Hakua for that file. Stop if the value is missing or differs.
2. A matching hash does not identify the publisher. The installer has no Authenticode signature. If Microsoft Defender SmartScreen warns you, stop and verify the source. Do not bypass the warning.
3. Finish active requests, quit Strata from the tray and stop bundled servers. Back up settings and chat history outside the install folder before updating manually.

Download model weights separately. The upstream Windows, Linux and macOS installers are for Strata 0.2.36.

## Desktop or terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Upstream · Strata 0.2.36](docs/INSTALL.md)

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
