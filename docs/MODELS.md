# Which model? Sizes, versions and what fits

This page helps you choose a model and check that your computer can run it. It covers
Qwen3.8-Flash-Next (and its variants), Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Tencent Hy4-Flash, and Inkling-2-Mini. For installing, see [INSTALL.md](INSTALL.md).

For a local Qwen3.8-27B dense GGUF, see the opt-in
[dense native trial](QWEN38_DENSE_NATIVE.md). It uses the original file, embedded
tokenizer/template and Strata's own CUDA runner, with explicit Japanese output
and KV choices. Full-window quality, long-input latency and release acceptance
remain separate from metadata preview and source tests.

> **On this page:** [Quick start](#quick-start) · [Pick by memory](#pick-by-memory) ·
> [Qwen3.8-Flash-Next](#qwen38-flash-next) ·
> [Qwen3.6-35B-A3B](#qwen36-35b-a3b) · [Qwen4-35B-A3B Uncensored](#qwen4-35b-a3b-uncensored) ·
> [Qwen4-35B-A3B GSQ-RCO IQ3_S](#qwen4-35b-a3b-gsq-rco-iq3_s) · [Ornith-1.5-35B-A3B](#ornith-15-35b-a3b) ·
> [Tencent Hy4-Flash](#tencent-hy4-flash) ·
> [Inkling-2-Mini](#inkling-2-mini) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [Adding or switching models](#adding-or-switching-models) ·
> [History](#history--older-measurements)

## Quick start

1. Find your memory in [Pick by memory](#pick-by-memory) and choose the first provider that fits.
2. Print the plan. Nothing is downloaded or changed:

   ```sh
   strata launch --plan --family qwen --model iq2_xs
   ```

3. Start it with `strata launch` (guided), or run the same command without `--plan` and add `--yes --no-tui`.

**Provider order:** ISTA-DASLab, then Unsloth, then Gyro, then others, using the first compatible pack that fits the
model and your hardware. ISTA-DASLab is the default recommendation. Gyro saves memory and is slower. Swift 1.5, NVFP4
and OrcaRouter are other options. An explicit choice by the user always wins. The order applies within a model family:
Qwen3.6 has Unsloth packs only. The order is a recommendation. It says nothing about which
provider wins a given quality or speed comparison.

Setup may preselect something else: a Swift or Gyro size at a low memory tier, or Unsloth on Strix Halo. Read the plan
and pass `--family` and `--model` when you want a particular provider.

## Pick by memory

Figures are the model's weights in RAM plus VRAM. Leave memory for the OS and other apps. Unified memory counts once.
They are estimates; a given context may still not fit.

**Qwen3.8-Flash-Next, ISTA-DASLab original packs**

| Size | RAM + VRAM for the model | Speed | Quality |
| --- | ---: | --- | --- |
| Q2_0 | 37.6 GB | fastest | good |
| IQ2_XS | 39.2 GB | fast | better |
| IQ3_XXS | 47.0 GB | slower | great |
| IQ3_S | 54.8 GB | slowest | best; matches the full model on the published tests |

- **Less memory, coding only:** [Coder](#coder) runs around 32 GB of RAM with a suitable GPU.
- **Less memory, general use:** compare Unsloth, then [Gyro](#gyro-s-and-gyro-m-agentionai), which uses the least memory and is slower.
- **More memory:** [Unsloth's 4 to 8 bit files](#unsloths-files-ud-iq4_xs-to-q8_0) need 72 to 136 GB for all experts in RAM.
- **A smaller model:** [Qwen3.6-35B-A3B](#qwen36-35b-a3b) (32 to 52 GB of RAM) or [Inkling-2-Mini](#inkling-2-mini) (8 to 24 GB GPU / 16 to 32 GB RAM).
- **Large native MoE:** [Tencent Hy4-Flash](#tencent-hy4-flash) (64 to 128 GB of RAM or unified memory, plus Engram shard on SSD).

If RAM is short, setup can read experts from the SSD instead ([below](#will-it-fit)). That works and is much slower.

<a id="the-versions"></a><a id="the-sizes"></a>

## Qwen3.8-Flash-Next

Four [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) sizes are the original model; the versions below are variants or other providers' packs of it.
Every version in setup's menu reads pictures. [Picture rules](#pictures).

### Will it fit?

Shard 1 is loaded at start: its experts go into **RAM**, the rest onto the graphics card. The second shard (a 29 GB
lookup table) stays on the SSD. The model fits when **RAM is at least the experts plus about 10 GB** for the OS and
other programs.

| Size | Experts in shard 1 |
| --- | ---: |
| Q2_0 | 34 GB |
| IQ2_XS | 35.5 GB |
| IQ3_XXS | 43 GB |
| IQ3_S | 50 GB |
| Coder | 23 GB |

With 64 GB of RAM every size fits (IQ3_S with little else open). With 48 GB, Q2_0 and IQ2_XS fit. A bigger graphics
card makes it faster and does not lower the RAM needed, except in low-RAM mode.

<a id="a-big-graphics-card-and-little-ram"></a>

**Big graphics card, little RAM.** When RAM cannot hold the experts beside the system, setup maps them from the model
files and keeps in RAM only what the card does not hold. A 32 GB PC with a 24 GB GPU runs Q2_0, IQ2_XS and the Coder
this way, and a 32 GB PC with a 12 to 16 GB GPU runs the Coder. With a small card most experts come from the SSD and it
is much slower; setup says so. A source checkout can force the mode with `--low-ram on|off`
([SOURCE_INSTALL.md](SOURCE_INSTALL.md)). `strata launch` has no `--low-ram` flag.

The download is 66 to 76 GB for the three smaller sizes ([details](DETAILS.md#which-model)). The first start also
fetches the MTP draft layer (about 6 GB, 1 GB more with pictures).

### Pictures

Pictures are on by default wherever a model can read them. The reader runs on the CPU when the card has less than
24 GB (a few seconds per picture, no VRAM used) and on the card from 24 GB (about 1 to 1.4 GB of VRAM, 0.1 to 0.5 s per
picture). The rule is the same on NVIDIA and AMD.

| Setting | Effect |
| --- | --- |
| `--vision off` | no pictures (also "No" in the app and in `strata launch`) |
| `--vision cpu` / `--vision gpu` | choose the reader |

- **AMD:** `strata-vision-hip` is the card's reader. If it cannot start, Strata uses the CPU reader ([AMD_HIP.md](AMD_HIP.md)).
- **Mac:** pictures run on the GPU ([MAC.md](MAC.md)).
- **Intel Arc:** an Arc with 24 GB or more keeps the CPU reader unless you pass `--vision gpu`. A Battlemage card (B580, B70) has pictures off until you pass `--vision on` ([INTEL.md](INTEL.md)).

More: [Images](DETAILS.md#images-vision).

### Coder

**[Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)** is ISTA-DASLab's coding version.
It keeps 256 of each layer's 512 experts, chosen on code (with agentic and image data), and drops the rest. Its authors
report 91% of the full model's SWE-bench Verified score and 99% of LiveCodeBench. There is one size, IQ1_M (experts
stored like IQ3_S); shard 1 is **29.6 GB**. A 32 GB RAM computer also needs enough GPU memory and room for buffers;
read the launch plan.

It is weaker outside code and in languages other than English, Chinese and other CJK text included. For general use,
or whenever RAM allows, take a size that keeps every expert. More: [details](DETAILS.md#or-the-coder-half-the-experts-for-code).

```sh
strata launch --family coder --model IQ1_M
```

### Swift 1.5

**[Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)** is a fine-tune by UkisAI that
thinks much shorter before answering, with about the same quality. Speed per token and RAM match the same size of the
original. Its own license applies. More: [details](DETAILS.md#or-swift-15-a-fine-tune-that-thinks-shorter).

```sh
strata launch --family swift --model IQ2_XS
```

<a id="unsloth-ud-iq4_xs"></a><a id="unsloth-ud-q4_k_xl-experimental"></a>

### Unsloth's files: UD-IQ4_XS to Q8_0

`--family unsloth` is [Unsloth's 4 to 8 bit quantizations](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) of the same model. They keep the experts at more bits than
the sizes above, so they need more RAM. Setup keeps every expert in RAM when they fit with 16 GB to spare. With less RAM
it keeps as many as fit and reads the rest from the SSD (much slower), and for the bigger files it asks first.

| Size | Download | Experts | RAM for all experts | Same top token as Q8_0 |
| --- | ---: | ---: | ---: | ---: |
| **UD-IQ4_XS** (setup's first) | 94 GB | 55 GiB | ~72 GB | 88.9% |
| **UD-Q4_K_XL** | 111 GB | 72 GiB | ~88 GB | 93.1% |
| **UD-Q5_K_XL** | 158 GB | 92 GiB | ~108 GB | 94.6% |
| **UD-Q6_K_XL** | 169 GB | 102 GiB | ~118 GB | 94.6% |
| **Q8_0** | 188 GB | 120 GiB | ~136 GB | 100% (the reference) |

For comparison, IQ3_S matches the top token of Q8_0 87.7% of the time. Quality numbers, the speed bound and
NVIDIA, AMD and Intel details are in [QUANTS.md](QUANTS.md); the files are described in [UD-Q4_K_XL](UNSLOTH_Q4.md) and
[UD-Q6_K_XL](UNSLOTH_Q6.md). Older AMD speeds are in [History](#history--older-measurements).

```sh
strata launch --family unsloth --model UD-Q5_K_XL
```

<a id="gyro"></a>

### Gyro-S and Gyro-M (agentionai)

`--family gyro` is [agentionai's Gyro quantization](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF): trellis-coded experts in a rotated basis. They are the smallest
options and never setup's default. The download includes the 28 GB n-gram table. The memory figure is VRAM and RAM together.

| Size | Download | Memory (VRAM + RAM) | In plain words |
| --- | ---: | ---: | --- |
| **Gyro-S** | 58.5 GB | 27.6 GB | the smallest option, for PCs with little memory; lower quality |
| **Gyro-M** | 92.0 GB | 35 GB | about IQ3_XXS quality with about 20% less GPU memory |

The **fits** label compares the model files (excluding the n-gram table) with
the available RAM and VRAM together. Setup makes a separate decision about
keeping experts in memory. It can select low-RAM mode when system RAM cannot
hold the experts with about 10 GiB left for the OS and other buffers. In that
mode, Strata keeps experts in RAM only if the experts outside the GPU cache
still fit with that headroom. Otherwise it reads them through the OS file cache,
which can mean repeated SSD reads. A model can show **fits** and still stream
experts from disk.

Gyro runs on NVIDIA and AMD (experimental), on Intel Arc under Linux, and on Apple Silicon Macs. It reads pictures.
On an RTX 3060 12 GB and an R9700, Gyro-M decodes 16 to 21% slower than Q2_0. Details, measurements and credit:
[GYRO.md](GYRO.md). Intel Arc: [INTEL_ARC.md](INTEL_ARC.md). Mac: [MAC.md](MAC.md#gyro-s-and-gyro-m-agentionais-trellis-experts).

```sh
strata launch --family gyro --model Gyro-S
```

<a id="nvfp4"></a><a id="nvfp4-qad"></a>

### NVFP4 (NVIDIA cards)

`--family nvfp4` keeps the experts in NVIDIA's 4-bit NVFP4 format. There are three versions:

| App name | `--model` | What it is | Download |
| --- | --- | --- | ---: |
| **NVFP4 (Strata's version)** | `NVFP4` | Strata's own conversion (GPTQ; the ready pack is sergqwer's strata-nvfp4). Best quality of the three | 128 GB |
| **NVFP4 (NVIDIA's version)** | `NVFP4-NVIDIA` | NVIDIA's own checkpoint (plain rounding), converted for Strata. Same size and speed as the first | 128 GB |
| **NVFP4 (NVIDIA, trained for FP4)** | `NVFP4-QAD` | NVIDIA's retrained model, slightly faster on short prompts | 102 GB (+110 GB of disk to prepare) |

All three need about 80 GB of RAM to keep every expert in RAM, run on NVIDIA cards only and read pictures. RTX 50 cards
have FP4 tensor cores; other NVIDIA cards run NVFP4 at 8-bit precision. Details and measurements: [NVFP4.md](NVFP4.md).

**NVFP4-QAD** is NVIDIA's [Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local),
retrained for 4-bit experts (quantization-aware distillation). Setup downloads NVIDIA's files as they are (102 GB) and
turns them into a Strata pack on your PC once (20 to 40 minutes, about 110 GB more disk while it runs; the 102 GB can be
deleted afterwards). Strata does not redistribute NVIDIA's weights. Pictures use the original model's reader file, which
setup downloads with it. Licenses: NVIDIA Open Model Agreement and Qwen's Community License.
More: [NVFP4.md](NVFP4.md#nvidias-fp4-local-checkpoint).

```sh
strata launch --family nvfp4 --model NVFP4
```

### OrcaRouter Uncensored IQ3_XXS

For **OrcaRouter's Flash-Next Uncensored IQ3_XXS**, see the [manual compatibility setup](ORCA.md). It needs an explicit
packing conversion and is not an installer menu option.

## Qwen3.6-35B-A3B

A smaller model from the same maker: [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (35 billion
parameters, 3 billion active per token, 256 experts, Apache 2.0). Strata runs
[Unsloth's GGUFs with the MTP draft layer](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) on its own engine
path, chosen by the file. It is in the app's model list and in setup (`--family qwen36`). It runs on NVIDIA and AMD
cards; the Intel Arc engine and the Mac engine do not run it. It reads pictures and serves several requests at once.

| Size | File | RAM setup plans for | In plain words |
| --- | ---: | ---: | --- |
| **UD-Q4_K_XL** | 22.9 GB | 32 GB | 4-bit (Unsloth Dynamic), the smallest; see the note below |
| **UD-Q6_K_XL** | 32.6 GB | 44 GB | 6-bit, closer to the full model |
| **Q8_0** | 37.8 GB | 52 GB | 8-bit, the closest to the full model |

The picture reader file adds 0.9 GB. The engine keeps every expert it can on the graphics card and computes the rest on
the CPU. The "RAM setup plans for" figures are planning sizes for system RAM. They are not a promise that every machine
with that much RAM runs the size comfortably. On a card that cannot hold most experts (for example 12 GB or 16 GB of
graphics memory), a large host expert arena stays in system RAM. Free physical RAM after the OS and other programmes
must cover that arena; if it does not, start can fail after the process has opened with `no host memory for the experts`.
The decode table below was measured on a Radeon AI PRO R9700 with 32 GB of graphics memory, and on an RTX 3060 with
12 GB and most experts on the CPU. Those rows are decode speed only. They do not measure how long start takes, and they
do not describe a 16 GB card sharing 32 GB of system RAM with other large processes.

**Measured on:** UD-Q4_K_XL, decode only.

| Hardware | Decode |
| --- | ---: |
| Radeon AI PRO R9700 (32 GB) | 117.8 tokens/s |
| RTX 3060 (12 GB), most experts on the CPU | 59.7 tokens/s |

Pictures, parallel requests, full measurements and limits: [QWEN36.md](QWEN36.md).

```sh
strata launch --family qwen36 --model UD-Q4_K_XL
```

## Qwen4-35B-A3B Uncensored

[MouseWurX's Qwen4-35B-A3B-Uncensored GGUFs](QWEN4_35B.md) are a 35B-A3B MoE with
the `qwen4exp` architecture and the `q4_lite` geometry: 40 trunk layers, 2048
hidden, 16/2 heads, 256 experts top-8. This is not the same shape as
Qwen3.8-Flash-Next, so Strata runs it on the `strata-q4-lite` shape engine with
`drafter: none` and pictures off. The smallest size is Q3_K_M (28.9 GB) and the
recommended one is Q4_K_M (36.1 GB).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
```

The catalog entry and download pins are in place, and the qwen4exp reader now
splits an in-file MTP block out of `block_count`; the shape engine component
comes from the signed feed or is built locally (see
[QWEN4_35B.md](QWEN4_35B.md) for the exact commands).

## Qwen4-35B-A3B GSQ-RCO IQ3_S

[GSQ_DEPLOYMENT.md](GSQ_DEPLOYMENT.md) is the deployment recipe and the measured
numbers for a second way to run the same refusal-ablated model as
[Qwen4-35B-A3B Uncensored](#qwen4-35b-a3b-uncensored): the GSQ-RCO IQ3_S quant in
the trunk40 split layout, whose experts the engine reads in place. It is not an
installer menu option; its files are prepared by hand, and that page is the recipe.

The GSQ-RCO quant stores the routed experts in 2-3-bit IQ formats, so this build
runs only on the dedicated GSQ engine (`strata-gsq-iq3s.exe`); the generic q4_lite
engine refuses the file at start ("no GPU kernels"). The files it reads:

| File | Size | Role |
| --- | ---: | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-trunk40.gguf` | 15.5 GB | the 40 working layers; the experts are read from it in place (`--mmap-experts`) |
| `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` | 10.73 GB | the n-gram (PLE) table, mapped from the file |
| `expert-profile-40x256.bin` | 81,944 B | the uniform 40-layer x 256-expert profile |
| `qwen4_lang_guard_ja_code_friendly.f32` | 993,280 B | the Japanese language guard, applied in the sampling kernel (< 0.01 ms per token) |

In plain words: pass `--mmap-experts` (each card's expert cache fills as far as VRAM
allows, the rest streams from the file), run one session at a time (the mapped files,
the expert arena and the KV cache use most of the two cards' memory and a large share
of RAM), and expect the full 131K context to leave only about 2.4 GiB of commit
headroom (under memory pressure, lower `--max-context` or grow the page file).
`STRATA_VRAM_FREE=device` is recommended: Windows' WDDM free-VRAM report ignores
other processes, and this setting makes the engine trust the graphics driver's own
report instead. Pictures are off, as for the whole family.

**Measured on:** Windows 11, 48 GB RAM, GPU 0 RTX 5060 Ti 16 GB (layers 0-22) +
GPU 1 RTX 3080 10 GB (layers 23-39), `--layer-split auto`, `--kv int8`, 131K context, the
version without `--kv-resident`, the Uncensored control vector on, drafting on
(prompt lookup, with DFlash 2 in the live-chat check), 2026-12-07, one request at a
time. Single-run numbers; the standard bench suite was not run on this model.

| What | Number |
| --- | ---: |
| Reads your prompt | 1,003.9 tokens/s (3,937-token input) |
| Writes answers (short chat) | 117.21 tokens/s (expert-cache hit 99.6%) |
| Writes answers (after a 4K input) | 57.04 tokens/s |
| VRAM-resident experts | 10,074 of 10,240 (98.4%) |

Output was checked by hand, not scored: Japanese answers with no Traditional or
Simplified Chinese and no stray English. File preparation, the run config, the load
pitfalls (a broken chat template, WDDM fragmentation after repeated loads) and the
full limits are in [GSQ_DEPLOYMENT.md](GSQ_DEPLOYMENT.md); the model family itself
is in [QWEN4_35B.md](QWEN4_35B.md).

## Ornith-1.5-35B-A3B

[Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) by Ornith AI (MIT) has the same architecture
as Qwen3.6-35B-A3B (`qwen35moe`: 35 billion parameters, 3 billion active, 256 experts, the same tokenizer and MTP
block), so it runs on the same engine path, with the same flags, pictures and parallel requests. Strata lists the
plain quantizations of [the publisher's GGUFs](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF), pinned to
one revision and SHA-256 checked. It is in the app's model list and in setup (`--family ornith`).

| Size | File | RAM setup plans for |
| --- | ---: | ---: |
| **Q4_K_M** | 21.7 GB | 21.7 GB |
| **Q5_K_M** | 25.3 GB | 25.3 GB |
| **Q6_K** | 29.2 GB | 29.2 GB |
| **Q8_0** | 37.8 GB | 37.8 GB |

The picture reader (`mmproj-Ornith-1.5-35B-BF16.gguf`, 0.9 GB) is downloaded with the model. The 122B Ornith models
are a different size and are not part of this entry. Strata loaded and answered with all four sizes on an RTX 3090
(24 GB, engine 0.1.69, 2026-11-27); the weights that stay on the card were 1.65 GiB (Q4_K_M), 1.85 GiB (Q5_K_M),
2.06 GiB (Q6_K) and 4.40 GiB (Q8_0), and the context advice uses those. The other graphics-memory figures are the
Qwen3.6 ones and were not measured on a small card: there the engine says what it really fits when it starts.
The catalog entry, its tests and the file sizes and hashes are from eSPiYa's patch (PR #7140).

```sh
strata launch --family ornith --model Q4_K_M
```

If you already have one of these files, `strata models import PATH --plan` reads an Ornith file as `--family ornith`
(a file under another name is read as the Qwen3.6 family, which is the same architecture).

## Tencent Hy4-Flash

[Tencent Hy4-Flash](https://huggingface.co/tencent/Hy4-flash) runs on its dedicated Strata shape engine (`strata-hy4`) using
[Strata's native `.strata` quantizations](https://huggingface.co/strata-engine/Hy4-Flash-Strata). It includes the built-in DFly2
drafter, reads pictures (`Hy4-Flash-Vision.strata`, 0.93 GB), and streams its 67.6 GB Engram lookup shard (`Hy4-Flash-Engram-Q8.strata`)
directly from the SSD.

| Build | Model file | Engram shard (SSD) | Planning memory | In plain words |
| --- | ---: | ---: | ---: | --- |
| **SQ-64** | 62.0 GB | 67.6 GB | 64 GB RAM + 8+ GB GPU | flagship size; also supports 4-tier SSD cold-expert streaming on smaller RAM |
| **SQ-96** | 89.6 GB | 67.6 GB | 96 GB RAM or 128 GB unified | higher precision, closer to the full model |
| **SQ-128** | 113.7 GB | 67.6 GB | 128 GB RAM or 128 GB unified | highest precision native build |

```sh
strata launch --family hy4-flash --model SQ-64
```

## Inkling-2-Mini

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) from Thinking Machines runs on its dedicated Strata shape
engine (`strata-inkling`). Strata offers five builds, in this order everywhere (Terminal, `strata launch` and the app): the three
[Strata native `.strata` v1.1 packs](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) (SQ-20, SQ-15, SQ-10), then one
[GSQ-RCO](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) GGUF (IQ3_S), then one
[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) GGUF (UD-Q4_K_XL). The biggest focus is SQ-20: its quality and its speed. The GGUFs are
supported on the same engine. Every build reads pictures with the Vision shard (`Inkling-2-Mini-Vision-v2.strata`, 0.64 GB) and drafts with DFlash 2
(below) on every device.

Pictures follow the same rule as Qwen3.8-Flash-Next ([Images (vision)](DETAILS.md#images-vision)): on a card under 24 GB the
engine reads them on the CPU (a few seconds each) so the experts keep the card; from 24 GB it reads them on the card (about
0.1-0.5 s each, about 1.1 GB of VRAM that the engine sets aside at start; on NVIDIA with one card the reader is put on the card
by the first picture and taken off after 120 s without one); a Mac always uses its GPU; an Intel Arc uses the CPU unless you ask.
`--vision gpu` or `--vision cpu` (Terminal, `strata launch`, the app) picks the reader and is kept, `--vision no` leaves pictures off.

**Strata native `.strata` builds**

| Build | File size | Typical hardware | In plain words |
| --- | ---: | --- | --- |
| **SQ-20** | 19.4 GB | 24 GB GPU or 32+ GB unified | bit-exact lossless native SF4+MX8 build (the re-adjusted 16 KiB-layout file, `Inkling-2-Mini-SQv2-20.strata`) |
| **SQ-15** | 14.3 GB | 16 GB GPU, 24 GB Mac, or 12 GB hybrid | flagship quality |
| **SQ-10** | 10.5 GB | 12 GB GPU, 16 GB Mac, or 4–8 GB hybrid | compact high-speed build |

**GSQ-RCO GGUF** ([ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), Apache-2.0)

| Build | File size | Typical hardware | In plain words |
| --- | ---: | --- | --- |
| **GSQ-RCO-IQ3\_S** | 11.4 GB | 12–16 GB GPU or hybrid RAM | 3.50 bits per weight; the model card measures 99.2% of the base model's task average |

GSQ and RCO are the quantization methods of the Institute of Science and Technology Austria's DASLab: GSQ rounds each tensor to a given
low-bit type, RCO chooses the type of every tensor under a size budget. The file keeps the 0.93 GB BF16 token embedding, which the engine holds in
system memory. Strata downloads exactly the file of one pinned repository commit, checked by size and SHA-256. We tune this build for speed; the
card's numbers are the authors' own and have not been re-measured by Strata. Licence: Apache-2.0, inherited from the base model, whose Model Acceptable Use Policy applies as well (the model card, checked 2026-11-26). Credit: *GSQ + RCO by IST Austria DASLab, Apache-2.0.*

**Unbound v3.1 GSQ-RCO GGUFs** ([Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF), Apache-2.0)

These four files are a surgical hybrid of two existing builds. The 3,072 routed experts are bit-exact to ISTA-DASLab's GSQ-RCO quants, the 120 attention matrices are Q8\_0 weights from nokeepai's Unbound v3.1, and the 56 control tensors plus the token embedding stay BF16. The publisher reports fewer thinking loops than the earlier `v3` files. Strata lists them in this order:

| Build | File size | Typical hardware | In plain words |
| --- | ---: | --- | --- |
| **Unbound-v3.1-IQ3\_S** | 11.64 GB | 12–16 GB GPU or hybrid RAM | publisher's pick: highest fidelity of the four |
| **Unbound-v3.1-IQ3\_XXS** | 10.87 GB | under 10 GB VRAM | strong 3-bit option |
| **Unbound-v3.1-Q2\_K\_XL** | 10.07 GB | 12 GB GPU | middle size |
| **Unbound-v3.1-IQ2\_S** | 9.28 GB | 12 GB GPU with long context | smallest build |

```sh
strata launch --family inkling-2-mini --model Unbound-v3.1-IQ3_S
```

Each download is pinned to one commit of the publisher's repository and checked by exact byte size and SHA-256. The optional BF16 image projector (`mmproj-Inkling-2-Mini-BF16.gguf`) has the same bytes as the ISTA-DASLab one already recognised. A DSpark drafter file is also in the repository; Strata does not fetch it, because DFlash 2 is this family's only drafter. **These four files are listed but not quality-qualified:** no generation, long-context or full-window test has been run on them in this release, and the earlier fqoir hybrid needed the llama.cpp path for correct answers. `releaseQualified=false` is unchanged. Credit: *Unbound by nokeepai; GSQ + RCO by IST Austria DASLab; base model by Thinking Machines, Apache-2.0.*

**Cyber GGUFs** ([sergiogmn/Inkling-2-Mini-Cyber-GGUF](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF), Apache-2.0)

These four builds apply a surgical LoRA splice to layers 4–23 `self_attn.o_proj` (20 tensors) while leaving all 128 MoE experts, embeddings and vision projectors intact (`arch = inkling2_loop`, 24 physical blocks, 3× core loop). Strata lists them in this order:

| Build | File size | Typical hardware | In plain words |
| --- | ---: | --- | --- |
| **Cyber-AP-Q3\_K\_XL** | 13.64 GB | 16 GB GPU | AP-Q3\_K\_XL NVFP4+IQ hybrid experts |
| **Cyber-IQ4\_NL** | 17.63 GB | 20–24 GB GPU or hybrid RAM | 4-bit IQ4\_NL + Q8\_0 experts |
| **Cyber-Q6\_K** | 24.70 GB | 24–32 GB GPU or unified memory | high-precision Q6\_K + Q8\_0 experts |
| **Cyber-Q8\_0** | 27.82 GB | 32+ GB GPU or unified memory | near-lossless Q8\_0 experts |

```sh
strata launch --family inkling-2-mini --model Cyber-AP-Q3_K_XL
```

Each download is pinned to commit `927509d8d084d9fd5db8fea347e66c67635c8ce5` and checked by exact byte size and SHA-256. Its optional `mmproj-F16.gguf` is byte-identical to the F16 projector already recognised by Strata. **These four files are listed but not quality-qualified:** no download or generation test has been run on them in this release (`releaseQualified=false`). Credit: *Cyber LoRA splice by sergiogmn; base model by Thinking Machines, Apache-2.0.*

**Unsloth Dynamic GGUF** ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), Apache-2.0)

| Build | File size | Typical hardware |
| --- | ---: | --- |
| **UD-Q4\_K\_XL** | 17.6 GB | 16–24 GB GPUs or hybrid RAM |

Basic support: Strata offers this one quant, from the refreshed upload of 2026-11-23 (the file named in the pin of
`strata_control/inkling_family.py`). The other nine Unsloth quants that Strata 0.2.22 offered (UD-Q8\_K\_XL, UD-Q4\_K\_M, UD-IQ4\_XS, UD-Q3\_K\_XL, UD-IQ3\_XXS,
UD-Q2\_K\_XL, UD-IQ2\_XXS, UD-IQ1\_M, UD-IQ1\_S) are no longer offered for download. A file you already have keeps working: the model stays in the list, marked
as installed and *no longer offered*, and Strata never deletes it. Download size for any build: the model file, the Vision shard (0.64 GB) and the DFlash 2 file (0.55 GB).

```sh
strata launch --family inkling-2-mini --model SQ-15
```

Inkling-2-Mini has its own engine package (`strata-inkling`), which Strata downloads the first time you choose the model. If you unpack a package by hand instead (for example after downloading it with a download manager), the right folder is `components\shapes\inkling2\engine\<package>\` (Windows: `%LOCALAPPDATA%\Strata\components\...`; Linux and Mac: `~/.local/share/strata/components/shapes/inkling2/engine/<package>/`), with `engine-component.json` directly inside the package folder; not in the Qwen engine's `engine` folder and not one folder deeper. When the install fails, the message now says why and names a wrongly placed package.

**The drafter: DFlash 2, on every device.** Every Inkling-2-Mini build drafts with DFlash 2 and nothing else; DSpark is not offered and nothing for it is downloaded.
DFlash 2 is a block-diffusion drafter, one file (`dflash2.safetensors`, 0.55 GB, pinned by commit and checksum) that setup and `setup --update` download beside the model
(for the packs and for the GGUFs; a folder you pointed Strata at is never written to: put the file beside your model). Without the file the model runs with no
drafter. Whether drafting is on is still decided by a measurement on your computer: at the first start of a placement Strata runs a short speed test with and
without it and keeps it on only where it is at least 10 percent faster on a mix of code and chat (`strata launch ... --drafting dflash2` always turns it on,
`--drafting off` always off). Credit for DFlash 2 goes to tjm8874 (the DFlash 2 port, MIT).
The file is Strata's converted copy of the original DFlash 2 weights (Apache-2.0): the large matrices are stored pre-quantized (Q8 and SF4), 551,600,700 bytes, hosted at `strata-engine/Inkling-2-Mini-DFlash2` and pinned by commit and SHA-256; the original file is still accepted and is the last-resort source. The notice with the original publisher's credit and the statement of changes is `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`; it does not change the licence of Strata (MIT).
The engine also leaves DFlash 2 out by itself where loading it would move part of the model off the card (a model that fits whole would run in the slower hybrid mode, or lose a
noticeable part of the experts' room). It then prints one line, `DFlash 2 not loaded: it would move part of the model off the card (...)`, which the Terminal start and the app's
start log show as it is, and the Monitor's drafting note repeats. `strata launch --draft on` (or `--set draft=on`; for a start by hand `STRATA_INK_DFLASH2_FORCE=1`) asks for it by name and loads it anyway.
The first measurements (RTX 5090 and RTX 5060 Ti, the DFlash 2 lane's results of 11-26): faster in 24 of 36 cells, level in 5, slower in 7.
Its answers can differ from plain decoding after a few dozen tokens (the checking pass uses different arithmetic).

### Inkling-2-Mini: the 0.2.23 pins

Every `.strata` download is pinned to commit `5623ceb47d7a01db827460ce1c23e7818a75661b` of `strata-engine/Inkling-2-Mini-Strata` (`STRATA_PACK_COMMIT` in `terminal/strata_control/inkling_family.py`), which holds
`Inkling-2-Mini-SQv2-20.strata` (19,374,768,128 bytes, SHA-256 `429671f8eb5b50e593856e6eb82ebb7da9d1f07e99b553438b196f72cc86a6d6`), `Inkling-2-Mini-Vision-v2.strata` (636,551,168 bytes,
`34a176505276729b58744fc9ee40a5005bbff9a590d8e1f7dbe82baf33ef07d5`; every pack uses it) and still the 0.2.22 files. SQ-20 is shown under the same name and model id as before; only the file changed.
An install that has the old `Inkling-2-Mini-SQ-20.strata` or the old `Inkling-2-Mini-Vision.strata` keeps running them, is told that a newer file is available, and gets it only when the person
installs the model again; the old files are never deleted.

**Sampling.** A request that names no sampling runs with temperature 1.0, the value in the model card's `generation_config.json`
(no top_p, top_k or penalty is given there; the engine's own top_k 64 stays). Send `temperature` (or `"temperature": 0` for greedy)
to choose another; the run config's `sampling` block and the Chat settings also win over the card. Before 0.2.22 such a request was greedy.

### Inkling-2-Mini: thinking levels

Inkling-2-Mini is trained with a **number** for how much it should think: the chat template writes `Thinking effort level: <n>` ahead of
the conversation, `0` meaning no thinking. Strata sends the number the model was trained with and keeps names for convenience:

| You send | Level written | Notes |
| --- | --- | --- |
| `"none"`, `"off"`, `0`, `"chat_template_kwargs": {"enable_thinking": false}`, Anthropic `"thinking": {"type": "disabled"}` | `0` | No thinking pass; the answer starts at once. |
| `"minimal"` | `0.1` | |
| `"low"` | `0.2` | **The default** when nothing names a level: a request's own level wins, then the level set in the Chat settings shared with other apps, then `reasoning_effort` in the run config (`none`, `low`, `medium` or `high`); only when none of them is set does `low` apply (`STRATA_INKLING_EFFORT` changes that last fallback). |
| `"medium"` | `0.7` | Anthropic `budget_tokens` 2K to 8K. |
| `"high"` | `0.9` | |
| `"xhigh"`, `"max"` | `0.99` | |
| a number from 0 to 0.99 (`"reasoning_effort": 0.5`) | that number | Passed to the template as it is; above 0.99 is 0.99. |

A level above 0 lets the model write its thinking before the answer or a tool call. It comes back where each API puts thinking: chat
completions `message.reasoning_content` (streamed as `delta.reasoning_content`), Anthropic messages a `thinking` content block, the
Responses API a `reasoning` output item with `reasoning_text` content. The thinking tokens are counted in
`usage.completion_tokens_details.reasoning_tokens` (Responses: `output_tokens_details.reasoning_tokens`).

**The thinking cannot run away.** A request's own `reasoning_budget_tokens` (or Anthropic `budget_tokens`) is the limit; without one
the default of its level applies: 1,024 tokens at `none` and `minimal`, 2,048 at `low`, 4,096 at `medium`, 8,192 at `high`, 16,384 at
`xhigh` and `max`. `STRATA_INKLING_THINKING_BUDGET=<tokens>` (config `inkling_thinking_budget`) sets one number for every level, `0`
none; a request's `reasoning_budget_tokens: 0` turns the default off for that request. When the budget is spent the server ends the
thinking with a short wrap-up and the model answers. Whatever `max_tokens` is, a quarter of it (at least 512 tokens, but never more
than half of it) stays for the answer. A reply that still ends with no text and no tool call is retried once with the answer
opened, and if nothing visible can be produced the reply says so (`[No answer: ...]`) with `finish_reason` left as it was: never an
empty string. See [DETAILS.md](DETAILS.md) for the settings.

## NemoChonk-Nano-95B-A7B

[NemoChonk-Nano-95B-A7B-Preview-Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF)
is AtomicChat's GGUF quantization of mistralai's NemoChonk. The publisher's figures are 95B in all
and 7B active, with up to 1,048,576 tokens of context. Its file says `nemochonk`.

**Strata reads the file but does not run it yet.** This version checks the model's metadata and its
tensor layout, and lists the family as unavailable with that reason. It is not offered for download,
and no engine is installed for it. `strata --families` lists what this build runs.

**GSQ-RCO packs work without a separate reader.** GSQ-RCO is a name for GGUF packs of the standard
i-quant types (IQ1_M, IQ2_XXS, IQ2_XS, IQ3_S and their siblings), not a new type. The NemoChonk
runner dequantizes one row at a time through the same path for all of them, and its CUDA path reads
the same types in their GGUF form through the engine's native GEMV kernels.

## Adding or switching models

- **In the app:** the Models page lists every model with its size and whether it fits your computer. Pick one and press the install button.
- **In the Terminal:** `strata launch` has a Model step with the same list and "Use model files I already have".
  `strata models list` shows what is installed. `strata models import <folder or .gguf> --plan` shows what a set of
  files you already have would become, without changing anything.
- **From a source checkout only:** `SETUP.bat` or `./setup.sh --setup` adds another model ([SOURCE_INSTALL.md](SOURCE_INSTALL.md)).

Shared files are reused. In the Terminal, choose a model in `strata launch`, pass an explicit family and model, or use a
saved `--preset`. Add `--restart` when replacing a running launch. Generated `run-<model>` scripts belong to a source
checkout, not to the installed app.

## Speed on your own PC

`--tune quick` and `--tune thorough` measure settings for the selected model, and the app offers tuning too. Results
depend on the backend and machine. All speed measurements, long-context numbers and estimates for other cards are in
[DETAILS.md](DETAILS.md#speed-measured). AMD measurements per card are in [AMD_HIP.md](AMD_HIP.md#rdna4-gfx1201).
Measured Strata on your own PC? See [Community benchmark results](COMMUNITY_BENCHMARKS.md).

<a id="how-fast-is-each-size"></a>

## History / older measurements

These numbers compare the sizes with each other. Newer engines are faster on some cards, and the tables were not
re-measured in full for the current release.

**Measured on:** RTX 5070 (12 GB), Ryzen 5 7600, 64 GB RAM; ISTA-DASLab sizes; engine 0.1.26 (Q2_0 row: engine 0.1.36).

| Size | Writes answers (short chat) | Writes answers (128K context) | Reads your prompt (32K) |
| --- | ---: | ---: | ---: |
| **Q2_0** | 94 tokens/s | 76 tokens/s | 2,650 tokens/s |
| **IQ2_XS** | 79 tokens/s | 63 tokens/s | 2,090 tokens/s |
| **IQ3_XXS** | 62 tokens/s | 49 tokens/s | 1,750 tokens/s |
| **IQ3_S** | 53 tokens/s | 46 tokens/s | 1,620 tokens/s |
| **Coder** (IQ1_M) | 55 tokens/s | 43 tokens/s | 2,180 tokens/s |

**Measured on:** AMD RX 9070 XT (16 GB), Ryzen 9 3900X, 47 GB RAM, Linux; engine before 0.1.40, 2026-10-02. Q2_0 is
above setup's RAM estimate for 47 GB and was installed with `--model Q2_0 --yes`.

| Size | Writes answers (short chat) | Writes answers (128K context) | Reads your prompt (32K) |
| --- | ---: | ---: | ---: |
| **Q2_0** | 60 tokens/s | 48 tokens/s | 1,160 tokens/s |
| **IQ2_XS** | 52 tokens/s | 36 tokens/s | 1,110 tokens/s |
| **Coder** (IQ1_M) | 44 tokens/s | 33 tokens/s | 1,420 tokens/s |

- A token is about three quarters of a word. A 4K prompt reads at 910 to 1,580 tokens/s on the RTX 5070; a 32K prompt takes about 15 seconds with Q2_0.
- The older NVIDIA `--calibrate` run on the RTX 5070 PC raised Coder speed by 7%.

**Measured on:** AMD Radeon AI PRO R9700 (32 GB), Unsloth files, engines before 0.1.45.3 (conditions in [QUANTS.md](QUANTS.md)).

| Size | Story | Code | 32K prompt |
| --- | ---: | ---: | ---: |
| **UD-Q4_K_XL** | 63 tokens/s | 87 tokens/s | 1,110 to 1,320 tokens/s |
| **UD-Q5_K_XL** | 57 to 60 | 82 | 810 to 1,260 |
| **UD-Q6_K_XL** | 54 | 76 | 1,020 |
| **Q8_0** | 53 to 57 | 66 to 74 | 1,230 to 1,300 |
| *IQ3_S, same card* | 75 | 95 | - |

## DeepSeek V4.1 Flash

The Hakua fork retains the DeepSeek family as a compatibility extension after
the corresponding paths were removed from the pinned official source. Its
catalog, setup and protocol adapters remain separate from the Qwen engine.
This does not provide a native Windows DeepSeek engine in the Hakua package.
An actual dedicated engine file must exist before the app can start that family;
the presence of a Qwen engine is insufficient. File presence also does not
qualify the binary's ABI, hardware support or inference quality.

Inspect a selected configuration without downloading or starting a model:

```sh
strata launch --family deepseek41 --plan
```

Use the model's actual metadata and compatible pack/runtime, not its file name,
to determine the family. A dense Qwen3.5 GGUF with DeepSeek in its file name is
still a Qwen model. Read [the fork release limits](HAKUA_RELEASE.md) before
using a historical DeepSeek measurement for a current package or another PC.

