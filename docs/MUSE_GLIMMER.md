# Meta Muse-Glimmer 1.5 30B (`strata-glimmer`)

This guide covers running **Meta Muse-Glimmer 1.5 30B** in Strata: supported graphics cards, all 41 built-in quantizations, KV cache formats, DFlash-2 drafting rules (including 12 GB cards), Elastic GPU Vision, and default sampling behavior.

## Quick start

```sh
strata launch --family glimmer --model GSQ-RCO-IQ3_S
```

Or pick **Meta Muse-Glimmer 1.5 30B** from the **Models** screen in the Strata desktop app. Strata automatically downloads the pinned GGUF build along with the **DFlash-2** drafter (`1.53 GiB`) and **Vision** (`mmproj-Q8_0`, `1.91 GiB`) companions, verifies every file's SHA-256 checksum, and picks the right KV format and placement for your hardware with zero environment variables required.

## Architecture overview

Muse-Glimmer 1.5 30B runs on its dedicated Strata shape engine (`strata-glimmer`, shape `glimmer`, architecture `muse-glimmer`):

| Property | Value |
| --- | --- |
| Total layers | 52 (39 local sliding-window layers + 13 global attention layers) |
| Sliding window | 2,048 tokens on the 39 local layers (kept in a fixed-size ring) |
| Hidden / FFN size | 6,656 hidden · 19,968 FFN intermediate |
| Attention geometry | 32 query heads · 2 KV heads (GQA-16) · 128 head dimension |
| Vocabulary | 202,048 tokens |
| Context length | 131,072 default · supports 4,096 up to 1,048,576 (1M) |
| Concurrent slots | `--parallel 1..64` (default `1`) |
| Vision encoder | ViT-G/14 (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 1.91 GiB; optional `BF16`, 3.59 GiB) |
| Speculative drafter | DFlash-2 (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, 1.53 GiB) + zero-VRAM Suffix lookahead |
| License | Apache-2.0 (+ Meta Muse Glimmer 1.5 `USAGE_POLICY.md`) |

## Supported GPUs and platforms

| Vendor | Hardware | Operating systems | Notes |
| --- | --- | --- | --- |
| **NVIDIA (CUDA 13)** | RTX 20 / 30 / 40 / 50 series, RTX PRO Blackwell, L4/L40S/A100/H100 (`sm_75`–`sm_120`) | Windows, Linux x86-64 | Single and multi-GPU (`--gpus 2+`); NVFP4 native Tensor Cores on Blackwell |
| **NVIDIA (CUDA 12)** | GTX 10 series (`sm_61`), Tesla P40, Tesla V100 (`sm_70`), or driver 575–579 | Windows, Linux x86-64 | Use the CUDA 12 engine package ([Older NVIDIA GPUs](OLDER_GPUS.md)) |
| **NVIDIA DGX Spark** | GB10 (`sm_121`, 128 GB UMA) | Linux ARM64 | Unified memory pool, full GPU + DFlash-2 + GPU Vision |
| **AMD Radeon (ROCm / HIP)** | RX 9060 / 9070 & AI PRO R9700 (`RDNA 4`), RX 7600–7900 (`RDNA 3`), RX 6700–6900 (`RDNA 2`), Ryzen AI Max / Strix Halo (`RDNA 3.5`) | Windows, Linux x86-64 | Linux packages ship verified ROCm libraries ([AMD setup](AMD_HIP.md)) |
| **Intel Arc (SYCL)** | Arc Pro B70 / B580 (`Battlemage`) | Windows, Linux x86-64 | Native SYCL kernels with packed KV support ([Intel Arc setup](INTEL_ARC.md)) |
| **Apple Silicon (Metal)** | M1 / M2 / M3 / M4 / M5 Macs (macOS 15+) | macOS ARM64 | Unified memory with Metal GPU Vision ([Mac setup](MAC.md)) |

On discrete cards smaller than the chosen model file (for example 8–10 GB cards), `strata-glimmer` streams FFN layers past `--tier-hot N` from pinned host RAM so the model still starts cleanly.

## All 41 built-in quantizations

Strata orders providers **ISTA-DASLab (GSQ-RCO) → Unsloth → Meta official → Kujirachan CHiPS-Abliterated**. Every built-in file is pinned to an exact repository commit, byte size, and SHA-256 digest.

### 1. ISTA-DASLab GSQ-RCO (4 builds — recommended)

Source: [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (Apache-2.0, also hosts the default `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` and `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` companions).

| Build ID | Aliases | Size | Recommended hardware | Notes |
| --- | --- | ---: | --- | --- |
| `GSQ-RCO-IQ2_XS` | `2.5`, `IQ2_XS` | 10.23 GiB | 12 GB GPU (or 8–10 GB hybrid) | 2.50 bpw (95.9% recovery); fits 12 GB GPUs with DFlash-2 |
| `GSQ-RCO-IQ2_S` | `2.75`, `IQ2_S` | 10.99 GiB | 12–16 GB GPU | 2.75 bpw (98.1% recovery); compact high-precision build |
| `GSQ-RCO-IQ3_XXS` | `3.0`, `IQ3_XXS` | 11.76 GiB | 16 GB GPU | 3.00 bpw (99.7% recovery); full GPU + DFlash-2 on 16 GB cards |
| `GSQ-RCO-IQ3_S` *(default)* | `3.25`, `IQ3_S` | 12.52 GiB | 16–24 GB GPU | 3.24 bpw (98.8% recovery); all-round default with DFlash-2 |

### 2. Unsloth Dynamic & Standard (16 builds: 7 primary + 9 extended)

Source: [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (Apache-2.0).

| Build ID | Tier | Aliases | Size | Recommended hardware |
| --- | --- | --- | ---: | --- |
| `NVFP4` | Primary | — | 15.24 GiB | 20–24 GB Blackwell (native FP4 Tensor Cores) |
| `UD-Q4_K_XL` | Primary | `UD-Q4_K_M`, `Q4_K_M` | 14.61 GiB | 20–24 GB GPU |
| `UD-IQ4_XS` | Primary | — | 14.60 GiB | 16–24 GB GPU |
| `UD-Q5_K_XL` | Primary | — | 20.28 GiB | 24–32 GB GPU |
| `UD-Q6_K_XL` | Primary | — | 24.44 GiB | 32 GB+ GPU (recommended default for 30 GB+ cards) |
| `Q8_0` | Primary | `UD-Q8_K_XL`, `Q8_K_XL` | 27.58 GiB | 32 GB+ GPU or 64 GB+ UMA |
| `BF16` | Primary | — | 51.90 GiB | 64–128 GB UMA or multi-GPU |
| `UD-Q5_K_L` | Extended | — | 18.41 GiB | 24 GB GPU |
| `UD-Q5_K_M` | Extended | — | 17.88 GiB | 24 GB GPU |
| `UD-Q3_K_XL` | Extended | — | 13.15 GiB | 16–20 GB GPU |
| `UD-IQ3_M` | Extended | — | 12.44 GiB | 16 GB GPU |
| `UD-IQ3_XXS` | Extended | — | 12.22 GiB | 16 GB GPU |
| `UD-Q2_K_XL` | Extended | — | 11.58 GiB | 12–16 GB GPU |
| `UD-IQ2_M` | Extended | — | 11.41 GiB | 12–16 GB GPU |
| `UD-IQ2_XS` | Extended | — | 10.72 GiB | 12 GB GPU |
| `UD-IQ2_XXS` | Extended | — | 10.00 GiB | 12 GB GPU (or 8–10 GB hybrid) |

### 3. Meta Official (1 build)

Source: [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).

| Build ID | Size | Notes |
| --- | ---: | --- |
| `INT4-Q4_K` | 14.61 GiB | Official Meta QAD INT4-Q4\_K release |

### 4. Kujirachan CHiPS-Abliterated GSQ-RCO (4 builds)

Source: [Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF) (Apache-2.0; shares the default DFlash-2 and Vision companions).

| Build ID | Alias | Size |
| --- | --- | ---: |
| `GSQ-RCO-CHiPS-IQ2_XS` | `GSQ-RCO-CHIPS-ABLITERATED-IQ2_XS` | 10.23 GiB |
| `GSQ-RCO-CHiPS-IQ2_S` | `GSQ-RCO-CHIPS-ABLITERATED-IQ2_S` | 10.99 GiB |
| `GSQ-RCO-CHiPS-IQ3_XXS` | `GSQ-RCO-CHIPS-ABLITERATED-IQ3_XXS` | 11.76 GiB |
| `GSQ-RCO-CHiPS-IQ3_S` | `GSQ-RCO-CHIPS-ABLITERATED-IQ3_S` | 12.52 GiB |

### 5. Kujirachan CHiPS-Abliterated Unsloth (16 builds: 7 primary + 9 extended)

Source: [Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) (Apache-2.0; shares the default DFlash-2 and Vision companions).

| Build ID | Tier | Size |
| --- | --- | ---: |
| `CHiPS-NVFP4` | Primary | 15.24 GiB |
| `CHiPS-UD-Q4_K_XL` | Primary | 14.61 GiB |
| `CHiPS-UD-IQ4_XS` | Primary | 14.60 GiB |
| `CHiPS-UD-Q5_K_XL` | Primary | 20.28 GiB |
| `CHiPS-UD-Q6_K_XL` | Primary | 24.44 GiB |
| `CHiPS-Q8_0` | Primary | 27.58 GiB |
| `CHiPS-BF16` | Primary | 51.90 GiB |
| `CHiPS-UD-Q5_K_L` | Extended | 18.41 GiB |
| `CHiPS-UD-Q5_K_M` | Extended | 17.88 GiB |
| `CHiPS-UD-Q3_K_XL` | Extended | 13.15 GiB |
| `CHiPS-UD-IQ3_M` | Extended | 12.44 GiB |
| `CHiPS-UD-IQ3_XXS` | Extended | 12.22 GiB |
| `CHiPS-UD-Q2_K_XL` | Extended | 11.58 GiB |
| `CHiPS-UD-IQ2_M` | Extended | 11.41 GiB |
| `CHiPS-UD-IQ2_XS` | Extended | 10.72 GiB |
| `CHiPS-UD-IQ2_XXS` | Extended | 10.00 GiB |

All 16 `CHiPS-*` builds also accept the `CHIPS-ABLITERATED-<QUANT>` alias (for example `CHIPS-ABLITERATED-UD-Q4_K_XL`).

## KV cache formats and conversation parking

Because 39 of Muse-Glimmer's 52 layers use a fixed 2,048-token sliding window, only the 13 global layers grow linearly with context length. Strata supports seven `--kv` values for global KV storage (and `--kv-swa` for sliding-window layers):

| Format | Description |
| --- | --- |
| `auto` *(default)* | Picks the highest-precision format that fits your GPU VRAM and requested context |
| `fp16` | Full 16-bit KV cache (default on 30 GB+ / UMA up to 128K with `<= 4` slots, and 22–29 GB cards up to 64K) |
| `q8_0` | 8-bit quantized KV cache (default on 22–29 GB cards above 64K, and large multi-slot/long-context non-Blackwell runs) |
| `q5_0` | 5-bit packed KV cache (well-suited for Intel Arc SYCL and tight contexts) |
| `q4_1` | 4-bit packed KV cache with bias (default on `<= 20 GB` non-Blackwell cards at 128K+) |
| `nvfp4` | Native 4-bit FP4 KV cache (default on `<= 20 GB` Blackwell `sm_120+` GPUs and high-slot Blackwell runs) |
| `q4_0` | Compact symmetric 4-bit KV cache for maximum context headroom |

**Conversation parking in host RAM (`--slot-cache-mib`):** When coding agents send short side requests (such as title generation) between turns of a long chat, pass `--slot-cache-mib 4096` (or set `"slot_cache_mib": 4096` in the run config) so Strata parks evicted conversations in host RAM and restores them instead of re-reading the entire prompt.

## DFlash-2 drafter rules (12 GB+ cards)

Muse-Glimmer uses two lossless speculative decoding mechanisms together:

1. **DFlash-2 neural drafter** (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.53 GiB`), pinned ahead of optional caches whenever enabled.
2. **Suffix lookahead** (`--suffix`, zero VRAM overhead), which proposes matching token spans from the prompt and conversation history.

Automatic DFlash-2 placement follows strict VRAM headroom gates (`terminal/strata_control/glimmer_fit.py`):

| GPU memory tier | Default DFlash-2 behavior | Host selector (`--host-selector`) | Why |
| --- | --- | --- | --- |
| **Unified memory `>= 16 GiB`** (Mac, Strix Halo, DGX Spark) | **Enabled** for all builds | `0` (on GPU) | Shared pool holds weights, KV, and drafter without CPU spill |
| **Discrete GPU `>= 15 GiB`** (16 GB, 24 GB, 32 GB+ cards) | **Enabled** for all builds | `1` on 16 GB, `0` on `> 16.5 GB` | Full model + DFlash-2 fit cleanly in VRAM |
| **Discrete GPU `11.5–15 GiB`** (12 GB cards, e.g. RTX 3060 / 4070 Ti / 5070) | **Enabled ONLY for `GSQ-RCO-IQ2_XS` and `GSQ-RCO-CHiPS-IQ2_XS`**; off by default for larger builds | `1` (host-side selector saves VRAM) | On 12 GB cards, pairing `IQ3_S` or `Q4_K` with the 1.53 GiB drafter spills ~11 FFN layers to host RAM and hurts net speed |
| **Discrete GPU `< 11.5 GiB`** (6–10 GB cards) | **Disabled** (uses zero-VRAM Suffix lookahead) | `1` | Keeps maximum FFN layers on GPU while streaming overflow from pinned RAM |

To override automatic drafting for a launch:

```sh
strata launch --family glimmer --model GSQ-RCO-IQ2_XS --drafting on
strata launch --family glimmer --model GSQ-RCO-IQ3_S --drafting off
```

## Elastic GPU Vision

Muse-Glimmer reads images through its ViT-G/14 vision companion (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `1.91 GiB`; optional `BF16`, `3.59 GiB`):

- **Universal Dynamic Elastic GPU Vision (`--vision-mode auto`, default):** Encodes images on the GPU on demand — elastically lending non-resident or expandable VRAM when memory is tight — and **immediately releases vision VRAM once encoding finishes** (`0 MiB` idle VRAM and `0%` text decode regression). On cards with plenty of free headroom (`>= ViT + 1 GiB` free with all weights resident), Strata can keep the encoder warm for back-to-back image turns.
- **CPU fallback (`--vision-mode cpu`):** Available explicitly or automatically when the vision encoder cannot fit on the GPU even after elastic shedding.
- **High-resolution window attention (`> 448×448`):** Images larger than `448×448` use the model's native 32×32 patch window attention (with global attention on every fourth layer and the final layer), accurately reading dense screenshots and small text.
- **Turn vision off completely:** Pass `--vision off` in `strata launch` (or disable **Read pictures** in the desktop app).

## Default sampling (`temperature=1.0`) and reasoning effort

Strata applies the official Muse-Glimmer 1.5 model-card defaults verbatim:

| Setting | Official default | Notes |
| --- | --- | --- |
| `temperature` | **`1.0`** | Real chat and agent workloads run at `temperature=1.0` |
| `top_p` | `0.95` | Nucleus sampling threshold |
| `top_k` | `64` | Top-k token filter |
| `reasoning_effort` | `xhigh` | Supported levels: `low` (8), `medium` (32), `high` (256), `xhigh` (512) |

**Important when benchmarking or comparing speed:** Always measure at **`temperature=1.0` as well as greedy `temperature=0`**. Suffix text lookup triggers only at `temperature=0`, so greedy-only benchmarks on repetitive prompts can significantly overstate real-world conversational speed at the model's default `temperature=1.0`.

**Control tokens (handled automatically by `strata serve`):**
- Stop tokens: `<|eot|>` (`200008`) and `<|end_of_text|>` (`200001`).
- Channel delimiter: `<|eom|>` (`200007`) switches between thinking, tool calls, and final user output and is **never** treated as a stop token.

## Common command-line options

| Option (`strata launch`) | Engine flag (`strata-glimmer`) | Purpose |
| --- | --- | --- |
| `--family glimmer --model <BUILD>` | `--model <PATH>` | Select any of the 41 built-in builds or a local GGUF |
| `--context 128k` | `--ctx 131072` | Set context length (`4k` to `1m`, default `128k`) |
| `--kv auto\|fp16\|q8_0\|q5_0\|q4_1\|nvfp4\|q4_0` | `--kv <FMT>` | Choose global KV cache format |
| `--drafting auto\|on\|off` | `--draft <PATH>` | Control DFlash-2 speculative drafter |
| `--vision on\|off\|gpu\|cpu` | `--mmproj <PATH> --vision-mode <MODE>` | Control Vision companion and device placement |
| `--parallel N` | `--parallel N` | Concurrent request slots (`1..64`) |
| `--gpu 0,1` | `--gpus 2` | Multi-GPU pipeline / layer split |
| `--set slot-cache-mib=4096` | `--slot-cache-mib 4096` | Host-RAM conversation parking budget (MiB) |
| `--set tier-hot=N` | `--tier-hot N` | Number of FFN layers pinned on GPU (layers past `N` stream from pinned host RAM) |

For full server API details, tool-calling options, and general troubleshooting, see [Technical reference](DETAILS.md), [Terminal launch](TERMINAL_LAUNCH.md), and [Troubleshooting](TROUBLESHOOTING.md).
