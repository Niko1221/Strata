# Mistral 5 NemoChonk (`strata-nemochonk`)

Native Strata multi-SM CUDA + cross-ISA CPU inference engine for the Mistral 5 NemoChonk architecture, loading both Hugging Face sharded safetensors (`params.json`, `tekken.json`, `consolidated-*.safetensors`) and multi-shard native GGUF (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32`) directly with zero external runtime dependencies.

Supports both preview scales natively from `params.json` or GGUF metadata:
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total, 6.7B active, 63.33 GB native BF16 + MXFP4 safetensors, or 55.00 GiB `Q4_K_M` GGUF)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (422B total, 24B active, including mixed-precision FP8-block32 + MXFP4 + Strata `S4_K`/`S3_K`/`S2_K` checkpoints)

Author: Ruben Torney

Full `512 -> 256K` RTX 3090 (`PL 280W`) benchmark report: [2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

---

## Multi-GPU, Multi-SM CUDA & Cross-CPU Compatibility Matrix

`strata-nemochonk` builds a unified 6-SM release fatbin matching Strata's conventions with **0 bytes stack, 0 bytes local memory, and 0 register spills across all 137 kernels x 6 architectures (822 device functions)**:

| GPU Family | SM Arch | Tensor Core Path | CUDA Toolkit | Status |
|---|---|---|---|---|
| RTX 2060 / 2070 / 2080 / 2080 Ti / T4 (Turing) | `sm_75` | Auto FP16-TC (`CUDA_R_16F` + FP32 acc) + bit-exact BF16 ALU | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| A100 / A30 (Ampere DC) | `sm_80` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 3060 / 3080 / 3090 / A6000 (Ampere) | `sm_86` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Silicon verified (1x & 2x RTX 3090, PL 280W) |
| RTX 4060 Ti / 4070 / 4080 / 4090 / L4 / L40S (Ada) | `sm_89` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Silicon verified (RTX 5080 + 4060 Ti peer) |
| H100 / H200 (Hopper) | `sm_90` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 5070 / 5080 / 5090 / RTX PRO 6000 (Blackwell) | `sm_120` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.8+, 13.x | Silicon verified (RTX 5080, 0 spills) |

Additional platform and topology compatibility:
- **CUDA 11.8 / 12.x / 13.x auto-selection**: standalone CMake auto-selects `75;80;86;89;90;120` on CUDA >= 12.8, `75;80;86;89;90` on CUDA 12.0-12.7, and `75;80;86;89` on CUDA 11.8 unless overridden via `-DCMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`.
- **Windows / MSVC**: links `CUDA_RUNTIME_LIBRARY Shared` (matching Strata `#585`), links `ws2_32` for the built-in HTTP+SSE server, applies `/arch:AVX2` per-TU with MSVC FMA guard (`defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))`), and invokes `strata_utf8_manifest`.
- **Three Multi-GPU Topologies**:
  - **1 GPU (`--gpus 1`)**: full trunk + KV + hot LRU VRAM experts on GPU 0, cold experts on multi-threaded CPU AVX2/NEON.
  - **Symmetric Pipeline (`--gpus 2`)**: block-split pipeline across GPUs (`20/20` Base or `21/19` MTP) with 100% dynamic LRU VRAM experts across both GPUs and 50/50 split KV cache for 256K+ context.
  - **Asymmetric 3-Way Parallel Peer-Direct (`--gpus 1 --peer-device 1 --peer-direct 1`)**: all dense layers, KV cache, and dynamic LRU experts on Primary GPU 0; a static second VRAM expert tier on Peer GPU 1 joined via hardware mapped-flag signaling (`nc_peer_copy_and_signal` + `nc_wait_flag_ge`, zero per-layer `cudaStreamSynchronize`); cold experts overlapped on CPU AVX2. Cuts Host RAM expert usage by ~45% (`29.90 GiB` vs `51.89 GiB` on `Q4_K_M`).
- **Cross-CPU cold-expert ISA**: baseline-ISA coordinator (`nc_cpu_mxfp4.cpp`) with zero-SIGILL runtime CPUID dispatch to isolated `nc_cpu_mxfp4_avx2.cpp` (`AVX2+FMA+F16C`, zero static initializers), native **ARM64 NEON**, and portable scalar fallback.

---

## Architecture Coverage

| Component | Nano-95B | Flash-422B | Native Strata Implementation |
|---|---:|---:|---|
| Hybrid Layer Pattern | 72 sublayers (40 fused blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense) | 92 sublayers (52 fused blocks) | Parsed dynamically from `params.json` or GGUF `nemochonk.*` metadata |
| Wide Residual | 3 streams, `max_forget=0.1` | 3 streams, `max_forget=0.1` | Single-pass `float4` register-cached read+RMSNorm (with fused Q8_1 epilogue) & vectorized `float4` discounted write |
| Gated Delta Product (GDP) | 24 heads, `dk=128`, `dv=64`, `conv_k=4`, `num_householder=3` | 40 heads, `dk=128`, `dv=64`, `decay_lower_bound=-20.0` | Fused 6-in-1 stacked input projection, 3-in-1 fused `conv1d+SiLU` QKV, high-occupancy `128x8` Householder-3 recurrence, `RMSNormGated(norm_before_gate=False)`, on-device 4-slot MTP rollback history |
| DeepSeek Sparse Attention (DSA) | 16 Q / 1 KV (MQA, NoPE, `d=256`), 4 indexer heads, top-2048 | 32 Q / 1 KV (MQA, NoPE, `d=256`), 8 indexer heads, top-2048 | Fused 5-in-1 stacked input projection, 128-bit vectorized Lightning Indexer, 256-thread parallel 11-bit radix top-2048 (supports 256K+ context cleanly), 16-warp Shared-KV MQA decode + Split-KV prefill |
| Latent Shortcut MoE | 512 experts, top-10, `latent=768`, `inter=4096`, `scale=3.16`, bias in `score` space | 512 experts, top-10, `latent=1536`, `inter=7168`, bias in `logit` space | 256-thread parallel `NORMALIZED_SIGMOID` top-10 router, exact `ClampedReLU2(16.0)`, 0B-smem `uint4` MXFP4 and 8-warp smem-grouped DP4A K-quant (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`) GPU kernels, async pinned-ring `copy_stream` LRU (6 experts/prefill chunk), zero-syscall persistent CPU overlap pool |
| Dense Linear Precision | Native BF16 or quantized GGUF (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`/`F16`) kept quantized in VRAM | Native BF16 or FP8-E4M3 block-32 UE8M0 | Unified `NcLinearWeight`: `M<=6` DP4A / `uint4` decode GEMV + Tensor Core prefill GEMM |
| MTP Speculative Decoding | Depth 1..5 (`d=2` optimal), 1 MoE+DSA draft layer | Depth 1..5 | Native safetensors MTP OR external `--mtp-dir` lossless MTP for GGUF checkpoints (bit-exact greedy verification; exact speculative sampling for `--temp > 0`, off with `--mtp-sample 0`) |
| Tokenizer & Serving | Tekken v15 (262,144 vocab) | Tekken v15 (262,144 vocab) | Native `tekken.json` AND embedded GGUF metadata tokenizer; Strata `--serve` line protocol (`terminal/serve/nemochonk_kind.py`) + built-in OpenAI HTTP+SSE `--port` server |

---

## Build

Standalone build (auto-selects multi-SM architectures for CUDA 11.8 / 12.x / 13.x):

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

Explicit 6-SM fatbin with `ptxas` register/spill verification:

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120" -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build build-nemochonk -j
```

Or integrated into the main Strata engine build (`-DSTRATA_BUILD_NEMOCHONK=ON`).

---

## Quick Usage

### 1. Native GGUF (`Q4_K_M`, 55 GiB) with 2x RTX 3090 Peer-Direct or Pipeline

```sh
# 2x GPU Asymmetric Peer-Direct (lowest Host RAM: 29.9 GiB, fastest prefill up to 1,097 tok/s)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --chat "Explain Gated Delta Product recurrence in three bullets." --gen 256

# 2x GPU Symmetric Pipeline + external lossless MTP (d=2, up to 130-145 tok/s sustained)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 2 --ctx 16384 --promote 3 \
  --chat "Write a Python LRU cache." --gen 512
```

### 2. Built-In OpenAI HTTP+SSE Server & Strata Web UI

`strata-nemochonk --port` serves `/v1/chat/completions` (streaming SSE with `[THINK]...[/THINK]` parsed into `reasoning_content` + `content`, UTF-8 boundary buffering, `usage`, and `timings`), `/v1/models`, `/props`, and `/health` with zero third-party dependencies:

```sh
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 32768 --promote 3 \
  --port 8081 --host 127.0.0.1 --served-model-name nemochonk-nano-95b-q4km
```

In **Strata Web UI**, add an OpenAI-compatible connection pointing to `http://127.0.0.1:8081/v1` (or launch via Strata TUI / `strata serve`, which speaks the native `--serve` stdin/stdout protocol wired in `terminal/serve/nemochonk_kind.py`).

---

## Verification & Quality Gates

- **Unit tests (`nc_unit_test`)**: 20/20 PASS across MXFP4, GDP Householder-3, DSA 256K parallel radix top-2048 (`bad=0` over 65,536 scores), FP8-E4M3 block-32, Strata `S4_K`/`S3_K`/`S2_K` CUDA DP4A (`cos=1.0000000`), all 5 GGUF K-quant formats (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`, `cos=0.999983-1.000000`), fused Q8_1 epilogues (`0` byte diff), MQA-16 Shared-KV (`cos=0.9999987`), and Peer Direct Signal (`GPU1 -> GPU0`, `cos=0.9999999`).
- **TUI & serve unit tests**: `PYTHONPATH=terminal python3 -m unittest tests.test_setup_nemochonk -v` -> 7/7 PASS.
- **FP32 NumPy parity**: `block_00..04` real-weight taps verified at `cos = 0.9999943 - 0.9999951`.
- **Bit-exact greedy parity**: `diff -u` verified **0 diff** between `1x GPU` vs `2x GPU Peer-Direct` (64 tokens), `BF16 Base` vs `BF16 MTP` (80 tokens), and `Q4_K_M Base` vs `Q4_K_M + --mtp-dir` (64 tokens).
- **Long-context DSA verification (> 2,048 tokens)**: exact needle recall at `7,073` prompt tokens (`STRATA-NEMOCHONK-7391-ALPHA`, `722.24 tok/s` pp, `91.35 tok/s` tg).
- **Strata CI gates**: `check_no_ggml.py` (sources + binaries), `check_no_mmq.py` (822 device functions), `check_isa_guard.py` (0 wide-ISA violations), `check_links.py`, and 0 register spills across `sm_75;80;86;89;90;120`.

---

## Benchmarks Summary (1x & 2x RTX 3090, PL 280W)

All measurements on 2x NVIDIA GeForce RTX 3090 (`sm_86`, **enforced power limit `PL 280W` per GPU**), AMD Ryzen Threadripper PRO 3945WX (22 AVX2 threads), 125 GiB DDR4, CUDA 13.2.86, driver `595.112.07`. Full context tables (`512 -> 262,144`) and commands are in [docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

### Complete 1x & 2x RTX 3090 (`PL 280W`) Summary (`--ctx 262272`, 512 -> 256K)

| Model & Configuration (`PL 280W`) | Hardware | Host RAM | pp 16K | pp 256K | tg 2K | tg 64K | tg 128K | tg 256K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Pipeline MTP `d=2` (`--gpus 2 --mtp-dir`) | 2x RTX 3090 | 53.48 GiB | 799.9 | 551.4 | **130.84** | 100.02 | 94.87 | 73.35 |
| `Q4_K_M` Pipeline Base (`--gpus 2`) | 2x RTX 3090 | 51.89 GiB | 885.8 | 585.7 | 104.59 | 98.38 | **97.16** | **94.70** |
| `Q4_K_M` Peer-Direct MTP `d=2` (`--peer-direct 1 --mtp-dir`) | 2x RTX 3090 | 31.55 GiB | 953.9 | 609.3 | 111.22 | **102.70** | 95.60 | 69.80 |
| `Q4_K_M` Peer-Direct Base (`--peer-direct 1`) | 2x RTX 3090 | 29.90 GiB | 1,097.3 | 661.8 | 95.38 | 93.24 | 90.87 | 89.54 |
| `Q4_K_M` Single-GPU MTP `d=2` (`--gpus 1 --mtp-dir`) | 1x RTX 3090 | 53.48 GiB | 416.7 | 393.3 | **74.29** | 65.45 | 67.03 | 53.23 |
| `Q4_K_M` Single-GPU Base (`--gpus 1`) | 1x RTX 3090 | 51.89 GiB | 483.1 | 448.0 | 63.35 | 60.01 | 59.10 | **58.42** |
| `BF16+MXFP4` Peer-Direct MTP `d=2` (`--mtp 1`) | 2x RTX 3090 | 24.28 GiB | 986.7 | 609.5 | 85.92 | 87.13 | 67.87 | 68.13 |
| `BF16+MXFP4` Peer-Direct Base (`--peer-direct 1`) | 2x RTX 3090 | **22.66 GiB** | **1,118.7** | **662.3** | 66.06 | 64.76 | 63.87 | 62.93 |

Peak short/long-form highlights (`PL 280W`):
- `Q4_K_M` Pipeline MTP `d=2` (`--ctx 16384`, 10,831 tokens real code): **`144.97 tok/s` sustained** (`98.7%` VRAM hit, `81.4%` MTP accept).
- `Q4_K_M` Peer-Direct MTP `d=2` (`--ctx 8192`, 4K prompt): **`133.13 tok/s`** (`980.62 tok/s` pp, `96.3%` VRAM hit).
- Official `BF16 + MXFP4` Peer-Direct MTP `d=2` (`--ctx 16384`, 11,600 tokens real code, `24.28 GiB` Host RAM): **`109.32 tok/s` sustained** (`98.0%` VRAM hit, `82.2%` MTP accept).
