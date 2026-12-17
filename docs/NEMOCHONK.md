# Mistral 5 NemoChonk (`strata-nemochonk`)

Native Strata multi-SM CUDA + cross-ISA CPU inference engine for the Mistral 5 NemoChonk architecture, loading Hugging Face sharded safetensors checkpoints directly (`params.json`, `tekken.json`, `consolidated-*.safetensors`) with zero external runtime dependencies (no llama.cpp, no GGML).

Supports both preview scales natively from `params.json`:
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total, 6.7B active, 63.33 GB native BF16 + MXFP4 safetensors)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (422B total, 24B active, including mixed-precision FP8-block32 + MXFP4 + Strata `S4_K`/`S3_K`/`S2_K` checkpoints)

Author: Ruben Torney

---

## Multi-GPU, Multi-SM CUDA & Cross-CPU Compatibility Matrix

`strata-nemochonk` builds a unified multi-SM fatbin matching Strata's release conventions with **0 bytes stack, 0 bytes local memory, and 0 register spills across all 47 kernels x 6 architectures (282 device functions)**:

| GPU Family | SM Arch | Tensor Core Path | CUDA Toolkit | Status |
|---|---|---|---|---|
| RTX 2060 / 2070 / 2080 / 2080 Ti / T4 (Turing) | `sm_75` | Auto FP16-TC (`CUDA_R_16F` + FP32 acc) + bit-exact BF16 ALU | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| A100 / A30 (Ampere DC) | `sm_80` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 3060 / 3080 / 3090 / A6000 (Ampere) | `sm_86` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Silicon verified (1x & 2x RTX 3090) |
| RTX 4070 / 4080 / 4090 / L4 / L40S (Ada) | `sm_89` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| H100 / H200 (Hopper) | `sm_90` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 5070 / 5080 / 5090 / RTX PRO 6000 (Blackwell) | `sm_120` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.8+, 13.x | Verified fatbin (0 spills) |

Additional platform and topology compatibility:
- **CUDA 11.8 / 12.x / 13.x auto-selection**: standalone CMake auto-selects `75;80;86;89;90;120` on CUDA >= 12.8, `75;80;86;89;90` on CUDA 12.0-12.7, and `75;80;86;89` on CUDA 11.8 unless overridden via `-DCMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`.
- **Windows / MSVC**: links `CUDA_RUNTIME_LIBRARY Shared` (matching Strata `#585`), applies `/arch:AVX2` per-TU, and invokes `strata_utf8_manifest` when integrated.
- **1 to 8 GPUs (homogeneous or heterogeneous VRAM)**: VRAM-proportional block placement (preserving exact split 21 on symmetric 2-GPU Nano-95B) plus automatic pairwise P2P (`cudaMemcpyPeerAsync`) with pinned host-bridge fallback when PCIe ACS disables P2P.
- **Cross-CPU cold-expert ISA**: baseline-ISA coordinator (`nc_cpu_mxfp4.cpp`) with zero-SIGILL runtime CPUID dispatch to isolated `nc_cpu_mxfp4_avx2.cpp` (`AVX2+FMA`, zero static initializers), native **ARM64 NEON** (`vqtbl1q_s8` + `vmlaq_f32`), and portable scalar fallback.

---

## Architecture Coverage

| Component | Nano-95B | Flash-422B | Native Strata Implementation |
|---|---:|---:|---|
| Hybrid Layer Pattern | 72 sublayers (40 fused blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense) | 92 sublayers (52 fused blocks) | Parsed dynamically from `params.json` `hybrid_layer_pattern` |
| Wide Residual | 3 streams, `max_forget=0.1` | 3 streams, `max_forget=0.1` | Single-pass `float4` register-cached read+RMSNorm & vectorized `float4` discounted write |
| Gated Delta Product (GDP) | 24 heads, `dk=128`, `dv=64`, `conv_k=4`, `num_householder=3` | 40 heads, `dk=128`, `dv=64`, `decay_lower_bound=-20.0` | Fused 6-in-1 stacked input projection (`wq+wk+wv+wo_gate+w_decay+w_beta`), 192-block high-occupancy `128x8` Householder-3 recurrence, `RMSNormGated(norm_before_gate=False)`, on-device 4-slot MTP rollback history |
| DeepSeek Sparse Attention (DSA) | 16 Q / 1 KV (MQA, NoPE, `d=256`), 4 indexer heads, top-2048 | 32 Q / 1 KV (MQA, NoPE, `d=256`), 8 indexer heads, top-2048 | Fused 5-in-1 stacked input projection, Lightning Indexer (`LayerNorm` + ReLU dot + 4-pass GPU radix top-2048), Split-KV full (`<=2048`) and sparse (`>2048`) MQA |
| Latent Shortcut MoE | 512 experts, top-10, `latent=768`, `inter=4096`, `scale=3.16`, bias in `score` space | 512 experts, top-10, `latent=1536`, `inter=7168`, bias in `logit` space | 256-thread parallel `NORMALIZED_SIGMOID` top-10 router, `ClampedReLU2(16.0)`, 0B-smem 128-bit `uint4` register-only `0xC8643210u` MXFP4 GPU kernels (8-lane `w1` / 32-lane `w2`), async pinned-ring `copy_stream` LRU promotions, zero-syscall persistent CPU overlap pool |
| Dense Linear Precision | Native BF16 (auto-detected) | Native BF16 or FP8-E4M3 block-32 UE8M0 (`.qscale_weight`/`.weight_scale`/`.weight_scale_inv`) | Unified `NcLinearWeight`: `M=1` specialized `__ldg uint4` GEMV (~871 GB/s on RTX 3090), `M<=4` vectorized GEMV, cuBLAS BF16-TC (`sm_80+`) / FP16-TC (`sm_75`) prefill |
| Routed Expert Quantization | Native OCP MXFP4 (`w1/w2.weight` + `weight_scale`) | Mixed OCP MXFP4 (VRAM) + Strata `S4_K`/`S3_K`/`S2_K` (`fwht64` GPU DP4A + CPU AVX2 `gemm_sk_q8_1`) | Auto-detected per expert; zero-duplication direct-to-VRAM streaming when `vram_slots >= mxfp4_count` or `--promote 0` |
| Tokenizer & Chat Template | Tekken v15 (262,144 vocab) | Tekken v15 (262,144 vocab) | Native C++20 BPE encoder/decoder + Mistral v15 `[MODEL_SETTINGS]`, `[INST]`, `[THINK]` formatter |
| Multi-Token Prediction (MTP) | 1-layer DSA + Shortcut MoE, depth 3 | 1-layer DSA + MoE (`shortcut_moe` auto-detected) | Zero-replay on-device GDP history rollback + batched `Vlen<=4` `lm_head` verification + batched multi-chunk prefill catchup |
| Multi-GPU & Engine Protocol | 1-8 CUDA GPUs + `--serve` | 1-8 CUDA GPUs + `--serve` | VRAM-proportional pipeline + pairwise P2P + Strata stdin/stdout `--serve` line protocol |

---

## Build

### Standalone (multi-SM fatbin auto-detected from CUDA version)

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

To target a single card quickly, pass `-DCMAKE_CUDA_ARCHITECTURES=86` (or `native`). Pass `-DNEMOCHONK_PTXAS_VERBOSE=ON` to inspect per-SM register counts and spills.

### Integrated inside Strata `engine/`

```sh
cmake -S engine -B build-engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_BUILD_NEMOCHONK=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120"
cmake --build build-engine --target strata-nemochonk nc_unit_test -j
```

---

## Usage

### Inspect checkpoint metadata

```sh
./strata-nemochonk --info --model /path/to/NemoChonk-Nano-95B-A7B-Preview
```

### Interactive generation (2x RTX 3090 with MTP)

Use `--promote 3` (default, async `copy_stream` LRU) for maximum sustained throughput (**92.9 tok/s** decode, **821 tok/s** prefill), or `--promote 0` for lowest host RAM footprint (**11.01 GiB** host experts, **96.1 tok/s** on math prompts):

```sh
./strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 2 --mtp 1 --mtp-depth 3 \
  --reasoning low \
  --chat "Write a Python function is_prime(n) and count how many primes are strictly less than 30." \
  --gen 256 --temp 0
```

### Single 24 GB GPU (1x RTX 3090)

```sh
./strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 1 --promote 3 --mtp 1 --mtp-depth 3 \
  --chat "Explain Mixture-of-Experts routing in three concise sentences." \
  --gen 256 --temp 0
```

### Reproducible Benchmark Runner

```sh
./strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 2 --ctx 8192 --promote 3 --mtp 1 --mtp-depth 3 \
  --bench --pp 512,2048,4096 --tg 128 --repeats 2
```

### Strata `--serve` Line Protocol

```sh
./strata-nemochonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview --gpus 2 --mtp 1 --serve
```

Emits `INFO ...`, `READY <max_ctx> 2`, and accepts `GEN <max_new> [temperature=...] <comma_token_ids>` and `QUIT`.

---

## Mixed-Precision Safetensors Spec (Flash-422B / Custom Quants)

`strata-nemochonk` auto-detects per-tensor and per-expert quantization directly from safetensors metadata:

1. **Dense linears**:
   - `BF16` (`<prefix>.weight`)
   - `F8_E4M3` (`<prefix>.weight` dtype `F8_E4M3` + companion `<prefix>.qscale_weight` or `.weight_scale` or `.weight_scale_inv` in `U8`/`F8_E8M0` UE8M0 or `F32` power-of-two per 32-weight block).
   - Keep `tok_embeddings.weight`, `output.weight`, `gate.weight`, norms, and indexer norms in `BF16` (1D norms/biases also accept `F32`, auto-converted on load).
2. **Routed experts** (`layers.{L}.experts.{e}` and `mtp_layers.0.experts.{e}`):
   - **OCP MXFP4** (VRAM-prioritized): `w1.weight` (`U8`), `w1.weight_scale` (`U8`), `w2.weight` (`U8`), `w2.weight_scale` (`U8`).
   - **Strata `S4_K` / `S3_K` / `S2_K`** (`fwht64` + `Q8_1_G64`, 256-weight superblocks): `w1.s4k`+`w2.s4k`, `w1.s3k`+`w2.s3k`, or `w1.s2k`+`w2.s2k`.
   - When all MXFP4 experts in a layer fit in VRAM (`vram_slots >= mxfp4_count`) or `--promote 0` is set, VRAM-pinned MXFP4 experts stream straight from disk into VRAM with zero duplicate host RAM copy.

---

## Verification & Strata CI Gates

1. **All 6 Strata CI checkers PASS (0 violations)**:
   - `tools/check_cuda_spills.py`: **47 kernels x 6 SMs (`sm_75, sm_80, sm_86, sm_89, sm_90, sm_120` = 282 device entries), 0 stack, 0 local memory, 0 spills**
   - `tools/check_no_ggml.py --sources` & binary check: **CLEAN**
   - `tools/check_no_mmq.py` (282 device functions): **CLEAN**
   - `tools/check_isa_guard.py` (607 functions): **0 wide-ISA violations**
   - `tools/check_links.py`: **all local links resolve**
2. **All 8 unit tests (`nc_unit_test`) PASS**:
   - MXFP4 batched CPU (AVX2) vs GPU (CUDA): `cos=1.0000000`, `max_abs=0.031250`
   - MXFP4 grouped 5-token GPU (0B-smem `uint4`) vs CPU: `cos=1.0000000`
   - GDP Householder-3 recurrence (`128x8`) GPU vs FP32 CPU ref: `max_abs=0.000000`
   - DSA Lightning Indexer top-2048 over 2,500 tokens: `bad=0`
   - FP8-E4M3 block-32 CUDA GEMV (`M=1`) `rel=1.26e-07`, GEMM (`M=8`) `cos=1.0000000`
   - Grouped 5-token AVX2 MXFP4 vs single-token: `rel=2.37e-08`, `max_abs=0.004883`
   - CUDA `S4_K` / `S3_K` / `S2_K` (`fwht64` + `STRATA_DP4A`) vs Strata CPU `sk_codecs.cpp`: `cos=1.0000000` (`max_abs <= 8e-6`)
   - Parallel 256-thread MoE router (both `score` and `logit` bias spaces): `id_mismatch=0`, `max_w_diff <= 6e-8`
3. **Real-weight FP32 NumPy reference parity** (`NemoChonk-Nano-95B`, `T=10`, blocks 0..4):
   - Block 0 (GDP+Dense): `cos=0.9999951`, `rel=0.00393`
   - Block 1 (GDP+Dense): `cos=0.9999948`, `rel=0.00374`
   - Block 2 (GDP-only):  `cos=0.9999945`, `rel=0.00374`
   - Block 3 (DSA+MoE):   `cos=0.9999943`, `rel=0.00374`
   - Block 4 (GDP+MoE):   `cos=0.9999945`, `rel=0.00379`
4. **Lossless MTP greedy parity**: `diff -u` verified 100% bit-exact token-for-token identical output across 80 generated tokens between `--mtp 0 --temp 0` and `--mtp 1 --mtp-depth 3 --temp 0`.

---

## Benchmarks (Real Silicon)

**Test System**:
- GPUs: 2x NVIDIA GeForce RTX 3090 (24 GB GDDR6X each, `sm_86`, PCIe Gen4 x16, P2P=0)
- CPU: AMD Ryzen Threadripper PRO 3945WX (12C / 24T, 22 AVX2+FMA worker threads)
- RAM: 125 GiB DDR4
- Toolkit: CUDA 13.2.86, GCC 13.3, Ubuntu Linux
- Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (63.33 GB native BF16 + MXFP4 safetensors, `--ctx 8192`)

### 2x RTX 3090 (48 GB VRAM)

Load time: **11.36-12.06 s**. Zero-duplication static mode (`--promote 0`) uses **35.5 GiB** VRAM experts + **9.13 GiB** Host RAM experts (Base) / **11.01 GiB** (MTP). Async `copy_stream` LRU (`--promote 3`) achieves **97.6-99.1%** warm VRAM hits with zero compute-stream stall.

| Mode | Placement | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| Base | Static zero-dup (`--promote 0`) | 512 | 128 | 516.88 | 66.99 | 80.5% | - |
| Base | Static zero-dup (`--promote 0`) | 2048 | 128 | 505.96 | 62.47 | 80.5% | - |
| Base | Static zero-dup (`--promote 0`, DSA sparse) | 4096 | 128 | 496.00 | 62.27 | 80.6% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, warm) | 512 | 128 | **821.33** | 66.13 | 97.8% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, warm) | 2048 | 128 | **749.59** | 62.60 | 99.0% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, DSA sparse) | 4096 | 128 | **693.72** | 62.33 | 99.1% | - |
| MTP (d=3) | Static zero-dup (`--promote 0`) | 512 | 128 | 445.05 | 89.88 | 77.2% | 59.4% (2.78 tok/step) |
| MTP (d=3) | Static zero-dup (`--promote 0`) | 2048 | 129 | 439.41 | 90.10 | 77.3% | 64.4% (2.93 tok/step) |
| MTP (d=3) | Static zero-dup (`--promote 0`, DSA sparse) | 4096 | 129 | 432.01 | 87.72 | 77.4% | 62.2% (2.87 tok/step) |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, warm) | 512 | 128 | **768.30** | **92.92** | 97.6% | 59.4% (2.78 tok/step) |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, warm) | 2048 | 129 | **718.95** | 80.60 | 98.7% | 52.0% (2.56 tok/step) |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, DSA sparse) | 4096 | 129 | **666.06** | 83.25 | 99.0% | 54.4% (2.63 tok/step) |

Real interactive prompts on 2x RTX 3090 (`--promote 0 --mtp 1 --mtp-depth 3`):
- Math (`--reasoning high`, 182 tok): **96.08 tok/s** (`64.5%` MTP accept, `2.94 tok/step`)
- Python Code (`is_prime(n)`, 80 tok): **92.19 tok/s** (`64.3%` MTP accept, `2.93 tok/step`, 100% bit-exact with Base `66.60 tok/s`)

### 1x RTX 3090 (24 GB VRAM)

Load time: **9.52 s** (Base `--promote 3`) / **12.53 s** (MTP `--promote 3`). Dense + KV + scratch = `8.26 GiB` (Base) or `8.56 GiB` (MTP); VRAM experts = `13.60 GiB` (30.5%) / `13.27 GiB` (28.7%).

| Mode | Placement | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| Base | Static zero-dup (`--promote 0`, 31.0 GiB RAM) | 512 | 128 | 168.81 | 48.19 | 30.7% | - |
| Base | Static zero-dup (`--promote 0`, 31.0 GiB RAM) | 2048 | 128 | 172.21 | 48.33 | 31.2% | - |
| Base | Static zero-dup (`--promote 0`, DSA sparse) | 4096 | 128 | 174.65 | 48.28 | 31.0% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, warm) | 512 | 128 | **328.15** | **56.01** | 85.7% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, warm) | 2048 | 128 | **306.84** | **54.02** | 86.6% | - |
| Base | Async `copy_stream` LRU (`--promote 3`, DSA sparse) | 4096 | 128 | **302.27** | **53.86** | 86.9% | - |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, warm) | 512 | 128 | 258.48 | 62.51 | 78.3% | 52.0% (2.56 tok/step) |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, warm) | 2048 | 128 | **285.30** | 62.72 | 83.0% | 48.7% (2.46 tok/step) |
| MTP (d=3) | Async `copy_stream` LRU (`--promote 3`, DSA sparse) | 4096 | 128 | 271.85 | **71.76** | 84.2% | 59.4% (2.78 tok/step) |

### Roofline Kernel Optimization Impact (`nsys`, 2x RTX 3090, Base `--promote 0`)

| Kernel / Phase | Before (Initial) | After (Roofline Pass) | Speedup |
|---|---:|---:|---:|
| Prefill `pp=512` GPU kernel total | 1,188.5 ms | 517.2 ms | **2.30x** |
| Prefill `k_mxfp4_w1_act_grouped` | 853.1 ms | 177.9 ms | **4.80x** |
| Prefill `k_gdp_recurrence` (`128x16` -> `128x8`) | 88.0 ms | 72.6 ms | **1.21x** |
| Decode per-tok GPU kernel total | 16.60 ms | 12.99 ms | **1.28x** |
| Decode `k_bf16_gemv` (fused 6->1 GDP, 5->1 DSA, `M=1`) | 10.79 ms (413 calls) | 9.94 ms (229 calls, 871 GB/s) | **1.09x** |
| Decode `k_mxfp4_w1 + w2` (0B smem, `uint4`, `0xC8643210u`) | 2.67 ms | 1.45 ms | **1.84x** |
| Decode `k_moe_router_topk` (serial -> 256-thr parallel) | 0.94 ms | 0.15 ms | **6.37x** |
| Decode `k_wide_read_rmsnorm` (2-pass -> 1-pass `float4`) | 0.90 ms | 0.33 ms | **2.70x** |
