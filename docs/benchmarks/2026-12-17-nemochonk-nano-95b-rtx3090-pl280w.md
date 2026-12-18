# Mistral 5 NemoChonk-Nano-95B-A7B-Preview on RTX 3090 (PL 280W): 512 to 256K Context Benchmarks

**Evidence status: source build on branch `feat/nemochonk-nano-95b` (commit `783a94ad7`, PR #10138).**
Author: Ruben Torney. Date: 2026-12-17.

This report measures `strata-nemochonk` (native Strata multi-SM CUDA + AVX2 engine, zero third-party inference runtime dependencies) on `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 55.00 GiB across 2 GGUF shards) across the full context ladder from 512 to 262,144 tokens (`--ctx 262272`), plus official `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`BF16 + MXFP4`, 63.33 GB safetensors) reference results.

> **Update status**: Dual RTX 3090 (`PL 280W`) Peer-Direct and Pipeline `512 -> 256K` sweeps on commit `783a94ad7` are complete below. Single RTX 3090 (`PL 280W`) `512 -> 256K` and Dual RTX 3090 (`PL 280W`) official `BF16 + MXFP4` `512 -> 256K` sweeps are running and will be appended in the follow-up update.

## Hardware and Build Specification

- **GPUs**: 2x NVIDIA GeForce RTX 3090 (24 GiB GDDR6X each, Ampere `sm_86`, PCIe Gen4 x16, `P2P=0`), **enforced power limit `PL 280W` per GPU** (`280.00 W` verified via `nvidia-smi`)
- **Measured GPU telemetry during sweeps**: `power.limit = 280.00 W`, `enforced.power.limit = 280.00 W`, `power.draw = 120.0 - 131.7 W` steady state, `temperature.gpu = 60 - 74 C`, `clocks.gr = 1695 - 1725 MHz`, `clocks.mem = 9501 MHz`
- **CPU**: AMD Ryzen Threadripper PRO 3945WX (12 physical cores, 24 logical processors, 22 AVX2+FMA worker threads)
- **Host RAM**: 125 GiB DDR4
- **OS / Driver / Toolkit**: Ubuntu Linux, NVIDIA driver `595.112.07`, CUDA `13.2.86`, GCC `13.3`
- **Binary**: `strata-nemochonk` (`0.1.83`, 6-SM release fatbin `sm_75;80;86;89;90;120`, 822 device functions, **0 bytes stack / 0 bytes local memory / 0 register spills**)
- **Model**: `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 2 shards: `29.81 GiB` + `25.18 GiB`, SHA-256 verified)
- **External MTP head** (for GGUF MTP runs): `--mtp-dir /mnt/ssd/models/NemoChonk-Nano-95B-A7B-Preview` (`--mtp-depth 2`, mathematically lossless bit-exact greedy verification)

## Protocol and Verification Notes

- Every context row resets KV + GDP recurrent state (`reset_state()`) before running a fresh prompt of the listed token count (zero prefix cache reuse) and generating `128` tokens (`--tg 128`, greedy `temp=0.0`).
- Full 256K context (`--ctx 262272`) requires only ~2.50 GiB total KV + DSA Indexer K cache across all 8 DSA MQA layers (1.25 GiB per GPU in 2-GPU Pipeline mode), leaving 69.6% to 73.4% of all 512 routed experts per layer in GPU VRAM.
- Dynamic LRU promotion (`--promote 3`) runs asynchronously over a pinned 8-slot ring on `g.copy_stream` (up to 6 hot experts per prefill chunk, zero compute-stream stall). The first row (`512`) starts from a cold initial slot placement (`0..N-1`); subsequent rows reflect warm session cache hit rates (`92% - 97%`).
- **Numerical and protocol checks verified on commit `783a94ad7`**:
  - `nc_unit_test`: 20/20 CUDA + CPU checks PASS (all 5 K-quant formats `Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0` `cos = 0.999983 - 1.000000`, 256K DSA 11-bit parallel radix top-2048 `bad = 0`, Peer Direct Signal `cos = 0.9999999`).
  - **1x GPU vs 2x GPU Peer-Direct single-accumulation parity**: `diff -u` confirmed **0 diff** (100% bit-exact greedy match across 64 tokens).
  - **Base vs MTP greedy parity**: `diff -u` confirmed **0 diff** (100% bit-exact greedy match between `Q4_K_M Base` and `Q4_K_M + --mtp-dir`).
  - **Long-context DSA needle retrieval (> 2,048 tokens)**: exact needle recall at `7,073` prompt tokens (`STRATA-NEMOCHONK-7391-ALPHA`, `722.24 tok/s` pp, `91.35 tok/s` tg).
  - **Strata TUI / serve tests**: `tests.test_setup_nemochonk` 7/7 PASS; `strata-nemochonk --serve` and `--port` OpenAI HTTP+SSE live smoke-tested.

---

## 1. Dual RTX 3090 (2x RTX 3090, PL 280W) Peer-Direct: `Q4_K_M` (`512 -> 256K`)

Asymmetric 3-way parallel MoE (`GPU 0 primary + Peer GPU 1 hardware direct-signal + 22-thread AVX2 CPU` with PR #4 single-accumulation overlap).

### 1A. Base Decode (`--mtp 0`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --bench --pp 512,1024,2048,4096,8192,16384,32768,65536,131072,262144 --tg 128
```

Placement (`8.80 s` load): GPU 0 `5.46 GiB` dense + `0.16 GiB` scratch + `16.11 GiB` experts (`159/512` slots/MoE = `31.1%`), Peer GPU 1 `21.99 GiB` experts (`217/512` slots/MoE = `42.4%`), total `10,528 / 14,336` (`73.4%`) VRAM experts, **only `29.90 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 512 | 128 | 314.93 | 88.71 | 93.3% | 1172 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 1,024 | 128 | 864.96 | **100.57** | 95.8% | 727 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 1,008.08 | 95.38 | 95.6% | 788 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 1,055.28 | 94.22 | 95.2% | 820 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 8,192 | 128 | 1,079.19 | 93.00 | 94.8% | 845 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **1,097.32** | 93.92 | 94.7% | 806 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 1,067.00 | 92.18 | 94.4% | 858 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 977.92 | 93.24 | 94.6% | 788 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 837.14 | 90.87 | 94.6% | 840 |
| Base (Peer-Direct) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **661.77** | **89.54** | 94.6% | 824 |

Highlight: pure base decode drops only **5.0%** across a 64x context jump from `4,096` (`94.22 tok/s`) to `262,144` (`89.54 tok/s`), while prefill peaks at **`1,097.32 tok/s`** at 16K and sustains **`661.77 tok/s`** at 256K.

### 1B. Lossless MTP Decode (`--mtp-dir`, `--mtp-depth 2`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --bench --pp 512,1024,2048,4096,8192,16384,32768,65536,131072,262144 --tg 128
```

Placement (`9.40 s` load): GPU 0 `6.12 GiB` dense + `0.16 GiB` scratch + `15.46 GiB` experts (`148/512` = `28.9%`), Peer GPU 1 `21.94 GiB` experts (`210/512` = `41.0%`), total `10,382 / 14,848` (`69.9%`) VRAM experts, **`31.55 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 512 | 128 | 274.55 | 101.97 | 91.2% | 70.8% (2.42 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 1,024 | 129 | 768.04 | **122.24** | 93.8% | 76.5% (2.53 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 863.57 | 111.22 | 92.9% | 75.5% (2.51 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 4,096 | 130 | 894.56 | 109.02 | 92.8% | 70.4% (2.41 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 8,192 | 129 | 916.75 | 113.84 | 92.6% | 76.5% (2.53 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **953.85** | 87.61 | 92.4% | 75.5% (2.51 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 32,768 | 130 | 929.65 | 105.75 | 92.4% | 72.6% (2.45 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 65,536 | 130 | 873.85 | 102.70 | 92.1% | 75.0% (2.50 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 764.84 | 95.60 | 91.8% | 80.6% (2.61 tok/step) |
| MTP d=2 (Peer-Direct) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **609.25** | 69.80 | 92.6% | 67.0% (2.33 tok/step) |

Note: At `--ctx 8192` (giving GPU 0 `175/512` LRU slots instead of `148/512`), Peer-Direct MTP `d=2` reaches **`133.13 tok/s`** at `4,096` prompt tokens (`980.62 tok/s` pp, `96.3%` VRAM hit). At extreme `256K` context, Base (`89.54 tok/s`) outperforms MTP (`69.80 tok/s`) because MTP executes two sequential draft DSA indexer scans across all 262,144 tokens per verify step.

---

## 2. Dual RTX 3090 (2x RTX 3090, PL 280W) Symmetric Pipeline: `Q4_K_M` (`512 -> 256K`)

2-GPU block pipeline (`--gpus 2`, auto split `20/20` Base or `21/19` MTP) puts 100% of VRAM expert slots into dynamic LRU across both GPUs (`96% - 97%` hit rate) and splits 256K KV cache 50/50 across both GPUs.

### 2A. Base Decode (`--gpus 2 --mtp 0`, `PL 280W`)

Placement (`9.99 s` load): GPU 0 `379/512` (`74.0%`), GPU 1 `369/512` (`72.1%`), total `10,472 / 14,336` (`73.0%`) VRAM experts, `51.89 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 512 | 128 | 309.30 | 89.40 | 93.9% | 1159 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | **921.33** | **104.59** | 97.1% | 458 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 907.72 | 101.63 | 96.8% | 557 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | 885.81 | 101.41 | 96.6% | 550 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 862.40 | 100.08 | 96.2% | 584 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 807.06 | 98.38 | 95.9% | 610 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 712.82 | 97.16 | 96.1% | 612 |
| Base (Pipeline) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **585.70** | **94.70** | 96.1% | 626 |

Highlight: symmetric Pipeline Base sustains **`94.70 tok/s` pure base decode at full 256K (`262,144`) context** (`96.1%` VRAM hit, only `9.5%` drop from `2K` to `256K`).

### 2B. Lossless MTP Decode (`--gpus 2 --mtp-dir --mtp-depth 2`, `PL 280W`)

Placement (`12.38 s` load): GPU 0 `353/512` (`68.9%`), GPU 1 `360/512` (`70.3%`), total `10,335 / 14,848` (`69.6%`) VRAM experts, `53.48 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 512 | 128 | 270.54 | 103.15 | 91.2% | 70.8% (2.42 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 2,048 | 129 | **823.70** | **130.84** | 95.8% | 79.0% (2.58 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 4,096 | 129 | 819.67 | 113.24 | 94.7% | 65.2% (2.30 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | 799.93 | 120.73 | 94.2% | 75.5% (2.51 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 32,768 | 130 | 783.11 | 111.75 | 93.9% | 72.6% (2.45 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 65,536 | 129 | 737.13 | 100.02 | 93.7% | 69.4% (2.39 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | 131,072 | 129 | 661.24 | 94.87 | 93.6% | 74.0% (2.48 tok/step) |
| MTP d=2 (Pipeline) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **551.37** | 73.35 | 93.7% | 69.2% (2.37 tok/step) |

Sustained long-form code generation reference (`--ctx 16384`, 2x RTX 3090 `PL 280W`, Pipeline MTP `d=2`): **10,831 tokens generated in 74.71 s = `144.97 tok/s` sustained** (`98.7%` VRAM hit, `81.4%` MTP accept, `2.63 tok/step`).

---

## 3. Mode Selection Summary (2x RTX 3090, PL 280W)

- **Best Prefill & Lowest Host RAM**: `--gpus 1 --peer-device 1 --peer-direct 1` (`1,097.32 tok/s` peak pp16K, `661.77 tok/s` pp256K, only `29.90 - 31.55 GiB` Host RAM, `8.80 s` load).
- **Best Peak & 256K Decode**: `--gpus 2` symmetric Pipeline (`130.84 - 144.97 tok/s` MTP `d=2`, `104.59 tok/s` Base at 2K, **`94.70 tok/s` Base at 256K**).
- **Optimal MTP Depth**: `d = 2` beats `d = 3, 4, 5` across Peer-Direct, Pipeline, and Single-GPU runs; above ~128K context, switching to Base (`--mtp 0`) avoids double draft DSA scans and delivers `89.5 - 94.7 tok/s` at full 256K.
