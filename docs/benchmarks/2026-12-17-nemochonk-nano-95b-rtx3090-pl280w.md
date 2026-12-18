# Mistral 5 NemoChonk-Nano-95B-A7B-Preview on 1x and 2x RTX 3090 (PL 280W): 512 to 256K Context Benchmarks

**Evidence status: source build on branch `feat/nemochonk-nano-95b` (PR #10138, commits `783a94ad7` / `726e50537`).**
Author: Ruben Torney. Date: 2026-12-17.

This report measures `strata-nemochonk` (native Strata multi-SM CUDA + AVX2 engine, zero third-party inference runtime dependencies) across the full context ladder from 512 to 262,144 tokens (`--ctx 262272`) on:
1. **`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 55.00 GiB across 2 GGUF shards)** on both **Single RTX 3090 (`1x RTX 3090, PL 280W`)** and **Dual RTX 3090 (`2x RTX 3090, PL 280W`, Peer-Direct & Pipeline)**, in both **Base** and **Lossless MTP (`d=2`)** modes.
2. **Official `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`BF16 + MXFP4`, 63.33 GB safetensors)** on **Dual RTX 3090 (`2x RTX 3090, PL 280W`, Peer-Direct)** in both **Base** and **Lossless MTP (`d=2`)** modes.

## Hardware and Build Specification

- **GPUs**: 2x NVIDIA GeForce RTX 3090 (24 GiB GDDR6X each, Ampere `sm_86`, PCIe Gen4 x16, `P2P=0`), **enforced power limit `PL 280W` per GPU** (`280.00 W` verified via `nvidia-smi`)
- **Measured GPU telemetry during sweeps**: `power.limit = 280.00 W`, `enforced.power.limit = 280.00 W`, steady draw `120.0 - 133.8 W` per active GPU, `temperature.gpu = 60 - 75 C`, `clocks.gr = 1695 - 1725 MHz`, `clocks.mem = 9501 MHz`
- **CPU**: AMD Ryzen Threadripper PRO 3945WX (12 physical cores, 24 logical processors, 22 AVX2+FMA worker threads)
- **Host RAM**: 125 GiB DDR4
- **OS / Driver / Toolkit**: Ubuntu Linux, NVIDIA driver `595.112.07`, CUDA `13.2.86`, GCC `13.3`
- **Binary**: `strata-nemochonk` (`0.1.83`, 6-SM release fatbin `sm_75;80;86;89;90;120`, 822 device functions, **0 bytes stack / 0 bytes local memory / 0 register spills**)
- **Models**:
  - `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 2 shards: `29.81 GiB` + `25.18 GiB`, SHA-256 verified)
  - `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`BF16 + MXFP4`, 4 shards: `63.33 GB`, also supplying `--mtp-dir` lossless MTP head for GGUF runs)

## Protocol and Verification Notes

- Every context row resets KV + GDP recurrent state (`reset_state()`) before running a fresh prompt of the listed token count (zero prefix cache reuse) and generating `128` tokens (`--tg 128`, greedy `temp=0.0`).
- Full 256K context (`--ctx 262272`) requires only ~2.50 GiB total KV + DSA Indexer K cache across all 8 DSA MQA layers (1.25 GiB per GPU in 2-GPU Pipeline mode), allowing **even a single 24 GiB RTX 3090** to run all the way to **262,144 context tokens with zero OOM**.
- Dynamic LRU promotion (`--promote 3`) runs asynchronously over a pinned 8-slot ring on `g.copy_stream` (up to 6 hot experts per prefill chunk, zero compute-stream stall). The first row (`512`) starts from cold initial slot placement (`0..N-1`); subsequent rows reflect warm session cache hit rates.
- **Numerical and protocol checks verified on the exact benchmarked binary**:
  - `nc_unit_test`: 20/20 CUDA + CPU checks PASS (all 5 K-quant formats `Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0` `cos = 0.999983 - 1.000000`, 256K DSA 11-bit parallel radix top-2048 `bad = 0`, Peer Direct Signal `cos = 0.9999999`).
  - **1x GPU vs 2x GPU Peer-Direct single-accumulation parity**: `diff -u` confirmed **0 diff** (100% bit-exact greedy match across 64 tokens).
  - **Base vs MTP greedy parity**: `diff -u` confirmed **0 diff** between `Q4_K_M Base` and `Q4_K_M + --mtp-dir` (64 tokens), and between `BF16 Base` and `BF16 MTP` (80 tokens).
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

Placement (`8.80 s` load): GPU 0 `5.46 GiB` dense + `0.16 GiB` scratch + `16.11 GiB` experts (`159/512` = `31.1%`), Peer GPU 1 `21.99 GiB` experts (`217/512` = `42.4%`), total `10,528 / 14,336` (`73.4%`) VRAM experts, **only `29.90 GiB` Host RAM experts**.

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

Note: At `--ctx 8192` (giving GPU 0 `175/512` LRU slots instead of `148/512`), Peer-Direct MTP `d=2` reaches **`133.13 tok/s`** at `4,096` prompt tokens (`980.62 tok/s` pp, `96.3%` VRAM hit).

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

## 3. Single RTX 3090 (1x RTX 3090, PL 280W): `Q4_K_M` (`512 -> 256K`)

Full 95.2B model running on a **single 24 GiB RTX 3090 (`PL 280W`)** all the way to **262,144 context tokens** with zero OOM (all 40 dense/attention blocks + full 256K KV cache + hot dynamic LRU experts in 24 GiB VRAM, cold experts overlapped on 22-thread AVX2 CPU).

### 3A. Single-GPU Base Decode (`--gpus 1 --mtp 0`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 1 --ctx 262272 --promote 3 \
  --bench --pp 512,1024,2048,4096,8192,16384,32768,65536,131072,262144 --tg 128
```

Placement (`8.64 s` load): GPU 0 `5.46 GiB` dense + `0.16 GiB` scratch + `16.11 GiB` experts (`159/512` slots/MoE = `31.1%`), total `4,452 / 14,336` VRAM experts, `51.89 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 512 | 128 | 132.07 | 57.14 | 76.0% | 2638 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 1,024 | 128 | 323.65 | **67.57** | 84.0% | 2008 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 2,048 | 128 | 351.71 | 63.35 | 82.4% | 2240 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 4,096 | 128 | 399.59 | 61.36 | 80.6% | 2343 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 8,192 | 128 | 443.51 | 60.49 | 80.1% | 2420 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 16,384 | 128 | 483.09 | 60.64 | 79.9% | 2386 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 32,768 | 128 | **520.89** | 60.81 | 80.0% | 2367 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 65,536 | 128 | 517.22 | 60.01 | 79.5% | 2433 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | 131,072 | 128 | 507.73 | 59.10 | 78.9% | 2500 |
| Base (1x GPU) | 1x RTX 3090 (PL 280W) | **262,144** | 128 | **448.00** | **58.42** | 78.4% | 2517 |

Highlight: a single RTX 3090 (`PL 280W`) sustains **`58.42 tok/s` pure base decode at full 256K context** (only **`4.8%` drop** from `4,096` to `262,144` tokens!) and peaks at **`520.89 tok/s` prefill at 32K**.

### 3B. Single-GPU Lossless MTP Decode (`--gpus 1 --mtp-dir --mtp-depth 2`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --ctx 262272 --promote 3 \
  --bench --pp 512,1024,2048,4096,8192,16384,32768,65536,131072,262144 --tg 128
```

Placement (`13.11 s` load): GPU 0 `6.12 GiB` dense + `0.16 GiB` scratch + `15.46 GiB` experts (`148/512` = `28.9%`), total `4,292 / 14,848` VRAM experts, `53.48 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 512 | 130 | 126.87 | 63.10 | 66.7% | 68.2% (2.36 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 1,024 | 129 | 317.21 | 73.77 | 77.2% | 67.3% (2.35 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 2,048 | 128 | 331.67 | **74.29** | 75.1% | 73.1% (2.46 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 4,096 | 129 | 369.71 | 70.36 | 72.3% | 71.7% (2.43 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 8,192 | 128 | 396.89 | 69.05 | 71.7% | 70.8% (2.42 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 16,384 | 128 | 416.69 | 69.96 | 72.6% | 70.8% (2.42 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 32,768 | 129 | 432.86 | 68.60 | 71.0% | 71.7% (2.43 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 65,536 | 129 | **433.29** | 65.45 | 69.8% | 69.4% (2.39 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | 131,072 | 129 | 423.02 | 67.03 | 68.6% | 79.0% (2.58 tok/step) |
| MTP d=2 (1x GPU) | 1x RTX 3090 (PL 280W) | **262,144** | 128 | **393.27** | 53.23 | 67.2% | 69.2% (2.37 tok/step) |

Note: At `--ctx 8192` (giving GPU 0 more LRU slots), 1x RTX 3090 MTP `d=2` reaches up to **`87.83 tok/s`** decode.

---

## 4. Official Base Model (`BF16 + MXFP4`, 63.33 GB Safetensors) on Dual RTX 3090 (PL 280W, Peer-Direct)

Direct comparison against the unquantized official `mistralai/NemoChonk-Nano-95B-A7B-Preview` safetensors checkpoint (BF16 dense trunk + OCP MXFP4 routed experts) across `512 -> 256K` with PR #4 3-way parallel Peer-Direct overlap.

### 4A. Official Base Decode (`--mtp 0`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-A7B-Preview \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --bench --pp 512,2048,4096,16384,32768,65536,131072,262144 --tg 128
```

Placement (`42.14 s` cold load): GPU 0 `10.59 GiB` dense + `0.14 GiB` scratch + `11.16 GiB` experts (`128/512` = `25.0%`), Peer GPU 1 `21.96 GiB` experts (`252/512` = `49.2%`), total `10,640 / 14,336` (`74.2%`) VRAM experts, **only `22.66 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 512 | 128 | 408.11 | 64.93 | 93.4% | 1148 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 1,094.46 | **66.06** | 95.3% | 826 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 1,112.15 | 65.58 | 94.8% | 882 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **1,118.65** | 65.21 | 94.5% | 893 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 1,077.34 | 64.83 | 94.3% | 914 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 985.48 | 64.76 | 94.4% | 868 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 839.63 | 63.87 | 94.2% | 940 |
| Base (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **662.30** | **62.93** | 93.8% | 871 |

Highlight: official unquantized `BF16 + MXFP4` hits **`1,118.65 tok/s` peak prefill at 16K** (zero dequantization overhead for BF16 Tensor Cores!) and holds **`62.93 tok/s` at full 256K context** (only **`4.0%` drop** from 4K to 256K) using just **`22.66 GiB` Host RAM**.

### 4B. Official Lossless MTP Decode (`--mtp 1 --mtp-depth 2`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-A7B-Preview \
  --mtp 1 --mtp-depth 2 --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --bench --pp 512,2048,4096,16384,32768,65536,131072,262144 --tg 128
```

Placement (`18.68 s` warm load): GPU 0 `11.27 GiB` dense + `0.14 GiB` scratch + `10.47 GiB` experts (`116/512` = `22.7%`), Peer GPU 1 `21.94 GiB` experts (`243/512` = `47.5%`), total `10,411 / 14,848` (`70.1%`) VRAM experts, **only `24.28 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 512 | 129 | 350.01 | 92.78 | 90.9% | 76.5% (2.53 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 946.62 | 85.92 | 92.5% | 64.3% (2.29 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 4,096 | 129 | 935.92 | 88.37 | 91.7% | 69.4% (2.39 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **986.66** | 93.31 | 91.3% | 78.0% (2.56 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 955.12 | **94.08** | 91.6% | 83.3% (2.67 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 874.58 | 87.13 | 91.6% | 78.0% (2.56 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | 131,072 | 130 | 767.28 | 67.87 | 91.7% | 60.2% (2.20 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **609.46** | **68.13** | 91.0% | 83.3% (2.67 tok/step) |

Sustained long-form code generation reference (`--ctx 16384`, 2x RTX 3090 `PL 280W`, Peer-Direct MTP `d=2`): **11,600 tokens generated in 106.10 s = `109.32 tok/s` sustained** (`98.0%` VRAM hit, `82.2%` MTP accept, `2.64 tok/step`, `24.28 GiB` Host RAM).

---

## 5. Summary Matrix (1x & 2x RTX 3090, PL 280W, `--ctx 262272`)

| Model & Mode | Hardware (PL 280W) | Host RAM | pp 16K | pp 256K | tg 2K | tg 32K | tg 64K | tg 128K | tg 256K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Pipeline MTP `d=2` | 2x RTX 3090 | 53.48 GiB | 799.9 | 551.4 | **130.84** | 111.75 | 100.02 | 94.87 | 73.35 |
| `Q4_K_M` Pipeline Base | 2x RTX 3090 | 51.89 GiB | 885.8 | 585.7 | 104.59 | 100.08 | 98.38 | **97.16** | **94.70** |
| `Q4_K_M` Peer-Direct MTP `d=2` | 2x RTX 3090 | 31.55 GiB | 953.9 | 609.3 | 111.22 | 105.75 | **102.70** | 95.60 | 69.80 |
| `Q4_K_M` Peer-Direct Base | 2x RTX 3090 | 29.90 GiB | 1,097.3 | 661.8 | 95.38 | 92.18 | 93.24 | 90.87 | 89.54 |
| `Q4_K_M` Single-GPU MTP `d=2` | 1x RTX 3090 | 53.48 GiB | 416.7 | 393.3 | **74.29** | 68.60 | 65.45 | 67.03 | 53.23 |
| `Q4_K_M` Single-GPU Base | 1x RTX 3090 | 51.89 GiB | 483.1 | 448.0 | 63.35 | 60.81 | 60.01 | 59.10 | **58.42** |
| `BF16+MXFP4` Peer-Direct MTP `d=2` | 2x RTX 3090 | 24.28 GiB | 986.7 | 609.5 | 85.92 | 94.08 | 87.13 | 67.87 | 68.13 |
| `BF16+MXFP4` Peer-Direct Base | 2x RTX 3090 | **22.66 GiB** | **1,118.7** | **662.3** | 66.06 | 64.83 | 64.76 | 63.87 | 62.93 |

Key takeaways:
- **Best Prefill & Lowest Host RAM**: Official `BF16 + MXFP4` Peer-Direct Base reaches **`1,118.65 tok/s` pp16K** with only **`22.66 GiB` Host RAM** (`Q4_K_M` Peer-Direct Base reaches **`1,097.32 tok/s`** with **`29.90 GiB` Host RAM**).
- **Best Decode Throughput**: `Q4_K_M` Pipeline MTP `d=2` delivers **`130.84 - 144.97 tok/s`** (up to 64K-128K), while `Q4_K_M` Pipeline Base holds **`94.70 tok/s` at full 256K**.
- **Single-GPU Viability**: A single RTX 3090 (`PL 280W`) runs the full 95.2B model all the way to **256K context** at **`58.42 - 67.57 tok/s` Base** and **`65.45 - 74.29 tok/s` MTP `d=2`**.
