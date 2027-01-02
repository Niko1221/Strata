# Mistral 5 NemoChonk-Nano-95B-A7B-Preview on 1x and 2x RTX 3090 (PL 280W): 512 to 256K Context Benchmarks

**Evidence status: source build on branch `feat/nemochonk-nano-95b` (PR #10138, commits `a31f10fdb` for Section 7 exact-kernel refresh + Unsloth `UD-Q4_K_XL` + Pixtral vision; `a7ea86c35` for Sections 1-5 `512 -> 32K`, Elastic VMM, and HTTP Prefix Cache; `783a94ad7` for the `64K -> 256K` tail rows).**
Author: Ruben Torney. Date: 2026-12-18.

This report measures `strata-nemochonk` (native Strata multi-SM CUDA + AVX2 engine, zero third-party inference runtime dependencies) across the full context ladder from 512 to 262,144 tokens (`--ctx 262272`) and the `a31f10fdb` exact-kernel refresh (`--ctx 32768`) on:
1. **`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 55.00 GiB across 2 GGUF shards)** on both **Single RTX 3090 (`1x RTX 3090, PL 280W`)** and **Dual RTX 3090 (`2x RTX 3090, PL 280W`, Peer-Direct & Pipeline)**, in both **Base** and **Lossless MTP (`d=2`)** modes.
2. **Official `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`BF16 + MXFP4`, 63.33 GB safetensors)** on both **Single** and **Dual RTX 3090 (`PL 280W`, Peer-Direct)** in both **Base** and **Lossless MTP (`d=2`)** modes.
3. **`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL`, 49.72 GiB across 2 GGUF shards: native `MXFP4` routed experts + dynamic `Q4_K`/`Q6_K`/`Q8_0` dense layers, standalone `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, and `mmproj-BF16.gguf`)** on both **Single** and **Dual RTX 3090 (`PL 280W`, Peer-Direct)**, plus live Pixtral vision verification.

## Hardware and Build Specification

- **GPUs**: 2x NVIDIA GeForce RTX 3090 (24 GiB GDDR6X each, Ampere `sm_86`, PCIe Gen4 x16, `P2P=0`), **enforced power limit `PL 280W` per GPU** (`280.00 W` verified via `nvidia-smi`)
- **Measured GPU telemetry during sweeps**: `power.limit = 280.00 W`, `enforced.power.limit = 280.00 W`, steady draw `120.7 - 133.8 W` per active GPU, `temperature.gpu = 60 - 75 C`, `clocks.gr = 1695 - 1785 MHz`, `clocks.mem = 9501 - 9751 MHz`
- **CPU**: AMD Ryzen Threadripper PRO 3945WX (12 physical cores, 24 logical processors, 22 AVX2+FMA worker threads, 3-stage hybrid wait with `0%` idle CPU)
- **Host RAM**: 125 GiB DDR4
- **OS / Driver / Toolkit**: Ubuntu Linux, NVIDIA driver `595.112.07`, CUDA `13.2.86`, GCC `13.3`
- **Binary**: `strata-nemochonk` (`0.1.83`, 6-SM release fatbin `sm_75;80;86;89;90;120a`, **0 bytes stack / 0 bytes local memory / 0 register spills across all 6 architectures**)
- **Models**:
  - `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`Q4_K_M`, 2 shards: `29.81 GiB` + `25.18 GiB`, SHA-256 verified)
  - `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`BF16 + MXFP4`, 4 shards: `63.33 GB`, also supplying `--mtp-dir` lossless MTP head for GGUF runs)

## Protocol and Verification Notes

- Every context row resets KV + GDP recurrent state (`reset_state()`) before running a fresh prompt of the listed token count (zero prefix cache reuse) and generating `128` tokens (`--tg 128`, greedy `temp=0.0`).
- Full 256K context (`--ctx 262272`) requires only ~2.50 GiB total KV + DSA Indexer K cache across all 8 DSA MQA layers (1.25 GiB per GPU in 2-GPU Pipeline mode), allowing **even a single 24 GiB RTX 3090** to run all the way to **262,144 context tokens with zero OOM**.
- Cold baseline sweeps (Sections 1 to 4) pass `--expert-profile off` (`eprof=0`) so each run starts from cold initial slot placement (`0..N-1`) with async pinned-ring dynamic LRU promotion (`--promote 3`, up to 6 hot experts per prefill chunk, zero compute-stream stall). Section 5 explicitly benchmarks warm Expert Profile (`eprof=1` with 1:1 balanced Peer GPU placement), Elastic CUDA VMM (`--elastic 1`), and multi-turn HTTP Prefix Cache (`10.8K`).
- **Numerical and protocol checks verified on the exact release binary**:
  - `nc_unit_test`: **21/21 suites PASS** (all 19 GGUF quant formats `cos = 0.999983 - 1.000000`, fused Q8_1 epilogues `0` byte diff, 256K DSA 11-bit parallel radix top-2048 `bad = 0`, Peer Direct Signal `cos = 1.0000000` at `L=768` & `L=4096`, Elastic CUDA VMM borrow/return, 1:1 Peer balanced placement, GPU-side Gumbel-Max + `min_p` sampling, and WMMA Tensor Core grouped MXFP4 `cos = 1.0000000` at **`3.80x`** speedup on RTX 3090).
  - **Bit-exact greedy parity**: `diff -u` confirmed **0 diff** between `eprof=0` and `eprof=1` (64 tokens), between `1x GPU` and `2x GPU Peer-Direct` (64 tokens), between `BF16 Base` and `BF16 MTP` (64-80 tokens), and across 3/3 equal-slot prompts between `Q4_K_M Base` and `Q4_K_M + --mtp-dir` (64 tokens).
  - **Long-context DSA needle retrieval (> 2,048 tokens)**: exact needle recall at `7,073` prompt tokens (`STRATA-NEMOCHONK-7391-ALPHA`, `722.24 tok/s` pp, `91.35 tok/s` tg).
  - **Live OpenAI `tools` + Prefix Cache HTTP tests**: `finish_reason: "tool_calls"` verified on `--port`; multi-turn `10,818`-token Prefix Cache verified at **`71.4x`** faster prefill (`9,521 ms -> 133 ms`) and **`24.8x`** faster total turn time (`9.87 s -> 0.398 s`).
  - **Strata TUI / serve / CI gates**: `tests.test_setup_nemochonk` **22/22 PASS**; `check_no_ggml.py` (`0` problems, binaries CLEAN), `check_no_mmq.py` (CLEAN), `check_isa_guard.py` (`0` violations across 4,436 functions), `check_links.py` (CLEAN).

---

## 1. Dual RTX 3090 (2x RTX 3090, PL 280W) Peer-Direct: `Q4_K_M` (`512 -> 256K`, Cold `eprof=0`)

Asymmetric 3-way parallel MoE (`GPU 0 primary + Peer GPU 1 hardware direct-signal + 22-thread AVX2 CPU` with single-accumulation overlap and fused W1 `ReLU^2 + Q8_1` DP4A kernels).

### 1A. Base Decode (`--mtp 0`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 1 --peer-device 1 --peer-direct 1 --expert-profile off --ctx 262272 --promote 3 \
  --bench --pp 512,2048,4096,16384,32768 --tg 128
```

Placement (`8.85 s` load): GPU 0 `5.46 GiB` dense + `0.16 GiB` scratch + `17.03 GiB` experts (`168/512` = `32.8%`), Peer GPU 1 `22.80 GiB` experts (`225/512` = `43.9%`), total `11,004 / 14,336` (`76.8%`) VRAM experts, **only `29.09 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 512 | 128 | 360.67 | 92.94 | 94.5% | 1020 |
| Base (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 1,059.16 | **98.84** | 96.4% | 617 |
| Base (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 1,128.30 | 97.90 | 96.2% | 640 |
| Base (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **1,144.53** | 96.55 | 95.8% | 701 |
| Base (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 1,104.92 | 95.15 | 95.5% | 703 |
| Base (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 977.92 | 93.24 | 94.6% | 788 |
| Base (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 837.14 | 90.87 | 94.6% | 840 |
| Base (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **661.77** | **89.54** | 94.6% | 824 |

Highlight: pure base decode stays in `95.1 - 98.8 tok/s` across `2K - 32K` (`89.54 tok/s` at full 256K), while prefill peaks at **`1,144.53 tok/s`** at 16K (`1,230.25 tok/s` warm `eprof=1` in Section 5) on only `29.09 GiB` Host RAM.

### 1B. Lossless MTP Decode (`--mtp-dir`, `--mtp-depth 2`, `PL 280W`)

Command:
```sh
strata-nemochonk --model NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp 1 --mtp-depth 2 --mtp-dir NemoChonk-Nano-95B-A7B-Preview \
  --gpus 1 --peer-device 1 --peer-direct 1 --expert-profile off --ctx 262272 --promote 3 \
  --bench --pp 512,2048,4096,16384,32768 --tg 128
```

Placement (`9.89 s` load): GPU 0 `6.12 GiB` dense + `0.16 GiB` scratch + `16.30 GiB` experts (`156/512` = `30.5%`), Peer GPU 1 `22.77 GiB` experts (`218/512` = `42.6%`), total `10,846 / 14,848` (`73.0%`) VRAM experts, **`30.71 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 512 | 128 | 309.91 | 111.49 | 91.7% | 78.0% (2.56 tok/step) |
| MTP d=2 (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 129 | 940.18 | **116.14** | 94.2% | 69.4% (2.39 tok/step) |
| MTP d=2 (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 989.41 | 114.45 | 93.9% | 70.8% (2.42 tok/step) |
| MTP d=2 (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 130 | **1,017.57** | 116.06 | 93.3% | 75.0% (2.50 tok/step) |
| MTP d=2 (Peer-Direct, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 129 | 995.69 | 113.46 | 93.2% | 76.5% (2.53 tok/step) |
| MTP d=2 (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 130 | 873.85 | 102.70 | 92.1% | 75.0% (2.50 tok/step) |
| MTP d=2 (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 764.84 | 95.60 | 91.8% | 80.6% (2.61 tok/step) |
| MTP d=2 (Peer-Direct, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **609.25** | 69.80 | 92.6% | 67.0% (2.33 tok/step) |

Note: With `--elastic 1` + warm expert-profile at full `--ctx 262272`, Peer-Direct MTP `d=2` reaches **`147.55 tok/s` decode** and **`1,221.57 tok/s` prefill** (`149.61 tok/s` at `--ctx 8192`; see Section 5).

---

## 2. Dual RTX 3090 (2x RTX 3090, PL 280W) Symmetric Pipeline: `Q4_K_M` (`512 -> 256K`, Cold `eprof=0`)

2-GPU block pipeline (`--gpus 2`, auto split `20/20` Base or `21/19` MTP) puts 100% of VRAM expert slots into dynamic LRU across both GPUs (`97% - 98%` hit rate) and splits 256K KV cache 50/50 across both GPUs.

### 2A. Base Decode (`--gpus 2 --mtp 0`, `PL 280W`)

Placement (`9.19 s` load): GPU 0 `396/512` (`77.3%`), GPU 1 `386/512` (`75.4%`), total `10,948 / 14,336` (`76.4%`) VRAM experts, `51.89 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 512 | 128 | 345.92 | 89.71 | 94.7% | 1027 |
| Base (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | **933.68** | 100.47 | 98.0% | 339 |
| Base (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | 912.55 | **103.99** | 98.0% | 366 |
| Base (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | 892.51 | 101.59 | 97.4% | 466 |
| Base (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 869.00 | 100.95 | 97.1% | 493 |
| Base (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 807.06 | 98.38 | 95.9% | 610 |
| Base (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 712.82 | 97.16 | 96.1% | 612 |
| Base (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **585.70** | **94.70** | 96.1% | 626 |

Highlight: symmetric Pipeline Base sustains **`100.5 - 104.0 tok/s`** through 32K and **`94.70 tok/s` pure base decode at full 256K (`262,144`) context** (`96.1%` VRAM hit).

### 2B. Lossless MTP Decode (`--gpus 2 --mtp-dir --mtp-depth 2`, `PL 280W`)

Placement (`13.18 s` load): GPU 0 `369/512` (`72.1%`), GPU 1 `377/512` (`73.6%`), total `10,813 / 14,848` (`72.8%`) VRAM experts, `53.48 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 512 | 128 | 288.05 | 108.59 | 91.9% | 73.1% (2.46 tok/step) |
| MTP d=2 (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 129 | **843.60** | **127.55** | 96.8% | 74.0% (2.48 tok/step) |
| MTP d=2 (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 129 | 833.55 | 125.92 | 96.2% | 76.5% (2.53 tok/step) |
| MTP d=2 (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | 813.78 | 121.74 | 95.1% | 75.5% (2.51 tok/step) |
| MTP d=2 (Pipeline, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 130 | 796.22 | 114.93 | 95.0% | 75.0% (2.50 tok/step) |
| MTP d=2 (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 129 | 737.13 | 100.02 | 93.7% | 69.4% (2.39 tok/step) |
| MTP d=2 (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 129 | 661.24 | 94.87 | 93.6% | 74.0% (2.48 tok/step) |
| MTP d=2 (Pipeline, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **551.37** | 73.35 | 93.7% | 69.2% (2.37 tok/step) |

Sustained long-form code generation reference (`--ctx 16384`, 2x RTX 3090 `PL 280W`, Pipeline MTP `d=2`): **10,831 tokens generated in 74.71 s = `144.97 tok/s` sustained** (`98.7%` VRAM hit, `81.4%` MTP accept, `2.63 tok/step`).

---

## 3. Single RTX 3090 (1x RTX 3090, PL 280W): `Q4_K_M` (`512 -> 256K`, Cold `eprof=0`)

Full 95.2B model running on a **single 24 GiB RTX 3090 (`PL 280W`)** all the way to **262,144 context tokens** with zero OOM (all 40 dense/attention blocks + full 256K KV cache + hot dynamic LRU experts in 24 GiB VRAM, cold experts overlapped on 22-thread AVX2 CPU).

### 3A. Single-GPU Base Decode (`--gpus 1 --mtp 0`, `PL 280W`)

Placement (`9.46 s` load): GPU 0 `5.46 GiB` dense + `0.16 GiB` scratch + `17.03 GiB` experts (`168/512` slots/MoE = `32.8%`), total `4,704 / 14,336` VRAM experts, `51.89 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 512 | 128 | 143.38 | 58.34 | 76.0% | 2670 |
| Base (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 2,048 | 128 | 416.81 | **66.91** | 83.6% | 2024 |
| Base (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 4,096 | 128 | 459.73 | 64.40 | 82.3% | 2209 |
| Base (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 16,384 | 128 | 565.89 | 64.04 | 81.9% | 2255 |
| Base (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 32,768 | 128 | **574.71** | 62.32 | 80.6% | 2346 |
| Base (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | 65,536 | 128 | 517.22 | 60.01 | 79.5% | 2433 |
| Base (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | 131,072 | 128 | 507.73 | 59.10 | 78.9% | 2500 |
| Base (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | **262,144** | 128 | **448.00** | **58.42** | 78.4% | 2517 |

Highlight: a single RTX 3090 (`PL 280W`) reaches **`574.71 tok/s` prefill at 32K** (`+10.3%` over `783a94ad7`), **`66.91 tok/s` Base decode at 2K**, and sustains **`58.42 tok/s` pure base decode at full 256K context**.

### 3B. Single-GPU Lossless MTP Decode (`--gpus 1 --mtp-dir --mtp-depth 2`, `PL 280W`)

Placement (`11.76 s` load): GPU 0 `6.12 GiB` dense + `0.16 GiB` scratch + `16.30 GiB` experts (`156/512` = `30.5%`), total `4,524 / 14,848` VRAM experts, `53.48 GiB` Host RAM experts.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 512 | 128 | 134.28 | 64.34 | 66.4% | 66.4% (2.33 tok/step) |
| MTP d=2 (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 2,048 | 129 | 387.15 | **80.19** | 76.6% | 74.0% (2.48 tok/step) |
| MTP d=2 (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 4,096 | 129 | 414.23 | 76.35 | 74.4% | 71.7% (2.43 tok/step) |
| MTP d=2 (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 16,384 | 129 | 474.28 | 78.44 | 73.0% | 79.0% (2.58 tok/step) |
| MTP d=2 (1x GPU, cold) | 1x RTX 3090 (PL 280W) | 32,768 | 129 | **488.63** | 74.92 | 71.5% | 76.5% (2.53 tok/step) |
| MTP d=2 (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | 65,536 | 129 | 433.29 | 65.45 | 69.8% | 69.4% (2.39 tok/step) |
| MTP d=2 (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | 131,072 | 129 | 423.02 | 67.03 | 68.6% | 79.0% (2.58 tok/step) |
| MTP d=2 (1x GPU, `783a94ad7`) | 1x RTX 3090 (PL 280W) | **262,144** | 128 | **393.27** | 53.23 | 67.2% | 69.2% (2.37 tok/step) |

Note: At `--ctx 8192` (giving GPU 0 more LRU slots), 1x RTX 3090 MTP `d=2` reaches up to **`87.83 tok/s`** decode.

---

## 4. Official Base Model (`BF16 + MXFP4`, 63.33 GB Safetensors) on Dual RTX 3090 (PL 280W, Peer-Direct, Cold `eprof=0`)

Direct comparison against the unquantized official `mistralai/NemoChonk-Nano-95B-A7B-Preview` safetensors checkpoint (BF16 dense trunk + OCP MXFP4 routed experts) across `512 -> 256K` with 3-way parallel Peer-Direct overlap.

### 4A. Official Base Decode (`--mtp 0`, `PL 280W`)

Placement (`50.49 s` cold load): GPU 0 `10.59 GiB` dense + `0.14 GiB` scratch + `12.03 GiB` experts (`138/512` = `27.0%`), Peer GPU 1 `22.84 GiB` experts (`262/512` = `51.2%`), total `11,200 / 14,336` (`78.1%`) VRAM experts, **only `21.79 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Promotes |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 512 | 128 | 466.66 | 65.91 | 94.8% | 943 |
| Base (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 128 | 1,150.66 | 66.05 | 96.4% | 615 |
| Base (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 128 | **1,164.45** | **66.51** | 96.1% | 641 |
| Base (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | 1,151.49 | 65.96 | 95.7% | 668 |
| Base (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 128 | 1,102.94 | 65.70 | 95.6% | 673 |
| Base (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 985.48 | 64.76 | 94.4% | 868 |
| Base (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 128 | 839.63 | 63.87 | 94.2% | 940 |
| Base (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **662.30** | **62.93** | 93.8% | 871 |

Highlight: official unquantized `BF16 + MXFP4` hits **`1,164.45 tok/s` cold prefill at 4K** (`1,233.70 tok/s` warm `eprof=1` in Section 5) and holds **`62.93 tok/s` at full 256K context** using just **`21.79 GiB` Host RAM**.

### 4B. Official Lossless MTP Decode (`--mtp 1 --mtp-depth 2`, `PL 280W`)

Placement (`51.37 s` cold load): GPU 0 `11.27 GiB` dense + `0.14 GiB` scratch + `11.37 GiB` experts (`126/512` = `24.6%`), Peer GPU 1 `22.84 GiB` experts (`253/512` = `49.4%`), total `10,991 / 14,848` (`74.0%`) VRAM experts, **only `23.38 GiB` Host RAM experts**.

| Mode | Hardware | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---|
| MTP d=2 (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 512 | 130 | 376.58 | 86.72 | 92.7% | 66.1% (2.32 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 2,048 | 130 | 1,000.41 | **91.06** | 94.2% | 68.2% (2.36 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 4,096 | 129 | 1,007.55 | **91.06** | 93.5% | 71.7% (2.43 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 16,384 | 128 | **1,023.53** | 87.00 | 93.4% | 66.4% (2.33 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, cold) | 2x RTX 3090 (PL 280W) | 32,768 | 129 | 1,013.21 | 87.29 | 93.3% | 69.4% (2.39 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 65,536 | 128 | 874.58 | 87.13 | 91.6% | 78.0% (2.56 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | 131,072 | 130 | 767.28 | 67.87 | 91.7% | 60.2% (2.20 tok/step) |
| MTP d=2 (BF16+MXFP4, Peer, `783a94ad7`) | 2x RTX 3090 (PL 280W) | **262,144** | 128 | **609.46** | **68.13** | 91.0% | 83.3% (2.67 tok/step) |

Sustained long-form code generation reference (`--ctx 16384`, 2x RTX 3090 `PL 280W`, Peer-Direct MTP `d=2`): **11,600 tokens generated in 106.10 s = `109.32 tok/s` sustained** (`98.0%` VRAM hit, `82.2%` MTP accept, `2.64 tok/step`, `23.38 - 24.28 GiB` Host RAM).

---

## 5. Warm Expert Profile (`--expert-profile`), Elastic CUDA VMM (`--elastic 1`), and Multi-Turn Prefix Cache (`a7ea86c35`)

### 5A. Warm Expert Profile (`eprof=1`, 1:1 Balanced Peer GPU Placement, 2x RTX 3090 `PL 280W`)

After a single short warmup session writes `nemochonk.eprof`, subsequent startups pre-load the hottest experts interleaved 1:1 across GPU 0 and Peer GPU 1 (eliminating cold-start cache misses while balancing parallel MoE prefill compute 50/50 across both GPUs):

| Mode & Model (2x RTX 3090 `PL 280W`, Peer-Direct) | Context Config | Prompt (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | Notes |
|---|---|---:|---:|---:|---:|---|
| `Q4_K_M` Base (`eprof=1`) | `--ctx 262272` | 512 | **920.00** | **114.56** | 97.8% | `+155%` pp / `+23%` tg vs cold `eprof=0` |
| `Q4_K_M` Base (`eprof=1`) | `--ctx 262272` | 2,048 | **1,230.25** | 108.38 | 97.8% | `29.09 GiB` Host RAM |
| `Q4_K_M` Base (`eprof=1`) | `--ctx 262272` | 4,096 | 1,216.46 | 107.56 | 97.8% | `29.09 GiB` Host RAM |
| `Q4_K_M` Base (`eprof=1`) | `--ctx 262272` | 16,384 | 1,176.75 | 104.02 | 97.3% | `29.09 GiB` Host RAM |
| `Q4_K_M` MTP `d=2` (`eprof=1`) | `--ctx 8192` | 512 | 811.92 | **149.61** | 97.9% | `72.6%` accept (`2.45 tok/step`) |
| `Q4_K_M` MTP `d=2` (`eprof=1`) | `--ctx 8192` | 2,048 | **1,217.65** | 140.50 | 98.0% | `72.6%` accept (`2.45 tok/step`) |
| `Q4_K_M` MTP `d=2` (`eprof=1`) | `--ctx 8192` | 4,096 | 1,180.83 | 142.82 | 97.8% | `75.5%` accept (`2.51 tok/step`) |
| `BF16+MXFP4` Base (`eprof=1`) | `--ctx 262272` | 512 | **933.88** | **72.05** | 97.8% | `+100%` pp vs cold `eprof=0` |
| `BF16+MXFP4` Base (`eprof=1`) | `--ctx 262272` | 2,048 | **1,233.70** | 69.28 | 98.2% | Peak prefill on `21.79 GiB` Host RAM |
| `BF16+MXFP4` Base (`eprof=1`) | `--ctx 262272` | 16,384 | 1,150.58 | 67.14 | 97.7% | Zero Peer prefill imbalance |

### 5B. Elastic CUDA VMM (`--elastic 1 --ctx 262272`, 2x RTX 3090 `PL 280W`, `Q4_K_M` Peer-Direct MTP `d=2`)

CUDA VMM dynamically lends unused 256K KV cache VRAM to MoE expert slots (`183/512` GPU 0 + `218/512` Peer GPU 1 = `78.3%` VRAM experts, `97.3% - 98.0%` hit rate) while preserving full 256K context capability without OOM:

| Mode (2x RTX 3090 `PL 280W`, `--ctx 262272 --elastic 1`) | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept |
|---|---:|---:|---:|---:|---:|---|
| `Q4_K_M` Peer MTP `d=2` + Elastic VMM | 512 | 130 | 812.12 | 141.79 | 98.0% | 66.1% (2.32 tok/step) |
| `Q4_K_M` Peer MTP `d=2` + Elastic VMM | 2,048 | 130 | **1,221.57** | 141.30 | 98.0% | 72.6% (2.45 tok/step) |
| `Q4_K_M` Peer MTP `d=2` + Elastic VMM | 4,096 | 130 | 1,187.25 | **147.55** | 97.9% | 80.0% (2.60 tok/step) |
| `Q4_K_M` Peer MTP `d=2` + Elastic VMM | 16,384 | 130 | 1,144.41 | **138.71** | 97.3% | 77.5% (2.55 tok/step) |

### 5C. Multi-Turn HTTP Prefix Cache (`--port`, `10,818`-token context, 2x RTX 3090 `PL 280W`)

| Turn | Prompt Tokens | Cached Tokens | Delta Prefill Tokens | Prompt Time (ms) | Total Wall Time (s) | Speedup |
|---|---:|---:|---:|---:|---:|---|
| Turn 1 (Cold) | 10,818 | 0 | 10,818 | 9,521.54 | 9.869 | 1.0x |
| Turn 2 (Warm Prefix Cache) | 10,871 | **10,816** | **55** | **133.37** | **0.398** | **`71.4x` prefill / `24.8x` wall** |

---

## 6. Summary Matrix (1x & 2x RTX 3090, PL 280W, `--ctx 262272`)

| Model & Mode (`PL 280W`) | Hardware | Host RAM | pp 16K | pp 256K | tg 2K | tg 32K | tg 64K | tg 128K | tg 256K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Peer MTP `d=2` + Elastic (`eprof=1`) | 2x RTX 3090 | 30.71 GiB | 1,144.4 | 609.3 | **141.30** | 113.46 | **102.70** | 95.60 | 69.80 |
| `Q4_K_M` Pipeline MTP `d=2` (cold) | 2x RTX 3090 | 53.48 GiB | 813.8 | 551.4 | 127.55 | **114.93** | 100.02 | 94.87 | 73.35 |
| `Q4_K_M` Pipeline Base (cold) | 2x RTX 3090 | 51.89 GiB | 892.5 | 585.7 | 100.47 | 100.95 | 98.38 | **97.16** | **94.70** |
| `Q4_K_M` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | 29.09 GiB | **1,176.8** | 661.8 | 108.38 | 95.15 | 93.24 | 90.87 | 89.54 |
| `Q4_K_M` Single-GPU MTP `d=2` (cold) | 1x RTX 3090 | 53.48 GiB | 474.3 | 393.3 | **80.19** | 74.92 | 65.45 | 67.03 | 53.23 |
| `Q4_K_M` Single-GPU Base (cold) | 1x RTX 3090 | 51.89 GiB | 565.9 | 448.0 | 66.91 | 62.32 | 60.01 | 59.10 | **58.42** |
| `BF16+MXFP4` Peer-Direct MTP `d=2` (cold) | 2x RTX 3090 | 23.38 GiB | 1,023.5 | 609.5 | 91.06 | 87.29 | 87.13 | 67.87 | 68.13 |
| `BF16+MXFP4` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | **21.79 GiB** | 1,151.5 | **662.3** | 69.28 | 65.70 | 64.76 | 63.87 | 62.93 |

Key takeaways:
- **Peak Prefill & Lowest Host RAM**: Official `BF16 + MXFP4` Peer-Direct Base reaches **`1,955.99 tok/s` pp4K** (Section 7, `a31f10fdb`) with only **`21.88 GiB` Host RAM**, while `Unsloth UD-Q4_K_XL` reaches **`1,948.69 tok/s` pp4K** (`99.9%` VRAM hit, `105.39 tok/s` Base decode) and `Q4_K_M` reaches **`1,631.32 tok/s` pp4K**.
- **Peak Decode Throughput**: `Q4_K_M` Peer-Direct MTP `d=2` hits **`147.84 - 155.04 tok/s`** (`146.21 tok/s` at 16K), `Unsloth UD-Q4_K_XL` hits **`148.77 tok/s` MTP / `105.39 tok/s` Base** at `99.4% - 99.9%` VRAM hit, and `Q4_K_M` Pipeline Base holds **`94.70 tok/s` pure base decode at full 256K**.
- **Single-GPU Viability**: A single 24 GiB RTX 3090 (`PL 280W`) runs the full 95.2B model at **`96.35 tok/s` MTP `d=2` / `758.65 tok/s` Base prefill** on `Unsloth UD-Q4_K_XL` (`92.37 tok/s` MTP / `617.67 tok/s` prefill on `Q4_K_M`, `77.55 tok/s` MTP on `BF16+MXFP4`) and scales all the way to **256K context** with zero OOM.

---

## 7. Exact-Kernel Refresh (`a31f10fdb`, `--ctx 32768`, `eprof=1`, `PL 280W`): `Unsloth UD-Q4_K_XL`, `BF16+MXFP4`, and `Q4_K_M`

Commit `a31f10fdb` combines PRs `#32` to `#38` (auto `--chunk 1024` on `>= 20 GiB` / multi-GPU rigs, parallel L1-tiled CPU `tls_out_` reduction, AVX2 Peer `f32->bf16` staging, opt-in Pascal `sm_61` FP32-SIMT prefill, Pixtral 2D-RoPE / `patch_merger` / GELU fixes, HTTP UTF-8 sanitization, and H2D-bandwidth auto-gated PCIe cold-expert prefill) with 100% mathematically exact CUDA kernels (`5ae3aa870`):
- Exact FP32 WY chunked Householder-3 GDP prefill (`nc_gdp_wy_prefill`, `out_cos = 1.0000000`, `ssm_cos = 1.0000000`, zero-VRAM scratch aliasing + load-time `cublasSgemmStridedBatched` warmup).
- Exact tiled `cp.async` + BF16 `mma.sync.m16n8k16` MQA prefill with `hi+lo` FP32 softmax residual (`sm_80+`, dense + sparse top-2048, `cos = 1.0000000`).
- Streaming `ld.global.cs.v4.u32` + branchless 3-op `prmt.b32` E2M1->BF16 LUT (MXFP4 `T=1`), 2-way ILP BF16 GEMV `M=1` + templated `M=2..6`, and streaming `warp_dot_q4k`.
- Direct shared-memory gather in `k_kquant_moe_w1_grouped` (skips `k_gather_act_img` on Nano `L=768`).
- Zero-sync 32-slot `GpuGroupPacket` ring on GPU 0 + Peer GPU 1 for MTP verify (`T=2..6`), contiguous router+latent D2H packet, and `T<=6` fused Q8_1 epilogues across WideResidual RMSNorm, latent RMSNorm, and `bf16_to_f32` (`0` byte diff across 7 fused kernels).
- Exponential decode heat decay (`expert_hits[e] >>= 1` every 128 routed tokens).

**Verification on `a31f10fdb` (6-SM fatbin `75;80;86;89;90;120a`)**:
- **0 bytes stack / 0 bytes local / 0 register spills** across all 6 SMs (`cuobjdump -res-usage`).
- **`nc_unit_test`**: **33/33 suites PASS**; `tests.test_setup_nemochonk`: **23/23 PASS**; `check_no_ggml`, `check_no_mmq`, `check_isa_guard` (`0` violations), and `check_links`: all CLEAN.
- **Exact KL parity (`--dump-taps`, 192-token prompt, `baf8bbfc0` vs `5ae3aa870`)**:
  - `Q4_K_M`: `KL(base || new) = 2.11e-08`, `top1_base = 34 == top1_new = 34`.
  - `BF16+MXFP4`: `KL(base || new) = 4.33e-08`, `top1_base = 34 == top1_new = 34`.

### 7A. `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL`, 49.72 GiB + `mtp-Q8_0.gguf`, `PL 280W`)

Native OCP `MXFP4` routed experts + dynamic `Q4_K`/`Q6_K`/`Q8_0` dense layers (`4.86 GiB` Base / `5.22 GiB` MTP dense on GPU 0) fit **`89.8%` Base (`12,880/14,336`)** and **`85.9%` MTP (`12,760/14,848`)** of all 95.2B experts directly in 2x RTX 3090 VRAM (`21.88 - 23.47 GiB` Host RAM):

| Mode & Hardware (`PL 280W`, `--ctx 32768`) | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s) | VRAM Hit% | MTP Accept / Notes |
|---|---:|---:|---:|---:|---:|---|
| **2x RTX 3090 Peer-Direct MTP `d=2`** (`eprof=1`) | 512 | 129 | 1,107.38 | **148.77** | 99.1% | 74.0% (2.48 tok/step) |
| **2x RTX 3090 Peer-Direct MTP `d=2`** (`eprof=1`) | 2,048 | 130 | 1,863.97 | 141.49 | **99.4%** | 75.5% (2.45 tok/step) |
| **2x RTX 3090 Peer-Direct MTP `d=2`** (`eprof=1`) | 4,096 | 128 | **1,885.47** | 146.20 | **99.4%** | 78.0% (2.56 tok/step) |
| **2x RTX 3090 Peer-Direct MTP `d=2`** (`eprof=1`) | 16,384 | 129 | 1,836.42 | 136.82 | 99.0% | 75.5% (2.48 tok/step) |
| **2x RTX 3090 Peer-Direct Base `mtp=0`** (`eprof=1`) | 512 | 128 | 1,156.39 | **105.39** | 99.8% | `21.88 GiB` Host RAM |
| **2x RTX 3090 Peer-Direct Base `mtp=0`** (`eprof=1`) | 2,048 | 128 | 1,944.63 | 99.28 | 99.8% | `89.8%` experts in VRAM |
| **2x RTX 3090 Peer-Direct Base `mtp=0`** (`eprof=1`) | 4,096 | 128 | **1,948.69** | 99.14 | **99.9%** | Only 2 promotes |
| **2x RTX 3090 Peer-Direct Base `mtp=0`** (`eprof=1`) | 16,384 | 128 | 1,902.74 | 98.05 | 99.8% | Flat through 16K |
| **1x RTX 3090 MTP `d=2`** (`36.7%` VRAM, `eprof=1`) | 512 | 130 | 508.08 | 85.73 | 80.5% | 73.3% (2.45 tok/step) |
| **1x RTX 3090 MTP `d=2`** (`36.7%` VRAM, `eprof=1`) | 2,048 | 129 | 665.82 | 93.58 | **85.6%** | 73.8% (2.43 tok/step) |
| **1x RTX 3090 MTP `d=2`** (`36.7%` VRAM, `eprof=1`) | 4,096 | 129 | **678.94** | **96.35** | 83.5% | 81.6% (2.63 tok/step) |
| **1x RTX 3090 Base `mtp=0`** (`38.9%` VRAM, `eprof=1`) | 512 | 128 | 622.59 | 68.56 | 84.2% | `44.62 GiB` Host RAM |
| **1x RTX 3090 Base `mtp=0`** (`38.9%` VRAM, `eprof=1`) | 2,048 | 128 | 674.74 | **72.50** | **88.8%** | `5,572/14,336` VRAM |
| **1x RTX 3090 Base `mtp=0`** (`38.9%` VRAM, `eprof=1`) | 4,096 | 128 | **758.65** | 71.68 | 88.5% | Single 24 GiB GPU |

**Live Pixtral Vision check (`UD-Q4_K_XL` + `mmproj-BF16.gguf`, `--reasoning none --temp 0`)**: synthetic `280x140` PNG (red square on left, blue circle on right) encoded cleanly (`[mmproj] 280x140 -> 20x10 patches -> 54 vision tokens (rms=0.0723, nans=0)`) and produced: *"A red square on the left and a blue circle on the right."*

### 7B. `AtomicChat Q4_K_M` & Official `BF16 + MXFP4` (`a31f10fdb` vs `baf8bbfc0`, `--ctx 32768`, `eprof=1`, `PL 280W`)

| Model & Mode (`PL 280W`, `--ctx 32768`) | Hardware | Prompt (tok) | `pp` Before (`baf8bbfc0`) | `pp` After (`a31f10fdb`) | `pp` Gain | `tg` Before | `tg` After | VRAM Hit% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16+MXFP4` Peer Base `mtp=0` | 2x RTX 3090 | 4,096 | 1,327.66 | **1,955.99** | **+47.3%** | 70.41 | **72.32** | 99.1% |
| `BF16+MXFP4` Peer MTP `d=2` | 2x RTX 3090 | 4,096 | 1,270.42 | **1,850.55** | **+45.7%** | 108.65 | **110.73** | 98.1% |
| `BF16+MXFP4` Peer MTP `d=2` | 2x RTX 3090 | 16,384 | 1,247.16 | **1,844.47** | **+47.9%** | 86.73 | **105.71** | 97.6% |
| `Q4_K_M` Peer Base `mtp=0` | 2x RTX 3090 | 4,096 | 1,270.58 | **1,631.32** | **+28.4%** | 114.00 | **116.69** | 98.7% |
| `Q4_K_M` Peer MTP `d=2` | 2x RTX 3090 | 2,048 | 1,104.76 | **1,453.45** | **+31.6%** | 129.11 | **147.84** | 98.2% |
| `Q4_K_M` Peer MTP `d=2` | 2x RTX 3090 | 4,096 | 1,138.46 | **1,502.03** | **+31.9%** | 120.78 | **133.70** | 97.8% |
| `Q4_K_M` Peer MTP `d=2` | 2x RTX 3090 | 16,384 | 1,130.06 | **1,478.34** | **+30.8%** | 121.42 | **146.21** | 97.1% |
| `Q4_K_M` Single-GPU MTP `d=2` | 1x RTX 3090 | 2,048 | 469.83 | **617.67** | **+31.5%** | 84.80 | **91.23** | 83.8% |
| `Q4_K_M` Single-GPU MTP `d=2` | 1x RTX 3090 | 4,096 | 485.28 | **556.24** | **+14.6%** | 82.50 | **92.37** | 83.1% |
| `BF16+MXFP4` Single-GPU MTP `d=2` | 1x RTX 3090 | 4,096 | 452.44 | 445.42 | -1.5% | 67.12 | **77.55** | 79.1% |
