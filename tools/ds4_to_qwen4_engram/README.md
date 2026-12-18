# `ds4_to_qwen4_engram` — Strata Cross-Model Engram & Online Residual Memory Bridge

Transfers DeepSeek-V4.1-Flash-1214 (`194.56 GiB` `Q8_0` Engram, 384M rows/layer, 6144-d/layer) into **Qwen4-35B-A3B** Layer-1 PLE (`blk.1.ple_value.weight` / `blk.1.ple_key.weight`, 2048-d), paired with a C++20 Online Residual-L1 overlay and `hakua-memory` contradiction / false-belief / LLM-Judge bridge.

## 3-Layer Architecture

1. **Layer 1 — Static Frontier Memory (GGUF v3 / Safetensors + CUDA 13.5 `sm_120` & C++20 NVMe CLOCK Cache)**
   - **Backbone-free Ridge Warm-Start + Residual SwiGLU Distillation** (`run_rtx5060ti_ridge_distill.py`, `export_ridge_gguf_safetensors.py`): exports standard **GGUF v3** (`ds4_to_qwen4_ple_ridge.gguf`) and **Safetensors** (`ds4_to_qwen4_ple_ridge.safetensors`).
   - **Native CUDA 13.5 (`sm_120`) + C++20 Fused Engine** (`d4q4_vram_q8_kernel.cu`, `d4q4_gguf_reader.hpp`): 512 MiB VRAM Q8_0 resident pool (`1,973,790` rows) + fused register dequantization + cuBLAS BF16 Tensor Core projection + bias kernel.
   - **Zero-Allocation C++20 NVMe CLOCK Cache** (`d4q4_nvme_cache.hpp`): direct 272-byte row reads from the 194.56 GiB GGUF shard with 100% warm hit rate.
   - **Zero-PyTorch Python Inference** (`verify_julietta_safetensors.py`): verified with PyPI `julietta 0.2.0` (`dev=cuda`).

2. **Layer 2 — Online Residual-L1 KKT Overlay + Binary Persistence (`d4q4_online_residual.hpp`, `d4q4_online_store.hpp`)**
   - Header-only C++20 port of log-space Residual-L1 KKT bisection (inspired by Engramer ver.0.02) with `O(1)` belief-state gating (`ACTIVE`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`), provenance IDs, Ebbinghaus retention decay, and fast binary snapshot save/reload (`0.451 ms` save / `0.391 ms` load for 1,000 entries).

3. **Layer 3 — `hakua-memory` Contradiction, False-Belief & LLM-Judge Bridge (`hakua_engram_judge_bridge.py`, `hakua_llm_judge.py`)**
   - Consumes `engram_contradiction` JSONL events emitted by `d4q4_online_residual.hpp`, arbitrates contradictions via local OpenAI-compatible LLM-as-a-Judge with fail-closed `QUARANTINE`, and synchronizes `ebbinghaus.db` (`memories`, `memory_relations`, `correction_rehearsals`, `memory_events`) and `semantic.db` (`evaluations`, `memory_state_cache`).

## Verified Benchmarks (RTX 5060 Ti `sm_120` / RTX 3080 `sm_86`, 18,038 train / 2,005 val)

### Distillation Quality (2,005 held-out val)

| Method | `kl_val` | `mse_ple_val` | `cos_ple_val` | `cos_ple_key` | `cos_emb` | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train-Mean Baseline | `0.052544` | — | `0.4048` | — | `0.2555` | — |
| Permuted Keys Control | `0.055743` | `0.090711` | `0.3502` | — | `0.1571` | — |
| RTX 3080 20 ep MLP (`l14_only`) | `0.030893` | `0.056313` | `0.5095` | `0.8918` | `0.3247` | `30.8s` |
| RTX 3080 20 ep MLP (`both L1+L14`) | `0.029763` | `0.055091` | `0.5306` | `0.8941` | `0.3432` | `26.8s` |
| **RTX 5060 Ti Closed-Form Ridge (0 backprop, $\lambda=10^4$)** | **`0.026998`** | **`0.046493`** | **`0.6123`** | **`0.9135`** | **`0.5282`** | **`1.15s`** |
| **RTX 5060 Ti Ridge + Residual SwiGLU MLP (15 ep, GGUF v3)** | **`0.024741`** | **`0.044944`** | **`0.6183`** | **`0.9160`** | **`0.5302`** | `36.7s` |

### Runtime Throughput & Latency

| Component | Target | Verified Result |
| --- | --- | --- |
| Native CUDA 13.5 + C++20 (`d4q4_vram_q8_kernel.cu`, GGUF v3) | RTX 5060 Ti `sm_120`, `B=64` | **`0.00094 ms/tok` (`1,063,980 tok/s`)**, `dequant_max_rel_err=0.00386` |
| Native CUDA 13.5 + C++20 (`d4q4_vram_q8_kernel.cu`, GGUF v3) | RTX 5060 Ti `sm_120`, `B=1` | **`0.07293 ms/tok` (`13,711 tok/s`)** |
| PyTorch `2.16.0+cu135` 512 MiB VRAM Q8_0 Cache | RTX 5060 Ti `sm_120`, `B=64` | `0.0182 ms/tok` (`54,855 tok/s`) |
| `julietta 0.2.0` CUDA (zero-PyTorch Safetensors) | RTX 5060 Ti, `B=64` | `0.0583 ms/tok` (`17,144 tok/s`), `max_abs_err=1.86e-07` |
| C++20 NVMe CLOCK Cache (`d4q4_nvme_cache.hpp`, 64 MiB) | Real 194.56 GiB `shard3` | Warm **`15.085 ms/tok`** (`11.5x` over cold `173.011 ms/tok`, `100%` hit) |
| C++20 Online Residual-L1 (`d4q4_online_residual.hpp`) | CPU (64 facts / 100k queries) | Update **`5.911 ms`** (`64/64` recall), lookup **`19.6 ns`** |

## Quick Build & Run

```bat
:: 1. C++20 Online Residual-L1 + Hakua-Memory Contradiction Test
build_test_d4q4_online_residual.bat

:: 2. C++20 NVMe CLOCK Cache Benchmark (real shard3)
build_test_d4q4_nvme.bat

:: 3. Native CUDA 13.5 (sm_120) + C++20 GGUF v3 Full-Stack Benchmark
build_test_d4q4_cuda135.bat

:: 4. Hakua-Memory SQLite Judge Bridge & LLM-Judge Unit Tests
python -m unittest test_hakua_llm_judge.py -v
python hakua_engram_judge_bridge.py
```

Or build all C++20 / CUDA 13.5 targets with CMake:

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release
```
