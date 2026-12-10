# Running Amazon Ergo (1.1T / 55B Active MoE) in 12 GB VRAM (`strata-ergo`)

`strata-ergo` is an opt-in CUDA + CPU streaming inference engine in Strata for **Amazon Ergo** (`Amazon-FMR/Ergo`),
a 1.1-trillion-parameter Mixture-of-Experts model (55B active parameters per token, 64 layers = 1 dense + 63 MoE,
256 routed MXFP4 experts top-8 + 1 shared expert, 3:1 Sliding Window Attention 512 + RoPE / Global NoPE, 262,144 vocab).

## Why naive offloading does not fit in 12 GB VRAM

Even before loading any of the 16,128 routed experts (~575 GB in MXFP4), Ergo's always-active BF16 weights total **~41.6 GB**:

- `attention.wqkv.weight` (64 layers): 10.74 GB
- `attention.wo.weight` (64 layers): 8.59 GB
- `shared_up_proj` + `shared_down_proj` (63 layers): 16.91 GB
- Layer 0 dense FFN (`up` + `down`, intermediate 32,768): 1.07 GB
- `output.weight` (LM head, 262,144 × 8,192): 4.29 GB
- `tok_embeddings.weight` (F32, 262,144 × 8,192): 8.59 GB

Keeping the non-expert weights resident in VRAM exceeds 12 GB by 3.5×.

## How `strata-ergo` fits full 1.1T Ergo inside 12 GB VRAM

`strata-ergo` bounds GPU memory strictly under `--vram-budget-mib` (default `11264` MiB = 11.0 GiB for 12 GB GPUs,
automatically capped to `free_vram - 512 MiB` on smaller cards such as a 10 GB RTX 3080):

1. **Double-buffered layer trunk streaming (1,096.5 MiB)**: keeps only two active layers' attention, shared expert, and router weights in VRAM at once. Layer 0's 32,768-wide dense FFN is streamed in 8,192-row chunks reusing the same trunk buffer.
2. **3-Tier Expert Cache (VRAM LRU -> Host RAM LRU -> Direct Safetensors Slice)**:
   - Each MXFP4 routed expert is 34.03 MiB (`up_proj`, `up_proj_scale`, `down_proj`, `down_proj_scale`, `expert_output_norm.scale`).
   - Remaining VRAM headroom is filled with a **Tier-0 GPU VRAM LRU Cache** (233 full MXFP4 experts on a 12 GB budget at 32K FP8 KV; 154 experts on a 10 GB RTX 3080).
   - Cache misses check **Tier-1 Host RAM LRU** (`--ram-budget-mib`, default 16 GiB = 481 experts) and fall back to **Tier-2 exact byte-slice reads** directly from HuggingFace safetensors shards (`model.safetensors.index.json`).
3. **Chunked LM Head (512.0 MiB)** and **on-demand embedding lookup (32 KiB/token)**: streams `output.weight` in 32,768-row chunks and reads `tok_embeddings.weight` one row at a time.
4. **Hybrid SWA-512 + Global NoPE FP8 KV Cache (1,105.5 MiB @ 32K ctx)**:
   - The 48 SWA-512 layers use a constant **49.5 MiB** ring buffer regardless of context length (even up to 1M tokens).
   - Only the 16 Global NoPE layers grow with context (**1,056.0 MiB** at 32K in FP8 E4M3).

## Building `strata-ergo`

`strata-ergo` is opt-in (`-DSTRATA_BUILD_ERGO=OFF` by default in `engine/CMakeLists.txt`), keeping the default Strata build byte-identical.

```sh
# Standalone CUDA build (Windows / Linux)
cmake -S engine/src/ergo -B engine/build/ergo-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ERGO_CUDA_ARCHS="86;120"
cmake --build engine/build/ergo-cuda --parallel 5
```

## Running

```sh
# Print the exact 12 GB VRAM budget ledger for full 1.1T Amazon Ergo
strata-ergo --plan --vram-budget-mib 11264 --ctx 32768 --kv-dtype fp8

# Run real GPU full-1.1T-scale VRAM & kernel verification (no 626 GB weights needed)
strata-ergo --bench-full-scale --vram-budget-mib 11264 --ctx 32768 --kv-dtype fp8

# Run inference directly from a downloaded Amazon-FMR/Ergo safetensors directory
strata-ergo --model /path/to/Amazon-FMR-Ergo --tokens 2,1234 --max-tokens 32 \
  --vram-budget-mib 11264 --ram-budget-mib 16384 --ctx 32768 --kv-dtype fp8
```

## Measured verification (2026-12-02)

Measured on Windows 11, CUDA 13.3, MSVC 19.44:

| Check | Hardware | Budget Cap | Measured Peak VRAM | Tier-0 VRAM Experts | Result |
| --- | --- | --- | --- | --- | --- |
| Full 1.1T `--bench-full-scale` (32K FP8 KV) | NVIDIA RTX 5060 Ti 16 GB (`sm_120`) | 11,264 MiB (11.00 GiB) | **11,198 MiB (10.94 GiB)** | 233 | PASS (220.39 ms / 1 MoE layer + 262K LM head) |
| Full 1.1T `--bench-full-scale` (32K FP8 KV) | NVIDIA RTX 3080 10 GB (`sm_86`) | 8,583 MiB (8.38 GiB, auto-capped) | **8,508 MiB (8.31 GiB)** | 154 | PASS (196.74 ms / 1 MoE layer + 262K LM head) |
| Multi-shard Mini-Ergo MXFP4 parity (NumPy vs CPU) | x86-64 CPU | — | — | — | PASS (`cosine=1.0000000`, `max_abs=1.19e-6`, top-1 match) |
| Multi-shard Mini-Ergo MXFP4 parity (NumPy vs CUDA FP16 KV) | RTX 5060 Ti (`sm_120`) | 11,264 MiB | 4.0 MiB | 48 | PASS (`cosine=0.9999999`, `max_abs=5.41e-4`, top-1 match) |
| Multi-shard Mini-Ergo MXFP4 parity (NumPy vs CUDA FP8 KV) | RTX 5060 Ti (`sm_120`) | 11,264 MiB | 4.0 MiB | 48 | PASS (`cosine=0.9968070`, top-1 match) |

## Limits and unverified scope

- Full 626 GB `Amazon-FMR/Ergo` real checkpoint weights were **not** downloaded or evaluated end-to-end on this machine (local free disk space was ~61 GB across `C:\` and `H:\`). Architecture parity was verified against `Amazon-FMR/Ergo`'s official `config.json`, `model.safetensors.index.json`, shard headers, and `llama.cpp#33485` via a multi-shard MXFP4 synthetic checkpoint, and full 1.1T VRAM sizing/execution was verified on real `sm_120` and `sm_86` GPUs.
- Current CUDA kernels target decode (`M=1`) and use portable warp-reduced BF16 / OCP MXFP4 GEMV (`sm_75..sm_120`); batched prefill GEMM, async disk prefetch threads, HIP/SYCL/Metal backends, and DSpark speculative decoding are left for follow-up PRs.
