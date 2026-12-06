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

## With more VRAM, more GPUs or more RAM

The 12 GB layout streams every layer from disk on every token. That is about 39 GiB of reads per token, so it
is slow. When the machine has more room, `strata-ergo` uses it:

- **Resident trunk** (`--trunk auto`, the default): a layer's attention, shared-expert and router weights stay
  in VRAM when they fit. Layers that do not fit are streamed from a copy in host RAM, not from disk.
- **Several GPUs** (`--devices 0,1`): the layers are split over the cards. `--vram-budget-mib` is per card;
  `0` means all free VRAM minus 512 MiB. Two 24 GB cards hold the trunk of all 64 layers, the whole LM head and
  the KV cache.
- **Pinned host RAM tier and parallel direct reads**: experts are read from the shards with `O_DIRECT` by
  `--io-threads` threads (default 16) straight into pinned memory. `--ram-budget-mib` sets the size of the tier.
- **CPU experts** (`--cpu-experts`): a routed expert that is not in VRAM is computed on the CPU (AVX-512) from
  host RAM. Uploading 8 experts per layer (272 MiB) costs more time than computing them on the CPU.
  `--upload-per-layer 1` sends one of the eight to the GPU as well. The rows of all CPU experts of a layer are
  spread over `--cpu-threads` threads (default: all), because the work is bound by memory bandwidth.
- **Experts on every GPU at once** (on by default with `--cpu-experts` and several GPUs; `--no-split-experts`
  turns it off): the layers run one after the other, so only one GPU works at a time. The routed experts of a
  layer are therefore spread over all GPUs by expert id; the idle GPUs get the FFN input (32 KB) from host
  memory, run their share at the same time and hand back one summed vector.
- **8-bit trunk** (`--trunk-dtype int8`, off by default, **lossy**): the resident attention, shared-expert,
  dense-FFN and LM-head matrices are quantised at load time to int8 with one scale per row (the router stays
  BF16). This halves the trunk in VRAM, and the freed VRAM holds routed experts, which are then no longer
  read from host RAM. On the Mini-Ergo model the logits keep a cosine of 0.972 to 0.9996 to the BF16 reference,
  depending on the prompt (top token changed on 1 of 6 prompts); the effect on the real model's output quality
  was not measured.
- **4-bit trunk** (`--trunk-dtype mxfp4`, **much more lossy**): the same matrices in the MXFP4 format of the
  routed experts. About 1,050 VRAM expert slots on two 24 GB cards instead of 780. On Mini-Ergo the cosine
  drops to 0.82 to 0.88 and the top token changed on 4 of 6 prompts. On the synthetic checkpoint it is not
  faster than int8 (0.132 s against 0.126 s per token), because int8 already keeps nearly every expert in VRAM.
- **Faster kernels**: the MXFP4 GEMV reads whole words and decodes in registers. Attention is split into a
  score pass and a chunked softmax pass.

```sh
# Two 24 GB cards, 128 GB RAM
strata-ergo --model /path/to/Amazon-FMR-Ergo --tokens 2,1234 --max-tokens 32 \
  --devices 0,1 --vram-budget-mib 0 --ram-budget-mib 70000 --cpu-experts --upload-per-layer 1
```

### Measured on synthetic weights (2026-12-06)

Hardware: 2 x NVIDIA RTX 3090 24 GB (PCIe 4.0 x8 each), AMD Ryzen 7 7800X3D, 128 GB DDR5, WD SN850X NVMe,
Linux, CUDA 13.1. The checkpoint is synthetic: `tests/gen_synth_ergo.py --experts 32` writes the real tensor
names and shapes for all 64 layers with random values (114 GiB; 32 routed experts per layer, still top-8).
Random weights make the router pick experts almost uniformly, which is the worst case for the expert caches.
The real 626 GB checkpoint was **not** run.

| Setup | Time per token |
| --- | --- |
| Before these changes: 1 GPU, 11,264 MiB, page cache warm | 84 s |
| 1 GPU, 11,264 MiB, default flags (15 layers resident) | 5.7 s |
| 1 GPU, 23,386 MiB, `--cpu-experts`, experts in RAM (38 layers resident) | 1.97 s |
| 2 GPUs, all 64 layers resident, experts uploaded from RAM | 1.49 s |
| 2 GPUs, `--cpu-experts --upload-per-layer 1`, experts in RAM, one thread per expert | 0.37 s (2.7 tokens/s) |
| 2 GPUs, same, expert rows spread over all threads (about 200 VRAM expert slots) | 0.34 s (2.9 tokens/s) |
| 2 GPUs, `--cpu-experts --trunk-dtype int8` (about 780 VRAM expert slots) | 0.125 s (8.0 tokens/s) |
| 2 GPUs, same, routed experts of a layer run on both GPUs at once | 0.106 s (9.5 tokens/s) |
| 2 GPUs, same, RAM tier of 9.6 GiB so that most experts come from disk | 2.0 s |

The host RAM of this machine reads at most 47 GB/s, and a token needs about 18 GB of routed experts, so
experts computed from RAM cap the speed near 3 tokens/s. Only experts that sit in VRAM escape that limit.
The int8 row depends on the share of experts that fit in VRAM: 780 slots are 39% of this checkpoint's 2,016
experts but under 5% of the real model's 16,128, so expect less from the real checkpoint unless its routing is
strongly skewed.

Kernel times on one RTX 3090 (`--bench-full-scale`): MXFP4 expert GEMV 0.28 ms before and 0.08 ms after;
attention over 32,768 tokens in a Global layer 34.8 ms before and 2.8 ms after; over a full 512-token window
0.45 ms before and 0.08 ms after.

Checks: `--trunk stream` gave logits that are bit-identical to the engine before these changes, up to the
attention change. After it, the Mini-Ergo parity test passes in every mode (resident, streamed, two GPUs, CPU
experts) for 12 and 330 tokens, with the same cosine against the NumPy reference as before.

Limits: with the real model only about 2,000 of the 16,128 experts fit in 70 GiB of RAM. How often a token
needs an expert from disk depends on the real routing, which was not measured. One NVMe drive delivered about
7 GB/s here, so a token whose experts all come from disk takes about 2.5 s.

## Limits and unverified scope

- Full 626 GB `Amazon-FMR/Ergo` real checkpoint weights were **not** downloaded or evaluated end-to-end on this machine (local free disk space was ~61 GB across `C:\` and `H:\`). Architecture parity was verified against `Amazon-FMR/Ergo`'s official `config.json`, `model.safetensors.index.json`, shard headers, and `llama.cpp#33485` via a multi-shard MXFP4 synthetic checkpoint, and full 1.1T VRAM sizing/execution was verified on real `sm_120` and `sm_86` GPUs.
- Current CUDA kernels target decode (`M=1`) and use portable warp-reduced BF16 / OCP MXFP4 GEMV (`sm_75..sm_120`); batched prefill GEMM, async disk prefetch threads, HIP/SYCL/Metal backends, and DSpark speculative decoding are left for follow-up PRs.
