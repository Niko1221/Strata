# Universal GGUF — four-layer orthogonal oracle

Strata's zero–llama.cpp `strata-universal` runner is organized so one **C11 scalar** path is the golden
reference and CUDA 13.5 (sm_86 / sm_120) is a fast mirror. Do not duplicate per-family oracles.

## Layer 1 — Weight codec (27 GGUF types)

| Primitive | Golden | Mirror |
|-----------|--------|--------|
| `dequant_row` | `strata_cpu_dequant_row` (`universal_cpu_quant.c`) | `cuda::dispatch_dequant` |
| `dot_vec` / GEMV row | `strata_cpu_vec_dot_q` | `cuda::gemv_f32` |

Same `StrataGgufQType` dispatch table on CPU and CUDA. GSQ-RCO mixed quant is per-tensor `qtype` only.

**Tests:** random blocks — scalar vs AVX2 vs CUDA; max abs err on dot and dequant.

## Layer 2 — Residual and norm contract

Independent nodes: pre-mixer norm, mixer delta, **residual add before post-attn norm**, post-attn norm on
the residual sum (FFN input), FFN norm (or parallel-residual branch from pre-block `x`), post-FFN norm on
delta before second residual.

Golden semantics are documented in `CpuUniversalRunner::forward_token` (`universal_cpu.hpp`). GPU must
match order, not reuse llama.cpp naming alone.

**Diagnostics:** `--dump-hidden DIR` writes `L%02d_mixer.f32` / `L%02d_ffn.f32` after each stage (CPU).

## Layer 3 — Sequence mixer (four kinds)

| `LayerMixer` | CPU | CUDA |
|--------------|-----|------|
| `Attention` | yes | yes |
| `QSA` | yes | partial (indexer host assist) |
| `Mamba2` | yes | yes |
| `GDN` | yes | pending |

## Layer 4 — Channel mixer

Dense SwiGLU / GeGLU / plain GeLU and MoE (+ shared expert). mHC / quality-guarded routing lives in
family engines; add as contract nodes when ported.

## Parity harness

- In-process: `STRATA_CPU_ISA=scalar` vs default AVX2 (`universal_cpu_isa`).
- Cross-backend: `tools/verify_universal_oracle.py` (move ground truth from external llama.cpp to scalar CPU).
- Production goal: logits top-100 Jaccard + stage hidden max error in one command.

## Phase roadmap

1. GPU layer-2 contract (post-attn on residual sum; parallel residual) — **done in `universal_gpu.cu`.**
2. Codec auto-gates for all 27 types.
3. GDN CUDA mirror of `run_gdn_layer`.
4. QSA indexer device-complete + tail-page assertions.
5. Export codec dispatch to main `strata` CUDA family paths.