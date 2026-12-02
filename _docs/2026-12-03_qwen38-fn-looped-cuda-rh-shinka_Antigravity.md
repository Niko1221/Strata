# Implementation Log: Qwen3.8-Flash-Next Looped CUDA Engine, RH-ShinkaEvolve Optimization & GUI Download/Inference

- **Date**: 2026-12-03
- **Agent**: Antigravity (Gemini 4 Neon)
- **Branch / Worktree**: `feat/qwen38-fn-looped-cuda` (`H:\Strata\worktrees\qwen38-fn-looped-cuda`, cut from `main` `86cfd9038`)

## 1. Overview

Implemented opt-in **Looped `Qwen3.8-Flash-Next` (`--loop-adapter`)** CUDA support in Strata based on [`Tamanekokko/Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing) (`6ae861e`), accelerated it with SM-aware vectorized/shared-memory/cooperative-tiled CUDA kernels discovered via a **Riemann Hypothesis (RH)-conditional SakanaAI ShinkaEvolve real-GPU optimizer**, and wired one-click **GUI download + inference controls** for `alesha-pro/Looped-Qwen3.8-Flash-Next`.

## 2. Background & Requirements

- Reference upstream implementation: `Tamanekokko/Strata-AMD-Maxxing` commit `6ae861e` (`feat(rdna4): add opt-in --loop-adapter support`, MIT, ported from `alesha-pro/Strata`).
- Target hardware: NVIDIA CUDA (`sm_86` RTX 3080 10 GB & `sm_120` RTX 5060 Ti 16 GB, CUDA 13.3/13.5).
- Mathematical/algorithmic optimization: SakanaAI ShinkaEvolve multi-island search driven by RH-conditional primitives (Littlewood Liouville sign cancellation, Odlyzko 16-zero spectral phase, von Koch $\sigma=1/2$ hysteresis acceptance, RH-UCB island selection) with hard FP32 parity gates.
- GUI integration: One-click SHA-256-verified download of `alesha-pro/Looped-Qwen3.8-Flash-Next` (`ckpt_final.safetensors` 280,990,961 bytes, `ckpt_final.json` 839 bytes) and Serving UI controls (`--loop-adapter`, `--loop-passes`, `STRATA_LOOP_CUDA_CFG`).

## 3. Changed & Added Files

- `engine/include/strata/math/qwen38_loop_rh.hpp` — RH-conditional mathematical primitives & `LoopCudaKernelConfig` genome.
- `engine/include/strata/kernels/loop_adapter.hpp` & `engine/src/kernels/cuda/loop_adapter.cu` — Opt-in `--loop-adapter` safetensors loader, schedule builder, baseline & RH-ShinkaEvolve optimized CUDA kernels (`float4`, `__shared__` tmp cache, cooperative `TILE_R` multi-rank tiling, SM-aware defaults).
- `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/core/verify.hpp`, `engine/include/strata/kernels/shared_expert.hpp`, `engine/src/kernels/cuda/shared_expert.cu`, `engine/src/core/session.cpp`, `engine/src/core/verify.cpp`, `engine/src/prefill/prefill.cpp`, `engine/src/program/generate.cpp` — Opt-in engine wiring (`--loop-adapter`, `--loop-passes`, `--loop-cd-omega`).
- `terminal/strata_control/doctor.py`, `terminal/strata_control/user_args.py` — Control CLI argument preservation.
- `engine/tests/loop_adapter_cuda_bench.cu` — Real-checkpoint CUDA parity & full 16-layer core pass benchmark harness.
- `tools/evolution/qwen38_loop_rh_evolve.py` — RH-conditional SakanaAI ShinkaEvolve real-GPU optimizer (using `logging`, zero `print`).
- `app/host/server/loop-adapter.mjs`, `app/host/server/index.mjs`, `app/host/server/native-settings.mjs`, `app/host/server/native-serving-policy.mjs`, `app/host/src/components/NativeSettings.tsx`, `app/host/tests/loop-adapter-gui.test.mjs` — GUI one-click download API + UI + Serving policy & unit tests.
- `docs/QWEN38_FN_LOOPED_CUDA.md`, `_docs/2026-12-03_qwen38-loop-rh-evolve-receipt.json` — Documentation and verified real-GPU evolutionary receipt.

## 4. Verification Results

1. **CUDA Build (`nvcc -O3 -std=c++20 -gencode sm_86;sm_120`)**: `loop_adapter.cu` + `loop_adapter_cuda_bench.cu` → **PASS** (0 errors, 0 warnings).
2. **Real-GPU RH-ShinkaEvolve Benchmark** (`alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`, SHA-256 `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`):
   - **RTX 5060 Ti (`SM 12.0`)**: Baseline `5,030.22 µs` → Evolved **`4,101.00 µs`** (**1.23×** decode, **1.18×** weighted, `parity_ok=True`).
   - **RTX 3080 (`SM 8.6`)**: Baseline `5,370.97 µs` → Evolved **`4,088.26 µs`** (**1.31×** decode, **1.25×** weighted, `parity_ok=True`).
3. **Host TypeScript & Unit Tests** (bundled Node `v24.22.3`):
   - `tsc --noEmit` → **PASS** (0 errors).
   - `node --test tests/loop-adapter-gui.test.mjs tests/native-serving-policy.test.mjs` → **33/33 PASS** (0 fail).

## 5. Residual Risks & Next Actions

- Full `strata.exe` CMake CUDA engine rebuild + end-to-end 125B `Qwen3.8-Flash-Next` GGUF generation with `--loop-adapter` was not run here (weights ~70 GB); rebuild the CUDA engine package when preparing the next desktop release (`v0.10.1` / `v0.11.0`).
