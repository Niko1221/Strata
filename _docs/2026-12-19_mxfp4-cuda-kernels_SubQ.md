# MXFP4 (ggml type 39) in the CUDA quant kernels

- Date: 2026-12-19
- Agent: SubQ (OpenCode subagent, worktree `.worktrees/hakua-0127-release`, branch `main-merge`)
- No commit was made.

## ??
`engine/src/kernels/cuda/iq_kernels.cu` now decodes and dots ggml type 39 (MXFP4,
`block_mxfp4`: one E8M0 exponent and 16 packed E2M1 nibble bytes per 32 values, 17 bytes)
natively, so the NemoChonk CUDA engine can keep MXFP4 weights in its cache instead of
widening them to f32. The compute path is plain integer/float code: it runs unchanged on
Ampere (sm_86, RTX 3080, no FP4 hardware) and Blackwell (sm_120, RTX 5060 Ti).

## ?????
- The NemoChonk GPU port (`engine/src/nemochonk/nemochonk_gpu.cu`, owned by another agent)
  selects a weight format through `iq_mmvq_supported()` / `iq_row_bytes()` and runs
  `iq_mmvq()`. MXFP4 had to be added to those kernels.
- Follow-up requirement from the owner: an RTX 30 (sm_86) compatibility layer - the MXFP4
  dot and dequant must be software (nibble extraction plus ordinary float FMA), with no
  sm_120-only intrinsic and any Blackwell path guarded by the architecture macro.

## ?????
- `block_mxfp4` is 17 bytes, so `qs` is only 1-byte aligned: the dot uses llama.cpp's
  `get_int_b1` (four byte loads) instead of `get_int_b4` (a misaligned 32-bit load faults).
- `kvalues_fp4` holds the E2M1 values doubled, so the E8M0 scale is `2^(e-127)/2`, exactly
  ggml's `ggml_e8m0_to_fp32_half` (bit-built; equal to `ggml_cuda_e8m0_to_fp32(e) * 0.5f`).
- `Fmt<39>`: qk 32, ipb 1, step 1 - one dot call per block, covering all 32 values (the
  union of upstream's two `VDR_MXFP4_Q8_1_MMVQ=2` calls).
- No Blackwell-specific MXFP4 path was added, so there is nothing to guard: the same
  software path is compiled for sm_86 and sm_120. `nvfp4_decode_sm120` stays as it was.
- PC-wide pre-implementation files (`CLAUDE-FABLE-5.md`, the MILSPEC skill) are missing in
  this environment; work proceeded under the project AGENTS.md baseline.

## ????????
- `engine/src/kernels/cuda/iq_kernels.cu` (only file changed)
- `engine/tests/cuda/mxfp4_parity_test.cpp` (new test, not registered in CMake)
- `engine/include/strata/kernels/iq_kernels.hpp`: not changed (its branch-local diff is
  another agent's `iq_mmvq_supported` declaration).

## ???? (iq_kernels.cu, line numbers on this tree)
- 81: `get_int_b1` - alignment-safe 4-byte word load.
- 818: `e8m0_to_f32_half` - E8M0 byte to float, bit-built, identical to ggml's CPU helper
  for all 256 bytes (proved by the dequant parity below).
- 825: `vec_dot_mxfp4_q8_1` - 4 words, 8 dp4a against the q8_1 block, one float scale.
- 1087: `STRATA_MMVQ_FMTS` now lists `X(39)`.
- 1090: `Fmt<39>` { qk 32, ipb 1, step 1 }.
- 1966-1988: `kSplit<39>` and `Split<39>` (decode-once variant, same operation order).
- 4117: `dq_mxfp4` - 256 values = 8 blocks, 4 threads per block, 8 values each.
- 4199: `case 39` in `dq_dispatch`.
- 4250/4252: `is_iq()` includes 39 in both branches.
- 6286: `iq_row_bytes`: `(n / 32) * sizeof(block_mxfp4)`.

## ??????
- Configure (VS 2022 x64 shell, CUDA 13.5 pinned, Ninja):
  `cmake -G Ninja -S engine -B H:\Strata\mxfp4-build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" "-DCMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe" "-DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"`
  (first attempt exit 1: a missing qwen35 test source in the shared worktree, unrelated;
  reconfigured with `-DSTRATA_NATIVE_EXPERTS=OFF`, exit 0; later `-DSTRATA_NATIVE_EXPERTS=ON`, exit 0)
- Build: `cmake --build H:\Strata\mxfp4-build --target strata_kernels ggml-base strata_pf_fp4 --parallel 5` -> exit 0
- Test: `H:\Strata\mxfp4-build\build_mxfp4_parity.cmd` (cl + link against
  strata_kernels.lib, strata_pf_fp4.lib, strata_quant.lib, ggml-base.lib, strata_core.lib,
  cudart/cudadevrt) -> exit 0
- Runs: `CUDA_VISIBLE_DEVICES=0|1 STRATA_OLD_IQ_MMVQ=0|1 H:\Strata\mxfp4-build\mxfp4_parity\mxfp4_parity_test.exe`

## ????????
All four runs exit 0 (RTX 5060 Ti sm_120 and RTX 3080 sm_86, each with the decode-once
`Split` path and the old per-entry path `STRATA_OLD_IQ_MMVQ=1`):

| card | path | ncols | comparisons | bad | max abs | max rel |
|---|---|---|---|---|---|---|
| RTX 5060 Ti sm_120 | split | 1 | 64 | 0 | 296 | 7.35e-07 |
| RTX 5060 Ti sm_120 | split | 3 | 192 | 0 | 326 | 3.83e-06 |
| RTX 5060 Ti sm_120 | split | 8 | 512 | 0 | 721 | 4.74e-06 |
| RTX 5060 Ti sm_120 | old | 1/3/8 | 64/192/512 | 0 | 296/326/721 | 7.35e-07/3.83e-06/4.74e-06 |
| RTX 3080 sm_86 | split | 1/3/8 | 64/192/512 | 0 | 296/326/721 | 7.35e-07/3.83e-06/4.74e-06 |
| RTX 3080 sm_86 | old | 1/3/8 | 64/192/512 | 0 | 296/326/721 | 7.35e-07/3.83e-06/4.74e-06 |

Dequant (`iq_dequant_f32` vs `dequantize_row_mxfp4`, every E8M0 byte 0..255, 32768 values):
0 differ on both cards, max abs 0 (bit-exact). The large absolute dot errors are
proportional to reference magnitudes of up to ~4e9; the relative error is float rounding
(<= 4.8e-6, tolerance 1e-4).

## ?????
- The real MXFP4 model run through NemoChonk was not done: it waits for the model download
  and the NemoChonk CUDA port (owned by another agent).
- Only the mmvq, dequant and embedding paths take type 39. The grouped native-expert
  gate/up/down lists (`STRATA_GU_FMTS` / `STRATA_D_FMTS`, `DotG`, the fused dispatch cases)
  do not include it; NemoChonk uses `iq_mmvq`, so this is not needed there, but an expert
  path with MXFP4 would fall back or be refused.
- HIP was not built or tested (CUDA only). The parity test is not registered in CMake
  (no CMake file was in scope); it compiles by hand as documented in its header.
- No full engine test suite was run; only the MXFP4 parity test.

## ?????????
- Run the MXFP4 GGUF through NemoChonk on sm_120 and sm_86 when the model and the GPU port
  are ready, and compare logits with the CPU forward.
- If an expert path ever needs MXFP4, add 39 to the GU/D format lists and dispatch cases
  and extend this parity test to the grouped kernels.
