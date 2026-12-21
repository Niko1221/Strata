# Muse CUDA kernel comparison

This local probe compares two FP32 operations on synthetic inputs. It opens
no models. A successful run covers just these kernels, on the named device
and launch mode. It cannot establish throughput in tokens/s, chat quality,
1.5× whole-model speed, or whether the full Basalt engine runs on Ampere.

## Build and run

Use a Visual Studio 2022 x64 developer command prompt with CUDA 13.5,
Python 3.10+ and the Windows SDK. The example starts in this directory.
Keep Basalt's MIT license with the external checkout. Use a fresh output
file. The build helper prints source hashes and the compiler command.

```bat
set "QUALITY=C:\Strata\muse-unified22\quality"
set "NVCC=D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
python build_mix.py "%QUALITY%\candidate49" "%QUALITY%\oracles80\basalt-src" "%CD%\mix_bench.exe" --nvcc "%NVCC%"
```

Run one command at a time on an idle machine. Check the returned GPU name,
PCI address and SM. Keep the raw output. Require exit code 0 and the final
`complete kernel_cases=6` line for each run.

```bat
mix_bench.exe 0000:01:00.0
mix_bench.exe 0000:01:00.0 --graph
mix_bench.exe 0000:04:00.0
mix_bench.exe 0000:04:00.0 --graph
```

The helper links the external [Basalt glue.cu](https://github.com/jesdga95/basalt/blob/9a0da14b3e626e33a656f3efc29ccb53519b315c/src/models/museglimmer/kernels/glue.cu)
directly. It includes Strata's `muse_qk.cuh` and takes the private thread
count, grid helper and head kernel from the local `muse_glimmer_gpu.cu`
into a temporary build header. No edits to either checkout are needed.
Both use the same C++20 NVCC invocation, O3, SM86 and SM120 targets, and
default floating-point settings. Record the actual revisions used alongside
the hashes. This tests the ordinary launch path with Basalt PDL disabled.

## Matched work

- `add_norm` and `k_rms_norm` with the residual flag both compute
  `x += y * w / sqrt(mean(y²) + 1e-8)` across 6,656 values per row.
  Both update the residual in place. Reduction order, reciprocal square root
  and the last addition differ. Basalt uses a fused multiply-add there.
  Strata rounds the product separately.
- `softcap_rows` and `k_head_finalize` both apply
  `20 * tanh(input * scale / 20)`. The synthetic scale 0.19611613 comes
  from the small Strata oracle fixture. Each row has 202,048 values with
  no padding. Basalt uses a separate output and multiplies by a reciprocal.
  Strata overwrites its input and divides. The additional destination bank
  affects cache behavior. No output copy is charged to either kernel.
- The probe covers 1, 4 and 8 rows. Each invocation receives a distinct
  slice initialized from the same deterministic input. Initial copies,
  graph creation, CPU verification and output transfers fall outside the
  [CUDA event interval](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html).
  A validation batch compares every element with a CPU FP64 reference to
  absolute error `1e-5 + 1e-6 * abs(reference)` and checks that every
  repeated slice matches the first bitwise within each implementation.
  Cross-implementation differences are reported as differing FP32 words
  and maximum absolute error. This tolerance applies only to this fixture.
- Each arm then runs three warmup batches and ten measured batches in
  alternating order. Each batch contains 32 norm calls or 32, 16 or 8
  head calls for 1, 4 or 8 rows respectively. A graph replays one such
  batch. Times are microseconds per call. The ratio is median Basalt time
  divided by median Strata time. Direct timing can include launch gaps.
  Report each operation, row count, GPU and launch mode separately.
