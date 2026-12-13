# Qwen4 K16 CUDA checks

[日本語](#日本語) · [Per-process results](probe-results.json) · [CPU reference and CUDA calls](combine_check.cpp)

The Windows x64 replay used CUDA 13.5.37 and driver 621.47. Each row below
covers seven fresh child processes. See [the router build](README.md)
and [the experimental source](../design-host/README.md).

| GPU | Router stock, plain, alpha | Combine plain, dispatch 0 / 1 | Combine alpha, dispatch 0 / 1 |
| --- | --- | --- | --- |
| RTX 3080, SM 86 | 3/3 | 2/2 | 2/2 |
| RTX 5060 Ti, SM 120a | 3/3 | 2/2 | 2/2 |

The runner required exit 0, empty stderr and one exact stdout line. A
previous run had exit codes alone. The first capture attempt found a
competing process and stopped before launching a probe. The completed
replay recorded all 14 replies. The external guard sampled free RAM,
commit, build disk and system disk, with minima of 9,326, 46,814, 30,021
and 6,216 MiB. No model was loaded by the probes.

Each combine run checked 34 synthetic cases and five K17 rejections.
The CPU reference includes single and multi-row paths, direct hits,
gated hits and sparse additions. Tests include rank 16 alone, a partial
vector width of 259 where supported, and empty, mixed and full masks at
width 2,048. Every compared binary32 result matched. The 512 guard floats
on each side stayed intact. The flag check reads the dispatch setting.
It cannot tell which instruction sequence executed inside a kernel.

The two links share one combine object. Alpha changes routing upstream.
These repeated cases check linkage and arithmetic. They provide no
independent quality observations or speed measurements.

The local link record pins these SHA-256 values. The guarded replay
checked both archives against their frozen build records. The router
hashes match [the earlier runs](router-results.json).

| Input | SHA-256 |
| --- | --- |
| `combine_check.cpp` | `da9b485d5bc95d7c945d0942fb94f792f77be78e73220c079ee885d0933948a1` |
| `native_moe.cu.obj`, both modes | `06a9432dce4921f17d271f34d7751a466b4f21c5858d48f6791054dd161fd5e7` |
| `strata_kernels.lib`, plain | `379f6e33b78e085d2e5afd42c58431b6f9654986755587307b3b9e43ff9a8768` |
| `strata_kernels.lib`, alpha | `94a982a63569e1cee47c657c853383ac58aa68ea81314e18ebe7d2ba0d58e5d4` |

## Reproduce

Use Python 3.12. The offline check reads the saved child output.
The tests also exercise missing and repeated records, wrong devices,
empty output, stderr and changed binary hashes.

```powershell
Set-Location research/moe-routing/design-device
python -I -B check_probes.py check probe-results.json
python -I -B test_probes.py
```

To rerun on the two GPUs, first follow the [router instructions](README.md).
Keep the three executables in separate folders per card. Build the
[patched engine](../design-host/README.md) with MSVC 2022, CUDA 13.5,
the Q4 Lite geometry, window 8 and both native architectures. Apply
[alpha-source-scope.patch](alpha-source-scope.patch) after the other
three patches to reproduce the local build. It confines the alpha
definition to the two translation units that use it. Keep K16 global.

For each K16 variant add the following target at the end of the isolated
engine CMakeLists.txt. Put `combine_check.cpp` beside that file.
Build with `cmake --build BUILD --target combine_check --parallel 5`
and copy each result into a new combine directory as `plain.exe` or
`alpha.exe`. This is a source rebuild recipe. The recorded run linked one
MSVC host object directly against the two frozen kernel archives and the
same dependencies. Rebuilt executable hashes may differ.

```cmake
add_executable(combine_check EXCLUDE_FROM_ALL combine_check.cpp)
target_compile_features(combine_check PRIVATE cxx_std_20)
target_compile_definitions(combine_check PRIVATE
    STRATA_Q4_K16=1 STRATA_VERIFY_MAX_T=8 STRATA_Q4_OPT=1)
target_include_directories(combine_check PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}/strata_geometry ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(combine_check PRIVATE strata_kernels
    strata_engine strata_prefill strata_spec strata_qwen35 strata_pf_own
    strata_core strata_pf_fp4 strata_kernels_cpu strata_zstd_dec strata_quant
    CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)
```

Use a guarded idle Windows session with `psutil`, `nvidia-smi` and the
CUDA runtime DLLs on PATH. Replace the three example directories below.
Each child sees one device by UUID. The runner records only the GPU name,
compute capability, driver and test details. To pin existing executables,
pass `--pins hashes.json` containing the `executables` object from a
separate build record. Use a fresh output path.

```powershell
python -I -B check_probes.py run --router86 ./r86 --router120 ./r120a --combine ./combine --out ./new.json
python -I -B check_probes.py check ./new.json
```

## 日本語

両GPUでルーター6件と合算8件を個別に実行しました。全14件で終了コードは0、
標準エラーは空、標準出力は期待した1行と完全に一致しました。
[記録](probe-results.json)には実行ファイルのSHA-256も含まれます。
以前のログには合算の子プロセスの出力が残らず、採取の初回は別の処理を
検出して開始前に停止しました。

合算は1実行につき34件の数値照合と5経路でのK17拒否を確認しました。
第16専門家だけに重みを与えた場合、疎なヒット、出力領域前後の番兵も
検査しました。plainとalphaは同じ合算オブジェクトを使用し、重みの補正は
前段のルーターで行います。モデルの正答率や速度はこの試験から判断できません。
実モデルの比較には、基準版も同じ2種類のGPU向けにビルドし、
[18問の計画](../README.md#freeze-a-pilot)を3群で完走する必要があります。
