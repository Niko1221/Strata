# Experimental gfx906 and heterogeneous Wave64/Wave32 builds on Windows (HIP 5.7)

This page documents two opt-in Windows source recipes using AMD's native HIP 5.7 SDK (no ZLUDA), without adding `gfx906` to the ready-made engine packages or `setup`'s supported-card list:

1. **Single-architecture wave64 (`STRATA_HIP_GFX906=ON`)**: builds the CUDA-shaped targets through the wave64 compat shim (`engine/include/strata/platform/hip_compat/`) for `gfx906` alone.
2. **Heterogeneous Wave64 + Wave32 COv4 (`STRATA_ENABLE_HIP=ON` with `gfx906;gfx1030`)**: builds a single fat binary containing both `gfx906` (wave64, e.g. Instinct MI50 / Radeon Pro VII) and `gfx1030` (wave32, e.g. RX 6800) code objects via [`tools/build_hetero_hip57.cmd`](../tools/build_hetero_hip57.cmd).

MI60 and Radeon VII share the `gfx906` ISA but have not been tested with these Windows recipes. See [AMD_HIP.md](AMD_HIP.md#gfx906-instinct-mi50--mi60-radeon-vii-wave64-built-from-source) for the Linux ROCm `gfx906` notes.

## Why Windows HIP 5.7 SDK

Newer Windows ROCm packages dropped `gfx906` rocBLAS/Tensile kernels. The Windows HIP 5.7 SDK still ships `rocblas` kernels for `gfx906` alongside RDNA2 (`gfx1030`), uses `hipblas` 1.1.0 (before `hipblasSetWorkspace` / `hipblasDatatype_t` v2), and runs Code Object V4 natively. Newer Clang 18+/24 toolchains default to Code Object V5 whose AMDHSA `hidden_dynamic_lds_size` kernarg metadata causes HIP 5.7 `amdhip64.dll` to crash when loading kernels that combine static and dynamic LDS; targeting `-mcode-object-version=4` matches HIP 5.7's ABI cleanly on both `gfx906` and `gfx1030`.

Because `hipblas` < 2.0 lacks the v2 compute-type and workspace APIs, the `STRATA_ENABLE_HIP` shim (`engine/include/strata/hip_compat/cublas_v2.h`) maps directly onto `rocblas` for `hipblasVersionMajor < 2`, and the `STRATA_HIP_GFX906` shim (`engine/include/strata/platform/hip_compat/cublas_v2.h`) uses the HIP 5.7 `hipblasDatatype_t` enums. On Windows HIP 5.7, `hipDeviceProp_t` also lacks a DXGI `.luid` field, so the shared-memory budget helpers fall back to physical-RAM limits cleanly.

## Private HIP 5.7 SDK copy repairs

Use an isolated copy of the HIP 5.7 SDK so system files stay untouched. Depending on the SDK archive layout, a private prefix may require these packaging repairs:

- Ensure the SDK's device bitcode resides at `<prefix>/amdgcn/bitcode` (some 5.7 archives place it under `5.7/amdgcn`).
- In `lib/cmake/hip-lang/hip-lang-targets.cmake`, replace any hard-coded build-machine `_IMPORT_PREFIX` with a relative lookup:
  `get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)`.
- In `include/hip/amd_detail/amd_hip_bf16.h`, if the legacy host compiler emits duplicate host symbols for `__float2bfloat16`, `__bfloat1622float2`, `__double2bfloat16`, `__float22bfloat162_rn`, `__high2float`, and `__low2float`, mark those six free functions `inline` after `__HOST_DEVICE__` in the private SDK copy.

The repository source itself modifies no vendor headers.

## Option 1: Heterogeneous Wave64 + Wave32 COv4 build (`gfx906;gfx1030`)

Use a newer LLVM/Clang toolchain (Clang 18+, such as ROCm 10.2's Clang) with `-mcode-object-version=4` while linking against the private Windows HIP 5.7 SDK headers, bitcode, and `rocblas`:

- `ROCM_CLANG_ROOT`: directory containing `lib\llvm\bin\clang++.exe` and `lib\llvm\amdgcn\bitcode`.
- `HIP57_SDK_ROOT`: directory containing the private Windows HIP 5.7 SDK (`include\`, `lib\cmake\`, `bin\`).

[`tools/build_hetero_hip57.cmd`](../tools/build_hetero_hip57.cmd) wraps the Ninja configure/build in a Visual Studio x64 environment (`hip57_clang_compat.hpp` supplies the trimmed `__ocml_*` declarations and `__AMDGCN_WAVEFRONT_SIZE` expected by HIP 5.7 headers under Clang 18+):

```cmd
set "ROCM_CLANG_ROOT=C:\rocm-clang"
set "HIP57_SDK_ROOT=C:\HIP57-private"
tools\build_hetero_hip57.cmd
```

Optional environment overrides supported by `tools\build_hetero_hip57.cmd`:
- `STRATA_HIP_ARCHS` (default `gfx906;gfx1030`)
- `STRATA_GEOMETRY` (default `q4_lite`)
- `BUILD_DIR` (default `build-hetero-hip57`)
- `CMAKE_TARGET` (default `strata`) and `BUILD_JOBS` (default `4`)

In this build, `intrinsics.hpp` handles `gfx906` wave64 (`__builtin_amdgcn_sdot4`, half-wavefront `__ballot_sync`/`__any_sync`/`__all_sync`, and DPP/swizzle shuffles with wave32 defaults preserved for RDNA2), while RDNA2-only DPP/permlane kernels guard against `__gfx906__` and verify `warpSize == 32` at runtime.

## Option 2: Single-arch wave64 build (`STRATA_HIP_GFX906=ON`)

Run in an x64 Visual Studio developer PowerShell with CMake, Ninja, and Git on `PATH`, adjusting `$sdk` and `$hostLlvm` to your private HIP 5.7 SDK and host Clang directories (`STRATA_PORTABLE=ON` assumes an AVX2 host CPU):

```powershell
$sdk = 'C:/HIP57-private'
$hostLlvm = 'C:/host-llvm'
$env:HIP_PLATFORM = 'amd'
$env:HIP_PATH = $sdk
$env:ROCM_PATH = $sdk
$env:HIP_DEVICE_LIB_PATH = "$sdk/amdgcn/bitcode"
$env:PATH = "$sdk/bin;" + $env:PATH

$deviceLibs = @(
  'hip.bc', 'ocml.bc', 'ockl.bc', 'oclc_daz_opt_off.bc',
  'oclc_unsafe_math_off.bc', 'oclc_finite_only_off.bc',
  'oclc_correctly_rounded_sqrt_on.bc', 'oclc_wavefrontsize64_on.bc',
  'oclc_isa_version_906.bc', 'oclc_abi_version_500.bc'
) | ForEach-Object { "--hip-device-lib=$_" }
$hipFlags = "--rocm-path=$sdk --rocm-device-lib-path=$sdk/amdgcn/bitcode " +
  ($deviceLibs -join ' ') + ' -mcode-object-version=5 -D__AMDGCN_WAVEFRONT_SIZE=64 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'

cmake -S engine -B build-906-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 `
  -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF `
  -DSTRATA_PORTABLE=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx906 `
  "-DCMAKE_C_COMPILER=$hostLlvm/bin/clang.exe" `
  "-DCMAKE_CXX_COMPILER=$hostLlvm/bin/clang++.exe" `
  "-DCMAKE_HIP_COMPILER=$sdk/bin/clang++.exe" `
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$sdk" `
  "-DCMAKE_HIP_COMPILER_ID_FLAGS=--rocm-path=$sdk --rocm-device-lib-path=$sdk/amdgcn/bitcode -mcode-object-version=5" `
  "-DCMAKE_PREFIX_PATH=$sdk" "-DCMAKE_HIP_FLAGS=$hipFlags"

cmake --build build-906-win --parallel 2 --target strata strata-device `
  hip_gfx906_mapped_alias hip_gfx906_gemm_f16_io_parity `
  iq_multi_parity mmvq_multi_parity sampler_parity
```

If using clang 17 as the HIP compiler on Windows, CMake automatically applies `-std=c++17` to `engine/src/core/remote_expert_opt.cu` so MSVC's C++20 constrained `condition_variable_any` friend compiles cleanly. Other translation units keep their configured standard. Supply an offline ggml checkout with `-DSTRATA_GGML_DIR=<path>` if needed.

## Runtime DLLs and checks

Stage the HIP 5.7 SDK runtime DLLs (`amdhip64.dll`, `hipblas.dll`, `rocblas.dll`, and the SDK's COMGR DLLs) alongside `rocblas/library` in a dedicated runtime folder, and keep it separate from newer ROCm 7/10 DLL directories:

```powershell
$runtime = 'C:/HIP57-runtime'
$env:PATH = "$runtime;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = "$runtime/rocblas/library"
$env:HIP_VISIBLE_DEVICES = '0' # confirm ordinal on your machine
./build-906-win/strata-device.exe --list-devices
ctest --test-dir build-906-win --output-on-failure -R `
  '^(hip_gfx906_.*|iq_multi_parity|mmvq_multi_parity|sampler_parity)$'
```

- `hip_gfx906_gemm_f16_io_parity` (and `hip_gemm_f16_io_parity` under `STRATA_ENABLE_HIP`) verifies FP16/BF16-weight GEMMs, padded output columns, `beta=1` FP32 accumulation, and repeated BF16/FP16 activation symbol toggles (`g_act_f16` uses external linkage on HIP `< 6` so Clang/PAL preserves `hipMemcpyToSymbol` symbols).
- `hip_gfx906_mapped_alias` is diagnostic: on Windows WDDM `hipHostGetDevicePointer` may return the host pointer itself (`DOES NOT HOLD` for a discrete device alias), while mapped kernel reads succeed. It returns exit code `77` when no HIP device is available.
- Under Windows HIP 5.7, `--draft dflash2` runs (both single-GPU and `--layer-split`, when `--pipeline-windows` is not set) automatically default `GPU_MAX_HW_QUEUES=16` when unset to prevent PAL hardware-queue multiplexing submit failures and dropped graph launches across the ~9–11 non-blocking streams on the drafter's Wave32 GPU (an explicit `GPU_MAX_HW_QUEUES` value overrides).
- On heterogeneous multi-architecture Windows HIP 5.7 runs (for example `gfx906` + `gfx1030`), secondary-architecture prefill GEMMs automatically bypass `rocBLAS` via a native FP32-accumulating tiled HIP kernel to avoid HIP 5.7 cross-architecture Tensile handle state corruption while keeping `gfx906` on `rocBLAS`.
- Layer-split mapped buffers (residual hand-offs, overlap flags, and `NativeEmbed`) resolve per-device device pointers under each GPU's active device context, cross-GPU `--draft dflash2` tap and head copies fall back to portable pinned host memory or a host bounce when PCIe peer access is unavailable on Windows WDDM, and HIP `< 6` mapped copy kernels (`copy_from_mapped`, `copy_rows_from_mapped`, `copy_from_mapped_multi`, `copy_or_zero_from_mapped`) preserve `volatile` accesses and `__threadfence_system()` so non-overlapped cross-GPU layer-split hand-offs stay coherent without P2P.

## Scope and limits

- This enables source builds on Windows HIP 5.7 (`STRATA_HIP_GFX906` and heterogeneous `STRATA_ENABLE_HIP` COv4); it does not alter CUDA or ROCm 7+/10+ wave32 defaults.
- On `STRATA_HIP_GFX906=ON`, wave32 GPUs are rejected at startup before launching kernels. Under heterogeneous `STRATA_ENABLE_HIP=ON`, wave32-only RDNA kernels (`rdna_gr`, `rdna_mmvq`, `megakernel_gdn`, `pre75_attn`) reject wave64 devices cleanly at runtime.
- `STRATA_HIP_GFX906=ON` single-arch Windows compatibility checks (`strata-device`, `hip_gfx906_mapped_alias`, `hip_gfx906_gemm_f16_io_parity`, `iq_multi_parity`, `mmvq_multi_parity`, `sampler_parity`) originally passed on an Instinct MI50 16 GiB against `fb58e0d` (2026-10-09); heterogeneous `gfx906;gfx1030` COv4 builds are validated with end-to-end inference on Windows HIP 5.7 (single `gfx906`, single `gfx1030`, and dual-GPU heterogeneous).
