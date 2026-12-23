# Deprecated layout (`engine/dsv41`)

The canonical DeepSeek-V4.1-1214 engine tree is **`engine/src/dsv41`** (upstream cleanroom: HIP/Metal/SYCL, `ds4_direct_gguf`, Q10 CPU, multivendor).

Hakua-only guards (**mHC**, **Light-Cone v2.3**) now live in:

- `engine/include/strata/dsv41/ds4_hp_lightcone_mhc.cuh`
- hooks in `engine/src/dsv41/ds4_kernels.cu` and Windows defaults in `ds4_main.cpp`

Unified builds must use `add_subdirectory(src/dsv41 dsv41)` only. This folder is kept for history and tests; do not add a second CMake binary directory here.