# Strata dense decoder

This standalone library runs a single text sequence on a CPU or one NVIDIA
GPU. It implements the Qwen3 dense decoder with head-wise Q/K RMSNorm,
split-half RoPE, causal grouped-query attention, SwiGLU, and an optional
untied output head. It returns logits. The Python host handles GGUF metadata,
tokenization and sampling. The library has no external inference backend.

## Build and check

Use a 64-bit C++20 and C11 toolchain with CMake 3.24 or newer. For Windows,
run these commands in a Visual Studio x64 Developer PowerShell.

```powershell
cmake -S engine/dense -B build/dense -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/dense --parallel 5
ctest --test-dir build/dense --output-on-failure
```

For the CUDA build, use another output folder and a toolkit supporting your
card. This example targets the RTX 3080 and RTX 5060 Ti.

```powershell
cmake -S engine/dense -B build/dense-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real"
cmake --build build/dense-gpu --parallel 5
ctest --test-dir build/dense-gpu --output-on-failure
build/dense-gpu/dense_test.exe 0
```

The optional last command compares CPU and GPU logits on a small synthetic
model using CUDA device 0. Choose the intended device ordinal explicitly.
The two build folders are interchangeable examples for the Python host.

## Native interface

See [strata_dense.h](strata_dense.h) for the C ABI. A caller opens the model,
registers each named tensor exactly once, then calls `sd_ready`. The library
checks the tensor dimensions and byte ranges before reading any weights.
It accepts contiguous rows with the following little-endian layouts.

| GGUF ID | Type | Values per block | Bytes per block |
| ---: | --- | ---: | ---: |
| 0 | F32 | 1 | 4 |
| 1 | F16 | 1 | 2 |
| 8 | Q8_0 | 32 | 34 |
| 30 | BF16 | 1 | 2 |
| 142 | PQ2_0 | 128 | 34 |
| 143 | PTQ1_0 | 128 | 28 |

Layout IDs alone do not establish compatibility. The host must check the
model family, normalization and rotary parameters and reject transformed
bases such as signed Hadamard. The decoder does not implement GDN, MoE,
multi-device splitting, speculative decoding, or vocabulary extensions.
It does not support PQ2_0 variants with a different block size.

Each step consumes one token, stores FP32 K/V, and returns all vocabulary
logits. Keep calls sequential per handle. Reset before starting an independent
sequence. Destroy the handle after any execution failure. An explicit GPU
request fails when the selected device cannot load the model. The GPU needs
space for the packed weights, FP32 K/V, workspace and at least 128 MiB of
additional free memory. CUDA memory reporting can differ from OS accounting.
Model loading also uses a 4 MiB host transfer buffer. The tests exercise
the decoder and API contract. They do not measure language quality.
