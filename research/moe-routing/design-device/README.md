# Isolated CUDA router check

The [host patch and two CUDA patches](../design-host/README.md) test three
routing modes. Let `S8` and `S16` be the sums of the top eight and sixteen
softmax probabilities for one token. A selected expert has probability `p`.

| Mode | STRATA_Q4_K16 | STRATA_Q4_TOKEN_ALPHA | Selected | Weight |
| --- | --- | --- | ---: | --- |
| stock | OFF | OFF | 8 | p / S8 |
| plain | ON | OFF | 16 | p / S16 |
| alpha | ON | ON | 16 | p / S8 |

The proposed factor is `S16 / S8`. In exact arithmetic,
`(p / S16) × (S16 / S8) = p / S8`. The sum of the alpha weights lies
between 1 and 2. The generic CUDA selector sums rounded values in double
precision and keeps its original lower bound on the divisor.
Both K16 modes use the same selector. Stock can use a different kernel.

## Reproduce the synthetic check

Use a Windows x64 developer command prompt with MSVC and CUDA 13.5 on PATH.
Start at the Strata repository root. The [static check](../design-host/README.md)
needs the pinned commit in the local Git repository. The output directory
must be new. Stop if any command fails.

```bat
python -I -B research/moe-routing/design-host/validate.py . --prepare ../q4-router
cd ../q4-router
set "OPTS=-Iinclude -Isrc/engine/include -DSTRATA_Q4_OPT=1 -DSTRATA_VERIFY_MAX_T=8 -std=c++20 -DNDEBUG -O2 -Xcompiler=/EHsc,/utf-8,/MT,/O2 -gencode=arch=compute_120a,code=sm_120a --threads 1 --cudart=static"
nvcc %OPTS% -o stock.exe route_unit.cu
nvcc %OPTS% -DSTRATA_Q4_K16=1 -o plain.exe route_unit.cu
nvcc %OPTS% -DSTRATA_Q4_K16=1 -DSTRATA_Q4_TOKEN_ALPHA=1 -o alpha.exe route_unit.cu
```

The generated translation unit includes the patched CUDA router, the prefill
routing functions and [route_check.cpp](route_check.cpp). It uses the selected
Q4 Lite geometry and headers from the pinned tree. No model is required.
The following commands run on the first visible compatible GPU.

```bat
stock.exe stock
plain.exe plain
alpha.exe alpha
```

## Result and limits

All three modes printed `prefill, window and decode passed` on GPU 0,
an RTX 5060 Ti, with CUDA 13.5.37 binaries targeting SM 120a.
Five synthetic rows exercise ties, unequal scores, underflow and rank
changes across lanes. Each call checks ordered IDs, finite weights
against a CPU reference with absolute tolerance `2e-6`, and output
sentinels. Both K16 modes also require identical bytes across prefill,
five-row and single-row routing.

The check covers the router alone. It does not exercise expert computation,
the combine kernels, KV state or complete inference. No model-quality or
throughput comparison has been established.
