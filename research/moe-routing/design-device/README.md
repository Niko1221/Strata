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
must be new. Stop if any command fails. Pick the matching GPU UUID from
`nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to that UUID for the test
process. Use a separate directory per target.

```bat
python -I -B research/moe-routing/design-host/validate.py . --prepare ../q4-router
cd ../q4-router
set "TARGET=-gencode=arch=compute_86,code=sm_86 --threads 5"
rem For the RTX 5060 Ti use the following line instead of the one above.
rem set "TARGET=-gencode=arch=compute_120a,code=sm_120a --threads 1"
set "OPTS=-Iinclude -Isrc/engine/include -DSTRATA_Q4_OPT=1 -DSTRATA_VERIFY_MAX_T=8 -std=c++20 -DNDEBUG -O2 -Xcompiler=/EHsc,/utf-8,/MT,/O2 %TARGET% --cudart=static"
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

All three modes printed `prefill, window and decode passed` on both cards.
CUDA 13.5.37 built each probe. The first SM 86 build could not find
`cl.exe`. Starting the MSVC developer environment with a short process
PATH resolved this. The table records separate single-card runs.

| Device | Native target | Stock | Plain | Alpha |
| --- | --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | sm_86 | pass | pass | pass |
| GeForce RTX 5060 Ti 16 GB | sm_120a | pass | pass | pass |

`cuobjdump --list-elf` identified two device images of the requested
target in each of the six executables. [The run record](router-results.json)
includes their local SHA-256 values. Rebuilds can have different digests.

Five synthetic rows exercise ties, unequal scores, underflow and rank
changes across lanes. Each call checks ordered IDs, finite weights
against a CPU reference with absolute tolerance `2e-6`, and output
sentinels. Both K16 modes also require identical bytes across prefill,
five-row and single-row routing.

The router test covers selection and weights. The [combine replay](COMBINE.md)
checks the sum on synthetic inputs and captures both tests on both GPUs.
Expert computation, KV state, complete inference, model quality and
throughput remain outside these tests.
