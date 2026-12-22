# One engine binary, flags for the paths

The engine ships as one `strata` binary. Model families dispatch on the GGUF architecture in
`engine/src/program/generate.cpp` before argument parsing, and each implementation lives in its own
directory under `engine/src/`. This page records how the Muse Glimmer work fits that shape and what the
next steps are.

## What ships today

`strata` links the Muse Glimmer implementation (`engine/src/museglimmer`, built when
`STRATA_BUILD_MUSE_GLIMMER=ON`) and dispatches on the `muse-glimmer` architecture. Inside that
implementation the performance paths are already flags and environment switches rather than separate
engines:

| switch | path |
|---|---|
| `--kv fp32|fp16|q8|q4` | quantized KV cache (q5_0 was only in the retired runtime) |
| `--tier-hot N` | host-resident cold FFN layers |
| `--dflash`, `--draft-tokens N|auto` | DFlash-2 speculative decoding (drafter proposals per round) |
| `STRATA_PREFILL_DENSE_I8_TC=0|1` | prefill math (SIMT dp4a vs tensor-core `dense_i8_tc`); `--prefill` is an alias of `--chunk N` |
| `--chunk N` | prefill chunk rows |
| `--max-context N` | context and KV size |

The separate community runtime was retired after the branch kept the enhanced Muse implementation and
ported selected hardening and tests. `strata --glimmer` is now an explicit selector for exactly the
same implementation as automatic routing. `strata-muse` remains a compatibility CLI over the same
library; `strata-muse-ref` is for exactness testing. See [Muse Glimmer](MUSE_GLIMMER.md) for build,
configuration migration, current limits, and comparing the candidate with its previous branch head.

The retired engine remains available in Git history for any future kernel port. q5 KV, CUDA dual-GPU
layer splitting, continuous batching, and elastic KV are not claimed as current Muse capabilities.
Backend builds and hardware parity must be checked on a machine with the matching toolkit and device.
