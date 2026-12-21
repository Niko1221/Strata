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
| `--kv fp32|fp16|q8|q4` | quantized KV cache (q5_0 exists only on the glimmer subtree) |
| `--tier-hot N` | host-resident cold FFN layers |
| `--dflash`, `--draft-tokens N|auto` | DFlash-2 speculative decoding (drafter proposals per round) |
| `STRATA_PREFILL_DENSE_I8_TC=0|1` | prefill math (SIMT dp4a vs tensor-core `dense_i8_tc`); `--prefill` is an alias of `--chunk N` |
| `--chunk N` | prefill chunk rows |
| `--max-context N` | context and KV size |

The community engine (`engine/src/glimmer`, `strata-glimmer`, opt-in with `STRATA_BUILD_GLIMMER=ON`) is
in the tree as a second implementation of the same family and a reference for kernels we have not ported.

## What ships in one binary

The earlier link collision is resolved: the glimmer subtree internals are namespaced (`strata::glimmer::`),
`strata` links both implementations, and `--glimmer` dispatches the subtree's CLI while the muse-glimmer
engine stays the default (see One binary, two engines in `docs/MUSE_GLIMMER.md`). `strata-glimmer` is a
thin main over the same library objects. On the IQ2_XS pack `--glimmer` and the default dispatch produced
the same eight greedy tokens.

## The plan

1. Port the remaining kernels (TC/FP8 prefill, q5_0 KV, the rest of the glimmer kernel stack) into the
   muse implementation as flags - Split-KV/GQA-16, q4 KV and vision are already ported.
2. Retire the duplicate implementation once parity holds; the default stays the muse-glimmer engine.
