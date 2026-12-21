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
| `--kv q8|q5|q4` | quantized KV cache |
| `--tier-hot N` | host-resident cold FFN layers |
| `--dflash`, `--draft`, `--draft-tokens N` | DFlash speculative decoding |
| `--prefill simt|tc` | prefill math (SIMT dp4a vs tensor-core) |
| `--chunk N` | prefill chunk rows |
| `--max-context N` | context and KV size |

The community engine (`engine/src/glimmer`, `strata-glimmer`, opt-in with `STRATA_BUILD_GLIMMER=ON`) is
in the tree as a second implementation of the same family and a reference for kernels we have not ported.

## What blocks one binary carrying both implementations

The two implementations declare internal globals with common names (device pointers, scratch, tuning
state) at namespace scope. Linked into one translation set they collide at link time; they are safe today
only because each is a separate executable. Making both reachable from `strata` therefore needs the
globals namespaced or moved into the per-engine structs - mechanical, but it touches every kernel file
in the subtree, so it is a follow-up, not a side effect of the merge.

## The plan

1. Namespace the glimmer subtree internals (`strata::glimmer::`) behind its existing CMake target.
2. Dispatch the same family to either implementation with a flag (`--engine ref|tc` or the existing
   `--prefill` spelling), so comparisons run against one binary.
3. Port the remaining kernels (TC/FP8 prefill, Split-KV/GQA-16, q5_0/q4_0 KV, vision) into the muse
   implementation as flags, and retire the duplicate implementation once parity holds.
4. Vision lands as `--mmproj` on the same binary; see the vision section in `docs/MUSE_GLIMMER.md`.

Until step 3 completes, the two targets stay separate and the default stays `strata-muse`.
