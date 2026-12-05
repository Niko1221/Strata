# Spin8 in every engine: what is wired and what needs a real port (OpenCode)

- **Date**: 2026-12-05 JST
- **Request**: the user asked to port Spin8 to every engine, then "ink2mini にも", then chose
  "すべてのエンジンで".

## What Spin8 is in this fork

Spin8 is a fork-only KV representation. The dedicated Qwen3.8 engine
(`engine/q38/src/spin8/`, plus the `spin8_k8v4` path in `engine/q38/src/kv.cu`) rotates K and V
in 8-element blocks with an 8x8 block-diagonal orthogonal matrix from the pinned
`terminal/data/spin8/reference.profile`, then quantizes K to 8 bits and V to 4 bits. The query is
rotated the same way, so the attention dot products are unchanged. `app/host/server/spin8-backend.mjs`
is the host's capability boundary, and the host serving policy offers `spin8_k8v4` only for
`q38dense`.

## Engines

| Engine | Target | Spin8 status |
| --- | --- | --- |
| Main, `flash_next` | `strata` (shared target) | q38 subdirectory now enabled by `-DSTRATA_ENABLE_Q38=ON`; build running |
| `q4_lite` | the same `strata` target, other geometry | same option; build running |
| Inkling-2-Mini | separate `strata-inkling` executable | **no Spin8 integration**; 0 spin8 references in `engine/src/inkling2` |

## The Inkling port is a kernel task, not a build switch

Inkling's KV is its own implementation:
`engine/src/inkling2/cuda/ink_attn.cuh` holds four formats (FP16, FP8, K8V8, K8V4) with a
unified loader and a host-offload/elastic KV path (`ink_elastic_kv_ssd.cuh`), and
`ink_attn_tc.cuh` is the tensor-core attention. q38's Spin8 is four dedicated CUDA kernels
(`spin8_store_q_batch_kernel`, `spin8_attend_batch_kernel`, a split-K decode pair) plus the
rotation-matrix handling in `kv.cu`.

The smallest correct integration is to rotate K/V before Inkling's existing K8V4 quantisation and
rotate Q in its attention, reusing the q38 rotation matrix. Two routes:

1. **Kernel route**: add Spin8 variants of Inkling's store and attention kernels for its K8V4
   format, with the 8x8 rotation applied per 8 lanes of the 128-wide head. Highest fidelity,
   touches `ink_attn.cuh` and `ink_attn_tc.cuh`, needs numerical tests against the reference.
2. **Weight-folding route**: fold the orthogonal rotation into the K/V projection weights (and Q,
   and the inverse into the output projection) at load time, so Inkling's existing K8V4 kernels
   store rotated values with no kernel change. Fewer kernel changes, but it must be proven that
   every load path (FP16/FP8/K8V8/K8V4, host offload, elastic KV) sees the same folded weights.

Neither is a build option; both need the reference-profile matrix, a bit-exact comparison test,
and a quality check. Not done in this session: the 0.11.4 release is published and the port must
not silently change numerics.

## Verified so far

- Host Spin8 backend tests: `spin8-backend` + `spin8-backend-source` **10/10 pass**.
- `engine/q38` builds are the verification for the two `strata` geometries (results in the build
  logs `D:\Strata\builds\q38-0114-build.log` and `q38-q4lite-0114-build.log`).
