# strata-split-sycl-2: the all-cards split engine on two Intel Arc Pro cards

The SYCL build of the split engine (`engine/src/split`, from [sFNX](https://github.com/johnfink8/sfnx), MIT, John Fink; `engine/third_party/sfnx/NOTICE.md`). It runs
Qwen3.8-Flash-Next with **every layer divided across both cards** (attention and recurrent heads, every expert's feed-forward width, the output head), two
sums across the cards a layer, on Level Zero GPUs (built and run on Arc Pro B70).

It is **experimental and off by default**: nothing in the root build, the Terminal, the app or the shipping Intel engine (`engine/sycl`) refers to this
directory, and every switch below that changes what the engine does is off unless set. The migration of the CUDA sources to SYCL and the prompt-ring
work are Intel's (pull request #7103, glorysdj); this directory is Strata's port of that work onto the current `engine/` tree. Strata has not run it on two cards: the
two-card checks are Intel's to run (see "What was checked, and what was not").

## Build

oneAPI DPC++ (icx / icpx 2026.x), CMake 3.20+, Ninja. The directory is a project of its own (no root target builds it):

```sh
# Linux (oneMKL is used for the dense prompt products)
cmake -S engine/src/split/sycl -B build-split-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build-split-sycl

# Windows (x64 Native Tools prompt, oneAPI environment set; the toolchain has no oneMKL, so the dense products use the engine's own XMX kernel
# engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp and a plain tiled kernel for the rest: STRATA_SPLIT_SYCL_NO_ONEMKL, on by default there)
cmake -S engine\src\split\sycl -B build-split-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx
cmake --build build-split-sycl
```

Targets: `strata-split-sycl-2` (the engine process) and the tests `split_sycl_qdot_test`, `split_sycl_launch_test`, `split_sycl_kernel_test`,
`split_sycl_ring_q8_test`. The kernels build in nine parts (about 3.5 minutes with six jobs on the B70 PC, 31 GB RAM). No ggml or
llama.cpp header is on any include path: the block layouts and codebooks come from `engine/include/strata/quant/strata-quant-common.h` and the quantized dot
products are written in `src/qdot.dp.hpp` from the format specification.

## Run with one card

The engine itself is built for exactly two cards (`FNX_NCARD=2`: the split of the heads and the feed-forward width is a compile-time rule, `src/card_split.hpp`).
With one card, run the tests, which need no model and use card 0 (and card 1 too when there are two):

```sh
build-split-sycl/split_sycl_qdot_test       # the 11 decode dots against the quant layer's references (float64 over the dequantized weights, and dot_ref)
build-split-sycl/split_sycl_launch_test     # the engine's own launchers (moe_gate_up_big, mmvq) for every format, row strides and lane splits
build-split-sycl/split_sycl_kernel_test     # router, Q8_0 dense, int8 attention MMA against CPU references
build-split-sycl/split_sycl_ring_q8_test    # the INT8 ring sum (FNX_PF_RING_Q8) against the f32 sum, and the cross-queue event handshake
```

## Run with two cards

Two identical Intel GPUs on one Level Zero platform (the engine checks this and says what is wrong), the model's GGUF (UD-IQ4_XS and the other
Flash-Next sets whose routed experts are Q8_0, Q5_1, Q4_K, Q5_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS or IQ2_S, or the Q2_0 set), and the MTP draft layer directory:

```sh
build-split-sycl/strata-split-sycl-2 --native /path/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-0000N.gguf --mtp /path/mtp --spec 3 --serve
```

`--serve` speaks the line protocol of the other split builds (`engine/src/split/tools/sfnx.cpp`, driven by `terminal/serve/server.py`); `--spec 0` runs without
the drafter (then `--mtp` is not needed); `--eos-ids`, `--max-context`, `--batch`, `--conversation-cache-mib` as in the CUDA build. DFlash2 and `--vision` are not available in
this build. Pin one card each with `ONEAPI_DEVICE_SELECTOR=level_zero:0,1` when the PC has other GPUs. Intel's checks (`validate_32k.py`, `profile_prefill.py`) drive this process the
way they drove the pull request's build.

## Switches (all off unless set; the engine reads them as environment variables)

| Switch | What it does |
|---|---|
| `FNX_PF_RING_Q8=1` | The prompt ring's partial sums travel as INT8 with one f16 scale a row (half the bytes). Costs accuracy: see the tolerance below. |
| `FNX_PF_RING_P3=1` | The ring's halves go from one card's device memory into the other's with a device-to-device copy (no host hop). At start the engine asks Level Zero (`zeDeviceCanAccessPeer`, through `strata/ze_abi.hpp`'s dynamic loader) whether the cards can reach each other and prints one line; it never refuses. |
| P5 (no switch) | With `FNX_PF_RING_Q8=1` and `FNX_PF_RING_P3=1` together the f32 -> INT8 quantization is fused into the pack kernel (one launch fewer a ring call). |
| `FNX_PF_EVENT_RING`, `FNX_PF_EVENT_TAIL`, `FNX_PF_PIPELINE`, `FNX_PF_PRE_ENQUEUE`, `FNX_PF_ATTN_P3`, `FNX_PF_ATTN_COPY_EVENTS`, `FNX_PF_HCSPLIT_TAIL`, `FNX_HC_STAGE_SPLIT`, `FNX_ROUTER_SPLIT`, `FNX_PROBE_*` | Intel's ring orchestration and probe switches (EventMailbox between the cards' queues, copy-queue pipelining); each is read with its default off. |
| `FNX_PF_HOST_TRACE=1`, `FNX_PF_WAIT_TRACE=1` | Per-phase host timings of a prompt pass (`hosttrace ...` lines on stderr). |

The CUDA build's `FNX_*` switches (`FNX_PF_ROWS`, `FNX_PF_PASS`, `FNX_PF_HCSPLIT`, `FNX_PFX_*`, ...) keep their meaning here. `FNX_*` names are the engine
process's own and are not in `terminal/data/settings-register.json` (which lists the `STRATA_*` names the main engine reads); this build adds no `STRATA_*` name.

INT8 ring tolerance (`split_sycl_ring_q8_test`, checked on every element): `|ring - exact| <= amax_sender (1/254 + 2^-10) + |exact| 2^-10`, where `amax_sender` is the
sender's row maximum: half a code step, the f16 rounding of the scale, the f16 rounding of the result. On Gaussian test rows the INT8 ring adds a relative RMS error of about 0.8 % to the sum
against 0.03 % for the f16 ring; whether that is acceptable for the model's answers is a question for a quality run on two cards, which Strata has not made.

## What was checked, and what was not

Strata (one Arc Pro B70 on Windows, icx 2026.2, no oneMKL):

- builds clean (the engine, the tools and the tests);
- the 11 decode dots and Strata's Q2_0 (through the loader's Q4_0 repack) agree with float64 over the dequantized weights and with `strata::quant::dot_ref` to 1e-8 .. 3e-8 of the
  sum of the absolute terms (`split_sycl_qdot_test`);
- the engine's own launchers (`moe_gate_up_big`, `mmvq`), the router, the Q8_0 dense product, the int8 attention MMA and the INT8 ring arithmetic pass on the one card
  (`split_sycl_launch_test`, `split_sycl_kernel_test`, `split_sycl_ring_q8_test`);
- the engine process starts, parses its arguments and reports a missing model.

Not checked, and why:

- **No model has run on this build, on any number of cards.** The engine is a two-card design (`FNX_NCARD >= 2`; the heads and the feed-forward width are split by a
  compile-time rule) that keeps its experts in the cards' memory and the host's page-locked memory and the embedding table (about 28 GB for Flash-Next) in RAM; it has no CPU experts and no
  one-card mode. The one-card low-VRAM / low-RAM path is the shipping engine's (`engine/sycl`), not this one.
- The GSQ-RCO IQ2_XS pack of Flash-Next holds IQ2_XXS (22 tensors, routed experts among them) and IQ1_M (6 tensors, routed experts) tensors, which the split engine reads on no backend yet (`split_sycl_gguf_types FILE`
  lists what a shard holds). Running that file needs those two formats added to the CUDA and the SYCL engine first.
- Nothing was run on two cards, and no token or logit comparison with the CUDA engine was made. The IQ3_XXS and IQ2_S dots scale the sub-block sums exactly; the CUDA / HIP engine's dots use
  the truncating integer form (the bit contract written at the top of ../src/iqdot_hip.cuh) there, so the two builds can differ in the last bits of those two formats.
- Linux: built clean (0 errors, 0 warnings) in an ubuntu:22.04 container with oneAPI DPC++ 2026.1.1 and oneMKL 2026.1, SPIR-V JIT, glibc ceiling GLIBC_2.34 on every binary; not run (no GPU in the container) and not built ahead-of-time (no ocloc in the image).
- Linux dense products: `pf_sgemm` (the f32 router / indexer / alpha-beta products) reaches oneMKL's sgemm through `gemm_f32_f32` (src/gemm_own.dp.hpp), the same call as in the pull request; only the PR's profiler note on that call is gone (the shipping `kprof.hpp` has no such function). The step has not been timed here: Intel's two-card speed run should look at it.

Not in this build: the Intel-specific "native" prompt kernels of the pull request (`FNX_PF_NATIVE*`), which depend on the shipping engine's prefill kernels and were not ported;
the shared-memory expert arena (`Store`); DFlash2; `--vision`.
