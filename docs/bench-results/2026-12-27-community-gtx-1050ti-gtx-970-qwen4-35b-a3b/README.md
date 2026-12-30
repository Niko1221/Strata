# Community benchmark: Qwen4-35B-A3B on a 2013 desktop with a GTX 1050 Ti and a GTX 970 (sm_61 + sm_52)

Measured on 2026-12-27 by imil ([iMilnb](https://github.com/iMilnb)). This is a follow-up to **PR #7310** (@cobra91's peer expert
mode): the question I wanted answered is whether that work is of use on a box like this one - a 4 GB Pascal card as the primary with an
older Maxwell card added to increase the available VRAM. It does run on this pair without P2P, and the measured answer is yes for prompt
throughput, with one correction about *which* second-card mechanism to use. The three of them differ in what
crosses the slow link: peer mode (#7310) also computes there and is the best **prompt** lever (+29% prefill, -10% decode); a
storage-only tier moves no compute and is worth +6.6% decode; and on two 4 GB cards the largest win is a **layer split**, because it
trims the dense weights on both cards and so roughly triples what the pair can hold. Two prerequisites had to be cleared first, and
both are worth knowing before anyone else tries a Maxwell + Pascal pair:

1. **This engine does not compile for sm_52 today** - two CUDA API gaps, both fixed by this branch's one shared header
   plus an `#include` in six files ([the patch](#prerequisite-1-getting-a-binary-that-runs-on-sm_52)). Without it, the
   planner accepts the 970 happily and the run dies at the first kernel that reaches the card.
2. **The 970's slot matters more than its capacity**: it sits on the chipset's Gen2 x4 at a measured 1.51 GB/s, and there is no P2P
   between these two cards. What decides which mechanism wins is how much traffic is left crossing that link: the part that scales with
   it is expert *weight* movement, and the configurations that win are the ones the engine reports as almost all cache hits (94.7%
   warm, 0.7% of the routed experts read remotely). Peer mode pays differently: the primary waits for the peer's result rows through
   host memory once per layer window, which is the whole -10% in decode.

**[SETUP.md](SETUP.md)** in this folder is the step-by-step version of the configuration this box serves now, for anyone with the same
two cards starting from a fresh clone: the toolchain workarounds, the build flags and why each one is needed here, the three
model-preparation commands, the served configuration, the four opt-in switches and what they are worth, and the hard limits of the box.
Everything below this line is how those values were chosen, not a recipe.

Headline, the configuration in `run-config-2026-12-27.json` in this folder (a layer split; **43.0% of the 10,240 expert pairs resident
across two 4 GB cards**): **cold prefill 128.2 tok/s, decode 19.32 tok/s cold and 22.32 tok/s warm** on a 1415-token prompt, both cards at
99-100% device utilisation while decoding (2478 expert slots on the 1050 Ti and 1924 on the 970; 3875 MiB and 3713 MiB held). The same
box on the plain single-card configuration measured 142.5 / 15.60 / 17.63, the storage-only tier 176.4 / 18.06 / 20.02, and llama.cpp
(the previous best here) 137 / 13.7. If your workload is prompt-heavy rather than chat-shaped, take the peer row instead: **183.2
prefill** with the same setup.

A second pass, below, measured the two settings that table held fixed: the size of the chunk the prompt is cut into, and the layer split.
Both were set badly on this box. Those two measurements kept the build, the model and the prompts identical, changing only the flags: the
chunk is worth **+33% prefill and -25% time to first token**, the split **+17% prefill and +7-10% warm decode**.

A third pass changed the build: I checked out **PR #11408** (opt-in Pascal decode kernels, reported by its author on a Tesla P40; the
maintainer has since **closed it unmerged, 2026-12-29**, on Strata's cleanroom/MIT policy - the licensing is the author's, not a complaint
about these cards) and
measured it on this pair. Its four switches that engage on these cards are worth **+8-20% decode with prefill unchanged** - the biggest
single win in this whole report - and the per-switch attribution says one of them (`STRATA_KQ_DENSE_SM60`) carries most of it while the
other three only pay when combined with it. It also has one defect on this hardware: `gr_parity`'s Q8_0 `q8_inject` case, which the
`main` build passes on the 970 at `5.630e-03`, fails there on the PR build at `5.116e+15` ([details](#the-prs-own-parity-tests-on-this-pair--and-one-thing-it-breaks-on-the-970)).
The box now serves `run-config.json`, which is the PR build with those four switches on and the two flags above; the `main`-build served
configuration it replaces is kept as `run-config-2026-12-28a.json`.

## Hardware and software

- GPU 0 (primary): NVIDIA GeForce GTX 1050 Ti, 4096 MiB, GP107, sm_61, Gen2 x16 in the CPU's slot. The engine's own probe agrees with
  what I measured separately with a copy loop: `PCIe probe: 6.7 GB/s host->device ... -> pcie_frac 0.18 (default 0.55)`; my
  `cudaMemcpy` benchmark says 6.71 GB/s.
- GPU 1 (second card): NVIDIA GeForce GTX 970, 4096 MiB nominal, GM204, sm_52, **Gen2 x4** through the chipset (the board's only free
  x4 slot) - the engine probes it as `CUDA1 PCIe probe: 1.5 GB/s -> pcie_frac 0.04`, my own benchmark 1.51 GB/s. The card's memory is
  the usual GM204 split (3.5 GiB fast + 0.5 GiB slow region); the tiers stay well inside it.
- **No P2P between them** (different architectures on a Sandy Bridge root complex), so every byte crosses host memory. Both mechanisms
  handle that: `core/peer_experts.cpp:208-227` stages through host-pinned `cudaHostAllocPortable` rows, and
  [MULTI_GPU.md](../../MULTI_GPU.md) describes this exact topology (no NVLink needed, x4 slots fine, the engine probes each link).
- CPU: Intel Core i5-2310, 4 cores / 4 threads, Sandy Bridge, **AVX1 only** (no AVX2), 15.6 GiB DDR3-1333 (measured 16.5 GB/s). The
  engine plans `CpuMoeMissPool: active (pool_frac=9.6%, link=6.7 GB/s, workers=4, pcie_frac=0.30, calib=on)`, i.e. the slow-link CPU
  tier; the host thread runs on CPU 0 and the pool workers on 1-3.
- OS: Ubuntu 26.04.1 LTS (kernel 7.0.0-56), glibc 2.43. Driver 580.196.07 (the last branch for Kepler/Pascal/Maxwell), CUDA toolkit 12.9.
  **Prerequisite**: CUDA 12.9's headers declare `cospi`, `sinpi` and `rsqrt` in `cuda/std/math` where glibc 2.43 now declares them in
  `<cmath>`, so six declarations collide and nothing compiles until those lines are patched; and the host compiler must be pinned
  (`-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13`), the default g++ is too new for CUDA 12.9.
- Strata: `main` at `464a7bd` (terminal 0.2.44) + this branch's six `#include` lines and one new header, engine reports `session is up (engine 0.1.96)`.
- Build (this is what produced the binaries below; the whole build is ~45 min on this CPU, a fat build because both arches are compiled):

  ```
  cmake -S engine -B build-q4-fat -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="52;61" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ISA_FLOOR=avx \
        -DSTRATA_EXPERIMENTAL_SM60=ON \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
  cmake --build build-q4-fat -j3          # the default generator (Unix Makefiles); -j3 keeps 15.6 GiB of RAM
  ```

  The binary carries 62 sm_52 and 62 sm_61 cubins (`cuobjdump --list-elf strata`), 264,888,912 bytes.
- Server: `terminal/serve/server.py --engine strata --config run-config-2026-12-27.json --host 0.0.0.0 --port 8001`, Python 3.13 with
  `terminal/requirements.txt` plus `python3-tqdm python3-pil python3-psutil python3-zstandard`.
- Everything else on the box was idle during the runs; the model files and the n-gram table are on a SATA SSD, and Linux keeps about
  9.4 GiB of the expert arena pinned in RAM (`expert arena: cudaHostRegister PORTABLE ok`, `loaded 9.39 GiB at 0.49 GiB/s`).

## Prerequisite 1: getting a binary that runs on sm_52

[OLDER_GPUS.md](../../OLDER_GPUS.md) lists Maxwell as supported, and the runtime does not disagree: the only CUDA architecture check on
this path is `gpu_arch_problem()` in `engine/src/core/device.cu:224-245`, which has a HIP branch and **no CUDA branch**, and the
`compute capability >= 6.0` floor at `core/device.cu:308-322` is reachable only from `strata-device`, not from the planner. So a card
the binary has no code for is accepted, planned, warmed ("`warmed the BF16 and FP16 GEMM libraries on GPU 1 in 6 ms`" - a no-op), and
then dies at its first real kernel: `fused_gr_read: invalid resource handle`. The build is the thing that has to be fixed.

CUDA 12.9 for `__CUDA_ARCH__ < 530` has exactly two gaps that matter here, and both are smaller than they first look. They are
fixed once, in one header, `engine/src/kernels/cuda/cuda_sm52_gaps.hpp`; six files include it.

- **`__hfma2` is not declared** (`cuda_fp16.hpp:2601`, guarded `__CUDA_ARCH__ >= 530`). `__hadd2`, `__hsub2` and
  `__hmul2` **are** declared for sm_52 (`cuda_fp16.hpp:2498-2556`, with scalar fallbacks), so the shim defines only the FMA:
  writing all five yourself produces 21 "ambiguous overload" errors from ADL against the real headers. `__hfma2_sat` is left
  undefined on purpose - nothing in the tree calls it, and a definition that does not saturate would be a quiet trap. The header
  computes it through `__half22float2` / `__floats2half2_rn` / `__fmaf_rn`, which is what CUDA's own pre-sm_53 fallbacks of the
  other half ops do. The files that reach it unguarded: `kernels/cuda/qsa_attn_sm60.cuh` (compiled for older arches by
  `STRATA_EXPERIMENTAL_SM60`), then `inkling2/cuda/ink_moe_cuda.cuh` (1906), `ink_5060ti_fp8.cuh` (864, 927, 1049, 1144, 1261),
  `ink_rtx5090_kernels.cuh` (100, 3663) and `ink_rtx5090_fp8.cuh` (636, 740, 975, 1052, 1174). `q4s_expert.cu`'s uses (1068-1071)
  are inside `__CUDA_ARCH__ >= 750/800` guards and need nothing.
- **`atomicAdd(double*, double)` needs compute capability 6.0** and CUDA declares the overload only there. Two sites in this tree:
  the rho-norm reduction in `engine/src/kernels/cuda/vhead_bitplane.cu` (`atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq)`,
  line 493 with this branch's `#include` and 492 without it; its Tensor-Core body is sm_80-guarded, this prelude is not) and
  `ink_moe_cuda.cuh` (`atomicAdd(acc + d, (double)row[d])`, line 4340 with the `#include` and 4339 without it). The header does it with
  a compare-and-swap loop on the 8 bytes for `__CUDA_ARCH__ < 600`.

Building only the `strata` target hits just the first two files, and that is why an earlier pass over this build saw two gaps and
not six: the engine binary contains no Inkling kernels (`nm -C build-q4-fat/strata | grep -ci "ink_moe|ink_rtx5090|ink_dspark"` is
zero, and `libstrata_inkling_cuda.a` is a separate target). With the six includes, `cmake --build build-q4-fat -j3` builds **every**
target of `52;61` (the log the first attempt failed in is in `engine-logs/` as `rebuild-nosat.log.gz`). `ink_dspark.cuh:378` reports the
same `__hfma2` error and needs no include of its own: it includes `ink_runner.cuh`, which pulls in two of the four.

Nothing about an existing build changes. `cuobjdump --dump-sass` on a probe that uses all five intrinsics shows **zero**
`HFMA2/HMUL2/HADD2` in the sm_52 output - GM204 does half arithmetic through the fp32 pipe (`F2F` + `FFMA`, and its double atomic lowers
to `ATOM.E.CAS.64` where sm_61 gets `RED.E.ADD.F64`) - while the same probe compiled for sm_61 emits its four native half2 instructions
(one `HFMA2`, one `HMUL2`, two `HADD2`). Measured rather than assumed: the fat binary on a single 1050 Ti does **15.60 / 17.63** tok/s cold/warm
decode where the sm_61-only binary on the same prompt does **15.81 / 17.71** - inside the run-to-run spread, so the patch costs Pascal
nothing.

Worth proposing separately (not done in this branch): a CUDA branch in `gpu_arch_problem()`. The failure mode above costs a full model
load (about 30 s here) and then an unusable error string, and `--peer-device` and `--expert-cache-device1` have no architecture gate at
all (`program/generate.cpp:3844`).

## Model and configuration

- Source: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ2_S, downloaded
  2026-12-22. **Not byte-identical to the R9700 report's copy**: my
  `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13,386,391,840 B) hashes to
  `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11`, where that report publishes
  `69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3` for the same file name, and the trunk I derived hashes to
  `5f2a96d422cd700d275ff80fdd5eda53ee3c9c8af877e2fecd5d06b26443cc2e` against their `18d29acef92776d759af927247277e3a4577786ab4f26518aca6cb1d243270d5`.
  Same repository, same quant, a different revision - so treat my absolute numbers as a different build of the same quantized model,
  not as a second measurement of theirs. Only shard `00001` was needed: the trunk derived from it is a complete 40-layer model, which
  the engine confirms (`experts=10240`).
- Prepared with the tools in this repo, exactly as that report does: `terminal/tools/qwen4_split_gguf.py` (the `trunk40` shard: 40
  transformer layers, the files' own `blk.40` MTP block left out of the served path and packed separately),
  `terminal/tools/iq_pack.py` (`pack-IQ2_S`: `dense.bin`, `index.txt`, `native_experts.txt`, `compat-bf16.json`, tokenizer),
  `terminal/tools/make_profile.py` (`expert-profile-40x256.bin`, 81,944 bytes), and the n-gram PLE table
  `Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB). Files used as served:

  | File | Bytes | sha256 |
  | --- | ---: | --- |
  | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-trunk40.gguf` | 12,899,605,824 | `5f2a96d422cd700d275ff80fdd5eda53ee3c9c8af877e2fecd5d06b26443cc2e` |
  | `Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
  | `expert-profile-40x256.bin` | 81,944 | `0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628` |

  (`make_profile.py` is deterministic on a given trunk; the 256x40 uniform profile is what the two-card tiers are planned from, so
  publishing its hash costs nothing and makes the residency numbers checkable.)

- **Prerequisite**: a native (IQ) pack cannot be served without its three companions - the engine exits with a usage line unless it gets
  `--native SHARD1`, `--prefill CHUNK` and `--spec T` with `T >= 2` (`program/generate.cpp:6996-7002`). Peer mode and the remote tiers
  need `--expert-profile` plus `--expert-cache`. `--expert-cache auto` sizes the primary tier **after** the second card's tier is
  placed, which is what makes the two-card configuration below fit at all.
- Configuration served on 2026-12-27 (`run-config-2026-12-27.json`), the best decode measured in that pass. The two-card part is
  written with the front end's own keys -
  `"gpu": [0, 1]` and `"layer_split": "20"` - rather than as engine arguments: that is what makes the front end pass `--layer-split`
  itself and set the device order (`terminal/serve/server.py:4851-4852`, `:5232-5234`), and it is also what makes the Monitor sample
  both cards, because `svc.gpu_indices = gpu_list(cfg)` covers a layer split (`terminal/serve/server.py:12550`, issue #112). The engine
  argv is then:

  ```
  --arch qwen4exp_q4_lite
  --pack pack-IQ2_S --native …-trunk40.gguf --native-dense-gguf …-trunk40.gguf
  --ple-gguf Qwen4-35B-A3B-ngram-Q8_0.gguf --ple-io direct
  --expert-profile expert-profile-40x256.bin
  --expert-cache auto --kv q4_0 --vram-reserve-mib 64 --prefill 512 --spec 2 --layer-split 20
  env: STRATA_NO_ARENA_THP=1 (CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0,1 come from "gpu")
  ```

  What the engine plans for it, from its own `INFO` line: `context=4096 kv=q4_0 expert_slots=4402 experts=10240
  expert_cache_mib=4079 expert_slots_primary=2478 expert_cache_primary_mib=2111 vram_free_mib=271 arena_mib=9612 pool_workers=3
  pcie_frac=0.30 prefill_cap=512 engine=0.1.96`, plus `layer split: CUDA1 runs layers 20-39, expert cache 1924 slots (1.92 GiB), 1924
  of its 5120 profiled pairs`. So 43.0% of the 10,240 pairs are resident. Two behaviours make that fit on 4 GB cards, and both are
  printed: `layer split: CUDA0 loads the dense weights of layers 0-19 only`, and the trim for the later card - `short of GPU memory:
  CUDA1 has 3.79 GiB free and a layer split card needs about 4.64 GiB beside a full copy of the dense weights (1.01 GiB): each later
  card loads only the dense weights of its own layers (STRATA_STAGE_TRIM=0 keeps the copy)`.

## Method

Each arm is a fresh engine process, driven directly through `strata --serve` (a small driver of mine, no HTTP in the loop), on one
prompt shape: **1415 tokens filled with the model's own prose, 64 new tokens, temperature 0**, one cold rep and one warm rep of the
same prompt. Cold rep = the first request after the process starts (the prompt cache is empty, `chunk=512 experts_streamed=17732`);
warm rep = the same prompt again, where the engine replays its prompt cache (`chunk=0 experts_streamed=0`) and the "prompt tok/s" of
that rep is a cache-replay number, not a prefill number, so it is not in the table below. Prefill and decode tok/s are the engine's own
`prompt N tokens … in X ms (N tok/s), M generated in Y ms (M tok/s)` line.

This is **not** the [BENCHMARK_PROTOCOL.md](../../BENCHMARK_PROTOCOL.md) ladder and not the protocol runner: one prompt length, one cold
and one warm rep per arm, no medians over repetitions. The arms are directly comparable to each other (same prompt, same box, same
session, alternating session), and the served configuration was additionally checked through the HTTP front end (see
[the served path](#the-served-path-through-serve-server-py)).

## Results

All arms are the fat binary (`build-q4-fat/strata`), 1050 Ti = GPU 0, 970 = GPU 1. Full numbers in `measurements.json`.

| arm | cold prefill tok/s | decode tok/s (cold / warm) | what changed |
| --- | ---: | ---: | --- |
| sm_61-only binary, single card | 143.2 | 15.81 / 17.71 | reference for the patch: no regression from the fat binary |
| fat binary, single card | 142.5 | 15.60 / 17.63 | the sm_52 patch set costs Pascal nothing |
| `--kv q4_0 --vram-reserve-mib 64` | **173.0 (+21%)** | 16.29 / 19.04 (+8%) | KV q4_0 frees ~0.4 GiB, `expert cache auto` grows 984 -> 1171 slots |
| `--expert-cache 984 --expert-cache-device1 1500` | 143.3 | 16.63 / 18.49 (**+6.6% decode**) | the 970 as a storage-only expert tier; prefill untouched |
| two-card storage tier: `--kv q4_0 --vram-reserve-mib 64 --gpu 0,1 --expert-cache auto --expert-cache-device1 1500` | **173.6** | **17.29 / 19.78** | both, with the auto tier sized after the second card's (1171 + 1500 slots) |
| `--peer-device 1 --peer-reserve-mib 300` (#7310) | **183.2 (+29%)** | 14.18 / 14.84 (**-10%**) | 671 slots on the primary + 3755 on the 970 = 4426 pairs resident |
| peer + `STRATA_PEER_DIRECT_SIGNAL=1` | 181.1 | 14.50 / 14.97 | direct signalling: no measurable effect on this pair |
| peer + `--expert-cache 984` | 183.7 | 12.65 / 14.91 | worse, not better: `auto` had given the primary 671 slots, and asking for 984 by hand got 737 (the peer's tier is carved out of the same card); 45% of the routed experts end up read remotely, hit rate 20.7% |
| peer + `--expert-cache 984 --peer-slots 1500` | 182.1 | 13.66 / 14.71 | capping the peer tier helps a little (26-35% hit), nowhere near the primary's own cache |
| **`--gpu 0,1 --layer-split 20`** (the 970 runs layers 20-39) | 146.3 | **17.00 / 22.11 (+25% warm)** | 1951 slots on the 1050 Ti + 1491 on the 970 = 3441 (33.6%); the best decode on this box |
| `--mtp …` + `STRATA_MTP_KEEP=1` | 173.4 | 14.58 / 20.07 | the drafter works (55% accepted) and does not fit |

### Reproduced in a second session, and how the served configuration was chosen

The same four arms re-run later the same day in a fresh session (`/tmp/q4-recheck2.out`), with the q4_0-KV variant of the layer split
added; this is also the only place where the residency and the engine's own hit-rate accounting are tabulated, because that is what
explains the decode numbers.

| arm | expert slots (of 10,240) | cold prefill | decode cold / warm | expert-cache hit rate cold / warm |
| --- | ---: | ---: | ---: | ---: |
| single card, `--expert-cache auto` | 654 (6.4%) | 144.7 | 15.83 / 17.64 | - |
| `--gpu 0,1 --layer-split 20` | 3442 = 1951 + 1491 (33.6%) | 154.6 | 18.24 / 22.13 | 79.7% / 92.1% |
| two-card storage tier (`--kv q4_0 --vram-reserve-mib 64 --gpu 0,1 --expert-cache auto --expert-cache-device1 1500`) | 2652 = 1152 + 1500 (25.9%) | **176.4** | 18.06 / 20.02 | 66.3% / 81.6% |
| **served: `--gpu 0,1 --layer-split 20 --kv q4_0 --vram-reserve-mib 64`** | **4402 = 2478 + 1924 (43.0%)** | 128.2 | **19.32 / 22.32** | 84.9% / 94.7% |

Warm decode reproduced to 0.1% (22.11 vs 22.13) and 1.2% (19.78 vs 20.02). Cold decode moves with prefill, because the cold path pays
the prompt path too. The layer split wins decode by 2.3 tok/s and loses 27% of cold prefill (128.2 vs 176.4, i.e. 11.0 s vs 8.0 s
TTFT on 1415 tokens); on this box I would rather have the decode, and `run-config-2026-12-27.json` is the layer split. If your prompts are long
and the replies short, serve the storage-tier row instead - it is one flag set apart.

### Reading the table

- **The two levers that made the served configuration are orthogonal to the second card.** `--kv q4_0` with a 64 MiB reserve is a
  single-box gain (+21% prefill, +8% warm decode) purely because the freed VRAM becomes ~190 more expert slots; the arithmetic is
  printed by the engine (`expert cache auto: X GiB free, R MiB reserved (+D MiB for the draft head, +256 MiB for what is allocated
  after the cache) -> N slots`, ~0.95 MB per slot). Combined with the split it is worth +4.7 more decode tok/s than the split alone
  (22.32 vs 22.13) because it buys 956 more slots on the primary.
- **Peer mode does exactly what #7310 designs for, and it is still the wrong default for chat here.** It computes the experts it holds
  with the same kernels, into mapped host rows, with no P2P at all - that is where 9.9 s of time-to-first-token becomes 7.7 s and
  142 tok/s becomes 183. In decode the primary waits for the peer's rows through a host round-trip instead of reading its own VRAM:
  the engine's own per-layer accounting goes from 21.6 ms to 30.9 ms of host time per window, which is the whole -10%. Capping the
  peer with `--peer-slots 1500` recovers about a third of a percent, not the -10%. For prompt-heavy use (long documents, RAG) it is
  the better choice; for this workload the other two win.
- **`--layer-split` is the decode winner on this pair, and my first measurement of it was wrong**: the 64.8 / 11.62 / 13.23 row I had
  in my notes came from a run whose second card had no sm_52 code in the binary (the `invalid resource handle` failure below), and with
  a working binary the split is +25% warm decode and nearly 7x the resident experts. What matters is not the 970's FLOPs but the
  **dense-weight trim**: with the split, the 1050 Ti loads the dense weights of layers 0-19 only and the 970 only its own, so the
  primary's expert cache goes from 1152 slots to 2478 and the pair holds 4402 of 10240 pairs. The traffic then stays local - 94.7%
  hit rate warm, 155 of 20,800 routed experts read remotely - which is why a 1.51 GB/s link does not bite. For comparison, splitting
  both stages onto the one card (`--layer-split 20 --split-device 0`) really is a loss, 13.74 tok/s: the hand-off costs about 15%, and
  it only pays when the second card brings VRAM. What the split does cost, honestly: cold prefill 128.2 tok/s against the storage
  tier's 176.4 (-27%) and against one card's 144.7 (-11%), TTFT 11.04 s against 9.78 s, `adaptive overlap: off: not on
  a layer split`, no conversation cache (`conversation cache off: not enough free RAM to park conversations`), and the 970 ends at
  369 MiB free, for which the engine suggests `--vram-reserve-later-mib 463` if a request ever stalls.
- **MTP does not fit on a 4 GB card.** The files' own draft layer packs and works (acceptance 55%, warm decode 20.07, +14%), and the
  planner drops it by default: `short of GPU memory: 1.76 GiB is free, and the draft layer (0.48 GiB), the head (0.33 GiB) and a
  working cache need about 2.54 GiB: this start runs without the draft layer` (`program/generate.cpp:10771-10801`). Forcing it with
  `STRATA_MTP_KEEP=1` fits only by shrinking the expert cache to 467 slots: warm decode goes up, cold decode falls to 14.58. Pushing
  harder stops outright: `--expert-cache 664` with the drafter dies at `strata serve: verify: the device arena (70 MiB) does not fit`,
  `--expert-cache 200` dies in prefill at `int8 experts: no memory for the activations` (15 MiB free, the smallest super-chunk needs
  229 MiB). Net: negative on the cold path, and `--kv q4_0` reaches nearly the same warm number without costing cache.
- **The same `device arena does not fit` guard bounds the two-card tiers**: `--expert-cache 1169 --expert-cache-device1 1500` fails,
  `1050 + 1500` fails, `900 + 1500` runs. Hand-counted slot counts that fill the card stop there; `--expert-cache auto` does not,
  because it sizes after the second card's tier is placed - which is why the served configuration uses `auto`.

### What "the second card is doing" looks like at runtime

The two mechanisms look completely different on a utilisation panel, and this confused me for a moment.

**Storage-only tier** (`--expert-cache-device1`): during a request the 1050 Ti is at 99-100% utilisation and the 970 at **4-10%**,
which is its copy engine; any SM-utilisation panel (`btop`, `nvidia-smi dmon`) shows almost nothing. Both cards do hold their
allocation (3959 MiB and 1627 MiB for one process), and the contribution is in the engine's log, where it is unambiguous:

```
strata serve: decode expert cache hit rate: 72.5% (19506 hits / 26893 lookups); 10547 more read by the GPU over PCIe or from
  another GPU (28.2% of all 37440 routed)
strata serve: CUDA1: 4257 expert entries, 2072 active layer launches, 33.3 MiB returned (182.1 MiB with full rows) in this request;
  host 95 ms staging+launching, 32 ms waiting for it in this request
```

The tier's benefit is the residency (72.5% hit rate instead of 65%), not FLOPs. Under `--peer-device 1` the 970 computes as well,
which is why it looks busy and is slower for decode.

**Layer split** (`--layer-split 20`): both cards are plainly busy, sampled per card with `nvidia-smi --query-gpu` during a request:
`0, 99 %, 3875 MiB` / `1, 100 %, 3713 MiB`, i.e. 7.6 GB of the two 4 GB cards held, and the hit-rate line shows the pair's cache
rather than the PCIe path:

```
strata serve: decode expert cache hit rate: 94.7% (19558 hits / 20645 lookups); 155 more read by the GPU over PCIe or from another
  GPU (0.7% of all 20800 routed)
```

One UI note for anyone reproducing this: the web Monitor samples the second card when the run config **names its cards** (`"gpu":
[0, 1]`, which `svc.gpu_indices` turns into both cards, `terminal/serve/server.py:12550`), or - if the config names none and the
card only appears through engine arguments - when the config's environment makes the ordinal-to-card mapping unambiguous, i.e. both
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and an explicit `CUDA_VISIBLE_DEVICES` (`terminal/serve/server_parts/engines.py:497` `helper_gpus`,
which understands `--expert-cache-device1..3` and `--peer-device`). Otherwise it quietly watches the primary card alone; with the
mapping available it logs `[strata] Monitor: watching GPU 0 (main), GPU 1 (helper cache)` and `/metrics` gains a second `hardware.gpus`
row with the per-card PCIe generation and width.

### The served path through `serve/server.py`

The configuration above is what this box served on :8001 on 2026-12-27; it changed the next day (see [the second pass](#second-pass-2026-12-28-the-prompt-chunk-and-the-layer-split)). Through the HTTP front end: `31*8` answers `248`; a 3451-token prompt
from an empty prompt cache took 28.6 s for 64 tokens (~128 tok/s prefill, matching the direct measurement) and the same turn again
returned `cached_tokens: 3447` with **20.6 tok/s decode** and `decode expert cache hit rate: 91.0% (27958 hits / 30734 lookups); 626
more read by the GPU over PCIe or from another GPU (2.0% of all 31360 routed)`; `nvidia-smi` during that request showed both cards at
99-100%. That run's own engine log is published as `engine-logs/serve-split-4402.log.gz`: it shows `layer split across 2 GPUs:
CUDA0, then CUDA1 (split 20)`, `4402 of 10240 slots`, and the same counters rising from `84.2% (4805 hits / 5708 lookups)` on a cold
session to `90.4% (63662 hits / 70421 lookups)`, with only `0.9%` and `1.8%` of the routed experts coming over PCIe. It ran on the
binary that built every target of `52;61`. READY in about 15-30 s from a warm page cache. The front end adds `--layer-split 20` and
the device order (see above) and
strips a stale `--vram-reserve` to `--vram-reserve-mib`; it otherwise passes the arguments through unchanged. It prints
`[strata] Drafting: MTP` for this architecture without passing `--mtp`, which is correct - there is no draft dir in the arguments - but
worth knowing, since MTP does not fit here (below).

## Second pass (2026-12-28): the prompt chunk and the layer split

I came back to the served configuration to vary two things the table above held fixed: the size of the chunk the prompt is cut into
(`--prefill`) and the layer split itself. Both were set badly on this box, and each is worth double digits. What the box serves now is
two flags different from the configuration above: `--prefill 1024 --layer-split 24`.

### Method, and why these numbers are not comparable to the table above

Different prompt shape, different repetition count, different statistics. Three prompts - **27 tokens, 55 tokens, and a 2916-token
prompt** (the same fill-the-context-with-the-model's-own-prose shape, longer), each repeated three times per engine start, and **two
independent engine starts per arm**, arms alternating between starts. Repetition 0 of a start is the cold one (empty prompt cache); the
figures called *warm* are the median of the two later repetitions of that same start - the prompt-cache replays - and prefill is the
median of those two warm 2916-token repetitions. A table cell with two numbers is one per engine start; a single number is the median of
that arm's two starts. Every repetition of every start is published in `measurements.json` under the groups named `2p-…`, so each cell can
be recomputed. Same binary as above (`build-q4-fat/strata`: main `464a7bde8` plus the sm_52 header fix from #12033), same box, same model
files.

Prefill is read only from the 2916-token prompt. For the 27- and 55-token prompts the engine's `prompt N tok/s` line is first-token
latency divided through a tiny prompt: 27-37 tok/s, and it tracks how fast the arm answers, not how fast it prefills. It is not a
prefill number and it is not tabulated as one.

**Noise floor.** The configuration I serve now was measured again as the control of three separate batches, **six engine starts in all**:
long-prompt prefill spans 219.7-221.3 tok/s (0.73 %), warm short-prompt decode 20.95-21.12 (0.81 %), warm arithmetic 22.27-22.45
(0.81 %), warm long-prompt decode 18.49-18.70 (1.14 %), cold time to first token 13.18-13.27 s (0.68 %). During a run the cards peak at
49-58 °C and `swap` stays under 130 MB, so nothing there is throttling or paging. The bar I used: **+3 % warm decode or +2 % prefill,
reproduced in every start**. Anything smaller than that I call a null, and two starts is the minimum I report a configuration on; the two
changes I did accept are +33 % and +17 % prefill and +6.6 % / +10 % decode, which is a different order of magnitude than the spread
above.

### The chunk the prompt is cut into: `--prefill 512` was 33 % off

The engine's own chunk header states a threshold
([`engine/include/strata/core/nv_chunk.hpp`](../../../engine/include/strata/core/nv_chunk.hpp)): *"every chunk of 1,024 tokens or more
streams all the experts the card does not hold"* - and a run prints its value (`prefill_cap=…, stream_all_min=1024`). `--prefill 512`, which is what the low-VRAM
rules advise for a card this small, sits **below that threshold**, so on this box the served configuration never took the batched
expert-streaming path at all. Same configuration, only the chunk changed, two engine starts each:

| chunk (`--layer-split 20`) | prefill tok/s @ 2916 tok (start 0 / 1) | cold TTFT | warm decode short / arith / long (start 0, then start 1) |
| --- | ---: | ---: | --- |
| 512 (served on 2026-12-27) | 141.05 / 141.8 | 20.68 / 20.52 s | 19.96 / 20.63 / 17.76, 19.89 / 20.55 / 17.57 |
| **1024** | **188.45 / 189.05 (+33.6% / +33.3%)** | **15.46 / 15.41 s (-25.2% / -24.9%)** | 19.67 / 20.39 / 18.46, 19.67 / 20.17 / 18.37 |

Short-prompt and arithmetic decode move by -1.1 % to -1.8 %, which is inside the noise floor above; long-prompt decode goes up 3.9 % and
4.6 %. Prefill is up a third and the two starts agree to 0.3 %.

A bigger chunk is not free, and the optimum is not at the top. On the split I serve (24), one batch, the three chunk sizes measured
side by side, two engine starts each (each cell the median of that arm's two starts, as above):

| chunk (`--layer-split 24`) | prefill tok/s @ 2916 tok | cold TTFT | warm decode short / arith / long |
| --- | ---: | ---: | --- |
| **1024** (serving now) | 220.6 | 13.22 s | 21.01 / 22.35 / 18.64 |
| 2048 | 180.8 (-18.0%) | 16.13 s (+22%) | 21.22 / 21.94 / **19.45 (+4.3%)** |
| 4096 | 164.6 (-25.4%) | 17.72 s (+34%) | 21.10 / 21.79 / **19.38 (+4.0%)** |

The same configuration measured in the two other batches gave prefill 219.8 / 220.95 and 221.2 / 220.4 in those starts, so the 1024 row
above is the middle of three batches, not the best of them.

The chunk has an optimum in the middle, and on this pair it sits exactly at `stream_all_min`: 512 never takes the batched path and loses
a third of prefill; 2048 and 4096 lose 18 % and 25 % of prefill (22 % and 34 % more time to the first token) while gaining about 4 % of
decode after a long prompt. A workload that prefills once and then generates a great deal may prefer 2048; a chat box does not, and that
trade is the only reason to leave 1024.

What the logs show, and no more than that: `expert_slots=4222` in all three arms, so the loss is **not** the expert cache shrinking -
the prompt path's loan comes out of the KV cache slots (1010 at 1024, 1327 at 2048, 1939 at 4096, `0.86 / 1.13 / 1.66 GiB`). Why a
wider chunk prefills slower here is **unconfirmed**; the obvious reading is that a wider chunk routes a wider union of experts across
the link at once, which is the cost the same header measured on an A6000 layer split at 20K and 32K. It is why I stop at 1024 rather
than pushing the flag up.

**Not bit-identical, and the difference is repeatable.** The 512-chunk arm and the 1024-chunk arm answer the 2916-token prompt
differently, and each is self-consistent: across the two cold starts the 512 arm gave the same three answers twice (md5 `d644ddb9` /
`4e4b39d7` / `4e4b39d7`), the 1024 arm likewise (`184e00de` / `4685865d` / `285ba940`). Neither answer is wrong - the prompt asks for
a list and for what the notes leave out - but the 512-chunk arm answered only the second half in 6 of 6 repetitions, and the 1024-chunk
arm produced the list (stations 0-75, reference = 13n) in 6 of 6. Reading it as a quality difference would be a stretch: the same
question changes its answer with the layer split too (table below). What it does mean is that **a chunk change is a behaviour change**,
and it should not be made silently. The `answer_md5` of every 2916-token repetition is in `measurements.json`, so the hashes above can be
recomputed from the published runs.

What the two `auto` starts add: `auto` chose the same split every time (layers 0-22, twice, and once in an earlier batch), but its answers
were *not* reproducible from start to start, while every arm I gave a fixed `--layer-split` to gave the same answer for the same
repetition index in both of its starts. I have no measured explanation for that; it is another reason to write the number down instead of
asking the engine to pick one. Two other switches were output-identical to their control, which is worth recording: `STRATA_Q8_INPLACE=1
STRATA_Q8_SM60_EXACT=1` and `STRATA_SCORES_THREAD=1` reproduced the control's three answer hashes exactly, and so did
`STRATA_DENSE_F32=1` against its own `--prefill 2048` arm.
The header itself explains why this box was never given the larger chunk: *"Turing (7.5) and Pascal (6.x) are not measured and
keep 8192"* (`engine/include/strata/core/nv_chunk.hpp:11`), and the reason a layer split keeps the old ceiling is measured on other
hardware in the same comment - four cards of an A6000 box, a layer split, 89% of the experts resident, read a 20K prompt **27-30% and a
32K prompt 17-19% slower** with larger chunks. On this pair, in the range I measured (512 → 1024 → 2048 → 4096 tokens), the direction
is the opposite and the gain is large. Different model, different cards, three orders of magnitude apart in prompt length - I am not
contradicting that measurement, I am adding the one the header says is missing. The related advice path is `low_vram_rules.hpp:144-152`
(#10531): on a tight card the tool may tell the user to lower `--max-context` / `--prefill` rather than raise the reserve. Fair enough
as VRAM advice, but it has a side effect nobody documented: dropping `--prefill` below `stream_all_min` is what cost this box a third of
its prefill. That the batched path is what accounts for the gain is **unconfirmed static analysis**; the numbers above are what I
measured.

### The layer split: `auto` beats my hand-picked 20, and the curve is flat until 26

The table above picked `--layer-split 20` by hand. `auto` is a **VRAM decision, not a speed decision**, and it prints the manual
equivalent it settled on:

```
short of GPU memory: CUDA0 has 3.82 GiB free and a layer split card needs about 5.85 GiB beside a full copy of the dense weights (1.89 GiB): the split is chosen from what each card has free (--layer-split 23) and every card loads only the dense weights of its own layers
```

On this box that is layers 0-22 on the 1050 Ti. Two starts each, all arms at `--prefill 1024` (warm decode medians, long-prompt
prefill, expert slots as the engine sizes them):

| layers on the 1050 Ti | short decode | arith decode | long prefill | long TTFT | long decode | expert slots (of 10240) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-19 (served on 12-27) | 19.70 / 19.64 | 20.30 / 20.21 | 188.3 / 188.75 | 15.5 s | 18.39 / 18.48 | 4402 (43.0%) |
| 0-21 | 20.74 | 21.51 | 204.9 | 14.2 s | 18.75 | 4303 |
| 0-22 = **`--layer-split auto`** | 20.76 / 20.72 (+5.4% / +5.5%) | 21.45 / 21.65 (+5.7% / +7.1%) | **210.9 / 211.1 (+12.0% / +11.8%)** | 13.8 / 13.85 s | 18.98 / 19.19 | 4265 (41.6%) |
| 0-23 = **`--layer-split 24`** (serving now) | 21.00 / 20.95 (+6.6% / +6.7%) | 22.31 / 22.40 (+9.9% / +10.8%) | 219.8 / 220.95 (+16.7% / +17.1%) | 13.27 / 13.19 s | 18.49 / 18.66 | 4222 (41.2%) |
| 0-25 | 20.88 | 21.51 | **224.7** | 12.95 s | 18.87 | 4140 (40.4%) |
| 0-27 | 20.29 | 21.55 | 218.8 | 13.33 s | 17.79 | 4033 (39.4%) |
| 0-29 | 19.33 | 20.36 | 214.9 | 13.55 s | 17.62 | 3927 (38.3%) |

Rows with two numbers are two independent engine starts; single-number rows are one start each (enough to map the curve, not enough to
quote a difference between them). What the curve says: **moving layers onto the 1050 Ti costs expert slots on it (4402 → 4222) and
buys prefill** (188 → 225), because fewer layers have their experts streamed across the PCIe2 x4 link to the 970. It is flat-topped
between 24 and 26 and falls off after that: at 28 and 30 the 1050 Ti is loaded with so much dense weight that decode drops with it.
I serve 24 rather than 26: decode is the number a chat box lives on, 24 is the point measured twice, and 26 buys prefill with ~150
more slots. The 970 as the first card (`--gpu 1,0`, which `docs/MULTI_GPU.md:57` would suggest for the faster card being Main) lost on
long-prompt decode, 17.07 against 18.94, and is not what I serve.

### Switches that did nothing on this pair

All measured on the configuration I serve (`--prefill 1024 --layer-split 24`), two independent engine starts per arm, each cell the median
of its two starts. The control row is the same configuration in the same batch; its own spread between its two starts is 0.4 % on prefill
and 0.7 % on decode (and 0.7-1.1 % across the six control starts of all three batches, above), so the rows below are nulls measured
against a measured floor, not untested switches.

| switch | what it is | long prefill | warm decode short / arith / long |
| --- | --- | ---: | --- |
| (control, chunk 1024) | - | 220.6 | 21.01 / 22.35 / 18.64 |
| `STRATA_SCORES_THREAD=1` | thread-pinned QSA scorer; [#12059](https://github.com/Niko1221/Strata/issues/12059) asks for measurements | 220.4 (-0.1%) | 20.98 / 22.37 / 18.59 |
| `STRATA_Q8_INPLACE=1 STRATA_Q8_SM60_EXACT=1` | the exact Q8 path on sm_61; [#12067](https://github.com/Niko1221/Strata/issues/12067) | 220.8 (+0.1%) | 21.08 / 22.52 / 18.68 |
| `STRATA_DENSE_F32=1` at `--prefill 2048` | the fp32 dense GEMM path of PR #11408 | 183.7 (**+1.6%** over the same chunk - under my +2% gate) | 21.20 / 22.04 / 19.45 |

Three things worth recording about them:

- **The thread scorer cannot be confirmed from the log on CUDA.** `runtime_config.hpp:92` maps the variable to `p.selector.thread`, and
  the CUDA branch (`engine/src/kernels/cuda/qsa_select.cu:4313`) is gated only on `active_blocks > 0` and prints nothing; the trace
  flag `STRATA_SCORES_THREAD_TRACE` lives in the HIP branch. So "it engaged" here is **unconfirmed static analysis** - what I actually
  measured is that setting it changes nothing at 2916 tokens. That is consistent with #12059's +14.6% being a ~121K-token result, which
  this box cannot reach: 271 MiB free on the primary and 369 MiB on the 970 cap the context near 3K tokens, and an 8000-token prompt is
  refused outright.
- **`STRATA_DENSE_F32` at `--prefill 512` is a provable no-op, and measuring it there would have been a false null.** The shape table
  in `engine/src/prefill/gemm.cu:1406-1419` gates the fp32 dense path on token count: for this model's `K=2048, N=8192` it needs T >=
  2048. So at the chunk 512 it looked dead; at chunk 2048, where the code says it may run, it is worth +1.6% prefill - real but under
  my gate, and one batch of two starts is not enough to claim it. The accuracy question is settled, though: PR #11408's own unit path
  (`engine/src/prefill/gemm_f32_parity.cu`, built with `-DSTRATA_BUILD_TESTS=ON`) reports the FP32 route as bitwise identical here. On
  the 1050 Ti: `qwen4 qkv 8192 x 2048: 26 sizes from T 2048 to 8192, 0 with different bits`, `qwen4 gate 4096 x 2048: 18 sizes … 0
  with different bits`, and the summary line is `gemm_f32_parity: 178 sizes, OK (bitwise)` - on both cards. That is the `--quick`
  sweep (every 251st T) on CUDA 12.9; upstream's own run was on cuBLAS 12.4.5.8, so this is a second cuBLAS build passing the same
  check. The two logs are published as `engine-logs/gemm-f32-parity-1050ti.log.gz` and `engine-logs/gemm-f32-parity-970.log.gz`. So
  the switch is exact on this pair and still not worth turning on: at the chunk this box serves (1024) it cannot fire at all, and the
  chunk where it can fire costs 18% of prefill.
- **The Q8 exact path is free but pointless here**: bit-for-bit the same speed as the control, so on a GTX 1050 Ti it costs nothing and
  gains nothing. If it exists to protect accuracy, this box cannot see the difference in throughput.

### The served path with the new configuration

The same box through the HTTP front end, for completeness: `--prefill 1024 --layer-split 24`, `--port 8001`. One thing to know if you
start `terminal/serve/server.py` yourself: **it takes the port from `--port`, not from the `"port"` key of the run config** - that key is
read by `terminal/setup.py`, which turns it into the `--port` argument (`terminal/serve/server.py:11904`). `/health` answers
`"loaded": true` once the engine has finished loading its weights and its expert arena (how long that takes depends on the page cache).

Through `/v1/chat/completions` with `"stream": true`, `temperature: 0`, 64 generated tokens:

- `What is 31*8?` answers `248`.
- A **3753-token** prompt (the same ridge-notes shape, longer than the direct-engine one because the front end's chat template and the
  reasoning block add tokens): **time to first token 16.03 s, so 234.2 tok/s prefill**, then 64 tokens in 3.18 s = **19.8 tok/s decode**.
- The same text again: `prompt_tokens_details.cached_tokens = 3749`, TTFT 0.16 s, **21.6 tok/s decode**. The engine's own counters for
  that session read `decode expert cache hit rate: 93.3% (18964 hits / 20326 lookups)` and `95.0% (19529 hits / 20555 lookups)`.
- That session's engine log is published as `engine-logs/serve-split-4222.log.gz`: it shows the front end's own argv
  (`--prefill 1024 --spec 2 --layer-split 24`), `layer split: layers 0-23 (CUDA0), 24-39 (CUDA1)`, the slots the prompt path borrows
  from the expert cache (`the prompt path borrows 1010 CUDA0 cache slots (0.86 GiB)`, `CUDA1 prompt path borrows 851 of its 2112
  slots`), and those hit rates.
- A slightly longer variant of the same prompt was refused with HTTP 400 (the front end refuses rather than truncates; see below).

Two cautions about those two numbers. They are **not the same series** as the 220.6 tok/s in the table above: 3753 tokens through the
front end is a different prompt than 2916 tokens through the engine's line protocol, and the 2026-12-27 served-path figure divided the
*total* request time through the prompt instead of using TTFT, which is why it read 128 tok/s for a similar request. And a script must
read `delta.reasoning_content`, not `delta.content`: this model spends the whole budget thinking, so `content` stayed empty while
`completion_tokens_details.reasoning_tokens` counted all 64. `usage` in the final SSE chunk carries the token counts and the cache hit.

### PR [#11408](https://github.com/Niko1221/Strata/pull/11408)'s opt-in Pascal kernels: +8-20 % decode, and which switch carries it

That PR adds sm_60/sm_61 integer-dot-product and XMAD routes for the quantised GEMV paths, all of them behind environment switches
(default off). **Status at the time of writing: closed unmerged (2026-12-29), because its kernels derive from `MITNC-1.0` sources and
Strata merges cleanroom MIT only.** So every row in this section describes a build you have to assemble yourself, and nothing on `main`
reproduces these decode numbers; I re-fetched the closed head on 2026-12-30 and compared it with what I measured in
[SETUP.md](SETUP.md#2-build), which says exactly which commit is byte-identical to the code I ran. I built it on this pair and measured the switches one at a time and in combination, because it is the only change in this
whole exercise that makes this box decode faster without giving anything up.

Two notes before the numbers. **Building it here needs two flags**: with the defaults the engine refuses to start ("this CPU … does not
support AVX2 with FMA and F16C, which this engine's CPU expert kernels need"), so a 2011-era CPU needs
`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ISA_FLOOR=avx`; with them the build is clean and the engine logs `EXPERIMENTAL older-CPU build
(ggml-cpu for avx)`. And **the switches change the answer text** - these are different rounding paths - so the rows below are throughput
only, not a quality comparison. All of it is the same binary inside one batch; the PR's build plans **21 fewer expert slots** than main's
(4201 vs 4222, its own line reads `a layer split card needs about 4.84 GiB beside … 1.20 GiB` where main says 5.85/1.89), which is another
reason to compare it only against a control measured in the same batch.

**Engagement is confirmable here**, unlike the thread-scorer switch above: each of these prints its own line. **Not at startup, though** -
I checked this on 2026-12-30 and the engine prints each line the first time that kernel path is used, so a fresh process logs none of them
until a request has run, and its log is appended to across starts (read from the last `engine started` line). Of the 16 switches
the PR adds, four engage on this pair.

| switch | startup line it prints | engages here |
| --- | --- | --- |
| `STRATA_GR_DP4A_SM61` | `strata gr dp4a sm61: Q8 GR down/up using sm_61 int8x4 __dp4a` | yes |
| `STRATA_KQ_DENSE_SM60` | `strata kq dense sm60: Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/IQ4_XS/IQ4_NL decode GEMVs on Pascal XMAD kernel` | yes |
| `STRATA_KQ_KQUANT_DP4A` | `strata kq kquant dp4a: sm_61 DP4A Q4_K expert down + Q5_K/Q6_K dense active` | yes |
| `STRATA_KQ_EXPERT_SM60` | `strata kq expert sm60: Q4_K/Q5_K/Q6_K/IQ4_NL gate+up & Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL down on Pascal XMAD kernels` | yes |
| `STRATA_GDN_PIPE` | `prefill gdn: double-buffered 2-barrier recurrence active` | yes, no measurable effect |
| `STRATA_QSA_INT8_DP4A`, `STRATA_I8_Q4K_DOWN`, `STRATA_GR_Q8_SM60`, `STRATA_CVEC_VEC4` | nothing | silent no-op (`cvec=0` stays 0) |
| the MMQ trio, `STRATA_ARENA_HUGEPAGE`, `STRATA_SKIP_DEAD_PCIE_WAIT`, `STRATA_WAIT_BACKOFF_SM61`, `STRATA_CPU_DECODE_ONCE` | - | out of scope: no MMQ kernels compiled, no `numa.place`, no `--pcie-frac 0`, numeric-only, AVX2-only |

First, the whole set on and off, one binary, two engine starts each, warm medians (the cell format is the two starts separately, as
everywhere in this pass):

| measure | off (`prbase`) | on (`prsw`, 9 switches) |
| --- | ---: | ---: |
| warm decode, 27-token prompt | 21.45 / 22.26 | **24.55 / 25.02** (+14.5% / +12.4%) |
| warm decode, 55-token prompt | 22.54 / 22.42 | **25.99 / 24.86** (+15.3% / +10.9%) |
| warm decode, 2916-token prompt | 18.95 / 20.31 | **21.93 / 21.92** (+15.7% / +7.9%) |
| warm prefill, 2916 tokens | 223.4 / 223.1 | 224.5 / 226.4 (+0.5% / +1.5% - unchanged) |
| cold TTFT, 2916 tokens | 13.14 / 13.09 s | 13.01 / 12.98 s (-1.0% / -0.8%) |

Then which switch carries it, two batches, control first in each, two engine starts per arm:

| batch | arm (warm medians of two starts) | short | arith | long | prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| c | control | 22.32 | 23.71 | 19.95 | 223.6 |
| c | `KQ_DENSE_SM60` alone | **24.62** | **24.81** | **22.13** | 223.0 |
| c | `GR_DP4A_SM61` alone | 22.28 | 22.54 | 20.86 | 222.8 |
| c | `KQ_KQUANT_DP4A` alone | 22.20 | 23.02 | 20.43 | 222.6 |
| c | dense + kquant + gr | 25.11 | 26.87 | 22.49 | 223.5 |
| d | control (position 1) | 22.24 | 22.66 | 20.30 | 223.5 |
| d | `KQ_EXPERT_SM60` alone | 22.32 | 23.25 | 20.59 | 223.2 |
| d | dense + kquant + expert | 24.91 | 25.11 | 21.02 | 223.7 |
| d | **dense + kquant + expert + gr** | **25.34** | **26.91** | **22.73** | 224.0 |
| d | control repeated as the last arm | 22.25 | 23.16 | 20.51 | 222.9 |

What I take from that:

- **`STRATA_KQ_DENSE_SM60` is the carrier.** Against the control of its own batch (the arm medians in the table): **+10.3% short, +4.7%
  arith, +10.9% long** decode, prefill -0.1%. Comparing that arm's *worst* start against the control's *best* start still leaves +9.6%
  short, +1.4% arith, +6.2% long, so the win is real on every shape; the arithmetic shape is where it is smallest, and it is also the
  shape the control wanders on most (below). That is the decode GEMV path over the dense quantised weights, which is what a single token
  of generation spends its time on, so the shape of the result is what you would expect.
- **The other three are not carriers on their own** - `GR_DP4A_SM61` alone is -0.2% short, **-4.9% arith**, +4.5% long; `KQ_KQUANT_DP4A`
  alone -0.5% / -2.9% / +2.4%; `KQ_EXPERT_SM60` alone +0.4% / +2.6% / +1.5% - **and they compose anyway**: dense+kquant+gr is +8.3% over
  dense alone on the arithmetic shape (+2.0% short, +1.6% long), and adding `KQ_EXPERT_SM60` to those three adds another +7.2% arith and
  +8.2% long. So a per-switch measurement, which is the natural thing to ask for, **understates** any combination of these. If the PR's
  docs claim per-switch gains, this box says the honest claim is "turn on the set".
- **The set to turn on is all of them that engage.** Against the control of the same batch: the three-switch arm of batch c is
  +12.5% / +13.3% / +12.7% and the four-switch arm of batch d is **+14.0% / +18.7% / +12.0%** (short / arith / long), prefill +0.2% and
  -0.0%. Taking each arm's worst start against that batch's best control start, the range narrows to **+8.7%** (long decode, batch c) at
  the bottom and +16.8% (arith, batch d) at the top, and that comparison is what "+8% to +20% decode, prefill unchanged" in the heading
  means. No single number for the 2916-token shape is supportable: the control itself moves 6.5% between starts there.
- **A correction to my own noise floor, and it changes what can be read on the two longer shapes.** The `main`-build control of the
  second-pass batches reproduces to 0.8-1.1% on all three shapes - that is the floor I quoted, and it is right for that build. The PR
  build's control is not that tight: in batch c its two starts read 24.41 and 23.01 on the 55-token shape (6.1% apart) and 19.32 and
  20.58 on the 2916-token one (6.5% apart), and in batch d the control appears twice, first and last, its second appearance +4.3% higher
  on the 55-token shape when like start is compared with like start (+2.2% at the arm level). The 27-token shape and prefill stay inside
  1.2% on both builds. So on the PR build the band for the 55- and 2916-token shapes is ±6%, not ±3%, and only large deltas on them are
  readable at all. What makes the headline survivable is that the arms with the switches on are the stable part: `kq4`'s two starts are
  within 0.3% of each other on every shape, so the **arm's worst start still beats the control's best start** by +10.6% to +16.8% on the
  long and arith shapes, and by +8.7% in the least reproducible case (`all3`'s long decode in batch c). The "+8-20%" in the heading is
   exactly that comparison - the lower bound is worst-arm-against-best-control, the upper bound the reverse. That the control wanders while the
   DP4A/XMAD path does not turned out to be a question about the drafter, not about the machine: two bullets below explain it, and the batch
   after them measures it with the drafter switched off. The actual floor of this box is under 1%, not 6%.
- **The mechanism is in the log line, and it is the drafter.** Every request line the engine prints carries `drafts accepted A of B`; pulling it
   out for every repetition of every arm in this pass (`grep 'drafts accepted' engine-logs/3p-*.log.gz`) explains the spread above. Suffix
   drafting (`--suffix-draft`, default 3: prompt-lookup from an earlier repeat of the last N+ tokens of context) warms up inside an engine
   process, so repeating one prompt four times makes the drafter better each time. For the control at the 55-token shape every start repeats
   nearly the same acceptance ladder - 7/16, 5/12, 8/16, 12/18 - and the decode rate climbs with it: 21.4, 22.8, 23.0, 24.5, i.e. **+14% from
   repetition 0 to repetition 3 of the same binary at the same settings**. The one control start that produced the 6.1% spread (batch d's second
   start) has a broken ladder - 7/22, 3/8, 0/3, 3/6: 3 drafts accepted out of 39 where the control normally accepts 32 of 62 - and its
   repetition 0 reads 19.7 instead of 21.4. The 2916-token shape behaves the same way and additionally ends at different lengths per repetition
   (29, 45 and 64 tokens generated), because its answer differs. So part of what this report calls "warm" is a warmed drafter, and the
   between-start spread on the two long shapes is acceptance, not clocks or the link. Anyone comparing decode rates on this engine should pull
   `drafts accepted` out of the log next to the rate: at `--spec 2` it is a variable of the same size as the effects being measured here.
- **That makes the switch result stronger rather than weaker, and the same extraction shows it.** The arms whose answer text changes also change
   what a prompt-lookup drafter can find: batch d's four-switch arm accepts 9/21, 8/14, 5/12, 8/14, and `KQ_DENSE_SM60` alone accepts 6/18,
   0/3, 3/11, 3/6 - **far fewer accepted drafts than the control's 32 of 62** - and still reads 24.75 where the control reads 22.9. An accepted
   draft is a cheap token, so fewer acceptances means more tokens paid for at full decode cost: a higher rate with a worse acceptance profile
   cannot be the drafter's doing. Going the other way, the two arms whose answers *are* output-neutral have acceptance ladders identical to the
   control's and land within 1% of it - the tightest reproduction anywhere in this report, and better evidence that those two switches are no-ops
   on this pair than a measurement lost in noise would be.
- **Which switches are output-identical is observable for free**, and it is not what the log lines suggest: `KQ_KQUANT_DP4A` alone and
  `KQ_EXPERT_SM60` alone produce only answers the control also produced (in batch d, the same set of answer hashes with the same counts), while
  `KQ_DENSE_SM60` and `GR_DP4A_SM61` and every combination of them produce at least one answer no control start of that batch produced. Two
  cautions on what that comparison can do. It has to compare *sets* of answer hashes over all repetitions rather than a single answer: at
  temperature 0 with suffix drafting on, the same configuration does not produce the same text twice here (the free-form prompts land on two to
  six different completions across eight repetitions), so a single-answer greedy check is not meaningful on this box - `--suffix-draft 0`, or the
  parity binaries, are. And the subset test is necessary but not sufficient: some completions recur across unrelated configurations, so "this arm
  produced only answers the control produced" is evidence of no change, not proof of one. The batch below re-runs two of these arms with
  `--suffix-draft 0` and reproduces each configuration's own answers exactly, which makes the same question answerable without either
  caveat; it confirms `KQ_DENSE_SM60` is not output-neutral and does not re-test the two arms that were.

That is the whole result. My served configuration now sets those four switches, and the box runs the PR build rather than `main` because
of it (`run-config.json` records the env). Upstream's own numbers for these switches are for a Tesla P40 at `docs/OLDER_GPUS.md:356-369`
(IQ3_S, `--spec 4`: prompt 203/205 -> 256/255 tok/s, decode 35.0/34.2 -> 38.2/37.2), so this is a second data point on a consumer
GP107 + GM204 pair at IQ2_S over a Gen2 x4 link, and it says the same thing more strongly: on a card this slow the decode routes are
worth more than the prefill ones. **The balance is not the same on the two boxes**, and it should not be read as if it were: on the P40 that
table moves the prompt side +26% and decode +9%, here prefill does not move at all and decode gains 8-20%. Two differences could account for
it - IQ3_S against IQ2_S changes how much of the per-token cost is the dense GEMVs these switches act on, and that run is at `--spec 4`
against `--spec 2` here, and the next section shows that drafting moves decode numbers on this box by as much as the switches do. I cannot
separate those two with this hardware, so I report this pair as decode-weighted and leave the comparison open.

### The same three configurations with drafting off, to separate the switches from the drafter

The two bullets above infer the drafter's share from a log field. It can be measured: `--suffix-draft 0` (`0` means MTP only, the default is
`3`) turns prompt-lookup drafting off, and the control and the two informative arms can be re-run with nothing else changed. Batch
`pr11408e`, groups `3p-pr11408e-*`: two independent engine starts per arm, four repetitions of the 27- and 55-token prompts and two of the
2916-token one, temperature 0, arms interleaved across starts. The drafter is **confirmed** off rather than assumed off - every request of
every arm logs `drafts accepted 0 of 0`, and the plan reports `lookup: 0`.

Warm decode, as the mean of the repetitions inside each engine start (`r0` / `r1`), and the delta computed the same worst-against-best way
as the tables above:

| arm, all with `--suffix-draft 0` | 27-token | 55-token | 2916-token | 2916-token prefill |
| --- | --- | --- | --- | --- |
| control (no switch) | 22.12 / 22.05 | 22.45 / 22.45 | 19.91 / 19.78 | 224.9 |
| `STRATA_KQ_DENSE_SM60` | 24.39 / 24.17 | 24.90 / 24.56 | 21.45 / 21.23 | 222.9 (-0.9%) |
| the four switches together | 25.20 / 24.79 | 25.79 / 25.60 | 23.40 / 22.95 | 223.0 (-0.8%) |
| delta, four switches | **+12.1% to +13.9%** | **+14.0% to +14.9%** | **+15.2% to +17.5%** | unchanged |
| delta, `kqd` alone | +9.3% to +10.2% | +9.4% to +10.9% | +6.6% to +7.7% | unchanged |

- **The switches survive with the drafter out of the measurement**: +9.4% to +10.9% for `KQ_DENSE_SM60` alone and +12.1% to +17.5% for the
  set, which is the same direction and the same size as the +8.7% to +16.8% measured with drafting on. The earlier numbers were not a
  drafter artefact. The set is still a set, and without the drafter the separation is cleaner: on the 2916-token shape `kqd` alone is +7.3%
  where the whole set is +16.0%, so on that shape the other three switches are doing real work that the drafting-on batches under-resolved.
- **The ±6% band of the previous section was entirely the drafter.** With drafting off the control's two starts are **0.3% / 0.0% / 0.7%**
  apart on the three shapes, against 6.1% and 6.5% with it on. So the honest noise floor of this box on the PR build is under 1% on all
  three shapes, and the report's earlier statement that only large deltas are readable on the two longer shapes was describing my harness,
  not the hardware.
- **Run-to-run determinism is a drafter property, not a numerics one.** The answer hash of each repetition, compared across two independent
  engine starts: with drafting off the control reproduces **10/10** answers at the same repetition index, `KQ_DENSE_SM60` **10/10**, the
  four-switch arm 8/10 - same order, same generated lengths, same cache counters (`hits 17594 / lookups 19860` at repetition 0 of both
  starts). With drafting on the same comparison gives 0/10, 1/10 and 2/10 for three control arms; the two arms of batch d that did reproduce
  10/10 are exactly the two that landed within 1% of the control. Prompt-lookup drafting sits inside a timing-dependent verify window, so it
  is the part of the loop that is not repeatable here.
- **Which makes the output-identity question answerable directly** instead of by set comparison: with drafting off each configuration repeats
  itself, so a difference between configurations is a real numerical difference. And the switches do change the text - at the 27-token shape
  repetition 1 the control produces `f52ea55f…` and `KQ_DENSE_SM60` produces `3612f763…`, both correct answers in different wording. That
  confirms the per-switch conclusion above by a better method, but only for the arms in this batch; the `KQ_KQUANT_DP4A` and
  `KQ_EXPERT_SM60` neutrality was measured with drafting on and was not re-tested here.
- Scope of this batch: it is the clean-attribution measurement, not the served path. The served configuration keeps the default
  `--suffix-draft 3`, because a warmed drafter is worth more than the noise it adds for anyone actually using the box.

### The PR's own parity tests on this pair - and one thing it breaks on the 970

The PR build was configured with `STRATA_BUILD_TESTS=ON`, so I ran the parity binaries it produces on both cards: with the four switches
set and with none of them, then the same binaries from the `main` build (the control of every A/B above) for comparison.

Passing on the PR build on both cards: `gr_multi_parity`, `gr_write_norm_parity`, `gdn_parity`, `gdn_rec_parity`, `verify_parity`,
`native_multi_parity`, `shared_expert_parity`, `expert_parity` (0 failures, 1 case SKIPPED), `qsa_pattn_parity` (468 cases, 0 differ),
`dense_dp4a_rule_test` (all passed). Two need enabling env of their own, which is worth knowing before reporting them as no-ops:
`qsa_select_long_parity` returns early unless `STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1` is set, and with them it passes 179 cases on both
cards; `iq_parity` skips because it wants fixtures, and `tools/iq_fixture.py` is not in this repo. `gr_upmix_parity` exits 77 by itself
(`fused read needs sm_80+: skipped`). `cvec_parity` (2 cases) and `mmvq_multi_parity` (6 cases on the 1050 Ti, 9 on the 970) fail with
**the same counts on the `main` build**, so they are pre-existing on this hardware and not the PR's.

One thing the PR does introduce, on the 970 only. `gr_parity --selftest` on the PR build:

```
Q8_0 q8_inject: T=1 inject rows off the BF16 rows' result (rel rms 5.116e+15)
fused GR Q8_0 q8_inject rows vs the BF16 rows' result: worst rel rms 5.116e+15 (limit 2e-2)
fused GR Q8_0 multi (STRATA_HC_Q8 + q8_inject + STRATA_TSUM), T 1..8: FAIL
fused GR multi max-T=8 LDS launch and changing graph replay FAIL
gr_read/gr_write: 1 failures
```

The same test from the `main` build, on the same card, prints `worst rel rms 5.630e-03 (limit 2e-2): pass`. So: it comes in with the PR,
it is card-specific (the 1050 Ti passes the same binary), it is **independent of the PR's switches** (it reproduces with none of them set),
and it reproduced in three separate runs. Reproduce with `./gr_parity --selftest` from the build directory of a `52;61` build.

Where it comes from is a guess, and it is **static reading of the diff, not instrumented**: the PR inserts
`if (launch_q8_t_sm61_impl<T>(...)) return;` at the top of `launch_q8_t()` (`engine/src/kernels/cuda/fused_gr.cu:5796-5800`) and includes
the new `fused_gr_sm60.cuh` there, so the place I would look first is whether that sm_60/sm_61 path is reached on an sm_52 device, or is
reached and mishandles the `q8_inject` rows. I am not claiming it is: I only know the test result changed between the two builds.

It is also not a corner this box never enters. The plan this model gets has `STRATA_HC_Q8` on by default - the engine log prints
`STRATA_HC_Q8=1: 0.20 GiB of Q8_0 hyper-connection projections for the verify read`, and the failing case is named after that flag. What I
can say is that the served run below answers correctly on this card and build, which is evidence the path as exercised here is not
returning garbage; whether the failing launch is reached in a served request I did not instrument, and I am not claiming it is not.

### The box now serves the PR build with those switches on

`run-config.json` is that configuration now (the `main`-build one it replaces is kept as `run-config-2026-12-28a.json`); its engine log is
`engine-logs/serve-pr11408-4201.log.gz`, which shows all four engaging:

```
strata gr dp4a sm61: Q8 GR down/up using sm_61 int8x4 __dp4a (STRATA_GR_DP4A_SM61=1)
strata kq dense sm60: Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/IQ4_XS/IQ4_NL decode GEMVs on Pascal XMAD kernel (STRATA_KQ_DENSE_SM60=1)
strata kq kquant dp4a: sm_61 DP4A Q4_K expert down + Q5_K/Q6_K dense active (STRATA_KQ_KQUANT_DP4A=1)
strata kq expert sm60: Q4_K/Q5_K/Q6_K/IQ4_NL gate+up & Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL down on Pascal XMAD kernels (STRATA_KQ_EXPERT_SM60=1)
```

Through the HTTP front end again (`temperature: 0`, `"stream": true`, reading `delta.reasoning_content`):

- `What is 31*8?` answers `248`. A four-box ordering prompt returns the right order (`D, B, C, A`). A crate word problem returns the
  right arithmetic (`17 - 5 = 12; 12 + 9 = 21; 21 - 3 = 18; 18 / 4 = 4.5`) and notices the answer is not a whole number.
- A **3861-token** prompt: TTFT 16.87 s = **228.9 tok/s prefill**, then **23.30 tok/s decode**.
- The same text again: `cached_tokens = 3857`, TTFT 0.142 s, **25.90 tok/s decode**.

The two pairs of numbers here are not comparable to each other or to the 220.6 tok/s table: the prompt is 108 tokens longer than the one in
[the served path above](#the-served-path-with-the-new-configuration) because my probe text changed, and the earlier figure came from the
`main` build. Read as direction only: 23.3/25.9 tok/s here against 19.8/21.6 there is the same shape as the +11-13% long-prompt decode in
the attribution table, measured now as a side effect of serving rather than as an arm.

## Correctness and limitations

- **Across the arms of the first pass no two KV configurations are output-identical.** Across those arms the answer text varies in wording
  ("gating mechanism that dynamically routes", "gating network that dynamically selects", "gating or routing"), all substantively correct.
  `--kv q4_0` is not neutral in that sense: the q4_0 arm's text diverges from the fp16-KV arm's. Treat KV quantization as a speed lever with
  a small real effect on the answer, and re-read the output when it changes. The same is true of the PR #11408 switches and it is measurable
  rather than inferred: [with drafting off](#the-same-three-configurations-with-drafting-off-to-separate-the-switches-from-the-drafter) each
  configuration reproduces its own answers repetition for repetition across independent engine starts, and the switch arms reproduce *different*
  ones. I did not run a quality suite; the R970 report in this folder tree is the place for those numbers.
- One prompt length, one cold and one warm rep per arm, no repetitions and no medians: differences under ~2% should not be read as
  anything. The two candidates were re-run in a second session (table above) and reproduced within 1.2% on warm decode, and the served
  configuration was checked through HTTP as well.
- Context is 4096 and the front end **refuses rather than truncates** a longer request (`request exceeds the context window`, HTTP 400).
  Raising it means `--max-context` plus a smaller expert cache: 271 MiB is free on the primary and 369 MiB on the 970 as configured.
- The 970 is close to full in the served configuration (1.92 GiB of expert cache plus its 20 layers of dense weights, 3713 MiB held of
  the ~3.4 GiB usable after the driver's reservation). The storage-tier configuration leaves it at 1627 MiB, which is the safer shape
  if the card also drives a display. Larger `--expert-cache-device1` tiers failed on the *primary's* arena, not on the second card.
- 15.6 GiB of RAM is the real hard limit of this setup: the pinned expert arena is 9.4 GiB and the n-gram table is read
  (`--ple-io direct`, `PLE direct read probe: 64360 rows/s (fine)`). A second card does not relieve RAM.
- Nothing here was measured on newer hardware; the sm_52 patch set is the minimum that made this engine compile for GM204, not a
  Maxwell port in any performance sense (GM204 has no half2 FMA at all - the fallback goes through the fp32 pipe).

## What I would change in the code (not done in this branch)

1. **Make the three second-card mechanisms one planner decision.** They are one flag apart (`--expert-cache-device1`, `--peer-device`,
   `--layer-split`), all three are designed for cards without P2P, and which one wins is determined by the per-card link probe, the
   prompt/decode mix and how much dense weight can be trimmed off the primary - all of which the planner already knows (`pcie_frac` per
   card, `experts_streamed`, the hit-rate accounting, the `short of GPU memory` sizing). Right now the user
   has to know this table in advance.
2. **Refuse a card the binary has no cubins for at startup** (`gpu_arch_problem()`, `core/device.cu:224-245`, has no CUDA branch),
   rather than failing in `fused_gr_read` after a 30 s load.

## Files in this folder

| File | What |
| --- | --- |
| `SETUP.md` | the recipe for reproducing this setup from a fresh clone on the same hardware: prerequisites, build, model files, serving, the four switches, expected numbers, limits |
| `measurements.json` | every arm: arguments, planned slots and VRAM, cold prefill, cold and warm decode, TTFT, engine version. The groups named `2p-…` are the second pass, with every repetition of every engine start and the answer hashes of the long prompt; the groups named `3p-pr11408…` are the PR #11408 A/Bs and their per-switch attribution, with `env_extra` per arm and the answer hash of every shape. The six `3p-pr11408e-*` groups additionally carry the `drafts accepted A of B` string the engine printed for each repetition, in a `drafts_accepted` field, which is what the drafting-off section is built from. 52 groups, 14558 lines, 359 KiB |
| `run-config.json` | the configuration the box serves now (2026-12-28), as used with `terminal/serve/server.py --engine strata --config … --port 8001` |
| `run-config-2026-12-28a.json` | the `main`-build configuration the 2026-12-28 served run (`serve-split-4222.log.gz`) used, kept as history |
| `run-config-2026-12-27.json` | the configuration the first-pass tables were measured on, kept as history |
| `engine-logs/` | the engine log of every arm (`q4-…` in the first pass, `2p-…` in the second, `3p-pr11408…` in the PR #11408 attribution), plus `serve-split-4402.log.gz` and `serve-split-4222.log.gz` (the two `main`-build served runs above, through `serve/server.py`) and `serve-pr11408-4201.log.gz` (the served run on the PR build with the four switches), `rebuild-nosat.log.gz` (the whole-project `52;61` build failing on the six files) and `rebuild-full.log.gz` (the same build clean after the header), the sm_61-only binary failing on the 970, and `gemm-f32-parity-1050ti.log.gz` / `gemm-f32-parity-970.log.gz` (the FP32 dense-GEMM parity check, both cards). 87 files, gzip, 368 KiB of logs total |

Paths in `run-config.json` and the logs are relative to the folder that holds the model files and the checkout (`models/`,
`strata/`, `engine-logs/`); the home folder and user name are removed. `measurements.json` keeps the same form.
