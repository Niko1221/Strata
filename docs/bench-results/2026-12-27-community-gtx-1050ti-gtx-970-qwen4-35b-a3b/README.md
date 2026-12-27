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

Headline, the configuration in `run-config.json` in this folder (a layer split; **43.0% of the 10,240 expert pairs resident across two
4 GB cards**): **cold prefill 128.2 tok/s, decode 19.32 tok/s cold and 22.32 tok/s warm** on a 1415-token prompt, both cards at
99-100% device utilisation while decoding (2478 expert slots on the 1050 Ti and 1924 on the 970; 3875 MiB and 3713 MiB held). The same
box on the plain single-card configuration measured 142.5 / 15.60 / 17.63, the storage-only tier 176.4 / 18.06 / 20.02, and llama.cpp
(the previous best here) 137 / 13.7. If your workload is prompt-heavy rather than chat-shaped, take the peer row instead: **183.2
prefill** with the same setup.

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
- Server: `terminal/serve/server.py --engine strata --config run-config.json --host 0.0.0.0 --port 8001`, Python 3.13 with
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
- Served configuration (`run-config.json`), the best decode measured here. The two-card part is written with the front end's own keys -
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
TTFT on 1415 tokens); on this box I would rather have the decode, and `run-config.json` is the layer split. If your prompts are long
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

The configuration above is what this box serves now on :8001. Through the HTTP front end: `31*8` answers `248`; a 3451-token prompt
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

## Correctness and limitations

- **No arm is output-identical to another.** Across the arms the answer text varies in wording ("gating mechanism that dynamically
  routes", "gating network that dynamically selects", "gating or routing"), all substantively correct. `--kv q4_0` is not neutral in
  that sense: the q4_0 arm's text diverges from the fp16-KV arm's. Treat KV quantization as a speed lever with a small real effect on
  the answer, and re-read the output when it changes. I did not run a quality suite; the R970 report in this folder tree is the place
  for those numbers.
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
| `measurements.json` | every arm: arguments, planned slots and VRAM, cold prefill, cold and warm decode, TTFT, engine version |
| `run-config.json` | the served configuration, as used with `terminal/serve/server.py --engine strata --config …` |
| `engine-logs/` | the engine log of every arm, plus `serve-split-4402.log.gz` (the served run above, through `serve/server.py`), `rebuild-nosat.log.gz` (the whole-project `52;61` build failing on the six files) and `rebuild-full.log.gz` (the same build clean after the header), and the sm_61-only binary failing on the 970. 22 files, gzip, 85 KB total |

Paths in `run-config.json` and the logs are relative to the folder that holds the model files and the checkout (`models/`,
`strata/`, `engine-logs/`); the home folder and user name are removed. `measurements.json` keeps the same form.
