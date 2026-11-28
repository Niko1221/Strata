# Radeon 780M / 760M (Ryzen 7040 / 8040, gfx1103): build from source on Linux

The Radeon 780M (Phoenix / Hawk Point, RDNA3, `gfx1103`) runs Strata through the same HIP backend as the Radeon
cards in [AMD_HIP.md](AMD_HIP.md). **Status: experimental and opt-in** (`STRATA_EXPERIMENTAL_GFX1103=1`): the port
is measured on one machine (the numbers below), the maintainers have not run one, and the chip is not Strix Halo.
Everything here was measured on a Ryzen 7 8745HS (8 cores, AVX-512), Radeon 780M (12 CUs), 60 GB DDR5, GTT at
50 GiB, Ubuntu kernel 7.0.0-38, `cwsr_enable=0`, engine 0.1.43 built from this tree by hand, Qwen3.8-Flash-Next
GSQ-RCO Q2_0 with the MTP draft layer, 32K context, Int8 KV.

## 1. What the port changed

- **Native dot4.** gfx1103 was outside the `dp4a` guard in `hip_compat/intrinsics.hpp`, so every quantized dot
  product ran a four-step byte loop instead of `v_dot4_i32_iu8`. gfx1103 now compiles the native instruction
  (decode +55% measured: 8.70 -> 13.44 tok/s at a 32K prompt, same greedy token ids as before).
- **gfx11 WMMA kernels.** gfx1103 was outside the `__gfx11xx__` list of the prompt attention, block scorer,
  prompt GEMMs and prompt experts, so those fell back to hipBLAS / portable kernels. It is now in the list and
  the parity tests run on it (`hip_prefill_wmma_gemm_parity`, `hip_prompt_attn_wmma`, `hip_prefill_fused_moe`,
  `hip_prefill_fused_iq`, `qsa_*`, `hip_gemm_f16_io_parity`, `hip_prefill_mmq_parity`).
- **A hipBLASLt table** for gfx1103 + hipBLASLt `100401`: `terminal/tools/hip/gfx1103-hipblaslt-100401.txt` (section 3).
- **The gfx1103 exact speed switches** (section 4), written into the config's `env` by setup for the opt-in install
  (the engine keeps gfx1103 out of its exact-switch arch defaults (the prompt set of section 5 is separate), as it does for gfx1150). Whether the chip leaves the
  `STRATA_EXPERIMENTAL_GFX1103=1` opt-in is the maintainers' call; the numbers here are what they need to make it.

## 2. Toolchain and build

ROCm 10.1 (`rocm/dev-ubuntu-24.04:10.1.0-full`) is what this build and the table were tested with: HIP
7.16.26385, hipBLASLt 1.4.1 (`100401`), clang 24. Its hipBLASLt carries gfx1103 kernels. setup's TheRock index
for `gfx110X-all` has no 10.x (its newest is 7.14.0a20260612); the gfx1103 opt-in keeps setup's nightly pin, and
the wheel route was not exercised by the numbers below - they come from a hand build.

By hand, the steps of [STRIX_HALO.md](STRIX_HALO.md) with the architecture and the paths changed:

```sh
cmake -S engine -B build-780m -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/lib/llvm/amdgcn/bitcode"
cmake --build build-780m -j 12
ctest --test-dir build-780m
```

`ctest` on this machine: 57 passed, 2 skipped (`hip_prefill_hcd_exact_parity`, `hip_prefill_hipblaslt_gemm` -
they run and pass with the table set), 2 environmental failures (`ple_parity` needs the `engine/bench/micro` fixtures,
`platform_memory_test` needs a memlock limit above 8 MiB; this host's hard limit is 8 MiB).

The model: a GSQ-RCO Q2_0 pack (`terminal/tools/iq_pack.py`, the experts read from the GGUF in place), the PLE table on
the SSD (`--ple-io direct`), `--mmap-experts --expert-cache 24576`, `--prefill auto`, MTP from
`terminal/tools/mtp_fetch.py` + `mtp_pack.py` + `mtp_rt.py`. GTT must be raised for this model (`ttm.pages_limit`; setup
changes no host setting).

## 3. The hipBLASLt table

```sh
export STRATA_HIPBLASLT_TUNING=$PWD/tools/hip/gfx1103-hipblaslt-100401.txt
```

setup hands it over automatically when the installed hipBLASLt reports 1.4.1 and Linux `amdgpu.cwsr_enable=0` is
active (#6132, #6574). Without `amdgpu.cwsr_enable=0` on the kernel command line, hipBLASLt warm-up on `gfx1103` can
trigger a KFD/MES `REMOVE_QUEUE` reset, so auto-selection skips the table and falls back to plain hipBLAS until
`amdgpu.cwsr_enable=0` is set (or `STRATA_HIPBLASLT_TABLE=on` forces it). On `gfx1103` with hipBLASLt 1.2.0 (`100200`),
a minimal 6-row zero-workspace subset covering the 3 main prompt GEMM shapes (f16/bf16) captures essentially all of the
whole-model prompt speedup (~217-225 tok/s vs 165-212 tok/s plain hipBLAS on cold 56K prompts; #6574).

The shipped `gfx1103-hipblaslt-100401.txt` table was calibrated with
`tools/hip/tune_hipblaslt` over the gfx1150 table's 144 GEMM cases at T = 64..16384 (the same case list the 890M
run used), two passes, 32 MiB workspace, each row the solution with the lowest median of all six repetitions: 143
rows (the `bf16 N=1 K=2560 T=64` shape has no candidate faster than plain hipBLAS and is left out), 1.05-23.30x per
GEMM, geometric mean 4.95x. `hip_prefill_hipblaslt_gemm` reports `fallbacks=0`; `hip_prefill_hcd_exact_parity`
skips because the table picks no 1176 / 1177 for the HC down GEMM (the gfx1150 table gets the same skip).

## 4. The exact speed switches

With `STRATA_EXPERIMENTAL_GFX1103=1` setup writes the 17 exact switches below into the config's `env`, the same way
it writes the hipBLASLt table; turning the opt-in off takes them out again. The engine keeps gfx1103 out of its exact-switch
arch defaults (`arch_default_env("gfx1103")` stays empty, checked by `arch_defaults_test`). Measured on the 780M:
+13% to +15% prompt with the table (183-186 -> 211-212 tok/s at 4K) and +3.2% decode (16.63 -> 17.17 tok/s, 640
greedy tokens, 3 of 3 pairs), with the greedy token ids unchanged. They are the gfx1151 table less
`STRATA_HCD_EXACT` (which needs hipBLASLt solutions 1176 / 1177; the gfx1103 table picks others).

| Switch | What it does |
|---|---|
| `STRATA_GDN_HEAD`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2`, `STRATA_GDN_NOY`, `STRATA_CVEC_FUSE` | the prompt's gated-delta-net recurrence and the steered layer's fused write |
| `STRATA_PF_PAD` | padded GEMM row strides (acts with `STRATA_PF_GEMM`; inert without it) |
| `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL` | decode layouts and kernels (packed Q8_0 / Q6_K weights, 4-row BF16 GEMV, one-cell-per-thread attention scores) |
| `STRATA_EXPERT_V2`, `STRATA_TSUM`, `STRATA_LFUSE`, `STRATA_GDN_SPLIT`, `STRATA_QFUSE`, `STRATA_PLE_BATCH`, `STRATA_SH_STREAM` | grouped decode experts, butterfly warp sums, fewer launches, the GDN step over four blocks per head, producer-written activation images, batched PLE projections, the shared expert on its own stream |

## 5. The matrix-core prompt set (on by default on the 780M; it changes bits)

On by default on the Radeon 780M (`gfx1103`, integrated, Linux; AMD_HIP.md, "Integrated GPUs"): the engine sets `STRATA_HIP_WMMA`, `STRATA_PF_GEMM`,
`STRATA_PA_FAST`, `STRATA_SELECT_WMMA` and `STRATA_HC_UPMIX` itself. `STRATA_IGPU_PROMPT_SET=0` turns the whole set off, `NAME=0` one switch. The 880M / 890M
(`gfx1150`) and Windows keep it off (no hardware / not tested); `STRATA_IGPU_PROMPT_SET=1` turns it on there. `STRATA_PF_FUSED` (the prompt experts on Strata's own int8 kernels instead of llama.cpp's MMQ) is on by itself on the 780M under Linux; `STRATA_PF_FUSED=0` keeps MMQ in a build that has it (the release builds of 0.2.16 and later have none: `=0` there runs the prompt experts on the native int8 kernels instead, #6251). Q2_0, 3 interleaved rounds: prompt x1.30 at 2K tokens and x1.13 at 8K, no change at 300 and 1,000 tokens; forced-token KL against the FP16 path 0.0060 against 0.0054 for MMQ (24 prompts, 64 tokens each, ratio 1.10, 95% CI 0.93 to 1.37).

Measured (021-minipc, P2006, Q2_0, fresh engine per run, 10 interleaved rounds, 6 complete pairs): prompt 1K 98.5 -> 157.3 tok/s (x1.60, 6/6 pairs faster),
4K 115.1 -> 233.3 (x2.03, 6/6), decode 22.02 -> 21.99 (code) and 15.09 -> 15.05 (story) (x0.999), greedy token ids identical in 6 of 6 pairs.

The 16-bit prompt GEMMs run FP16 in and out by themselves on the 780M under Linux (`STRATA_HIP_PROMPT_F16`; AMD_HIP.md has the numbers and the check against the FP16 path); `STRATA_HIP_PROMPT_F16=0` keeps the BF16 route.

**GPU resets.** The 780M's current Ubuntu firmware (gc 11.0.1 MES) can still reset the GPU now and then, with or without this set: when the kernel moves memory that the
GPU has registered, the process's queues are evicted, and a kernel that sits in a barrier at that moment never answers. The engine recovers
("device wedged, but recovered through reset") but the running request fails. In the same runs the default engine crashed 4 of 10 times and the set 0 of 10, so it did
not add resets. Until AMD fixes the firmware a mini PC may still see them; the engine does not touch the firmware. A newer `linux-firmware` is the thing to try.
The prompt levers need the table to pay: with the table, the WMMA set
read 248 tok/s at 4K against 186 without it, and at 32K 272 against 178. No KL was measured on this chip.

```sh
export STRATA_HIP_WMMA=1      # prompt attention on matrix cores
export STRATA_PF_GEMM=1       # the prompt's FP16 projections on the WMMA GEMM
export STRATA_PA_FAST=1       # prompt attention with single FP16 q and p
export STRATA_SELECT_WMMA=1   # the block scorer on matrix cores
export STRATA_PF_FUSED=1      # the prompt experts on the fused int8 kernels (on by default; =0 keeps MMQ where a build has it, the native int8 kernels in the release builds)
export STRATA_HC_UPMIX=1      # the hyper-connection up projection with its epilogue
```

## 6. Engine flags

`--spec 2` is the best MTP window on this chip: 15.65 tok/s decode at a 4K prompt against 14.18 at `--spec 4` and
11.16 at `--spec 6` (greedy, 256 tokens, medians of three interleaved restarts). `--lookup-chain 4` adds +2.3% (3
of 3 pairs, byte-identical greedy answers) and setup's `--spec-min-p 0.5` is 4.5% slower here than the default;
`--mtp-q4` is neutral and `--mtp-window 4096` measured +2% at 32K in two pairs (weak). The raw runs are in the
results folder.

## 7. Measured

bench/bench_vs_llama.py, 256 tokens out, temperature 0 and 0.7, interleaved; each cell one round (medians need
more rounds - treat these as one-machine samples):

| arm | cell | prompt tok/s | decode tok/s | TTFT s |
| --- | --- | ---: | ---: | ---: |
| plain (no table, no opt-ins) | 4K | 90 | 13.1 | 44.9 |
| plain (no table, no opt-ins) | 32K | 90 | 13.1 | 351 |
| table + all opt-ins | 4K | 277 | 13.9 | 14.6 |
| table + WMMA set | 32K | 272 | 14.3 | 118 |

A context ladder on the shipping configuration (131K context, `--spec 2 --lookup-chain 4`) with fresh prompts from
this checkout's own documentation, 128 greedy tokens each: prefill holds ~310 tok/s to 32K (276.7 at 4K, 314.3 /
314.6 at 8K / 16K, 308.7 at 32K), then 258.2 at 64K, 215.5 at 96K and 198.5-221.4 at 128K across two runs - that is
the average over the full read, and the last ~14K tokens at 128K depth read at ~206 tok/s with the prefix cached.
Decode holds ~16 tok/s to 32K, then 12.1 at 64K and 9.8-9.9 at 96-128K (draft acceptance stays ~70%, so it is
context cost, not the drafter). Memory stays flat: 38.1 of 50 GiB GTT at 131K. Raw:
[docs/bench-results/2026-10-12-community-gfx1103](bench-results/2026-10-12-community-gfx1103/README.md).

## 7a. Inkling-2-Mini on the 780M

`strata-inkling` is a separate engine: none of the switches in sections 4 and 5, and not the hipBLASLt table, apply to it.
Every number in this section was measured on a Ryzen 7 255, Radeon 780M, 60 GB DDR5-5600, Fedora kernel 7.3.4,
`cwsr_enable=0`, the ROCm 10.1 image, Strata 0.2.23 (engine 0.1.70) built from this tree, Inkling-2-Mini SQ-20 v2, one slot,
drafting off unless a line says otherwise.

**One-token decode kernels.** On gfx1103 the engine uses these by itself (`STRATA_INK_DECODE_780M=0` turns them off, `=1`
turns them on for another HIP card, not measured there):

- decode attention runs the 3 query heads of each KV head in one block, so each key and value is read once, not 3 times;
- the expert gate/up kernel picks its codec once per block, at compile time, and does 4 rows per wave;
- the expert down kernel has its sizes at compile time and does 4 rows per wave;
- the unembed reads the hidden row into shared memory once; several rows (a check, several slots) read up to 8 rows at once.

The arithmetic is the same: the logits of a 3,000-token text of this repository, fed one token at a time, were byte-identical
to 0.2.23's. `strata-inkling --bench`, 128 tokens out, two rounds (tok/s):

| prompt | 0.2.23 | with the decode kernels |
| ---: | ---: | ---: |
| 2K | 10.3 / 10.3 | 11.2 / 11.3 |
| 32K | 7.1 / 7.1 | 9.4 / 9.4 |

The several-row unembed also fixed a repeatability problem: on this machine two launches of the general several-row kernel
(`k_unembed_softcap`) on the same inputs gave a different logit row about once in 1,500 to 15,000 rows (measured with SQ-15
on 0.2.22: five different dumps in ten reads of one prompt). With `k_unembed_softcap_rows_sk` the dumps were identical in
7 of 7 runs. For GGUF builds with IQ codecs the down kernel calls the IQ decoder instead of inlining it: inlined, it
pushed the kernel to 256 registers with 41 spilled (expert down 11.1 -> 18.5 ms a token).

**Reading prompts** (agents read long prompts). Three changes:

- **Bigger prompt batches** (opt-in). The engine reads a prompt in batches of at most 512 tokens on the 780M under Linux (a
  guard that keeps each GPU submission well under a second), so each expert gets about 32 tokens per batch and the grouped
  expert kernels' 128-token tiles run three quarters empty. `STRATA_INK_PREFILL_CHUNK=2048` together with the engine flag
  `--chunk 2048` reads 2,048 tokens per batch; the engine then flushes every 2 layer visits instead of 8, so a submission
  stays about as long as before.
- **Prompt attention** runs the 3 query heads of a KV head in one block, so each K / V tile is loaded once for the 3, and
  loads K tiles 8 values at a time and builds the transposed V tile from 4 keys x 4 dims per thread (one 8-byte store
  instead of four 2-byte ones). The same work per wave: the logits are byte-identical.
- **Prompt experts**: the grouped gate/up and down kernels fix the block's codec at compile time and, for SF4, S2_K, S3_K
  and S4_K, load the next step's token words and weight bytes into registers before the current step's matrix products
  and unpack them into a second shared-memory stage after them (one barrier per step instead of two). This changes the
  logits a little (another rounding of the same sums): fed in 512-token batches, a 3,000-token text of this repository
  was as far from the one-token step as before (mean KL 0.00211 both, top-1 98.2% before, 97.9% now).

The attention and expert kernels are on by default on gfx1103 (`STRATA_INK_PROMPT_780M=0` turns both off: then the
logits are byte-identical to 0.2.23's). `strata-inkling --bench`, 32 tokens out, two rounds (prompt tok/s):

| prompt | 0.2.23 kernels, 512-token batches | 780M prompt kernels | + 2,048-token batches |
| ---: | ---: | ---: | ---: |
| 8K | 260 / 263 | 291 / 295 | 354 / 358 |
| 32K | 224 / 225 | 265 / 268 | 322 / 322 |
| 128K | 140 | - | 219 |

Decode after the prompt did not change (10.3-10.4 at 8K, 8.3 at 32K). Not kept (measured slower or no faster): one
launch per codec, 512-thread expert blocks, the prompt attention with K and V in separate buffers and 2 barriers per
tile instead of 4. The 3-head attention kernel is at 256 registers with 6 spilled, so loading the next tile during the
current one does not fit; a kernel with 32 query rows per block would free them.

**8-bit trunk** (`STRATA_INK_TRUNK_I8=1`, opt-in, off by default). The one-token step reads 8-bit copies of the attention
projection and output weights (int8 with one fp16 scale per 32 values, made at load: about 0.65 GB more memory). The
prompt keeps BF16. A drafter's check reads the same copies with the one-token step's arithmetic per row (one pass over a
matrix for up to 4, 8 or 12 rows), so drafting keeps the 8-bit mode's text. A GGUF that stores these matrices (and its
unembed) as Q8_0 gives its own blocks unchanged instead of a copy re-quantized from the BF16 expansion. This changes the
output. Against the BF16 one-token step of SQ-20 v2, the same model fed one token at a time, 3,000 tokens of 4 texts of
this repository:

| compared with SQ-20 v2, BF16, one token at a time | mean KL | top-1 agreement | perplexity |
| --- | ---: | ---: | ---: |
| SQ-20 v2, `STRATA_INK_TRUNK_I8=1` | 0.0028-0.0052 | 96.7-98.6% | -0.14% to +0.07% |
| the prompt path (512-token batches, BF16), for scale | 0.0021 | 98.2% | +0.03% |
| SQ-15, `STRATA_INK_TRUNK_I8=1`, for scale | 0.012-0.019 | 94.2-97.0% | -0.26% to +0.68% |

`strata-inkling --bench`, 128 tokens out, two rounds (tok/s):

| prompt | BF16 trunk | `STRATA_INK_TRUNK_I8=1` |
| ---: | ---: | ---: |
| 2K | 11.3 / 11.4 | 13.3 / 13.4 |
| 32K | 9.4 / 9.4 | 10.7 / 10.6 |

With the switch unset the logits are byte-identical to the build without it (prompt and one-token). For a GGUF the gain
is larger, because the BF16 expansion is what the step reads otherwise: Unsloth UD-Q4_K_XL at a 2K prompt went from
11.1-11.3 to 14.2-14.3 tok/s with the file's own Q8_0 blocks (13.0-13.1 with re-quantized copies; measured on 0.2.22, 3
interleaved rounds, mean KL against the BF16 path 0.0031; that file is no longer on this machine).

**FP8 KV** (`--kv fp8`, opt-in) halves the memory of the KV cache. Two things made it slow here:

- **Reading prompts.** The prompt attention converted every FP8 key and value of the context to FP16 again for each block
  of 16 queries. Now one pass per layer visit converts the positions the batch reads into an FP16 copy
  (`k_kv_fp8_to_f16_dense`, the kernel's own conversion), and the FP16 prompt kernel with the 3 query heads of a KV head per
  block reads it through an identity page table. On with the 780M prompt kernels (`STRATA_INK_FP8_PREFILL_DENSE=0` keeps
  the old way). The copy takes 4 KB per position (about 1 GB at 256K).
- **Decode.** The FP8-to-float decode branched per byte, so a wave split. It is branch-free now, with the same value for
  all 256 bytes.

Both keep the values: the logits of a 3,000-token text were byte-identical to before with FP8 KV, in 512-token batches
and one token at a time (FP16 KV byte-identical too). FP8 KV against FP16 KV, one token at a time: mean KL 0.0040, top-1
97.6%, perplexity +0.21%.

`strata-inkling --bench`, 2,048-token prompt batches, 128 tokens out (64 at 128K), tok/s (prompt / decode):

| prompt | FP16 KV | FP8 KV before | FP8 KV now |
| ---: | ---: | ---: | ---: |
| 32K | 334 / 9.5 | 261 / 9.4, 264 / 9.4 | 333 / 9.7, 335 / 9.7 |
| 128K | 219 / 4.6 | 136 / 5.9 | 227 / 6.1 |

So with FP8 KV a long prompt now reads as fast as with FP16, and decode after a 128K prompt is a third faster than with
FP16 (it reads half the bytes), for half the KV memory.

**DFlash 2 drafting** (`--draft dflash2`). Measured first with `STRATA_INK_DFLASH2_PROF=1`
(SQ-20 v2, 8-bit trunk, short prompt): a plain step takes 72 ms, the draft 21 ms (0.3 of a step; 12.5 ms of it is the head
scoring 7 rows over the whole vocabulary), and a check grows by about 36 ms per row: 108 ms for 2 rows, 332 ms for 8 (4.6
plain steps). The window rule in the engine prices a check of 8 rows at 2.7 plain steps and does not count the draft, so on
prose it checked windows that cost more than they gave (prose 13.1-13.2 tok/s with DFlash 2 against 14.2-14.3 without). With
`STRATA_HIP_PROF=2` the check's extra time per row was almost all experts (about 29 of the 36 ms): the rows of a chain
pick mostly different experts. At a 16K context the attention adds about 12 ms per row, because each row reads the
whole KV cache again.

Three changes, on by default on gfx1103 (`STRATA_INK_CHECK_780M=0` / `STRATA_INK_DFLASH2_COST=0` turn them off; `=1` turns
them on for another HIP card, not measured there):

- **The window from measured times.** The engine times the draft, a plain step and the check of each size while it
  serves, per context length (below 8K, 32K, 96K and above). It checks a window only when its expected tokens per
  millisecond beat a plain step's. The drafter's confidences are scaled by how many of its drafts were accepted, for the
  process and, faster, for each request. A size measured fewer than 3 times is guessed a little low, so it gets tried again.
- **A backoff after drafts that do not pay.** Each slot keeps a running value of what a draft saved (in plain steps,
  the draft's own time counted). While it is negative the slot skips drafting for 2, 4, 8, up to 32 steps; a draft that
  pays after a skip halves the next one. `STRATA_INK_DFLASH2_BACKOFF=N` sets the longest skip (0: the fixed skips).
- **Check kernels that read shared data once.** The check runs the experts' (row, expert) pairs in expert order, so rows
  that share an expert read it from L2 (an 8-row check 332 -> 276 ms). Its attention reads each key once for 4 rows
  (`k3_flash_splitkv_part_gqa_rows`): every row keeps the one-token kernel's split and the same key order per wave, so
  its result is the one-token step's, bit for bit; only the loads are shared (an 8-row check at 16K 370 -> 320 ms).

The text is the same with drafting on and off: every greedy reply below had the same hash with DFlash 2 and without, also
with FP8 KV. Server, `reasoning_effort` none, 8-bit trunk, 2,048-token prompt batches, one request each after a warm-up
request (tok/s):

| request | drafting off | DFlash 2 before | DFlash 2 now |
| --- | ---: | ---: | ---: |
| short story (301 tokens) | 14.2-14.3 | 13.1 | 13.5-14.0 (4 runs) |
| code: an LRU cache class with tests (600) | 14.1 | 20.4 | 24.2 |
| list to JSON (444) | 14.1 | 22.6 | 27.1 |
| rename a variable in a function (522) | 13.6 | 21.2 | 25.3 |
| 60 KB of C++ (16K tokens), rewrite a function (500) | 12.0 | 13.4 | 15.9 |
| the same, explain the file (350) | 12.1 | 11.5 | 13.4 |
| 125 KB of C++ (over 32K tokens), rewrite a function (500) | 10.3 | 11.2 | 13.8 |

At temperature 0.6 (seed 1; the text then differs with drafting but comes from the same distribution): story
14.3 off / 13.9 now, code 14.1 / 24.5, JSON 14.1 / 27.2. With FP8 KV: code 14.0 / 24.4, JSON 14.0 / 26.8, the 16K
rewrite 12.1 / 14.6, greedy text again the same on and off.

Prose stays 2-5% below no drafting. With the drafter's context ingest switched off (`STRATA_INK_DFLASH2_NOINGEST=1`) prose
read 14.1 like no drafting (3 runs), so the loss is the ingest of every token into the drafter's context and the few
drafts it still tries. Tried and not kept: longer or earlier backoffs and a higher window margin (prose 13.8-14.1, code
22.9-24.4, all within run-to-run noise); the prompt attention kernel for the check (8 blocks for 12 CUs: an 8-row check at
16K 350 ms, a 2-row one 191 ms against 126); a check attention with position tiles (as fast as the exact one, but not the
one-token step's bits).

**What to use on a 780M**, from the numbers above: SQ-20 v2 with `STRATA_INK_TRUNK_I8=1`, `STRATA_INK_PREFILL_CHUNK=2048`
and `--chunk 2048`, and DFlash 2 (`--draft dflash2`) for code, edits and structured output; `--kv fp8` for long contexts.
SQ-15 decodes 15-20% faster, but its 8-bit mode is about 4 times as far from SQ-20 v2's BF16 step (mean KL 0.012-0.019
against 0.0028-0.0052). `tools/docker/gfx1103` builds an image that serves this way (`DRAFTING=dflash2`; `compose.yaml`
shows the other two as commented settings).

## 8. Not tested

- The TheRock-wheel install for gfx1103 (the hand build above is what was measured).
- The opt-in set beyond one round; KL of any bit-changing switch; other models; contexts past 131K.
- CUDA and SYCL were not built here (no toolchains on this box); the added gfx1103 macros are undefined for them.
- Reset stability looks good but is one machine: a 2 h 07 m soak (`terminal/tools/serve_load.py`, 924 requests) and the
  reset-prone combination from 7.10 (partial expert cache + `STRATA_IO_PREFETCH=1` + the adaptive tier) both ran
  with zero `amdgpu` resets in the kernel log. The known 780M issue ([DETAILS.md](DETAILS.md)) was seen on ROCm
  7.10; with `cwsr_enable=0` and this stack it did not reproduce.
