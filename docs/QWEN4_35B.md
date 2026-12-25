# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); the published GGUF needs three conversions first.  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

## 0. One engine (release 0.2.32; AMD release 0.2.34)

Owner decisions 2026-12-14 (NVIDIA, Intel Arc, Mac) and 2026-12-16 (AMD): every Qwen4-35B-A3B case runs on the main `strata` engine, and `strata-q4-lite` is in no package.

| Backend | Compact / Balanced / Ultra (`.strata`) | UD and GSQ-RCO GGUF builds |
|---|---|---|
| NVIDIA (CUDA) | main `strata`, always: the dense half is converted once at install, the routed experts run in place from the `.strata` file (the ones that do not fit the card stay in host RAM and run on the CPU pool). No rule about the card, the RAM, the file (v2 or v3), pictures or several requests at once. | `strata` |
| AMD (HIP) | main `strata`, always (0.2.34): every card class, one request or several (the main route's `--batch N`; the default stays one request, as strata-q4-lite's was). Loop on the AMD main route comes with its own gate. 0.2.33 moved only the gated classes (gfx12, gfx11 + gfx1151, gfx103) and kept strata-q4-lite for any other card, several requests and `STRATA_QWEN4_ON_MAIN=0`. | `strata` |
| Intel Arc (SYCL) | main `strata`, always, with pictures read by the package's CPU `strata-vision` (capability word `strata_vision`; an older 0.1.79 / 0.1.80 package has no reader: pictures off until the engine is updated) and no Loop. The tiers are listed after the UD builds, which stay the recommendation. | `strata` |
| Mac (Metal) | `strata` through the converted GGUF (unchanged) | `strata` |

- The switch in code is `qwen4_family.Q4LITE_BACKENDS = ()`; in packaging it is `package_engine.Q4LITE_PACKAGE_BACKENDS = ()` (a q4_lite package that contains `strata-q4-lite` is refused), and no build script builds it. A hip q4_lite package needs `MIN_RUNTIME` (0.1.84): an older Control keeps its older package.
- A saved run config that still names `strata-q4-lite` moves to the main engine by itself (first Load in the app, `strata models move-to-main`, `strata update`, or the server start itself: serve/qwen4_kind.move_before_start); nothing is downloaded for the move, and a start never runs strata-q4-lite (a move that cannot happen ends the start with one line).
  An installed engine older than the main route (no `strata_on_main` word) holds the move back and the Models page says "needs a newer engine".
- The default number of requests at once on NVIDIA is the fitted one (`qwen4_family.parallel_for`: the q4-lite rule's number for the card and context, at most 8, the batch window); on AMD it is one (`MAIN_PARALLEL_DEFAULT_ONE`). The person can ask for more (`--batch N`, see "Several requests at once on the main route" below). The rule's inputs are q4-lite's and are used as they are: the conservative side for the main route.
- `STRATA_QWEN4_ON_MAIN` is retired (0.2.34): no code reads it.

## 1. Build

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

## 2. The trunk view and the pack

The published file is `block_count` 41 (40 trunk + the in-file MTP block `blk.40`) and uses llama.cpp's merged
tensors.  Write the 40-block trunk view, then pack it:

```sh
python terminal/tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

python terminal/tools/iq_pack.py \
    --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
```

`qwen4_split_gguf.py` cuts `block_count`, `nextn_predict_layers`, `compress_ratios` and `recurrent_layers` to the
trunk and splits `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` along the output dimension in llama.cpp's
order.  A quantized row is self-contained, so the parts are byte-exact slices of the source - Q8_0/Q5_K/Q4_K/IQ4_XS
bytes are not re-quantized.  The PLE/engram table (`per_layer_token_embd.weight`, 11.5 GB, IQ4_NL) stays in the
original shard 2 and is read with `--ple-gguf`.

## 3. Run

```JSON
{
 "exe": "build-q4lite/strata",
 "args": ["--pack", "pack-trunk40",
          "--native", "qwen4-35b-a3b-trunk40.gguf",
          "--native-dense-gguf", "qwen4-35b-a3b-trunk40.gguf",
          "--ple-gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
          "--expert-profile", "expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "4096",
          "--max-context", "32768", "--kv", "fp16",
          "--spec", "2", "--vram-reserve-mib", "512"],
 "gpu": [1, 2, 3], "layer_split": "auto",
 "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_NO_ARENA_THP": "1"}
}
```

`--native-dense-gguf` must name the trunk view: with only `--native` the engine adds the `--ple-gguf` file to the
dense list as well, and every tensor it holds twice is refused as a duplicate.  `--ple-gguf` is **shard 2** (the
file that holds `per_layer_token_embd.weight`), not shard 1.

The expert profile is a uniform 40 x 256 ranking (the pack's table; `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`).

### A ranked profile for the q4_lite pack

The pack's table is uniform (every (layer, expert) pair of the 40 x 256 grid, interleaved across the layers), so on a
card that holds only part of the pairs the top of the ranking is arbitrary.  Rank it by routing frequency instead:
`--dump-routing FILE` writes every layer and position's routed ids and weights during one serve run, and
`tools/make_profile.py` turns the trace into a profile.

```sh
# 1. one serve run with --dump-routing trace.bin over a few prompts typical of your work (plus one long document)
# 2. traces first, the uniform table fills the rest; --base must be a 40 x 256 profile (the shipped
#    data/expert-profile.bin is 48 x 512 and is refused for a 40 x 256 model, so pass the pack's table)
python terminal/tools/make_profile.py trace.bin --reorder --base expert-profile.bin \
    --n-layer 40 --n-expert 256 --out expert-profile-ranked.bin
# 3. point --expert-profile at expert-profile-ranked.bin
```

Measured on one MI50 16 GB (ROCm 7.14, Qwen4-35B-A3B GSQ-RCO Q4_K_S, engine 0.1.94, `--expert-cache 10240` -> 7,363
slots of 11.32 GiB, `--kv int8 --kv-resident 4096`, `--prefill 4096`, `--spec 6`).  The trace held 153,560 records
(1,228,480 routed decisions, 9,980 distinct pairs, 11 MB):

| | uniform table | ranked profile |
| --- | ---: | ---: |
| trace decisions inside the top 7,363 ranked pairs | 71.7 % | 97.2 % |
| decode expert cache hit rate (the engine's per-request line) | 93.4-98.9 % | 99.1-99.5 % |
| short prompt, 300 tokens (runs 1 / 2) | 80.8 / 83.3 tok/s | 90.5 / 93.2 tok/s (+11-12 %) |
| 8K-token prompt | 1,157 tok/s | 1,122 tok/s (flat within run noise) |

The decode comparison is from the tuning session: the uniform arm ran with `--kv-resident 16384` (7,265 slots) and the
ranked arm with `--kv-resident 4096` (7,363 slots).  The coverage numbers are computed from the trace and the two
profiles (the share of routed decisions whose (layer, expert) pair sits in the first 7,363 pairs).

## 4. Measured

3x V100-PCIE-16GB, layer split 12/14/14 (0-11, 12-25, 26-39), `--kv fp16`, `--prefill 4096`, Q4_K_M.
`tools/strata_bench.py`, 2 runs, thinking off:

| Test | Result |
| --- | --- |
| chat decode (100 tokens) | 100.6-104.3 tok/s, first token 0.30-0.42 s |
| 4K prompt | 2,550-2,626 tok/s, first token 1.55-1.60 s |
| 16K prompt | 4,490-4,756 tok/s, first token 3.41-3.61 s |
| agent turn decode | 98.8 tok/s median, cache hit 70.7% |

Native context (`--max-context 1048576 --kv int8 --kv-resident 20480`): 1,048,576 cells live; a 1,035,830-token
prompt answered its needle correctly after reading 560,694 new tokens at 2,883 tok/s (475,136 reused), 110 tok/s
decode.  480,822-token prompt: 4,583 tok/s, 87 s.  94,518-token prompt: 6,327 tok/s, 15 s.  Pinned K/V for the full
context is 3.09 GiB.

Raw report: [2026-12-03-qwen4-35b-a3b-3x-v100](bench-results/2026-12-03-qwen4-35b-a3b-3x-v100/README.md).

## 5. Not yet

- **MTP drafting.** The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar is a 41-block `qwen4exp` file whose
  block uses `nextn.hc_head_down/up/norm`; the current runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The
  engine runs without it (`--spec 2` still gives lookup drafting; 2-5 drafts/check accepted on the probes above).
- **KV formats.** `--kv fp16|int8|fp8|k8v4|q4_0`. Only the 10 full-attention layers have a cache (2 KV heads x 256), so the cache is small: per token 20,480 B in fp16,
  10,560 B in int8 and fp8 (one fp16 scale per 64 values), 8,160 B in k8v4 (int8 K, rotated 4-bit V), 5,760 B in q4_0; at 32K tokens 0.62 / 0.32 / 0.32 / 0.25 / 0.18 GiB, at 256K 5.0 / 2.6 / 2.6 / 2.0 / 1.4 GiB.
  fp8 is E4M3 with the int8 pool layout (CUDA, builds with the q4_lite geometry). Measured on UD-Q4_K_XL (RTX A6000, 36 probes, KL against the fp16-KV run of the same engine):
  int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; the needle at 4K and 32K is found in every format; int8 prompt processing is the fastest (3,604 against 2,841 tok/s at 32K), decode is the same within noise.
  The recommended default for this path is int8.

## 6. Multi-GPU and parallel slots (all measured)

Every run is `--kv int8`, thinking off, GPUs 1-3 (GPU 0 stays on the production NAMD job), stock `strata_bench.py`
suite unless marked "concurrency" (8 simultaneous 128-token requests through `/v1/chat/completions`).

### Default suite, one request at a time (c=1), 256K context

| Cards | chat decode | 4K prompt | 16K prompt | agent decode |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s (1.61 s) | 4,083 tok/s (3.98 s) | 96.7 tok/s |
| 1x V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s | 81.0 tok/s |

Raw reports: [2x V100](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100/README.md),
[1x V100](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100/README.md).

### Parallel streams (3x V100)

| Config | Total KV | Per stream | Aggregate decode | Per stream |
| --- | ---: | ---: | ---: | ---: |
| 4 slots, 256K total | 262,144 | 65,536 | 166.6 tok/s | 47-72 tok/s |
| 8 slots, 256K total (mini) | 262,144 | 32,768 | 205.0 tok/s | 28-50 tok/s |
| 8 slots, 1M total | 1,048,576 | 131,072 | 200.2 tok/s | 24-51 tok/s |

The 8-slot 1M run keeps the K/V in 1.29 GiB of pinned RAM per slot (10.3 GiB total), the expert arena in
RAM, and lands at 10.2 / 11.5 / 13.1 GiB of the three cards' 16 GiB.  Two cards at the same 256K/8 slots:
218.5 tok/s aggregate, 13.9 / 14.5 GiB used.

### Several requests at once on the main route (`--batch N`, NVIDIA)

A tier that runs on the main `strata` engine (v3 Compact and Balanced where they do not fit the card, installed v2 files on NVIDIA) takes several chats at once with the engine's batch slots (`"parallel": N`, the Terminal's
`--parallel N`, the app's Concurrent requests; the server writes `--batch N`, up to 8 slots). The MTP drafter runs while one chat is active; with several, every chat decodes one token a step (`--batch-mtp` is opt-in and did not help
when every expert is in VRAM). Pictures work in any chat; the reader runs beside the slots. The slots' K/V is mapped on demand (the engine's default for `.strata` tiers since 0.1.80): before, every slot reserved the whole context
(1.55 GiB at 128K) and 4 chats on a 24 GB card ran at 17 tok/s each.

Measured 2026-12-14, RTX 4090 24 GB, Linux, v3 Compact, through the real server (`serve/server.py --engine strata`), greedy, thinking off, 200 tokens, N chats started together, prompts of about 1K and 8K tokens, three
repetitions after a warm-up one, medians. Aggregate tok/s includes reading the prompts; per-chat decode tok/s at the 1K prompt. The card held to 16 and 12 GB by a VRAM ballast.

| card | N | main, aggregate 1K / 8K | main, per chat | strata-q4-lite `--parallel N`, aggregate 1K / 8K | q4-lite, per chat |
|---|---|---|---|---|---|
| 24 GB | 2 | 182 / 89 | 117 | 170 / 84 | 105 |
| 24 GB | 3 | 218 / 94 | 96 | 214 / 98 | 88 |
| 24 GB | 4 | 239 / 95 | 80 | 245 / 103 | 79 |
| 16 GB | 2 | 145 / 76 | 95 | 120 / 46 | 80 |
| 16 GB | 3 | 163 / 62 | 73 | 123 / 40 | 58 |
| 16 GB | 4 | 181 / 82 | 64 | 120 / 36 | 45 |
| 12 GB | 2 | 106 / 63 | 71 | 51 / 15 | 40 |
| 12 GB | 3 | 117 / 66 | 54 | 56 / 16 | 28 |
| 12 GB | 4 | 122 / 66 | 42 | 43 / 13 | 15 |

Answers: with the whole experts in VRAM, three of four chats equal their solo answers under greedy decoding (the engine's `tools/batch_test.py`, 200 tokens, 4 slots and 2 slots); the fourth flips at token 7 in the batch window, also with
the old static slots at 2 slots. Where the experts do not fit the card, CPU and GPU round misses differently and a chat's tokens can differ from run to run.

## 7. 2M total KV across 8 streams (optimization pass)

Target: 8 slots x 262,144 cells = 2,097,152 total, int8 KV, KV pinned in RAM, prefill strong, decode good for
several users.  Config: `strata-qwen4-35b-a3b-2m-8s.json` (8 slots, `--kv int8 --kv-resident 20480
--prefill 2048 --no-prefill-borrow --vram-reserve-mib 256`, `STRATA_BATCH_DECODE_SHARE=2.0`, GPUs 1-3).

`--expert-cache auto` fits **all 10,240 profiled pairs** (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so
no expert misses are left to buy with VRAM; the free 2.4-4.5 GiB per card is prompt-path headroom.  Cards sit at
11.5 / 12.8 / 13.6 GiB of 16.

### Long decode (512 new tokens each)

| Streams | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 | 145-181 tok/s | 62-75 tok/s (one outlier at 42) |
| 8 | 224-250 tok/s | 35-58 tok/s |

c=4 is the per-stream sweet spot (62-75 tok/s, the 50-60 target at 256K context); c=8 trades per-stream for
aggregate throughput.

### One reader + writers (45K-token prompt while 3 streams decode)

The reader runs at ~5,900 tok/s (7.5 s for 44.6K tokens) and the writers fall to 9-33 tok/s during it (aggregate
28-65 across runs).  This is compute contention, not expert-cache thrash: every expert is resident.  Tried and
measured, none fixed it: `--batch-groups 2` (worse solo), `--prefill 8192` (same prompt speed, worse solo),
`STRATA_BATCH_DECODE_SHARE=2.0` + `--no-prefill-borrow` (no gain here).  Interleaving decode inside a prefill
chunk is the next engine change, not a flag.

## 8. Production profile for 8 concurrent users

`strata-qwen4-35b-a3b-2m-8s.json`: 8 slots x 262,144 (2M total), `--kv int8 --kv-resident 65536`,
`--prefill 2048`, `--no-prefill-borrow`, `STRATA_BATCH_DECODE_SHARE=2.0`, `--vram-reserve-mib 256`, GPUs 1-3.
All 10,240 expert pairs resident; cards at 11.8 / 13.1 / 15.1 GiB of 16.

| Workload (512-token decodes) | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 streams | 136-176 tok/s | 51-81 tok/s |
| 8 streams | 232-266 tok/s | 38-54 tok/s |

### The known limit: one reader beside writers

A 45K-token prompt read beside 3 decoding streams still slows the writers to 9-33 tok/s (reader ~5,900-6,000
tok/s).  Not a cache problem: every expert is resident.  Measured and rejected: `--batch-groups 2` (solo decode
-25%), `--batch-groups 1` (reader 2,061 tok/s, writers 4.5), `--prefill 512`/8192, decode-share 4.0,
`STRATA_BATCH_YIELD_CHUNKS=1`, and a server-side decode-aware BYIELD (the pipelined read, which is what
`--batch-groups > 1` uses, never yields by design; the non-pipelined path is ~3x slower end to end).

The fix is engine-level continuous batching: split a prefill piece into sub-pieces and run a decode window
between them *inside the pipeline*, with a token budget per step (the SGLang/vLLM chunked-prefill model), not a
timer outside it.  No engine change for this is shipped here; the measurements above are the baseline for it.

## 9. MTP draft layer (the published sidecar)

The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a full `blk.40` + `nextn.*` block, not Flash-Next's `fc_*`
layout.  `tools/mtp_qwen4_rt.py` converts it into a drafter runtime without engine changes:

- `nextn.eh_proj` `[2N, N]` is split into `fc_embedding` (columns 0..N-1, applied to `enorm(e)`) and `fc_hidden`
  (columns N..2N-1, per hc stream): `eh_proj·[e;h] = E·e + H·h`, which is what the runtime already computes.
- `hc_attn_*` / `hc_ffn_*` become `attn_hyper_connection.*` / `mlp_hyper_connection.*`; the sidecar's fused
  `down_inject` `[hc_dim, hc_lr+hc]` is split into the down matrix and the 4-row inject.
- `nextn.hc_head_*` becomes `hyper_connection_mixer.*`; `ffn_*_shexp` becomes `mlp.shared_expert.*`; the 256 Q8_0
  gate/up/down experts are sliced into the native `[gate | up | down]` blob (0.86 GB).

Run: `python terminal/tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt`, then
`--mtp mtp/rt --spec 4`.  The drafter is 1.96 GB of VRAM; with `STRATA_MTP_STAGE0=1` it sits on the first card.

Measured (standard suite, c=1, 256K ctx, int8; MTP vs no MTP):

| Cards | chat decode | agent decode | 4K prompt | 16K prompt |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 116.8 vs 101.7 tok/s (+15%) | 122.6 vs 96.7 (+27%) | 2,443 vs 2,548 | 3,794 vs 4,083 |
| 1x V100 | 82.7 vs 77.8 (+6%) | 102.5 vs 81.0 (+27%) | 2,406 vs 2,498 | 2,527 vs 2,606 |

Draft acceptance is 40.3% at `--spec 4` (129 drafts, 52 accepted in the smoke request).  Decode-heavy work wins;
long prompts pay a few percent for the verify windows.

Raw reports: [2x MTP](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100-mtp/README.md),
[1x MTP](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100-mtp/README.md).

### Explicit standalone MTP sidecars, manual BF16 fetch, and Dec 7 (`1207`) notes

- **Explicit standalone MTP sidecar between releases.**  To test or pin an updated or custom MTP checkpoint between Strata releases without editing pins, pass `--mtp-sidecar PATH` to `terminal/setup.py` or set `STRATA_QWEN4_MTP_SIDECAR=PATH` (a `--gguf-file mtp=PATH` is not a sidecar: the app passes the files its folder scan recognised that way).  Precedence is `--mtp off` > `--mtp-sidecar` > `STRATA_QWEN4_MTP_SIDECAR` > pinned default.  Supported inputs: a standalone `.gguf` sidecar (packed into `<prepared>/mtp-rt-sidecar` via `tools/qwen4_mtp_rt.py --experts native`), a standalone `.safetensors` MTP checkpoint (packed via `--experts q8_0`), an already-packed runtime folder containing `dense.bin` (used directly without modifying it), or a `.strata` MTP sidecar for `.strata` / Mac Metal builds.  Setup records `qwen4_mtp_sidecar` in the run config so automatic `strata drafting refresh` / `--refresh-draft-layer` never overwrites an explicit sidecar.
- **Manual BF16 MTP fetch, Unsloth `252c8a4e` pins, and in-place shard 1 graft.**  To pull only the 31 BF16 `mtp.*` tensors (`1,717,249,536 B`) from Qwen4-35B-A3B by HTTP range requests, pass `--family qwen4-35b-a3b` (or `--family qwen4`) to `terminal/tools/mtp_fetch.py`: `python terminal/tools/mtp_fetch.py fetch --family qwen4-35b-a3b --out <dir>` (omitting `--family`/`--repo` defaults to `Qwen/Qwen3.8-Flash-Next`).  Strata pins Unsloth's `252c8a4e` (`1207`) shard 1s and standalone MTP sidecar while continuing to accept earlier `85a51187` (`1204`) files without re-downloading, because `blk.0..39`, `output`, `token_embd`, all three PLE shard 2 files, and `mmproj-BF16.gguf` are byte-identical across both revisions.  For external tools that read `blk.40.*` inside an Unsloth shard 1 GGUF directly, Unsloth's `MTP/graft_mtp.py` patches only `blk.40.*` in place and verifies cleanly afterward; when pointing `strata launch --model-path` at a local Qwen4-35B-A3B GGUF, pass `--family qwen4-35b-a3b --model <QUANT>` alongside it.
- **Docker Compose note.**  When adding or changing a drafter mount (such as `/mtp`) in Docker Compose, recreate the container with `docker compose up -d` instead of `docker compose restart`: `restart` reuses the existing container and its original mounts.
- **Dec 7 (`1207`) `q4_0` packing & `--spec` note (RTX 5090 paired A/B, `UD-Q4_K_XL`, `--kv int8`, `--spec-min-p 0.5`).**  Packing `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` with `tools/qwen4_mtp_rt.py --experts q4_0` shrinks the MTP runtime from `923.4 MB` to `520.7 MB` (`-402.7 MB` VRAM, freeing space for `+193` resident experts on `UD-Q4_K_XL`, `+236` on `UD-IQ4_XS`, or `+291` on `UD-IQ3_XXS`) while running `+2.0%` faster at `T=0` (`848.7` vs `831.5 tok/s`, equal/higher acceptance `87.3%` vs `87.0%`).  Strata keeps `qwen4_fit.MTP_SPEC_DEFAULT = 3` globally because 12-24 GB cards can regress prose or code at `--spec 4`; on high-bandwidth 32 GB+ cards such as RTX 5090, `--spec 4` with `--spec-min-p 0.5` gained `+7.3%` at `T=0` (`777.0 -> 833.9 tok/s`, 6/6 workloads) and `+7.1%` at `T=0.6` (`693.6 -> 742.9 tok/s`).

## 10. Vision (picture reader) on the CPU, resident in RAM

Qwen4-35B-A3B ships `mmproj-BF16.gguf` (0.9 GB, `qwen3vl_merger`).  The reader that works with this model is the
0.2.25 own-tower `strata-vision` (no llama.cpp inside); the 0.1.59 `strata-vision` binary fails on the file's
`qwen4` tokenizer ("unknown pre-tokenizer type").  Build it from the source tree:

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

Run it on the CPU and keep it resident (no VRAM, no unload between pictures):

```json
"vision": {
  "exe": "build-vision/bin/strata-vision",
  "mmproj": "mmproj-BF16.gguf",
  "model": "qwen4-35b-a3b-trunk40.gguf",
  "gpu": false, "max_tokens": 300, "threads": 28
}
```

The server adds `--vision` to the engine's arguments when the section is present.  Verified with a four-quadrant
image: "Top-left: Red / Top-right: Green / Bottom-left: Blue / Bottom-right: Yellow", 1.0 s for encode + answer,
reader at 916 MB RSS, `images: true` in `/health`.

### Concurrent read + decode (`STRATA_PIPED_CONCURRENT=1`)

The engine's reader-thread path (`generate.cpp:21161`, documented in BATCHING.md) decodes while a prompt is being
read.  It was not on in the earlier runs; with it on:

| Mixed workload | Writers before | Writers now | Reader now |
| --- | ---: | ---: | ---: |
| 3 writers + one 45K read | 9-33 tok/s | **29-47 tok/s** | 4,442 tok/s (was 5,900) |
| 7 writers + one 45K read | 7-14 tok/s | **22-38 tok/s** | 4,260 tok/s (was 5,900) |

Solo throughput does not regress; the 8-stream 512-token decode reaches **277.7 tok/s aggregate** (best measured),
4 streams 132 tok/s at 53-72 per stream.  The trade is the reader: it reads about 25% slower while the slots
decode.  This is the zero-engine-change answer to "one user reading must not stop the others"; the offline
chunked-prefill work (a decode window between chunks) is only needed if the remaining gap matters.

## 11. Mixed-workload matrix, split balance, and DFlash2

All on the 2M/8-stream config (8 x 256K, int8, KV pinned, MTP, vision, `STRATA_PIPED_CONCURRENT=1`).  Writers
decode a forced 600-token counting prompt (no early EOS); readers send a unique ~45K-token prompt.

| Writers + readers | Writer tok/s each | Reader prompt tok/s |
| --- | ---: | ---: |
| 8 + 0 | **51.7-54.1** (407-412 aggregate steady; 317 on the first run after a restart) | - |
| 7 + 1 | 34.2-37.0 | 3,166 |
| 6 + 2 | 32.4-32.8 | 4,156 / 4,405 |
| 5 + 3 | 34.0-34.4 | 4,210 / 4,446 / 5,188 |
| 4 + 4 | 41.0-41.5 | 4,133-5,201 |

The 8-writer run is the target: **52-54 tok/s per stream at 256K context** (407-412 tok/s aggregate; warm runs).  Readers cost the writers throughput
(they share the cards), but with `STRATA_PIPED_CONCURRENT=1` no writer falls below ~32 tok/s.

**Split balance.** `--layer-split 12,28` (16 layers on CUDA1, 12 on the head card CUDA2) measured 389.9 tok/s
aggregate, 50.4-53.9 per stream - slightly *worse* than the automatic split's steady 407-412.  `--batch-mtp` is
refused on a layer split ("the pipelined groups run no slot drafts") and measured 315.7.  Both stay off.

**DFlash2.** The `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint (395M, 5 GQA layers, taps `[19,23,27,31,35]`, width 8,
Apache-2.0) packs with `tools/dflash2_pack.py`: 81 tensors, 405.4 MB (`--q4_0`) or 222.7 MB (`--q4_0 --q4_0-selector`),
taps carried in the pack and read by `df2.tap_layers()`.  Section 13 covers the opt-in NVIDIA support on both `strata`
(GGUF) and `strata-q4-lite` (`.strata`), the server keys, and the block-input tap; the numbers above on V100 (`sm_70`)
are raw decode without slot drafting.

## 12. 16 x 128K profile (more users, same aggregate KV)

16 slots x 131,072 = 2,097,152 cells total, `--kv int8 --kv-resident 20480`, 16K answer cap, vision off.
The win over the first 16-slot attempt is the **split and the prefill chunk**, not new engine code:

- split **12,28** (CUDA1 layers 12-27, CUDA2 28-39 + head) instead of auto: every stage's expert cache now
  holds all of its pairs (4,096 / 3,072), 16 writers **477.4 tok/s aggregate, 30.6-33.4 per stream** (auto was
  435.9 / 28-30; `--batch-groups 4` was 413.0; prefill 4096 was 425.0; prefill 8192 + kv-resident 65536 was 162.3).
- prefill 2048 stays the best chunk at this slot count.

**Prefill (unique 32K prompts, 8 concurrent):** 5,464-5,817 tok/s per stream, **5,238 tok/s overall**.
**16 streams x ~45.7K-token prompts (64K-context profile):** **5,214 tok/s aggregate prefill**, then **39.4-46.4
tok/s decode per stream (one 88.3 outlier) = 751 tok/s aggregate decode** for 128-token answers.
A fixed prompt sent from 8 streams returns byte-identical answers (conversation-cache hits make its measured
prefill number meaningless, so only the equality is reported).

### 16-slot mix matrix (128K slots, split 12,28, prefill 2048)

Writers force 600-token decodes; readers send unique ~45K prompts. Per-stream figures are each request's own engine
timings.

| Writers + readers | Writer tok/s each | Reader tok/s each |
| --- | ---: | ---: |
| 16 + 0 | 30.6-33.4 | - |
| 15 + 1 | 28.9-33.6 | 4,051 |
| 14 + 2 | 23.5-34.5 | 3,849-3,994 |
| 8 + 8 | **35.1-35.9** | 5,180-6,120 |
| 4 + 12 | **78.2-80.1** | 5,852-6,296 |

The even mix is the best writer experience: eight readers prefilling serially while eight slots decode costs the
writers nothing (35+ tok/s each, above the all-decode 30.6-33.4), and every reader still reads at 5.2-6.1K tok/s.
Fewer writers buy much faster per-stream decode (4+12: 78-80 tok/s). This is the profile to optimize for.

## 13. DFlash2 through the server: opt-in NVIDIA drafting, config-chosen packs, and the Qwen4 tap

**Built-in opt-in support on NVIDIA (`sm_75+`).**  MTP remains the `Auto` default for Qwen4-35B-A3B everywhere; on
NVIDIA GPUs (`sm_75+`, Turing through Blackwell and DGX Spark `sm_121`) users can opt into **DFlash2** in the app's
Drafting menu (`"drafting": "dflash2"` in the run config, or `strata drafting fetch` / `strata launch --drafting dflash2`).
Control pins `RadixArk/Qwen4-35B-A3B-Dflash2` at revision `e2d573467f835d61d460885e34eb2b0fdd52f187` (Apache-2.0),
verifies the SHA-256 of `config.json` and `model.safetensors`, packs `qwen4-35b-a3b-dflash2.q4_0.pack` (405.4 MB, 81
tensors) and converts its selector codebooks locally to `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (222.7 MB) with a `.ok`
marker under `<data_dir>/dflash2/` (separate from Flash-Next's pack files so both families coexist in one data folder).

Both NVIDIA Qwen4 engine programs run the pack natively when DFlash2 is selected (and remain byte-identical to `0.1.76`
when DFlash2 is not selected):

- **`strata` (GGUF builds: Unsloth `UD-*` and ISTA-DASLab `GSQ-RCO-*`):** `Dflash2Drafter::load` (`engine/src/core/dflash2.cpp`)
  and the CUDA DFlash2 kernels (`engine/src/kernels/cuda/dflash2.cu`) support the Qwen4 geometry (`NH=16, NKV=2, HD=128,
  hidden=2048`, 512-wide GEMM tiles, `sm_75+`), defaulting to `--spec 6 --draft-conf 0.35` (measured best across `sm_120`,
  `sm_89`, and 12 GB `sm_86`), including per-slot drafting under `--batch N` and narrower-window retry when a wide verify
  window runs out of VRAM.
- **`strata-q4-lite` (`.strata` builds: `Compact`, `Balanced`, `Ultra`):** `Q4Dflash2` (`engine/src/q4lite/q4_dflash2_bw.cu`)
  reports `dflash2=1` in `strata-q4-lite --features` on CUDA, runs on `sm_75+` without `STRATA_NV_Q4`, defaults to
  `--spec 5 --draft-conf 0.5`, streams tokens after every draft/verify round (`--serve`), honours `STOP` per round, drafts
  both greedy and sampled chat requests, sizes the VRAM reserve before expert placement, and falls back cleanly to MTP (or
  plain decode) with one log line if the pack is missing/damaged or if `--parallel > 1` is explicitly requested.

On a 32 GB Intel Arc Pro B70, Control uses `strata-q4-lite` by default for Compact, Balanced and Ultra. For new setups on Intel Arc, Control selects the main SYCL engine automatically only if the tier exceeds VRAM, **Read pictures** is off, there is enough system RAM and the package supports `strata_on_main`.

To use the main SYCL engine on the B70, turn off **Read pictures**, set **Concurrent requests** to 1 and set `STRATA_QWEN4_ON_MAIN=1` before starting Control.
On Battlemage, select DFlash2 with an explicit pack and draft vocabulary in the run config. Leave the width unset to use six positions and confidence 0.35.

AMD (`hip`), Mac (`metal`), and pre-Turing NVIDIA (`sm_70` V100) are not offered Qwen4 DFlash2 in the
UI and fall back cleanly to MTP if a config requests it.

**Custom config-chosen packs.**  The server also takes a run config's own drafter (`strata_control/drafting.py`):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap in the engine.**  A pinned Flash-Next pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  Both `strata` (`core/tap_plan.hpp`) and `strata-q4-lite`
(`q4_dflash2_bw.cu`) support `--draft-tap output|block-input`: Flash-Next keeps `output`, and Qwen4 DFlash2 uses
`block-input` (capturing the post-HC-mix block input of layer `target + 1`).  The Metal engine refuses the flag
(its window writes output taps only).

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. ISTA-DAS GSQ-RCO files (IQ2_S, IQ3_XXS, IQ3_S, Q2_K_XL)

[ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) GSQ-RCO GGUFs of Qwen4-35B-A3B (Apache-2.0, IST Austria) are
ordinary GGUFs that give every tensor its own type: GSQ quantizes each tensor, RCO picks the type per tensor under a size budget.  The files
are made with GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)); the
model card asks users to cite both.  Strata offers all four sizes on NVIDIA (CUDA), AMD (HIP) and Intel Arc (SYCL). IQ2_S, IQ3_XXS and IQ3_S are hardware-checked on NVIDIA and AMD; Q2_K_XL has been
hardware-run by a user on CUDA (RTX 5070 Ti, Blackwell sm_120, engine 0.1.79) - its routed types are covered by the same source files as the IQ1_S gate/up and IQ2 downs - with no AMD run yet:

| File | bpw | Size | Routed gate/up types (40 layers) | Routed down types (40 layers) |
| --- | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 2.75 | 13.39 GB | IQ1_S 3, IQ1_M 3, IQ2_XXS 15, IQ2_XS 9, IQ2_S 3, IQ3_S 7 | IQ2_XXS 3, IQ2_XS 10, IQ2_S 9, IQ3_XXS 2, IQ3_S 16 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 3.25 | 15.54 GB | IQ1_M 1, IQ2_XXS 5, IQ2_XS 4, IQ2_S 9, IQ3_XXS 3, IQ3_S 18 | IQ2_XXS 1, IQ2_XS 1, IQ2_S 4, IQ3_XXS 4, IQ3_S 30 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 3.50 | 16.61 GB | IQ1_M 1, IQ2_XXS 2, IQ2_XS 1, IQ2_S 2, IQ3_XXS 7, IQ3_S 27 | IQ2_S 1, IQ3_XXS 2, IQ3_S 37 |
| `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` | 3.00 | 14.46 GB | IQ1_S 1, IQ2_XXS 9, IQ2_XS 8, IQ2_S 11, IQ3_S 10, IQ3_XXS 1, Q4_K 1 | IQ3_S 24, IQ2_XXS 3, IQ2_S 6, IQ3_XXS 3, IQ1_S 1, IQ2_XS 3, Q4_K 1 |

Gate and up always share a type in a layer.  The attention and shared-expert tensors are IQ4_XS / Q4_K / Q5_K / Q6_K / Q8_0, the token embedding is
BF16.  The file's "second shard" is the n-gram table, which the model card stores once in `ngram/` (BF16 40.96 GB or Q8_0 21.76 GB); the Q8_0
table is the same file Control already uses as the PLE table of the Q6/Q8 quants, so it is passed with `--ple-gguf` like the other GGUF builds.

**What the engine needs.**  The IQ2_XXS / IQ2_XS / IQ2_S down experts (`STRATA_D_FMTS`, #7896 and community #8051's tests) and the IQ1_S gate/up
kernels (#8365) are in the shared CUDA/HIP source, so one source serves both vendors; the parity tests at the files' shape (n_embd 2048, expert
FF 512, every gate/up x down pair of the two files) are `native_expert_parity_q4ista_*`, `native_grouped_parity`, `iq_multi_parity`,
`native_expert_down_ref_test`.  Nothing about Metal or SYCL: their kernel lists lack these types, so Control does not offer the builds there.
An engine without IQ1_S expert kernels can still read the IQ2_S file if `qwen4_split_gguf.py --iq1s-as-iq1m` writes the six IQ1_S tensors as
IQ1_M with the same values (opt-in, #8498; the shipped engine needs no flag).

**Preparing them** is the steps of section 2: the trunk view (`qwen4_split_gguf.py`, the MTP block `blk.40` is left out), `iq_pack.py --compat-bf16`,
the uniform 40 x 256 expert profile.  Control does this at install for the builds `GSQ-RCO-IQ2_S`, `GSQ-RCO-IQ3_XXS` and `GSQ-RCO-IQ3_S` (and the abliterated versions below).

**The draft layer is in the file.**  `blk.40` (Q4_K matrices, F32 norms, 0.49 GB) is the MTP block of the base model and is the same in all three files.
Control packs it with `python terminal/tools/qwen4_mtp_rt.py --gguf <file> --out mtp-rt-blk40 --experts native` and copies `terminal/data/draft_vocab.bin`
beside it: no sidecar download, about 0.5 GB on disk and 545 to 576 MiB of VRAM.  The start line is `--mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5`.

**Measured** (R9700 32 GB, gfx1201, all 10,240 experts in VRAM, `--kv fp16`, `--spec 3`; community report
[bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco](bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md),
rik150188 / AI Run Lab, #8499; median short-chat decode, tok/s, with the drafter from the file; the card also drove a desktop):

| File | No MTP | MTP, `--spec 3` | Engine VRAM, no MTP / MTP |
| --- | ---: | ---: | --- |
| IQ2_S | 85.9 | 128.9 | 13,170 / 13,892 MiB |
| IQ3_XXS | 84.6 | 120.5 | 15,170 / 15,932 MiB |

The text at temperature 0 was byte-identical with and without MTP in every start of that report.  We repeated it on an idle R9700 with the files and
Control's own run config (`--kv int8`, 32K context, drafter packed from `blk.40`; one start per row, so read the numbers as a check, not a benchmark):

| File | Variant | code / prose decode | 951-token prompt, decode | 15,675-token prompt, decode | Drafts accepted |
| --- | --- | --- | --- | --- | ---: |
| IQ2_S | no MTP (lookup drafts only) | 92.1 / 87.5 | 112.6 | 95.1 | 61% |
| IQ2_S | `--spec 3` (Control's default) | 153.7 / 130.4 | 149.6 | 126.5 | 81% |
| IQ3_XXS | no MTP | 88.6 / 85.3 | 112.0 | 91.1 | 57% |
| IQ3_XXS | `--spec 3` | 148.8 / 126.8 | 145.0 | 124.9 | 79% |

Every variant (no MTP, `--spec 2`, 3, 4 on IQ2_S; no MTP and 3 on IQ3_XXS) returned the same text on all 8 requests.  `--spec` on IQ2_S: 2 was
clearly slower (code / prose 146.5 / 124.8, 951-token prompt 145.9), 3 and 4 were level (153.7 / 130.4 and 154.1 / 127.3; prompt decode 149.6 / 126.5
against 153.2 / 124.8).  Section 9 above says `--spec 4` (measured on V100 with the 1.96 GB sidecar); Control's default for a Qwen4 GGUF with MTP is
`--spec 3`, which #8499 found best of 2, 3 and 4 on one R9700.  Both numbers stand as measured; the default is unchanged.

**IQ3_S and the switches tuned on Flash-Next's IQ3_S** (2026-12-07; R9700 gfx1201 and RTX 5090 sm_120, Control's run config, `--spec 3`, one start per row unless "pairs").
`GSQ-RCO-IQ3_S` (3.50 bpw, 16.61 GB, gate/up IQ3_S 27 of 40 layers, down IQ3_S 37) runs on both cards with the same kernels as the other two; its
types are a subset of what the 35 parity pairs already cover.  Decode tok/s, code / prose / 951-token prompt / 15,968-token prompt:

| Card | File | No MTP | `--spec 3` | `--spec 3` + `STRATA_SPEC_COST=1` (pairs) |
| --- | --- | --- | --- | --- |
| R9700 | IQ3_S | 85.4 / 83.2 / 110.3 / 91.5 | 145.9 / 127.4 / 143.4 / 119.7 | 146.3 / 129.7 / 150.0 / 121.4 (5 pairs: +0.5 / +2.4 / +4.9 / +1.6 %, every pair up) |
| R9700 | IQ2_S | 92.1 / 87.5 / 112.6 / 95.1 | 153.8 / 130.3 / 150.5 / 125.3 | 157.5 / 135.1 / 154.2 / 124.2 (3 pairs: +2.4 / +3.7 / +2.5 / -0.9 %) |
| R9700 | IQ3_XXS | 88.6 / 85.3 / 112.0 / 91.1 | 148.8 / 126.7 / 144.3 / 128.9 | 147.6 / 132.2 / 142.0 / 127.8 (5 pairs: -0.8 / +4.3 / -1.6 / -0.9 %: mixed) |
| 5090 | IQ3_S | 308.6 / 302.1 / 403.8 / 352.4 | 504.4 / 433.6 / 528.1 / 495.1 | 514.4 / 439.5 / 564.3 / 502.6 (5 pairs: +2.1 / +1.5 / +3.8 / +2.7 %) |
| 5090 | IQ2_S | 337.9 / 322.2 / 417.7 / 397.5 | 540.9 / 437.6 / 590.3 / 511.4 | 552.4 / 453.2 / 586.5 / 543.2 (3 pairs: +3.3 / +3.6 / +2.2 / +6.2 %) |
| 5090 | IQ3_XXS | 310.6 / 304.8 / 416.9 / 363.7 | 520.9 / 449.7 / 563.2 / 508.1 | 515.4 / 448.5 / 582.3 / 533.4 (5 pairs: -0.3 / +0.4 / -0.6 / +2.4 %: mixed) |

The text was identical with and without MTP on all 8 requests for all three files on both cards.  Which of Flash-Next's IQ3_S switches does the Qwen4 build already have, and
which are worth turning on for these files:

- The NVIDIA tables (sm_86 / 89 / 120) were tuned on IQ3_S and apply to the q4_lite build as they are: turning two of them off on the 5090 costs -4% to -9% (`STRATA_EXP_MODE=0`) and
  -9% to -10% (`STRATA_SIDE_MIXER=0`) decode on IQ3_S.
- Switches screened on top of the defaults (IQ3_S, text identical, one start each against two base starts that agreed within 0.5%) that gave nothing: on the R9700 `STRATA_EXP_MODE=8`,
  `STRATA_GU_SWIGLU`, `STRATA_HC_UPMIX`, `STRATA_EXPERT_V2`, `STRATA_PF_FUSED`, `STRATA_QFUSE`, `STRATA_Q80_ROWS1`, `STRATA_B6_MMVQ_ROWS`, `STRATA_GR_UP75`, `STRATA_QSA_ROWS`
  (and `STRATA_LFUSE` -3%, `STRATA_SIDE_MIXER=2` -63%, `STRATA_ATTN_DAILY` slower prompt reading); on the 5090 `STRATA_GU_SWIGLU`, `STRATA_GR_UP75`, `STRATA_ATTN_DAILY`,
  `STRATA_QSA_ROWS`, `STRATA_B6_MMVQ_ROWS`, `STRATA_PF_FUSED`.
- `STRATA_SPEC_COST=1` (the cost-aware MTP window, Flash-Next's +4.7% on GB10) is the one that pays: it only changes which drafts are tried, every draft is still verified, and the
  text was identical in all 10 starts of each pair run.  Control writes it into the run config of `GSQ-RCO-IQ2_S` and `GSQ-RCO-IQ3_S` only (IQ3_XXS measured mixed on both cards; the UD
  builds and the `.strata` builds are untouched).
- `--prefill 8192` (Control uses 4096): 15,968-token prompt reading 3,116 -> 4,184 tok/s on the R9700 and +8% on the 5090, but on the 5090 the answer to the long prompt changed
  (a different chunking rounds differently), so it stays an opt-in and Control keeps 4096.  `--prefill 2048` is slower and also changed the long answer; `--kv fp16` changed several
  answers and is slower to read prompts than int8.
- Not taken from open PRs, see the lane notes: #8517 (SWAR sign decode and sub-16 / sub-8 kernels: int-0176 already carries the sub-16 kernels and it touches every build's default
  kernels), #7353 (HIP wave32 decode: 10 conflicts, default HIP path), #8518 / #8473 / #8401 (CUDA prefill kernels: conflicts, or already in as `iq_down_format`).

### Abliterated (uncensored) versions by SC117

[SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) (Apache-2.0) is
ISTA-DASLab's IQ3_XXS and IQ2_S with fewer refusals. Only 78 tensors in layers 8 to 33 are changed. Every other tensor, the draft layer `blk.40`
included, is byte-identical to ISTA's file, and the files are the same size. So Strata prepares and runs them exactly like the ISTA builds above.

| Build | File | Size |
| --- | --- | ---: |
| `GSQ-RCO-IQ3_XXS-abliterated` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf` | 15.54 GB |
| `GSQ-RCO-IQ2_S-abliterated` | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf` | 13.39 GB |

The second file (the PLE table) and the picture reader are the same Unsloth files the ISTA builds use. The app lists them as
"GSQ-RCO-IQ3_XXS uncensored (SC117 GGUF)" and "GSQ-RCO-IQ2_S uncensored (SC117 GGUF)". Pick one by name; Strata never
recommends it by itself:

```sh
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS-abliterated
```

**Measured** by a community tester, not by us (issue #9237, RTX 4080 SUPER, IQ3_XXS, set up as a custom build): refusals on 24 gray-area
prompts went from 14 to 1 with thinking off, a 45-task quality check scored 135/135 like ISTA's file, and the speed was the same.

## 15. EXACT by default on a Strix Halo and an RX 7900 (the .strata builds)

The Compact, Balanced and Ultra builds (strata-q4-lite, HIP, engine 0.1.76 or newer) start with the engine's EXACT form on two cards. The Control sets the switches in the engine's environment at every start; the engine itself stays opt-in for a bare command line.

| Card | What the start sets |
|---|---|
| Ryzen AI Max (Radeon 8060S, gfx1151, 40 CUs / 20 WGPs, integrated; an 8050S or 8040S is not matched) | `STRATA_HALO_Q4=1` and `STRATA_HALO_Q4_EXACT=1` |
| Radeon RX 7900 XT / XTX / GRE (discrete gfx1100) | `STRATA_RDNA23=1` and `STRATA_RDNA23_EXACT=1` (the engine's own card guard then takes the RX 7900 XT it was measured on and runs every other card as before) |
| RX 7800 / 7700 / 7600 (gfx1101 / gfx1102), RX 6000, RX 9000, NVIDIA, Apple, Intel, a PC with a mixed set of Radeons | nothing |

EXACT gives the same greedy answers and golden top-1 / KL inside the band as the engine without it. Measured on the Strix Halo against the released 0.1.75.1 engine (Compact, Balanced, Ultra, 3 interleaved pairs): decode +15 to +16 %, MTP (`--spec 2`) +19 to +21 %, prompt +9 to +11 %, answers and logits byte-identical, 11 GB less RAM at the start. `--spec 4` to `8` is new with the switch and its MTP output is not guaranteed identical to plain decode. The FAST form (lossy parts: prompt x2) stays an opt-in: `STRATA_HALO_Q4=1` without `STRATA_HALO_Q4_EXACT`.

Turning it off: put `STRATA_HALO_Q4=0` (Strix Halo) or `STRATA_RDNA23=0` (RX 7900) in the run config's `env` section or in the environment of the Control. A value of your own for either name of a pair, whatever it is, is kept and the Control adds nothing to that pair. The GGUF builds (Unsloth UD, GSQ-RCO) get no default.
## 16. AtomicChat Uncensored v6 (CUDA, opt-in)

Choose a build explicitly, for example `strata launch --family qwen4-35b-a3b --model AD-Uncensored-IQ3_S`.
The first file comes from [AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/c2fc3f679f1b67e461fb304a25985f73804dfbf5).
Strata uses its existing Unsloth word tables. IQ2_XXS, IQ2_XS and IQ3_S use IQ4_NL, IQ4_XS, Q4_K_M and Q5_K_M use Q5_1, and Q6_K and Q8_0 use Q8_0.
The table differs from the original second file for the first five builds, so generated text can differ. The default recommendation stays the same.
## 17. Optional four-column projection on Strix Halo (HIP, GGUF)

For a `q4_lite` build with `-DSTRATA_HALO_Q4_BUILD=ON`, set `STRATA_HALO_Q4=1` and
`STRATA_HALO_Q4_INJECT_EXACT=1` in the engine environment to try a narrower kernel during prefill.
This second switch defaults to off, independently of `STRATA_HALO_Q4_EXACT`. Unset it or use `0` to return to the usual path.

The kernel follows the three-way reduction order observed with rocBLAS `5.5.0.cd957402` on the integrated
40-CU Radeon 8060S. Every visible device must be a Strix Halo, even in builds that also include Strix Point (gfx1150).
The kernel only handles a separate BF16 hyper-connection injection with 8,192 inputs, four outputs,
1–4,096 rows and row stride 8,192 or 8,256. Other library versions, fused projections and supported hipBLASLt
selections keep their existing paths.

Mode `1` compares all four FP32 outputs per row with the library on first use and whenever the row count or stride
changes. Mode `2` repeats that check on every eligible call and is for diagnosis. Look for `halo_inject_check`
in stderr. A bit mismatch disables the kernel for that GEMM instance and reruns the current projection through
the library. A successful shape check covers only the inputs checked. Both modes leave decoding alone.

For SYCL GGUF tuning, see [Qwen4-35B-A3B GGUF on Battlemage](INTEL.md#qwen4-35b-a3b-gguf-on-battlemage).
