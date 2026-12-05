# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); the published GGUF needs three conversions first.  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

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

On one RTX 30xx card (q4_lite build), a server of 2 or more slots takes no PCIe share and plans its VRAM expert hits on the GPU; the rare missed experts run on the CPU. `STRATA_BATCH_DEVICE_HITS=0` restores the share. RTX 3090 at 350 W, 8 slots x 32K, UD-IQ4_XS, MTP, greedy, aggregate tok/s, median of 4 (2 ABBA holds): c1 202.1 -> 216.0 (+6.9%), c2 243.4 -> 259.0 (+6.4%), c4 347.5 -> 360.4 (+3.7%), c8 398.8 -> 406.1 (+1.8%). Not bitwise against the share; no loops in either arm.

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

**DFlash2.** The RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint (395M, 5 GQA layers, taps [19,23,27,31,35], width 8)
packs with the existing `terminal/tools/dflash2_pack.py`: 81 tensors, 539.4 MB, taps carried in the pack and read by
`df2.tap_layers()`.  Section 13 has the server keys, the corrected block-input tap and the engine geometry port
(landed opt-in, with its measurements); the numbers above are raw decode, no slot drafting.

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

## 13. DFlash2 through the server: a config-chosen pack, the Qwen4 tap, and the geometry port

Since this section was first written the server takes a run config's own drafter (strata_control/drafting.py):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap is the one thing that had to change in the engine.**  A pinned pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  The CUDA/HIP verifier now has `--draft-tap output|block-input`
(core/tap_plan.hpp): the default keeps the measured Flash-Next tap exactly, and block-input takes that tensor from
the verifier's `mixed` buffer of layer `target + 1` and shifts the layer split's per-stage share and slot0 with it.
The Metal engine refuses the flag (its window writes output taps only).

**The Qwen4 geometry port (q4_lite builds).**  `Dflash2Drafter::load` checks the pack against the build:
Flash-Next (32 heads, 8 K/V heads, hidden 2560) on the default geometry, Qwen4 (16 heads, hidden 2048) on q4_lite,
and the engine checks that the drafter's hidden width is the model's.  The attention kernels keep 4 query heads per
K/V head: `terminal/tools/dflash2_pack.py` repeats each of the checkpoint's 2 K/V heads (k_proj / v_proj rows, order
kv0 kv0 kv1 kv1) and writes `kv_heads 4` and `kv_dup 2` (so query head h still meets real K/V head h / 8), and the
kernels' query row width is `kDf2Nh` (16 on q4_lite, 32 otherwise).  The convolution offsets and the ring log's row
(N codes + N/32 scales) come from the pack's width.  A lookup window longer than the 8-row block (the 16-token
windows of section 14) enters the drafter as context first, then the newest 8 rows draft.  The Flash-Next build's
kernels and checks are unchanged.  The pack: 545 MB (Q8_0), 629 MiB of VRAM with its buffers, no MTP layer loaded
(`--draft-fallback none`), so the 10,240 expert slots stay as they are.

Opt-in: `--draft dflash2 --draft-model PACK --draft-tap block-input` (or the run config keys above); the lookup
defaults of section 14 apply with it too (not with `--draft auto`).  Home 3090 at 350 W, greedy, 512 tokens, one
binary, median of 3 with alternating arm order, against the MTP defaults:

| Row | MTP | DFlash2 | Change | DFlash2 tokens / round |
| --- | ---: | ---: | ---: | ---: |
| code from scratch | 291.7 | **335.5** | +15.0% | 3.07 (MTP 2.45) |
| prose | 242.9 | **257.8** | +6.1% | 2.13 (MTP 1.81) |
| rename edit | 528.5 | **539.8** | +2.1% | 12.63 (MTP 11.77) |
| refactor edit | **419.9** | 386.8 | -7.9% | 5.33 (MTP 6.13) |

DFlash2's outputs were the same in all three runs of every row; the rename edit's equals the MTP's (and plain decode's).
Through the server (Strata's own `bench run`, temperature 1.0, thinking prompts, rented 3090 at 320 W, n = 3, the run
config keys above): decode 267.8 / 224.3 / 228.1 -> 296.9 / 267.0 / 263.1 tok/s (short / 4K / 16K prompts), prompt
speed unchanged, a 75K-token request served at `--vram-reserve-mib 64`.  The server starts DFlash2 with its own window rule
(`--spec 6 --draft-conf 0.35`, strata_control/drafting.py); the CLI's greedy best (`--spec 4`, min-p 0.50) measured lower there
under sampling (254.4 / 235.5 / 231.1), so the server's rule stays.  That reserve needs the prefill fix f1ac746a6
(the int8 experts' activations planned with the prompt buffers): without it a long prompt can end with "prefill: int8
experts: no memory for the activations", with or without DFlash2.

The refactor row loses on DFlash2's own text, and the cause is the text, not the drafter: DFlash2's greedy output words one passage differently (a near-tie the
different window sizes settle the other way), and that wording copies less from the prompt.  On the same text
(`--spec-follow`) DFlash2 is ahead on both wordings: 412.3 -> 418.9 on the MTP's text, 371.6 -> 381.9 on its own.
Windows wider than the MTP's 4 lose (window of 8: more tokens per round, fewer tokens per second, the verify cost of
the wider window), so `--spec` stays 4.  Drafting costs 1.05 ms a round.  Quality: `tools/quant_quality.py` gives the
same file byte for byte as the MTP's drafted read (KL 0.04507, p99 0.782, top-1 93.45%, perplexity 6.343 vs 6.373):
the teacher-forced read does not depend on the drafter.  Greedy outputs of the four rows: no loops (distinct 4-grams
0.857 / 0.992 / 0.923 / 0.974 for code / prose / rename / refactor, MTP 0.878 / 1.000 / 0.923 / 0.971; the longest
repeated stretch 10 tokens, MTP 9).  Drafted output may differ from plain decode and between drafters; plain decode is
deterministic and untouched.

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. Draft defaults on sm_86 (16-row build): lookup windows of 16, long matches, MTP min-p 0.50

On the Qwen4 shape the CUDA build now holds 16-row verify windows by default (`STRATA_WINDOW_MAX_T` auto = 16 for
`q4_lite`; ~6 MiB of VRAM and +3 MB of binary, all 10,240 expert slots kept on a 24 GB card).  When every visible card is
compute capability 8.6 (`STRATA_SM86_PERF=0` keeps them off), and a flag is not given:

| Flag | Default | Why |
| --- | --- | --- |
| `--lookup-max-t` / `--lookup-sizes` | `16` / `8,16` | prompt-lookup windows of 8 or 16 tokens beside the MTP's (copy-heavy edits) |
| `--lookup-long-match` | `8` | a lookup match of >= 8 tokens at lookup acceptance >= 0.9 takes the widest window it fills; the cost model's T8-vs-T16 pick is a near tie that flipped between runs |
| `--spec-min-p` | `0.50` | what setup writes; 0.35 was 3-5% slower on code and edits, 0.20 slower still; `--spec 6` slower everywhere |

Each flag still works by hand on other cards.  One RTX 3090 at 350 W, UD-IQ4_XS trunk pack, MTP rt-q4_0 with the draft
vocabulary, 512 new tokens, median of 3 interleaved runs, tok/s:

| Row | 8-row build, `--spec 4 --spec-min-p 0.35` | 16-row build, default flags | |
| --- | ---: | ---: | ---: |
| Rename edit (one identifier, 3,942-token file) | 396.2 | 527.9 | +33% |
| Refactor edit (docstrings + type hints on 30 functions, 4,342 tokens) | 346.6 | 420.4 | +21% |
| Code from scratch | 286.3 | 291.3 | +1.7% |
| Prose | 243.1 | 242.6 | even |
| Plain decode (no drafts), code / prose | 182.8 / 182.4 | 182.8 / 182.1 | same tokens |

Quality, by the speculation rule (drafts may change the output, quality must not move; plain decode and the prompt stay
bitwise): `tools/quant_quality.py` (5 x 1,000 tokens read through the decode windows, top-64 KL against the plain
`--spec 2` read on the same binary) gives KL 0.04507, p99 0.782, top-1 93.45%, perplexity 6.343 vs 6.373 for these
defaults, the same file byte for byte as the earlier drafted command lines (8-row `--spec 4 --spec-min-p 0.35` and the
16-row build's `--lookup-max-t 16 --lookup-sizes 8,16`).  The full draft head (`STRATA_MTP_FULL_HEAD=1`) accepts no more
tokens per round than the 40.5K-token subset and is 8-15% slower.  Greedy outputs of the four rows: no loops, the share of
distinct 4-grams within 0.014 of plain.  The rename edit's output equals plain decode; on the refactor and on fresh text
the drafted output departs from plain a few hundred tokens in (a different, equally valid wording of a docstring),
as the 8-row build's drafted windows already do.
The 8-row build's rename runs spread 391-422 tok/s (an hour earlier: 422.7, so +25% against that).  The refactor's
drafted output was not the same in all three default runs on the home card (three wordings, one equal to plain): the
MTP windows' sizes (1-4) come from the cost learner's live round times, so a near tie can fall either way between runs,
as before these defaults.  The kernels are not the cause: on a second 3090 three traced runs gave the same draft
probabilities and windows round for round.  Drafted output may differ run to run; plain decode is deterministic, and
`--deterministic` (which sets the fixed cost table, `STRATA_SPEC_FIXED=1`) gives the same drafted output on every run
(refactor: 2 of 2 and 3 of 3 runs identical, about 2.5% slower there).
