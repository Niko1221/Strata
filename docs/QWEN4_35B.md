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

AMD (`hip`), Mac (`metal`), Intel (`sycl`), and pre-Turing NVIDIA (`sm_70` V100) are not offered Qwen4 DFlash2 in the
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

## 14. ISTA-DAS GSQ-RCO files (IQ2_S, IQ3_XXS, IQ3_S)

[ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) GSQ-RCO GGUFs of Qwen4-35B-A3B (Apache-2.0, IST Austria) are
ordinary GGUFs that give every tensor its own type: GSQ quantizes each tensor, RCO picks the type per tensor under a size budget.  The files
are made with GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)); the
model card asks users to cite both.  Strata runs three of the four sizes (the fourth, Q2_K_XL, has not been checked) on NVIDIA (CUDA) and AMD (HIP) cards:

| File | bpw | Size | Routed gate/up types (40 layers) | Routed down types (40 layers) |
| --- | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 2.75 | 13.39 GB | IQ1_S 3, IQ1_M 3, IQ2_XXS 15, IQ2_XS 9, IQ2_S 3, IQ3_S 7 | IQ2_XXS 3, IQ2_XS 10, IQ2_S 9, IQ3_XXS 2, IQ3_S 16 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 3.25 | 15.54 GB | IQ1_M 1, IQ2_XXS 5, IQ2_XS 4, IQ2_S 9, IQ3_XXS 3, IQ3_S 18 | IQ2_XXS 1, IQ2_XS 1, IQ2_S 4, IQ3_XXS 4, IQ3_S 30 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 3.50 | 16.61 GB | IQ1_M 1, IQ2_XXS 2, IQ2_XS 1, IQ2_S 2, IQ3_XXS 7, IQ3_S 27 | IQ2_S 1, IQ3_XXS 2, IQ3_S 37 |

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

## 16. agentionai Gyro-M and Gyro-L (trellis experts) on RTX 2080 Ti and RTX 4090

[agentionai's](https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF) Gyro files store the routed experts in the trellis types
the engine already reads for the Qwen3.8-Flash-Next Gyro files; everything else is Q8_0 and the MTP block `blk.40` is in the file.
The n-gram table is not: it is the Q8_0 PLE file of the same publisher, read with `--ple-gguf` like the other GGUF builds.

| File | Revision | Size | SHA-256 | Routed experts |
| --- | --- | ---: | --- | --- |
| `Qwen4-35B-A3B-Gyro-M-noPLE.gguf` | `a57d7346c7` | 12,194,528,352 B | `74bea632...4ed413f7` | TQ2_T (type 144) gate/up and down |
| `Qwen4-35B-A3B-Gyro-L-noPLE.gguf` | `a4e9c3a7c6` | 16,892,148,832 B | `fd928f4f...dd42a312` | TQP6 gate/up, TQP7 down (types 148 / 149) |
| `Qwen4-35B-A3B-Q8_0-PLE.gguf` ([AP-GGUF](https://huggingface.co/agentionai/Qwen4-35B-A3B-AP-GGUF) `09d02f7f34`) | | 21,760,490,368 B | `6b2add01...4e84512f1c` | n-gram table |

Gyro-M `a57d7346c7` (2026-12-09) changed only `blk.40`, so its trunk view and pack are byte-identical to the earlier revision's; only the
drafter has to be rebuilt.  Gyro-L got the same `blk.40` update later; the numbers below are from `a4e9c3a7c6`.

**Preparing them** is section 2 plus the drafter of section 14, with the Gyro file as the source:

```sh
python terminal/tools/qwen4_split_gguf.py --gguf Qwen4-35B-A3B-Gyro-M-noPLE.gguf --out gyro-m-trunk40.gguf
python terminal/tools/iq_pack.py --gguf gyro-m-trunk40.gguf --out pack-gyro-m --compat-bf16
python terminal/tools/qwen4_mtp_rt.py --gguf Qwen4-35B-A3B-Gyro-M-noPLE.gguf --out mtp-gyro-m-blk40 --experts native
cp terminal/data/draft_vocab.bin mtp-gyro-m-blk40/
python terminal/tools/qwen4_neutral_profile.py expert-profile-40x256.bin
```

Run them with section 3's config and `--pack pack-gyro-m`, `--native` / `--native-dense-gguf gyro-m-trunk40.gguf`,
`--ple-gguf Qwen4-35B-A3B-Q8_0-PLE.gguf`, `--mtp mtp-gyro-m-blk40 --spec 3 --spec-min-p 0.5`.  A drafter with native experts needs
`--spec 2` or more.  On two 2080 Ti (`"gpu": [0, 1]`, `"layer_split": "auto"`) all 10,240 experts of either file stay in VRAM.

**Switches for these files.**

| Switch | Default | What it does | Exact? |
| --- | --- | --- | --- |
| `STRATA_TQ_SUB8_Q4` | on for TQ2_T on sm_75, the one case measured faster; `1` turns it on for TQK6 / TQK7 and on other CUDA cards, `0` off | 8-lane rows for trellis gate/up rows of 128 dot calls (TQ2_T and TQK6 at n_embd 2048) and an 8-lane down kernel for TQ2_T and TQK7 at n_ff 512 (`1` acts only where the existing 8-lane rows can run). Of these files only Gyro-M uses it | yes, bitwise (checked on TQ2_T; no file here has TQK6 / TQK7, untested) |
| `STRATA_NEON_MMVQ=1` | off | on sm_75 only: interleaved matrix-vector kernels (Q8_0, IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K) at the shapes `mmvq_il_parity --bench` measured faster; `STRATA_NEON_Q8=0` keeps them but turns off the Q8_0 one | yes, bitwise |
| `STRATA_NEON_GR_Q8=1` | off | one Q8_0 read for the hyper-connection and its inject copy; tuned on sm_75 and only compared there, though not limited to it | bitwise on sm_75 |
| `STRATA_PF_FUSED_SM75_TQ=1`, with `STRATA_PF_FUSED_SM75=1` and `STRATA_PF_FUSED_TQ=1` | off | on sm_75, the trellis expert pairs (TQK6 / TQK7, TQ2_T / TQ2_T and Gyro-L's TQP6 / TQP7) read prompts on the fused int8 kernels | no (int8 activations) |
| `--mtp-q4 head` | off | the drafter's head as Q4_0: 116.8 MiB read per draft step instead of 220.6 | the model still checks every draft |
| `STRATA_BATCH_DRAFT_OVERLAP=1` | off | with `--batch`, queue every slot's draft before waiting for the first | same drafts |

`STRATA_PF_FUSED_SM75_TQ` is the only one that changes numbers, so it is a separate switch instead of riding on `STRATA_PF_FUSED_SM75`.

`STRATA_NEON_EXPERT=2|3` (trellis expert kernels written for sm_75 in the same work; no card check) only act at n_embd 2560 and n_ff 640, the
Qwen3.8-Flash-Next Gyro shapes, so they do nothing for these files.

**Measured: drift** (`kldrun2`, 12,288 tokens of mixed text in 256-token steps = the prompt path, and 4,096 tokens in
32-token steps = decode windows; KL divergence and top-1 agreement against the same engine with `--kv fp16`):

| Card | File | Path | upstream main | PR, all switches off | PR, `STRATA_TQ_SUB8_Q4` on (the 2080 Ti default) | PR, every sm_75 switch on |
| --- | --- | --- | --- | --- | --- | --- |
| 2080 Ti | Gyro-M | prompt | KLD 0.00415, PPL 2.3126 | identical to main | identical to main | KLD 0.00748, PPL 2.3516 (+1.7%) |
| 2080 Ti | Gyro-M | decode | KLD 0.00590, PPL 2.0281 | identical | identical | KLD 0.00621, PPL 2.0113 |
| 2080 Ti | Gyro-L | prompt | KLD 0.00774, PPL 2.2715 | identical | identical | KLD 0.00797, PPL 2.3108 (+1.7%) |
| 2080 Ti | Gyro-L | decode | KLD 0.00676, PPL 2.0290 | identical | identical | KLD 0.00876, PPL 2.0214 |
| 4090 | Gyro-M | prompt | KLD 0.01165, top-1 92.51% | KLD 0.01162, 92.51% | KLD 0.01113, 92.51% | (sm_75 only) |
| 4090 | Gyro-M | decode | KLD 0.01096, top-1 95.62% | KLD 0.01150, 95.21% | KLD 0.01112, 95.62% | (sm_75 only) |
| 4090 | Gyro-L | prompt | KLD 0.01621, top-1 95.19% | KLD 0.01408, 96.79% | KLD 0.01782, 94.65% | (sm_75 only) |
| 4090 | Gyro-L | decode | KLD 0.01008, top-1 95.00% | KLD 0.01070, 96.67% | KLD 0.01228, 94.38% | (sm_75 only) |

"Identical" means the same log-probabilities to the last digit.  The 2080 Ti rows are the exactness check:
`STRATA_TQ_SUB8_Q4` is on by default there, so that column ran the 8-lane rows and still matched main.  The last column
sets every sm_75 switch of the table (and `STRATA_NEON_EXPERT=3`, which does nothing here).  Its decode rows move too
because each text starts with a 1,024-token read, which goes through the fused prompt kernels.  Prompt KLD goes up by
0.0033 for Gyro-M and 0.0002 for Gyro-L, decode KLD by 0.0003 and 0.0020, and prompt perplexity by 1.7% for each.

The 4090 rows cannot show exactness: the 4090 runs do not repeat themselves (not traced; it happens with all of Gyro-M's
10,240 experts in VRAM, and Gyro-L kept only 7,624).  On Gyro-M, main against a second run of main differs by KLD 0.0002, and
the PR with its switches off against a second run of itself by 0.0000 (prompt) and 0.0023 (decode).  On Gyro-L main and the
PR with its switches off differ from each other by KLD 0.0146 (prompt) and 0.0085 (decode), as much as either differs from
the fp16 reference, although both run the same kernels for Gyro-L (`STRATA_TQ_SUB8_Q4` does not take TQP6 / TQP7).  So the
4090 rows show the PR inside the 4090's own run-to-run spread, nothing finer.

**Measured: answers** (2080 Ti, Gyro-M, 562 short questions: HumanEval, MMLU, GSM8K and long-context retrieval; greedy,
thinking off; on a second run main repeated all 562 answers and the PR with every switch 561).  With every switch of the table on except
`STRATA_PF_FUSED_SM75_TQ`, all 562 answers matched main.  With `STRATA_PF_FUSED_SM75_TQ` on as well, 487 were right instead of
495: code 140 of 164 instead of 146 (6 lost, none won, McNemar p 0.03), knowledge 179 instead of 183 of 228, math 148
instead of 146 of 150, long context 20 of 20 for both.  That cost is why it stays opt-in.  On tau2-bench (airline and
retail, 164 agent tasks, thinking on, one trial each, the customer simulated by Gyro-M on a 4090) every switch on passed 142
against main's 136, 8 tasks lost and 14 won, so the cost did not show there.
With thinking on it does not show on coding either: HumanEval at reasoning effort xhigh with the server's own sampling,
three passes per setting, every other switch on, passed 470 of 492 with `STRATA_PF_FUSED_SM75_TQ=1` and 465 with it off
(per task 13 better, 10 worse, p 0.68).  A needle test (one code hidden at depths 5 to 95% in prompts of 7k, 32k, 66k, 125k
and 198k tokens, two per cell, thinking on, `--kv int8`) found 50 of 50 either way; the 198k prompt took 78 s with the
switch and 97 s without.

**Measured: speed** on 2x RTX 2080 Ti 22 GB (layer split, all experts in VRAM, `--kv int8`, `--spec 3`, `--batch 16`), the same
run config for every row, each row adding one change to the row above.  One chat = median tok/s of 16 agentic tasks;
"after long prompts" = mean decode tok/s of the 128 tokens written after each of three prompts (20.6k, 23.0k and 65.9k
tokens); then the mean time to read a prompt of each size (first pass).  Where a cell has more numbers, they are
separate server starts of the same build, in two passes the same night; the same row moved by up to about 5.5% between passes
(PR defaults: 140.6 and 148.4; Gyro-L main 106.2 to 112.2), so smaller differences are noise.

| Gyro-M | one chat | after long prompts | ~150-token prompt | ~1,000-token prompt | ~22k-token prompt | ~61k-token prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| upstream main | 122.2, 124.0, 121.7, 123.3 | 113.5, 112.4, 113.4, 113.2 | 742, 730 ms | 683, 692 ms | 4,831, 4,889 ms | 15,130, 15,331 ms |
| PR, every switch off | 125.3, 123.6 | 112.8, 112.1 | 739 ms | 692 ms | 4,877 ms | 15,305 ms |
| PR defaults (`STRATA_TQ_SUB8_Q4`) | 140.6, 148.4 | 131.5, 130.4 | 746 ms | 685 ms | 4,906 ms | 15,308 ms |
| + `STRATA_NEON_MMVQ=1`, `STRATA_NEON_GR_Q8=1` | 153.0, 148.9 | 137.3, 139.1 | 742 ms | 682 ms | 4,855 ms | 15,161 ms |
| + `STRATA_PF_FUSED_SM75_TQ=1` | 161.7, 156.4 | 137.4, 135.7 | 478 ms | 362 ms | 3,683 ms | 12,106 ms |
| + `--mtp-q4 head` | 161.4 | 138.0 | 482 ms | 361 ms | 3,676 ms | 12,093 ms |
| + `STRATA_BATCH_DRAFT_OVERLAP=1` | 156.7 | 137.8 | 489 ms | 362 ms | 3,680 ms | 12,103 ms |

| Gyro-L | one chat | after long prompts |
| --- | ---: | ---: |
| upstream main | 112.2, 110.8, 106.2, 111.2 | 92.8, 92.5, 93.1, 92.6 |
| PR, every switch off (= PR defaults: no type 144 here) | 109.0, 113.4, 107.6, 108.9 | 91.8, 93.1, 92.9, 93.0 |
| + `STRATA_NEON_MMVQ=1`, `STRATA_NEON_GR_Q8=1` | 114.5 | 97.4 |
| + `STRATA_PF_FUSED_SM75_TQ=1` and `--mtp-q4 head` | 118.2 | 99.4 |

These Gyro-L rows were measured before its TQP6 / TQP7 experts joined the fused kernels, so it read prompts at main's speed
in all of them.  Now `STRATA_PF_FUSED_SM75_TQ=1` puts them on the fused int8 kernels too; a separate run (every switch on, against the same settings on the build before
Gyro-L's experts joined those kernels, two server starts each, same numbers both times):

| Gyro-L, every switch on | ~150-token prompt | ~520-token prompt | ~1,000-token prompt | ~22k-token prompt | ~61k-token prompt |
| --- | ---: | ---: | ---: | ---: | ---: |
| experts on the FP16 prompt path | 779, 776 ms | 581, 584 ms | 763, 753 ms | 5,074, 5,103 ms | 16,041, 16,057 ms |
| experts on the fused int8 kernels | 498, 498 ms | 244, 244 ms | 383, 384 ms | 3,759, 3,757 ms | 12,291, 12,292 ms |

Decode after those prompts did not change (92 to 105 tok/s in both).

On sm_80 and newer cards `STRATA_PF_FUSED_TQ=1` alone puts Gyro-L's experts on those kernels.  It has to be set by the user:
a build without MMQ (the q4_lite one) sets that switch itself, and for Gyro-L that value is ignored, so it stays an opt-in
there too.  On the 4090 only part of Gyro-L's experts fit in VRAM, and then only prompt pieces of 4,096 tokens or more take
the fused kernels, so with `--prefill 2048` they are never reached (the engine says so in its log at start).  With `--prefill 4096` (6,519 experts resident with
or without the switch, which leaves 344 MiB less VRAM free) a ~19k-token prompt took 7.9 s on the FP16 path and 4.6 s with the switch (mean of six reads over
two server starts each).  KLD against fp16 memory, 512-token steps with `STRATA_PREFILL_STREAM_MIN=512` so that every step
takes the fused kernels: 0.0147 with the switch, 0.0197 and 0.0143 for two runs without it; the switch's run differs from
the two runs without it by 0.0128 and 0.0130, about as much as those two differ from each other (0.0127 to 0.0134), so on
the 4090 it stays inside the card's own run-to-run spread.  Top-1 agreement with fp16 memory was lower with the switch
(91.5% against 93.6% and 94.7%), on only 94 positions.
`--mtp-q4 head` and `STRATA_BATCH_DRAFT_OVERLAP` gave nothing measurable on Gyro-M here (one chat, where the overlap has
no second slot to wait on).  At four chats on the 4090 the overlap was inside noise, and `--mtp-q4 head` measured +3% in one
test and the same speed in a second.  The long-prompt answers are no
exactness check: they change between server starts of the same build, main included (main on 1 of its 8 starts,
the PR's exact rows on 3 of 11; too few to tell apart).  Exactness rests on the KLD and capability rows above.

On the RTX 4090 laptop (16 GB, one card) `STRATA_TQ_SUB8_Q4=1` measured +4% at one chat and +8% at four chats on Gyro-M
(same binary, the switch off and on, two runs each: 152.2-159.9 to 159.2-165.7 and 256.5-285.3 to 275.6-309.2 tok/s).
The ranges overlap, so it stays opt-in there.
