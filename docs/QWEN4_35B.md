# Qwen4-35B-A3B-Uncensored (MouseWurX)

[MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF)
is a refusal-ablated Qwen4-35B-A3B in GGUF form. Strata lists it as a model of
the **`q4_lite` shape** (`--family qwen4exp_q4_lite`), not as Qwen3.8-Flash-Next.
The two are both `qwen4exp` files but have different geometry; the engine is
compiled for one shape at a time.

## The file, measured

Read from the header of `Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf` at commit
`2adc2540c2be23aa2180bfea407ff71f4e19e829` (2026-12-04), without downloading
the weights:

| Key | Value |
| --- | --- |
| `general.architecture` | `qwen4exp` |
| `qwen4exp.block_count` | 41 |
| `qwen4exp.nextn_predict_layers` | 1 |
| `qwen4exp.embedding_length` | 2048 |
| `qwen4exp.attention.head_count` / `head_count_kv` | 16 / 2 |
| `qwen4exp.expert_count` / `expert_used_count` | 256 / 8 |
| `qwen4exp.expert_feed_forward_length` | 512 |
| `qwen4exp.hyper_connection.count` / `low_rank` | 4 / 256 |
| `qwen4exp.ssm.time_step_rank` | 32 |
| `qwen4exp.full_attention_interval` | 4 |

That is 40 trunk layers plus one in-file MTP block. The Strata reader subtracts
the draft block from `block_count`; the kernels run the 40-layer trunk and do
not use the MTP block, so drafting is Off for this family. The n-gram
(`per_layer_token_embd`) table and the MTP head are inside each GGUF; the
repository carries no vision projector, so pictures are off.

## Sizes

| `--model` | Download | Planning RAM |
| --- | ---: | ---: |
| `Q3_K_M` | 28.9 GB | 29 GB |
| `Q4_K_M` (recommended) | 36.1 GB | 36 GB |
| `IQ4_XS` | 31.0 GB | 31 GB |
| `Q5_K_M` | 41.0 GB | 41 GB |
| `Q6_K` | 51.3 GB | 52 GB |
| `Q8_0` | 60.0 GB | 61 GB |
| `BF16` | 112.8 GB | 114 GB |

Every file is pinned to the commit above by exact byte size and SHA-256, and
downloads go through the same checked path as the built-in models.

## Selecting and starting it

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

A model of a shape other than Flash-Next runs on its **own engine component**:
the run config names `component:strata-q4-lite`, installed beside the Strata
engine under `components/shapes/q4_lite/engine/`. `strata launch` and setup fetch
that component from the signed update feed when the model is chosen; starting a
model never downloads an engine. A source build uses
`-DSTRATA_GEOMETRY=q4_lite` (`engine/cmake/strata_geometry.cmake`).

## Building the engine component yourself

When the update feed carries no package for your card, build one:

```sh
cmake -S engine -B build-q4lite -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-q4lite --target strata
python tools/packaging/package_engine.py --shape q4_lite --backend cuda --arch sm_86 \
       --variant cuda13 --src <folder with strata.exe and its DLLs> \
       --out %LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine
```

The result is an unsigned package, which Strata accepts for a locally built
engine (the hy4 and inkling2 shape engines on this PC work the same way). See
`_docs/2026-12-04_qwen4-35b-gguf-support_OpenCode.md` for what was actually built
and measured here.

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
the uniform 40 x 256 expert profile.  Control does this at install for the builds `GSQ-RCO-IQ2_S`, `GSQ-RCO-IQ3_XXS` and `GSQ-RCO-IQ3_S`.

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

## 15. EXACT by default on a Strix Halo and an RX 7900 (the .strata builds)

The Compact, Balanced and Ultra builds (strata-q4-lite, HIP, engine 0.1.76 or newer) start with the engine's EXACT form on two cards. The Control sets the switches in the engine's environment at every start; the engine itself stays opt-in for a bare command line.

| Card | What the start sets |
|---|---|
| Ryzen AI Max (Radeon 8060S, gfx1151, 40 CUs / 20 WGPs, integrated; an 8050S or 8040S is not matched) | `STRATA_HALO_Q4=1` and `STRATA_HALO_Q4_EXACT=1` |
| Radeon RX 7900 XT / XTX / GRE (discrete gfx1100) | `STRATA_RDNA23=1` and `STRATA_RDNA23_EXACT=1` (the engine's own card guard then takes the RX 7900 XT it was measured on and runs every other card as before) |
| RX 7800 / 7700 / 7600 (gfx1101 / gfx1102), RX 6000, RX 9000, NVIDIA, Apple, Intel, a PC with a mixed set of Radeons | nothing |

EXACT gives the same greedy answers and golden top-1 / KL inside the band as the engine without it. Measured on the Strix Halo against the released 0.1.75.1 engine (Compact, Balanced, Ultra, 3 interleaved pairs): decode +15 to +16 %, MTP (`--spec 2`) +19 to +21 %, prompt +9 to +11 %, answers and logits byte-identical, 11 GB less RAM at the start. `--spec 4` to `8` is new with the switch and its MTP output is not guaranteed identical to plain decode. The FAST form (lossy parts: prompt x2) stays an opt-in: `STRATA_HALO_Q4=1` without `STRATA_HALO_Q4_EXACT`.

Turning it off: put `STRATA_HALO_Q4=0` (Strix Halo) or `STRATA_RDNA23=0` (RX 7900) in the run config's `env` section or in the environment of the Control. A value of your own for either name of a pair, whatever it is, is kept and the Control adds nothing to that pair. The GGUF builds (Unsloth UD, GSQ-RCO) get no default.
