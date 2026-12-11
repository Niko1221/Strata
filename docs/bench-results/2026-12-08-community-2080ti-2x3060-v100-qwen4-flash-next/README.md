# Community benchmark: RTX 2080 Ti + 2x RTX 3060 + Tesla V100 (4-card layer split), Qwen4-35B-A3B and Qwen3.8 Flash-Next

Measured 2026-12-06 to 2026-12-08 on my own server. These are direct single-request timings with my own scripts (in
`scripts/`), not `strata bench run` and not `tools/strata_bench.py`, so they are not standard results.

## Hardware

- GPUs used: RTX 2080 Ti 11 GB (sm_75), RTX 3060 12 GB (sm_86), RTX 3060 12 GB (sm_86), Tesla V100-PCIE 16 GB (sm_70),
  in that stage order. Every card is on a PCIe Gen3 x8 link; the engine's own probe reads 6.2-6.7 GB/s host to
  device.
- Two Tesla P100 16 GB in the same machine run a separate llama.cpp server (another model) the whole time. Qwen4's
  picture reader also sits on one of them, idle during these runs (no image requests).
- CPU Xeon W-2150B (10 cores, 20 threads, governor `performance`), 188 GB RAM, models on a local NVMe SSD.
- Linux 6.8.0-151-generic, NVIDIA driver 580.196.07, everything in Docker.

## Software

- Strata v0.2.27 (`117c554a8`) built from source with `tools/docker/Dockerfile.src` on CUDA 12.9.1 for
  `60;70;75;86`, plus two extra engine builds in the same image: the GGUF engine with `-DSTRATA_GEOMETRY=q4_lite`
  (Qwen4) and `strata-q4-lite`. Engine 0.1.74.2. The build needed `-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  -DCMAKE_INSTALL_RPATH=$ORIGIN` added (#7894).
- The build tree was a clean checkout of the `v0.2.27` tag; the only extra file was the generated Dockerfile with the
  RPATH flags and the two extra builds. No tracked file was changed.
- The Swift row ran that image (`local/strata:0.2.27-cuda12-p100-v100-q4`) as built. Every Qwen4 row ran
  `local/strata:qwen4-vision-1`, which is that image plus one layer: two server-side Python files
  (`serve/qwen4_kind.py`, `serve/server.py`) patched so the picture reader starts on this quant (UD-Q6_K_XL is not in
  0.2.27's quant list) and `/health` reports pictures only when the engine was started with `--vision`. Nothing in the
  engine or the text path changed: both images carry the same engine files.

  | File | sha256 |
  | --- | --- |
  | `/opt/strata/q4gguf/strata` (Qwen4 rows) | `79d7af3ddc44a5289037f95f753c320309b0df4a9fbd520805d3d76583c8bced` |
  | `components/engine/0.1.74.2-linux-x86_64-cuda-cuda12/strata` (Swift row) | `9b1f4eff38a6b6b8d46fd30897019fd2c9f293a5db288ab4509564fd4f0d627a` |
  | `strata-vision` (picture reader, idle in these runs) | `5c7e271e87cca2f858319719ef904a8cc1b3c5606e194d4b8a14d3ce0a05c8f6` |

## Models

- Qwen4-35B-A3B, Unsloth `UD-Q6_K_XL` (both shards), prepared as in `docs/QWEN4_35B.md`: the 40-layer trunk view,
  an `iq_pack` pack, the uniform 40 x 256 expert profile, the MTP sidecar through `mtp_qwen4_rt.py`, and the draft head
  limited to `terminal/data/draft_vocab_en.bin` (40,525 tokens; the file is the repository's own, same sha256). Every
  expert fits in VRAM (10,240 of 10,240 pairs). No weights or metadata were edited: the trunk view keeps the source's
  `qwen4exp.context_length` (1,048,576), frequency base and (absent) rope-scaling keys.
- The Qwen4 pack was made with `iq_pack.py --compat-bf16`, which stores 302 small Q8_0 tensors as BF16 (round to
  nearest even, so at most 0.39% per value). The 80 router tensors are exact: their F32 values are already BF16's.
- Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_S (two-shard GGUF) with a native-experts pack, the shipped expert profile and
  the Q2_0 MTP drafter with its default draft vocabulary. About 16,800 of 24,576 expert pairs fit in VRAM.
- I did not record the repository revisions of either download. The Swift files were checked only against their own
  tensor directories, not against the publisher's hashes.

## Settings

The saved profiles are in `config/` and the exact config each run started with is in `config/runs/` (paths replaced
by placeholders). The parts of the saved profiles that matter most:

| | Qwen4 (`qwen4-q6-3s-agent-v7`) | Swift (`swift-iq3-agent-v4`) |
| --- | --- | --- |
| Slots x context | 3 x 371,712 | 3 x 262,144 |
| Layer split | `9,19,28` | `12,25,34` |
| KV | `int8`, `--kv-resident 20480` | `int8`, `--kv-resident 20480` |
| Prompt chunk | `--prefill 1536` | `--prefill auto --prefill-pipe 12288` |
| Drafting | MTP, `--spec 2 --spec-min-p 0.5` | MTP, `--spec 3 --spec-min-p 0.5` |
| Decode | `--pipeline-windows 2`, `STRATA_PW_WITH_BATCH=1`, `STRATA_PIPELINE_HIT_MIN=0` | same |
| Other | `STRATA_EXP_MODE=8`, `STRATA_ARGMAX_ROWS_SM70=1`, `--pool-workers 10` | `STRATA_EXP_MODE=8`, `--pool-workers 9`, `--adapt-*` |

## How I measured

Every step waited until the server had no request in flight for 120 s, and was redone if another request arrived
meanwhile (`scripts/live-sniff-swift.py`). All runs below were clean.

- Short decode: `scripts/sniff-qwen4.py`, two fresh prompts asking for about 350 words, 400 tokens out, thinking off,
  temperature 0. The table gives the median of the two and the two runs.
- 16K prompt: one fresh prompt of 13,568 tokens (Qwen4) or 13,556 (Swift), 24 tokens out.
- Thinking decode: one coding question, reasoning effort high, temperature 0, 3,000 tokens out.
- Long prompts: `scripts/benchmark-60k.py`, one fresh prompt of the given size, then 512 tokens decoded.

Speeds are the engine's own timings from the response. The raw rows are in `raw/`; each row's `ex` field names the
profile it started from and the flags added to it.

## Results

Qwen4-35B-A3B UD-Q6_K_XL, the saved profile with no flags added (raw label `qwen4-v7-check`), plus two repeats of the
same profile from another session (`raw/qwen4-v7-repeats.jsonl`, label `qwen4-v7-pw10`):

| Test | Result |
| ---: | --- |
| Short decode | 147.8 tok/s (154.2, 141.3); repeats 137.8 (142.8, 132.8) and 144.9 |
| Draft acceptance (short decode) | 78% |
| Thinking decode, 3,000 tokens | 145.1 tok/s; repeat 145.9 |
| 16K prompt | 4,310 tok/s; repeats 4,153 and 4,326 |
| 60K prompt, then 512 tokens | 5,020 tok/s, then 135.4 tok/s (repeat session) |

Longer prompts. These three runs used the v7 settings with the flags in the second column added; no rope scaling
flag in any of them, so RoPE is the model's own (Qwen4's native context is 1,048,576 tokens: its `config.json` and
the GGUF's `qwen4exp.context_length`).

| Context x 3 slots | Flags added to v7 | Short decode | Thinking decode | 16K prompt | 60K prompt / decode after | 200K prompt / decode after | Pinned K/V per slot |
| ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| 371,712 | `--yarn-orig-ctx 1048576` | 142.5 (146.2, 138.8) | 143.0 | 4,335 | 5,026 / 138.2 | 4,269 / 129.7 | 3.66 GiB |
| 524,288 | `--max-context 524288 --yarn-orig-ctx 1048576` | 144.4 (151.0, 137.9) | 144.3 | 3,259 | 4,027 / 137.6 | not run | 5.16 GiB |
| 1,048,576 | `--max-context 1048576 --yarn-orig-ctx 1048576` | 141.9 (147.5, 136.3) | 148.6 | 2,319 | 2,978 / 137.3 | not run | 10.31 GiB |

About `--yarn-orig-ctx 1048576`: at a context past 262,144, 0.2.27 prints "--max-context N is past the model's
trained context of 262144 and no rope scaling is active" for this model, because it reads the trained context only
from `rope.scaling.original_context_length` and this GGUF has no such key (#8373; open PRs #8612 and #8873). I passed
the flag to silence that warning. The help describes it as "the trained context the correction targets"; in the
0.2.27 source (`engine/src/program/generate.cpp`), when no rope scaling is active, the rope settings are reset to
their defaults except the frequency base, and this value is only used for the warning. At the same 371,712 context
the saved v7 profile, which does not have the flag, measured 147.8 short / 145.1 thinking / 4,310 tok/s at 16K, and
137.8 and 144.9 / 145.9 / 4,153 and 4,326 in the repeats, against 142.5 / 143.0 / 4,335 with it; the 60K test gave
5,020 / 135.4 without it and 5,026 / 138.2 with it.

So prompt reading gets slower as the configured context grows (-24% at 512K and -46% at 1M for a 16K prompt), even
for prompts that are much shorter than the context. Decode does not.

Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_S, the saved profile with no flags added (raw label `swift-3s-256k`):

| Test | Result |
| ---: | --- |
| Short decode | 84.0 tok/s (83.9, 84.1), expert cache hits 96.4% |
| Thinking decode, 3,000 tokens | 95.8 tok/s |
| 16K prompt | 1,263 tok/s |
| 60K prompt, then 512 tokens | 2,414 tok/s, then 92.0 tok/s |
| 240K prompt, then 512 tokens | 3,002 tok/s, then 82.7 tok/s |

## What this does not cover

- No quality or recall checks here. One run per row, so expect a few percent of noise; the short-decode repeats show
  about +-5% between runs of the same profile.
- Only one request at a time. I did not measure several requests at once with these exact profiles.
- The prompt speed at larger contexts was measured only up to the sizes in the table.
- Strata 0.2.27, not current `main`.
