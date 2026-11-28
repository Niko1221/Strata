# Community benchmark on an RTX 4060 8 GB: Qwen3.8-Flash-Next IQ3_XXS at 32K and 128K

Measured on 2026-11-27 and 2026-11-28 by Coldsun1, with an AI coding agent driving the runs.

**What was tested:** settings and engine versions for Flash-Next IQ3_XXS on one 8 GB RTX 4060. The release grid has no 8 GB cell for this model.

**Main findings:**
1. **Tail skip default.** A source-built 0.2.23 engine run under an older (0.1.44.1) Python server decodes about 25% slower than the 0.1.44.1 engine. A version bisect traces this to the `STRATA_ROUTE_TAIL_SKIP` default changing from rank 7 to off (DETAILS.md, "Route tail skip"). Setting it to 7 restores decode and keeps the faster prompt reading.
2. **Draft layer dropped above 32K.** On this card the engine starts without the MTP draft layer at any context above 32K, which costs about a third of the decode speed. `STRATA_MTP_KEEP=1` keeps it.

**Main limitation:** these are not standard-protocol runs. They use our own scripts (described under Method), from 3 to 6 repetitions per config, on one machine.

## Before and after

**Before: 319 tok/s prompt, 42.5 tok/s output, 32K context**
- Engine 0.1.44.1 (the installed release) with its setup's flags, the default VRAM reserve, and 9 pool workers (the engine default on this CPU)

**After (32K): 657 tok/s prompt, 40.9 tok/s output (41–45 in other runs), 32K context**
- Engine 0.2.23, source build for sm_89
- `STRATA_ROUTE_TAIL_SKIP=7`
- `--pool-workers 14`
- `--vram-reserve-mib 450`

**After (128K): 462 tok/s prompt, 44.7 tok/s output on the short workload; a 118K-token prompt reads at 423 tok/s and decodes at 34.5, 128K context**
- Everything in the 32K setup, plus:
- `--kv-resident 32768`: the full KV cache in pinned RAM, the most recent 32K cells in VRAM
- `STRATA_MTP_KEEP=1`: keeps the MTP draft layer

The English draft vocabulary (`--mtp-draft-vocab data/draft_vocab_en.bin`) was on in every run here, including "before". Its own effect was not measured.

## Hardware and software

- **GPU:** NVIDIA GeForce RTX 4060, 8,188 MiB, VBIOS 95.07.36.00.81, 115 W power limit (default). The link reports PCIe Gen 4 x8 maximum. The same GPU also drives the Windows desktop.
- **CPU:** Intel Core i5-14500, 6 P-cores + 8 E-cores, 20 threads.
- **RAM:** 64 GB, 2 x 32 GB DDR5-5200 (Corsair CMK64GX5M2B5200C40).
- **Storage:** Samsung SSD 990 EVO 1 TB NVMe, holding the model, packs and page file.
- **OS:** Windows 11 Pro 10.0.26300.
- **Driver:** NVIDIA 610.88.
- **Build:** CUDA Toolkit 13.3, Visual Studio 2026 Build Tools, CMake + Ninja.
- **Strata engine:** source builds from the release tags (`v0.2.23` is `4560d0379`), with `-DSTRATA_ENABLE_CUDA=ON -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_INKLING=OFF`. The 0.2.23 `strata.exe` used for the adopted configs has SHA-256 `77E821EB7709E252651F913B28EA36BE1F71DC04887E350CCF51DE942209A254`.
- **Strata server:** `serve/server.py` from the v0.1.44.1 install (Python 3.13 venv), pointed at each engine through the config's `exe` field. One row (`x-v0`) used the 0.2.23 Terminal's server instead.
- **Background:** a normal desktop session. No other GPU workload ran during measurements, and Adobe apps (checked each time) were closed.

## Model and configuration

- **Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` at revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09` (setup's pin). Files:
  - `IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 47,039,860,096 bytes
  - `-00002-of-00002.gguf`, 28,800,138,432 bytes
  - File hashes were not re-verified.
- **Pack and profile:** setup's `iq3_xxs` pack and `data/expert-profile.bin` (SHA-256 `8F59B4AA…975BAF`).
- **MTP:** setup's `mtp/rt` files, `--spec 4`, and `data/draft_vocab_en.bin` (SHA-256 `36915152…97FB25`).
- **Not used:** vision, calibration, experimental speed projection.
- **KV:** `--kv int8`. 128K adds `--kv-resident 32768`.
- **Cache and prefill:** `--expert-cache auto`, `--prefill auto`.
- **Reasoning:** off for the bench and long-prompt runs, medium for the repair task. The server's sampling defaults were temperature 1.0, top_p 0.95, top_k 20. The bench decode request sets temperature 0.

Adopted 32K config (engine part of the server config, paths shortened, credentials removed):

```text
exe: engines/0.2.23-sm89/strata.exe
--pack packs/iq3_xxs --native IQ3_XXS-00001-of-00002.gguf --ple-gguf IQ3_XXS-00002-of-00002.gguf
--expert-profile data/expert-profile.bin --expert-cache auto --prefill auto --spec 4 --mtp mtp/rt
--max-context 32768 --kv int8 --pcie-frac 0.20 --spec-min-p 0.70
--vram-reserve-mib 450 --pool-workers 14 --mtp-draft-vocab data/draft_vocab_en.bin
environment of the server process: STRATA_ROUTE_TAIL_SKIP=7
```

128K: `--max-context 131072 --kv-resident 32768`, plus `STRATA_MTP_KEEP=1`.

## Method

- **Short bench (3 reps per config, after a 4-token warm-up, fresh engine per config).** Each rep sends:
  - a cold prompt of about 11K tokens (a private Go package and its tests, not included), with a unique tag so nothing is reused, timed as prefill;
  - a cached follow-up adding about 30 tokens, timed as `turn_s`, the follow-up's prompt seconds;
  - a 256-token answer on the cached prefix at temperature 0 with reasoning off, timed as decode.

  Speeds are the engine's `prompt_per_second` and `predicted_per_second`. *Task est* combines them into one number shaped like a measured agent repair: `8090/prefill + 8*turn + 1300/decode` seconds.
- **Long prompts** ([`longctx.mjs`](longctx.mjs)). The prompt is built from this repository's docs and sources, filled to the target size, with three code words at 10%, 50% and 90%. The request asks for the three words (`max_tokens` 40), then a 300-token summary runs on the cached prefix. Each size is a single run.
- **Repair task (6 reps).** One private multi-file Go bug fix, run through the pi coding agent with reasoning medium, `max_tokens` 8192 and a 900 s deadline. Success means the build and the target test pass and the task's scope is respected.
- **Memory:** VRAM and commit were read from `nvidia-smi` and Win32 counters after load. The engine log's own free-VRAM lines are quoted where they matter.

Per-run data for every row is in [`results.json`](results.json), with its fields described in the file. Engine start logs of the two adopted configs are in [`engine-log-excerpt.txt`](engine-log-excerpt.txt).

## Results

### Short bench (medians of 3)

| Config | Prefill tok/s | Decode tok/s | Task est s |
|---|---:|---:|---:|
| 0.1.44.1, setup flags (before) | 319 | 42.5 | 61.5 |
| 0.1.44.1, reserve 450 | 389 | 42.5 | 57.0 |
| 0.1.44.1, reserve 450, 12 workers | 389-391 | 42.8-46.2 (3 sets) | 54.7-56.9 |
| 0.1.44.1, 20 workers | 271 | 29.8 | 81.3 |
| 0.2.23 engine + 0.2.23 server, defaults | 537 | 22.0 | 81.1 |
| 0.2.23 engine + 0.1.44.1 server, defaults | 655 | 28.1 | 65.6 |
| 0.2.23, reserve 450, 13-14 workers | 655-657 | 31.7-35.4 | 54.5-59.2 |
| 0.2.23, 13 workers, `STRATA_DEFAULTS=026` | 422 | 31.8 | 66.4 |
| **0.2.23, reserve 450, 14 workers, `STRATA_ROUTE_TAIL_SKIP=7`** | **657** | **40.9** | **48.5** |

### Bisect (each tag built from source, 13 workers, reserve 450, 0.1.44.1 server)

| Engine | Prefill | Decode | Task est s |
|---|---:|---:|---:|
| v0.1.44.1 | 388 | 42.5 | not valid (turn timing broke on this run) |
| v0.2.0-beta | 390 | 42.4 | 57.1 |
| v0.2.5 | 388 | 40.8 | 58.1 |
| v0.2.15 | 533 | 40.9 | 51.5 |
| v0.2.20 | 442 | 30.7 | 66.9 |
| v0.2.23 | 655 | 31.7-34.0 | 56.3-59.2 |
| v0.2.23 + `STRATA_ROUTE_TAIL_SKIP=7` | 655-656 | 38.9-40.3 | 49.4-50.5 |

The reverse check (v0.2.15 with `STRATA_ROUTE_TAIL_SKIP=0`) is incomplete: it measured one decode at 37.7 tok/s, then the connection reset.

### Context size (short bench, 0.2.23, tail skip 7, 14 workers)

| Config | Prefill | Decode | Task est s | Engine log |
|---|---:|---:|---:|---|
| 32K, KV in VRAM | 657 | 40.9 | 48.5 | draft layer loaded, ~460 cache slots |
| 64K, KV in VRAM | 733 | 27.9 | 61.9 | "runs without the draft layer", 761 slots |
| 128K, KV in VRAM | 440 | 27.7 | 69.8 | draft layer dropped |
| 128K, `--kv-resident 32768` | 765 | 30.0 | 58.0 | draft layer dropped, 931 slots |
| **128K, kv-resident + `STRATA_MTP_KEEP=1`** | 462 | **44.7** | **51.4** | draft layer loaded, ~495 slots |
| 192K, kv-resident + MTP keep | 400 | 27.4 | 73.1 | 0 MiB free at the request |
| 192K, same, reserve 900 | failed | | | bench request returned an error; commit 0.3 GB free |
| 256K, kv-resident, no draft | 728 | 29.2 | 60.0 | |
| 256K, kv-resident + MTP keep | 408 | 10.6 | 165.3 | 0 MiB free at the request (WDDM spill) |
| 256K, same, reserve 1200 | 308 | 35.5 | 68.3 | 0 expert-cache slots |

The 64K message read: "short of GPU memory: 2.50 GiB is free, and the draft layer (0.77 GiB), the head (0.41 GiB) and a working cache need about 2.90 GiB: this start runs without the draft layer (decode is slower; STRATA_MTP_KEEP=1 keeps it)".

### Long prompts (single runs)

| Config | Prompt tokens | Prefill tok/s (s) | Decode after | Code words |
|---|---:|---:|---:|---|
| 128K, kv-resident, no draft | 27,611 | 746 (37) | 27.9 | 3/3 |
| 128K, kv-resident, no draft | 56,584 | 754 (75) | 31.3 | 3/3 |
| 128K, kv-resident, no draft | 118,344 | 742 (160) | 30.6 | 3/3 |
| **128K, kv-resident + MTP keep** | 118,344 | 423 (280) | **34.5** | 3/3 |
| 256K, kv-resident, no draft | 232,100 | 711 (327) | 27.5 | 3/3 |

### Repair task (6 reps each)

| Config | Passed | Wall s (median, range) | Generated tokens (mean) | s per 1K generated | In-run decode | In-run prefill |
|---|---:|---|---:|---:|---|---|
| 0.1.44.1, reserve 450, 12 workers | 6/6 | 87-96 (71-127) | 2,451 | 38.1 | 44.0-46.8 | 295-346 |
| 0.2.23, reserve 450, 14 workers, tail skip unset | 6/6 | 100-104 (77-112) | 2,291 | 43.4 | 33.1-36.9 | 372-484 |
| **0.2.23, reserve 450, 14 workers, tail skip 7** | 6/6 | 106-110 (80-190) | 3,373 | **35.0** | 38.6-43.4 | 267-462 |

The 0.2.23 + tail-skip runs generated more tokens on average, including one 14-request run of 5,931 tokens, so their wall times are longer even though each token costs less time. Six reps can't separate chance from a numerics effect of the different engine.

## What did not help on this machine

- **`--pcie-frac` 0.10 / 0.30 and `--spec-min-p` 0.60 / 0.80:** within noise or slower than 0.20 / 0.70.
- **`--mtp-q4 all`:** decode 39.9, worse. **`--mtp-q4 head`:** no change (42.5). With no value, `--mtp-q4` makes the 0.1.44.1 engine exit.
- **`--vram-reserve-mib 250`:** no better than 450. On 0.2.23 it cut prefill to 530.
- **`STRATA_SM89_PERF=0`:** prefill 711, decode unchanged. **`STRATA_ADAPT_FETCH=0`:** no change.
- **20 pool workers:** much slower (29.8 tok/s decode).

## Correctness and limitations

- **Recall:** every long-prompt check found all three code words, up to 232K tokens. The repair task passed 18 of 18 runs across the three configs.
- **Tail skip changes answers slightly,** as the docs say. These runs used it on purpose, matching the old engines' default.
- **Not standard-protocol runs.** `strata bench run` was not used. The bench prompt and the repair task are private and not included.
- **Single long-prompt runs.** No TTFT distribution.
- **Defaults on newer servers:** not checked. It is unknown whether the 0.2.23 Terminal's own launch flow sets `STRATA_ROUTE_TAIL_SKIP` for this model; the `x-v0` row suggests it does not.
- **One machine, one GPU.** The desktop shares the GPU, so free VRAM at request time varies by a few hundred MiB.
