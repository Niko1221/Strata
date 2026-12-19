# 2026-12-03: Tesla P40 24 GB (sm_61), Qwen3.8-Flash-Next IQ3_XXS — single-card speed and opt-in A/B

> Results-only benchmark submission. Measurements taken 2026-11-21 → 2026-12-02 on one machine.
> Raw per-run JSON and a flattened CSV are attached. No engine code is changed.

## Hardware

- **GPU:** 1× NVIDIA Tesla P40, 24 GiB GDDR5 (GP102, sm_61, no tensor cores, FP16 at 1/64), PCIe 3.0 ×16.
  ECC **disabled** (full 24,576 MiB); power limit 250 W (hardware-locked); clock 1,531 MHz under load.
  Server airflow; nothing else used the card during runs.
- **CPU:** Xeon E5-2673 v3, 12 physical / 24 logical cores, no AVX-512 (AVX2 expert kernels).
  Governor `performance`. The engine was confined to CPUs 0–11 and the GPU IRQ pinned to CPU 12
  during the final week; that is noted where it could affect a comparison.
- **RAM:** 64 GiB DDR4. **Storage:** SSD; the model's PLE table was in the page cache for all reported runs.
- **OS:** Debian 12, kernel 6.18.18-c1126-trim. **Driver:** 535.216.03 (Tesla-535 package, held).
- **CUDA / engine:** CUDA 12.9 build, `BUILD.json`: version 0.1.47, source `f-022-rel 76f90e58436d`,
  archs 60/61/70/75/80/86/89, ptx true, portable true. Built for Pascal via
  `-DSTRATA_EXPERIMENTAL_SM60=ON`; the CUDA 12 engine path, not the CUDA 13 one.

## Model and settings

- **Model:** `qwen3.8-flash-next-iq3xxs-cuda11` — ISTA-DASLab GSQ-RCO Qwen3.8-Flash-Next IQ3_XXS.
  Two GGUF shards (44 GiB + 27 GiB; shard 2 is the PLE table), a native pack, an expert profile
  and an MTP drafter directory. Exact paths are machine-specific; see `configs/production.cfg.json`
  (scrubbed) for the structure. Vision encoder when enabled: BF16 mmproj, 866 MiB.
- **Context:** 143,360. `--kv int8 --spec 4 --spec-min-p 0.5 --mtp --resident-experts --prefill auto
  --expert-cache auto --vram-reserve-mib 2048 --adapt-async 1 --adapt-every 6
  --conversation-cache-mib 6144 --conversation-cache-slots 6`.
- **Baseline env (all arms):** `STRATA_DENSE_F32=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_LAG=2`,
  `STRATA_SIDE_MIXER=2`, `STRATA_FUSE_WAIT=2`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_FUSE_DECODE=1`,
  `STRATA_GR_UP75=1`, `STRATA_IQ_STAGE_TABLES=1`, `STRATA_SELECT_SIMT=1`.
- **Serving:** OpenAI-compatible `/v1/chat/completions`, `serving=1` (one request at a time).
- **State:** fresh engine per arm, warmup discarded. Benchmark prompts carry a random tag, so no
  conversation-prefix reuse. Expert slots were matched within ~1–2 % except where noted.

## Workload

`bench.py` sends four labelled requests per run, greedy, `enable_thinking=false`:

| label | prompt tokens | output cap | measures |
|---|---:|---:|---|
| `decode-1`, `decode-2` | ~728 | 320 | decode tok/s, short-prompt throughput |
| `prefill-1`, `prefill-2` | ~5,057 | 48 | prompt tok/s |

Timing is the engine's own `timings` object (`prompt_per_second`, `predicted_per_second`),
not client wall time. Three measured runs + one warmup per arm. Prompt construction: seeded
Chinese technical text with a random first line, so runs do not reuse prefixes.

## Results

### A. `STRATA_DENSE_F32=1` (same-day A/B, 2026-11-24)

Same revision, same cfg except the one variable. Medians over three runs:

| label | base | `DENSE_F32=1` | change |
|---|---:|---:|---:|
| `prefill-1` (5,057 tok) | 384.8 | 487.7 | **+26.7 %** |
| `prefill-2` (5,057 tok) | 383.4 | 486.4 | **+26.9 %** |

All six `prefill-1` runs — base: 384.8 / 386.0 / 381.5 / 382.0 / 386.1 / 383.4;
`DENSE_F32=1`: 481.3 / 486.4 / 488.7 / 487.4 / 487.7 / 485.2.
Decode moved within noise (`decode-1` median 37.29 → 38.74 tok/s; individual runs
37.12 / 37.29 / 41.84 vs 41.43 / 38.74 / 38.47).

### B. sm_60 seven-switch scheduling set (same-day A/B, 2026-11-24)

The set upstream arms by default on sm_60 but sm_61 does not receive automatically:
`ADAPT_NOWAIT=1`, `ADAPT_LAG=2`, `SIDE_MIXER=2`, `FUSE_WAIT=2`, `B6_MMVQ_ROWS=1`,
`FUSE_DECODE=1`, `GR_UP75=1` (all with `STRATA_` prefix).

| label | base decode median | sm60-set decode median | change |
|---|---:|---:|---:|
| `decode-1` | 38.68 | 41.12 | **+6.3 %** |
| `decode-2` | 38.19 | 39.85 | **+4.3 %** |

Prefill flat within noise (`prefill-1`: 479.8 → 485.9 tok/s). In the original session,
8 of 8 fixed prompts were byte-identical; `SELECT_SIMT` changes FP summation order and was
gated separately with an FP64 check. **Caveat:** the test instance had ~6,800 expert slots
versus ~9,100 in production, which masks part of the gain in production terms.

### C. Vision on/off (2026-12-02, paired seeds)

Non-streaming, engine-reported prompt throughput, identical text per seed; only `--vision`
and the `vision` section changed. Three seeds per target; every pair favours vision-off.

| target | vision on | vision off | change |
|---|---:|---:|---:|
| ~14.7K tokens | 505.1 | 510.1 | −0.6 % |
| ~29.4K tokens | 505.4 | 509.3 | −0.8 % |

Vision on: 8,105 slots / 13.10 GiB expert cache; sidecar 1,670 MiB VRAM + 459 MiB RSS;
total GPU 23,540 MiB, 905 MiB free. Vision off: 9,096 slots / 14.74 GiB; 23,794 MiB used,
651 MiB free. Total GPU usage is *lower* with vision on — the sidecar fits in memory freed
by the smaller expert cache. Decode in a 128-token text request: 40.0–40.3 tok/s in both states
(first run 34.5, warm-up). Raw values: `vision_prefill/`.

### D. Production workload (not a controlled A/B)

From the request-level database (~38,000 rows), filtered `cancelled=0`,
`completion_tokens>=50`, `done_tps>0`, `day!='legacy'`:

- vision off (2026-12-01): 1,800 requests, decode mean **41.79**, hit **88.14 %**.
- vision on (2026-12-02, 00:02→10:23): 574 requests, decode mean **41.85**, hit **85.58 %**.
- Welch t on decode: +0.057, t=0.23, 95 % CI [−0.44, +0.55] — no detectable change.
  Welch t on hit rate: −2.56 pp, t=−8.34 — real, but not reflected in decode.

## Failures, negative results, excluded arms

- **0.2.20 / engine 0.1.66 vs 0.1.47:** clean group prefill 367.9 vs 486.8 tok/s (−24.4 %),
  decode 33.7 vs 39.0 (−13.6 %); only `--vram-reserve-mib` was dropped. An earlier group is
  **void** (two instances competed for the GPU).
- `STRATA_ROUTE_PRIOR=0.5`: rejected, KL 0.0126 vs ~0.0012 baseline.
- `STRATA_Q8_SM60=1`: needs 3.5 GiB more VRAM; not viable at 651 MiB free.
- `--kv q4_0`: excluded — published Pascal result shows a deep-context collapse.
- `nvidia-smi -lgc 1531,1531`: driver reports "Setting locked GPU clocks is not supported".
- Cancelled requests, double-instance runs and cold-page-cache loads excluded from summaries.

## Limits

One GPU, one quant, one model; no multi-GPU, no batch, no context above 143K. Expert-slot counts
differed across some arms. Vision A/B used synthetic Chinese technical text, not production traffic.
No needle/recall test was run. Temperature matters: an earlier profile found 87–89 °C triggering
`SW Thermal Slowdown` and 1,531 → ~1,300 MHz; runs here were ~51–62 °C under load.

## Files and units

- `all_runs.csv` — one row per request: `arm,run,label,prompt_tokens,completion_tokens,
  ttft_ms,prefill_tps,decode_tps,decode_wall_s,total_s`. All timings are engine-reported;
  tokens are counts, rates are tokens/second, times are milliseconds or seconds as named.
- `df32/bench_*.json`, `scan3/bench_*.json` — untouched per-run JSON from the two A/B suites.
- `vision_prefill/vision_{on,off}.txt` — six paired prefill runs each, JSON lines.
- `configs/production.cfg.json` — scrubbed engine config (private paths removed).
- `verify.py` — recomputes medians from the JSON and checks them against the numbers in this README.

Paths on the reporting machine are private and were replaced with relative paths here.
