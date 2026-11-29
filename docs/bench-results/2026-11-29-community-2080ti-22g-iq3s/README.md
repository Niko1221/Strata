# Community benchmark on one RTX 2080 Ti 22 GB (sm_75): a Swift-derived Flash-Next IQ3_S, tuning arms in one session

Measured on 2026-11-29/30 by **pemwong**. The model is **Swift-Qwen3.8-Flash-Next IQ3_S**, a
community repack of the Flash-Next line — per the benchmark guide this is **not** comparable to
original Flash-Next IQ3_S, so every number below is an **internal comparison within one session on
one card**, reported under its own pack description. No published baseline exists for this pack.

Headline: re-enabling `STRATA_ROUTE_TAIL_SKIP=7` raised the decode median from **50.52 (n=1
baseline)** to **59.55 (n=4)** in the same session; the 4-sample tail7 set is solid
(58.65–62.80, sd 1.89), the baseline is a single point, so the jump is an observation, not a
controlled A/B.

## Hardware and software

- **GPU:** NVIDIA GeForce RTX 2080 Ti, **22 GB** VRAM (modded), sm_75, single card.
- **OS:** Windows 11 (build 26300.9711). **RAM:** ~54–57 GiB free at each baseline start
  (free-after column in `ab-results.csv`; total RAM not recorded).
- **Strata 0.2.23, engine 0.1.70** (stock release, no source build).

## Model and configuration

- **Swift-Qwen3.8-Flash-Next IQ3_S** (community repack of the Flash-Next line; not the original
  pack — see scope note above).
- KV `int8`; conversation-cache-min-tokens **192** (adopted, see arms); sm_75 kernel family left at
  the engine default (on). Full sanitized config: `strata-swift-iq3_s.example.json` (no keys, no
  local paths).

## Method

Driver: `sweep.py` (included in this directory; supports `--interleave` for order-balanced
A,B,A,B runs).

- Each variant is a **fresh engine process** (a stale engine on the port poisons the whole run —
  the driver refuses to measure if the port answers before startup).
- Cold start ~30 s per variant; one warm-up chat not counted.
- Four arms: three short chats (chat / code / tool) + one ~4k-token prompt; `decode_med` is the
  median of the three short chats. Decode uses the server's per-token decode window (the stream
  `usage` decode time), **not** output-tokens ÷ total-request-time, so the 4k arm's TTFT never
  enters decode. When a build returns no `usage`, the driver records `tok_s = n/a` (no estimation).
- TTFT = first streamed token. Every run is kept, including drift repeats and negatives.

## Results (all runs kept)

`decode_med` = median of chat/code/tool; the 4k arm is separate. From one session, one card.

| variant | decode_med | chat | code | tool | prefill4k | prefill4k_ttft | note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R1-baseline | 50.52 | 54.22 | 50.52 | 49.97 | 41.76 | 7.20 | config as-is; expert arena grab, ~54 GiB free (n=1 baseline) |
| R2-tail7 | **62.80** | 63.61 | 62.80 | 59.25 | 60.88 | 7.17 | `STRATA_ROUTE_TAIL_SKIP=7` |
| B1-confirm | 59.43 | 60.83 | 59.43 | 52.94 | 60.63 | 7.41 | repeat of R2 (drift) |
| C1-tail7ref | 59.67 | 59.67 | 63.47 | 53.30 | 61.80 | 7.14 | tail7, full reasoning output |
| F1-ref (supp) | 58.65 | — | — | — | 49.60 | 7.51 | tail7 live, temp 0 (completes the n=4 set) |
| R3-suffixdraft | 57.58 | 59.62 | 57.58 | 56.42 | 50.47 | 7.39 | prompt-lookup drafting; draft accept 6/8, slower |
| R4-dotx4off | 54.46 | 54.46 | 57.91 | 51.97 | 59.35 | 7.68 | `STRATA_DOT_X4=0` |
| B3-convcache4096 | 55.64 | 60.53 | 55.64 | 53.81 | 52.88 | 7.39 | conversation cache → 4096 MiB |
| B4-specminp080 | 54.67 | 59.35 | 54.67 | 50.23 | 54.07 | 7.42 | draft accept threshold 0.70→0.80 |
| B2-sm75off | 54.51 | 56.56 | 54.51 | 49.46 | 51.59 | 7.98 | `STRATA_SM75_PERF=0` |
| C2-sm75off | 60.07 | 60.07 | 60.08 | 50.02 | 60.77 | 7.68 | sm_75 off recheck |
| C3-dotx4off | 54.02 | 55.07 | 54.02 | 45.78 | 60.40 | 7.76 | dot_x4 off recheck |
| B5-kvq4 | 54.59 | 60.73 | 54.59 | 50.89 | 52.02 | **10.29** | KV int8→q4_0; 4k TTFT **+43%**, decode ~unchanged |
| D1-pin0 | 59.23 | 59.93 | 59.23 | 52.72 | 59.24 | 7.19 | pin reserve 0; `cudaHostRegister` long-FAILED (Linux-only? here Windows) |

Supplementary set (`ab-results-supplement.csv`): F1 temp 0 → 58.65, F3 temp 0.8 same config →
52.22 (**−11%**, single sample, per-sample table not kept — reported as an observation, not a
conclusion); F4 `STRATA_SPEC_COUPLED=1` → 54.44 (single sample, not adopted).

## Limitations

- **The baseline is n=1** and not order-interleaved: the 50.52 → 59.55 jump is not a controlled
  A/B. The n=4 tail7 median and range are solid.
- **sm_75 kernel family: direction unstable.** Disabling it gave 54.51 (B2) and 60.07 (C2) — the
  10% spread fights the 58.65–62.80 noise band, so the effect is unverified; the family is left at
  the engine default (on).
- The 128K context sweep, the 50-prompt quality gate, and an n≥3 interleaved resweep of
  `tail_skip=7` were **not** run; nothing about them is claimed.
- One machine, one card, one model pack, one session. All comparisons are within-session only.

## Files in this report

- `README.md` — this report
- `ab-results.csv`, `ab-results-supplement.csv` — all runs, including drift repeats and negatives
- `sweep.py` — the measurement driver (`py_compile` clean)
- `strata-swift-iq3_s.example.json` — sanitized config (no keys, no local paths)
