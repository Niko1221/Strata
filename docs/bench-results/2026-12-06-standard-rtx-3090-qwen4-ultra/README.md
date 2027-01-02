# [Benchmark] Qwen4-35B-A3B Ultra on RTX 3090 (Ampere, sm_86): standard results + Loop silently off when model_name is changed

> Reported by @m-w-marker in [issue #8403](https://github.com/Niko1221/Strata/issues/8403).

Setup flagged RTX 30 / Ampere (sm_86) as "the engine is built for it, not run with this model yet", so here are results from a real run. I have the full `strata bench run` reports (README.md, results.json, outputs.jsonl) for all four runs and can share them if they are useful.

## Machine

- NVIDIA GeForce RTX 3090 24 GB (driver 610.88, CUDA 13.3), Windows 11 (10.0.26300)
- AMD Ryzen 9 9950X3D, 96 GB RAM, model files on a Samsung 990 PRO NVMe
- Strata 0.2.28 (Control 0.1.75.2), strata-q4-lite 0.1.75.1, main engine 0.1.73

## Results (standard-v1, median)

Measured with `strata bench run` (protocol strata-qwen38-thinking-v1-draft.1, still a draft). Only the first run is on the default track; the others changed the settings named in the row.

| Run | Decode tok/s | Prefill 4k | Prefill 16k | TTFT 16k | Sanity |
|---|---|---|---|---|---|
| Qwen4 Ultra, Loop off, default track (`--vram-reserve 1536`, no vision) | 92.3 / 88.3 / 86.2 | 1873 | 2065 | 7.95 s | 11/12 |
| Qwen4 Ultra, Loop off, vision on, `--vram-reserve 3072` | 91.2 / 89.4 / 90.0 | 1694 | 1623 | 10.11 s | 11/12 |
| Qwen4 Ultra, Loop on (2 passes), no vision | 42.8 / 41.2 / 40.2 | 983 | 1070 | 15.31 s | 9/12 |
| Qwen3.8-Flash-Next UD-IQ4_XS (for reference, MTP on, vision on, reserve 3072) | 91.4 / 91.9 / 88.6 | 1824 | 2995 | 5.50 s | 12/12 |

Decode columns are short / 4k / 16k. The sanity failures are all "not one strict JSON value" (I2 in every Qwen4 run; I1, I2 and R4 with Loop on).

Notes:
- Ultra spills on 24 GB as expected: 6918 experts on the card (17.1 GiB), 3322 in pinned RAM (6.2 GiB), 0 drive reads. MTP auto-off on this card worked as described.
- Vision on Ultra works on this card: `--vision-reserve-mib 0` was added automatically, and a test picture was encoded on the GPU in 0.81 s.
- Raising `--vram-reserve` from 1536 to 3072 kept decode the same but cost about 21 % of 16k prefill.

## Possible bug: Loop flags dropped without a warning when `model_name` is changed

```text
Problem: Loop (2 steps) is silently off when the run config's model_name is not a known build name.
Environment: Strata 0.2.28 (Control 0.1.75.2), strata-q4-lite 0.1.75.1, Windows 11, RTX 3090 24 GB, Qwen4-35B-A3B Ultra (.strata, PLE Q8_0)
Reproduce:
  1. strata install --family qwen4-35b-a3b --model Ultra --loop on --setup --no-start --yes
  2. Copy the run config strata-qwen4-35b-a3b-ultra.json to a new file and set "model_name": "qwen4-35b-a3b-ultra-loop" (qwen4_loop key and --loop-adapter/--loop-passes args left as setup wrote them)
  3. strata profile create qwen4-ultra-loop --from-config <copy>; strata bench run --profile qwen4-ultra-loop
Expected: the engine starts with --loop-adapter ... --loop-passes 2, or a line says Loop was turned off and why.
Actual: the engine start line in the log has no --loop-adapter / --loop-passes, nothing is printed, and decode runs at the Loop-off speed (~88 tok/s). With model_name set back to "qwen4-35b-a3b-ultra", the same config starts with Loop and decode drops to ~42 tok/s.
Evidence: engine start lines from the run config's log, before and after the fix (paths shortened):
  strata-q4-lite.exe --serve --model ...Ultra.strata --ple-gguf ...PLE-Q8_0.gguf --max-ctx 262144 --kv int8 --vram-reserve 1536
Reproduction status: reproduced locally. The suspected code path is from reading the source (unconfirmed static analysis): in serve/qwen4_kind.py (around line 325) build = build_of_model_name(cfg["model_name"]) is None for an unknown name, loop_ready(None) is False, so ALL_LOOP_FLAGS are removed.
```

Suggestion: fall back to `build_of_file(model_arg(args))` there too (as is done a few lines earlier), or print a line when a configured `qwen4_loop` key is dropped.
## Small coding check (not a standard suite, just for context)

3 Python tasks (interval merge, LRU cache, expression parser without eval), 2 runs each, no token cap, solutions checked by unit tests:

| | Passed | Avg time per task | Avg reasoning chars |
|---|---|---|---|
| Flash-Next | 6/6 | 9.1 s | 2458 |
| Qwen4 Ultra | 5/6 | 14.5 s | 2140 |
| Qwen4 Ultra + Loop | 6/6 | 27.5 s | 2348 |

Small sample. Loop did not shorten the reasoning on these tasks.
