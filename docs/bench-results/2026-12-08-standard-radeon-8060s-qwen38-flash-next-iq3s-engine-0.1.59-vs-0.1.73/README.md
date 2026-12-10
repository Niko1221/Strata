# [Benchmark] Radeon 8060S (Strix Halo laptop, Windows) / Qwen3.8-Flash-Next IQ3_S: engine 0.1.59 vs 0.1.73, standard-v1

Results only, no engine changes. Two `strata bench run` standard-v1 runs (protocol `strata-qwen38-thinking-v1-draft.1`, draft) on the same machine, profile and model, one before and one after `strata update` moved the engine from 0.1.59 to 0.1.73 (Control 0.1.56 to 0.1.76). This follows up on #5182, as the maintainers invited ("if you measure again ... open a new report").

## Machine

- ASUS ProArt PX13 (HN7306EAC) laptop, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB LPDDR5X-8000 with a 96 GB BIOS carve-out (Windows sees 31.6 GiB)
- Windows 11 build 26300, AMD driver 32.0.32015.7029, plugged in, Performance power plan, BIOS HN7306EAC.310
- Background: the local AI service that normally shares this GPU was paused; desktop session only
- Model: Qwen3.8-Flash-Next IQ3_S (pack `iq3_s`), context 131072, `--kv int8`, `--spec 4`, `--expert-cache 10240` (fixed, not auto, to leave memory headroom for a second model on this machine), track default
- Strata release 0.2.28 feed (signed, sequence 150); `strata update --yes` test-started the new engine and answered one token before switching (log attached)

## Results (standard-v1, median of 3, min-max in the run folders)

| | Engine 0.1.59 | Engine 0.1.73 |
| --- | ---: | ---: |
| short: decode tok/s | 29.4 | 31.6 |
| short: first token | 1.53 s | 1.25 s |
| 4K prompt: prompt tok/s | 216.8 | 310.3 |
| 4K prompt: decode tok/s | 23.2 | 22.6 |
| 4K prompt: first token | 18.95 s | 13.27 s |
| 16K prompt: prompt tok/s | 539.3 | 708.2 |
| 16K prompt: decode tok/s | 28.2 | 28.2 |
| 16K prompt: first token | 30.47 s | 23.23 s |
| Sanity checks | 12 of 12 | 12 of 12 |
| Requests | 21 of 21, 0 failed | 21 of 21, 0 failed |
| Time after load | 7 min 31 s | 6 min 45 s |

Prompt reading is 43% (4K) and 31% (16K) faster on 0.1.73; decode is unchanged within the run-to-run spread.

## Limits

- One run per engine version, not interleaved: the 0.1.73 run came after the update, the same morning, with a model reload in between. The prompt-speed spread inside each run is wide (4K: 193-281 tok/s before, 240-327 after), so the 4K gain is less certain than the 16K one.
- All 4K and 16K requests (3 of 3 each, both engines) reached the 512-token cap while still thinking, so the tool lists them as truncated, as its README says; decode and prompt speeds are the engine's own timings and are unaffected, total times are not answer times.
- The engine arguments are the ones from our own profile (expert cache fixed at 10240), not setup's defaults, so absolute speeds are not comparable with runs that use auto.
- Not run: concurrency, other quantizations, Qwen4, role checks beyond the twelve sanity checks.

## Files

- `standard-engine-0.1.59/`, `standard-engine-0.1.73/`: the folders `strata bench run` wrote, unedited (README.md, config.json, results.json, outputs.jsonl, engine.log, provenance/)
- `strata-update-0.1.59-to-0.1.73.log`: the `strata update --yes` output

Prepared with an AI assistant (Claude Code), which ran the commands; the numbers are copied from the attached files, and the benchmark folders were not edited.
