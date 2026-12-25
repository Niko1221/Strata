# Community benchmark: Muse Glimmer 1.5 30B UD-Q4_K_XL on AMD Radeon RX 7900 XTX

Measured on 2026-12-23. Speed only — no quality/accuracy checks were run.
Custom HTTP scripts against a running Strata server, **not** `strata bench run`;
single run per configuration. The final chosen configuration is
`--kv q8_0 --kv-swa q8_0 --prefill-chunk 4096 --fast-exp2` (default draft-k),
chosen for KV-cache accuracy headroom, not for the highest decode speed.

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX, 23.98 GiB VRAM, RDNA3 (gfx1100); CPU: AMD Ryzen 7 7800X3D; RAM: 31.38 GiB; storage: not measured; PCIe link: not measured; power limits / background workloads: not measured.
- OS: Windows 11. AMD driver version: not measured. HIP/ROCm version: not measured.
- Strata desktop version: not measured. Engine: `0.1.91-windows-x86_64-hip` (arch `rdna3`), prebuilt release binary, not a source build. Baseline A ran on engine `0.1.90-windows-x86_64-hip` with `--kv auto`.
- Idle VRAM after the final restart: 20.46 / 23.98 GiB (3.53 GiB free), RAM 12.22 / 31.38 GiB (`/metrics`, `live.state=idle`).

## Model and configuration

- Model file: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, quantization `UD-Q4_K_XL`; repository and revision: not recorded.
- Draft (DFlash2): `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`; vision encoder: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`--vision-mode gpu`).
- Context: 65,536 tokens; parallel: 1.
- Sampling for all runs: `temperature=0`, `reasoning_effort=xhigh`, `stream=false`.

| Label | `user_args` (engine-started line) | Notes |
| --- | --- | --- |
| A baseline | `--kv auto` (resolved to fp16/fp16), chunk 256 | Engine 0.1.90, no `--fast-exp2` |
| B + draft-k 4 | `--kv q4_1 --kv-swa q8_0 --prefill-chunk 4096 --draft-k 4 --fast-exp2` | Engine 0.1.91 |
| B (default draft-k) | `--kv q4_1 --kv-swa q8_0 --prefill-chunk 4096 --fast-exp2` | Engine 0.1.91 |
| C chunk 2048 | `--kv q8_0 --kv-swa q8_0 --prefill-chunk 2048 --fast-exp2` | Engine 0.1.91; only standard run of C |
| C chunk 4096 (final) | `--kv q8_0 --kv-swa q8_0 --prefill-chunk 4096 --fast-exp2` | Engine 0.1.91; verified by fresh 3K + `/metrics` only |

```text
<ENGINE_DIR>\strata-glimmer.exe --serve --model <MODEL_DIR>\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --ctx 65536 --parallel 1 --draft <MODEL_DIR>\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --mmproj <MODEL_DIR>\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode gpu --kv q8_0 --kv-swa q8_0 --prefill-chunk 4096 --fast-exp2
```

## Method

- Strata runs: local HTTP script. Each run used a unique `Benchmark run <label>.` prefix so the prompt-prefix cache missed on the fresh part; warmup `max_tokens=16`, then 64 / 256 / 512 / 1024. Timings from `GET /metrics` diff (newest request entry) plus the response `timings`.
- Prompt throughput (net) = fresh prompt tokens (`prompt_total - reused`) / `prompt_ms` (`timings.prompt_per_second`). Standard runs reused ~140 of ~235 prompt tokens; fresh prefill runs had `reused=0`.
- Decode net = `completion_tokens / metrics.duration_s`. Decode gross = `predicted_per_second`. TTFT = `first_engine_token_s`. Draft acceptance = `draft_n_accepted / draft_n`. Memory = `hardware_after` (converted from bytes to GiB).
- Fresh-prefill runs: ~3,070-token prompt (28 repeated paragraphs), `max_tokens=64`, `reused=0`; one longer ~4,318-token pair under the `--draft-k 4` session (1096.5 / 1087.1 tok/s).
- LM Studio comparison: same prompt and sampling against LM Studio (llama.cpp, ROCm), model `glimmer@q4_k_xl`, context 65,536, DFlash2 draft. Timings from the server-log `print_timing` blocks; prefill/decode are **gross** (no reused-token split, no TTFT).
- Qwen4-35B-A3B (Strata + MTP) was only engine/architecture context for this machine and is not a Glimmer result.

## Results

### Standard runs (Strata), prompt ~235 tokens, ~140 reused

| Configuration | Generated | Runs | Prefill net tok/s | Decode net tok/s | TTFT s | Draft acc. |
| --- | ---: | ---: | --- | --- | --- | --- |
| A baseline fp16 / chunk 256 | 64 | 1 | 258.1 | 106.7 | 0.368 | 61/74 |
| A baseline fp16 / chunk 256 | 256 | 1 | 256.3 | 94.8 | 0.363 | 210/857 |
| A baseline fp16 / chunk 256 | 512 | 1 | 254.4 | 73.1 | 0.366 | 358/2357 |
| A baseline fp16 / chunk 256 | 1024 | 1 | 259.5 | 80.6 | 0.362 | 750/4364 |
| B + `--draft-k 4` q4_1/q8_0 / chunk 4096 | 64 | 1 | 260.1 | 106.7 | 0.365 | 61/63 |
| B + `--draft-k 4` q4_1/q8_0 / chunk 4096 | 256 | 1 | 245.7 | 82.6 | 0.379 | 194/440 |
| B + `--draft-k 4` q4_1/q8_0 / chunk 4096 | 512 | 1 | 252.0 | 68.3 | 0.369 | 370/1319 |
| B + `--draft-k 4` q4_1/q8_0 / chunk 4096 | 1024 | 1 | 260.2 | 62.4 | 0.362 | 677/2353 |
| B default-k q4_1/q8_0 / chunk 4096 | 64 | 1 | 257.3 | 106.7 | 0.369 | 61/76 |
| B default-k q4_1/q8_0 / chunk 4096 | 256 | 1 | 253.9 | 85.3 | 0.366 | 198/937 |
| B default-k q4_1/q8_0 / chunk 4096 | 512 | 1 | 257.0 | 83.9 | 0.362 | 382/2026 |
| B default-k q4_1/q8_0 / chunk 4096 | 1024 | 1 | 258.6 | 80.6 | 0.364 | 752/4219 |
| C chunk 2048 q8_0/q8_0 | 64 | 1 | 253.0 | 91.4 | 0.376 | 60/88 |
| C chunk 2048 q8_0/q8_0 | 256 | 1 | 246.9 | 80.0 | 0.377 | 197/979 |
| C chunk 2048 q8_0/q8_0 | 512 | 1 | 251.1 | 88.3 | 0.371 | 398/1926 |
| C chunk 2048 q8_0/q8_0 | 1024 | 1 | 251.5 | 77.6 | 0.374 | 746/4413 |

\* B + draft-k 4, 1024: decode gross 63.9 tok/s, decode net 62.4 tok/s.

Pooled draft acceptance (64–1024): A 18.02%, B + draft-k 4 31.19%, B default-k 19.19%, C chunk 2048 18.92%. Higher acceptance under `--draft-k 4` did not translate into higher decode net at 256–1024.

VRAM used (`hardware_after`, GiB): A 19.15–19.17, B + draft-k 4 20.28, B default-k 20.48–20.52, C chunk 2048 19.80–19.84. RAM used: 11.31–12.48 GiB depending on run.

### Fresh prefill, `reused=0`, `max_tokens=64`

| Configuration | Prompt tokens | Prefill tok/s | TTFT s | Decode gross tok/s |
| --- | ---: | ---: | ---: | ---: |
| `--draft-k 4` session | 3,069 | 1,116.4 | 2.750 | 255.3 |
| B default-k q4_1/q8_0 / chunk 4096 | 3,071 | 1,114.2 | 2.757 | 252.5 |
| C chunk 2048 q8_0/q8_0 | 3,073 | 1,047.7 | 2.934 | 250.2 |
| C chunk 4096 q8_0/q8_0 (final) | 3,076 | 1,082.5 | 2.842 | 248.0 |

Longer fresh prompts under `--draft-k 4`: 4,318 tokens → 1,096.5 tok/s (TTFT 3.939 s, 1 token); 4,316 tokens → 1,087.1 tok/s (TTFT 3.971 s, 64 tokens).

### LM Studio (ROCm, llama.cpp), prompt ~246 tokens

| Generated | Runs | Prefill gross tok/s | Decode gross tok/s | Decode net (wall) tok/s | Draft acc. |
| ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 1 | 856.4 | 189.47 | 98.9 | 55/55 |
| 256 | 1 | 865.9 | 110.96 | 97.7 | 198/388 |
| 512 | 1 | 866.7 | 93.33 | 88.3 | 377/928 |
| 1024 | 1 | 855.6 | 76.28 | 74.5 | 694/2290 |

Pooled draft acceptance (64–1024): 36.16%. TTFT not measured; gross values are not directly comparable to Strata net values (no reused-token split).

## Correctness and limitations

- Speed only. KV-cache quality / answer accuracy for `q4_1` vs `q8_0` was **not** measured; the final `q8_0/q8_0` choice is a precaution, not a measured accuracy gain.
- Single run per configuration; no medians or ranges. Standard 64–1024 runs for C were only recorded at chunk 2048 — the final chunk 4096 configuration was verified by the fresh 3K run and `/metrics` after a manual restart (ready line: `kv_global=q8_0 kv_swa=q8_0 ctx=65536 parallel=1 chunk=4096 swa_ring=6144 draft=1`), with no OOM or fallback after that start.
- `q8_0/q8_0` fit at 64K context with no OOM/chunk reset. Post-restart control probe (64 tokens, `temperature=0`, `reasoning_effort=xhigh`): prompt 177, `reused=0`, prefill 466.5 tok/s, TTFT 0.38 s, decode 106.0 tok/s, draft 52/158, `finish=length`.
- Related upstream discussion: chunk-cap issue #11034, DFlash2 stochastic/verify_split #11068, verify-width/draft-k #10977, WMMA/chunk 8192 PR #11010 (not applied), VRAM repack PR #11065 (not applied). Follow-ups: re-run standard sizes under final chunk 4096; add a KV-accuracy check.
- Full per-run numbers: [`results.json`](results.json). Engine start lines: [`engine-log-excerpt.txt`](engine-log-excerpt.txt).

## Follow-up: ABBA validation of #11064, #11276 and #11277 (2026-12-24)

Interleaved ABBA comparison (order A, C, C, A; 3 runs per case per session, medians of 6 runs per variant) on the same hardware as above: RX 7900 XTX 24 GB, Ryzen 7 7800X3D, 32 GB RAM, Windows 11, HIP/ROCm 7.2, engine 0.1.93-windows-x86_64-hip.

Model and settings: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, DFlash2 `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, ctx 65536, `--kv q8_0 --kv-swa q8_0 --fast-exp2`, `temperature=0`, `reasoning_effort=xhigh`. `--prefill-chunk` was not set; the scheduler chose chunk=512 in A and C.

| Variant | Prefill 3K (tok/s) | Decode 64 | Decode 256 | Decode 512 | Decode 1024 |
|---|---:|---:|---:|---:|---:|
| A: local #11064 (chunk=512) | 920.15 | 115.15 | 80.70 | 69.75 | 76.80 |
| B: combined #11064+#11276+#11277 | 867.75 | 124.55 | 80.30 | 71.40 | 78.80 |
| C: clean #11064+#11277 (without #11276) | 930.75 | 121.90 | 79.15 | 72.15 | 79.65 |

Delta vs A:

- B (combined): prefill −8.73%, decode 512 +2.88%, decode 1024 +3.01%.
- C (clean #11064+#11277): prefill +1.15% (noise, parity), decode 512 +3.44%, decode 1024 +3.71% (both C sessions above both A sessions).

Conclusion: for this configuration the best build is C — #11064 + #11277 without #11276: it preserves prefill (~931 tok/s) and gives a stable +3.4–3.7% on decode 512/1024. #11276 combined with chunk=512 regressed prefill by −8.73% on Windows/RDNA3 and is not recommended as-is.

Full A/C comparison data: [`abba_11064_11277_results.json`](abba_11064_11277_results.json) (B medians from the separate combined ABBA run). Engine start excerpts for sessions A1/C1: [`engine-log-excerpt-abba.txt`](engine-log-excerpt-abba.txt).
