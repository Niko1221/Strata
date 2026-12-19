# Community benchmark on NVIDIA GeForce RTX 3070 Ti

Measured on 2026-12-12 by @vayshya. This is a quick speed-suite report from a PolyStrata 0.1.66 service. It is not a run of the current upstream Strata release and it is not a result from the draft standard protocol.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3070 Ti, 8 GiB VRAM; PCIe Gen4 x16.
- CPU: AMD Ryzen 7 5800X3D, 8 cores / 16 threads.
- Installed RAM: 31.9 GiB.
- Storage: WDC WD60EZAZ-00SF3B0 HDD/SATA; Samsung SSD 870 EVO 2TB SSD/SATA.
- OS: Windows 11 (10.0.26300); NVIDIA driver 621.40; driver-reported CUDA support up to 13.5.
- Software under test: PolyStrata project 0.1.66; engine 0.1.66. The server did not report a source commit (`strata_commit: null`). This is a PolyStrata-derived build, not a measurement of the current `Niko1221/Strata` main branch.
- Runner: `terminal/tools/strata_bench.py`, included as `strata_bench.py` in this report. The exact runner revision used for the measurement was not recorded.
- GPU telemetry snapshot recorded by the runner: power limit 290 W, draw 155.53 W, P-state P2, 59.44 °C. This is a snapshot, not a measured peak.
- Background workloads: not recorded.

## Model and configuration

- Model identifier: `tiel-coder-35b-a3b-ud-iq3_xxs`.
- Model repository, revision, original GGUF filename, and quantization metadata: not recorded separately. The identifier contains `ud-iq3_xxs`; the result JSON reports `quant: null`.
- Context: 32,768 tokens; parallel slots: 1.
- Settings: installed configuration unchanged; thinking off; temperature 0.
- KV type, streaming window, low-RAM mode, prefill size, and CPU worker override: not recorded.
- The server was already running at `http://127.0.0.1:8080`; the benchmark did not start or reload it.

The accompanying `configuration.json` is a sanitized metadata summary reconstructed from the result and the notes. It is not the original server configuration, which was not captured.

```text
python tools/strata_bench.py --url http://127.0.0.1:8080 --runs 3
```

## Method

The quick suite ran three measured repetitions per test. One warm-up chat and one 1K prompt were discarded. Model loading was not timed. Fresh-prompt tests used unique tags to prevent conversation-prefix reuse.

- Short chat: three short questions, up to 100 generated tokens each; 3 repetitions (9 requests).
- 4K and 16K prompts: freshly generated prompts, 24 generated tokens per request; 3 repetitions per length.
- Agent session: 3 sessions, each with an initial turn and five follow-up turns. Follow-ups resend the conversation and append project-document content. Cache metrics use the response usage and engine timing fields.
- Suite elapsed time: 120.25 seconds.
- Concurrency stage: not run. Long-prompt stage: not run.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Short chat | 224 (221–229) | 0 | 100 | 9 | not measured | 59.2 (45.2–66.3) | 0.952 (0.551–1.215) |
| 4K prompt, fresh | 4,025 | 0 | 24 | 3 | 2,291.9 (2,001.8–2,387.7) | not measured | 2.093 (1.777–2.535) |
| 16K prompt, fresh | 16,058 | 0 | 24 | 3 | 2,868.1 (2,820.8–2,874.0) | not measured | 6.220 (6.037–6.504) |
| Agent follow-up turns | 15,179 last-turn prompt median (15,175–15,188) | see cache details below | up to 64 | 15 follow-up turns | per-turn values in raw JSON | 50.4 (33.4–64.2) | 2.481 (1.585–4.534) |

Agent conversation-cache observations:

- Cache hit: 69.91% median (69.893–69.930), 3 sessions.
- Earlier-turn tokens reread per session: 5.
- New project-file tokens read once per session: 14,145.
- First-turn TTFT: 1.272 s median (1.145–1.369).

Raw JSON field units: `*_s` values are seconds; `*_ms` values are milliseconds; `*_tps` values are tokens per second; `*_tokens` values are token counts; `hit_pct` is a percentage. Each request records `ok` and `err`; aggregate objects record `median`, `min`, `max`, and `n`. The `prompt_tps_source` and `decode_tps_source` fields identify the timing source.

The full per-request measurements are in `results.json`. It preserves individual request values, including engine-reported `prompt_ms`, `decode_ms`, `prompt_tps`, and `decode_tps`, plus client-observed TTFT and total latency. No separate raw engine-log excerpt was retained; see `engine-log-status.md`.

## Correctness and limitations

- Correctness: not measured. This was a speed suite only.
- Failures: none recorded in `results.json`.
- This report is for the PolyStrata 0.1.66 service and the named model/configuration only. Do not compare it as if it were a current upstream Strata standard-protocol result.
- The run used an already-serving server. The server's source commit and original launch configuration were not recorded.
- Background GPU workloads were not recorded. GPU telemetry is a single snapshot, not a peak.
- No long-context, concurrency, or correctness suite was run.
- The draft standard protocol (`strata bench run`) was not run. This report must remain labelled as a quick community speed check.
