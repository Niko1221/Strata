# Community benchmark on Radeon 8050S Graphics

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Radeon 8050S Graphics, 0 GiB VRAM
- CPU: AMD RYZEN AI MAX PRO 390 w/ Radeon 8050S (12 cores, 24 threads); installed RAM: 29.9 GiB; storage: nvme0n1 SAMSUNG MZVL22T0HBLB-00BH1 nvme
- OS: Linux 7.0.0-44-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.77, commit not a git checkout; engine strata-q4-lite-serve-0
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: strata/qwen4-35b-a3b-compact
- Context: 65536 tokens; parallel slots: 4
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 4` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 40.5 (34.4-42.0) | 0.29 (0.27-0.30) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 731.5 (730.7-735.0) | not measured | 5.50 (5.48-5.51) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 715.2 (709.6-720.3) | not measured | 22.47 (22.32-22.65) |
| agent session, follow-up turns | 15605 (15604-15624) at the last turn | see below | up to 64 | 3 | see below | 39.2 (35.7-40.6) | 4.72 (2.33-8.01) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.89 s (0.85-0.93). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 617.6 | 0.892 | 43.7 |
| 1 | 5688 | 559 | 5129 | 676.0 | 7.605 | 40.3 |
| 2 | 7217 | 5747 | 1470 | 622.1 | 2.375 | 40.5 |
| 3 | 10507 | 7276 | 3231 | 643.1 | 5.039 | 39.7 |
| 4 | 12631 | 10563 | 2068 | 628.7 | 3.305 | 40.6 |
| 5 | 15605 | 12679 | 2926 | 656.2 | 4.476 | 40.0 |

### Concurrency: 4 clients

Total 63.3 tok/s (63.1-66.7); first token p50 0.992 s, p95 1.055 s; request latency p50 7.977 s, p95 8.099 s; errors 0. Server parallel slots: 4 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 238 s.
