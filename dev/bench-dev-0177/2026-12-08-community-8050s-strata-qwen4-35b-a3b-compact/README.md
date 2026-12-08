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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 42.9 (42.7-43.2) | 0.27 (0.26-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 765.2 (759.5-766.8) | not measured | 5.26 (5.25-5.30) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 731.4 (724.8-736.8) | not measured | 21.98 (21.82-22.18) |
| agent session, follow-up turns | 15601 (15589-15603) at the last turn | see below | up to 64 | 3 | see below | 37.9 (35.5-40.8) | 4.40 (2.28-7.53) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.84 s (0.83-0.89). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 619.4 | 0.889 | 42.7 |
| 1 | 5688 | 559 | 5129 | 689.2 | 7.46 | 40.8 |
| 2 | 7212 | 5742 | 1470 | 633.0 | 2.333 | 40.4 |
| 3 | 10501 | 7270 | 3231 | 656.2 | 4.94 | 39.8 |
| 4 | 12627 | 10559 | 2068 | 638.2 | 3.257 | 40.1 |
| 5 | 15601 | 12675 | 2926 | 668.7 | 4.392 | 39.3 |

### Concurrency: 4 clients

Total 68.7 tok/s (68.7-71.5); first token p50 0.928 s, p95 0.996 s; request latency p50 7.334 s, p95 7.448 s; errors 0. Server parallel slots: 4 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 228 s.
