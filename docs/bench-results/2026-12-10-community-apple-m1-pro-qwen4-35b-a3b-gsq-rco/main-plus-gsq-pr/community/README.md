# Community benchmark on Apple M1 Pro

Measured on 2026-12-10 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Apple M1 Pro, 29 GiB VRAM
- CPU: arm (10 cores, 10 threads); installed RAM: 32.0 GiB; storage: APPLE SSD AP1024R
- OS: Darwin 27.0.0; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.78, commit not a git checkout; engine 0.1.75.1-metal
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-strata-gsq-64k
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 31.0 (28.6-34.2) | 1.14 (1.09-1.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 302.0 (288.8-302.6) | not measured | 13.35 (13.33-13.96) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 296.8 (292.8-297.0) | not measured | 54.16 (54.13-54.89) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 293.5 (291.0-294.4) | not measured | 109.27 (108.93-110.19) |
| agent session, follow-up turns | 15644 (15641-15644) at the last turn | see below | up to 64 | 3 | see below | 30.9 (28.3-32.8) | 10.43 (5.58-19.06) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.4 % (71.4-71.4); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 2.86 s (2.41-3.69). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 230.4 | 2.41 | 33.0 |
| 1 | 5714 | 585 | 5129 | 269.8 | 19.06 | 31.4 |
| 2 | 7243 | 5773 | 1470 | 248.1 | 5.974 | 30.5 |
| 3 | 10534 | 7303 | 3231 | 261.5 | 12.408 | 29.2 |
| 4 | 12659 | 10591 | 2068 | 254.8 | 8.168 | 32.2 |
| 5 | 15641 | 12715 | 2926 | 265.0 | 11.086 | 28.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 793 s.
