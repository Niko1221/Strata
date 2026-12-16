# Community benchmark on Radeon 8050S Graphics

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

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

Run by `python tools/strata_bench.py --clients 4 --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 | not measured | 39.8 (39.1-40.6) | 0.30 (0.30-0.31) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 1 | 576.3 (576.3-576.3) | not measured | 6.99 (6.99-6.99) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 1 | 547.1 (547.1-547.1) | not measured | 29.37 (29.37-29.37) |
| agent session, follow-up turns | 15618 (15618-15618) at the last turn | see below | up to 64 | 1 | see below | 39.7 (38.5-40.2) | 5.74 (2.96-9.52) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14820 (14820-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.95 s (0.95-0.95). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 576.4 | 0.955 | 43.5 |
| 1 | 5688 | 559 | 5129 | 539.9 | 9.518 | 40.2 |
| 2 | 7219 | 5749 | 1470 | 499.5 | 2.956 | 40.0 |
| 3 | 10514 | 7282 | 3232 | 511.3 | 6.337 | 38.5 |
| 4 | 12639 | 10571 | 2068 | 499.6 | 4.156 | 39.4 |
| 5 | 15618 | 12692 | 2926 | 511.1 | 5.741 | 39.7 |

### Concurrency: 4 clients

Total 69.1 tok/s (69.1-69.1); first token p50 0.987 s, p95 1.04 s; request latency p50 7.365 s, p95 7.402 s; errors 0. Server parallel slots: 4 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 96 s.
