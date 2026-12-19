# Community benchmark on NVIDIA GeForce RTX 5070 Ti

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070 Ti, 16 GiB VRAM
- CPU: AMD Ryzen 9 9950X 16-Core Processor (16 cores, 32 threads); installed RAM: 61.7 GiB; storage: Samsung SSD 990 EVO Plus 2TB SSD/NVMe; Samsung SSD 9100 PRO 1TB SSD/NVMe
- OS: Windows 11 (10.0.26300); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Context: 262144 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 2 --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 248.7 (226.2-371.3) | 0.17 (0.14-0.21) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 6308.9 (1409.5-6316.8) | not measured | 0.67 (0.67-2.88) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 7488.7 (3928.0-7579.2) | not measured | 2.18 (2.15-4.13) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 7538.1 (7495.8-7749.7) | not measured | 4.30 (4.17-4.32) |
| agent session, follow-up turns | 15622 (15586-15636) at the last turn | see below | up to 64 | 3 | see below | 280.4 (238.5-322.8) | 0.58 (0.38-4.35) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.4); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.40 s (0.36-0.66). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 835.1 | 0.664 | 313.8 |
| 1 | 5689 | 560 | 5129 | 1186.4 | 4.349 | 280.4 |
| 2 | 7215 | 5745 | 1470 | 801.7 | 1.867 | 246.5 |
| 3 | 10502 | 7271 | 3231 | 1183.7 | 2.764 | 238.5 |
| 4 | 12617 | 10549 | 2068 | 1069.6 | 1.961 | 322.8 |
| 5 | 15586 | 12660 | 2926 | 1525.1 | 1.95 | 255.4 |

### Concurrency: 2 clients

Total 330.2 tok/s (253.9-358.4); first token p50 0.216 s, p95 0.357 s; request latency p50 0.745 s, p95 1.007 s; errors 0. Server parallel slots: 2 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 62 s.
