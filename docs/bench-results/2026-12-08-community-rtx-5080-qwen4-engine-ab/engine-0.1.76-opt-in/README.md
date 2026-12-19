# Community benchmark on NVIDIA GeForce RTX 5080

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5080, 16 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 60.4 GiB; storage: sda     WDC WD40EZAZ-00SF3B0 sata; zram0; nvme0n1 CT1000P510SSD8       nvme
- OS: Linux 7.3.8-1-cachyos; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5
- Strata: project 0.1.75.2, commit not a git checkout; engine 0.1.76
- GPU detail (after the run, near idle): power_limit_w=360.00, power_draw_w=298.55, pcie=gen5 x16, pstate=P1, temp_c=64.97
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-custom-sc117-qwen4-abl
- Context: 1048576 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 180.6 (159.8-238.8) | 0.21 (0.16-0.23) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 7008.4 (6943.0-7009.6) | not measured | 0.60 (0.60-0.60) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 7486.2 (7439.4-7525.5) | not measured | 2.17 (2.16-2.19) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 7417.0 (7416.0-7437.5) | not measured | 4.36 (4.35-4.36) |
| agent session, follow-up turns | 15589 (15574-15592) at the last turn | see below | up to 64 | 3 | see below | 243.0 (217.0-261.5) | 0.51 (0.38-0.85) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.35 s (0.32-0.35). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1855.9 | 0.317 | 217.7 |
| 1 | 5688 | 559 | 5129 | 6198.2 | 0.854 | 217.0 |
| 2 | 7211 | 5741 | 1470 | 4111.9 | 0.383 | 237.3 |
| 3 | 10500 | 7269 | 3231 | 6753.8 | 0.505 | 228.3 |
| 4 | 12620 | 10552 | 2068 | 4935.6 | 0.445 | 261.5 |
| 5 | 15592 | 12666 | 2926 | 5720.4 | 0.539 | 247.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 43 s.
