# Community benchmark on NVIDIA GeForce RTX 5080

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5080, 16 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 60.4 GiB; storage: sda     WDC WD40EZAZ-00SF3B0 sata; zram0; nvme0n1 CT1000P510SSD8       nvme
- OS: Linux 7.3.8-1-cachyos; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5
- Strata: project 0.1.75.2, commit not a git checkout; engine 0.1.74
- GPU detail (after the run, near idle): power_limit_w=360.00, power_draw_w=309.10, pcie=gen5 x16, pstate=P1, temp_c=71.43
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 205.4 (176.5-229.0) | 1.63 (0.16-8.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 5776.7 (5426.6-5792.5) | not measured | 0.71 (0.71-10.69) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 6195.5 (6119.9-6347.5) | not measured | 2.61 (2.55-2.65) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 6275.7 (6268.5-6289.5) | not measured | 5.13 (5.12-5.14) |
| agent session, follow-up turns | 15575 (15563-15579) at the last turn | see below | up to 64 | 3 | see below | 220.4 (205.9-248.9) | 0.56 (0.38-0.99) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.2-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.34 s (0.33-0.34). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1748.3 | 0.326 | 198.9 |
| 1 | 5688 | 559 | 5129 | 5265.9 | 0.993 | 205.9 |
| 2 | 7210 | 5740 | 1470 | 3938.9 | 0.39 | 220.4 |
| 3 | 10494 | 7263 | 3231 | 5497.7 | 0.605 | 224.2 |
| 4 | 12607 | 10539 | 2068 | 4683.0 | 0.457 | 231.8 |
| 5 | 15579 | 12653 | 2926 | 5436.6 | 0.556 | 243.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 120 s.
