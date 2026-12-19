# Community benchmark on NVIDIA GeForce RTX 5080

Measured on 2026-12-19 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5080, 16 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 60.4 GiB; storage: sda     WDC WD40EZAZ-00SF3B0 sata; zram0; nvme0n1 CT1000P510SSD8       nvme
- OS: Linux 7.3.8-1-cachyos; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5
- Strata: project ?, commit not a git checkout; engine 0.1.79
- GPU detail (after the run, near idle): power_limit_w=360.00, power_draw_w=296.36, pcie=gen5 x16, pstate=P1, temp_c=63.65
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 179.8 (137.4-228.6) | 0.23 (0.17-0.27) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 6841.4 (5038.2-6922.7) | not measured | 0.61 (0.61-0.82) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 7480.3 (7459.8-7548.5) | not measured | 2.18 (2.16-2.18) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 7423.9 (7416.9-7427.3) | not measured | 4.35 (4.35-4.36) |
| agent session, follow-up turns | 9015 (9011-9015) at the last turn | see below | up to 64 | 3 | see below | 262.9 (194.8-468.9) | 0.36 (0.32-0.39) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.35 s (0.35-0.42). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1376.0 | 0.419 | 205.3 |
| 1 | 2199 | 559 | 1640 | 5448.5 | 0.324 | 194.8 |
| 2 | 3903 | 2262 | 1641 | 4980.3 | 0.353 | 228.9 |
| 3 | 5607 | 3966 | 1641 | 4777.3 | 0.368 | 311.6 |
| 4 | 7311 | 5670 | 1641 | 4629.1 | 0.378 | 321.0 |
| 5 | 9015 | 7374 | 1641 | 4564.7 | 0.385 | 458.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 42 s.
