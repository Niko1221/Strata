# Community benchmark on NVIDIA GeForce RTX 4070

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070, 12 GiB VRAM
- CPU: AMD Ryzen 7 <host> 8-Core Processor (8 cores, 16 threads); installed RAM: 61.0 GiB; storage: nvme1n1 Samsung SSD 970 EVO 500GB nvme; nvme0n1 Samsung SSD 980 500GB     nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 620.70.06; CUDA (driver supports up to): 13.5
- Strata: project ?, commit not a git checkout; engine 0.1.75.1
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=182.58, pcie=gen4 x16, pstate=P2, temp_c=57.94
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 131072 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 103.5 (99.2-105.2) | 0.24 (0.23-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 4233.8 (4209.4-4264.8) | not measured | 0.96 (0.96-0.97) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4656.5 (4599.8-4670.9) | not measured | 3.47 (3.46-3.51) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 4614.2 (4590.4-4657.9) | not measured | 6.97 (6.91-7.01) |
| agent session, follow-up turns | 9015 (9015-9025) at the last turn | see below | up to 64 | 3 | see below | 297.4 (102.9-336.5) | 0.55 (0.48-0.58) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.49 s (0.38-0.54). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1479.7 | 0.381 | 105.3 |
| 1 | 2199 | 559 | 1640 | 3423.1 | 0.491 | 102.9 |
| 2 | 3903 | 2262 | 1641 | 3133.5 | 0.536 | 336.5 |
| 3 | 5607 | 3966 | 1641 | 3055.3 | 0.55 | 290.8 |
| 4 | 7311 | 5670 | 1641 | 2970.1 | 0.566 | 294.1 |
| 5 | 9015 | 7374 | 1641 | 2952.0 | 0.57 | 297.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 64 s.
