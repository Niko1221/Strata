# Community benchmark on NVIDIA GeForce RTX 4070

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070, 12 GiB VRAM
- CPU: AMD Ryzen 7 <host> 8-Core Processor (8 cores, 16 threads); installed RAM: 61.0 GiB; storage: nvme1n1 Samsung SSD 970 EVO 500GB nvme; nvme0n1 Samsung SSD 980 500GB     nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 620.70.06; CUDA (driver supports up to): 13.5
- Strata: project ?, commit not a git checkout; engine 0.1.75.1
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=186.91, pcie=gen4 x16, pstate=P2, temp_c=57.80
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 134.2 (127.9-144.7) | 0.26 (0.23-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 4188.4 (4169.7-4300.4) | not measured | 0.97 (0.95-0.98) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4551.5 (4536.7-4618.9) | not measured | 3.55 (3.50-3.56) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 4544.0 (4543.9-4584.8) | not measured | 7.08 (7.02-7.08) |
| agent session, follow-up turns | 9015 (9015-9015) at the last turn | see below | up to 64 | 3 | see below | 219.0 (128.1-226.4) | 0.58 (0.49-0.59) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.52 s (0.44-0.53). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1281.4 | 0.438 | 132.3 |
| 1 | 2199 | 559 | 1640 | 3387.7 | 0.496 | 128.1 |
| 2 | 3903 | 2262 | 1641 | 3037.2 | 0.553 | 133.6 |
| 3 | 5607 | 3966 | 1641 | 2898.3 | 0.579 | 187.0 |
| 4 | 7311 | 5670 | 1641 | 2859.4 | 0.587 | 224.6 |
| 5 | 9015 | 7374 | 1641 | 2848.5 | 0.59 | 219.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 62 s.
