# Community benchmark on AMD Radeon RX 9070 XT

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 XT, 16 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 91.1 GiB; storage: sda     STORAGE DEVICE           usb; nvme0n1 Samsung SSD 9100 PRO 2TB nvme
- OS: Linux 7.0.0-44-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project ?, commit not a git checkout; engine 0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-unsloth-ud-iq4_xs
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 61.7 (52.7-84.8) | 0.53 (0.48-0.59) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1598.1 (1574.7-1598.3) | not measured | 2.54 (2.54-2.58) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2915.3 (2893.7-2922.9) | not measured | 5.54 (5.53-5.58) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2920.1 (2884.9-2923.4) | not measured | 11.01 (11.00-11.15) |
| agent session, follow-up turns | 9069 (9037-9100) at the last turn | see below | up to 64 | 3 | see below | 71.7 (42.5-105.6) | 1.04 (0.90-1.08) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.1 % (71.0-71.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8208 (8208-8209) new tokens of the files are read once); first turn (nothing cached) first token: 1.30 s (1.08-1.34). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 579.9 | 1.083 | 57.6 |
| 1 | 2276 | 634 | 1642 | 1860.8 | 0.908 | 63.4 |
| 2 | 3982 | 2339 | 1643 | 1777.8 | 0.951 | 65.8 |
| 3 | 5688 | 4045 | 1643 | 1635.2 | 1.033 | 70.2 |
| 4 | 7394 | 5751 | 1643 | 1585.1 | 1.064 | 64.3 |
| 5 | 9100 | 7457 | 1643 | 1554.1 | 1.085 | 53.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 114 s.
