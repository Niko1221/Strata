# Community benchmark on AMD Radeon RX 9070 XT

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 XT, 16 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 91.1 GiB; storage: sda     STORAGE DEVICE           usb; nvme0n1 Samsung SSD 9100 PRO 2TB nvme
- OS: Linux 7.0.0-44-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project ?, commit not a git checkout; engine strata-inkling-0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: inkling-2-mini-sq-20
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
| short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 32.5 (29.0-48.4) | 0.43 (0.42-0.47) |
| 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 cap | 3 | 1058.3 (1055.9-1060.6) | not measured | 3.86 (3.85-3.87) |
| 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 cap | 3 | 1083.0 (1082.9-1088.7) | not measured | 14.91 (14.83-14.91) |
| 32K prompt, fresh | 32208 (32208-32208) | 0 (0-0) | 24 cap | 3 | 1045.9 (1040.2-1053.8) | not measured | 30.82 (30.59-30.99) |
| agent session, follow-up turns | 11494 (11491-11514) at the last turn | see below | up to 64 | 3 | see below | 30.0 (26.9-39.7) | 3.24 (2.82-3.39) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.3 % (69.2-69.3); earlier-turn tokens read again per session: 261 (260-324) (earlier turns that the cache did not hold; the 10642 (10619-10656) new tokens of the files are read once); first turn (nothing cached) first token: 1.31 s (1.31-1.31). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 556 | 0 | 556 | 394.4 | 1.313 | 36.1 |
| 1 | 2732 | 555 | 2177 | 702.3 | 2.83 | 39.4 |
| 2 | 4911 | 2731 | 2180 | 638.4 | 3.16 | 29.9 |
| 3 | 7090 | 4910 | 2180 | 692.8 | 3.249 | 30.3 |
| 4 | 9289 | 7089 | 2200 | 683.8 | 3.323 | 29.9 |
| 5 | 11494 | 9288 | 2206 | 607.4 | 3.351 | 32.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 271 s.
