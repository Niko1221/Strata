# Community benchmark on AMD Radeon

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2133 CPU @ 3.60GHz (6 cores, 6 threads); installed RAM: 62.5 GiB; storage: not read
- OS: Linux 7.3.3-300.fc45.x86_64; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project ?, commit not a git checkout; engine 0.1.74
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 | not measured | 70.6 (62.3-86.6) | 0.55 (0.54-0.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 1 | 1183.9 (1183.9-1183.9) | not measured | 3.43 (3.43-3.43) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 1 | 1139.6 (1139.6-1139.6) | not measured | 14.13 (14.13-14.13) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 1 | 1422.8 (1422.8-1422.8) | not measured | 22.57 (22.57-22.57) |
| agent session, follow-up turns | 9016 (9016-9016) at the last turn | see below | up to 64 | 1 | see below | 138.6 (69.6-140.0) | 2.08 (1.81-2.10) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 1.56 s (1.56-1.56). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 355.8 | 1.565 | 76.5 |
| 1 | 2200 | 560 | 1640 | 921.5 | 1.808 | 69.6 |
| 2 | 3904 | 2263 | 1641 | 820.3 | 2.029 | 138.6 |
| 3 | 5608 | 3967 | 1641 | 801.4 | 2.081 | 139.1 |
| 4 | 7312 | 5671 | 1641 | 795.7 | 2.093 | 137.3 |
| 5 | 9016 | 7375 | 1641 | 790.7 | 2.103 | 140.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 68 s.
