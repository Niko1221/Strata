# Community benchmark on AMD Radeon RX 5700 XT

Measured on 2026-12-14 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 5700 XT, 8 GiB VRAM
- CPU: AMD Ryzen 5 3600 6-Core Processor (6 cores, 12 threads); installed RAM: 31.3 GiB; storage: sda     KINGSTON SA400S37480G      sata; sdb     DataTraveler 3.0           usb; nvme0n1 GIGABYTE GP-GSM2NE8128GNTD nvme
- OS: Linux 7.3.4-3-MANJARO; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 49.7 (44.3-68.1) | 0.64 (0.58-0.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 512.1 (511.8-512.4) | not measured | 7.88 (7.87-7.90) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 523.2 (510.6-552.1) | not measured | 30.73 (29.14-31.52) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 548.3 (482.6-565.7) | not measured | 58.55 (56.77-66.61) |
| agent session, follow-up turns | 14942 (14926-14953) at the last turn | see below | up to 64 | 3 | see below | 53.3 (41.4-61.3) | 7.49 (4.02-7.99) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14136 (14135-14139) new tokens of the files are read once); first turn (nothing cached) first token: 1.67 s (1.64-1.68). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 342.3 | 1.637 | 62.1 |
| 1 | 4047 | 557 | 3490 | 469.1 | 7.456 | 41.4 |
| 2 | 5709 | 4110 | 1599 | 405.8 | 4.025 | 50.7 |
| 3 | 9078 | 5772 | 3306 | 418.5 | 7.989 | 48.9 |
| 4 | 11941 | 9141 | 2800 | 439.4 | 6.475 | 49.0 |
| 5 | 14953 | 12004 | 2949 | 396.2 | 7.543 | 61.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 457 s.
