# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30GHz (18 cores, 36 threads); installed RAM: 125.5 GiB; storage: sda  LOGICAL VOLUME sas
- OS: Linux 5.15.0-204-generic; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=125.43, pcie=gen2 x16, pstate=P2, temp_c=59
- Background workloads: not recorded (GPU power limit/draw read above); the card was verified otherwise idle by its dedicated operator immediately before the run (nvidia-smi reported 1 MiB used), and per-run NVML readings are in-line in results.json

## Model and configuration

- Model and quantization: qwen4-35b-a3b-iq3_xxs-q4lite
- Context: 16384 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata <user> (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 77.4 (72.3-91.7) | 0.49 (0.47-0.55) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 1945.3 (1943.9-1946.8) | not measured | 2.09 (2.09-2.09) |
| agent session, follow-up turns | 15594 (15591-15596) at the last turn | see below | up to 64 | 2 | see below | 87.0 (81.9-100.2) | 2.25 (1.52-3.17) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 1.02 s (0.93-1.11). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 598.7 | 0.931 | 64.4 |
| 1 | 5686 | 557 | 5129 | 1630.8 | 3.174 | 85.5 |
| 2 | 7211 | 5741 | 1470 | 977.9 | 1.525 | 81.9 |
| 3 | 10497 | 7266 | 3231 | 1364.0 | 2.395 | 93.2 |
| 4 | 12617 | 10549 | 2068 | 1169.9 | 1.793 | 84.4 |
| 5 | 15596 | 12670 | 2926 | 1315.7 | 2.251 | 88.6 |

### Skipped and failed

- skipped 16K: the context is 16384 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the <user>).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the <user>, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 50 s.
