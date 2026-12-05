# Community benchmark on the Radeon 780M

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon 780M (gfx1103, integrated, shares the system DDR5; 8 GiB reported as VRAM), ROCm 10.1 in Docker (the tool's GPU detector does not read amdgpu, so it showed N/A)
- CPU: AMD Ryzen 7 255 w/ Radeon 780M Graphics (8 cores, 16 threads); installed RAM: 60.6 GiB; storage: zram0; nvme0n1 CT1000P310SSD8 nvme
- OS: Linux 7.3.4-300.fc45.x86_64; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.74, commit not a git checkout; engine strata-q4-lite-serve-0
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-compact
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 21.3 (20.9-21.6) | 0.72 (0.69-0.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 146.2 (146.1-146.3) | not measured | 27.51 (27.49-27.53) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 141.8 (141.3-142.0) | not measured | 113.28 (113.12-113.69) |
| agent session, follow-up turns | 14911 (14909-14915) at the last turn | see below | up to 64 | 3 | see below | 20.5 (19.6-20.9) | 21.86 (10.97-32.36) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 3.71 s (3.70-3.82). Corpus: `repo_docs` (6dd1bae3e343) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 143.1 | 3.823 | 21.6 |
| 1 | 4999 | 559 | 4440 | 138.3 | 32.109 | 20.4 |
| 2 | 6526 | 5056 | 1470 | 131.6 | 11.178 | 20.5 |
| 3 | 9813 | 6582 | 3231 | 132.7 | 24.364 | 20.4 |
| 4 | 11937 | 9869 | 2068 | 131.8 | 15.701 | 20.2 |
| 5 | 14909 | 11983 | 2926 | 133.9 | 21.855 | 20.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 864 s.
