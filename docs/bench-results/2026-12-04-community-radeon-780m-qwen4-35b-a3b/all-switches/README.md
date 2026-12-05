# Community benchmark on the Radeon 780M

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon 780M (gfx1103, integrated, shares the system DDR5; 8 GiB reported as VRAM), ROCm 10.1 in Docker (the tool's GPU detector does not read amdgpu, so it showed N/A)
- CPU: AMD Ryzen 7 255 w/ Radeon 780M Graphics (8 cores, 16 threads); installed RAM: 60.6 GiB; storage: zram0; nvme0n1 CT1000P310SSD8 nvme
- OS: Linux 7.3.4-300.fc45.x86_64; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.74.2, commit not a git checkout; engine strata-q4-lite-serve-0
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 26.1 (25.1-29.8) | 0.61 (0.59-0.65) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 321.4 (321.0-322.0) | not measured | 12.52 (12.49-12.53) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 321.4 (318.7-322.4) | not measured | 49.98 (49.82-50.41) |
| agent session, follow-up turns | 15593 (15578-15622) at the last turn | see below | up to 64 | 3 | see below | 23.8 (19.3-28.5) | 10.28 (5.51-17.06) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 1.87 s (1.84-1.95). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 280.8 | 1.951 | 15.5 |
| 1 | 5686 | 557 | 5129 | 300.9 | 17.061 | 25.3 |
| 2 | 7214 | 5744 | 1470 | 259.7 | 5.669 | 22.8 |
| 3 | 10496 | 7265 | 3231 | 281.6 | 11.482 | 23.8 |
| 4 | 12612 | 10544 | 2068 | 267.6 | 7.737 | 27.5 |
| 5 | 15578 | 12652 | 2926 | 283.1 | 10.346 | 21.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 444 s.
