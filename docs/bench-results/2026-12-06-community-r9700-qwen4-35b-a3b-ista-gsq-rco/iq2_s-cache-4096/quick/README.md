# Community benchmark on AMD Radeon AI PRO R9700

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon AI PRO R9700, 32 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 60.7 GiB; storage: sda     ST8000VN002-2ZM188           sata; nvme1n1 CT4000T710SSD8               nvme; nvme0n1 Samsung SSD 990 EVO Plus 2TB nvme
- OS: Linux 7.0.0-42-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.75.2, commit not a git checkout; engine 0.1.75.2
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq2_s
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 75.8 (74.1-78.3) | 0.32 (0.30-0.40) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2882.1 (2803.3-2900.6) | not measured | 1.42 (1.40-1.45) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3055.6 (2992.5-3097.8) | not measured | 5.28 (5.21-5.39) |
| agent session, follow-up turns | 15621 (15604-15626) at the last turn | see below | up to 64 | 3 | see below | 76.2 (73.4-81.9) | 1.51 (0.88-4.19) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.70 s (0.69-1.27). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 813.6 | 0.687 | 75.9 |
| 1 | 5701 | 572 | 5129 | 2110.0 | 2.456 | 73.4 |
| 2 | 7228 | 5758 | 1470 | 1556.5 | 0.963 | 73.9 |
| 3 | 10513 | 7282 | 3231 | 2118.1 | 1.546 | 76.2 |
| 4 | 12645 | 10576 | 2069 | 1832.9 | 1.15 | 75.6 |
| 5 | 15626 | 12700 | 2926 | 2027.7 | 1.465 | 77.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 81 s.
