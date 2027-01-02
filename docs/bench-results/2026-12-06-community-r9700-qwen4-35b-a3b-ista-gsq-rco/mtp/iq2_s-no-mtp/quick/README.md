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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 85.9 (85.1-88.3) | 0.33 (0.31-0.35) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3032.4 (2947.2-3039.7) | not measured | 1.34 (1.34-1.38) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3218.7 (3164.6-3275.8) | not measured | 5.01 (4.92-5.10) |
| agent session, follow-up turns | 15615 (15604-15626) at the last turn | see below | up to 64 | 2 | see below | 85.7 (81.8-90.5) | 1.29 (0.87-2.27) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (0-5) (earlier turns that the cache did not hold; the 14819 (0-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.70 s (0.66-0.74). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 747.1 | 0.745 | 84.8 |
| 1 | 5686 | 557 | 5129 | 2275.7 | 2.274 | 83.8 |
| 2 | 7214 | 5744 | 1470 | 1582.2 | 0.946 | 81.8 |
| 3 | 10505 | 7274 | 3231 | 2155.1 | 1.518 | 90.5 |
| 4 | 12628 | 10560 | 2068 | 1838.4 | 1.143 | 83.9 |
| 5 | 15604 | 12678 | 2926 | 2162.0 | 1.372 | 90.1 |

### Skipped and failed

- failed agent: no token came back

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 61 s.
