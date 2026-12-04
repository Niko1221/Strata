# Community benchmark on Tesla PG500-216

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Tesla PG500-216, 32 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v3 @ 2.30GHz (36 cores, 72 threads); installed RAM: 127.9 GiB; storage: INTEL SSDPEKKW128G7 SSD/NVMe; ST4000NM000B HDD/SATA; KINGSTON SNV2S1000G SSD/NVMe; ST1000DM003-1SB102 HDD/SATA
- OS: Windows 10 (10.0.19044); GPU driver: 582.78; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=51.35, pcie=gen3 x16, pstate=P0, temp_c=55
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-triple
- Context: 262144 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 104.5 (96.6-131.2) | 0.43 (0.40-0.56) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2312.9 (2307.3-2413.1) | not measured | 1.77 (1.71-1.79) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3620.6 (3567.7-3719.2) | not measured | 4.49 (4.37-4.56) |
| agent session, follow-up turns | 14894 (14883-14928) at the last turn | see below | up to 64 | 3 | see below | 112.5 (100.5-120.6) | 1.33 (0.80-1.84) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.6 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 1.27 s (0.88-1.36). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 646.6 | 0.882 | 126.1 |
| 1 | 4999 | 559 | 4440 | 2477.4 | 1.834 | 108.4 |
| 2 | 6517 | 5047 | 1470 | 1909.3 | 0.815 | 112.5 |
| 3 | 9803 | 6572 | 3231 | 2324.6 | 1.428 | 115.7 |
| 4 | 11923 | 9855 | 2068 | 2081.9 | 1.04 | 110.1 |
| 5 | 14894 | 11968 | 2926 | 2276.2 | 1.335 | 109.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 71 s.
