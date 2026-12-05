# Community benchmark on Tesla PG500-216

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Tesla PG500-216, 32 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v3 @ 2.30GHz (36 cores, 72 threads); installed RAM: 127.9 GiB; storage: INTEL SSDPEKKW128G7 SSD/NVMe; ST4000NM000B HDD/SATA; KINGSTON SNV2S1000G SSD/NVMe; ST1000DM003-1SB102 HDD/SATA
- OS: Windows 10 (10.0.19044); GPU driver: 582.78; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=48.21, pcie=gen3 x16, pstate=P0, temp_c=49
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-triple
- Context: 1048576 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 121.5 (120.0-135.9) | 0.63 (0.59-0.66) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2086.5 (2075.6-2153.5) | not measured | 1.98 (1.93-1.99) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3368.5 (3323.7-3578.9) | not measured | 4.83 (4.55-4.91) |
| agent session, follow-up turns | 14907 (14890-14916) at the last turn | see below | up to 64 | 3 | see below | 118.1 (109.3-122.3) | 1.40 (0.84-2.61) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 1.80 s (1.05-27.32). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 538.5 | 1.048 | 127.9 |
| 1 | 4999 | 559 | 4440 | 1758.5 | 2.607 | 120.1 |
| 2 | 6522 | 5052 | 1470 | 1801.5 | 0.884 | 121.4 |
| 3 | 9813 | 6582 | 3231 | 2233.8 | 1.502 | 117.9 |
| 4 | 11935 | 9867 | 2068 | 1993.6 | 1.086 | 120.0 |
| 5 | 14916 | 11990 | 2926 | 2199.3 | 1.398 | 113.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 101 s.
