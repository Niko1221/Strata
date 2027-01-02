# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: AMD Ryzen 7 7700X 8-Core Processor (8 cores, 16 threads); installed RAM: 93.4 GiB; storage: zram0; nvme0n1 Samsung SSD 980 PRO 2TB nvme; nvme1n1 EDILOCA EN870 2TB       nvme
- OS: Linux 7.2.15-76070215-generic; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=255.79, pcie=gen4 x16, pstate=P2, temp_c=62
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b, Unsloth Dynamic UD-Q4_K_M (source repo `unsloth/Qwen4-35B-A3B-GGUF` on Hugging Face)
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 143.7 (119.8-173.6) | 0.23 (0.21-0.24) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 4078.6 (4076.3-4080.8) | not measured | 1.00 (1.00-1.00) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 4414.5 (4410.2-4418.8) | not measured | 3.66 (3.65-3.66) |
| agent session, follow-up turns | 14914 (14907-14921) at the last turn | see below | up to 64 | 2 | see below | 148.9 (133.2-159.9) | 0.83 (0.45-1.21) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.35 s (0.29-0.41). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1976.1 | 0.287 | 140.4 |
| 1 | 4997 | 557 | 4440 | 3726.7 | 1.206 | 159.9 |
| 2 | 6527 | 5057 | 1470 | 3252.2 | 0.465 | 148.0 |
| 3 | 9821 | 6590 | 3231 | 3708.3 | 0.886 | 133.2 |
| 4 | 11948 | 9880 | 2068 | 3446.7 | 0.614 | 135.4 |
| 5 | 14921 | 11995 | 2926 | 3548.8 | 0.84 | 139.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 30 s.
