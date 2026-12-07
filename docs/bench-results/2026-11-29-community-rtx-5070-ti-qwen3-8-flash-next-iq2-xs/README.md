# Community benchmark on NVIDIA GeForce RTX 5070 Ti

Measured on 2026-11-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070 Ti, 16 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 47.1 GiB; storage: ORICO SSD/NVMe; Viper M.2 VPN100 SSD/NVMe; CT1000P310SSD8 SSD/NVMe
- OS: Windows 10 (10.0.19045); GPU driver: 617.42; CUDA (driver supports up to): 13.4; engine built for CUDA 13.0
- Strata: project 0.1.70, commit not a git checkout; engine 0.1.50
- GPU detail (after the run, near idle): power_limit_w=255.00, power_draw_w=64.61, pcie=gen2 x16, pstate=P5, temp_c=51
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-iq2_xs
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata.exe --pack iq2_xs --native Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 32768 --kv int8 --vision --vram-reserve-mib 700
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 13.5 (12.1-19.0) | 1.40 (1.28-1.63) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 295.8 (295.0-296.5) | not measured | 13.71 (13.70-13.76) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 271.1 (257.8-347.3) | not measured | 59.35 (46.38-62.56) |
| agent session, follow-up turns | 15008 (14982-15009) at the last turn | see below | up to 64 | 3 | see below | 14.7 (12.9-15.5) | 11.11 (8.10-14.28) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 % (70.9-70.9); earlier-turn tokens read again per session: 1 (0-2) (earlier turns that the cache did not hold; the 14139 (14136-14140) new tokens of the files are read once); first turn (nothing cached) first token: 3.87 s (3.85-3.92). Corpus: `repo_docs` (a9fd55a499a7) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 163.0 | 3.854 | 12.7 |
| 1 | 5070 | 630 | 4440 | 313.8 | 14.276 | 14.8 |
| 2 | 6606 | 5136 | 1470 | 184.6 | 8.1 | 13.6 |
| 3 | 9897 | 6666 | 3231 | 279.9 | 11.702 | 14.3 |
| 4 | 12031 | 9962 | 2069 | 222.9 | 9.436 | 14.1 |
| 5 | 15008 | 12082 | 2926 | 265.6 | 11.155 | 14.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 552 s.
