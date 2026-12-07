# Community benchmark on NVIDIA GeForce RTX 5070 Ti

Measured on 2026-11-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070 Ti, 16 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 47.1 GiB; storage: ORICO SSD/NVMe; Viper M.2 VPN100 SSD/NVMe; CT1000P310SSD8 SSD/NVMe
- OS: Windows 10 (10.0.19045); GPU driver: 617.42; CUDA (driver supports up to): 13.4; engine built for CUDA 13.0
- Strata: project 0.1.70, commit not a git checkout; engine 0.1.50
- GPU detail (after the run, near idle): power_limit_w=255.00, power_draw_w=64.86, pcie=gen2 x16, pstate=P5, temp_c=54
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-iq2_xs
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata.exe --pack iq2_xs --native Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 32768 --kv int8 --vision --vram-reserve-mib 700
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 5.3 (4.9-8.4) | 3.10 (2.69-3.67) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 125.1 (124.6-125.5) | not measured | 32.36 (32.25-32.57) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 132.6 (132.3-220.0) | not measured | 121.40 (73.11-121.68) |
| agent session, follow-up turns | 15005 (15002-15006) at the last turn | see below | up to 64 | 3 | see below | 14.9 (12.9-17.2) | 11.32 (8.32-14.45) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.8 % (70.8-70.9); earlier-turn tokens read again per session: 74 (3-74) (earlier turns that the cache did not hold; the 14140 (14140-14141) new tokens of the files are read once); first turn (nothing cached) first token: 4.18 s (4.12-4.24). Corpus: `repo_docs` (a9fd55a499a7) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 152.7 | 4.121 | 13.1 |
| 1 | 5081 | 642 | 4439 | 310.4 | 14.452 | 15.8 |
| 2 | 6617 | 5144 | 1473 | 180.3 | 8.318 | 12.9 |
| 3 | 9914 | 6681 | 3233 | 274.4 | 11.915 | 16.3 |
| 4 | 12037 | 9967 | 2070 | 219.4 | 9.582 | 15.6 |
| 5 | 15006 | 12078 | 2928 | 261.3 | 11.355 | 15.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 891 s.
