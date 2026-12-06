# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: AMD Ryzen 9 7900X 12-Core Processor (12 cores, 24 threads); installed RAM: 30.0 GiB; storage: sda     ST8000DM002-1YW1 sata; sdb     Samsung SSD 850  sata; sdc     TS256GSSD340     sata; nvme0n1 CT1000P3SSD8     nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 595.99.02; CUDA (driver supports up to): 13.2; engine built for CUDA 13.0
- Strata: `v0.2.27` prebuilt Linux CUDA release (`engine 0.1.74`, `project 0.1.74.2`)
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=164.73, pcie=gen4 x8, pstate=P1, temp_c=60
- Background workloads: GPU idle beforehand (freshly started service, conflicting voice services stopped, no concurrent GPU workloads)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq3_xxs
- Context: 131072 tokens; parallel slots: 1
- Settings: `serve/server.py` with `qwen4_mtp` (`Q8_0`/`Q8_0` BF16-route `mtp-rt`, `--spec 3 --spec-min-p 0.5`, `928 MiB` VRAM), `7,813/10,240` experts resident in VRAM (`10.07 GiB` cache of `13.20 GiB` total), CPU `strata-vision` sidecar (`mmproj-BF16.gguf`, 12 threads, idle during text suite); thinking off for the suite; temperature 0

```text
strata --serve --pack pack-UD-IQ3_XXS --native trunk40-UD-IQ3_XXS.gguf --native-dense-gguf trunk40-UD-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --max-context 131072 --kv-resident 32768 --mtp mtp-rt --spec 3 --spec-min-p 0.5
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 148.8 (132.0-174.0) | 0.20 (0.19-0.22) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2976.0 (2793.8-3002.2) | not measured | 1.36 (1.35-1.45) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3372.5 (3372.4-3383.0) | not measured | 4.78 (4.76-4.78) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3367.7 (3356.9-3373.3) | not measured | 9.54 (9.53-9.57) |
| agent session, follow-up turns | 14914 (14905-14914) at the last turn | see below | up to 64 | 3 | see below | 150.4 (143.6-172.2) | 1.11 (0.72-2.04) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.58 s (0.54-0.62). Corpus: `repo_docs` (1a05a862756d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1039.4 | 0.537 | 132.6 |
| 1 | 4997 | 557 | 4440 | 2197.7 | 2.037 | 159.8 |
| 2 | 6523 | 5053 | 1470 | 1757.7 | 0.85 | 152.4 |
| 3 | 9808 | 6577 | 3231 | 2219.1 | 1.471 | 150.4 |
| 4 | 11933 | 9865 | 2068 | 2022.3 | 1.038 | 146.6 |
| 5 | 14914 | 11988 | 2926 | 2311.6 | 1.281 | 169.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 84 s.
