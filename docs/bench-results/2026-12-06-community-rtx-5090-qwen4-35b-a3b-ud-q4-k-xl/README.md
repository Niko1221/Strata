# Community benchmark on NVIDIA GeForce RTX 5090

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5090, 32 GiB VRAM
- CPU: Intel(R) Core(TM) Ultra 9 285K (24 cores, 24 threads); installed RAM: 62.2 GiB; storage: nvme1n1 WDC WDS200T2B0C-00PXH0                   nvme; nvme0n1 SAMSUNG MZVL82T0HBL1-00BH1               nvme
- OS: Linux 6.8.0-155-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2; engine built for CUDA 13.0
- Strata: `v0.2.27` prebuilt Linux CUDA release (`engine 0.1.74`, `project 0.1.74.2`), running inside a CUDA Docker container
- GPU detail (after the run, near idle): power_limit_w=575.00, power_draw_w=541.11, pcie=gen5 x16, pstate=P1, temp_c=53
- Background workloads: GPU idle beforehand (freshly restarted service, no concurrent GPU workloads)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 131072 tokens; parallel slots: 1
- Settings: `serve/server.py` with `qwen4_mtp` (`Q8_0`/`Q8_0` BF16-route `mtp-rt`, `--spec 3 --spec-min-p 0.5`, `928 MiB` VRAM), `10,240/10,240` experts resident (`19.92 GiB`), PLE locked in RAM (`10.7 GiB`), CPU `strata-vision` sidecar (`mmproj-BF16.gguf`, 16 threads, idle during text suite); thinking off for the suite; temperature 0

```text
strata --serve --pack pack-UD-Q4_K_XL --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --max-context 131072 --kv-resident 32768 --conversation-cache-mib 11520 --mtp mtp-rt --spec 3 --spec-min-p 0.5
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 380.2 (344.5-459.1) | 0.10 (0.10-0.12) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 9281.9 (8479.2-9344.5) | not measured | 0.44 (0.44-0.48) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 10985.1 (10898.6-11137.5) | not measured | 1.48 (1.46-1.49) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 11023.3 (10943.5-11031.2) | not measured | 2.92 (2.92-2.95) |
| agent session, follow-up turns | 14900 (14897-14909) at the last turn | see below | up to 64 | 3 | see below | 383.5 (348.8-405.1) | 0.34 (0.23-0.50) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.25 s (0.17-0.29). Corpus: `repo_docs` (1a05a862756d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 3323.2 | 0.171 | 394.4 |
| 1 | 4999 | 559 | 4440 | 9092.8 | 0.5 | 405.1 |
| 2 | 6525 | 5055 | 1470 | 6669.7 | 0.229 | 356.0 |
| 3 | 9809 | 6578 | 3231 | 9199.9 | 0.361 | 371.1 |
| 4 | 11931 | 9863 | 2068 | 7687.7 | 0.279 | 381.0 |
| 5 | 14900 | 11974 | 2926 | 8784.1 | 0.343 | 386.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 27 s.
