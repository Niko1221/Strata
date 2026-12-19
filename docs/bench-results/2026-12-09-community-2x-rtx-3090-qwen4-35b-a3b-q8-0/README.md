# Community benchmark on NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3090

Measured on 2026-12-09 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3090, 48 GiB VRAM
- CPU: AMD Ryzen 9 9950X3D 16-Core Processor (16 cores, 32 threads); installed RAM: 61.6 GiB; storage: Samsung SSD 990 PRO 4TB SSD/NVMe; CT2000P2SSD8 SSD/NVMe; Samsung SSD 850 EVO 250GB SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 621.24; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- Strata: project ?, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=270.00, power_draw_w=204.12, pcie=gen4 x8, pstate=P2, temp_c=59.69
- GPU detail (after the run, near idle): power_limit_w=270.00, power_draw_w=225.57, pcie=gen4 x8, pstate=P2, temp_c=64.00
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q8_k_xl
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (cuda backend); thinking off for the suite; temperature 0

```text
strata.exe --pack pack-q8 --native qwen4-35b-a3b-q8-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-q8-trunk40.gguf --ple-gguf Qwen4-35B-A3B-Q8_0.gguf --ple-io direct --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill auto --max-context 131072 --kv int8 --split-device 1 --vision --mtp-q4 all --mtp-hnorm pooled --resident-budget-gib 4 --vram-reserve-mib 1728 --vram-reserve-later-mib 1468 --conversation-cache-mib 2048
```

Environment of the config: `CUDA_DEVICE_ORDER=PCI_BUS_ID`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests


> **Note:** Measured on original `ggml-org` `Qwen4-35B-A3B-Q8_0.gguf` (byte-exact 40-layer trunk split + `--ple-io direct` + original `mtp-Qwen4-35B-A3B-Q8_0.gguf` converted via `mtp_qwen4_rt.py` + `--resident-budget-gib 4` so 100% of experts stay VRAM-resident with ~5.1 GiB process Working Set and ~29 GiB free host RAM; see #8328). Model name in config was tagged `qwen4-35b-a3b-ud-q8_k_xl` to enable GGUF build routing.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 177.0 (166.8-205.7) | 0.20 (0.18-0.24) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3764.4 (3747.9-3801.4) | not measured | 1.10 (1.08-1.10) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4779.6 (4768.7-5026.1) | not measured | 3.39 (3.22-3.43) |
| agent session, follow-up turns | 9015 (9013-9015) at the last turn | see below | up to 64 | 3 | see below | 311.0 (176.2-319.4) | 0.56 (0.52-0.59) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.42 s (0.41-0.47). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1233.3 | 0.475 | 153.5 |
| 1 | 2199 | 559 | 1640 | 3223.9 | 0.544 | 181.3 |
| 2 | 3903 | 2262 | 1641 | 3151.5 | 0.554 | 316.8 |
| 3 | 5607 | 3966 | 1641 | 3049.6 | 0.571 | 312.0 |
| 4 | 7311 | 5670 | 1641 | 3062.7 | 0.563 | 311.1 |
| 5 | 9015 | 7374 | 1641 | 3055.3 | 0.567 | 293.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 41 s.
