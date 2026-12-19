# Community benchmark on NVIDIA GeForce RTX 2070

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: the suite checks no answer; a hidden-word recall check of this variant is in the notes of [the report one level up](../../README.md), its per-request data in `needles.json`.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2070, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2135 CPU @ 3.70GHz (6 cores, 12 threads); installed RAM: 46.8 GiB; storage: zram0; nvme0n1 SAMSUNG MZVLQ512HBLU-00B00 nvme
- OS: Linux 7.3.7-arch1-1; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- Strata: project ?, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=156.03, pcie=gen3 x16, pstate=P2, temp_c=61.50
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration with the environment `STRATA_BF16_TC=1`; thinking off for the suite; temperature 0. A variant of [the report one level up](../../README.md).

```text
strata --pack qwen4-35b-a3b-gsq-rco-iq3_xxs --native trunk40-GSQ-RCO-IQ3_XXS.gguf --native-dense-gguf trunk40-GSQ-RCO-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 262144 --kv-resident 4096 --ple-io direct
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 60.3 (44.7-69.5) | 0.73 (0.66-0.84) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1588.1 (1546.7-1611.0) | not measured | 2.56 (2.53-2.63) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1748.7 (1744.9-1751.3) | not measured | 9.22 (9.21-9.24) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1734.5 (1710.2-1740.5) | not measured | 18.52 (18.46-18.79) |
| agent session, follow-up turns | 9016 (9015-9040) at the last turn | see below | up to 64 | 3 | see below | 92.2 (68.1-101.4) | 1.36 (1.18-1.41) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.99 s (0.99-1.06). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 565.6 | 0.993 | 59.0 |
| 1 | 2199 | 559 | 1640 | 1424.2 | 1.18 | 68.6 |
| 2 | 3903 | 2262 | 1641 | 1238.4 | 1.354 | 81.1 |
| 3 | 5607 | 3966 | 1641 | 1221.3 | 1.373 | 95.5 |
| 4 | 7311 | 5670 | 1641 | 1193.4 | 1.404 | 87.4 |
| 5 | 9015 | 7374 | 1641 | 1199.2 | 1.4 | 94.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 155 s.
