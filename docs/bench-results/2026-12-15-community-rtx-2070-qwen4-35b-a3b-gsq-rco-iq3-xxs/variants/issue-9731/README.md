# Community benchmark on NVIDIA GeForce RTX 2070

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2070, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2135 CPU @ 3.70GHz (6 cores, 12 threads); installed RAM: 46.8 GiB; storage: zram0; nvme0n1 SAMSUNG MZVLQ512HBLU-00B00 nvme
- OS: Linux 7.3.7-arch1-1; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- Strata: project ?, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=163.31, pcie=gen3 x16, pstate=P2, temp_c=62.28
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 131072 tokens; parallel slots: 1
- Settings: the lever set of #9731 without `--expert-profile-save`: the arguments in the launch line below, plus the environment `STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_SIGNAL=copy STRATA_PIN_RESERVE_MIB=400 STRATA_RESIDENT_HEADROOM_GIB=4.50`; thinking off for the suite; temperature 0. A variant of [the report one level up](../../README.md).

```text
strata --pack qwen4-35b-a3b-gsq-rco-iq3_xxs --native trunk40-GSQ-RCO-IQ3_XXS.gguf --native-dense-gguf trunk40-GSQ-RCO-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 6144 --vram-reserve-mib 128 --kv int8 --vision --spec 3 --max-context 131072 --kv-resident 16384 --ple-io direct --ram-keep-gib 4.00 --prompt-cache 3 --prompt-cache-spread --prompt-cache-tail --conversation-cache-mib 4096 --conversation-cache-min-free-mib 4096 --spec-min-p 0.5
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 66.3 (63.3-77.8) | 0.64 (0.59-0.73) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1266.5 (1230.3-1287.3) | not measured | 3.20 (3.15-3.29) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1383.6 (1376.0-1415.8) | not measured | 11.64 (11.37-11.70) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1373.2 (1371.7-1389.1) | not measured | 23.38 (23.11-23.43) |
| agent session, follow-up turns | 9026 (9015-9045) at the last turn | see below | up to 64 | 3 | see below | 100.7 (70.8-110.0) | 1.68 (1.47-1.75) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.8 % (70.7-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 1.05 s (1.02-1.08). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 516.1 | 1.082 | 75.2 |
| 1 | 2210 | 570 | 1640 | 1125.3 | 1.48 | 74.6 |
| 2 | 3914 | 2273 | 1641 | 1004.3 | 1.657 | 88.6 |
| 3 | 5618 | 3977 | 1641 | 993.0 | 1.675 | 103.2 |
| 4 | 7322 | 5681 | 1641 | 988.9 | 1.682 | 107.4 |
| 5 | 9026 | 7385 | 1641 | 985.1 | 1.69 | 107.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 179 s.
