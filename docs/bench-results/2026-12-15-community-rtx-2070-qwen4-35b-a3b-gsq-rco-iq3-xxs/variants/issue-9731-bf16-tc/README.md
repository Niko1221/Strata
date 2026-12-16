# Community benchmark on NVIDIA GeForce RTX 2070

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2070, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2135 CPU @ 3.70GHz (6 cores, 12 threads); installed RAM: 46.8 GiB; storage: zram0; nvme0n1 SAMSUNG MZVLQ512HBLU-00B00 nvme
- OS: Linux 7.3.7-arch1-1; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- Strata: project ?, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=151.93, pcie=gen3 x16, pstate=P2, temp_c=61.78
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 131072 tokens; parallel slots: 1
- Settings: the lever set of #9731 without `--expert-profile-save`: the arguments in the launch line below, plus the environment `STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_SIGNAL=copy STRATA_PIN_RESERVE_MIB=400 STRATA_RESIDENT_HEADROOM_GIB=4.50 STRATA_BF16_TC=1`; thinking off for the suite; temperature 0. A variant of [the report one level up](../../README.md).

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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 67.2 (62.4-80.6) | 0.64 (0.59-0.71) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1630.3 (1578.0-1637.5) | not measured | 2.49 (2.48-2.57) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1834.2 (1823.1-1836.2) | not measured | 8.79 (8.78-8.84) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1828.7 (1819.6-1831.5) | not measured | 17.57 (17.54-17.65) |
| agent session, follow-up turns | 9041 (9015-9041) at the last turn | see below | up to 64 | 3 | see below | 101.4 (71.1-108.5) | 1.35 (1.16-1.38) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 % (70.7-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.89 s (0.89-0.97). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 573.9 | 0.975 | 79.6 |
| 1 | 2225 | 585 | 1640 | 1434.4 | 1.165 | 71.1 |
| 2 | 3929 | 2288 | 1641 | 1249.0 | 1.337 | 99.9 |
| 3 | 5633 | 3992 | 1641 | 1242.9 | 1.349 | 88.1 |
| 4 | 7337 | 5696 | 1641 | 1223.0 | 1.369 | 97.3 |
| 5 | 9041 | 7400 | 1641 | 1215.6 | 1.374 | 102.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 146 s.
