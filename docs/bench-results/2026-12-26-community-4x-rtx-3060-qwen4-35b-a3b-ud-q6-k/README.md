# Community benchmark on NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060

Measured on 2026-12-26 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060, 48 GiB VRAM
- CPU: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz (4 cores, 8 threads); installed RAM: 62.7 GiB; storage: nvme0n1 ADATA LEGEND 700 nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 615.71.09; CUDA (driver supports up to): 13.4; engine built for CUDA 13.0
- Strata: project 0.2.1 (build 0.1.46.1), commit not a git checkout; engine 0.1.94
- GPU detail (after the run, near idle): power_limit_w=187.00, power_draw_w=43.01, pcie=gen3 x8, pstate=P2, temp_c=41
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=45.46, pcie=gen3 x8, pstate=P2, temp_c=53
- GPU detail (after the run, near idle): power_limit_w=187.00, power_draw_w=118.87, pcie=gen3 x8, pstate=P2, temp_c=70
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=120.80, pcie=gen3 x8, pstate=P2, temp_c=66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q6_k
- Speculative decoding: MTP sidecar (`qwen4_mtp`), spec 7 + lookup 3; measured acceptance 57.8 % (264,372 of 457,330 drafts accepted, server totals at run time)
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack qwen4-q6k --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-Uncensored-Q6_K.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 262144 --yarn-orig-ctx 1048576
```

Environment of the config: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_NO_ARENA_THP=1`

## Method

Run by `python tools/strata_bench.py --long --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 102.0 (93.3-159.0) | 0.32 (0.29-8.01) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 1779.5 (1775.8-1783.2) | not measured | 4.84 (4.21-5.47) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 3673.8 (3665.3-3682.2) | not measured | 4.61 (4.41-4.82) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 2 | 4374.7 (4357.4-4392.0) | not measured | 7.37 (7.34-7.40) |
| agent session, follow-up turns | 9010 (9010-9011) at the last turn | see below | up to 64 | 2 | see below | 179.8 (103.5-187.5) | 1.12 (1.08-1.13) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.74 s (0.73-0.75). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 762.9 | 0.732 | 138.7 |
| 1 | 2195 | 555 | 1640 | 1550.4 | 1.076 | 103.5 |
| 2 | 3899 | 2258 | 1641 | 1496.4 | 1.114 | 161.9 |
| 3 | 5603 | 3962 | 1641 | 1486.1 | 1.123 | 175.3 |
| 4 | 7307 | 5666 | 1641 | 1483.2 | 1.125 | 187.5 |
| 5 | 9011 | 7370 | 1641 | 1476.8 | 1.131 | 186.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 75 s.
