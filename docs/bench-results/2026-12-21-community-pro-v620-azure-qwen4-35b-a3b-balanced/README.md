# Community benchmark on AMD RADEON PRO V620 Azure

Measured on 2026-12-21 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD RADEON PRO V620 Azure, 30 GiB VRAM
- CPU: AMD Ryzen 7 5700X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 125.7 GiB; storage: nvme0n1 Samsung SSD 990 PRO 1TB      nvme; nvme1n1 Samsung SSD 970 EVO Plus 1TB nvme
- OS: Linux 7.3.6; GPU driver: Linuxversion7.3.6(nixbld@localhost)(gcc(GCC)16.2.0,GNUld(GNUBinutils)2.46)#1-NixOSSMPPREEMPT_DYNAMIC@1795419864; CUDA (driver supports up to): not read
- Strata: 0.2.37 official release, Control 0.1.89, Qwen4 engine 0.1.89 (Linux x86_64 HIP RX6000), installed through the signed component feed
- Background workloads: not recorded (GPU power limit/draw read above)

### Additional hardware details

- GPU architecture: RDNA2, Navi 21 GLXE (gfx1030), 72 compute units
- VRAM: 32 GB nominal, approximately 30 GiB reported by the runtime
- GPU power limit: 250 W
- PCIe: Gen4 x16
- Operating system: NixOS 27.05 Axolotl
- Kernel: Linux 7.3.6
- AMD SMI: 26.2.2

## Model and configuration

- Model and quantization: qwen4-35b-a3b-balanced
- Context: 262144 tokens; parallel slots: 3
- Settings: custom serving profile with automatic engine defaults; thinking off for the suite; temperature 0

### Additional configuration

| Parameter | Value |
| --- | --- |
| Model | Qwen4-35B-A3B Balanced |
| Engine pack | Q4S v6, automatically converted by Control 0.1.89 |
| Backend | HIP (gfx1030) |
| Maximum context | 262,144 tokens |
| KV format | INT8 |
| GPU-resident KV | 32,768 cells |
| KV streaming | Automatically enabled |
| Expert cache | Auto, 10,240 of 10,240 experts resident at startup |
| Prefill chunk | 4,096 tokens |
| Batch slots | 3 |
| Drafting | MTP enabled |
| Conversation cache | 32,000 MiB RAM budget |
| Vision | Enabled, CPU reader configured |

The benchmark used an existing serving profile migrated from
engine 0.1.79. The legacy vision device override was removed
after migration and the external picture reader was configured
to use the CPU. No image requests were included in this benchmark.

The maximum configured context is 262,144 tokens. The longest
fresh prompt measured here was 32,049 tokens, within the
GPU-resident KV window.

## Method

Run by `python tools/strata_bench.py --clients 3 --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 85.9 (75.1-111.2) | 0.38 (0.35-0.41) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1861.2 (1812.9-1867.2) | not measured | 2.18 (2.17-2.24) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1862.0 (1859.5-1869.5) | not measured | 8.65 (8.62-8.66) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1830.8 (1828.6-1837.1) | not measured | 17.54 (17.48-17.56) |
| agent session, follow-up turns | 9014 (9013-9025) at the last turn | see below | up to 64 | 3 | see below | 135.2 (81.0-151.9) | 1.08 (1.00-1.26) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.82 s (0.74-0.89). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 753.1 | 0.745 | 102.0 |
| 1 | 2209 | 569 | 1640 | 1681.9 | 0.996 | 81.2 |
| 2 | 3913 | 2272 | 1641 | 1574.3 | 1.063 | 83.3 |
| 3 | 5617 | 3976 | 1641 | 1556.6 | 1.075 | 96.3 |
| 4 | 7321 | 5680 | 1641 | 1545.5 | 1.084 | 129.9 |
| 5 | 9025 | 7384 | 1641 | 1532.8 | 1.097 | 135.2 |

### Concurrency: 3 clients

Total 79.5 tok/s (78.7-80.6); first token p50 0.875 s, p95 1.329 s; request latency p50 4.832 s, p95 4.88 s; errors 0. Server parallel slots: 3 (requests beyond that wait their turn).

Per-request data: `results.json`. The server was already running, so no startup log excerpt is included.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 147 s.
