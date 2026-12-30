# Community benchmark on NVIDIA TITAN RTX

Measured on 2026-12-24 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA TITAN RTX, 24 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (14 cores, 28 threads); installed RAM: 70.6 GiB; storage: nvme0n1 Samsung SSD 970 EVO 500GB nvme
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: v0.2.41 (`b931c3063`, engine `0.1.93`), source build (CUDA 13.0.88, GCC 14.4.0, `-DCMAKE_CUDA_ARCHITECTURES=75-real`, Release)
- GPU detail (sampled by `strata_bench.py` immediately after the final 32K prompt, before P-state/power cooldown): power_limit_w=280.00, power_draw_w=270.69, pcie=gen3 x16, pstate=P2, temp_c=73 (not a background workload; true idle on this TITAN RTX is 18.00 W, P8, 24 C, 0% util, 1 MiB VRAM)
- Background workloads: none (dedicated GPU/CPU; 280 W stock power limit; `270.69 W` above reflects immediate post-32K-prompt load decay because `strata_bench.py` queries `nvidia-smi` right after `suite.run()` with no cooldown)

## Model and configuration

- Model and quantization: NemoChonk-Nano-95B-A7B-Ultra
- Context: 262144 tokens (elastic BF16 KV, 2.0 MiB granule); parallel slots: 1; experts in VRAM: 5,440 hot + 128 scratch (38% resident, 17.29 GiB VRAM, 23.17 / 23.46 GiB GPU used at READY), pinned RAM 42.20 GiB, host link 11.1 GB/s, CPU experts 14 threads (AVX2), 10 GiB host-RAM conversation cache
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
ncx --model NemoChonk-Nano-95B-A7B-Ultra.strata --ctx 262144 --prefix-cache 1 --max-ckpts 32 --conversation-cache-mib 10240 --conversation-cache-slots 12 --conversation-cache-min-tokens 1024 --cpu-experts 14 --ram-gib 42.2 --spec 0
```

Environment of the config: `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0`

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 33 (30-39) | 0 | 100 (100-100) | 9 | not measured | 48.5 (47.3-52.0) | 0.64 (0.59-0.68) |
| 4K prompt, fresh | 4086 (4086-4086) | 0 (0-0) | 24 cap | 3 | 682.6 (667.9-692.3) | not measured | 6.01 (5.92-6.14) |
| 16K prompt, fresh | 16226 (16226-16226) | 0 (0-0) | 24 cap | 3 | 686.4 (677.7-694.2) | not measured | 23.68 (23.43-23.99) |
| 32K prompt, fresh | 32389 (32389-32389) | 0 (0-0) | 24 cap | 3 | 645.8 (618.7-663.3) | not measured | 50.23 (48.91-52.43) |
| agent session, follow-up turns | 15080 (15071-15092) at the last turn | see below | up to 64 | 3 | see below | 55.5 (49.2-57.0) | 7.79 (4.07-13.55) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.4 % (70.4-70.5); earlier-turn tokens read again per session: 269 (260-280) (earlier turns that the cache did not hold; the 14388 (14388-14389) new tokens of the files are read once); first turn (nothing cached) first token: 2.06 s (2.02-2.07). Corpus: `repo_docs` (84a770050c0b) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 433 | 0 | 433 | 210.7 | 2.07 | 50.0 |
| 1 | 5422 | 431 | 4991 | 369.3 | 13.55 | 49.2 |
| 2 | 6912 | 5420 | 1492 | 347.7 | 4.323 | 51.5 |
| 3 | 9961 | 6910 | 3051 | 344.1 | 8.909 | 55.4 |
| 4 | 12212 | 9959 | 2253 | 390.2 | 5.823 | 56.4 |
| 5 | 15071 | 12210 | 2861 | 366.2 | 7.862 | 56.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 417 s.
