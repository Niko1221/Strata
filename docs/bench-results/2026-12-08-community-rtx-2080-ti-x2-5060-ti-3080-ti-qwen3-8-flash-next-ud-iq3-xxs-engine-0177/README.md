# Community benchmark on NVIDIA GeForce RTX 2080 Ti

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2080 Ti, 11 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2683 v4 @ 2.10GHz (32 cores, 64 threads); installed RAM: 188.8 GiB; storage: sda     WDC WDBNCE5000PNC sata; nvme0n1 TEAM TM8FP4004T   nvme
- OS: Linux 7.3.8-070308-generic; GPU driver: 620.70.10; CUDA (driver supports up to): 13.5
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=325.00, power_draw_w=154.45, pcie=gen3 x8, pstate=P2, temp_c=44.31
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-unsloth-iq3_xxs
- Context: 524288 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 105.0 (93.5-176.7) | 0.28 (0.25-0.37) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 786.9 (785.8-806.0) | not measured | 5.15 (5.03-5.16) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1937.5 (1927.0-1937.9) | not measured | 8.34 (8.34-8.39) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2729.2 (2718.8-2729.5) | not measured | 11.81 (11.81-11.86) |
| agent session, follow-up turns | 15672 (15665-15678) at the last turn | see below | up to 64 | 3 | see below | 120.3 (103.7-147.7) | 4.79 (4.32-5.52) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.5 % (71.4-71.5); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14831 (14831-14831) new tokens of the files are read once); first turn (nothing cached) first token: 2.75 s (2.60-2.75). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 237.8 | 2.601 | 61.4 |
| 1 | 5743 | 612 | 5131 | 938.3 | 5.52 | 132.4 |
| 2 | 7279 | 5806 | 1473 | 343.9 | 4.329 | 113.3 |
| 3 | 10576 | 7342 | 3234 | 666.7 | 4.9 | 103.7 |
| 4 | 12698 | 10628 | 2070 | 456.5 | 4.583 | 113.3 |
| 5 | 15665 | 12737 | 2928 | 609.5 | 4.853 | 141.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## This machine (supplement to the report above)

The report names one card; this run was served by four, with the 125B MoE split across them by an explicit
`--layer-split 14,26,37` (engine order `CUDA0..3` = GPUs `[2,1,0,3]`):

| Stage | Card | Compute capability | PCIe measured by the engine |
| --- | --- | --- | --- |
| CUDA0 | RTX 5060 Ti, 16 GiB | sm_120 | 6.7 GB/s host→device |
| CUDA1 | RTX 2080 Ti, 11 GiB | sm_75 | 6.2 GB/s |
| CUDA2 | RTX 2080 Ti, 11 GiB | sm_75 | 6.2 GB/s |
| CUDA3 | RTX 3080 Ti, 12 GiB | sm_86 | 11.9 GB/s |

- Host: dual Xeon E5-2683 v4 (AVX-2 only), 4 NUMA nodes, 188.8 GiB RAM; the expert arena is placed per NUMA node
  (46.84 GiB, 100 % of every node's slice).
- Resident experts: 15,433 of 24,576 slots (62.8 %); decode expert-cache hit 96–98 % on these runs.
- Serving flags that shape these numbers: `--kv k8v4`, `--max-context 524288` with YaRN (scale 2.0, original 262,144),
  `--spec 4 --spec-min-p 0.60`, MTP draft layer, `--pipeline-windows 2`, one slot, `--prefill auto`.
- The 0.1.77 numbers are from a fresh engine start; the 0.1.75.2 numbers are from the same box and the same protocol
  against a process that had been serving for a day (the usual direction of that bias is slower prefill on the older
  process, so the two are parity within this box's ±3 % noise, not a speed change).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 181 s.
