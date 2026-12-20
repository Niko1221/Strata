# Community benchmark on NVIDIA RTX 4090 48 GB — NemoChonk-Nano-95B-A7B (DMTP5 feasibility)

Measured on 2026-12-20 by @xiaoyun461 on a single NVIDIA GeForce RTX 4090 (48 GB). The question is whether the DMTP5 speculative-decode drafter fits on this card, and with which model variant. The `strata bench run` standard-v1 output for all three configurations is under [standard/](standard/); the analysis matches issue #10430.

## Problem and result

Field report for the `strata-nemochonk` (ncx) engine running **NemoChonk-Nano-95B-A7B Compact** with the **DMTP5** drafter on a single **RTX 4090 48 GB**, 512K context, `strata bench` standard-v1 suite.

| Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | --- | --- | --- |
| short | n/a | 123.2 | 0.07 |
| prompt-4k | 8896.5 | 123.0 | 0.47 |
| prompt-16k | 7193.5 | 114.8 | 1.88 |

Sanity checks 12/12. Medians of 3 runs; prompt/decode from the engine timings, TTFT from the client clock.

### Why Compact runs DMTP5 but Ultra does not (on a 48 GB 4090)

At 512K the Compact expert set (30.72 GiB) fits entirely in VRAM — FULL mode, engine READY at 42.57 GiB of a 47.37 GiB budget — leaving about 4.8 GiB headroom, so the DMTP5 drafter (about 1 GiB) loads and speculative decode turns on.

Ultra does not fit its expert set at any context on this card, so the engine stays in POOL mode and the planner fills VRAM to its 47.00 GiB target. The 939 MiB `cudaMalloc` for the DMTP5 drafter then fails with `out of memory` at both 512K and 1M (reproduced twice). On this card: **Compact + DMTP5 runs; Ultra + DMTP5 cannot.**

### DMTP5 contribution is not isolated here

DMTP5 engages and speculative decode is on, but I did not run a 512K-no-DMTP5 control, so I do not attribute a specific DMTP5 speedup; most of the prefill gain over the 1M arm comes from FULL-expert mode (512K fits all experts in VRAM). Reporting the config as measured.

### Comparison (same machine, same standard-v1 suite, same sampling)

| Config | short dec | 4k prefill | 4k dec | 4k TTFT | 16k prefill | 16k dec | 16k TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ultra @ 1M | 89.0 | 2944.2 | 82.6 | 1.39 | 3398.1 | 79.5 | 4.00 |
| Compact @ 1M, no DMTP5 | 113.7 | 6899.0 | 104.0 | 0.72 | 6426.6 | 100.5 | 2.29 |
| **Compact @ 512K + DMTP5** | **123.2** | **8896.5** | **123.0** | **0.47** | **7193.5** | **114.8** | **1.88** |

(tok/s; TTFT in seconds)

## Hardware and software

- GPU: NVIDIA GeForce RTX 4090 (48.0 GiB dedicated)
- CPU: Intel Xeon Gold 6148; RAM 62.5 GiB
- OS: Ubuntu 24.04.4 LTS; driver 580.196.11; CUDA 13.0
- Strata 0.2.35, commit `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`; engine ncx-serve-0 (build 0.1.85), source build

## Method and caveats

- `strata bench run --profile nemochonk-ultra --no-start --track custom --track-notes Compact-512K-DMTP5`, suite standard-v1, loopback HTTP, 1 slot, thinking on; sampling temperature 1.0, top_p 0.95, top_k 20, min_p 0.005.
- Engine options: `--model NemoChonk-Nano-95B-A7B-Compact.strata --ctx 524288 --dmtp5 NemoChonk-Nano-95B-A7B-DMTP5.strata --vision NemoChonk-Nano-95B-A7B-Vision.strata --vision-mode cpu --ram-gib 30.48`.
- **Nonconforming**: measured prompt-token counts fall outside the 2 percent band for this model family (4k to 2999, 16k to 12057) and the model file could not be hashed. The Ultra baseline arm carries the identical caveat, so the cross-config comparison is apples-to-apples.

Relates to #10361 (speculative decode not engaging on 16 GB cards); this is a 48 GB card where it does engage.
## Raw results

- [standard/ultra-1m/](standard/ultra-1m/README.md) — Ultra @ 1M context (baseline; the DMTP5 drafter does not fit)
- [standard/compact-1m/](standard/compact-1m/README.md) — Compact @ 1M context, no DMTP5
- [standard/compact-512k-dmtp5/](standard/compact-512k-dmtp5/README.md) — Compact @ 512K context + DMTP5 (headline configuration)
