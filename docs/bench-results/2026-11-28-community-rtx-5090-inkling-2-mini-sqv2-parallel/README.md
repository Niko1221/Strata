# Community benchmark on NVIDIA GeForce RTX 5090 — Inkling 2 Mini parallel-slot sweep

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, `--runs 1 --clients N`, N in {8, 16, 32, 64}). Speed only: no correctness check was run in this session. This is the first community data point for the **Inkling 2 Mini parallel path** (`strata-inkling` 0.1.71, SM_120 fast mode) on a desktop 5090, and it includes what we observed of the engine's own slot-count policy at 64.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5090, 32 GiB VRAM (32607 MiB)
- CPU: Intel Core Ultra 9 285K (24 cores / 24 threads); installed RAM: 61 GiB; storage: NVMe
- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-43-generic; GPU driver: 595.99.02
- Strata: repo at tag `v0.2.23` (commit `8db8753d5585`), served via `serve/server.py --engine strata`
- Engine: `strata-inkling` **0.1.71** linux-x86_64-cuda13 component, RTX 5090 fast mode active (`sm120_tc=1`), default draft policy (`--draft auto`)
- Background workloads: none (the machine's daily keeper endpoint was paused for the run; otherwise idle)

## Model and configuration

- Model: `Inkling-2-Mini-SQv2-20.strata` (sha256 `429671f8eb5b50e593856e6eb82ebb7da9d1f07e99b553438b196f72cc86a6d6`)
- Vision: `Inkling-2-Mini-Vision-v2.strata` (sha256 `34a176505276729b58744fc9ee40a5005bbff9a590d8e1f7dbe82baf33ef07d5`)
- Drafter: `dflash2.safetensors` sidecar (sha256 `cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387`), loaded automatically when the engine allows it

```text
--native /path/to/Inkling-2-Mini-SQv2-20.strata --max-context 32768 --kv fp8 --vision /path/to/Inkling-2-Mini-Vision-v2.strata
```

with `"parallel": N` in the serve config (N = 8, 16, 32, 64; one server restart per variant). No other settings changed; environment defaults.

## Method

One fresh server per variant (`python serve/server.py --engine strata --config cfg-N.json --port 8890`), model loading not timed. Then one run of the official suite with `--clients N`: `python tools/strata_bench.py --url http://127.0.0.1:8890/v1 --runs 1 --clients N --out … --quiet`. The suite's own prompts are unique per request (no conversation-cache help). **Aggregate tok/s** is the sum over all concurrent streams across the burst wall time; **per-stream** is aggregate / N; **TTFT** is client-measured over all requests in the burst. `results-8.json` … `results-64.json` are the raw suite dumps; `engine-log-excerpts.txt` has the engine's own allocation lines per variant.

## Results

| Slots | Aggregate tok/s | Per-stream | TTFT p50 (s) | TTFT p95 (s) | Chat decode (t/s) | Agent decode (t/s) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 643.5 | 80.4 | 0.19 | 0.29 | 235.8 | 225.2 | 0 |
| 16 | 933.6 | 58.4 | 0.35 | 0.66 | 231.5 | 181.5 | 0 |
| 32 | **1,186.7** | 37.1 | 0.72 | 1.41 | 230.7 | 113.2 | 0 |
| 64 | 1,060.5 | 16.6 | 1.82 | 3.70 | 191.5 | 84.2 | 0 |

Throughput **peaks at 32 slots** and regresses at 64. The engine's own log lines explain the regression (full lines in `engine-log-excerpts.txt`):

| Variant | Experts (VRAM / host) | Global KV (VRAM + host tokens) | DFlash 2 |
| --- | --- | --- | --- |
| 8 | 3072 / 0 | all-VRAM, elastic (`grown 4096 → 16384`) | on (1378 MiB) |
| 16 | 3072 / 0 | partly host | on |
| 32 | 3072 / 0 | 5376 VRAM + 27392 host (13.8 GiB RAM) | on (1452 MiB) |
| 64 | 3013 / 59 (`hyb=1`) | 1792 VRAM + 30976 host (31.2 GiB RAM) | **skipped by auto policy** |

At 64 the engine declines DFlash 2 with an explicit cost estimate ("the experts need 14.6 GiB, 14.4 GiB fit with the drafter's 1003 MiB, 15.4 GiB without it"), spills 59 experts to the CPU lane, and keeps 30976 of its KV tokens in host RAM — and that is exactly where the aggregate drops. We consider this good evidence that the auto policy's self-estimate is *correct in direction but slightly conservative on a 32 GiB card*: at 64 the cost of the spill + lost drafter exceeds the drafter's gain, so the observed peak here is 32, not 64.

## Observations worth upstream

- The global KV pool is elastic and shared, growing on demand (`Elastic global KV grown: 4096 -> 16384 tokens`) and spilling to mapped host RAM per the `Auto Host KV Offload` line. With `--kv fp8` the pool costs ~16.4 kB/token, so on a 32 GiB card about 500–600K pool-tokens stay in VRAM at 8–16 slots with the drafter loaded.
- Host-KV at 16 and 32 costs surprisingly little decode throughput (chat stays ≈231 t/s); the cliff is only when experts and the drafter also move.
- Practical sweet spots for this card/model: 16 slots for interactive multi-agent work, 32 for batch throughput, 64 never (on this suite).

## Cross-check against a third-party page

A public benchmark page (llm.ciru.ai, 2026-11-28) reports Strata 0.1.71 SQv2-20 at 1,067 aggregate tok/s (C32) and 419 (C64) on short prompts with 16K output per stream, against their unpublished custom engine. Our official-suite numbers on the same card and engine are 1,186.7 (32) and 1,060.5 (64); our C64 log shows `experts=3013 VRAM / 59 host`, not the "499 experts" that page claims. The workloads differ (their suite emits far more output per slot than the official suite) and their engine is not public, so the numbers are not directly comparable — but since the same engine version on the same GPU is involved, our raw dumps here may be useful for reconciling.

## Correctness and limitations

- Speed suite only; no output-quality check (the pack's own exactness claims are published on the model card).
- One suite run per variant (no median-of-3), so aggregate numbers carry single-run variance; per-stream chat numbers were stable across all four variants (±2 t/s except 64).
- TTFT is client-side over HTTP on loopback. Only the official suite was run; no HumanEval+-style run here (that is what the third-party page above measures).
- Single server instance, single API key, Ubuntu on bare metal; no docker, no WSL.
