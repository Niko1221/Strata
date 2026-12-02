# Community benchmark on NVIDIA GeForce RTX 3090 (250W Blower, sm_86 Round 4 INT8 TC source build)

Measured on 2026-12-02 by `@legend-2134` on a modified local CUDA source build based on Strata `v0.2.19` (`c6f6427d9`) with 4 rounds of Ampere (`sm_86`) / Zen 3 optimizations (`opt/sm86-znver3`, commit `9d81d7dca` at [`legend-2134/Strata@opt/sm86-znver3`](https://github.com/legend-2134/Strata/tree/opt/sm86-znver3); full patch & capability summaries in [`legend-2134/rtx3090-flash-next-bench`](https://github.com/legend-2134/rtx3090-flash-next-bench)).

**Limitation / provenance note:** Not an official release binary. Also note that `results.json` (`gpu_detail`) automatically polled GPU 0 (`350W / gen3 x4`, running a separate service), whereas the Strata server under test ran pinned exclusively on **GPU 1 (RTX 3090 Blower, 250W power limit, PCIe Gen3 x16)** — continuously recorded in [`power.csv`](power.csv) (`226.3W` avg / `250.9W` peak / `63°C` max across 406 samples).

## Hardware and software

- **GPU and VRAM (under test):** NVIDIA GeForce RTX 3090 Blower, 24 GiB VRAM (`sm_86`), PCIe Gen3 x16, **250W power limit** (`power.csv`: `226.3W` avg, `250.9W` peak, `63°C` max)
- **CPU / RAM / Storage:** AMD Ryzen 5 5600X (6c/12t), 64 GB DDR4 (60.7 GiB usable, 33 GiB pinned RAM expert arena), Kingston NVMe SSD
- **OS / Driver / CUDA:** Linux 7.0.0-44-generic, NVIDIA driver `595.99.02`, CUDA `13.2`
- **Strata source build:** `v0.2.19` (`c6f6427d9`) + Rounds 1–4 `sm_86`/Zen3 patches (`9d81d7dca` on [`legend-2134/Strata@opt/sm86-znver3`](https://github.com/legend-2134/Strata/tree/opt/sm86-znver3)), engine `0.1.65`

## Model and configuration

- **Model / quantization:** `Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS` (`swift-1.5-flash-next-iq2_xs`)
- **Context / slots:** `131,072` tokens, 1 parallel slot, temperature `0`
- **Key flags:** `STRATA_DENSE_I8_TC=1` (zero-sync pipelined `sm_86` INT8 Tensor Core decode across `IQ4_XS`/`IQ4_NL`/`IQ3_S`/`Q8_0`/`Q6_K`/`Q4_K`/`Q5_K`), `STRATA_SPEC_COST=1`, `STRATA_HYBRID_DEV_HITS=1`, `STRATA_EXP_MODE=9`, `--ram-keep-gib 8`

## Live End-to-End A/B (Warm Steady-State, 250W Cap)

Flattening `t_verify(T)` across `T=4..7` with `dense_i8_tc_sm86_kernel` gave both faster dense projections and deeper `STRATA_SPEC_COST=1` speculative windows (`~2.0 → ~3.9` drafts/window):

| Workload | Round 3 (`TC=0`) | **Round 4 (`TC=1`, `sm_86` INT8 TC)** | Gain |
| :--- | ---: | ---: | ---: |
| **Code** (300 tok) | `121.3 tok/s` | **`130.4 – 155.0 tok/s`** | **+8% to +28%** |
| **JSON** (300 tok) | `133.8 tok/s` | **`155.7 – 161.5 tok/s`** *(peak `169.8`)* | **+16% to +21%** |
| **Agent refactor** (500 tok) | `153.5 tok/s` | **`181.6 – 190.8 tok/s`** *(peak `199.3`)* | **+18% to +24%** |
| **Reasoning** (400 tok, thinking ON) | `113.0 tok/s` | **`140.3 – 140.8 tok/s`** *(peak `145.9`)* | **+24% to +25%** |
| **Agent edit** (344 tok) | `208.9 tok/s` | **`215.4 – 218.6 tok/s`** *(peak `222.2`)* | **+3% to +5%** |
| **Blended (3,678 tok)** | **`140.0 tok/s`** | **`162.3 – 168.7 tok/s`** | **+16% to +20.5%** |
| **Long Agent Edit (550 tok copy+patch)** | — | **237.8 → `271.7 tok/s`** | **271.7 tok/s peak** |

### Cold-L2 Kernel Microbenchmark (`T=7` Verify Window, `sm_86`)

| Projection | Quant | Old `mmvq_il` | **New `dense_i8_tc_sm86`** | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| `lm_head` (`2560 → 248320`, 338 MB) | `IQ4_XS` | `1,125.9 µs` | **`704.3 µs`** | **1.60×** (`2.10×` at `T=8`) |
| `attn_qkv` (`2560 → 10240`) | `IQ4_XS` | `38.9 µs` | **`29.8 µs`** | **1.30×** (`1.66×` at `T=8`) |
| `attn_gate` (`2560 → 6144`) | `IQ4_XS` | `26.7 µs` | **`18.8 µs`** | **1.42×** |
| `ssm_out` (`6144 → 2560`) | `IQ4_XS` | `26.6 µs` | **`18.9 µs`** | **1.41×** |
| `shexp_down` (`640 → 2560`) | `IQ4_NL` | `12.4 µs` | **`5.1 µs`** | **2.45×** |
| `shexp_down` (`640 → 2560`) | `Q8_0` | `10.7 µs` | **`5.5 µs`** | **1.95×** |
| `ssm_out` (`6144 → 2560`) | `IQ3_S` | `38.2 µs` | **`28.3 µs`** | **1.35×** |

## Official `tools/strata_bench.py --clients 4` Results

Measured with `python tools/strata_bench.py --clients 4` (thinking off, 3 runs per test, raw per-request data in [`results.json`](results.json)):

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | **127.1** (105.1-179.6) | 0.29 (0.25-0.43) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | **2196.2** (2176.9-2199.1) | not measured | 1.84 (1.84-1.86) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | **2550.4** (2549.0-2554.0) | not measured | 6.32 (6.31-6.32) |
| agent session, follow-up turns | 9007 (9007-9046) | 70.9% hit | up to 64 | 3 | 1646–1874 | **125.5** (95.5-210.8) | 0.96 (0.89-1.01) |

- **Concurrency (4 clients, 1 slot):** `79.9 tok/s` total (`71.4–83.0`), TTFT p50 `2.82s` / p95 `5.395s`, latency p50 `4.016s`, `0` errors.
- **Structured JSON arbiter ([`arbiter.json`](arbiter.json)):** `4/4` valid JSON, `133.8 tok/s` median decode, `1,795 ms` median wall time.

## Correctness and limitations

- **Kernel parity:** `dense_i8_tc_test` passed across all 7 quant types (`rel_rms = 9.5e-8..1.48e-7`); `mmvq_il_parity` bitwise clean.
- **Capability sanity (1,001 items, `fields45.py`, seed 4545, full breakdown in [`legend-2134/rtx3090-flash-next-bench`](https://github.com/legend-2134/rtx3090-flash-next-bench)):** Easy tool calling `100.0%` exact (200/200), structured output `99.6%` (`0` malformed), easy maths `98.0%`, agent decisions `100.0%` (50/50 w/ `effort=low`), instructions `98.0%` (50/50 w/ `effort=low`). Hard maths (`off`) was `60.0%` and hard tools (`off`) `66.3%` (`0` malformed across 836+ calls); thinking-ON hard sets were not completed.
