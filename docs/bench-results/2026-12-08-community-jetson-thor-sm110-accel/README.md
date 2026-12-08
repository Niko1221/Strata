# Jetson AGX Thor (`sm_110`) — Acceleration A/B Campaign (2026-12-08)

Controlled A/B measurements of drafters (MTP, DFlash 2, `dfly2`), speculation window depth (`--spec`), and the engine's `sm_110` speed switches (`STRATA_SM110_PERF=0`) on one NVIDIA Jetson AGX Thor.

- **Machine:** NVIDIA Jetson AGX Thor (`sm_110`), 122.8 GiB unified memory, Ubuntu 24.04.4 LTS (`6.8.12-tegra`, L4T R38), driver `580.00`, CUDA `13.0`, power mode `MAXN`. One server at a time, machine otherwise idle.
- **Strata commit:** `799b76771` (`f-thor-int-0227`).
- **Engines:** `0.1.75.2` release packages (`~/rel-comp`) for Qwen4-35B-A3B Compact (`strata-q4-lite`), Qwen3.6-35B-A3B UD-Q4_K_XL (`strata`), Inkling-2-Mini SQ-20 (`strata-inkling`), and Hy4-Flash SQ-64 (`strata-hy4`). Qwen3.8-Flash-Next IQ3_S ran on the installed `0.1.61` engine because `0.1.75.2` refuses that pack's `native_experts.txt` (see Hard Findings below).
- **Figures:** [`docs/images/thor-accel-decode.png`](../../images/thor-accel-decode.png), [`docs/images/thor-accel-longprompt.png`](../../images/thor-accel-longprompt.png).
- **Machine-readable records:** [`table.md`](table.md), [`summary.json`](summary.json), [`summary-longprompt.json`](summary-longprompt.json), [`manifest.json`](manifest.json), [`longprompt/`](longprompt/), [`arms/`](arms/).

## What Pays on Thor (and What Does Not)

1. **Qwen4-35B-A3B Compact (`strata-q4-lite`): turn speculation OFF (`--spec 0`).**
   - In `standard-v1` (32K, 4 slots): `--spec 0` beats the shipped MTP `--spec 2` on both prefill (**1,092.94 vs 904.02 tok/s** at 4K, **1,080.21 vs 852.50 tok/s** at 16K) and decode (**44.35 vs 41.41 tok/s** at 4K, **44.23 vs 42.08 tok/s** at 16K), cutting 16K TTFT from **19.22 s → 15.17 s**.
   - At real long inputs (256K ctx, 1 slot, 215,851 prompt tokens): `--spec 0` prefills **23% faster** (**958 vs 780 tok/s**, TTFT **225.3 s vs 276.5 s**) with virtually identical decode (**43.0 vs 43.4 tok/s**). `--spec 4` matches `--spec 2` on prefill (779 tok/s) and adds +2.1 tok/s decode at 216K (45.5 tok/s), which does not pay back the 51.8 s prefill penalty.
   - Note on `sm_110` switches: `q4_mtp2_perf0` (`STRATA_SM110_PERF=0`) is flat (28.9/45.5 vs 28.5/45.7) and `strata-q4-lite` does not print the `sm_110` speed-switch line — those switches belong to the base `strata` engine.

2. **Inkling-2-Mini SQ-20 (`strata-inkling`): turn DFlash 2 OFF on Thor.**
   - Shipped auto DFlash 2 **hurts** single-request decode in `serving-smoke` (**20.1 vs 23.0 tok/s**, −13%) and is flat at 4 concurrent slots (29.2 vs 28.9 tok/s). `STRATA_SM110_PERF=0` has no effect (19.7/29.2).
   - Both `standard-v1` arms (`ink_off-std`, `ink_df2-std`) are marked `nonconforming` / `bench_failed` with 0 tok/s reported because `strata-inkling` truncates the 4K/16K prompts (`[InkElastic] off`, global KV cap 16,384 tokens) and reports prompt lengths outside the protocol's 2% tolerance.

3. **Hy4-Flash SQ-64 (`strata-hy4`): `dfly2` helps prefill and 4-up, not single-stream decode.**
   - In `serving-smoke`: `dfly2` improves 4-up total throughput (**15.8 vs 14.7 tok/s**, +7%) and is flat serial (17.1 vs 16.7).
   - At real long inputs (256K ctx, 1 slot): `dfly2` consistently speeds up prefill (**320 vs 306 tok/s** at 3.5K; **277 vs 258 tok/s** at 210K, cutting TTFT from 812.3 s → 757.4 s), while single-stream decode is mixed/flat (19.6 vs 22.6 at 3.5K; 19.8 vs 18.4 at 210K).
   - Shipped `strata-hy4 0.1.75.2` rejects `--draft-tokens` (only `--draft dfly2` / `--draft off` are accepted for the built-in drafter).

4. **Qwen3.6-35B-A3B UD-Q4_K_XL (`strata`): unresolved discrepancy between `serving-smoke` and `standard-v1`.**
   - In `serving-smoke` (32K, 4 slots): `--mtp 2` gains **+20% serial** (**46.9 vs 39.1 tok/s**), flat 4-up (62.6 vs 63.1). Turning `STRATA_SM110_PERF=0` dips serial slightly (**44.5 vs 46.9 tok/s**, −5%).
   - In `standard-v1` (32K, 4 slots, complete runs): `q36_off` and `q36_mtp2` measure **identical decode** (**41.77 vs 41.79 tok/s** at 4K; **24.68 vs 24.67 tok/s** at 16K), with `--mtp 2` ~2–3% slower on prefill (1,675.56 vs 1,712.68 at 4K; 1,495.55 vs 1,538.58 at 16K). This discrepancy between the two suites is left open rather than picking one.

5. **Qwen3.8-Flash-Next IQ3_S (engine `0.1.61`):**
   - `iq_df2` (DFlash 2, `--spec 6 --draft-conf 0.35`) completed `standard-v1` (**894.59 / 20.76 tok/s** at 4K; **1,122.13 / 19.96 tok/s** at 16K) and 128K long-input sweep (**1,150 tok/s** prompt, **29.0 tok/s** decode at 95,796 tokens).
   - `iq_off` and `iq_mtp4` did not start (see Hard Findings).

## Hard Findings (Engine / Pack Constraints)

1. **`0.1.75.2` release engine refuses the existing IQ3_S native pack** (`iq_rel` probe):
   - Without `--pack`/`--expert-profile`, the engine falls back to the AVX-512 Q2_0 path and exits:
     `strata: this CPU cannot run the expert kernel: missing AVX512F AVX512BW AVX512VL AVX512-VNNI AVX512-VBMI.`
   - Pointed at the IQ3_S native pack, `0.1.75.2` rejects the pack header (`native_experts.txt: layer 0 blob is 2176000 B but its formats make 1392640`). Running IQ3_S on Thor therefore requires the `0.1.61` engine until the pack format is reconciled.
2. **Native IQ packs cannot disable speculation completely (`--spec >= 2` required):**
   - Starting `iq_mtp4` / `iq_off` without the full native-pack flag tuple fails with:
     `strata generate: /home/sedanrobot2/.local/share/strata/Strata-data/packs/iq3_s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`

---

## Stage A — `serving-smoke` (32K context, 4 slots, own harness)

| arm | model | what is on | serial tok/s | 4-up tok/s | 4-up TTFT s | engine log evidence |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `q4_off` | qwen4-35B-A3B-Compact | no drafter | 28.5 | 45.6 | 0.94 | `MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB` |
| `q4_spec0` | qwen4-35B-A3B-Compact | `--spec 0` (sidecar loaded, no speculation) | 28.2 | 45.6 | 0.95 | - |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP sidecar, `--spec 2` (shipped default) | 28.5 | 45.7 | 1.00 | `MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB` |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP sidecar, `--spec 4` | 28.5 | 45.2 | 0.95 | `MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB` |
| `q4_mtp2_perf0` | qwen4-35B-A3B-Compact | MTP `--spec 2` + `STRATA_SM110_PERF=0` | 28.9 | 45.5 | 0.93 | `MTP: weights 203 MiB (fp32), experts 254 MiB, scratch + KV 506 MiB` |
| `q36_off` | qwen3.6-35B-A3B-UD-Q4_K_XL | no drafter | 39.1 | 63.1 | 0.59 | `strata-q36: context 32768 cells, prompt chunk 1024, MTP block loaded` |
| `q36_mtp2` | qwen3.6-35B-A3B-UD-Q4_K_XL | `--mtp 2` (shipped default) | 46.9 | 62.6 | 0.61 | `strata 0.1.75.2` |
| `q36_mtp2_perf0` | qwen3.6-35B-A3B-UD-Q4_K_XL | `--mtp 2` + `STRATA_SM110_PERF=0` | 44.5 | 62.9 | 0.60 | `strata 0.1.75.2` |
| `ink_off` | inkling-2-mini-sq-20 | no drafter | 23.0 | 28.9 | 2.51 | - |
| `ink_df2` | inkling-2-mini-sq-20 | DFlash 2 drafter (shipped auto) | 20.1 | 29.2 | 2.39 | `[InkDFlash2] DFlash 2 drafter on` |
| `ink_df2_perf0` | inkling-2-mini-sq-20 | DFlash 2 + `STRATA_SM110_PERF=0` | 19.7 | 29.2 | 2.44 | `[InkDFlash2] DFlash 2 drafter on` |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 16.7 | 14.7 | 2.32 | `strata-hy4` |
| `hy4_dfly2` | hy4-flash-sq-64 | `dfly2` drafter (shipped default) | 17.1 | 15.8 | 2.38 | `strata-hy4` |
| `iq_rel` | qwen3.8-flash-next-iq3_s | probe: `0.1.75.2` release engine | - | - | - | refused (missing AVX512 / pack format mismatch) |

## Stage B — `standard-v1` (32K context, 4 slots, T=0, medians of 3 repeats)

| arm | model | status | 4K prompt | 4K decode | 4K TTFT s | 16K prompt | 16K decode | 16K TTFT s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q4_spec0` | qwen4-35B-A3B-Compact | nonconforming¹ | 1,092.94 | 44.35 | 3.73 | 1,080.21 | 44.23 | 15.17 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | nonconforming¹ | 904.02 | 41.41 | 4.51 | 852.50 | 42.08 | 19.22 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | nonconforming¹ | 921.67 | 41.57 | 4.42 | 870.81 | 42.53 | 18.81 |
| `q36_off` | qwen3.6-35B-A3B-UD-Q4_K_XL | complete | 1,712.68 | 41.77 | 2.40 | 1,538.58 | 24.68 | 10.70 |
| `q36_mtp2` | qwen3.6-35B-A3B-UD-Q4_K_XL | complete | 1,675.56 | 41.79 | 2.45 | 1,495.55 | 24.67 | 10.99 |
| `iq_df2` | qwen3.8-flash-next-iq3_s (`0.1.61`) | complete | 894.59 | 20.76 | 4.64 | 1,122.13 | 19.96 | 14.69 |
| `iq_off` | qwen3.8-flash-next-iq3_s (`0.1.61`) | did not start | - | - | - | - | - | - |
| `iq_mtp4` | qwen3.8-flash-next-iq3_s (`0.1.61`) | did not start | - | - | - | - | - | - |
| `ink_off` | inkling-2-mini-sq-20 | nonconforming² | 0 | 0 | 0 | 0 | 0 | 0 |
| `ink_df2` | inkling-2-mini-sq-20 | nonconforming² | 0 | 0 | 0 | 0 | 0 | 0 |

¹ `arms/q4_*-std/README.md`: all repeats completed; flagged `nonconforming` solely because `no model file could be hashed` (`.strata` pack config).
² `arms/ink_*-std/README.md`: flagged `nonconforming` due to `no model file could be hashed`, prompt length outside 2% tolerance (3,423 vs 4K; 13,775 vs 16K), and payload reuse / truncation.

## Stage C — Real Long-Input Scaling with Drafters On vs Off (256K ctx; IQ3_S 128K ctx, 1 slot, T=0)

Measured with `tools/thor/accel_longprompt.py` (unique salt per prompt, `max_tokens=128`, own harness).

| arm | model | what is on | prompt tokens | TTFT s | prompt tok/s | decode tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `q4_spec0` | qwen4-35B-A3B-Compact | `--spec 0` | 3,565 | 3.4 | 1,046 | 45.1 |
| `q4_spec0` | qwen4-35B-A3B-Compact | `--spec 0` | 28,532 | 27.3 | 1,046 | 44.7 |
| `q4_spec0` | qwen4-35B-A3B-Compact | `--spec 0` | 114,089 | 114.3 | 998 | 43.1 |
| `q4_spec0` | qwen4-35B-A3B-Compact | `--spec 0` | 215,851 | 225.3 | 958 | 43.0 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP `--spec 2` (default) | 3,565 | 4.1 | 872 | 50.3 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP `--spec 2` (default) | 28,532 | 33.4 | 854 | 43.0 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP `--spec 2` (default) | 114,089 | 140.0 | 815 | 44.3 |
| `q4_mtp2` | qwen4-35B-A3B-Compact | MTP `--spec 2` (default) | 215,851 | 276.5 | 780 | 43.4 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP `--spec 4` | 3,565 | 4.1 | 869 | 48.9 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP `--spec 4` | 28,532 | 33.5 | 852 | 44.4 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP `--spec 4` | 114,089 | 140.5 | 812 | 44.9 |
| `q4_mtp4` | qwen4-35B-A3B-Compact | MTP `--spec 4` | 215,851 | 277.1 | 779 | 45.5 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 3,466 | 11.3 | 306 | 22.6 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 27,748 | 92.0 | 302 | 20.3 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 110,960 | 395.6 | 280 | 19.7 |
| `hy4_off` | hy4-flash-sq-64 | no drafter | 209,934 | 812.3 | 258 | 18.4 |
| `hy4_dfly2` | hy4-flash-sq-64 | `dfly2` (default) | 3,466 | 10.8 | 320 | 19.6 |
| `hy4_dfly2` | hy4-flash-sq-64 | `dfly2` (default) | 27,748 | 86.3 | 321 | 20.3 |
| `hy4_dfly2` | hy4-flash-sq-64 | `dfly2` (default) | 110,960 | 370.2 | 300 | 19.0 |
| `hy4_dfly2` | hy4-flash-sq-64 | `dfly2` (default) | 209,934 | 757.4 | 277 | 19.8 |
| `iq_df2` | qwen3.8-flash-next-iq3_s (`0.1.61`) | DFlash 2 (`--spec 6 --draft-conf 0.35`) | 3,595 | 4.3 | 838 | 22.8 |
| `iq_df2` | qwen3.8-flash-next-iq3_s (`0.1.61`) | DFlash 2 (`--spec 6 --draft-conf 0.35`) | 28,562 | 24.9 | 1,145 | 29.1 |
| `iq_df2` | qwen3.8-flash-next-iq3_s (`0.1.61`) | DFlash 2 (`--spec 6 --draft-conf 0.35`) | 95,796 | 83.3 | 1,150 | 29.0 |
| `iq_mtp4` | qwen3.8-flash-next-iq3_s (`0.1.61`) | MTP `--spec 4` | not run (`engine_did_not_start`) | - | - | - |
