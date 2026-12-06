# HANDOFF: owner/gpu-strixhalo-q4

## 1. Target
- **Cards this is for:** AMD Ryzen AI Max+ 395 / **AMD Radeon(TM) 8060S Graphics** (Strix Halo APU, `gfx1151`, RDNA 3.5, **40 CUs / 20 WGPs**, 32 MB MALL, integrated UMA — tested on 128 GB total memory configured with 96 GB GPU carve-out / 32 GB host RAM).
  - Real card guard (`engine/src/q4lite/q4_halo.hpp`, `engine/include/strata/core/halo_q4.hpp`, `engine/src/kernels/cuda/qsa_select.cu`, `engine/src/kernels/cuda/qsa_prompt_attn.cu`): matches ONLY `gfx1151` + `hipDeviceAttributeIntegrated == 1` + `(multiProcessorCount == 20 || multiProcessorCount == 40)` (Windows HIP reports 20 WGPs; Linux ROCm reports 40 CUs). Cleanly refuses Radeon 8050S (16 WGPs / 32 CUs), discrete RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`), RDNA4 (`gfx120x`), and NVIDIA cards, falling back to the standard path without crashing or changing answers.
- **Models and quantizations tested (live on `strix`):**
  - Engine B (`strata-q4-lite.exe`): `Qwen4-35B-A3B-Compact.strata`, `Qwen4-35B-A3B-Balanced.strata`, `Qwen4-35B-A3B-Ultra.strata`, `Qwen4-35B-A3B-MTP.strata`, `Qwen4-35B-A3B-PLE-Q4.gguf`.
  - Engine A (`strata.exe`, built with `-DSTRATA_HALO_Q4_BUILD=ON`): `Qwen4-35B-A3B-UD-Q4_K_XL` (`pack-UD-Q4_K_XL`, `trunk40-UD-Q4_K_XL.gguf`, `mtp-rt`, `expert-profile-40x256.bin`, `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` PLE).
- **Windows / Linux:** Built and hardware-verified on **Windows 11 Pro** (`NucBox_EVO-X2`, ROCm 7.x HIP SDK + MSVC 14.44). Linux code paths (`arch_defaults.cpp`, `pinned.cu`, `q4_tier.cu`, `q4_elastic.cu`, `40`-CU card guard) are implemented and compile-clean, but not yet benchmarked on Linux hardware (see §6).

## 2. Switches added (all off by default)
| Switch | What it does | Turn it on for |
|---|---|---|
| `STRATA_HALO_Q4=1` | Master switch for all Strix Halo Q4 optimizations (Engine B `strata-q4-lite`, Engine A `strata`, Control/serve launcher). When unset or `0`, the stock `0.1.75.1` / `0.1.75.2` path runs unchanged on all GPUs. | AMD Radeon 8060S (`gfx1151`, 20 WGP / 40 CU, integrated) only |
| `STRATA_HALO_Q4_EXACT=1` | Combined with `STRATA_HALO_Q4=1`: enables ONLY bit-exact lossless optimizations (zero-copy UMA/GTT slabs, skipping `+1.88 GiB` packed S8 copies, unlocked mmap PLE, 1-stream `hipGraph`, 1-graph verify+commit & 1-graph MTP round, weight-reusing `k_hc_up_mix_mfn`, verify-window `WIN_GRP=4`, device argmax, paged KV `#7884`-safe arena, batched GDN/QSA, MTP `dense_trim` `-1.03 GiB`, `T=1` self-commit). Greedy output matches `off` bit-for-bit. | Strix Halo when strict bit-for-bit parity with `off` is required |
| `-DSTRATA_HALO_Q4_BUILD=ON` (CMake, default `OFF`) | Optional CMake flag in `engine/cmake/strata_geometry.cmake` enabling `STRATA_Q4_OPT=1` compiled into HIP `q4_lite` `strata.exe` builds (`q4_opt_lossy()` still gated at runtime behind `STRATA_HALO_Q4=1` fast mode). Default `OFF` keeps stock HIP builds unchanged. | Engine A `strata.exe` Strix Halo HIP builds |
| `STRATA_HALO_Q4_PA_FAST=0/1`, `STRATA_HALO_Q4_SCORES_MIN=N`, `STRATA_HALO_Q4_SELECT_WMMA=0/1` | Registered per-subsystem overrides in `engine/src/kernels/cuda/{qsa_select.cu,qsa_prompt_attn.cu}` (only active under `STRATA_HALO_Q4=1`). | Strix Halo diagnostics / ablations |
| `STRATA_HALO_Q4_<SUB>=0/1` (Engine B internal kill switches) | Per-optimization kill switches (`ACTQ8`, `DENSE_Q8`, `S6_Q8`, `HC_Q8`, `HC_PF`, `S8F_GDN`, `PF_I8_NS`, `GDN_WMMA`, `GDN_BF16`, `CHUNK4K`, `QSA_2P`, `PAGED_KV`, `WIN_GRP`, `MTP_BITS`, `MTP_HEAD_Q4`, `MTP_Q8`, `MTP_VOCAB`, and default-OFF opt-ins `PLE_SEED`, `SCREEN`, `PLD`, `PACK`). Ignored when `STRATA_HALO_Q4` is off. | Strix Halo diagnostics / ablations |

## 3. Shared changes (if any)
Every edit to shared code (`engine/cmake/`, `engine/include/`, `engine/src/core/`, `engine/src/program/`, `engine/src/kernels/cuda/qsa_*.cu`, `terminal/`) is isolated in its own commit (all gated behind `STRATA_HALO_Q4=1` or `-DSTRATA_HALO_Q4_BUILD=ON`, OFF by default):
- `69bfba3361` — `engine/src/kernels/cuda/qsa_select.cu`, `engine/src/kernels/cuda/qsa_prompt_attn.cu`: gate Strix Halo exact `gfx1151` scorer and multi-KV Wave32 WMMA prompt attention behind `STRATA_HALO_Q4=1`.
- `621e8a57f2` — `engine/cmake/strata_geometry.cmake`, `engine/include/strata/core/halo_q4.hpp`, `engine/include/strata/core/q4_opt.hpp`: add `STRATA_HALO_Q4` / `STRATA_HALO_Q4_EXACT` runtime card-guarded helpers, `q4_opt_lossy()`, and default-OFF `-DSTRATA_HALO_Q4_BUILD` CMake option.
- `22c39c9201` — `engine/src/core/arch_defaults.cpp`, `engine/src/core/pinned.cu`, `engine/src/program/generate.cpp`: gate Linux `gfx1151` defaults parity, zero-copy GTT arena (`hipHostMallocCoherent`), and UMA PLE residency fix behind `STRATA_HALO_Q4=1`.
- `91b64f60df` — `engine/src/core/arch_defaults.cpp`: skip duplicate `+1.67 GiB` Q8/Q6 packed copies and enable `RDNA_KQ_ALL` in `STRATA_HALO_Q4=1` fast mode.
- `432309dd0c` — `terminal/strata_control/qwen4_family.py`, `terminal/tests/terminal/test_halo_q4_control.py`: gate Strix Halo Qwen4 STRP v1 (`terminal/data/qwen4_strp_ranks.bin`), `--parallel`, `--ple-io`, `--mtp-screen`, and `--prefill auto` behind `STRATA_HALO_Q4=1`.
- `3bedd54ce9` — `engine/include/strata/kernels/window_limits.hpp`, `engine/src/core/mtp.cpp`, `engine/src/program/generate.cpp`: raise single-GPU batch ceiling to `kBatchMaxSlots = 64` (gated behind `STRATA_HALO_Q4=1`) and add MALL MTP drafter optimizations (`dense_trim` saving `1,037 MiB`, `fuse_head_gr`, `head_mix_multi`, non-blocking `min_p` draft loop).
- `aa76c1d7aa` — `terminal/serve/server.py`: enable `COALESCE_PREFILL=16` batch coalescing under `STRATA_HALO_Q4=1`.
- `1a82af5029` & `7e97898f4f` — `terminal/data/settings-register.json`: register `STRATA_HALO_Q4`, `STRATA_HALO_Q4_EXACT`, `STRATA_HALO_Q4_PA_FAST`, `STRATA_HALO_Q4_SCORES_MIN`, and `STRATA_HALO_Q4_SELECT_WMMA` (`python tools/settings_register.py --check` and `python tools/release_manifest.py --check` exit 0).
- `e8d324a3bf` — `engine/include/strata/core/halo_q4.hpp`, `engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/kernels/cuda/qsa_select.cu`: accept Windows HIP WGP count (`20`) alongside Linux CU count (`40`) in the `gfx1151` integrated card guard.
- `352d793f0f` — `engine/src/core/mtp.cpp`, `engine/src/core/verify.cpp`, `engine/src/program/generate.cpp`: revert `mtp_qfuse_hc_on()` (fixes `gfx1151` MTP prefill TDR under `STRATA_HIP_FAST_DEC=1`), enable bit-exact `one_token_self_commit()` & `head_mix_multi_enabled()` under `STRATA_HALO_Q4=1`, and remove cold unlocked PLE mmap fallback when `ple_resident_admit` rejects the table on tight Windows RAM.

*(Non-shared backend/kernel/tool commits: `dd24f2987c`, `e3759b005a`, `20015f2825`, `7e8d2d2c81`, `8fd6f79e07`, `4c547d3fb2`, `30f9c2525d`, `67f7ff8171`, `fdcc6ff939`, `361a2fa919`, `bd2a306ad8`, `4dfebb14bf`, `edb07ecd9e`, `1280c65f92`, `c5150f2ea8`, `0ba9b92616`.)*

## 4. Answers
- **Same output with the switch on and off (temperature 0)?**
  - **EXACT mode (`STRATA_HALO_Q4=1 STRATA_HALO_Q4_EXACT=1`):** **YES — 100% bit-for-bit identical** to `off` across all tested tiers, models, prompt lengths, and plain + MTP decode:
    - Engine B `Compact`: **36/36 golden `mean KL(off||exact) = 0.000000`, `0` top-1 diffs, max KL `0.00000`**; **`12/12` greedy `ident` ALL IDENTICAL** (`p00..p03`, `L8448`, `L16640`, plain + MTP K=2); bit-identical at `32K` (`1fb211fc3a`) and `64K` (`9551ba9623`); `EXACT` MTP `K=4` (`WIN_GRP=4`) `1/1` identical to plain.
    - Engine B `Balanced`: **36/36 golden `mean KL = 0.000000`, `0` top-1 diffs**; **`10/10` greedy `ident` ALL IDENTICAL** (`p00..p03`, `L8448`, plain + MTP K=2).
    - Engine B `Ultra`: **36/36 golden `mean KL = 0.000000`, `0` top-1 diffs**; **`10/10` greedy `ident` ALL IDENTICAL** (`p00..p03`, `L8448`, plain + MTP K=2).
    - Engine A `UD-Q4_K_XL` (`strata.exe`): **`10/10` plain decode + `10/10` MTP `spec=4` ALL IDENTICAL** (`code/prose/chat` prompts), and `10/10` `exact MTP == exact plain`.
  - **FAST mode (`STRATA_HALO_Q4=1`, `_EXACT` unset):** **NO (intentionally lossy, 100% deterministic run-to-run).**
    - Engine B `Compact` 36-probe golden: **ALL 5/5 GATES PASS** (`top-1 0.89236` vs owner `0.89288` `-0.05 pt`, `KL 0.211803` vs owner `0.213052` `-0.6%`, `34/36` probes within band, `0` NaN; `fast-vs-off mean KL 0.006315`; `6/6` plain==MTP identical, deterministic `167f51fa5f`).
    - Engine B `Balanced` 36-probe golden: `top-1 0.96858` (`+0.07 pt` above owner `0.96788`), `KL 0.027615` (lower than `off` `0.028112`), `0` NaN, `5/5` plain==MTP identical, deterministic `8a0f939fe7`.
    - Engine B `Ultra` 36-probe golden: `top-1 0.97552` (exact match to `off` `0.97552`), `KL 0.015142` vs `off` `0.013573` (`+0.00157` abs KL; setting `STRATA_HALO_Q4_PF_I8_NS=2` reduces KL to `0.013790`, or `STRATA_HALO_Q4_EXACT=1` gives `0.013573`), `0` NaN, `5/5` plain==MTP identical, deterministic `1d87d1343a`.
    - Engine A `UD-Q4_K_XL` `fast`: `10/10` deterministic across R1/R2/R3 (plain and MTP); note `fast MTP == fast plain` is `2/10` due to `T=1` `Q8_0` DPP vs multi-row verify kernels (`exact` is `10/10`).
- **Prompts used:** `p00..p03` (short), `pd_short.txt`, `L8448` (`8K+`), `L16640` (`16K+`), `32K`, `64K`, `128K`, `256K` (`jobs_all.jsonl` + `mk_long_job.py`), and `code/prose/chat` (`strix_bench_win.py`).
- **Itemized list of EVERY lossy optimization active ONLY in `FAST` mode (`STRATA_HALO_Q4=1`, `_EXACT` unset):**
  1. `ACTQ8` (`q4_engine.cu`, `q4_mtp.cu`): `Q8_1` (`v_dot4`) activations for routed experts (`N = 1..16`).
  2. `DENSE_Q8` & `S6_Q8` (`q4_hc.cu`, `q4_model.hpp`, `q4_engine.cu`): barrier-free `WPR=1` `Q8_1` (`v_dot4`) activations for decode/verify `S8_K` (`gemv_s8f_q8_halo`, fused `gemv2_swiglu_s8_q8_halo`) and `S6_K` dense projections.
  3. `HC_Q8` (`q4_hc.cu`, `q4_engine.cu`): fused `Q8_1` (`v_dot4`) down/inject in `hc_read_fused_fn_q8` (`N = 1..64`).
  4. `HC_PF` (`q4_hc.cu`, `q4_engine.cu`): 4-pass 1-slice INT8 WMMA fused prefill hyper-connection read (`hc_read_prefill_halo`, `N >= 128`).
  5. `S8F_GDN` (`q4_model.cu`): route `gdn.qkv` and `gdn.z` through `S8F` file-form decode GEMV.
  6. `PF_I8_NS=1` (`q4_moe.cu`, `q4_moe_halo.inc`, `q4_moe_i8_host.inc`, `q4_prefill.hpp`): 1-slice register-direct Wave32 INT8 WMMA (`k_i8_dir_wire_halo`, `k_i8_dirx_halo`) + fused `FWHT-128+INT8` split for prefill dense & MoE GEMMs (`NS=2` available via `STRATA_HALO_Q4_PF_I8_NS=2`).
  7. `k_halo_s8_rows_tok` (`q4_moe.cu`): FP32 per-row wire `S8_K` GEMM for small-row prefill projections.
  8. Bucketed hybrid MoE (`q4_moe_halo.inc`): routes experts with `exp_cnt[e] < 8` to `Q8_1` `v_dot4` and `>= 8` to INT8 WMMA (deterministic via `exp_cnt[e]`).
  9. `GDN_WMMA` (`q4_gdn_halo.cuh`, `q4_gdn.cu`): FP16-`h16` chunked Wave32 WMMA GDN prefill recurrence + fused `y16 -> fwht+i8`.
  10. `GDN_BF16` (`q4_gdn.cu`, `q4_mixers_fn.cu`): `BF16` recurrent GDN state for concurrent serving (`S >= 2` slots only; `C1` stays FP32).
  11. `QSA_2P` (`q4_qsa_two_pass.cuh`, `q4_attn.cu`): Two-Pass INT8 QSA block scorer (8-query/CTA Pass-1, `k_sb=128`) + multi-KV Wave32 WMMA prompt attention.
  12. `CHUNK4K` (`q4_main.cpp`): 4096-token prefill chunk size (trades ~`+3.3–5.2 GiB` peak scratch VRAM on 128 GB UMA for higher WMMA utilization).
  13. Engine A `q4_opt_lossy()` (`iq_kernels.cu`, `rdna_mmvq.cu`, `native_mmvq.cu`, `moe_fused_iq.cu`, `arch_defaults.cpp`): `STRATA_Q4_OPT` Wave32 DPP `Q8_0` decode, `RDNA_KQ_ALL`, `Q6_K`/`Q8_0` register-direct INT8 WMMA prefill, and `Q4_K` down `i8_expert`.
  - *(Note: MTP drafter quantization `MTP_BITS=8` / `MTP_HEAD_Q4=1` / `MTP_Q8=1` does not change greedy answers because the target model verifies exact logits; `PLE_SEED`, `SCREEN`, and `PLD` are opt-in and default OFF.)*

## 5. Numbers on the target card (alternating off/exact/fast, >= 3 runs each)
All measurements on `strix` (`AMD Radeon(TM) 8060S Graphics`, `gfx1151`, 20 WGPs / 40 CUs, Windows 11 Pro), `0` Windows TDR / watchdog events across all final runs. Raw per-run numbers `[R1, R2, R3]` and medians shown below.

### Engine B (`strata-q4-lite.exe`, Stage 3 `c5150f2ea8`) — Short & Medium Context (`Compact`, `Balanced`, `Ultra`)
| Model, context, users | Prompt tok/s (`off` -> `exact` -> `fast`) | Answer tok/s (`off` -> `exact` -> `fast`) | Peak VRAM MiB (`off` -> `exact` -> `fast`) |
|---|---|---|---|
| **Compact**, 4K PF / C1 plain | `835` `[836,835,830]` -> `927` `[926,927,928]` (`x1.11`) -> **`1,680`** `[1680,1680,1678]` (**`x2.01`**) | `42.88` `[42.44,42.88,43.27]` -> `50.56` `[50.96,49.24,50.56]` (`x1.18`) -> **`50.76`** `[51.49,50.34,50.76]` (`x1.18`) | `15,220` -> **`13,485`** (`-1,735`) -> `18,572` |
| **Compact**, 16K PF / C1 MTP K=2 | `810` `[810,809,810]` -> `894` `[894,893,894]` (`x1.10`) -> **`1,808`** `[1808,1808,1809]` (**`x2.23`**) | `70.96` `[70.10,70.96,71.27]` -> `86.07` `[86.52,86.07,85.84]` (`x1.21`) -> **`94.98`** `[94.98,94.64,95.09]` (**`x1.34`**; `x2.21` vs plain) | `15,032` -> **`13,358`** (`-1,674`) -> `16,755` (decode) |
| **Balanced**, 4K PF / C1 plain | `834` `[834,833,835]` -> `924` `[925,923,924]` (`x1.11`) -> **`1,698`** `[1698,1698,1696]` (**`x2.04`**) | `40.31` `[39.65,40.31,40.48]` -> `47.11` `[47.53,45.77,47.11]` (`x1.17`) -> **`48.06`** `[47.95,48.39,48.06]` (`x1.19`) | `25,873` -> **`24,137`** (`-1,736`) -> `29,096` |
| **Balanced**, 16K PF / C1 MTP K=2 | `801` `[801,801,792]` -> `889` `[890,888,889]` (`x1.11`) -> **`1,818`** `[1818,1819,1818]` (**`x2.27`**) | `64.85` `[64.27,64.85,65.02]` -> `78.05` `[78.05,78.05,78.13]` (`x1.20`) -> **`82.02`** `[81.99,82.02,82.46]` (**`x1.27`**) | `25,685` -> **`24,010`** (`-1,675`) -> `25,055` (decode) |
| **Ultra**, 4K PF / C1 plain | `831` `[831,831,832]` -> `910` `[909,910,911]` (`x1.10`) -> **`1,677`** `[1677,1673,1680]` (**`x2.02`**) | `38.28` `[38.91,38.25,38.28]` -> **`45.72`** `[46.03,45.72,45.69]` (`x1.19`) -> `45.24` `[45.24,46.24,44.75]` (`x1.18`) | `31,073` -> **`29,343`** (`-1,730`) -> `34,425` |
| **Ultra**, 16K PF / C1 MTP K=2 | `797` `[787,797,797]` -> `880` `[879,880,880]` (`x1.10`) -> **`1,804`** `[1803,1804,1804]` (**`x2.26`**) | `61.83` `[62.46,61.83,61.78]` -> `75.54` `[75.61,75.47,75.54]` (`x1.22`) -> **`79.47`** `[79.42,79.58,79.47]` (**`x1.29`**) | `30,886` -> **`29,211`** (`-1,675`) -> `32,608` (decode) |

### Engine B (`strata-q4-lite.exe`, Stage 3 `c5150f2ea8`) — Long Context (`32K..256K`) & Batched Serving (`C32`, `C64`)
| Model, context, users | Prompt tok/s (`off` -> `exact` -> `fast`) | Answer tok/s (`off` -> `exact` -> `fast`) | Peak VRAM MiB (`off` -> `exact` -> `fast`) |
|---|---|---|---|
| **Compact**, 32K, C1 (3 runs) | `791.5` `[793.6,791.1,791.5]` -> `870.8` `[871.5,870.6,870.8]` (`x1.10`) -> **`1,798.5`** `[1796.5,1798.5,1799.5]` (**`x2.27`**) | `41.15` `[41.15,41.15,41.08]` -> `48.13` `[48.74,48.06,48.13]` (`x1.17`) -> **`50.30`** `[50.24,50.30,50.46]` (`x1.22`) | `14,437` -> **`12,702`** (`-1,735`) -> `14,854` |
| **Compact**, 64K, C1 (3 runs) | `769.6` `[769.6,769.8,766.5]` -> `857.5` `[858.7,857.5,857.2]` (`x1.11`) -> **`1,795.0`** `[1798.0,1795.0,1795.0]` (**`x2.33`**) | `40.64` `[40.64,40.58,41.28]` -> `47.24` `[47.26,47.24,47.20]` (`x1.16`) -> **`50.14`** `[50.15,50.12,50.14]` (`x1.23`) | `14,824` -> **`13,089`** (`-1,735`) -> `15,253` |
| **Compact**, 128K, C1 (1 run) | `725.2` -> **`1,784.7`** (**`x2.46`**) | `39.95` -> **`45.82`** (`x1.15`) | `15,597` -> `16,051` |
| **Compact**, 256K, C1 (1 run) | `657.8` -> **`1,756.9`** (**`x2.67`**) | `37.43` -> **`42.97`** (`x1.15`) | `17,146` -> `17,648` |
| **Compact**, `--parallel 32` (C32, 3 runs) | — (batched decode `--par-test`) | `167.0` `[167.1,167.0,166.5]` -> **`235.2`** `[235.2,234.9,235.3]` (`x1.41`) -> **`274.0`** `[273.0,274.0,276.0]` (**`x1.64`**) agg | `19,337` -> **`17,246`** (`-2,091`) -> **`18,669`** (`-668`) |
| **Compact**, `--parallel 64` (C64, 3 runs) | — (batched decode `--par-test`) | `236.9` `[236.7,237.7,236.9]` -> **`299.5`** `[300.0,299.4,299.5]` (`x1.26`) -> **`341.7`** `[341.7,340.3,342.0]` (**`x1.44`**) agg | `24,352` -> **`22,259`** (`-2,093`) -> **`22,813`** (`-1,539`) |

*(Stage 3 graphed `--bench-window` on Compact FAST: `N=1 18.55 ms`, `N=2 22.12 ms`, `N=3 24.49 ms`, `N=4 30.33 ms`, `N=6 35.46 ms`, `N=8 40.27 ms`, `N=12 52.88 ms`, `N=16 62.87 ms` — `-31%` at `N=16` vs pre-Stage-3 `90.66 ms`.)*

### Engine A (`strata.exe`, `-DSTRATA_HALO_Q4_BUILD=ON`, `0ba9b92616`) — `UD-Q4_K_XL` (3 alternating runs)
| Workload | Metric (`off` -> `exact` -> `fast`) | Free VRAM after load (`off` -> `exact` -> `fast`) |
|---|---|---|
| **UD-Q4_K_XL**, plain decode (10 prompts) | `47.89` `[47.88,47.93,47.89]` -> `47.02` `[47.02,46.98,47.05]` -> **`48.99`** `[49.04,48.99,48.88]` (`+2.3%`) | `81,413` -> `81,413` -> **`83,086 MiB`** (**`+1,673 MiB` saved**) |
| **UD-Q4_K_XL**, MTP `spec=4` overall (10 prompts) | `63.29` `[63.30,63.29,63.21]` -> `63.35` `[63.35,63.40,63.31]` -> **`64.57`** `[64.57,64.55,64.70]` (`+2.0%`) | `79,412` -> **`80,442`** (`+1,030`) -> **`82,115 MiB`** (**`+2,703 MiB` saved**) |
| **UD-Q4_K_XL**, MTP `spec=4` code (4 prompts) | `69.30` `[69.38,69.27,69.30]` -> `69.53` `[69.53,69.65,69.47]` -> **`74.92`** `[74.92,74.88,75.20]` (**`+8.1%`**) | MTP drafter: `1,960` -> **`929 MiB`** (`-1,031 MiB`) |
| **UD-Q4_K_XL**, prefill `4K / 16K / 32K` | `4K`: `1708.3` `[1703.8,1710.7,1708.3]` -> `1698.8` `[1698.8,1666.4,1703.2]` -> **`1737.9`** `[1737.3,1737.9,1749.4]`<br>`16K`: `1786.7` `[1790.3,1786.7,1783.1]` -> `1791.7` `[1791.7,1847.7,1782.4]` -> **`1838.0`** `[1838.0,1821.5,1839.1]`<br>`32K`: `1775.9` `[1760.8,1775.9,1803.3]` -> `1780.6` `[1780.6,1826.5,1775.8]` -> **`1857.9`** `[1857.9,1819.5,1878.8]` (`+4.6%`) | Same carve-out footprint (`-1,673 MiB` in `fast`) |

Commands used (all executed via `jobq.py submit strix --lock gpu`):
```powershell
# Engine B (strata-q4-lite.exe) alternating off / exact / fast gate (Compact, Balanced, Ultra):
python -I -B C:\strata-test\owner-strixhalo\tools\cg_halo.py --tier Compact --files C:\strata-lanes\hip-e28\models --kit C:\strata-lanes\hip-e28\kit --out C:\strata-test\owner-strixhalo\results\stage3-compact --pairs 3 --stage gold,speed,ident --long 8448,16640 --arm "off=C:\strata-test\owner-strixhalo\build" --arm "exact=C:\strata-test\owner-strixhalo\build|STRATA_HALO_Q4=1,STRATA_HALO_Q4_EXACT=1" --arm "fast=C:\strata-test\owner-strixhalo\build|STRATA_HALO_Q4=1"

# Engine B long-context (32K, 64K, 128K, 256K) & parallel serving (C32, C64):
python -I -B C:\strata-test\owner-strixhalo\tools\cg_halo.py --tier Compact --files C:\strata-lanes\hip-e28\models --kit C:\strata-lanes\hip-e28\kit --out C:\strata-test\owner-strixhalo\results\s3-ctx32-64 --pairs 3 --stage ctx --ctx 32768,65536 --ctx-gen 128 --arm "off=..." --arm "exact=..." --arm "fast=..."
python -I -B C:\strata-test\owner-strixhalo\tools\cg_halo.py --tier Compact --files C:\strata-lanes\hip-e28\models --kit C:\strata-lanes\hip-e28\kit --out C:\strata-test\owner-strixhalo\results\s3-par --pairs 3 --stage par --par 32,64 --par-gen 64 --arm "off=..." --arm "exact=..." --arm "fast=..."

# Engine A (strata.exe built with -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON) UD-Q4_K_XL A/B:
python -I -B C:\strata-test\q4-strix\scripts\strix_bench_win.py decode <out> --exe C:\strata-test\owner-strixhalo\stage-eng\strata.exe --categories "chat,code,prose" --max-new 128 [--env STRATA_HALO_Q4=1 ...] -- --pack ... --native ... --ple-gguf ... --expert-profile ... --expert-cache auto --kv int8 --no-prefill-borrow --max-context 32768 --prefill 4096 [--mtp mtp-rt --spec 4]
```

## 6. Not tested / risks
- **Not tried on:**
  - **Linux ROCm (`gfx1151`):** Linux paths (`40`-CU card guard, `hipHostMallocCoherent` zero-copy arena, `arch_defaults.cpp` Linux parity) are implemented and compile-clean, but only Windows 11 Pro was available on `strix`.
  - **Other GPUs (`gfx1100`, `gfx1201`, `gfx1150`/8050S, NVIDIA CUDA, Apple Metal, Intel SYCL):** Not run live on non-Strix hardware in this branch; every optimization is strictly gated behind `STRATA_HALO_Q4=1` (OFF by default) AND the `gfx1151 && integrated == 1 && (MPs == 20 || MPs == 40)` runtime guard.
  - **`UD-Q6_K_XL` / `UD-Q8_K_XL` GGUFs:** Not present on `strix` disk (`UD-Q4_K_XL` was tested live; `Compact`, `Balanced`, and `Ultra` `.strata` tiers were all tested live).
- **Known side effects / tradeoffs:**
  - `CHUNK4K=1` in Engine B `FAST` mode increases peak prefill scratch VRAM by `~3.3–5.2 GiB` (`15.2 -> 18.6 GiB` on `Compact`, `31.1 -> 34.4 GiB` on `Ultra`) — trivial on 96–128 GB Strix Halo carve-outs; can be disabled with `STRATA_HALO_Q4_CHUNK4K=0` (`EXACT` mode saves `-1.73 GiB` vs `off`).
  - On `Ultra.strata` (ultra-low `0.0134` baseline KL), `FAST` mode's `PF_I8_NS=1` + `HC_PF` increases absolute golden KL by `+0.00157` (`0.01357 -> 0.01514`, `+13.2%` relative against `0.01338`, while matching `off` `top-1 = 0.97552` exactly). Setting `STRATA_HALO_Q4_PF_I8_NS=2` brings Ultra KL back to `0.01379` (`+3.1%`), and `STRATA_HALO_Q4_EXACT=1` gives `0.01357` (`0.000000` KL vs `off`).
  - On Engine A `UD-Q4_K_XL` in `FAST` mode, `fast MTP == fast plain` matches on `2/10` prompts due to `T=1` Wave32 DPP vs `T=2..6` multi-row verify rounding; `EXACT` mode matches `10/10` both `exact == off` and `exact MTP == exact plain`.
  - On Engine A `UD-Q4_K_XL`, `exact` plain decode is `47.02` vs `off` `47.89` (`-1.8%`, within ~0.9 tok/s), while `exact` MTP `spec=4` is `63.35` vs `63.29` with `-1,030 MiB` VRAM saved and `fast` beats `off` on every metric (`plain 48.99`, `MTP 64.57` / `code 74.92`, `p32k 1857.9`, `-1,673` to `-2,703 MiB` VRAM).
  - Pre-existing unrelated test note: in `terminal/tests/terminal/`, `test_drafting_selector_q4.py` has 2 pre-existing failures on `209be8e612` (`drafting.py` untouched); all 342 Halo/Qwen4/Strix/control/register/tool tests PASS both with `STRATA_HALO_Q4` unset and `=1`.
