# HANDOFF: owner/architecture

Base commit: `3f72fa2826` (`v0.2.29` release) -> `badbb4de8b` (`17` commits: Phase 1 `PR 1.1`–`1.5`, Phase 2 `PR 2.1`–`2.4`, Phase 3 `PR 3.1`–`3.4`, Phase 4 `PR 4.1`–`4.3` + hardware-gate polish).

## 1. What
- **What it changes:** Implements the complete 4-phase, 16-PR Qwen4-35B-A3B research & engineering architecture suite across `strata-q4-lite` (`.strata` packs, CUDA & ROCm HIP), the main `strata` engine (`GGUF` / native pack, CUDA, Metal, multi-GPU EP), and `terminal/tools`:
  - **Phase 1 (`PR 1.1`–`1.5`):** In-place `S8_K` trunk stream-packing (`-1.38` to `-1.73 GiB` VRAM) & 4-col/CTA HC kernels; `sm_80/89/90/100/120` defaults & HIP `STRATA_Q4_OPT` + graph-scoped HIP dual-stream; zero-D2H GPU speculative rejection sampling (`MTP` & `DFlash2`), BF16 MTP trunk (`-101.6 MiB`), auto `32,768`-row screen head; `dp4a` `lm_head`, `__constant__` `S1.5_K`/`E8P` LUTs, BF16 router, fused GDN norm/tail; Metal `M1`–`M4` simdgroup `.strata` prefill + `GEO_NJ` `hcf` + tiled decode + RDNA3/4 `gfx11`/`gfx12` INT8 WMMA.
  - **Phase 2 (`PR 2.1`–`2.4`):** Metal `DFlash2` `16Q/2KV/128/2048` geometry + `--draft-tap block-input`; `MonoMoE` Weight-Major `SwapAB` MoE kernel (`M=1..8`); `SpecMoEOff++ & MoRE` hybrid VRAM/DDR5 offload engine (mapped-host CUDA-Graph doorbell, double-buffered multi-hit PCIe staging + AVX-512/AVX2 single-hit CPU pool, MoRE CKA layer-`l -> l+1` prefetch, compact 90-B PLE DMA, non-blocking elastic hot-swap, `DynDraftKController` `K -> 6`); unified single-grid multi-codec MoE prefill (`400 -> 80` launches/chunk), lifetime-aliased scratch (`-225` to `-433 MiB` mixers arena), BF16 4-stream HC prefill, fused GDN `[12352, 2048]` input GEMM, Metal WY chunked GDN & `Q4S_ROT_ACT` pre-rotated INT8 MM.
  - **Phase 3 (`PR 3.1`–`3.4`):** QSA verify anchor sharing (`(K+1)*B -> K+B`), elastic `ix_pooled` (`131 MB -> 2 MB` idle/slot), `k8v4` `m16n8k32` IMMA Tensor-Core prompt attention; zero-materialization LSA indexer (`-1.07 GB`/chunk at `1M` ctx, `0 B` score scratch) & `1.125 * 2^e` bucketed CUDA Graph decode (`10` graphs covering `0..1M`); opt-in `--qsa-lsa` mutual-NN Ward semantic clustering; Mirage-style 2-sublayer static Hopper/Blackwell PDL megakernels (`q4_sublayer_mega.cuh`).
  - **Phase 4 (`PR 4.1`–`4.3`):** `UniEP` intra-rank token deduplication multicast (`-74.99%` P2P bytes, `3.59x` faster dispatch on `2x RTX A4000`), mapped-pinned `comm -> comp` atomic cursor, fixed-slot deterministic combine, split `DFlash2` (`Rank 0` draft, `EP` verify); in-pipeline token-budgeted sub-chunk prefill yield (`--prefill-yield-tokens N` / `STRATA_PREFILL_YIELD_TOKENS`, `-99.2%` decode ITL p99 under `3 writers + 45K reader`); `Strata Cache Bridge` (`.strata-bridge` binary format, CPU/CUDA KV + $O(1)$ `[128,128]` GDN recurrent state + `ix_pooled` QSA translator in `2.70 ms` across 40 layers, and `terminal/tools/q4_bridge_train.py`).
- **What a user notices:** With all switches unset (default), **nothing changes** (`0.2.29` behavior is preserved). With `STRATA_Q4_ARCH=1` (or `STRATA_Q4_ARCH=1 STRATA_Q4_ARCH_EXACT=1`), VRAM footprint drops by **`1.7–1.9 GiB`**, resident speculative decode jumps **`+5%` to `+19%`**, 16 GB forced-offload decode jumps **`+45%` plain (`101.5 -> 147.6 tok/s`) and `+101%` to `+119%` speculative (`181.2 -> 363.9–397.8 tok/s`)**, long-context QSA (`64K–1M`) eliminates `1.07 GB` score scratch and speeds decode up to **`4.34x`** at `64K`, `2-GPU` EP dispatch P2P traffic drops **`75%`**, and multi-slot decode p99 latency under concurrent prefill drops from **`560 ms -> 4.3 ms`**.

## 2. Where
- **Meant for (cards / systems / models):**
  - NVIDIA CUDA `sm_80/86/89/90/100/120` (tested live on **RTX PRO 6000 Blackwell 96 GB `sm_120`**, **2x RTX A4000 16 GB `sm_86`**, and **Windows 11 RTX 5070 12 GB `sm_120`**)
  - AMD ROCm HIP `gfx11xx` / `gfx12xx` (tested live on **Radeon AI PRO R9700 32 GB `gfx1201`**)
  - Apple Silicon Metal (tested live on **Apple M5 Max 128 GB**, macOS `27.3`)
  - Models tested: `Qwen4-35B-A3B-Ultra.strata`, `Qwen4-35B-A3B-Balanced.strata`, `Qwen4-35B-A3B-Compact.strata`, `Qwen4-35B-A3B-MTP.strata`, `Qwen4-35B-A3B-PLE-Q4.gguf`, `Qwen4-35B-A3B-UD-Q4_K_XL.gguf`.
- **Folders touched:**
  - `engine/include/strata/core/`, `engine/include/strata/comm/`, `engine/include/strata/bridge/`, `engine/include/strata/program/`
  - `engine/src/q4lite/`, `engine/src/core/`, `engine/src/kernels/`, `engine/src/comm/`, `engine/src/bridge/`, `engine/src/program/`, `engine/src/ngram/`
  - `engine/metal/` (`kernels/`, `src/`, `tests/`)
  - `engine/cmake/`, `engine/CMakeLists.txt`, `engine/tests/`
  - `terminal/tools/` (`q4_bridge_train.py`, `test_q4_bridge_train.py`)
- **Should the answers stay exactly the same?**
  - **Switches unset (`STRATA_Q4_ARCH` unset / `0`):** **Yes** — `0.2.29` code paths run untouched.
  - **Exact mode (`STRATA_Q4_ARCH=1 STRATA_Q4_ARCH_EXACT=1`):** **Yes** — only lossless / mathematically exact optimizations run (`1 / 1 prompts identical` plain == spec across every tested card and tier; `100%` greedy token match to `0.2.29` on Compact, Balanced, and R9700 Ultra; on 4K Ultra CUDA `k8v4`, unified single-grid `tc8` tile sorting changes FP32 summation order at one boundary tie-break while preserving `1/1` plain == spec exactness).
  - **Fast mode (`STRATA_Q4_ARCH=1`):** Purposefully enables lossy approximations (`BF16` 4-stream HC prefill, `BF16` router/GDN gates on CUDA, `dp4a` `lm_head`, `QSA_VERIFY_SHARE`, `BF16` megakernel GDN state, auto 32K screen head, fast sub-grid prefill yield). Passes **`1 / 1 prompts identical` (`plain == spec`)** across all 3 repetitions of `Ultra 4K`, `Compact 4K`, `Balanced 16 GB`, and `R9700 Compact/Ultra`.

## 3. Switches Added (All Off by Default)

| Switch / Flag | What it does | Mode & Target |
|---|---|---|
| `STRATA_Q4_ARCH=1` | Master umbrella enabling the Phase 1–4 optimization suite | Fast (`=1`) or Exact (`+ STRATA_Q4_ARCH_EXACT=1`) |
| `STRATA_Q4_ARCH_EXACT=1` / `STRATA_EXACT=1` | Disables all lossy fast-mode approximations while keeping all lossless speed & VRAM wins | All backends |
| `STRATA_Q4_PACK_S8=1` | In-place `S8_K` trunk stream-packing (`-1.38` to `-1.73 GiB` VRAM) | Lossless (CUDA & `gfx11`/`gfx12` HIP) |
| `STRATA_Q4_HC_4COL=1` | 4-col/CTA hyper-connection read/mix kernels | Lossless (CUDA & HIP) |
| `STRATA_Q4_SPEC_GPU=1` | Zero-D2H GPU speculative rejection sampling (`MTP` & `DFlash2`) | Lossless (CUDA & HIP) |
| `STRATA_Q4_MTP_BF16=1` | BF16 MTP drafter trunk (`203.4 -> 101.8 MiB`, target unchanged) | Lossless target verification |
| `STRATA_Q4_MTP_AUTO_SCREEN=1` | Auto `32,768`-row MTP screen head on `<= 24 GiB` GPUs | Fast mode only |
| `STRATA_Q4_D_DP4A=1` | `dp4a` INT8 `lm_head` decode GEMV | Fast mode only |
| `STRATA_Q4_CONST_LUT=1` | `__constant__` memory `S1.5_K` & `E8P` codebooks | Lossless (CUDA & HIP) |
| `STRATA_Q4_BF16_GATES=1` | BF16 MoE router & GDN `a/b` gate projections | Fast mode (CUDA default under `ARCH=1`; opt-in on HIP) |
| `STRATA_Q4_GDN_FUSE=1` | Fused GDN L2-norm + delta recurrence / tail | Lossless |
| `STRATA_Q4_MOE_UNIFIED=1` | Unified single-grid multi-codec MoE prefill (`400 -> 80` launches/chunk) | Lossless (`sm_80+`) |
| `STRATA_Q4_SCRATCH_ALIAS=1` | Lifetime-aliased PLE/GDN/QSA scratch (`1049 -> 616 MiB` CUDA, `584 -> 359 MiB` HIP) | Lossless (CUDA & HIP) |
| `STRATA_Q4_HC_BF16=1` | BF16 4-stream HC residual in `N >= 64` prefill | Fast mode (`sm_80+`) |
| `STRATA_Q4_SPECMOEOFF=1` | `SpecMoEOff++` mapped doorbell + multi-hit DMA + AVX-512/AVX2 CPU MoE + MoRE + compact PLE + `DynDraftK` | Exact & Fast (`experts_host > 0`) |
| `STRATA_Q4_MONOMOE=1` | Explicit opt-in `MonoMoE` Weight-Major `SwapAB` MoE (`M=1..8`) | Explicit opt-in (`_EXACT=1` for FP32) |
| `STRATA_Q4_GDN_FUSE_IN=1` | Explicit opt-in fused `[12352, 2048]` GDN input GEMM | Explicit opt-in (`sm_80+`) |
| `STRATA_Q4_SUBLAYER_MEGA=1` | Mirage-style 2-sublayer Hopper/Blackwell PDL megakernels | Exact (FP32 state) & Fast (`sm_89/90/100/120`) |
| `STRATA_QSA_ELASTIC_IX=1` | Elastic `ix_pooled` QSA pool (`131 MB -> 2 MB` initial/slot) | Lossless |
| `STRATA_QSA_PATTN_K8V4=1` | `m16n8k32` IMMA Tensor-Core `k8v4` sparse prompt attention | Lossless (`sm_80+`) |
| `STRATA_QSA_LSA_SCAN=1` | Zero-materialization 2-pass LSA indexer (`0 B` score matrix) + `1.125 * 2^e` decode graph buckets | Lossless (`sm_80+`) |
| `STRATA_QSA_VERIFY_SHARE=1` | QSA speculative verify anchor sharing (`(K+1)*B -> K+B`) | Fast mode only |
| `--qsa-lsa` / `STRATA_QSA_LSA_SEMANTIC=1` | Opt-in mutual-NN Ward semantic block clustering | Explicit opt-in |
| `--draft-tap block-input` | Metal `DFlash2` `16Q/2KV/128/2048` tap capture mode | Explicit opt-in (Metal) |
| `STRATA_METAL_GDN_WY=1` / `Q4S_ROT_ACT=1` | Metal WY chunked GDN prefill & pre-rotated INT8 activation MM | Metal (`STRATA_Q4_ARCH=1`) |
| `STRATA_UNIEP=1` | `UniEP` intra-rank multicast, `comm -> comp` cursor, deterministic combine, split `DFlash2` | Multi-GPU CUDA (`2+` ranks) |
| `--prefill-yield-tokens N` / `STRATA_PREFILL_YIELD_TOKENS=N` | Sub-chunk token-budgeted prefill yield for multi-slot serving | Exact (layer boundary) & Fast (sub-grid) |
| `STRATA_CACHE_BRIDGE=1` | `Strata Cache Bridge` hybrid KV + GDN + `ix_pooled` state translator (`.strata-bridge`) | Explicit opt-in + `q4_bridge_train.py` |

## 4. Numbers (3+ Alternating Runs per Card)

| Machine & GPU | Workload / Model / Context | Before (`0.2.29` OFF) | After (`EXACT`: `ARCH=1 ARCH_EXACT=1`) | After (`FAST`: `ARCH=1`) |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell** (`sm_120`, 96 GB, Linux) | `Qwen4-35B-A3B-Ultra.strata`, `4K` prompt, `128` gen, `MTP K=3`, `k8v4` (3 reps) | Prefill `0.42–0.43 s` (`9.6K tok/s`), spec **`284.1–284.6 tok/s`**, trunk+pack `4.21 GiB`, mixers `1049 MiB`, MTP `203.4 MiB` (`1/1` id) | Prefill `0.44–0.45 s`, spec **`315.7–317.3 tok/s` (`+11.3%`)**, trunk **`2.85 GiB` (`-1.36 GiB`)**, mixers **`616 MiB` (`-433 MiB`)**, MTP **`101.8 MiB`** (`1/1` id) | Prefill **`0.39–0.40 s` (`10.5K tok/s`, `+9%`)**, spec **`303.9–305.2 tok/s` (`+7.2%`)**, **`-1.95 GiB` total VRAM saved** (`1/1` id, **100% token match to OFF**) |
| **RTX PRO 6000 Blackwell** (`sm_120`, 96 GB, Linux) | `Qwen4-35B-A3B-Compact.strata`, `4K` prompt, `128` gen, `MTP K=3`, `k8v4` (3 reps) | Prefill `0.41 s` (`10.0K tok/s`), spec **`292.1–298.7 tok/s`**, trunk+pack `4.03 GiB`, mixers `1049 MiB` (`1/1` id) | Prefill `0.42 s`, spec **`307.6–315.8 tok/s` (`+5.5%`)**, trunk **`2.65 GiB` (`-1.38 GiB`)**, mixers **`616 MiB`** (`1/1` id, **100% token match to OFF**) | Prefill **`0.37 s` (`11.1K tok/s`, `+10.8%`)**, spec **`315.7–320.2 tok/s` (`+7.8%`)**, trunk **`2.60 GiB` (`-1.43 GiB`)** (`1/1` id) |
| **RTX PRO 6000 Blackwell** (`--vram-cap-mib 16384`, 16 GB cap) | `Qwen4-35B-A3B-Balanced.strata` (`59%` VRAM / `41%` DDR5 offload), `MTP`, `64` gen (3 reps) | Plain **`101.4–101.5 tok/s`**, spec `K=3` **`181.0–181.3 tok/s`**, `128` swaps (`1/1` id) | Plain **`136.3–147.6 tok/s` (`+45%`)**, spec `K=6` **`333.5–397.8 tok/s` (`+119%`, `2.20x`)**, `16` swaps (`1/1` id, **100% token match to OFF**) | Plain **`144.6–147.6 tok/s` (`+45%`)**, spec `K=6` **`326.0–363.9 tok/s` (`+101%`, `2.01x`)**, `16` swaps (`1/1` id, **100% token match to OFF**) |
| **RTX PRO 6000 Blackwell** (`sm_120`, main `strata` engine) | `Qwen4-35B-A3B-UD-Q4_K_XL.gguf`, `64K` long-context QSA + LSA + `k8v4` | Prefill `5,342 tok/s`, decode **`35.4 tok/s`**, `ix_pooled` `131 MB`/slot, `1.07 GB` score scratch @ `1M` | Prefill **`5,658 tok/s` (`+5.9%`)**, decode **`153.7 tok/s` (`4.34x`)**, `ix_pooled` **`2 MB` idle**, **`0 B` score scratch** (100% greedy match) | Decode **`154.0 tok/s` (`4.35x`)** + `QSA_VERIFY_SHARE` (`(K+1)*B -> K+B`) |
| **RTX PRO 6000 Blackwell** (`sm_120`, `strata-serve` 4 slots) | `UD-Q4_K_XL`, `3` concurrent writers (`4K` each) + `1` `45K`-ctx active reader (`--prefill-yield-tokens 256`) | Decode ITL **p50 `8.71 ms`, p99 `559.78 ms`, max `578.66 ms`**, prefill `9.82 s` | Layer-boundary yield: ITL **p50 `8.72 ms`, p99 `20.99 ms` (`-96.3%`)**, prefill `8.13 s` (`0.0` logit diff) | Sub-grid yield: ITL **p50 `4.29 ms`, p99 `4.34 ms` (`-99.2%`), max `17.36 ms`**, prefill `7.27 s` (`226.4 tok/s`) |
| **Radeon AI PRO R9700** (`p620`, `gfx1201` RDNA4, 32 GB, ROCm HIP) | `Qwen4-35B-A3B-Compact.strata`, `2K` prompt, `64` gen, `MTP K=2` (3 reps) | Prefill `0.67–0.68 s`, plain `81.7–82.5 tok/s`, spec **`146.4–146.6 tok/s`**, trunk+pack `4.03 GiB`, mixers `583.8 MiB` (`1/1` id) | Prefill **`0.65 s` (`3,151 tok/s`)**, plain **`82.1 tok/s`**, spec **`153.6–154.0 tok/s` (`+5.0%`)**, trunk **`2.65 GiB` (`-1.38 GiB`)**, mixers **`359.0 MiB` (`-224.8 MiB`)**, MTP **`101.8 MiB`** (`1/1` id) | Matches Exact on HIP (`bf16_gates` kept opt-in on wave32 HIP) |
| **Radeon AI PRO R9700** (`p620`, `gfx1201` RDNA4, 32 GB, ROCm HIP) | `Qwen4-35B-A3B-Ultra.strata` (`23.27 GiB` experts, `100%` in 32 GB VRAM), `2K` prompt, `64` gen, `MTP K=2` | Prefill `0.69 s`, plain `76.84 tok/s`, spec **`139.30 tok/s`**, trunk+pack `4.21 GiB`, mixers `583.8 MiB` (`1/1` id) | Prefill **`0.66 s`**, plain **`81.93 tok/s` (`+6.6%`)**, spec **`146.74 tok/s` (`+5.3%`)**, trunk **`2.85 GiB` (`-1.36 GiB`)**, mixers **`359.0 MiB`** (`1/1` id, **100% token match to OFF**) | Matches Exact on HIP |
| **2x NVIDIA RTX A4000** (`z440`, `sm_86` Ampere, `2x 16 GB`) | `test_uniep_multicast_gpu` (`T=4096, H=2048, Top-10, EP2`) + `test_q4_cache_bridge` | Naive P2P dispatch **`35.92 MiB` in `3.884 ms`** | `UniEP` deduplicated multicast **`8.99 MiB` (`-74.99%`) in `1.081 ms` (`3.59x`)**, `0.0` determinism diff across `100` runs; `13/13` Cache Bridge tests PASS | Same (`0.0` determinism diff) |
| **RTX 5070** (`AI-Server`, `sm_120`, 12 GB, Windows 11 MSVC 19.44 + CUDA 13.0) | `q4lite` CTest (`6/6`) + `test_q4_cache_bridge` (`40` layers: `10` QSA @ `1024` tok + `30` GDN `[128,128]` states) + `pytest` (`15/15`) | N/A (new capability + full regression gate) | **`6/6` CTest PASS** (`3.00 s`), **`15/15` pytest PASS**, `40`-layer hybrid KV + $O(1)$ GDN state translation in **`2.70 ms`** (cosine `0.99998`) | Same |
| **Apple M5 Max** (`m1002`, 128 GB, Metal `q4_lite`) | `Compact.gguf` (`2,047` prompt + `16` decode) + `gdn_chunk_bench --T 2048 --check` + `85/85` Metal build & host tests | Prefill `1,632.2 tok/s` (`TTFT 1,747.5 ms`), decode `104.0 tok/s` | `85/85` targets built, `moe_tile_grid_test` & `arena_budget_test` PASS, `gdn_chunk_bench` `o rel <= 4.55e-7`, `state rel <= 3.80e-7` PASS | Prefill **`1,639.1 tok/s` (`TTFT 1,694.2 ms`, `-53.3 ms`)**, decode **`104.35 tok/s`**, **100% bit-identical greedy tokens** |

Commands used:
```bash
# Resident & 16 GB forced-offload 3-rep benchmarks (RTX PRO 6000 & R9700):
env -u STRATA_Q4_ARCH ./strata-q4-lite --model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --mtp Qwen4-35B-A3B-MTP.strata --spec 3 --ids-file p4096.csv --max-tokens 4096 --max-ctx 8192 --kv k8v4 --gen 128
STRATA_Q4_ARCH=1 STRATA_Q4_ARCH_EXACT=1 ./strata-q4-lite --model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --mtp Qwen4-35B-A3B-MTP.strata --spec 3 --ids-file p4096.csv --max-tokens 4096 --max-ctx 8192 --kv k8v4 --gen 128
STRATA_Q4_ARCH=1 ./strata-q4-lite --model Qwen4-35B-A3B-Balanced.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --mtp Qwen4-35B-A3B-MTP.strata --vram-cap-mib 16384 --ple-io direct --spec 3 --ids "..." --gen 64

# Main engine unit, multi-GPU, yield, GDN oracle & Cache Bridge suites:
ctest --output-on-failure
./gdn_harness --stress
./test_uniep_multicast_gpu && ./test_uniep_multicast_determinism && ./prefill_yield_test && ./test_q4_cache_bridge
pytest terminal/tools/test_q4_bridge_train.py
```

## 5. Shared Changes
- `engine/CMakeLists.txt`, `engine/cmake/{comm,bridge}.cmake`: Register `strata_comm`, `strata_bridge`, `sm_80/89/90/100/120` CUDA arch list, and Phase 1–4 CTest targets.
- `engine/src/core/nv_defaults.cpp`: Per-SM architecture capability defaults (unchanged when `STRATA_Q4_ARCH` is off).
- `engine/src/kernels/cuda/qsa*.cu`: `k8v4` IMMA prompt attention, zero-materialization LSA scan, bucketed decode graphs, verify anchor sharing, and opt-in `--qsa-lsa` Ward clustering (all gated off by default).
- `engine/src/program/{generate.cpp,verify.cpp}`, `engine/src/comm/peer_experts.cpp`: `--prefill-yield-tokens`, `UniEP` multicast/combine, and split `DFlash2` hooks (inactive unless enabled).
- `engine/src/ngram/ple_reader.cpp`, `engine/src/kernels/ngram.cpp`: Compact 90-B raw `IQ4_NL` PLE async batch gather for `SpecMoEOff++` (stock `gather_batch` untouched).
- `engine/metal/*`: Geometry-neutral `GEO_*` constants (`python engine/metal/tools/geo_pins.py 3f72fa2826 HEAD` -> `0 -> 0` specific, `0 -> 0` ambiguous).

## 6. Not Tested / Risks
- **Not tried on live hardware:** Intel Arc SYCL runtime (no SYCL changes made; SYCL files untouched), AMD Strix Halo `gfx1151` & RDNA3 `gfx1100` live runtime (verified on RDNA4 `gfx1201` R9700; Strix Halo wire-direct guard preserved in `q4_model.cu`), NVIDIA `sm_89` Ada / `sm_90` Hopper / `sm_100` B200 live runtime (tested on `sm_86` Ampere & `sm_120` Blackwell; Hopper/Blackwell `griddepcontrol` PTX compiled & gated on `__CUDA_ARCH__ >= 900`), and multi-rank `--batch-groups > 1` `PipedRound` live model serving (`UniEP` multicast/combine verified on `2x RTX A4000` via `test_uniep_multicast_gpu` + `100`-run determinism test).
- **Changed defaults:** **None.** Every optimization is gated behind `STRATA_Q4_ARCH=1` or its individual `STRATA_*` / CLI opt-in flag.
- **App / TUI:** No Desktop GUI or TUI screen text changes (`terminal/tools/q4_bridge_train.py` is a standalone Python CLI calibration utility).
