# Hakua / Strata 0.12.6

## Windows x64 · manual installation only (unsigned)

**Hakua 0.12.7 is unpublished.** Do not install it now. The linked Hakua guide covers older versions. Do not use their installers, the upstream Strata updater or an automatic update feed for this candidate.

If a manual release is published:

1. Use only the Hakua 0.12.7 Windows x64 installer. In PowerShell, replace the example filename in `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'`. Compare the full SHA-256 with the value published by Hakua for that file. Stop if the value is missing or differs.
2. A matching hash does not identify the publisher. The installer has no Authenticode signature. If Microsoft Defender SmartScreen warns you, stop and verify the source. Do not bypass the warning.
3. Finish active requests, quit Strata from the tray and stop bundled servers. Back up settings and chat history outside the install folder before updating manually.

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ) Portable CUDA 13.5 All-Engines & Hardware Bridge](docs/assets/strata_hakua_v0_12_6_banner.jpg)

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Anti-Divergence Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**Hakua 0.12.6** delivers a **portable, memory-safe hardened CUDA 13.5 + C++20 all-engines rebuild & Official-Layout All-in-One package** (`Strata-Hakua-AllInOne-v0.12.6-windows-x64-cuda135.zip`) spanning **8 GPU architectures (`sm_75..sm_120` + `compute_120` PTX forward compatibility)** and **runtime CPU ISA dispatch (AVX-512 ⇔ AVX2 ⇔ Scalar x86-64)**, **native bit-exact `Q8_0` Engram streaming (`fmt=4`)** verified live on **2 GPUs (`DeepSeek-V4.1-Flash-1214` 332.28 GiB, `20.38 ms/tok` Engram wait off SATA, zero NaN, zero OOM)**, the standalone PC-wide hardware conversion SDK **[`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge)** (`AVX-512 ⇔ AVX2` + `Pseudo-PCIe 4.0` wire compression up to `3.34×` + N-GPU ring fabric), **Qwen4 paper implementations** (`mHC` 4-stream residual + `Light-Cone v2.3` + **Lean 4.37.0 15/15 formally verified theorems** + SciPy statistical verification + **1M NIAH / 5-Tier Pagoda / Pelican-on-a-Bicycle SVG** benchmark suite), and latest upstream **`zapabob/RustXNG` (`c5df6e6a6`)** integration metadata.

## What changed in 0.12.6

- **Portable All-Engines CUDA 13.5.37 + C++20 + AVX-512 + Memory-Safe Hardening (`engine/CMakeLists.txt`, `engine/dsv41/CMakeLists.txt`).**
  - Rebuilt **all Strata engines** (`strata.exe`, `strata-dsv41.exe`, `strata-q36.exe`, `strata-q36ref.exe`, `strata-inkling.exe`, `strata-hy4.exe`, plus all bench/utility binaries) with **8-architecture SASS + PTX (`75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual`)**, **MSVC binary hardening** (`/GS /guard:cf /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /GUARD:CF /CETCOMPAT`), and **machine-code optimizations** (`--extra-device-vectorization`, `-Xptxas=-O3`, `/O2 /Ob3 /Oi /Ot /Gw /Gy /OPT:REF /OPT:ICF`).
  - Separated `/arch:AVX512` into an isolated translation unit (`engine/dsv41/src/ds4_gguf_cpu_avx512.cpp`, 2×-unrolled dual-ZMM accumulators + L1 prefetch + bounds-checked chunked buffers) with runtime `CPUID` + `OSXSAVE` + `XCR0[7:5,2:1]` dispatch (`AVX-512 → AVX2 → Scalar`), eliminating `SIGILL` on non-AVX-512 hosts.
  - Added CUDA 13.5 capability wiring (`cudaMemPool_t`, CC >= 8.0 + MIG/MPS-safe `cudaLimitPersistingL2CacheSize`, Green Context API detection, cuBLASLt-MXFP8, `tensor_core_tier_name()`, and `PseudoPCIe4WireCodec` BF16 2.0× / Q8 3.76×) in `engine/include/strata/comm/win_pseudo_p2p_si.hpp` and `engine/dsv41/src/ds4_model.cu`.
- **Native bit-exact `Q8_0` Engram streaming (`fmt=4`) & Live 2-GPU `DeepSeek-V4.1-Flash-1214` (332.28 GiB, 1M FP4 KV) Benchmark (`docs/benchmarks/dsv41_1214_bench_report.json`).**
  - Implemented native `Q8_0` Engram reading (`fmt=4`, `hd/16` scale stride, Direct & Buffered I/O) in `ds4_engram_io.hpp`, `ds4_kernels.cu`, and `ds4_model.cu`, and updated CLI branding to `strata-dsv41 --pack <model>/hakua-ds4` / `hakua ds4 serve:`.
  - Verified live on **RTX 5060 Ti 16GB (`sm_120`) + RTX 3080 10GB (`sm_86`)** with **9/9 SHA-256-verified shards (`332.28 GiB`, `194.56 GiB` `Q8_0` Engram on SATA)** and **1M native FP4 KV resident (`context=1048576, kv=fp4, kv_resident=1048576`)**:
    - **Load time**: **`169.95 s`** · **Zero NaN, Zero OOM, `0 failed reads`** · **`Q8_0` Engram wait only `20.38 ms/tok`** off SATA.
    - **SciPy Repeated-Trial Stats (`N=5/5`)**: Decode mean **`0.3769 tok/s`**, median **`0.3870 tok/s`**, peak **`0.443 tok/s`**, 95% t-CI **`[0.3130, 0.4409]`**, Shapiro-Wilk **`p = 0.9031`** (normal), CV **`13.67%`** (CPU expert lane `79.2% → 69.1%` as LFU-LRU warmed).
    - **Pagoda Context Scaling**: `4,583` tok prefill **`10.31 tok/s`** (`2.6%` CPU lane, decode `0.278 tok/s`) → `18,243` tok prefill **`15.30 tok/s`** (`0.6%` CPU lane, flat decode **`0.281 tok/s`**, zero O(N²) slowdown).
- **Datacenter-to-Vera-Rubin (`sm_107`) CUDA 13.5 Execution Fabric (`engine/include/strata/comm/hakua_datacenter_rubin.hpp`).**
  - Added `103-real` (Blackwell Ultra) and `107-real;107-virtual` (**Vera Rubin `sm_107` SASS + PTX** GA in CUDA 13.5.37) to `engine/dsv41/CMakeLists.txt`, plus `HakuaDatacenterScheduler` (CUDA 13.5 Green Contexts Decode/Prefill SM partition planner) and NVLink 6 / NVLink-C2C / Direct-P2P / Pseudo-P2P auto-fabric selection (`hakua_datacenter_rubin_test.cu` compiled with `sm_107` SASS+PTX: **`HAKUA_DATACENTER_RUBIN_SM107_TEST: ALL PASS`**).
- **Standalone PC-Wide Hardware Conversion Kernel SDK ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge)).**
  - Synced hardened `hakua_simd_bridge.hpp` and `hakua_pcie34_kernel.cuh` into `engine/include/strata/compat/` (`/W4 /sdl /GS /guard:cf /CETCOMPAT`, 0 warnings, `std::unique_ptr` RAII zero-leak, adversarial null/overflow/unaligned/NaN tests PASS, 2-GPU Ring `max_abs_err=0.0020 PASS`, BF16 `3.02 GB/s` 1.87× / Q8_0 `5.39 GB/s` 3.34× effective PCIe bandwidth).
- **Qwen4 Paper Implementations, Lean 4.37.0 Formal Proofs & 1M / Pagoda / Pelican Benchmark Suite.**
  - Verified all **15/15 formal theorems** (`HeteroRoofline.lean` 10 + `StatsBounds.lean` 5, 0 `sorry`) under **Lean 4.37.0** (`RC=0`), preserved native `dsv41` mHC 4-stream guard + Light-Cone v2.3 (`ds4_hp_lightcone_mhc.cuh`), and added `tools/hakua/hakua_1m_pagoda_bench.py` (1M 5-depth NIAH + 5-Tier Pagoda + Pelican-on-a-Bicycle SVG + SciPy repeated-trial stats) and `tools/hakua/cuda135_portable_probe.py`.
- **Official-Layout All-in-One Package & `RustXNG` (`c5df6e6a6`).**
  - Ships `Strata-Hakua-AllInOne-v0.12.6-windows-x64-cuda135.zip` matching the official `Programs\Strata` directory layout (`strata-desktop.exe`, `host/`, `control/`, `harness/rustxng/`, all newly built hardened CUDA 13.5 `components/` engines + CUDA 13.5 DLLs, `hakua-hw-bridge` headers, `docs/papers/`, `BUILD.json`), alongside dedicated `Strata-All-Engines-v0.12.6` and `Strata-DSV41-ZeroGGML-Q8Engram-v0.12.6` archives with `SHA256SUMS`.
  - *(Build note: Rust `cargo`/`rustc` was not installed on the build host, so `strata-desktop.exe` and `rustxng.exe` are bundled from the verified prebuilt installs alongside the latest `zapabob/RustXNG` `c5df6e6a6` source reference.)*

## What changed in 0.12.5

- **All-engines release bundle (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`).**
  - Bundles every Strata engine together alongside dedicated packages: `strata-dsv41.exe` (zero-ggml CUDA 13.5), `strata.exe` (Qwen4 / Q4-Lite), `strata-dense` + `strata-q38.exe` (Dense), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe`, `strata-q36.exe`, plus `Strata-Host-UI` and `Strata-SafeConstellations`.
- **`strata-dsv41.exe` physical-level performance optimizations (`27bdea234`).**
  - **L2 Persisting Cache & High-Priority Decode Streams (`ds4_model.cu`)**: reserves up to 50% of `persistingL2CacheMaxSize` (up to 16 MiB on RTX 5060 Ti `sm_120a` 32 MiB L2) and creates highest-priority non-blocking CUDA streams to reduce WDDM scheduling jitter.
  - **Roofline Bandwidth-Weighted 2-GPU Split (`win_pseudo_p2p_si.hpp`, `--p2p-si-info`)**: probes live VRAM bandwidth & L2 cache size and computes `plan_roofline_layer_split(40)` (verified live: **GPU 0 RTX 5060 Ti 448 GB/s 19 layers + GPU 1 RTX 3080 760 GB/s 21 layers = 40 layers**).
  - **First-Load-Only Knapsack Expert Cache & Direct Engram I/O (`ds4_main.cpp`)**: auto-profiles and saves `hakua_knapsack_profile.bin` on first load, then loads read-only on subsequent runs (`STRATA_KNAPSACK_REFRESH=1` to recompute), paired with `DS4_EG_DIRECT=1`, `DS4_ENGRAM_CACHE_MB=1024`, `DS4_ENGRAM_THREADS=6`, and Win32 `ABOVE_NORMAL_PRIORITY_CLASS`.
- **Hidden shortcut-gated local Camera & Mic multimodal drawer (`371b96a28`, `HakuaAvDrawer.tsx`).**
  - Unlocked via **`Ctrl+Shift+M`** (or `?hakua_av=1`), invisible in default UI, with explicit Start/Stop controls, OS permission & hardware LED, live `LIVE CAM` / `LIVE MIC` badges, `Capture -> Chat` Vision PNG attachment (`strata:drop-files`), real-time mic RMS meter, `Voice -> Draft` dictation, and local audio clip recording.
- **Verification.**
  - Live `strata-dsv41.exe --version` & `--p2p-si-info` PASS on RTX 5060 Ti + RTX 3080 (`CUDA 13.5.37`, zero ggml), `ruff check` PASS, `pnpm run typecheck` (0 errors), `pnpm run build` (608 modules) PASS, `tools/test_hakua_assets.py` (11/11 OK).

## What changed in 0.12.4

- **Zero-ggml original CPU engine + CUDA 13.5 `strata-dsv41.exe` (`6692d925c`).**
  - Added `engine/dsv41/CMakeLists.txt` and `STRATA_BUILD_DSV41` targeting `sm_86;120a` (RTX 3080 + RTX 5060 Ti Blackwell FP4/FP8 enabled) on **CUDA 13.5 (`V13.5.37`)**.
  - Completely removed `ggml-base` and `ggml-cpu` dependencies (`Strata: no ggml in this build (own CPU pool)`), linking directly to Strata's original `strata_quant` (AVX2/FMA/F16C) and `strata_kernels_cpu` (`iq_avx2` / `iq_avx512` / `tq_avx2`).
- **Windows Pseudo-P2P / Pseudo-SI (SLI) unified multi-GPU fabric (`ds4_main.cpp`).**
  - Wired `engine/include/strata/comm/win_pseudo_p2p_si.hpp` (`STRATA_ENABLE_CUDA_PSEUDO_P2P=1`) with `apply_win32_pci_bus_order()`, `discover_cuda_devices()`, `PseudoSIFabric`, and `--p2p-si-info`.
  - Automatically unifies all visible heterogeneous GPUs into a single SLI-style logical fabric when `--gpus` is omitted (verified live: **GPU 0 RTX 5060 Ti 16GB `sm_120` 24 layers + GPU 1 RTX 3080 10GB `sm_86` 16 layers = 40 layers, 21.29 GiB usable VRAM**, `SingleShotPinned` `<= 64 KiB` + `PipelinedHostRing` `16 MiB`).
- **Hakua evolutionary optimizations for heterogeneous consumer rigs (`ds4_pcie.cuh`, `ds4_main.cpp`).**
  - `ds4_pcie.cuh`: `sm_86`/`sm_120a` streaming copy (`__ldcg` pinned-host read + `__stcs` VRAM staging write) to eliminate L1 cache pollution during expert streaming, plus adaptive exponential backoff polling (`64ns → 128ns → 256ns → 500ns`).
  - `ds4_main.cpp`: enables `STRATA_HP_RESIDUAL=1`, `STRATA_HP_LIGHTCONE=1`, `STRATA_PSEUDO_P2P=1`, `STRATA_PSEUDO_SI=1`, WDDM `1536 MiB` reserve, physical-core CPU expert threads (`6` on 6C/12T Ryzen 5 4500), `lfulru` expert cache, and `--mmap-experts on` on `<= 64 GiB` DDR4 hosts by default (all overridable via CLI or `STRATA_HAKUA_EVOLVE=0`).
- **Verification.**
  - Live `strata-dsv41.exe --version` & `--p2p-si-info` PASS on RTX 5060 Ti + RTX 3080 (`CUDA 13.5.37`, zero ggml), `ruff check` PASS, `pnpm run typecheck` (0 errors), `pnpm run build` PASS, `tools/test_hakua_assets.py` (11/11 OK).

## What changed in 0.12.3

- **DeepSeek-V4.1-Flash (`dsv41` / GSQ-RCO `IQ2_XXS`) mHC & Light-Cone v2.3 port (`b66a8acd1`).**
  - Added `engine/dsv41/include/strata/dsv41/ds4_hp_lightcone_mhc.cuh` and wired `hc_post_kernel` (prefill), `hc_post_inplace_kernel` (decode 4-stream mHC), and `index_score_kernel` (sparse indexer) in `engine/dsv41/src/ds4_kernels.cu` alongside existing native GSQ-RCO `kIQ2_XXS` CUDA kernels (`ds4_iq.cu`).
  - Verified live on CUDA (`sm_86` + `sm_120a`) with `engine/tests/kernels/ds4_hp_lightcone_mhc_test.cu` (`ALL PASS`, zero warnings in new code).
  - Verified DeepSeek-V4.1-Flash-1214 `GSQ-RCO-IQ2_XXS` GGUF header compatibility with `dsv41` (`deepseek41`, 40 layers, 384 experts, `IQ2_XXS`) and added streaming Engram (n-gram) / MTP splitter (`dsv41_split_gguf.py`).
- **Component upgrades & runtime wiring.**
  - **Hakua-memory**: `0.4.0 → 0.5.1` (`zapabob/hakua-memory v0.5.1`, SHA256 verified).
  - **speech.cpp**: `0.17.0 → 0.18.1` (`nyosegawa/speech.cpp v0.18.1`, dynamic ggml x64 CPU + Vulkan backends; updated `SPEECH_SHA256` in `app/host/server/speech.mjs`).
  - **RustXNG**: verified live startup on `v0.40.1` (`http://127.0.0.1:29483/`).
- **Formally verified heterogeneous Roofline + SciPy statistics.**
  - Proved 10 physical lower-bound theorems in `HeteroRoofline.lean` (including `asymmetric_memory_channel_lower_bound` for DDR4-2400 Flex Mode and `speculative_window_with_reset_lower_bound`) + 5 empirical statistical theorems in `StatsBounds.lean` under **Lean 4.36.0** (0 errors, 0 warnings, 0 `sorry`), paired with SciPy `1.17.1` verification (`roofline_stats_verify.py`).
- **Verification.**
  - `ruff check` (`All checks passed!`), `py -3 -m unittest tools/test_hakua_assets.py` (11/11 OK), `pnpm run typecheck` (0 errors), `pnpm run build` (607 modules), Playwright E2E (`E2E_PASS`), and live CUDA `ds4_hp_lightcone_mhc_test` (`ALL PASS`).

## What changed in 0.12.2

- **End-to-end Strata-SafeConstellations wiring (`9d5ff8dec`).**
  - Installed `strata_sc.py` + `safe_constellations/` into Strata Control (`control/tools/safe_constellations/`) and added `app/host/server/safe-constellations.mjs` with `GET /api/native/safe-constellations`, `POST /api/native/safe-constellations/run` (dry-run & `.gguf` generation), and `POST /api/native/safe-constellations/apply` (`--control-vector-scaled <path>:<scale> --cvec-mode add` attach/clear on Qwen4 configs).
  - Added `app/host/src/components/SafeConstellationsCard.tsx` to `NativeModels.tsx` for one-click dry-run evaluation, GGUF generation, scale configuration, and per-model control-vector attachment/clearing.
- **Upstream Expert mode alignment (`9d5ff8dec`, `f664a5018`).**
  - Integrated upstream `load-decision.ts` (`loadsAsIs`) into `NativeModels.tsx` alongside upstream Expert mode (`NativePresets`, `NativeTune`, `NativeSettings`) while preserving 100% of Hakua custom features (`ServedModels`, `SafeConstellationsCard`, `q38-dense`, `Spin8 K8V4`, `qwen4exp_q4_lite`).
  - Fixed `ReferenceError: dataDir is not defined` by switching `/api/native/safe-constellations*` and `/api/native/loop-adapter*` to `store.DATA_DIR`.
- **Live 2-GPU measured performance at 131K context (`RTX 5060 Ti 16GB` + `RTX 3080 10GB`, Qwen4-35B-A3B `Q4_K_M`, `--max-context 131072 --layer-split auto --ple-io direct`, `STRATA_HP_LIGHTCONE=1`, `STRATA_PHOTON_KV=1`, `STRATA_HP_RESIDUAL=1`, `STRATA_GDN_STRICT_FP32=1`).**
  - **Prefill: `~3,200 tok/s`** · **Decode: `~150 tok/s`** (measured at 131K context live in Strata Desktop with zero NaN).
- **Verification.**
  - `ruff check` (`All checks passed!`), `pnpm run typecheck` (0 errors), `pnpm run build` (607 modules), Playwright E2E (`E2E_PASS`), `tools/test_hakua_assets.py` (11/11 OK), and live HTTP 200 verification on `/api/native/safe-constellations` and `/api/native/loop-adapter`.

## What changed in 0.12.1a

- **Selective upstream `0.2.31` alignment for model picker & native catalog only (`942ad06b4`).**
  - Updated `app/host/src/components/ChatModelPicker.tsx`, `app/host/src/lib/model-picker.ts`, `app/host/src/lib/native-catalog.ts`, and `terminal/data/qwen4-sources.json` to upstream `0.2.31` (SC117 abliterated GSQ-RCO, Unsloth UD-Q4_K_M, ModelScope + Hugging Face download sources).
  - Zero edits to Hakua CUDA kernels, Light-Cone/QSA/HC/GDN guards, Pseudo-P2P/SI, `sm_86` compat, `Sidebar.tsx`, `store.ts`, `native-control.mjs`, or `terminal/serve/server.py`.
- **Full Hakua kernel & UI restoration (`0.12.1`, `747a88b9a`).**
  - Restored every Hakua custom kernel and UI module with verified parity (`ENGINE_DIFF_VS_V01123=[]`, `LIGHTCONE_DIFF=[]`, `hp_divergence_guard_test: ALL PASS`, `win_pseudo_p2p_si_test` 4/4 PASS, `sm86_blackwell_compat_test` 4/4 PASS).
- **Verified 2-GPU Huihui Qwen4-35B-A3B Abliterated JP (`UD-IQ4_NL`) + BF16 n-gram PLE serving.**
  - Confirmed live 2-GPU serving (`RTX 5060 Ti 16GB` layers `0–25` + `RTX 3080 10GB` layers `26–39`, Dantzig fractional-knapsack `mgpu::placement`, `9,603` resident experts / 94% VRAM, `160,003,584`-row BF16 n-gram PLE via `--ple-io direct`, `131,072` context, finite Japanese generation with zero NaN).
- **Model name & API model ID alignment (`app/host/server/native-control.mjs`, `app/host/src/components/ServedModels.tsx`).**
  - Registers the resolved display label as an API alias alongside `apiModelId` so OpenAI/Anthropic clients can address loaded models by either display name or slug, and displays the exact `API: <id>` alongside the RAM/VRAM release toggle.
- **Verification.**
  - `ruff check` (`All checks passed!`), `pnpm run typecheck` (0 errors), `pnpm run build` (605 modules), Playwright E2E (`E2E_PASS`), `verify_hakua_assets.py` (PASS), and `tools/test_hakua_assets.py` (11/11 PASS).

## What changed in 0.12.0

- **Full upstream `0.2.31` / Control `0.1.80` sync (merged via deterministic Python resolver).**
  - Absorbs parallel ranged downloader for Engine and Control packages, SC117 abliterated GSQ-RCO and Unsloth UD-Q4_K_M pickable Qwen4 builds, ModelScope + Hugging Face multi-host downloads, and all upstream bug/security fixes for MTP drafting, Qwen4 picture budgets, and local GGUF re-preparation.
- **All Hakua custom features preserved and adapted to upstream APIs.**
  - Windows-native C++20/CUDA 13.5 Pseudo-P2P/SI, Ampere `sm_86` NVFP4/Blackwell compat, `>=24 GiB` mixed-arch `STRATA_VERIFY_DEVICE_HITS=1`, HC/Light-Cone/GDN anti-divergence guards, `BtwReplies`, `ServedModels`, `WebSearch`, `ImageSelection`, `RefusalProjection`, local serve-model routing & `display_name` label fixes, and `0.x` desktop shell hot-patch compatibility (`build-identity.ts`).
- **Verification.**
  - `ruff check` (`All checks passed!`), `pnpm run typecheck` (0 errors), `pnpm run build`, Playwright E2E (`E2E_PASS`), `verify_hakua_assets.py` (PASS), and `tools/test_hakua_assets.py` (11/11 PASS).

## What changed in 0.11.23

- **Local serve-model routing fix (`app/host/src/lib/store.ts`, `app/host/server/native-control.mjs`).**
  - Automatically clears stale external API selections (`selectRemoteModel(null)`) when a local native serve model becomes `ready`, preventing chat turns from misrouting to unreachable external API ports (`502 ECONNREFUSED`).
  - Prevents `pollProviders()` from registering duplicate `external: true` pseudo-instances when a live native serve instance already owns the same port or model ID.
- **Model name & display-label alignment (`app/host/server/native-control.mjs`).**
  - Prioritizes `entry.display_name` when constructing loaded instance labels so the model picker and active chat header match consistently instead of collapsing to generic `shape_title` strings.
- **Playwright E2E regression & verification (`app/host/tests/e2e-serve-model-routing.mjs`).**
  - Verifies clean host startup, `/api/native` non-duplication invariant, root/models UI render, zero `pageerror`, and zero `502`/`ECONNREFUSED`/`probe_transport_failed` errors (`E2E_PASS`).
  - Verified Qwen4-35B-A3B BF16 n-gram PLE (`40,960,917,696` bytes, SHA256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`) auto-selection and companion [win-dual-gpu-orchestrator v0.2.0](https://github.com/zapabob/win-dual-gpu-orchestrator/releases/tag/v0.2.0) (C++20/CUDA 13.5 Pseudo-P2P/SI + DirectX VRR + game/VR/Blender auto-switching).

## What changed in 0.11.22

- **1. HC 4-stream residual soft-clamp + non-finite guard (`engine/include/strata/kernels/hp_control.hpp`, `engine/src/kernels/cuda/kv_stream.cu`, `engine/src/q4lite/q4_engine.cu`).**
  - Extends the doubly-stochastic 4-stream Hyper-Connections residual mix (`STRATA_HP_RESIDUAL=1`) with non-finite sanitization (`NaN -> 0`, `±Inf -> ±60000`), a C¹ smooth soft-clamp (`|x| > 32768 -> < 60000`, strictly below FP16 max `65504`), and a 4-lane L2 norm cap (`<= 120000`) before values reach Light-Cone / Attention.
  - Remains **100% bit-identical** to `hp_mix_four` for normal finite activations (`|x| <= 32768`), and adds `STRATA_HP_RESIDUAL_MIX_NUM` (1..256, default `1`) to tune cross-lane synchronization when mitigating 4-stream drift / pidginization.
- **2. Light-Cone v2.3 consecutive fail-open detection & auto-reset (`engine/include/strata/kernels/hp_lightcone_qsa_decode_v23.hpp`, `engine/src/kernels/cuda/hp_lightcone_bridge.cu`).**
  - Tracks per-step `INFINITY` / non-finite fail-open L1 groups (`d_failopen_cnt`), consecutive full fail-open streak (`d_failopen_streak`), and cumulative resets (`d_failopen_resets`) purely on-device (zero D2H sync, CUDA Graph compatible).
  - Immediately resets `d_has_prev_q = 0` on non-finite query input, and automatically resets temporal state (`d_prev_q`, `d_dq`, `d_has_prev_q`, `d_prev_valid_k`) after `kFailOpenResetThreshold = 2` consecutive full fail-open steps so the light-cone cleanly reconverges on the next finite step.
- **3. Strict FP32 GDN recurrence state protection (`engine/src/kernels/cuda/fused_gdn.cu`, `engine/src/q4lite/q4_gdn.cu`, `engine/src/q4lite/q4_batch_bw.cu`).**
  - Upgrades GDN decay computation from fast approximate `__expf` to strict IEEE 754 `expf(min(gate, 0))` with non-finite gate/state sanitization (`STRATA_GDN_STRICT_FP32=1`, default ON), eliminating long-context exponential blow-up and reducing cumulative recurrence drift across both main and Q4 Lite kernels.
- **Verification (`engine/tests/kernels/hp_divergence_guard_test.cu`).**
  - Unit + live CUDA verification passes (`hp_divergence_guard_test: ALL PASS`) for normal-range bit-exact parity, soft-clamp bounds, `NaN/±Inf` sanitization, Light-Cone immediate NaN reset, 2-step consecutive fail-open auto-reset, and post-reset reconvergence.
  - `q4_batch_bw.cu` and `q4_gdn.cu` compile cleanly on CUDA 13.5 (`sm_86` / `sm_120a`) with zero warnings.

## What changed in 0.11.21–0.11.21a

- **Windows-native C++20 Pseudo-P2P & Pseudo-SI (`engine/include/strata/comm/win_pseudo_p2p_si.hpp`).** Adds chunk-pipelined async D2H→H2D transfer over portable page-locked host staging rings (`cudaEventRecord` / `cudaStreamWaitEvent`, zero CPU spin-wait) and a unified Single-Image (`PseudoSIFabric`) VRAM/slot/layer mapper for heterogeneous Windows WDDM GPUs. Live CUDA 13.5 verification on RTX 5060 Ti 16GB (`sm_120`) → RTX 3080 10GB (`sm_86`):
  - **32 KiB layer-split activation hand-off:** `0.069 ms` (69 µs), bit-exact OK
  - **16 MiB bulk pipelined transfer:** `6.667 ms` (`2.52 GB/s`), bit-exact OK
  - **Unified usable VRAM (after WDDM display reserve):** `22,131 MiB` (21.6 GiB)
- **Windows `--gpu` PCI_BUS_ID propagation (`engine/src/program/generate.cpp`, commits `4bbdae38d` / `b851f168d`).** Propagates `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to both CRT and Win32 environment blocks so `nvcuda.dll` / `cudart` reliably selects the intended GPU order on mixed-arch Windows rigs (2.34× single-GPU decode speedup: `9.94 → 23.29 tok/s`, exact IDs).
- **Verified 2-GPU Windows-native pseudo-P2P (`--layer-split auto` + `--ple-io direct`, `STRATA_PHOTON_KV=1`, `STRATA_HP_LIGHTCONE=1`).** Using RTX 5060 Ti 16GB (layers `0–23`, `6,144/6,144` experts, 7.10 GiB) + RTX 3080 10GB (layers `24–39`, `4,096/4,096` experts, 5.12 GiB) with the 11.5 GB n-gram PLE table streamed directly from SSD (`--ple-io direct`):

| Arm (`Qwen4-35B-A3B GSQ-RCO IQ3_S`, greedy 64 tok) | Steady Decode (`tok/s`) | vs 2-GPU Base | vs Legacy `spectrial01` (`9.94 tok/s`) | Prefill (`ms`) | RAM / File Expert Reads | Draft Accepted | Exact IDs (64/64) |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: |
| **`dual_layer_base`** (`--spec 2`, no draft) | **133.44** | 1.00× (100.0%) | **13.42×** | 199.6 | 0 / 0 (100% VRAM) | 0 / 0 | Exact (`true`) |
| **`dual_layer_suffix`** (`--suffix-draft 3`) | **267.45** | **2.00× (200.4%)** | **26.91×** | 165.5 | 0 / 0 (100% VRAM) | 40 / 42 (95.2%) | Exact (`true`) |
| **`dual_layer_dflash2`** (`--draft dflash2 --spec 6`) | **167.06** | **1.25× (125.2%)** | **16.81×** | 163.1 | 0 / 0 (100% VRAM) | 38 / 98 (38.8%) | Exact (`true`) |
| **`dual_layer_mtp`** (`--draft mtp --spec 3`) | **148.42** | **1.11× (111.2%)** | **14.93×** | 348.3 | 162 / 0 (98.5% VRAM) | 33 / 43 (76.7%) | Exact (`true`) |

- **Windows WDDM VRAM reserve guidance.** On display-attached Windows GPUs, `--vram-reserve-mib 900` triggers WDDM shared-memory paging; keeping `--vram-reserve-mib 1536` (2-GPU) or `2048` (single-GPU) preserves full GPU throughput.

## Previous: Hakua / Strata 0.11.15–0.11.19

The 0.11.15 release ships the opt-in mHC shrinkage mixing (the non-expansive divergence guard), the hidden-state cosine debug instrumentation, and the final measurement campaign: the quality benches, the 3-variant paired A/B, the serving-context-dependence finding, and the depth-invariant PPL proxy.
selection now scores blocks with the same formula as the dense `qsa_index_kernel`
(`sum_h ReLU(dot_h) + bias[b]`), unit-proven to keep the biased dense top-K with zero
false negatives — and grounds it in a full measurement campaign: the fresh-prefill depth
ladder to 1M on this machine, the 27-phase GPU profile that located the real bottleneck
(the PLE row reads at 59.2%, not the QSA indexer at 0.04%), the I/O-mode and pipeline
A/B matrix (all slower than the default, none adopted), and the prefix reuse measured at
89-100x with its free-RAM gating found in the logs.

## What changed in 0.11.14

**The bias[b] alignment in the engine.** The device state borrows the WeightTable's QSA
index bias (may be null) and owns a per-L1-cluster `max_bias[c]` computed at the metadata
build. The seed's validation and block scores, the L1-center estimate, and the exact pass
all live on the biased scale now; the spatial-ball bound folds `max_bias[c]` before the tau
comparison, so every published bound — and the next step's Tier 0/1 `prev_ub` — stays
consistent. The Lean-v30 soundness structure is untouched: the upper bound grows by the
largest bias any member may add, and the exact scores compared against it carry the same
`bias[b]` the dense formula would give them. The current model carries no indexer bias
tensor, so serving passes null — the wired behaviour is unchanged, and the machinery is
unit-proven for the models that have one.

**The unit check.** `qsa_parity` gains a section that puts a synthetic +500 bias on a block
whose cluster's dot scores sit near zero and far from the seed: the aligned light-cone
covers the biased dense top-K with zero false negatives, the bias-carrying block survives
the pruning (513/2,048 kept — the pruning still happens), and the null-bias path stays the
no-op. The full `qsa_parity` run passes with 0 failures.

**The fresh-prefill depth ladder to 1M.** One fresh prefill per context setting on this
machine — the model: **Qwen4-35B-A3B-Uncensored-v2-AD Q4_K_M** (trunk40 split + PLE ~20.5B,
layer split across both GPUs, `--prefill auto` = the 32,768-token chunks):

| context | prompt tokens | prefill wall | prefill tok/s | decode tok/s |
|---|---|---|---|---|
| 131K | 123,954 | 45.3-60.4 s | 2,053-2,844 | 86-104 (drafting) |
| 262K | 256,962 | 262.4 s | 979.1 | (short-answer runs) |
| 524K | 514,208 | 358.2 s | 1,435.6 | (short-answer runs) |
| 1M | 1,007,475 | 918.5 s | 1,096.8 | (short-answer runs) |

The decode column is the drafting-assisted generation rate measured at 131K (86-104 tok/s
across the runs); the deeper rows' answers were single short strings, so their decode rates
are not comparable and are marked as such.

**The serving-context dependence (the second ladder, one 1M-context serve).** All four
depths on a single `--context 1048576` serve, one fresh prefill each, the decode via the
strict cached-prefix method and the PPL proxy from the serve's own per-token logprobs:

| depth | prompt tokens | prefill tok/s | decode tok/s | PPL proxy |
|---|---|---|---|---|
| 125K | 125,436 | 869.9 (cold) / ~1,324 (warm) | 10.9 | 1.290 |
| 262K | 256,962 | 1,352.0 | 11.5 | 1.233 |
| 524K | 514,208 | 1,287.1 | 9.2 | 1.325 |
| 1M | 1,007,475 | 1,091.6 | 20.4 | 1.234 |

The prefill rate depends on the serving context, not just the depth: the same ~125K
prompt measured 2,738-2,844 tok/s on a 128K-context serve but 869.9 cold / ~1,324 warm
on the 1M serve, and the 262K dip (979.1 on a 256K serve) did not reproduce on the 1M
serve (1,352.0). The 1M point reproduces across 1M serves at 0.4% (1,091.6 vs 1,096.8).
Ladder comparisons are valid within one serving configuration only.

The strict decode method: the 220-word essay's wall minus the max_tokens=1 cached-read
wall, the tokens from the serve's usage; the streaming chunk window was rejected (the
client buffering merges chunks, 3 of 4 cross-checks negative). These are the 1M-serve
regime numbers with the box at its RAM ceiling (1.1-3.0 GiB available, the conversation
cache off). The PPL proxy (the greedy continuation's logprobs, 96 tokens) is
depth-invariant at 1.23-1.32 — no measurable quality drift with depth. The prompt NLL
needs the engine extension and is not measured.

**The quality benches on the release build (alpha=0).** The planted-needle retrieval at
~125K tokens hit 5/5 needles and the multihop total (4,711 + 8,292 = 13,003) was exact;
the pelican-on-a-bicycle answer met the 5-point format; the pagoda answer met the
6-section structure but missed its word-count declaration (104 stated vs 129 actual —
recorded as the model's counting limit). The generation logprobs are returned when
requested (`logprobs: true`).

The curve is non-monotonic (the 262K dip) and plateaus at ~1,000-1,400 tok/s past 264K.
The record-count answers were correct at every depth. **1M is this machine's practical
ceiling**: the int8 KV pool is ~11.7 GiB at 1M, which beside the model (11.5 GB) and the
host expert arena (19.0 GB) leaves the 48 GB box nearly full.

**The 27-phase profile located the real bottleneck.** `STRATA_PREFILL_TIMING` on the 124K
prefill (the GPU timeline 94,708 ms): the PLE row reads 56,070 ms (**59.2%**), the copy
waits 15,080 ms (**15.9%**), the MoE gemm gate/up 8,359 ms (8.8%), and the QSA indexer
**39 ms (0.04%)**. The PLE direct reads measure 5-7 MB/s of random 4 KiB reads — the
mechanism, in the engine's own warning. The indexer's two-pass scorer cannot move a 0.04%
phase; recorded as such.

**The I/O-mode and pipeline A/B: the default wins.** `--ple-io mmap` measured 2,053 tok/s
(26% slower than the direct baseline — the documented 40-100x gain is not reproducible on
this storage); `--prefill-pipe 1` measured 1,940 tok/s (1.4x slower on the cold prefill);
`--ple-io ram` with the arena fallback did not start reliably in three attempts (the
locked table + the arena fallback + the startup watchdog interact). The direct mode stays.

**The prefix reuse is the measured lever.** The same prompt repeated reads back at
0.3-0.5 s (123,950 tokens reused — 89-100x), and `strata_prefix` pins a shared haystack so
questions 2+ reuse it (34x). The gate: the conversation cache turns itself off when the
free RAM falls below its floor (`conversation cache off: not enough free RAM to park
conversations` in the logs) — long-context operation needs the floor kept.

**The gr_mix divergence guard was already there.** The shipped hyper-connection mix is
`sum_c xn·sigmoid(g) / 4` — the element-wise weight sum is ≤ 1, so the mix is
non-expansive in l-infinity and cannot amplify the streams. The doubly-stochastic-matrix
divergence-guard design note is corrected accordingly: the guard is shipped; what a
learned mixing matrix adds is the information-flow improvement (the mHC research's
+3.75 points is a training-time result), not the divergence prevention.

**The mHC shrinkage mixing (opt-in, the release default unchanged).** `STRATA_HC_SHRINK`
blends the gated stream mix toward the unweighted stream mean, s' = (1-α)s + αm — the
combined per-element weight sum stays ≤ 1 for every α, so the non-expansive property is
preserved exactly; α=0 is byte-identical. A wiring bug shipped the blend only in the
`STRATA_GR_UNFUSED=1` A/B arm, so the first 3-variant run measured three α=0 configs and
was retracted; the blend now lives in the production fused kernel (`gr_upmix`,
gr_parity 0 failures). The real paired A/B on the same 200 GSM8K and 240 MMLU questions:
GSM8K 96.5% → 99.0% (α=0.25) / 98.0% (α=0.5) — no baseline question lost, the McNemar
p=0.0625/0.25 (not significant, strictly non-negative); **MMLU 51.25% → 47.92% / 47.08%
— a significant decline, the McNemar p=0.0386/0.0063**. The hidden-state cosine (the
production path, 10,034,480 tokens per α) measures the direction tilt: 1.0 exact at α=0
(the self-test), 0.9818 at α=0.25, 0.9556 at α=0.5. **α=0 stays the recommended default**;
the shrinkage remains opt-in with its measured MMLU trade-off, and the hidden-state
cosine debug (`STRATA_HC_COS_DEBUG=1`) logs the original-vs-mixed cosine per call.

**The PhotonMHC formal verification reproduced on Windows.** The same Lean 4.36.0
commit as the bundle's Linux record re-compiled the original file (exit 0, zero output)
and the axiom audit (112 theorems: 106 with only the standard axiom dependencies, 6 with
none, zero unexpected, zero sorry) on this machine.

`releaseQualified` stays false and Windows Authenticode signing remains absent — the same
honest footing as every release of this fork.

## What changed in 0.11.13

**The bias[b] alignment (BIAS_ALIGNMENT_NEXT.md, implemented).** The device state borrows
the WeightTable's QSA index bias (`may be null`) and owns a per-L1-cluster `max_bias[c]`
computed at the metadata build. The seed's validation and block scores, the L1-center
estimate, and the exact pass all live on the biased scale now; the spatial-ball bound folds
`max_bias[c]` before the tau comparison, so every published bound — and the next step's
Tier 0/1 `prev_ub` — stays consistent. The Lean-v30 soundness structure is untouched: the
upper bound grows by the largest bias any member may add, and the exact scores compared
against it carry the same `bias[b]` the dense formula would give them. `layer.cpp` passes
null for the current model (no indexer bias tensor), so the wired serving behaviour is
byte-for-byte what it was.

**The unit check.** `qsa_parity` gains a section that puts a synthetic +500 bias on a block
whose cluster's dot scores sit near zero and far from the seed: the aligned light-cone covers
the biased dense top-K with zero false negatives, the bias-carrying block survives the
pruning (513/2048 kept — the pruning still happens), and the null-bias path stays the no-op
it has always been. The full `qsa_parity` run passes with 0 failures.

**The wired rebuild and the component deployment.** The engine was rebuilt in the wired
build tree (sm_86 + sm_120a, Ninja, Release) and installed over the component's
`strata.exe`/`strata-q4-lite.exe`. Deploying without the manifest taught the lesson the
hard way: the component validator saw the hash mismatch, tried to re-download the engine,
and the launch refused to start — the manifest's `bytes`/`sha256` entries are updated with
the build now, and the lesson is recorded. After the fix both GPUs carry the model
(GPU 0: 15.2/16.3 GB, GPU 1: 8.5/10.2 GB).

**The RULER-style paired evaluation under non-zero answers.** The first paired run's
0/15 was doubly caused — the thinking template ate the completion budget (empty answers),
and the needle questions never carried the haystack at all. Both fixed: every request now
carries `chat_template_kwargs: {"enable_thinking": false}` (the only field the serve passes
into the jinja context), the needle questions carry the haystack, and the haystack end is
pinned with `strata_prefix` so questions 2+ reuse it (one document, many questions — the
documented serving pattern; both sides run it identically). Measured on the bias-aligned
build (RTX 5060 Ti + RTX 3080 layer split, ~122 K-token haystack, 3 rounds per side):

- **Needle retrieval 15/15 on BOTH sides** — no retrieval difference attributable to the
  gate, now measured with real answers (0 empty of 36 requests).
- **Multihop latency: OFF 3.58 s → ON 2.90 s, t = 5.48, p = 0.032, dz = 3.16, 95% CI
  [0.15, 1.21]** — the only per-task test that completes at n = 3, and it favours the gate.
- Every task's mean saving is positive; the pooled needles (OFF 6.69 s → ON 5.54 s,
  p = 0.194) are diluted by the first-round cold prefill's variance (sd 7.33 s), and the
  pin-reused reads land at 0.7–1.2 s.
- The multihop's weight sum still missed the 320-token answer window on both sides
  identically — a model-level behaviour, not a gate effect.


**Pagoda Bench and pelican-bicycle.** The published Pagoda Bench prompt (the digest matched
the record) was generated against this fork's serve: 1,651 prompt tokens, 10,404 completion
tokens in 168.3 s, finish reason stop, and the candidate parser accepted the output as a
strict-fenced complete HTML document (29,354 bytes). The pelican-bicycle prompt returned a
parseable SVG in 36.65 s (3,114 tokens; all checks passed). Both artifacts are saved with the
measurement records.

`releaseQualified` stays false and Windows Authenticode signing remains absent — the same
honest footing as every release of this fork.

---

## What changed in 0.11.12

**The Benchmarks screen** (the sidebar's gauge entry) reads the measurement JSON files from
the models folder's `bench-results` directory (`STRATA_BENCH_DIR` overrides): the host lists
them with a light summary, serves one file as stored, and computes the paired statistics of
an OFF/ON file pair in-process — the mean difference, its standard deviation, Cohen's dz, the
95% CI (a small-n t table, no shell-out), and the retrieval tally. The screen shows the pair
table (OFF / ON / saving (OFF − ON) / dz / CI), the round rows, and exports the shown data as
JSON or CSV. Files without a rounds schema are rendered as-is.

**The host hardening** closes the remaining header gaps: the token-bearing page is served
with `x-frame-options: DENY`, a CSP of `frame-ancestors 'none'; object-src 'none'; base-uri
'none'`, `x-content-type-options: nosniff`, `referrer-policy: no-referrer` and
`cross-origin-opener-policy: same-origin` (the shell navigates top-level, so framing nothing
breaks nothing); the no-dist fallback page gets the same set; static assets gain nosniff; and
/v1 preflights carry `access-control-max-age`. The CORS separation itself — only /v1 answers
other origins, /api answers its own page, the page answers none — was already in place and
stays. The guard's tests follow: a new HTTP-level test asserts the page's headers, a static
asset's nosniff, the /v1 preflight and that a foreign origin reads no /api body; the page
assertions follow DENY/'none'; `node --test tests/request-guard.test.mjs` passes 6/6.

**The RULER-style paired evaluation's numbers landed** (in PR #8925; the comment was edited
after review to fix the sign convention and the nondeterminism figures): same ~122 K-token
haystack, OFF × 3 rounds vs ON × 3 rounds, paired t-test on OFF − ON. The pooled needles:
OFF 4.25 s → ON 2.15 s, saving 2.10 s, t = 3.10, **p = 0.0078**, dz = 0.80, 95% CI
[0.65, 3.55] — roughly **1.98×** on the pooled mean. The per-task tests are underpowered at
n = 3 (their CIs all cross 0; only the pooled row is a completed test). Retrieval hit the
prompt format's floor on both sides (0/15 vs 0/15) — no gate effect either way; the kvrot
prompt format that produces non-zero correct answers (5/5 standalone, 41.8 tok/s) gets the
paired re-measurement next, and its runner and statistics script are prepared. The
run-to-run nondeterminism record stands: the same OFF configuration restarted twice diverges
pairwise on 2/6 responses (4/6 identical), and the same 3/6 prompts diverge across all three
OFF runs — the acceptance criteria stay latency, retrieval and crash-freedom, never
byte-identity.

**The CLI's light-cone flag is verified end to end**: `strata launch --hp-lightcone
on|off|auto` lands in the settings and the runner injects `STRATA_HP_LIGHTCONE=1/0` into the
launch's env block (auto leaves it absent, so the environment rides as before) — verified
through the real parser to the written config. The earlier "env stays null" observation was
the flag-less auto path working as designed, not a bug.

**Deployed to the installed app**: the running install received the targeted host overwrite
(the three server files and the fresh dist), verified on an isolated profile (the registry
answers 200 and the hardened headers are on the page). The installer assets below remain
0.11.11's — this release is the source and the tag; the next installer build picks the new
host up.

`releaseQualified` stays false and Windows Authenticode signing remains absent — the same
honest footing as every release of this fork.

---

## What changed in 0.11.11

**The light-cone v2.3 selection is wired into the QSA step-decode path** as a third branch
at the selection point (`qsa_index_step` + `topk_512_step` replaced, the KV gather and
everything after it untouched). The gate is process-level and defaults OFF: without
`STRATA_HP_LIGHTCONE=1` the serving path is byte-identical to the release. The bridge
carries the engine's `pooled` keys straight through (the fp32 `[n_bid, 128]` layout matches
the light-cone's with no conversion), adapts the step vector on device (block width =
ceil(token width / 4), zero D2H sync), and expands the selected block ids to the topk_512
token-id contract with the v2.3 kernels' own expansion adapter. The L1 cluster metadata is
built from the pooled keys when the block pool grows, not per step. The branch allocates
its state lazily through a `mutable` field and falls back to the dense selection on any
error.

**The HyperPhotonTheory v31 formal proof ships** with the implementation plan
(`tests/hyper_photon/lean/HyperPhotonTheory_v31.lean`, 4,043 lines, Pure Lean 4 Core, zero
Mathlib, `HyperPhotonTheory_v31.lean` verified at 11.8 s with exit 0; the Layer 1-9
contract matrix and the Phase 1-5 roadmap in
[IMPLEMENTATION_PLAN_v31.md](tests/hyper_photon/IMPLEMENTATION_PLAN_v31.md)). The v31
contracts this wiring implements: the exact top-K preservation under the IEEE-754/FTZ error
closure, the directional time-vector light-cone pruning soundness, and the Stage 0
auto-bypass exactness for the VRAM-resident regime.

**The serving loader tolerances are restored.** The 0.2.29 intake had made two conditions
fatal that the canonical v2-AD serving configuration hits legitimately: a tensor exported
by both the trunk40 native GGUF and the full PLE (`blk.*.ffn_down_shexp.weight`), and a
GGUF tensor absent from the pack's canonical table (`blk.40.attn_k.weight` on a 40-block
model). The 0.11.10 component build warned and continued on both — the morning's serving
with perfect needle retrieval is the recorded evidence the tolerance is sound. The loader
keeps the first occurrence and skips the unknown tensor with a warning. The light-cone
state's lazy allocation through the const-ref step API is fixed the same way.

**The engine component carries the wired build as its single entrypoint** (`strata.exe`,
with the manifest hashes updated to match); the unused `strata-q4-lite.exe` duplicate is
dropped and `strata-gsq-iq3s.exe` stays only for the IQ3_S records that reference it
directly.

**Limits, stated plainly.** The verification ran and taught a method lesson: a
byte-identity A/B between two serve launches is **not a valid instrument** for this model
- the control experiment (the same gate-off configuration, two separate serve instances,
six fixed greedy prompts) produced different outputs (one prompt 113 vs 0 chars, another
536 vs 367), because the model's outputs are non-deterministic across serve instances
(the GPU reduction ordering, the expert-cache state).  The byte-identity claim above is
about the **code path** the gate selects, which the wiring guarantees; the outputs
themselves vary run to run with or without the gate.  A known scoring difference between
the light-cone's exact score (FP32, no per-block bias) and the dense kernel's (FP64 with
`bias[b]`) is recorded as the next iteration's alignment work.

The criteria that do hold, measured: the light-cone-accelerated KV_ROT needle at 131 K
tokens - **5/5 needle retrieval** with a steady decode of 37.3-46.8 tok/s (41.8 average)
and ~48-50 s per warm round against the KV_ROT baseline budget of ~28.6 minutes per
round, roughly **24x** on the round wall-clock, beyond the standalone bench's
10.35x/11.35x, as expected for the read-dominated needle decode.  The data:
`docs/bench-results/results-needle131k-kvrot-lc.json`; the control experiment's record is
in the implementation log.  The baseline (light-cone off) KV_ROT needle and the
bias-alignment work were still open when this README was written; their results land in
[PR #8925](https://github.com/Niko1221/Strata/pull/8925).  `releaseQualified` stays false
and Windows Authenticode signing remains absent — the same honest footing as every
release of this fork.

---

## What changed in 0.11.10

The 0.11.10 release merges the upstream 0.2.29 intake through the fork's one-way merge driver,
ships the v10.1 zero-CE kernel set and the hyper-photon sidecar v5.4 in every engine, restores
the fork features the intake dropped, and keeps the desktop-load hardening the GSQ work needed.
The kernels' numerical contract, regression results, patch baselines and
the remaining GPU/Windows checks are documented in [HYPER_PHOTON_CORRECTIONS.md](HYPER_PHOTON_CORRECTIONS.md);
the CUDA device harness passes on both real GPUs (sm_86 RTX 3080 and sm_120 RTX 5060 Ti,
Exact=OK), while general model quality, full-window
inference and GPU concurrency remain unqualified (`releaseQualified=false`) and Windows
Authenticode signing is absent - the same honest footing as every release of this fork.

Hakua is the **Windows-native CUDA edition** of [Strata](https://github.com/Niko1221/Strata): upstream's implementation, kept current, running on Windows without WSL or a container, and built for the NVIDIA cards this platform actually uses. One engine binary carries SASS for both GPU generations on this PC — Ampere (`sm_86`, RTX 3080) and Blackwell (`sm_120`, RTX 5060 Ti). On Blackwell it can use the hardware NVFP4/MXFP4 kernels; Ampere runs its own tuned kernels. Use supported local models for chat, file analysis and agent tasks. The desktop app and the Terminal share the model library, and you control when an agent reads your memory documents.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.10) — [日本語](README.ja.md) — [中文](README.zh-CN.md) — [Deutsch](README.de.md) — [Francais](README.fr.md) — [Espanol](README.es.md) — [Portugues](README.pt-BR.md) — [Polski](README.pl.md)

## What changed in 0.11.10

**The engine gains Phase 1-3 mathematical, PHOTON and Specter optimizations for this PC's two cards**
(RTX 5060 Ti 16 GB sm_120 + RTX 3080 10 GB sm_86). The highlights: mixed-architecture multi-GPU
defaults restore the shared bit-exact switches on heterogeneous cards; the expert cache recovers from
a fragmented WDDM card by segmented contiguous-VA allocation (256 -> 128 -> 64 MiB) on cudaMalloc OOM;
the multi-GPU placement packs experts by value density (a Dantzig knapsack) with roofline bandwidth
weights; and the q4lite kernels are math-tuned (single-pass tail recurrence in the GDN, a Gram
quadrant skip in the tensor-core prefill, affine factoring and log-space Top-K in the MoE path,
float4 vectorized injections, row-level MMA for the FP4 dense prefill on sm_120).

**Two 2026 SOTA papers are integrated:** PHOTON (arXiv:2512.20687), a training-free two-level
centroid-and-ball KV pruner (Cauchy-Schwarz exact, 92.9% of KV pruned at a 7.47x bandwidth
reduction), and Specter (arXiv:2511.14102v3), expert-explosion-aware speculative depth control
with an MTP two-step burst launch. The evolve-side integrations (steady-state MAP-Elites,
Thompson/UCB, a physics-informed residual surrogate) live in `tools/evolution/`.

**The serve-side ships the PHOTON hierarchy** (`terminal/serve/server_parts/photon.py`) and the
engine carries the audited kernel changes; the GSQ kernel binary (`strata-gsq-iq3s.exe`) stays
untouched beside the optimized build, so the GSQ-RCO IQ3_S recipe is unchanged.

**The upstream 0.2.29 intake is merged** through the one-way merge driver (10,132 file writes,
622 adopt_upstream, 764 three-way, 8,886 retain_fork, 3 binary conflicts resolved to the fork
bytes), and the engine sources are 0.1.77. The fork features the intake dropped are restored and
re-verified alive after the merge (verbatim from the fork's own history): `settings.check_qwen4`
with the Qwen4 effort/loop/PLE launch fields, the serve's `loop_think_id_args` and the Loop
per-request controls, the `qwen4_family` engine gate (`ENGINE_FEATURE_MIN`, the parallel fit
block and friends) that `test_qwen4_parallel` still needs a third wiring round for, the host's
startGuard and provider metrics, the streaming GGUF splitter, the photon serve parts with the
evolution tools, and the fork's CMake blocks (the q38 and ergo subdirs, the loop-adapter stub,
the fork tests). The drafter's `df2_gemm` takes upstream's prefer_tc contract inside the fork's
own TC gate, and the merged headers carry the fork's depth-aware calibration, mixed multi-GPU
defaults and fused router top-8 back.

**The v10.1 zero-CE kernel set and the hyper-photon sidecar v5.4 ship in every engine**: the
evolved QSA select and decode attention, the q4lite kernel family, the MTP and nv-defaults
updates, the strict dual-basis upper bounds with the Higham FP32 FWHT forward-error certificate,
and the HP5-CE-4 FWHT counterexample guard. **Wiring status, measured honestly.** The sidecar's
retrieval stack (the dual-basis bounds, the FWHT forward-error certificate and the in-register
128-dim FWHT kernel) is exercised by its standalone harness, not by the serving path: none of
the five photon headers is included from engine sources, and `hyper_photon_fwht128_cuda` has
zero callers in the tree. The 1M-token temporal benchmark re-run on the release machine
(RTX 5060 Ti, intake-merged tree, `tests/hyper_photon/hyper_photon_v5_int8_temporal_cuda.cu`
rebuilt with CUDA 13.5) confirms **Exact=OK on every step** — and does **not** reproduce the
draft-stage speedup figures recorded in the r2v5 apply log (1.63x at K=64, 1.34x at K=512):
the corrected zero-CE path measures 0.11-0.12x of the brute-force comparison with the temporal
pruning and L0 compression never engaging. The earlier figures are recorded as non-reproducing;
the sidecar remains a research component whose serving-path integration (the int8-quantised
rotated keys the dual-basis gain requires) is future work. **The light-cone QSA decode joins the
research stack** (`tests/hyper_photon/lightcone/`, a CUDA-Graph-capturable L2 light-cone + exact
sparse top-K engine combining the linear, sparse and light-cone stages). The v1 benchmark's three
implementation bugs (a threshold seeded from the too-loose L2 bound so pruning never fired, an
unfair dense reference whose top-K ran off-GPU, and launch failures swallowed on the PTX-JIT
3080) are fixed in v2: the seed threshold evaluates the top 16 L1 groups (0.78% of 131K) in
exact FP32 for a Cauchy-free exact τ, the warp-shuffle binary-lifting top-K replaces the serial
atomicAdd pass, both sides run the same GPU top-K under CUDA Graph, and both cards get native
fatbins with a device CLI argument. The v2.1 apples-to-apples 131K run on this PC (v2.1 fixes
the last Inf root cause: the tail-7-keys FLT_MAX overflow from the FP32 1/cnt rounding, now an
FP64 division with a clamp and a non-finite fail-open guard, plus __double2float_ru on the query
norms), with the formally guaranteed point and the empirical point kept explicitly apart: **at
alpha = 1.0 — the Lean-v26-proven exact setting — Recall@64 = 100.00%, Exact = 16/16 and L0 =
43.3%, measured at 1.53x on the RTX 3080 (1.875 vs 2.878 ms/step) and 1.46x on the RTX 5060 Ti
(0.933 vs 1.362 ms/step)**; **at alpha = 0.3 — the empirical Pareto point for this workload,
where Exact = 16/16 was measured but not formally bounded — 2.62x on the RTX 3080 (1.097 vs
2.878 ms/step) and 2.10x on the RTX 5060 Ti (0.649 vs 1.362 ms/step)**, the light-cone pruning
engaging as designed (L0 kept falls 43.3% → 3.4% as alpha drops — the smaller 5 MB L2 of the
3080 profits more from the L0 zero-read pruning than the 32 MB L2 of the 5060 Ti).
**The v2.2 strong-dense reckoning overturns the speed claim**: against a warp-coalesced float4
dense with the same multi-block 2-stage top-K (the fair baseline), the five-round A/B/A+B test
puts A (strong dense) at 0.139 ± 0.005 ms/step on the RTX 3080 and 0.097 ± 0.012 on the RTX
5060 Ti, while B (the light-cone at its best alpha = 0.3) measures 0.223 ± 0.002 and 0.145 ±
0.014 — **the strong dense is significantly faster at every alpha on both cards** (paired t:
p < 0.001 everywhere; the Wilcoxon two-sided minimum at n = 5 is 0.0625). The exactness evidence
(Recall@64 = 100.00%, Exact = 16/16, both cards, every alpha) stands; the speed case for the
light-cone remains the DRAM/NVMe-zero-read regime of real 131K+ serving, which this
L2-resident micro-benchmark does not exercise.
**The v2.3 off-load regime proves the light-cone's speed case** (2026-12-09,
both cards, Exact = 16/16 at every condition): against the same strong dense,
when the keys stream over PCIe (`pcie=1`, the DRAM/NVMe-zero-read regime that
real 131K+ serving exercises) the strong dense collapses to ~6.0 ms/step while
the light-cone stays at 0.53-0.87 ms — **10.35x on the RTX 3080 and 11.35x on
the RTX 5060 Ti at alpha = 1.0, and 6.92x / 7.03x at the alpha = 0.3 Pareto
point**. In the VRAM-resident regime (`pcie=0`) the strong dense still wins
(0.28-0.41x) — the two-regime boundary is now measured, not assumed. The SAW
INT4 K/V rotation variant and the 1M-context conversion architecture ship
alongside; `HyperPhotonTheory_v30.lean` (3,684 lines) extends the formal
proofs (verified with Lean 4.36.0 in 11.5 s, exit 0).
**The soundness side is machine-checked**:
the top-K pruning's zero-false-negative guarantee is formally proven in
[`tests/hyper_photon/lean/HyperPhotonTheory.lean`](tests/hyper_photon/lean/HyperPhotonTheory.lean)
(v16, 2,564 lines, pure Lean 4 `Init` — zero Mathlib, zero `sorry`, zero axioms; verified on this
machine with Lean 4.36.0 in 15.3 s, exit 0), and the light-cone extension is proven too:
[`HyperPhotonTheory_v26.lean`](tests/hyper_photon/lean/HyperPhotonTheory_v26.lean) (3,410 lines,
verified in 19.2 s) carries the L2 light-cone multi-head pruning, the isotropic-capsule prefilter,
the tropical ReLU signed residual, the exact top-K invariance and the GDN 75% + QSA 25% hybrid
layer-exactness theorems. The v16 masters cover the FP32 ULP-grid rounding
law, the exact top-K soundness, the FTZ/subnormal floor η with concrete non-vacuity witnesses, and
`temporal_cache_pruning_sound` end-to-end.

**The desktop load is hardened for the big GSQ model**: a start whose owner runtime never
answers now ends with a plain reason (the startGuard cap at startWait+two minutes plus a
Control-status death check that only reads after this run's start stage began), a load whose
preparation never answers ends after thirty minutes, a GSQ-shaped engine counts as Qwen4-family
(no `--batch 2` / prompt-cache spread / RAM-arena path on arch-less custom configs), and the
trunk40 run config takes the proven CLI recipe (`--mmap-experts`, both cards, `--prefill 4096`).

**ruff is now a fork gate** (`tools/check`'s `ruff` step, the curated green ruleset in
`ruff.toml`); it caught a repeated dict key in the MCP model plan, a stale process-count entry
and an invalid escape sequence. The version is synced to 0.11.10 across every source, and the
inkling2 photon companions (Patch A/B, opt-in, default off) land with their CPU suites.

**Measured serving on this PC, 2026-12-09 (engine 0.1.77, q4_lite shape
component, layer split K=18, KV q4_0 streamed with 32,768 cells resident,
the n-gram PLE shard).** The v2-AD Q4_K_M trunk40 model serves at both
131,072 and 262,144 tokens — 262K is a first on this hardware within
25.9 GiB of mixed-arch VRAM:

- 131,072 tokens: decode 70.7-75.1 tok/s (five rounds, warm), first token
  59 ms; the 22-sample standard suite runs end to end (4K prompt 997.5 tok/s
  prefill, 16K prompt 1,933.6 tok/s prefill — above the 1,003.9 clean-state
  figure the earlier 0.1.75.0 engine recorded — decode 61.6-78.4 tok/s).
  Status nonconforming for two stated reasons: the serve's prompt cache reuses
  the repeated suite payloads, and the thinking model misses the strict-JSON
  instruction checks (sanity 7 of 12).
- 262,144 tokens: decode 16.8-31.9 tok/s (five rounds, warm) — 2.8x slower,
  exactly the doubled streamed-KV footprint; the paired statistics give a mean
  difference of +46.6 tok/s, 95% CI [38.7, 54.5], p = 8.3 × 10⁻⁵,
  Cohen's d_z = 7.3. The prompt throughput is preserved: 2,678-2,739 tok/s on
  fresh ~240K-token prompts (paired difference -30.3 tok/s, 95% CI [-451, 391] —
  not significant). The standard suite at 262K is **complete (conforming)**:
  4K prompt 846.5 tok/s / 48.9 decode, 16K prompt 1,509.7 tok/s / 16.3 decode,
  the 262K-deep samples prefill at 1,870.4 tok/s.
- Needle in a haystack: 5 of 5 needles retrieved at both 131K and 262K
  (five codes, five rotating positions at 25/40/50/60/75% of the context).
- `STRATA_KV_ROT=1` (the FWHT256 K/V rotation, INT8 KV) was measured as a
  five-round A-series: a two-layer structure — a cold transient (decode
  2.5 → 5.1 tok/s while the adaptive caches re-learn the rotated K/V) and a
  settled ~30% overhead (rounds 4-5 at 48.3/52.3 tok/s against the 73.4
  baseline). The five-round average (22.7 tok/s) and the settled rounds are
  both reported; the first three rounds are non-stationary and inflate the
  variance. The full 131K needle run under the rotation was not completed
  (the rotated prefill runs at ~70 tok/s, ~29 minutes per fresh prompt).
  One needle round was observed before the machine became unstable: the rotated
  KV retrieved its needle correctly (the code XK-4291-Q at the 25% position) with
  the prefill at 210.7 tok/s on the warmed caches - the round was lost to the
  reboot and is reported as an observation, not a completed round.

**The Windows commit limit is a real long-context deployment gotcha.** The
first five 131K starts died while loading because RAM + page file (71.9 GiB
as configured) was exhausted by the model plus the prefill ring — the engine
reported `0.6 GiB of it is left` while planning 2.0 GiB of headroom. Expanding
the page file to ~56 GB (commit limit ~104 GiB) fixed every start on the
first try. Check the commit headroom before the VRAM math.

**How to read the measured numbers.** Every performance figure below was taken on the
pre-intake tree (commit 79f7c4502, engine 0.1.75.0, the Q4_K_M model on the CLI serve) — the
0.2.29 merge came after, and no post-intake model-quality number exists yet. The clean-state
figures (prefill 1,003.9 tok/s, decode 117.21 / 57.04 tok/s, 98.4% expert residency) are direct
single-request timings, not the standard suite. The standard-suite run committed to the tree
measured a MOCK engine ("Hello from the mock engine." in every response; status nonconforming),
so its TTFT numbers are harness latency only. The four pagoda attempts on the inkling engine
all stopped at init with zero output tokens; the codebase has no pelican bench. The one-run
anecdotes (pagoda 41.4 tok/s, pelican 69.7 tok/s on the Q4_K_M serve) passed the tool's own
gates and are not suite results.


## What changed in 0.11.9b

**The GSQ build is the q4_lite component's entrypoint.** The component's `strata.exe` is now the
GSQ kernel build (`strata-gsq-iq3s.exe` inside the component): the IQ2/IQ3 expert kernels and the
language guard in one binary. The generic build had died at start on GSQ-RCO IQ3_S weights
("no GPU kernels for IQ2_XXS/IQ2_S"); the repacked component is verified file-by-file and the old
binary is kept beside it as `strata.exe.pre-gsq.bak`.

**A local GGUF file of the Qwen4 family loads through the app.** The local-file load route
("Other local models") starts the Qwen4 shape engine for a trunk40 split file the way it already
did for Inkling-2-Mini, and never asks for pictures the Qwen4 engine cannot serve.

**"drafting plan" no longer crashes.** The upstream 0.2.26 intake had brought the calls to
`drafting.custom_pack` / `custom_tap` without the upstream commit that defines them; the whole
DFlash2 custom-pack flow (a config-named pack, the `--draft-tap` style) is restored from upstream,
and the app's Qwen4 checks accept this fork's catalog id (`qwen4exp_q4_lite`) beside upstream's.

**A custom build's engine binary and tokenizer survive a setup re-run.** The person's hand-set
`--pack` keeps the config's tokenizer pointing at that pack (a half-written chat template in the
tag pack had killed the serve wrapper in jinja2 after the engine had loaded), the hand-set engine
binary is pinned, and `chat_template.jinja` is written atomically so an interrupted run cannot
leave a truncated template behind.

**Hakua memory chat is back, and the chat picker lists both sources.** The Sidebar's Hakua button
renders again (the capability flag the marker file names was never set), and the chat model picker
lists the models on the GPUs and the API models side by side (regression-tested).

**The engine's expert cache survives a fragmented WDDM card** (not build-verified yet): the stage
sizing seeds from the driver's own free report when `STRATA_VRAM_FREE=device`, the retries log the
NVML free and the commit headroom, they drop to half-steps, and an explicit `--expert-cache 0` is
respected. Docs: [GSQ_DEPLOYMENT.md](docs/GSQ_DEPLOYMENT.md) and the GSQ-RCO IQ3_S section in
[MODELS.md](docs/MODELS.md).


## Qwen4-35B-A3B engine: the CUDA 13.5 q4_lite component (0.11.9)

**Qwen4-35B-A3B runs on this PC at 1,162 tok/s prefill and 173.9 tok/s decode.** The dedicated `strata-q4-lite` shape engine was rebuilt with CUDA 13.5 (V13.5.37) for both cards — `sm_86` + `sm_120` fatbin, Blackwell-native paths and cuBLASLt MXFP8 prefill — and overwrite-installed as the shape component `0.9.0-windows-x86_64-cuda-cuda13` (the previous binary is kept as `strata.exe.pre-cuda135.bak`). Measured on the two-GPU layer split with a 3,937-token prompt (`--layer-split 15 --trim-stage-weights --kv q4_0 --prefill 4096`): all 10,240 experts resident in the 26 GB of combined video memory, zero SSD reads, Qwen4-35B-A3B-Uncensored-Q4_K_M at **PP 1,162.4 tok/s / DEC 173.91 tok/s** (the mmap baseline on one card was 1.54 / 1.10 tok/s). The v2-AD-Q4_K_M pack measures PP 382.1 / DEC 61.11 tok/s, and a 131K-context configuration with `--kv-resident 20480` (KV streamed to RAM, 97.2% of the experts still resident) measures PP 821.1 / DEC 39.39 tok/s — 131K works, at roughly a third of the decode speed the 8K window reaches.

**Output-language control lives in the sampling kernel.** The engine gained `--logit-bias-file` / `STRATA_LOGIT_BIAS_FILE` (`engine/include/strata/core/logit_bias.hpp`, `engine/src/program/generate.cpp`): a float vector over the 248,320-token Qwen4 vocabulary is added once per sampling step in the GPU kernel (< 0.01 ms/tok). Three generated tables (`ja_code_friendly` / `ja_balanced` / `ja_strict`, in `H:\Strata\packs\lang-guard\`) suppress the Traditional Chinese and English tokens the model otherwise drifts into; swapping the file switches the strictness. The measured runs above were taken with the guard on — Traditional-Chinese/English leakage zero.

**Two more missing helpers ported.** The one-component-two-programs lookup (`engine_component.program_path`) was absent like `default_port` was, so the app could never confirm the q4-lite component's `strata-q4-lite` program; `qwen4_family.engine_has_program` now answers **True** for the installed component, and the Models panel no longer says "needs a newer engine" for Qwen4's own engine.

Release files for this engine component: [q4lite-0.9.0-windows-x86_64-cuda-cuda13-20261206](https://github.com/zapabob/Strata/releases/tag/q4lite-0.9.0-windows-x86_64-cuda-cuda13-20261206). Full record: `_docs/2026-12-06_Qwen4-35B-A3B_進化的最適化高速化_言語制御_GUI統合_Antigravity.md`.

## What changed in 0.11.9

**One version everywhere.** The product, the Control package and the Qwen4-35B-A3B shape engine now carry the same semantic version - 0.11.9 (the shape component was 0.9.0, an ad-hoc number from the optimisation pipeline; the component folder and manifest are renamed to match). This release also ships the Control fixes this PC's live checking produced since 0.11.8: strata_status no longer crashes on a missing default_port, the shape-engine program lookup (program_path) exists so ngine_has_program answers True, a newer model-shape engine reaches the app's engine card (pp_offers, ported from upstream main), and a local qwen4exp GGUF with the 41-block q4_lite geometry is recognised as the dense Qwen4 model it is (the PLE n-gram table taken from the same file, the MTP draft block left unused) instead of a Swift/Flash-Next file. Antigravity's optimisation tools (	ools/evolution/qwen4_*.py) are part of the tree. The measured Qwen4 numbers stand: PP 1,162.4 / DEC 173.91 tok/s on the 2-GPU split.

## What changed in 0.11.8

**Two defects found in the running installed app are fixed.** Qwen4 had vanished from the Models family menu: this fork's Control catalog ids the family by its engine arch (`qwen4exp_q4_lite`), so the ported upstream grouping folded it into Qwen3.6-35B-A3B. The grouping now bridges the catalog family to upstream's display-group id, while the family id sent to `/api/native/plan` and `/api/native/operations` stays the catalog's own — an intermediate build sent the upstream id and was refused with `Family must be one of: ... (got 'qwen4-35b-a3b')`. Both fixes carry regression tests; the catalog suite passes 44/44. The desktop shell was rebuilt at 0.11.9 and overwrite-installed; the engine (0.1.75.0) and Control (0.8.0) are unchanged.

**Still open.** The Qwen4 panel's fit figures (memory plan, PLE table) are a per-size `qwen4` object the upstream Control catalog computes; this fork's Control serves Qwen4 as a feed family and does not attach that object yet, so the panel does not render in the live app and the family opens without its Effort/Loop/K/V rows. The context menu falls back to the library table. Porting the fit-row into this fork's Control is the next step.

## What changed in 0.11.7

**Qwen4-35B-A3B gets its own settings in the Models screen.** Its context menu, Effort, Loop (2 steps) and K/V format were ported from upstream v0.2.26; the upstream Qwen4 suite passes 20/20. The desktop shell was rebuilt at 0.11.7 and overwrite-installed. Engine sources and the ShinkaEvolve RoPE optimisation task were left byte-unchanged.

## What changed in 0.11.6

**Qwen4-35B-A3B is selectable in the app again.** The installed Host and Control predated Qwen4, so the catalog never carried the family; they were brought up to source parity. The Models family menu lists **Qwen4-35B-A3B (Uncensored)** with its quants — Q8_0, Q3_K_M, Q4_K_M, IQ4_XS, Q5_K_M, Q6_K, BF16 — on its own engine. Sizes that had also gone missing — Inkling-2-Mini's UD-IQ2_XXS and Hy4-Flash's Q4_K_M_MTP_Q8_0 — are back too. No weights are downloaded until you choose a size.

## What changed in 0.11.5

Three fixes to the desktop app, all about starting a model from files that are not in Strata's own folder.

**Inkling-2-Mini now starts from any folder you choose.** When your Inkling-2-Mini weights sit outside the model directory — on another drive, in a folder of your own — the app refused to start them: "Strata runs models on its own engine. Choose a verified llama-server adapter explicitly for this imported model." A `.gguf` file was pushed onto the PrismML llama-server instead of Strata's own `strata-inkling` engine. The same file started fine from the folder Strata manages, so where the file sits decided whether it ran at all. The app now asks Strata Control to read the file, names the family and the closest published build, and starts `strata-inkling` on the file exactly where it is. Nothing is copied and your folder is never written to. A custom build (a fine-tune, a merge, another maker's quantisation) keeps the name you gave it.

**A refused load says 409, not 500.** A load this machine cannot take — not enough free memory for the model — used to escape into the request handler's catch-all and answer **500 Internal Server Error**, so a clear, actionable message ("Close applications or disable memory mapping, then try again") looked like a broken server. It now answers **409 Conflict** with the engine's own words, like every other refusal of the same route.

**A saved llama-server adapter no longer decides which engine runs an Inkling-2-Mini.** Found by the live end-to-end run: the shape-engine branch sat inside the adapter guard, so a PC with PrismML saved never reached it. After the fix the live app started `strata-inkling --serve --native C:\Strata\models\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf` — on the file from outside the model directory.

**What this release does not change.** The memory guard's allowance itself is untouched: an 11.6 GB Inkling model still needs its stated staging allowance before it loads, and the guard refuses rather than starting something the machine cannot finish. The live Playwright end-to-end run against a real engine load has not been performed on this PC (the machine's memory guard refuses the available model), so the fix is covered by unit regressions only — 11 tests, including the route wiring that fails without the fix.

**Upstream intake.** The upstream release is tag `v0.2.28` at `ea6895db0`, 221 commits past the 0.2.27 already taken in (345 files, +36,943/−3,733). The Python one-way merge tool (`tools/oneway_upstream_merge.py`, base `781d7d55a`, upstream `v0.2.28`) processed **9,433 paths with 0 errors**: 197 upstream paths adopted, 555 three-way merges, 8,676 fork paths retained, 2 incorrect delete decisions rejected, and 3 binary test fixtures kept with the fork's bytes. The engine source version line moves `0.1.74.2` → `0.1.75.0` and 98 engine paths changed. 0.2.28's main themes are a Downloads panel with a background download service (queue, pause/resume/cancel, verifying), a "Use model files I have" picker, Qwen4 drafting on a Mac's Metal layer, engine-version gating of Qwen4 engine-head features, and HIP one-stream speculative rounds for `q4_lite`.

**Fork features are all still here.** BasinKV, the Ergo engine, Ling-3.2-Air, Hakua Memory 0.4.0, direct local-GGUF loading, Inkling-2-Mini, the `qwen4exp` / `q4_lite` shape work and its tokenizer rule, and the looped-transformer entropy guard. The fork's eleven loop-adapter optimisation kernels were kept (`loop_adapter.cu` and `loop_adapter.hpp` are fork-owned and never receive upstream bytes), with upstream's new functions merged into the shared kernel files alongside them. The main engine still serves both model families (`--families qwen4exp qwen35moe`) in all nine installed component folders.

**Three engines rebuilt and installed in place**, every one with `CMAKE_CUDA_ARCHITECTURES=86-real;120-real` so the same binary runs on both cards:

| Engine | Binary size | SHA-256 (first 12) | Cubins | Installed |
| --- | ---: | --- | --- | --- |
| Main (`flash_next`) | 78,328,832 B | `6986448006c0` | 56 `sm_86` + 60 `sm_120` | 9/9 component folders |
| Qwen4 (`q4_lite`) | 79,528,960 B | `8499a0cd575f` | 57 `sm_86` + 61 `sm_120` | 1/1 `q4_lite` folder |
| Inkling-2-Mini | 14,109,696 B | `6d573a627d2b` | 1 `sm_86` + 3 `sm_120` | 6/6 component folders |

Each installed binary was re-hashed from disk and its component manifest regenerated; the previous binary was kept as a `.bak`. On the real machine the main engine selects the RTX 5060 Ti as `sm_120 (Blackwell)` with 12 speed switches and the RTX 3080 as `sm_86 (Ampere)` with 17. The app, Control (0.8.0), profiles, models and settings were left alone.

**What the merge needed by hand.** The merge took upstream's bytes in two places where the fork had added lines, and both were restored before the engine would link: `strata_qwen35` gets `src/qwen35/expert_store.cpp` (the hybrid expert store) and its `bcrypt`/`crypt32` link again, and `strata_kernels` gets the `loop_adapter_stub.cpp` fallback for non-`q4_lite` builds. The fork's Ergo option and three fork test executables were restored in `engine/CMakeLists.txt`. The first link failed with 27 unresolved externals; after the restore the mixed build is `BUILD_OK_AFTER_1_ATTEMPTS`.

**Documentation checks after the merge:** the settings register (13 new `STRATA_*` switches), the release manifest and `tools/check --only docs` (7/7) are green. The host typecheck exits 0.

## Install or update on Windows

**What this release publishes is nothing to download.** 0.11.9 changes the desktop app's host files and Strata Control only — the parts the app already carries inside its own install folder — so keep the desktop installer you already ran; your profile, models and settings stay where they are. The last published engine archive is 0.11.5's `strata-engine-0.11.5-windows-x86_64-cuda-cuda13.tar.gz`, and the app's own update path still offers the engine component for your model and GPU, exactly as before.

1. Finish active requests and quit Strata from the system tray.
2. Check the archive's SHA-256 against the release's `SHA256SUMS.txt` before unpacking it.
3. Install the engine component for your model and GPU through the app's own update path, or unpack the archive into an engine component folder by hand. The [installation guide](docs/HAKUA_INSTALL.md) covers offline setup and engine files. Obtain model weights separately from their publishers.
4. The app and the Terminal report 0.11.9. The engine answers `strata 0.1.75.0`, which is upstream's engine version, not the product number. The [release record](docs/HAKUA_RELEASE.md) keeps the two apart on purpose.

## Trying Qwen4-35B-A3B (Uncensored) on the command line

A shape other than Flash-Next runs on its own engine component, which the update feed carries. From a source checkout you can build one yourself with `-DSTRATA_GEOMETRY=q4_lite`; the commands are in [QWEN4_35B.md](docs/QWEN4_35B.md).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

The published GGUFs carry `block_count = 41`: 40 trunk layers plus one in-file MTP block. The reader subtracts the draft block and the kernels run the trunk. The Terminal installs the unmodified GGUF through this path; it does not call the local split tool. A hand-made `trunk40.gguf` is refused by the engine: the tool drops `nextn_predict_layers`, and putting it back with `block_count = 40` only changes the refusal to a block-count mismatch (`39` vs `40`). Use the unmodified GGUF; supporting split trunks would need an engine change and a rebuild.

## Not verified, and not claimed

- **No chat turn on real weights** in this round. Engine builds, installs, docs and static checks are verified; model generation is not.
- **The Playwright E2E is red.** The last complete bounded run (`STRATA_TEST_CONCURRENCY=2`) finished in 1,089 s: **3,300 tests, 2,928 passed, 171 failed, 1 cancelled, 200 skipped**. Since then six failing host test files and the language catalogs were repaired, but the full suite has not been re-run to completion, so no lower failure count is claimed. The remaining failures are fork test debt (stale stubs and fixtures, untranslated fork strings in the English catalog), not a pass.
- **`py-tests`**: the shard runs are recorded in `_docs/2026-12-05_hakua-v0114-release_OpenCode.md` with their measured outcome; no green run is claimed here.
- `releaseQualified=false`. No app-level release gates were run and the installers and CUDA components remain unsigned.


## References & Primary Sources (PHOTON, Exact Sparse/Spectral Kernels & Evolutionary Optimization)

The `v0.11.10` PHOTON & mathematical/evolutionary optimization stack builds on the following primary papers, official announcements, and open-source implementations:

### PHOTON Architecture & Hierarchical KV Compression
- **PHOTON (ACL 2026 Oral)**: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687) ([HTML v2](https://arxiv.org/html/2512.20687v2), [ACL 2026 PDF](https://aclanthology.org/2026.acl-long.1778.pdf))
- **Fujitsu Kozuchi PHOTON & PHOTON 35B A3B Official Release (Dec 4, 2026)**: Fujitsu Limited, [PR TIMES Official Press Release](https://prtimes.jp/main/html/rd/p/000000647.000093942.html)
- **Developer Technical Thread (Modern Hopfield Dynamic Chunking & Query-Adaptive Router)**: Yuma Ichikawa ([@yuma_1_or](https://x.com/yuma_1_or/status/2128663396082221446), Dec 4, 2026)

### Community PHOTON Reference Implementations (GitHub)
- **Shino Engine / PHOTON Rebuilt** (Low-rank retrofit chunker/converter, multi-head split pooling, salience summarization, bounded context): [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)
- **photon-plugin v0.4** (Distance-tiered L2/L3 pyramid compression, sink & local-window protection, RoPE-free IDF mean-centered Value routing): [kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)
- **Independent PHOTON Reproduction & Verification**: [Chiytako/photon-experiment](https://github.com/Chiytako/photon-experiment), [arumada-5u/verify-photon](https://github.com/arumada-5u/verify-photon)

### Lossless Sparse Attention, Spectral Bounds & Quantization
- **DoSA (Dots Sparse Attention)** (Lossless head-wise early rejection certificate): [arXiv:2610.13990](https://arxiv.org/html/2610.13990)
- **SPECTRA** (Spectral transform coding & principal-direction KV subspace): [arXiv:2608.07915](https://arxiv.org/html/2608.07915v1)
- **BitDecoding-FP4** (Native FP4 KV-cache decoding co-design): [arXiv:2611.09825](https://arxiv.org/html/2611.09825v1)
- **Specter & Speculating Experts** (Speculative MoE offloading & window sizing): [arXiv:2511.14102](https://arxiv.org/html/2511.14102v3), [arXiv:2603.19289](https://arxiv.org/pdf/2603.19289)

### Evolutionary Optimization & Test-Time Scaling (Sakana AI)
- **ShinkaEvolve** (Multi-island evolution, power-law parent sampling, novelty rejection, meta-scratchpad): [arXiv:2509.19349](https://arxiv.org/html/2509.19349v1) · [SakanaAI/shinkaevolve](https://github.com/SakanaAI/shinkaevolve)
- **AB-MCTS / TreeQuest** (Adaptive Branching MCTS with Thompson Sampling over widen/deepen): [arXiv:2503.04412](https://arxiv.org/abs/2503.04412) · [SakanaAI/treequest](https://github.com/SakanaAI/treequest)

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.
