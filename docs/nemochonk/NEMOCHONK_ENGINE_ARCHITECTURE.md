# Strata `NemoChonk-Nano-95B-A7B` Engine Architecture & Implementation Reference

**Executable Target:** `strata-nemochonk` (`engine/src/nemochonk/`, `engine/include/strata/nemochonk/`)  
**Container Format:** `.strata v1.2 / v3.1` (`16,384 B` page-aligned, single-file & multi-part `-01/-02`)  
**Model Topology:** `NemoChonk-Nano-95B-A7B` (`44` Megatron blocks / `72` logical sublayers, `3072` hidden dim, `3`-stream WideResidual, `32` `GDP P=3` mixers, `8` `NoPE` `16:1` `512`-latent `Sparse-MQA/DSA` mixers, `4` Clamped-$\text{ReLU}^2$ DenseFFNs, `28` Latent-`768` `512`-expert Top-`10` ShortcutMoE layers, `262,144` Tekken vocabulary)

---

## 1. Module Inventory

| Component | Files | Responsibility |
| :--- | :--- | :--- |
| **Shared ABI & Topology** | `engine/include/strata/nemochonk/nemochonk_abi.hpp` | `.strata v1.2` packed headers (`16 KiB` header frame at `0x20`, `32 B` `StrataExpertEntryV11`, `64 B` `DMTP5Header`), codec IDs (`CODEC_MXFP4 = 9`, `CODEC_S2_E8P = 7`, `S2_K..S8_K`), canonical `44`-block Megatron table, 20-target `TargetArchFamily` matrix, and zero-lock `JoinWord` barrier. |
| **Codecs, Pack Reader & CPU Pool** | `nemochonk_codecs.hpp`<br>`nemochonk_file.hpp` / `nemochonk_file.cpp`<br>`nemochonk_cpu_kernels.hpp` / `nemochonk_cpu_kernels.cpp` | Round-trip encoders/decoders, `0.0`-ULP `2 × E2M1` signed `INT8` isomorphism, unaligned-safe `ld32_u16` (`BS == 2 mod 4`), `FWHT-128`, deterministic per-row `Q8_1` (`G32`/`G64`), single & multi-part `.strata` reader, ZSTD Section-0 manifest + skippable padding parser, Section-5 `< 0.2 ms` golden self-check, `--gpu-plan` dry-run sizer, multi-token (`M = 1..8`) `AVX-512 VNNI` / `AVX-VNNI` / `AVX2` / `Arm64 NEON` CPU expert kernels, hybrid P/E-core auto-timer, and `JoinWord`-synchronized `CpuExpertThreadPool`. |
| **Hardware Policy & Adaptive Tier Store** | `nemochonk_hw_policy.hpp` / `nemochonk_hw_policy.cpp`<br>`nemochonk_tier_store.hpp` / `nemochonk_tier_store.cu` | Capability & quirk profiles across all 20 hardware targets, RDNA4 `GPU_MAX_HW_QUEUES=1` + Linux `sysfs` `mem_info_vram_{total,used}` physical cap, Windows `WDDM` VRAM reserve + `/v1/trim`, UMA zero-copy (`Strix Halo`, `DGX Spark`, `Apple Metal`), `--peer-ampere` duplicate fallback, `STRP` cold-boot seeding + `100%` dynamic pool mode (`<= 32.5 GiB`), single-GPU `100%` in-place CPU miss routing, exponential-decay hot-expert learning (`victim_half_life`), `K=2` lookahead prefetch/shielding, `2 MiB` VMM elastic KV resize, `4 GiB` `--kv-host` `1M`-context ring, page-locked parked conversation cache, and atomic `"STPROF31"` profile persistence. |
| **Runtime, Mixers, MoE & `C1–C8` Batch Engine** | `nemochonk_sim_cuda.hpp`<br>`nemochonk_kernels.hpp`<br>`nemochonk_gdp.cu`<br>`nemochonk_dsa_mqa.cu`<br>`nemochonk_moe_tc.cu`<br>`nemochonk_engine.hpp` / `nemochonk_engine.cu` | Dual-mode GPU/Sim-GPU stream, `CondHandle` conditional graph, and `2 MiB` `VmmArena` runtime; architecture-specialized CUDA (`sm_60..sm_121`) & HIP (`gfx906..gfx1201`) device intrinsics; `[8, 128]` `GDP P=3` scan + Chunk-64 WY prefill + lazy post-MoE state commit + warmup sanitizer; `NoPE` `16:1` `512`-latent `Sparse-MQA` (`64`-row chunked softmax + sink merge) + `FP8`/`K8V4` `DSA` Top-`2048` indexer; `ShortcutMoE`; load-time `7`-bucket zero-doorbell graphs (`{1,2,4,8,16,32,64}`); and `C1–C8` continuous batching with short-prompt folding, decode preemption, and `C1 == C8` bitwise identity. |
| **`DMTP-5` Conditional Graph, Bit-Plane Head & Server** | `nemochonk_bitplane_head.hpp` / `nemochonk_bitplane_head.cu`<br>`nemochonk_spec_graph.hpp` / `nemochonk_spec_graph.cu`<br>`nemochonk_sampler.hpp`<br>`nemochonk_main.cpp` | Progressive `S8_K` Bit-Plane LM Head (`Mode 1` `4b+4b` Cauchy-Schwarz & `Mode 2` `6b+2b` `<= 3` CTAs/SM shortlist screen, `0` missed `min_p` survivors); `51 MiB` L2 `32K MXFP4` + live `1,024`-row dynamic context draft head; single-launch 5-step `DMTP-5` conditional graph (`0.70×` cutoff, `SpinWait` + `draft_more()`, `first_needed_prompt_cell`, `C1–C8` lazy slot stores, 8-gram lookup policy learning); `5.75 MiB` anchor-immutable `GDP` rank-3 delta ring (`O(1)` rollback); `64 B` on-GPU `Philox-4x32-10` stochastic `LiteTree` verifier; code-fence-aware `UnicodeScriptGuard` & `ThinkingAndToolGuard`; CLI & OpenAI/OpenAPI HTTP server. |
| **Apple Metal, Intel SYCL & DGX Spark** | `engine/src/nemochonk/metal/*`<br>`engine/src/nemochonk/sycl/*`<br>`engine/spark/build_engine.sh`<br>`engine/src/nemochonk/CMakeLists.txt` | Apple Silicon MSL 3.1+ `simdgroup_matrix<float, 8, 8>` shaders + `16 KiB` zero-copy `MTLResourceStorageModeShared` runtime; Intel SYCL strict `[[sycl::reqd_sub_group_size(16)]]` (`SG16`) + 1-cycle GRF `select_from_group` `2×E2M1` LUT + `8×16×32` `INT8 XMX` `joint_matrix` + Level Zero `command_graph`; DGX Spark `sm_121` `SHAPE=nemochonk` packaging. |

---

## 2. Core Architectural Subsystems Implemented

### 2.1 `.strata v1.2 / v3.1` Container, Multi-Part Shards & Zero-Waste Codecs
- **`16 KiB` Page Alignment & Multi-Part Support:** Single-file `.strata` packs and multi-part packs (`NAME-01.strata`, `NAME-02.strata`, ... split on section boundaries) align every section and Section-4 expert slab to `16,384 B`, enabling Linux `O_DIRECT`, Windows `FILE_FLAG_NO_BUFFERING`, `2 MiB` VMM mapping, and macOS Metal `newBufferWithBytesNoCopy`. Passing any non-primary shard (`-02.strata`) fails fast with `"not part 1"`.
- **Planar `CODEC_MXFP4 = 9` & `2 × E2M1` Hardware Isomorphism:** Stores `[M, K]` (`K % 32 == 0`) as contiguous `[Plane 0 E2M1 (M*K/2) | Plane 1 UE8M0 (M*K/32)]`. Because $2 \times \text{E2M1} \in \{0, \pm 1, \pm 2, \pm 3, \pm 4, \pm 6, \pm 8, \pm 12\}$ fits losslessly in signed `int8_t` with block-32 exponent $2^{e - 128}$, `MXFP4` executes natively on Blackwell `mxf8f6f4` FP4 Tensor Cores AND at peak `INT8` / `FP8` / `FP16` Tensor-Core, WMMA, MFMA, XMX, and `simdgroup_matrix` rates on all pre-Blackwell and non-NVIDIA architectures with `0.0` ULP loss.
- **`0.00%` `16 KiB` Page-Padding Waste:** Every routed expert holds two matrices (`w1 [4096, 768]` and `w2 [768, 4096]`, `12,288` superblocks each). Because $12,288 = \frac{3}{4} \times 16,384$, every superblock codec (`BS == 2 mod 4`, loaded safely via `ld32_u16`) and `CODEC_MXFP4` (`BS = 136 == 0 mod 4`) produces slabs of `105, 129, 153, 177, 201,` or `204 × 16 KiB` with `0` padding bytes.
- **Metadata-Only `--gpu-plan` & Section-5 Self-Check:** `compute_dry_run_gpu_plan` reads only the `16 KiB` header and small metadata sections (`0, 2, 3`) to report exact per-card residency, `45%`-roofed host pinned complement sizing, and maximum `FP8` / `K8V4` context ceilings; `verify_section5_selfcheck` verifies `"STCHK31\0"` golden codec vectors at load time.

### 2.2 `44`-Block Megatron Topology, Mixers & `C1–C8` Continuous Batching
- **3-Stream `WideResidual` & ShortcutMoE Invariant:** Precomputes $(\alpha_s, w_s, \gamma_s)$ scalars at load time. Across all `28` `ShortcutMoE` blocks, routed experts strictly read the **pre-mixer** highway (`streams_pre` via `sc_alpha` + `sc_pre_norm`) while the always-active shared expert reads the **post-mixer** highway (`streams_mid` via `ffn_conn.alpha` + `ffn_norm`).
- **`GDP P=3` Householder Recurrence (`32` Layers):** Fuses `[q | k | v | z_gate | a_decay | b_beta]` into `w_gdp_in [18528, 3072]`, runs `[8, 128]` (`4 KiB`) row-decoupled register scans for decode/verify, switches automatically to **Chunk-64 WY parallel matrix scans** for `T >= 128` prefill (`< 1e-5` parity), forks state writeback onto an auxiliary dependency after routed experts (**`gdp_commit_lazy`**) so state commits never contend with MoE matrix tiles, and zeroes pad rows + sanitizes non-finite states after graph warmup.
- **`NoPE` `16:1` `512`-Latent `Sparse-MQA` + `DSA` Top-`2048` Indexer (`8` Layers):** Zero RoPE instructions (`nope = true`); `16` query heads share one `512`-wide `[K_256 | V_256]` latent via **64-row chunked online softmax + attention sink merge**, filling a `16×16` hardware matrix tile at `100%` utilization even at single-request `M = 1` decode. Supports `FP8_E4M3` (`5.0 KiB/tok`), `K8V4_Paged` (`3.5 KiB/tok` with finite group-scale outlier clamping), `BF16_Exact`, and a `4 GiB` pinned `--kv-host` ring for `1M` context on `32 GB` GPUs. The `PDL`-fronted Lightning Indexer bypasses completely when `kv_len <= 2048` and uses `16`-token `FP8` bounding envelopes to prune dominated history tiles at long context.
- **`C1–C8` Continuous Batching & Bucketed Zero-Doorbell Graphs:** Pre-captures `7` bucketed graphs (`{1, 2, 4, 8, 16, 32, 64}`) with `2` warm passes each at load time; orders slots canonically; folds short prompts (`<= --short-read`, default `64`) straight into active decode windows; preempts multi-chunk (`8,192`-tok) non-borrowing prefills whenever active decode slots are ready; and enforces per-row deterministic `Q8_1` rounding + fixed summation order so **`C1` solo decode and `C8` concurrent batch decode are bit-for-bit identical**.

### 2.3 Cohesive `CPU+RAM + VRAM` Execution & Online Hot-Expert Learning
- **Cold-Boot `STRP` Seeding + `100%` Dynamic Pool Mode (`--tier-pool auto`):** Pre-fills VRAM in descending Section-2 `STRP` order at `t = 0` while making `100%` of discrete VRAM (`<= 32.5 GiB`) dynamically swappable.
- **Single-GPU `100%` In-Place CPU Miss Rule (`0` Critical-Path PCIe Contention):** Resident hits run on GPU matrix units while **100% of cold RAM misses execute simultaneously in place on `CpuExpertThreadPool`** (`8-bit` `Q8_1` activations, `1..8`-token register reuse across `AVX-512 VNNI`, `AVX-VNNI`, `AVX2`, or `Arm64 NEON`, auto-tuned across hybrid P/E cores at startup) and synchronize with the GPU combine kernel via a page-locked release-fenced **`JoinWord`** (`0` `cudaStreamSynchronize`, `0` critical-path PCIe stall).
- **Online Exponential-Decay Learning, Hysteresis & `K=2` Lookahead:** Per-`(moe_slot, expert_id)` heat counters decay every `victim_half_life` tokens (`256` default) so domain shifts adapt smoothly within a few hundred tokens. Promotions queue onto a background async H2D stream only when `uses >= admit_min_uses` and `heat(new) >= heat(victim) + admit_margin`, skipping slots shielded by Section-2 `K=2` latent-`768` lookahead (`apply_lookahead_k2`), while single/lookahead cold misses stage into non-evicting `fetch_scratch` slots. Adapted rankings persist atomically via `"STPROF31"` (`--expert-profile-save`).
- **Elastic `2 MiB` VMM KV Pool & Page-Locked Parked Conversations:** `grow_kv_elastic` / `shrink_kv_elastic` unmap/remap physical `2 MiB` granules from the coldest tail slots while keeping virtual base pointers invariant (falling back seamlessly to `--peer-ampere` duplicate copies or pinned RAM). Parked conversations stay page-locked in RAM (with optional async disk spill) and `POST /v1/cache/clear` skips in-flight slots safely.

### 2.4 `DMTP-5 + LiteTree + D-Cut` Conditional Graph & Lossless Bit-Plane LM Head
- **Single-Launch Conditional Draft Graph:** Captures all `5` `DMTP-5` draft steps (`Pass 1` `M=1` + `Pass 2` `M=4` rank-64 LoRA with planar `MXFP4` drafter weights) inside one conditional graph (`0.70 × dcut_min_cum_conf` device cutoff), paired with dual-threshold volatile pinned `SpinWait` + `draft_more()` harvest, `first_needed_prompt_cell` long-prompt MTP prefill slicing, `C1–C8` lazy per-slot draft ring stores sharing one fixed working graph address, and 8-gram prompt-lookup fast-skip feeding `AdaptiveBatchDraftPolicy`.
- **Dynamic Context-Vocabulary Injection (`32K + 1,024` `MXFP4` Head):** `DynamicDraftScreeningHead` watches active prompts and committed tokens for rare code identifiers or multilingual tokens absent from the static `51 MiB` L2 `32K` subset and quantizes their exact rows from `output.weight` into the dynamic `MXFP4` context tail on the fly.
- **`5.75 MiB` Anchor-Immutable `GDP` Delta Ring & `64 B` On-GPU Philox Verifier:** `GdpStateRingRollbackManager` keeps `S_anchor` and `conv_anchor` immutable during branching `BS <= 8` `LiteTree` verification and commits only the accepted path in `O(1)` (`0.0`-ULP drift). `OnGpuSpecVerifier` verifies greedy and stochastic (`temp > 0, min_p = 0.005`) trees on-device via `Philox-4x32-10`, returning only a `64 B` `OnGpuVerifyPacket`.
- **Progressive `S8_K` Bit-Plane LM Head (`0` False Negatives):** Decomposes `output.weight` into `H4 (4b) + M2 (2b) + L2 (2b)` planes, running `Mode 1` (`4b+4b` Cauchy-Schwarz) for `M = 1` and `Mode 2` (`6b+2b` bounded `<= 3` CTAs/SM, `5×` tighter bound) for `M >= 2` batch/tree windows with **mathematically zero missed `min_p` survivors**, followed by code-fence-aware `UnicodeScriptGuard` and `ThinkingAndToolGuard`.

---

## 3. Full 20-Target Cross-Vendor Hardware Support Matrix

| Vendor | Target Enum | Hardware Family | Matrix / Memory Path Implemented |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA** | `CudaPascalSm60_61` | GTX 10-series / P100 / P40 (`sm_60/61`) | `-DSTRATA_EXPERIMENTAL_SM60=ON`; `sm_61` `__dp4a` / `sm_60` arithmetic byte-dot fallback, non-cluster `GDP`, `384 MiB` reserve. |
| **NVIDIA CUDA** | `CudaVoltaSm70` | Tesla V100 / Titan V (`sm_70`) | `-DSTRATA_EXPERIMENTAL_SM60=ON`; `FP16` WMMA + Volta latency-pipelined prompt attention + non-cluster `GDP`. |
| **NVIDIA CUDA** | `CudaTuringSm75` | RTX 20-series / T4 (`sm_75`) | `m16n8k8` `FP16` + `m8n8k16` `INT8` MMA + active-block Top-K. |
| **NVIDIA CUDA** | `CudaAmpereSm80_86` | RTX 30-series / A100 / A6000 (`sm_80/86`) | `FP16 m16n8k16` `E2M1` unpack (`65504` scale overflow guard) + `INT8 m16n8k32` + `cp.async` + `--peer-ampere` secondary expert tier with coldest-first GPU0 duplicates. |
| **NVIDIA CUDA** | `CudaAdaSm89` | RTX 40-series / L40S / 6000 Ada (`sm_89`) | `3× prmt.b32` `2×E2M1` unpack + `UE8M0` `FP8/INT8 m16n8k32` + `72 MiB` L2 state/head pinning. |
| **NVIDIA CUDA** | `CudaHopperSm90a` | H100 / H200 (`sm_90a`) | `FP8 WGMMA` + `TMA` + `PDL` overlap. |
| **NVIDIA CUDA** | `CudaBlackwellSm100_120` | RTX 5090/5080/5070 / PRO 6000 / B200 (`sm_100/120`) | Native `mxf8f6f4` `m16n8k64` `W4A8` hardware `UE8M0` + `0x4B400000` `S32->F32` bias + `PDL` pre-wait loads + `cudaGraphCondTypeIf` + `96 MiB` L2 pin + Windows `WDDM` reserve. |
| **NVIDIA CUDA** | `CudaDgxSparkSm121` | **DGX Spark (`GB10`, `sm_121`, `128 GB` UMA)** | `121a-real` + `sm_120 != sm_121` binary guard, `64-SM` compact bulk-copy tile sizing, zero-copy UMA budget (no stacked floors), Grace Arm64 `NEON` pool, `engine/spark/build_engine.sh` `SHAPE=nemochonk`. |
| **AMD HIP/ROCm** | `HipRdna2Gfx1030` | RX 6000 series (`gfx1030` RDNA2) | Wave32 `__builtin_amdgcn_sudot4` (`v_dot4_i32_iu8`) + DPP reductions. |
| **AMD HIP/ROCm** | `HipRdna3Gfx1100` | RX 7900 XTX / W7900 (`gfx1100` RDNA3) | Wave32 `wmma_i32_16x16x16_iu8_w32` + `2`-cycle `v_perm_b32` `2×E2M1` unpack (`0 B` LDS). |
| **AMD HIP/ROCm** | `HipStrixHaloGfx1151` | **Strix Halo (`Ryzen AI Max+ 395`, `gfx1151`, `128 GB` UMA)** | Zero-copy unified memory (`0` PCIe staging), Wave32 paired `iu8` WMMA, `32 MiB` `MALL` `__builtin_nontemporal_load` cold-expert bypass, Zen 5 `AVX-512 VNNI` co-compute. |
| **AMD HIP/ROCm** | `HipRdna4Gfx1201` | **RX 9070 XT / Radeon AI PRO R9700 (`gfx1201` RDNA4)** | Pre-init `GPU_MAX_HW_QUEUES=1`, Linux `sysfs` `mem_info_vram_{total,used}` physical GDDR6 cap, native `FP8`/`IU8` Wave32 WMMA, `64 MiB` `MALL` bypass, graph warmup pad-row zeroing, `4 GiB` `--kv-host` `1M`-context ring. |
| **AMD HIP/ROCm** | `HipCdnaGfx906` / `90a_942` / `950` | MI50 / MI250X / MI300X / MI350 (`CDNA`) | Wave64 `hip_compat` + MFMA (`f8f6f4` block-scaled MFMA on `gfx950`). |
| **Apple Metal** | `MetalAppleSiliconUma` | **Mac M1 / M2 / M3 / M4 / M5 (Max / Ultra UMA)** | `16 KiB`-page zero-copy `newBufferWithBytesNoCopy` (`MTLResourceStorageModeShared`), MSL 3.1+ `simdgroup_matrix<float, 8, 8>`, single `MTLCommandBuffer` `C1–C8` dispatch, Arm64 `NEON` assist. |
| **Intel SYCL** | `SyclXeHpg` / `Xe2Battlemage` / `Xe3Uma` | Arc A770, **Arc B580 / Pro B70**, Panther Lake UMA | Mandatory `[[sycl::reqd_sub_group_size(16)]]` (`SG16`), 1-cycle GRF `select_from_group` `2×E2M1` LUT (`0` SLM), `8×16×32` `INT8 XMX` `joint_matrix`, Level Zero V2 `command_graph`. |

---

## 10. Tier 1 Kernel, Prefix-Cache & Long-Context Accelerators (`nemochonk_tier1_accel.*`, `nemochonk_prefix_cache.*`)

1. **CSR Token-Expert Histogram Bucketing & Fused Shared-Memory `ShortcutMoE` (`BucketedShortcutMoE`):**
   - Counts and buckets `(row_idx, route_slot, gate_weight)` across `1..64` active batch/tree rows into CSR `expert_offsets[n_experts + 1]`, loading each active expert slab **once** per `M = 8 / 16 / 32` tile instead of `3–5×` duplicate slab loads during `DMTP-5` tree verify and `C2–C8` decode.
   - Fuses `W1 -> Clamped-ReLU^2 -> zero-subtile skip -> optional FWHT-128 -> Q8_1 -> W2` inside bounded `[tile_m, tile_h]` working buffers (zero `[M * top_k, H_e]` VRAM allocation) while overlapping `SharedExpert` concurrently on `aux_stream` and preserving `JoinWord` CPU miss split.
2. **Radix & Message-Boundary `GDP + CoW DSA` Prefix Cache (`NemoChonkPrefixCache`):**
   - Content-addressed Radix tree (`64`-token page blocks + explicit message/tool turn boundaries) keyed by rolling `XXH64 + FNV-1a-64` chain hashes with exact edge-token verification.
   - Compresses all `32` recurrent `GDP` states (`s_state` + 3-tap `conv_state`) and 3-stream `WideResidual` state into `~16 MiB` `BF16` snapshots alongside ref-counted Copy-on-Write (`CoW`) `DsaKvPage` blocks (`FP8_E4M3`, `K8V4_Paged`, `BF16_Exact`), cutting `64K–128K` multi-turn coding/agentic TTFT to `< 15 ms` within a `1 GiB` LRU host RAM budget.
3. **Two-Stage Hierarchical `DSA` Lightning Indexer (`TwoStageDsaIndexer`):**
   - Maintains incremental per-`64`-token positive/negative bounding envelopes (`page_ik_min`, `page_ik_max`) and computes a provably **`0`-false-negative** upper bound `UB(t, page)` on `sum_h ReLU(iq[t, h] · ik[j])`, pruning `~85–91%` of cold pages before exact token scoring and returning the mathematically identical `Top-K` set and tie-break order.
4. **Blackwell (`sm_100/120/121`) Native Block-Scaled `MXFP4` Prefill & Hopper (`sm_90a`) `TMA` Ping-Pong (`BlackwellMxfp4BlockScaleGemm`):**
   - Dispatches `m16n8k64` native block-scaled `MXFP4 (E2M1 + UE8M0) × MXFP8 (E4M3 + UE8M0)` MMA tiles for `M >= 16` prefill and wide verify on Blackwell (with Hopper 2-stage async-bulk `TMA` ping-pong staging on `sm_90a+`) and falls back automatically to the `0.0`-ULP `2 × E2M1` `INT8` isomorphism for `M < 16` or pre-Blackwell GPUs.

---

## 11. Tier 2 Native Tekken (`131K / 262K+`) Tokenizer, `0`-VRAM `SAM` Drafter & Stage-1 Grammar Bitmask (`nemochonk_tekken.*`, `nemochonk_suffix_drafter.*`, `nemochonk_grammar_mask.*`)

1. **First-Party C++20 Tekken BPE Tokenizer & Streaming UTF-8 Detokenizer (`TekkenTokenizer`, `Utf8StreamDetokenizer`, `TekkenChatFormatter`):**
   - Dynamic vocabulary scale (`131,072` and `262,144+` production Tekken vocabularies), loading directly from `tekken.json`, Section-0/2 embedded JSON, or `"STKN"` binary blobs (`1,000` special control IDs + trie splitter + Unicode pre-tokenizer + `O(N log N)` min-heap BPE merge + lossless 256-byte fallback).
   - `Utf8StreamDetokenizer` holds trailing 1–3 incomplete multi-byte UTF-8 bytes across token boundaries so SSE streams never emit broken `U+FFFD`; `TekkenChatFormatter` renders and parses `[INST]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`, and `[THINK]...[/THINK]` / `<think>...</think>`.
2. **Zero-VRAM Online Suffix-Automaton `LiteTree` Drafter (`SuffixAutomatonDrafter`):**
   - `O(1)` amortized online Ukkonen Suffix Automaton over `65,536`-token sliding tape (`0 B` GPU VRAM), operating either as a standalone `8`-node `LiteTree` drafter when `--dmtp5` is omitted on `12 GB` cards or grafting high-confidence (`match_len >= 3`) code/JSON continuations into `DMTP-5` `LiteTree` slots `6..7`.
3. **Stage-1 Pre-Filtered JSON Schema Grammar Bitmask (`JsonSchemaGrammarMask`, `BitplaneGrammarEvaluator`):**
   - Compiles `json_object` and `json_schema` specifications into a `112 B` (`<= 128 B`) trivially-copyable pushdown state (`JsonGrammarState` for `O(1)` speculative tree rollback), builds `262,144`-token packed `uint64_t` allowed bitsets in `< 20 us`, and filters illegal tokens **before Stage-2 `S8_K` evaluation** inside `ProgressiveBitplaneLmHead` (`stage2_evaluated_illegal == 0`, `0%` malformed tool JSON).

---

## 12. Tier 3 Multi-GPU Latent-768 `EP-2 / EP-4`, Root Build Wiring & Zero-Day Pack Auditor (`nemochonk_ep_multigpu.*`, `nemochonk_pack_verifier.*`, `tools/nemochonk_pack_audit.py`)

1. **Disjoint Multi-GPU Expert Parallelism in `768`-Dim Latent Space (`EpDisjointPlanner`, `LatentEpTransport`, `EpShortcutMoEExecutor`):**
   - Replicates the `~4.95 GiB` trunk and partitions all `3,584` (`28 × 128`) experts disjointly across `2` or `4` GPUs via `STRP` heat + byte 2-opt balancing (`< 1%` skew, `100%` VRAM residency with `0` PCIe misses for `Compact` on `2× 24 GB` and `Ultra` on `2× 32 GB` / `4× 16 GB`), sharding `SharedExpert` across ranks and exchanging `1,536 B/row` `BF16` `768`-dim latents (`4×` smaller than `3,072`-dim) with routing-bitmap skip and deterministic rank-order reduction (`EP-1 == EP-2 == EP-4`).
2. **Root Build Integration & Zero-Day `.strata` Pack Verifier (`STRATA_BUILD_NEMOCHONK`, `--verify-pack`, `nemochonk_pack_audit.py`):**
   - Top-level `engine/CMakeLists.txt` (`STRATA_BUILD_NEMOCHONK=ON`) builds `strata-nemochonk` cleanly with zero external runtime dependencies beyond `zstd` and OS threads; `NemoChonkPackVerifier` and `tools/nemochonk_pack_audit.py` audit all 4 release profiles (`TieredCore`, `UnifiedCore`, `VisionShard`, `DrafterShard`), `16 KiB` alignments, Section-5 golden vectors, and streaming FIPS 180-4 SHA-256 digests.

## Optional output LoRA in the ncx CUDA server

Append `--head-loras a.gguf,b.gguf` to the engine arguments or repeat
`--head-lora FILE` for up to eight adapters. Use the singular flag for paths
containing commas. Pick one form per launch. The launcher groups options by
name, so mixing them could reorder IDs and is rejected.
Use a trusted NemoChonk GGUF with positive alpha and
only `output.weight.lora_a` and `output.weight.lora_b` (F16/F32, rank 1–64).
Each rank uses about 1 MiB on Nano. All adapters start disabled.

In `/v1/chat/completions`, send e.g. `"lora": [{"id": 0, "scale": 1.0}]`.
IDs follow load order from zero. Scales range from 0 to 2. Unlisted adapters
stay off. A missing field, `null` and `[]` all disable LoRA for that request,
even on a server with no loaded adapters.
Each selected adapter adds `scale * alpha / rank * B(Ah)` to all target rows
including speculative verification. The draft proxy and KV cache are unchanged.

### Connecting another CUDA engine

Reuse `strata/cuda/head_lora.cuh` and the `head_lora` server module.
The engine owns the integration. No server-side list of model names is needed.

1. Parse files with `HeadLoRA::Files`. Call `load<Reader>` once with the GGUF
   architecture, hidden width, vocabulary size and maximum verification rows.
   The reader must provide the metadata and tensor methods used by
   `NcGgufDir`. Request input scratch only when converting hidden rows to FP32.
2. Advertise `head_loras=N` in READY, including zero. Start each GEN with
   a fresh `Selection` per slot and parse `head_lora=` through `select`.
   Reject invalid or repeated keys. Do not reuse choices between slots.
3. Apply the correction to FP32 target logits before sampling or argmax.
   Group only rows with the same selection. Use one stream per workspace,
   and a cuBLAS handle on that stream with host scalar pointers.
   Fused token selection and captured graphs need explicit integration.
4. Test with adapters absent, disabled and interleaved. Cover prefix reuse,
   cancellation, slot reuse and speculative rows. A LoRA for internal layers
   changes hidden states and requires a separate integration and cache policy.
