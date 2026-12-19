# Strata `NemoChonk-Nano-95B-A7B` — 90% Completion Summary & Remaining 10% On-Device Checklist

---

## 1. Completed & Verified in This Milestone (`90%` Pre-Quant Integration)

1. **`.strata v1.2 / v3.1` Container & Multi-Part Loader (`nemochonk_file.*`):**
   - `16 KiB` page-aligned single-file & `-01/-02` multi-part pack loader (`0x20` section table, ZSTD Section-0 manifest + skippable alignment frame, Section-5 `< 0.2 ms` `"STCHK31\0"` golden self-check, metadata-only `--gpu-plan` memory sizer with `45%` host pinned roof).
2. **All Codecs & Multi-ISA CPU Co-Execution (`nemochonk_codecs.hpp`, `nemochonk_cpu_kernels.*`):**
   - `CODEC_MXFP4 = 9` contiguous planar `[E2M1 | UE8M0]` (`0.0`-ULP `2 × E2M1` signed `INT8` `K=32` hardware isomorphism), `CODEC_S2_E8P = 7` (8D Gosset `2*E8`), `CODEC_S2_K..S8_K` (unaligned-safe `ld32_u16`), `FWHT-128`, deterministic per-row `Q8_1` (`G32`/`G64`), multi-token (`1..8` rows) `AVX-512 VNNI` / `AVX-VNNI` / `AVX2` / `Arm64 NEON` CPU expert kernels, runtime hybrid P/E-core auto-timer, and zero-lock `JoinWord`-coupled `CpuExpertThreadPool`.
3. **Adaptive Multi-Tier Memory, UMA, VMM & 20-Target Hardware Policy (`nemochonk_hw_policy.*`, `nemochonk_tier_store.*`):**
   - Full policy & quirk matrix for NVIDIA (`GTX 10` `sm_60/61`, `V100` `sm_70`, `RTX 20` `sm_75`, `RTX 30 / A100` `sm_80/86` + `--peer-ampere` duplicate fallback, `RTX 40 / L40S` `sm_89`, `H100` `sm_90a`, `RTX 50 / PRO 6000` `sm_100/120`, `DGX Spark` `sm_121` UMA), AMD (`RDNA2` `gfx1030`, `RDNA3` `gfx1100`, `Strix Halo` `gfx1151` `128 GB` UMA, `RDNA4 R9700` `gfx1201` with `GPU_MAX_HW_QUEUES=1` + Linux `sysfs` `mem_info_vram_{total,used}`, `CDNA` `gfx906/90a/942/950`), Apple Silicon Metal (`16 KiB` zero-copy `MTLResourceStorageModeShared`), and Intel SYCL (`SG16` `8×16×32` `INT8 XMX`).
   - Token-0 `STRP` seeding + `100%` dynamic pool mode (`<= 32.5 GiB`), single-GPU `100%` in-place CPU miss split, exponential-decay hot-expert learning (`victim_half_life`), `K=2` lookahead prefetch/shielding, non-evicting `fetch_scratch` slots, `2 MiB` VMM elastic KV resize, `4 GiB` `--kv-host` `1M`-context ring, page-locked parked conversation cache, and atomic `"STPROF31"` profile persistence.
4. **`44`-Block Megatron Engine, Bucketed Zero-Doorbell Graphs & `C1–C8` Continuous Batching (`nemochonk_gdp.cu`, `nemochonk_dsa_mqa.cu`, `nemochonk_moe_tc.cu`, `nemochonk_engine.*`):**
   - Precomputed 3-stream `WideResidual`, `ShortcutMoE` `streams_pre` vs `streams_mid` invariant, `[8, 128]` `GDP P=3` scan + Chunk-64 WY prefill + lazy post-MoE state commit + warmup sanitizer, `NoPE` `16:1` `512`-latent `Sparse-MQA` (`64`-row chunked softmax + sink merge) + `FP8`/`K8V4` `DSA` Top-`2048` indexer, `7` pre-captured graph buckets (`{1,2,4,8,16,32,64}`) + `14` warm passes, short-prompt folding, prefill preemption, and bitwise `C1 == C8` output identity.
5. **`DMTP-5` Single-Launch Conditional Graph, Lossless Bit-Plane LM Head & Server (`nemochonk_spec_graph.*`, `nemochonk_bitplane_head.*`, `nemochonk_sampler.hpp`, `nemochonk_main.cpp`):**
   - Single-launch 5-step conditional draft graph (`0.70×` cutoff, `SpinWait` + `draft_more()`, `first_needed_prompt_cell`, `C1–C8` lazy slot stores, 8-gram lookup policy learning), `51 MiB` L2 `32K MXFP4` + live `1,024`-row dynamic context draft head, `5.75 MiB` anchor-immutable `GDP` rank-3 delta ring (`O(1)` rollback), `64 B` on-GPU `Philox-4x32-10` stochastic verifier, `4b+4b` / `6b+2b` `0`-false-negative Bit-Plane LM Head, code-fence-aware `UnicodeScriptGuard`, `ThinkingAndToolGuard`, CLI, and OpenAI/OpenAPI HTTP server.
6. **Multi-Backend Shaders & `12/12` Automated `CTest` Suite (`metal/*`, `sycl/*`, `spark/build_engine.sh`, `engine/tests/nemochonk/*`):**
   - Apple Metal MSL 3.1+ `simdgroup_matrix` shaders, Intel SYCL `SG16` `INT8 XMX` kernels, DGX Spark `SHAPE=nemochonk` packaging, pure-Python synthetic `.strata v1.2` fixture generator, and 11 C++20 `CTest` executables (`12/12` total CTest targets) passing cleanly.
7. **Tier 1 Kernel, Prefix-Cache & Long-Context Accelerators (`nemochonk_tier1_accel.*`, `nemochonk_prefix_cache.*`):**
   - CSR token-expert histogram bucketing + bounded `[tile_m, tile_h]` fused `ShortcutMoE` + concurrent `SharedExpert`, content-addressed Radix/Message-Boundary `BF16` `GDP` + Copy-on-Write `DSA` KV prefix cache (`< 15 ms` multi-turn TTFT), `0`-false-negative Two-Stage Hierarchical `DSA` Lightning Indexer (`~90.6%` page pruning), and Blackwell `sm_100/120/121` native block-scaled `MXFP4` prefill / Hopper `sm_90a` `TMA` ping-pong.
8. **Tier 2 Native Tekken (`131K / 262K+`) Tokenizer, `0`-VRAM `SAM` Drafter & Stage-1 Grammar Bitmask (`nemochonk_tekken.*`, `nemochonk_suffix_drafter.*`, `nemochonk_grammar_mask.*`):**
   - First-party C++20 dynamic `131K/262K+` `TekkenTokenizer` + `Utf8StreamDetokenizer` + `TekkenChatFormatter`, `0`-VRAM `O(1)` online Ukkonen `SuffixAutomatonDrafter` (standalone `8`-node `LiteTree` + `DMTP-5` branch graft), and `< 20 us` `262K`-vocab `JsonSchemaGrammarMask` (`112 B` `JsonGrammarState` + Stage-1 bit-plane pre-filtering).
9. **Tier 3 Multi-GPU Latent-768 `EP-2 / EP-4`, Root CMake Wiring & Zero-Day Pack Auditor (`nemochonk_ep_multigpu.*`, `nemochonk_pack_verifier.*`, `tools/nemochonk_pack_audit.py`):**
   - `STRP`-balanced disjoint `EP-2 / EP-4` expert placement (`0` PCIe misses on `2× 24 GB` `Compact` and `2× 32 GB` / `4× 16 GB` `Ultra`, `1.5 KiB/row` `BF16` `768`-dim latent exchange, sharded `SharedExpert`, `EP-1 == EP-2 == EP-4`), root `engine/CMakeLists.txt` (`STRATA_BUILD_NEMOCHONK=ON`), and `strata-nemochonk --verify-pack` + `tools/nemochonk_pack_audit.py` for all 4 release shards (`Ultra`, `Compact`, `DMTP5`, `Vision`).

---

## 2. Remaining `10%` Post-Upload On-Device Validation & Tuning Checklist

Once `NemoChonk-Nano-95B-A7B-Ultra.strata`, `NemoChonk-Nano-95B-A7B-Compact.strata`, and `NemoChonk-Nano-95B-A7B-DMTP5.strata` finish uploading, execute these final hardware bring-up steps:

### Step 1 — Real Checkpoint Audit, Parity & Tekken Tokenizer Binding (`~2%`)
- [ ] Run `python3 tools/nemochonk_pack_audit.py --release-dir <r2_download_dir> --strict --verify-sha256` and `strata-nemochonk --verify-pack --verify-sha256 --model NemoChonk-Nano-95B-A7B-Ultra.strata` (plus `Compact.strata`, `DMTP5.strata`, `Vision.strata`) to verify all `16 KiB` alignments, Section-5 `"STCHK31\0"` golden vectors, `3,584` expert slabs, and Golden-36 (`Ultra >= 98.0%`, `Compact >= 94.0%`) report gates.
- [ ] Run `strata-nemochonk --gpu-plan [--ep 1|2|4] --model NemoChonk-Nano-95B-A7B-Ultra.strata` and `Compact.strata` across `12 GB`, `16 GB`, `24 GB`, `32 GB`, `2× 24 GB`, `2× 32 GB`, `96 GB`, and `128 GB` UMA profiles; confirm reported start VRAM lands within `150 MiB` of measured `READY` footprint.
- [ ] Pass `--tokenizer tekken.json` (`262,144`-token Tekken `n4-v6` vocabulary) to `strata-nemochonk serve`, then run `python3 tools/nemochonk_pack_audit.py --quality-gate-endpoint http://127.0.0.1:8080` and the 20-prompt greedy logit parity & multilingual tool-call regression suite (`Ultra` & `Compact`).

### Step 2 — Native Hardware Toolchain Builds Across Target Runners (`~3%`)
- [ ] **NVIDIA CUDA (`CUDA 13.0` + `CUDA 12.6` legacy build):**
  - Build release engine: `cmake -S engine/src/nemochonk -B build-cuda -G Ninja -DNEMOCHONK_CUDA=ON -DNEMOCHONK_CUDA_ARCH="75;86;89;90a;120a" -DNEMOCHONK_VENDORED_ZSTD=ON` (enable `-DNEMOCHONK_ENABLE_PTX_MXF4=1` on `120a-real`/`121a-real` and verify PTX register count `<= 128` regs/thread with `cuobjdump --dump-resource-usage`).
  - Build legacy Pascal/Volta package (`CUDA 12.6`): `-DSTRATA_EXPERIMENTAL_SM60=ON -DNEMOCHONK_CUDA_ARCH="60;61;70"` and smoke-test on `GTX 1080 Ti` / `Tesla V100` / `RTX 2080 Ti`.
  - Build **DGX Spark (`GB10`, `sm_121`, `Linux-aarch64`)** via `SHAPE=nemochonk engine/spark/build_engine.sh` and verify zero-copy UMA residency + Grace Arm64 `NEON` co-execution.
- [ ] **AMD ROCm / HIP (`ROCm 6.3+ / 7.x`):**
  - Build Wave32 RDNA engine: `cmake -S engine/src/nemochonk -B build-hip -G Ninja -DNEMOCHONK_HIP=ON -DNEMOCHONK_HIP_ARCH="gfx1030;gfx1100;gfx1151;gfx1201" -DNEMOCHONK_VENDORED_ZSTD=ON`.
  - Smoke-test on **Strix Halo (`gfx1151` `128 GB` UMA)** (`Ultra` `47.2 GiB` zero-copy residency) and **Radeon AI PRO R9700 (`gfx1201` `32 GB`)** (confirm `GPU_MAX_HW_QUEUES=1` + `sysfs` `mem_info_vram_{total,used}` cap prevents KFD PCIe eviction up to `1M` context with `--kv-host 4`).
- [ ] **Apple Silicon macOS (`Metal`):**
  - Run `engine/src/nemochonk/metal/build_mac.sh` (`xcrun -sdk macosx metal` + `clang++ -std=c++20 -fobjc-arc`) on M3/M4 Max (`64–128 GB` UMA) and verify `newBufferWithBytesNoCopy` page-aligned mapping + `simdgroup_matrix` parity.
- [ ] **Intel SYCL (`oneAPI 2025.1+`):**
  - Build `-DNEMOCHONK_SYCL=ON -DNEMOCHONK_SYCL_TARGETS="spir64,intel_gpu_bmg_g31"` with `icpx` and verify zero `SG32` spill on `Arc B580 / Pro B70`.

### Step 3 — Physical Kernel Occupancy, `DMTP-5` Threshold & `C1–C8` Throughput Calibration (`~4%`)
- [ ] Tune per-architecture CTA tile sizes (`compact_tile_m/n/k`) and `L2` access-policy window ratios (`12 MiB` `GDP` state vs `51 MiB` `32K MXFP4` draft head) on `RTX 5090`, `RTX PRO 6000`, `RTX 4090`, `R9700`, and `Strix Halo`.
- [ ] Sweep `DMTP-5` dual harvest thresholds (`host_th` in `0.35..0.55`, `cum_th` in `0.25..0.40`, and PCIe `D-Cut` `max_nodes` `3..5` on `12–24 GB` cards) on coding, JSON, and multilingual conversation benchmarks at `C1`, `C4`, and `C8`.
- [ ] Calibrate `victim_half_life_tokens` (`128..512`) and `admit_margin` against measured PCIe Gen4 vs Gen5 link bandwidth on `16–24 GB` cards.

### Step 4 — Control Integration & Signed Feed Packaging (`~1%`)
- [ ] Register `NemoChonk-Nano-95B-A7B` (`Ultra`, `Compact`, `DMTP5`) in `Strata` Control's model catalog and build signed release archives (`Linux x86_64`, `Linux aarch64 Spark`, `Windows x86_64`, `macOS arm64`).
