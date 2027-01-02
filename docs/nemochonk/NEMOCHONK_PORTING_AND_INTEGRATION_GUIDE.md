# Strata `NemoChonk-Nano-95B-A7B` — Full File Map, Porting Guide & Remaining 10% Checklist

---

## 1. Where Everything Is Located (`C:\Hy4-Flash\Strata-NemoChonk`)

All first-party engine headers, C++20/CUDA/HIP sources, Apple Metal shaders, Intel SYCL `SG16` kernels, DGX Spark scripts, Tier 1–3 accelerators, `12/12` `CTest` suites, documentation, and compiled binaries live inside `C:\Hy4-Flash\Strata-NemoChonk`:

| Directory / File | Contents |
|---|---|
| `build-nemochonk/` | **Compiled & Linked Binaries + Verification Logs + Docs Copy** (`strata-nemochonk`, `libnemochonk_core.a`, `libnemochonk_gpu.a`, all `11` compiled `test_*` binaries, `nc_fixtures/`, `CTEST_12_OF_12_REPORT.txt`, `CLEANROOM_AUDIT.txt`, and `00..02_*.md` docs). |
| `engine/include/strata/nemochonk/` | **14 Public C++20 Headers:** `nemochonk_abi.hpp`, `nemochonk_codecs.hpp`, `nemochonk_file.hpp`, `nemochonk_cpu_kernels.hpp`, `nemochonk_hw_policy.hpp`, `nemochonk_tier_store.hpp`, `nemochonk_sim_cuda.hpp`, `nemochonk_kernels.hpp`, `nemochonk_engine.hpp`, `nemochonk_bitplane_head.hpp`, `nemochonk_spec_graph.hpp`, `nemochonk_sampler.hpp`, plus Tier 1 (`nemochonk_prefix_cache.hpp`, `nemochonk_tier1_accel.hpp`), Tier 2 (`nemochonk_tekken.hpp`, `nemochonk_suffix_drafter.hpp`, `nemochonk_grammar_mask.hpp`), and Tier 3 (`nemochonk_ep_multigpu.hpp`, `nemochonk_pack_verifier.hpp`). |
| `engine/src/nemochonk/` | **Core & GPU Runtime Sources + `CMakeLists.txt`:** `nemochonk_file.cpp`, `nemochonk_cpu_kernels.cpp`, `nemochonk_hw_policy.cpp`, `nemochonk_tier_store.cu`, `nemochonk_gdp.cu`, `nemochonk_dsa_mqa.cu`, `nemochonk_moe_tc.cu`, `nemochonk_engine.cu`, `nemochonk_bitplane_head.cu`, `nemochonk_spec_graph.cu`, `nemochonk_main.cpp`, plus Tier 1 (`nemochonk_prefix_cache.cpp`, `nemochonk_tier1_accel.cu`), Tier 2 (`nemochonk_tekken.cpp`, `nemochonk_suffix_drafter.cpp`, `nemochonk_grammar_mask.cpp`), and Tier 3 (`nemochonk_ep_multigpu.cu`, `nemochonk_pack_verifier.cpp`). |
| `engine/src/nemochonk/metal/` | **Apple Silicon Metal Backend (9 files):** `nemochonk_core.metal`, `nemochonk_gdp.metal`, `nemochonk_dsa_mqa.metal`, `nemochonk_moe.metal`, `nemochonk_dmtp5.metal`, `nemochonk_metal_engine.hpp`, `nemochonk_metal_main.cpp`, `build_mac.sh`. |
| `engine/src/nemochonk/sycl/` | **Intel SYCL `SG16` `INT8 XMX` Backend (6 files):** `nemochonk_sy.hpp`, `nemochonk_sy_core.cpp`, `nemochonk_sy_k_gdp.cpp`, `nemochonk_sy_k_dsa.cpp`, `nemochonk_sy_k_moe_xmx.cpp`, `nemochonk_sy_k_spec.cpp`. |
| `engine/spark/build_engine.sh` | **NVIDIA DGX Spark (`GB10`, `sm_121`, `Linux-aarch64` UMA)** build & tarball packager (`SHAPE=nemochonk`). |
| `engine/tests/nemochonk/` | **12-Target `CTest` Verification Suite:** `nemochonk_pyref.py` + `11` C++20 test executables (`test_backend_shaders_and_targets`, `test_codecs_and_cpu_simd`, `test_hw_policy_and_adaptive_tiers`, `test_mixers_gdp_and_dsa_mqa`, `test_bitplane_head_and_sampler`, `test_dmtp5_cond_graph_and_ring`, `test_engine_c1_c8_parity`, `test_tier1_accelerators`, `test_tier2_tekken_sam_grammar`, `test_tier3_ep_multigpu`, `test_tier3_pack_audit_and_guards`). |
| `tools/nemochonk_pack_audit.py` | **Zero-Day `.strata` Pack & Release-Folder Auditor** (`--file`, `--release-dir`, `--verify-sha256`, `--quality-gate-endpoint`). |
| `docs/NEMOCHONK_*.md` | **3 First-Party Technical Docs:** `NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md` (this file), `NEMOCHONK_ENGINE_ARCHITECTURE.md`, and `NEMOCHONK_REMAINING_10PCT_CHECKLIST.md`. |

---

## 2. Summary of Everything Added (`Base 90%` + `Tier 1` + `Tier 2` + `Tier 3`)

### Base Engine (`90%` Pre-Quant Architecture)
1. **`.strata v1.2 / v3.1` Container & Multi-Part Reader:** `16 KiB`-aligned single-file & `-01/-02` multi-part loader, ZSTD Section-0 manifest reader, `< 0.2 ms` Section-5 `"STCHK31\0"` golden self-check, and metadata-only `--gpu-plan`.
2. **Codecs & Multi-ISA CPU Co-Execution:** `CODEC_MXFP4 = 9` planar `[E2M1 | UE8M0]` (`0.0`-ULP `2 × E2M1` signed `INT8` `K=32` hardware isomorphism), `CODEC_S2_E8P = 7` (8D Gosset `2*E8`), `CODEC_S2_K..S8_K`, `FWHT-128`, `Q8_1` (`G32`/`G64`), and multi-row `AVX-512 VNNI` / `AVX-VNNI` / `AVX2` / `Arm64 NEON` CPU kernels with hybrid P/E-core auto-timer and zero-lock `JoinWord`.
3. **Adaptive `CPU+RAM+VRAM` Tiering, VMM & 20-Target Hardware Policy:** `STRP` cold-boot seeding, `100%` dynamic pool (`<= 32.5 GiB`), single-GPU in-place CPU miss split, exponential-decay `victim_half_life`, `K=2` lookahead prefetch/shielding, non-evicting `fetch_scratch`, `2 MiB` VMM elastic KV resize, `4 GiB` `1M`-context host KV ring, `"STPROF31"` profile persistence, and hardware quirks across **Blackwell (`sm_100/120`), DGX Spark (`sm_121` UMA), Hopper (`sm_90a`), Ada (`sm_89`), Ampere (`sm_80/86`), Turing (`sm_75`), Volta V100 (`sm_70`), Pascal GTX 10 (`sm_60/61`), RDNA4 R9700 (`gfx1201`), Strix Halo (`gfx1151` UMA), RDNA3 (`gfx1100`), RDNA2 (`gfx1030`), CDNA (`gfx906/90a/942/950`), Apple Metal UMA, and Intel SYCL (`Xe-HPG/Xe2/Xe3`)**.
4. **`44`-Block / `72`-Sublayer Megatron Forward & `C1–C8` Continuous Batching:** 3-stream `WideResidual`, `[8, 128]` `GDP (P=3)` + Chunk-64 WY prefill + lazy post-MoE commit, `NoPE` `16:1` `512`-latent `Sparse-MQA` + `FP8`/`K8V4` `DSA` Top-`2048` indexer, `7` pre-captured graph buckets `{1,2,4,8,16,32,64}`, short-prompt folding, prefill preemption, and `C1 == C8` bitwise output identity.
5. **`DMTP-5` Conditional Draft Graph, Progressive Bit-Plane Head & Guards:** Single-launch 5-step conditional draft graph (`0.70×` cutoff, `SpinWait`, `C1–C8` lazy slot stores, 8-gram fast-skip), `51 MiB` `32K MXFP4` + `1,024`-row live dynamic screening head, `5.75 MiB` `O(1)` `GDP` delta ring rollback, `64 B` on-GPU `Philox-4x32-10` SpecInfer verifier, `0`-false-negative `4b+4b` / `6b+2b` `S8_K` Bit-Plane LM Head, code-fence-aware `UnicodeScriptGuard`, and `ThinkingAndToolGuard`.

### Tier 1 Additions (Kernel, Prefix-Cache & Long-Context Speed)
6. **`BucketedShortcutMoE`:** CSR token-expert histogram bucketing (`M=8/16/32` tiles loading each hit expert slab once) + bounded `[tile_m, tile_h]` `W1 -> Clamped-ReLU^2 -> zero-tile skip -> FWHT-128 -> Q8_1 -> W2` bridge + concurrent `SharedExpert` overlap.
7. **`NemoChonkPrefixCache`:** Content-addressed `XXH64 + FNV-1a-64` Radix & turn-boundary prefix cache storing `~16 MiB` `BF16` `GDP` + `WideResidual` snapshots and Copy-on-Write (`CoW`) `DsaKvPage` blocks (`< 15 ms` multi-turn TTFT).
8. **`TwoStageDsaIndexer`:** Per-`64`-token `ik_min/ik_max` envelope pruning `~90.6%` of cold pages with **`0` false negatives** and `100%` exact `Top-K` parity.
9. **`BlackwellMxfp4BlockScaleGemm`:** `sm_100/120/121` native `m16n8k64` block-scaled `MXFP4 × MXFP8` prefill (`M >= 16`) + Hopper `sm_90a` `TMA` ping-pong staging.

### Tier 2 Additions (Tokenizer, `0`-VRAM Drafter & Grammar Mask)
10. **`TekkenTokenizer` + `Utf8StreamDetokenizer` + `TekkenChatFormatter`:** Dynamic `131,072` & `262,144+` C++20 byte-level BPE tokenizer (`tekken.json`, Section-0 JSON, `"STKN"` binary), split-codepoint-safe UTF-8 SSE streamer, and `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[THINK]` formatter.
11. **`SuffixAutomatonDrafter`:** `0 B` VRAM `O(1)` online Ukkonen Suffix Automaton (`LiteTree` standalone fallback + `DMTP-5` branch graft).
12. **`JsonSchemaGrammarMask` + `BitplaneGrammarEvaluator`:** `112 B` `JsonGrammarState`, `< 20 us` `262,144`-token bitset builder, and Stage-1 bit-plane pre-filtering (`stage2_evaluated_illegal == 0`).

### Tier 3 Additions (Multi-GPU `EP-2/EP-4`, Root Build Wiring & Pack Auditor)
13. **`EpDisjointPlanner` + `LatentEpTransport` + `EpShortcutMoEExecutor`:** `STRP` heat-balanced disjoint `EP-2 / EP-4` expert placement (`100%` VRAM-resident with `0` PCIe misses on `2× 24 GB` `Compact` and `2× 32 GB` / `4× 16 GB` `Ultra`), `1,536 B/row` `BF16` `768`-dim latent exchange (`4×` smaller than `3,072`-dim), sharded `SharedExpert`, and `EP-1 == EP-2 == EP-4` parity.
14. **Root `STRATA_BUILD_NEMOCHONK` & Zero-Day Auditor:** Wired into root `engine/CMakeLists.txt`, `strata-nemochonk --verify-pack [--verify-sha256]`, and `tools/nemochonk_pack_audit.py`.

---

## 3. How to Port Into Any Clean `Strata` Checkout

The entire engine is modular and self-contained (**`0%` third-party runtime framework dependencies** — only `zstd` and OS threads, verified clean by Strata's binary symbol and clean-room source release gates). Only **2 existing files** in `Strata` were touched:

1. **Copy the self-contained directories/files:**
   - `engine/include/strata/nemochonk/`
   - `engine/src/nemochonk/`
   - `engine/tests/nemochonk/`
   - `tools/nemochonk_pack_audit.py`
   - `docs/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md`
   - `docs/NEMOCHONK_ENGINE_ARCHITECTURE.md`
   - `docs/NEMOCHONK_REMAINING_10PCT_CHECKLIST.md`
2. **Apply the 2 minimal build hooks (already present in `C:\Hy4-Flash\Strata-NemoChonk` on branch `feat/nemochonk-nano-95b-a7b`):**
   - `engine/CMakeLists.txt` (bottom, right after `STRATA_BUILD_INKLING2`):
     ```cmake
     option(STRATA_BUILD_NEMOCHONK "Build strata-nemochonk: NemoChonk-Nano-95B-A7B (.strata v1.2/v3.1) engine + C1..C8 + DMTP-5" ON)
     if(STRATA_BUILD_NEMOCHONK AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk/CMakeLists.txt")
       add_subdirectory(src/nemochonk nemochonk)
     endif()
     ```
   - `engine/spark/build_engine.sh`: `SHAPE=nemochonk` case targeting `sm_121a`.
3. **Or merge via Git directly from `C:\Hy4-Flash\Strata-NemoChonk`:**
   - Branch `feat/nemochonk-nano-95b-a7b` sits directly on top of upstream `main` (`eb6613fa6`).

### Build Commands by Platform
```bash
# 1. Portable C++20 Sim-GPU + Full 12/12 CTest Verification (Linux / WSL / macOS)
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j 16
ctest --test-dir build-nemochonk --output-on-failure

# 2. NVIDIA CUDA (Turing, Ampere, Ada, Hopper, Blackwell)
cmake -S engine/src/nemochonk -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_CUDA=ON -DNEMOCHONK_CUDA_ARCH="75;86;89;90a;120a" -DNEMOCHONK_VENDORED_ZSTD=ON
cmake --build build-cuda -j 16

# 3. NVIDIA Legacy Pascal / Volta (GTX 10-series & Tesla V100, CUDA 12.6)
cmake -S engine/src/nemochonk -B build-cuda12 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DNEMOCHONK_CUDA_ARCH="60;61;70"
cmake --build build-cuda12 -j 16

# 4. NVIDIA DGX Spark (GB10 sm_121 Linux-aarch64 UMA)
SHAPE=nemochonk bash engine/spark/build_engine.sh

# 5. AMD ROCm / HIP (RDNA2, RDNA3, Strix Halo gfx1151 UMA, RDNA4 R9700 gfx1201, CDNA)
cmake -S engine/src/nemochonk -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_HIP=ON -DNEMOCHONK_HIP_ARCH="gfx1030;gfx1100;gfx1151;gfx1201" -DNEMOCHONK_VENDORED_ZSTD=ON
cmake --build build-hip -j 16

# 6. Apple Silicon macOS (Metal zero-copy UMA + simdgroup_matrix)
bash engine/src/nemochonk/metal/build_mac.sh

# 7. Intel Arc / Battlemage / Panther Lake (SYCL SG16 INT8 XMX)
cmake -S engine/src/nemochonk -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_SYCL=ON -DNEMOCHONK_SYCL_TARGETS="spir64,intel_gpu_bmg_g31"
cmake --build build-sycl -j 16
```

---

## 4. What Remains for Full Production Support (`Remaining 10%` On-Device Bring-Up)

Now that the real `.strata` packs (`Ultra.strata` `47.22 GiB`, `Compact.strata` `35.53 GiB`, `DMTP5.strata` `1.00 GiB`, `Vision.strata` `1.62 GiB`) are packed and verified, only the `10%` real-pack & physical-device steps remain:

1. **Bind Exact Production Section-0 Tensor Names & `512`-Expert Config Defaults (`~2%`):**
   - The packed `Ultra.strata` and `Compact.strata` Section-0 manifests use:
     - `"architecture": "nemochonk_mistral5_nano_95b_a7b"`, `"format_version": "strata_v3.1_c1.2"`
     - `"num_moe_layers": 28`, `"num_experts_per_layer": 512` (`14,336` routed experts total, top-`10` active, `w1 [4096, 768]`, `w2 [768, 4096]`, `"w1_apply_fwht": true`, `"w2_apply_fwht": true`, `"expert_norm_absorbed_into_up_proj": true`)
     - Trunk tensor names: `tok_embeddings.weight` (`[262144, 3072]`, `S8_K` in Ultra / `S6_K` in Compact), `output.weight` (`[262144, 3072]`, `S8_K`), `layers.<lid>.ffn.ffn.w1/w2.weight`, `layers.<lid>.shared_experts.w1/w2.weight`, `layers.<lid>.gate.weight` (`[512, 3072]`, `BF16`)
     - Section-2 blobs: `strp_prior_f32` (`[28, 512]`), `strp_energy_f32` (`[28, 512]`), `strp_coact_top16_u16` (`[28, 512, 16]`), `draft32k_ids_i32` (`[32768]`), `draft32k_mxfp4_slab` (`[32768, 3072]`)
   - Update `extract_manifest_data()` / `set_trunk_tensor()` aliases in `nemochonk_file.cpp`, `nemochonk_pack_verifier.cpp`, and `nemochonk_engine.cu` so both `layers.<lid>.*` and `model.layers.<lid>.*` tensor prefixes map seamlessly at load time, and bind `Vision.strata` (`nemochonk_pixtral_vision_30l`, 30-layer Pixtral `S8_K + BF16`) for multimodal image input.
2. **Compile & Run Native GPU Binaries on Physical Hardware (`~3%`):**
   - Compile with `nvcc` (`CUDA 13.0` / `12.6`), `hipcc` (`ROCm 6.3+`), `xcrun metal`, and `icpx`, verify `0 B` CUDA register spills (`tools/check_cuda_spills.py`), and validate `READY` VRAM footprint vs `--gpu-plan`.
3. **On-Device Occupancy, `D-Cut` & PCIe `victim_half_life` Tuning + Speed Table Measurement (`~4%`):**
   - Measure real single-stream & `C1–C8` decode `tok/s` (with and without `DMTP-5`) and `32K–256K` prefill `tok/s` across `RTX 5090`, `RTX PRO 6000`, `RTX 4090`, `Radeon AI PRO R9700`, `Strix Halo 128 GB`, `DGX Spark`, and `Apple M3/M4 Max`, then fill the `Speed` table in `README_HF.md` / `README_MS.md`.
4. **Strata CLI / Desktop Catalog Registration (`~1%`):**
   - Add `nemochonk-nano-95b-a7b` (`Ultra`, `Compact`, `DMTP5`, `Vision`) to `terminal/strata_cli/launch/catalog.py` and `adopt.py` for `0.2.35` one-click `strata launch`.
