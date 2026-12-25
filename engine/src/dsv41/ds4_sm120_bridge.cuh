// Cleanroom Selective Blackwell Wave 2 (sm_120a) Integration Bridge for DeepSeek-V4.1-Flash (`strata-dsv41`).
//
// Activates automatically ONLY when BOTH:
//   1. STRATA_ENABLE_SM120_LAB is enabled at compile time (and running on CUDA sm_120), AND
//   2. Coordinator has delivered the patched `engine/include/strata/cuda/sm120/dsv41_sm120.cuh` header pack.
//
// ============================================================================================================
// CRITICAL ARCHITECTURAL SAFETY CONTRACT (Wave 0 Codebase Audit — DO NOT VIOLATE):
// ============================================================================================================
//   DO NOT WIRE:
//     - `strata_sm120::dsv41::attention*` — INCOMPATIBLE!
//         Lab expects 576-dim dense FP8/FP16 MLA (`512 latent + 64 rope`, no sink).
//         Real DeepSeek-V4.1 uses 512-dim MQA (`K == V`, RoPE in-place on cols 448..511),
//         a learned per-head `sink[h]` logit, and hybrid `128-slot BF16 window + 512 sparse kKvFp4`
//         compressed rows (`ds4_attn_split.cuh` / `ds4_kernels.cu`).
//     - `strata_sm120::dsv41::index_topk` — INCOMPATIBLE!
//         Lab expects 1 FP8 dense key per token.
//         Real DeepSeek-V4.1 uses `kKvFp4p` (E2M1 + UE8M0/32) compressed keys + 2-stage
//         `blk=8` candidate-block (`cand_topk=2048`, newest block pinned `+INF`) -> fine top-512.
//     - `strata_sm120::dsv41::router` (unpatched) — REQUIRES PATCHED HEADER!
//         Real DeepSeek-V4.1 normalizes by `(sum + 1e-20f)`, multiplies by `route_scale = 1.5f`,
//         supports optional vision `bias_vl`, and applies `route_fallback_pick` NaN guard.
//
//   APPROVED HIGH-ROI SELECTIVE DROP-IN POINTS (Ready to plug in once `strata/cuda/sm120/` lands):
//     1. `attn_wo_a_grouped` (1.6x-4.2x speedup):
//          - Target site A: `ds4_model.cu` `layer()` (~line 14942): 8 groups `l.wo_a[0..7]` (`1024 x 4096`),
//            each group receiving independent input rows `d.o + gi * per` (`HQ = 64 * 512`, `per = 4096`).
//          - Target site B: `ds4_model.cu` `chunk_attn_slab()` (~line 12440): chunked prefill slab.
//     2. IQ / Q4 / MXFP4 Routed Experts & Prefill:
//          - Target sites: `ds4_iq.cu` (`gate_up_kernel`, `down_kernel`, `set_kernel`),
//            `ds4_gguf.cu` (`mx_gate_up_kernel`, `mx_down_kernel`).
//          - CRITICAL `kSlack` LAYOUT ADAPTER (`ds4_model.cu:2677`):
//              When `store_gb() > 0`, `ExpertStore::kSlack` (8192 B) sits BETWEEN `trellis[0]` (`w1`, N=2304)
//              and `trellis[1]` (`w3`, N=2304), so `trellis[1] != trellis[0] + 2304 * row_bytes`!
//              -> `w1_w3_contiguous(tr0, tr1, n_ff, row_bytes)` checks at runtime:
//                   - Contiguous (`tr1 == tr0 + n_ff * row_bytes`): dispatch fused `N = 4608` directly.
//                   - Gapped (`kSlack > 0`): dispatch split `N = 2304` (`2 * k = 12` pointers: w1_0..w1_5, w3_0..w3_5),
//                     OR move `kSlack` after `w3` for VRAM-resident blobs (`align256(2304 * row_bytes)` is exact
//                     with 0 padding for IQ2/IQ3/Q4_K/MXFP4!).
//          - NEVER dispatch Wave 1 IQ kernels for IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (even codebook levels!);
//            ALWAYS use Wave 2 `iq_sm120.cuh` + v2 tuning tables (`bw_big_table_v2.hpp` / `bw_small_table_v2.hpp`).
//     3. Task 20 Dual-Blackwell Fused AllReduce (2.6x-6.2x over copy+norm+quant):
//          - Target sites: `ds4_kernels.cu` `allreduce()` when `nm == 2` on `sm_120` NVLink/P2P peers
//            (called from `ds4_model.cu` after attention `d.ao` and MoE `d.moe_out`).
// ============================================================================================================
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::ds4::sm120 {

// Compile-time detection of coordinator-delivered Blackwell Wave 2 header pack.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(STRATA_ENABLE_SM120_LAB) && \
    defined(__has_include) && __has_include("strata/cuda/sm120/dsv41_sm120.cuh")
#define DS4_HAS_SM120_WAVE2 1
#else
#define DS4_HAS_SM120_WAVE2 0
#endif

// Hard compile-time fence: never allow attention or indexer Wave 2 wiring in dsv41.
inline constexpr bool kAllowWave2Attention = false;
inline constexpr bool kAllowWave2Indexer = false;
inline constexpr bool kAllowWave2WoAGrouped = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2Experts = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2AllReduce = (DS4_HAS_SM120_WAVE2 != 0);

// Exact layout check for the `ExpertStore::kSlack` (8192 B) gap between `w1` (`tr0`) and `w3` (`tr1`)
// in `ds4_model.cu:2677`. Returns true iff `[w1; w3]` forms a contiguous `2 * n_ff` matrix with zero gap.
inline constexpr bool w1_w3_contiguous(size_t tr0, size_t tr1, size_t n_ff, size_t row_bytes) noexcept {
    return tr1 == tr0 + n_ff * row_bytes;
}

// Runtime dispatch selector for Blackwell Wave 2 kernels (sm_120 only, >= 128 SMs = BW_BIG vs < 128 = BW_SMALL).
struct DispatchCaps {
    bool is_sm120 = false;
    bool is_bw_big = false;
    bool wo_a_grouped = false;
    bool experts_iq_q4_mxfp4 = false;
    bool dual_allreduce = false;

    static constexpr DispatchCaps detect(int sm_major, int sm_minor, int sm_count, int tp_members) noexcept {
        DispatchCaps c;
        c.is_sm120 = (sm_major == 12 && sm_minor == 0);
        c.is_bw_big = c.is_sm120 && (sm_count >= 128);
        c.wo_a_grouped = c.is_sm120 && kAllowWave2WoAGrouped;
        c.experts_iq_q4_mxfp4 = c.is_sm120 && kAllowWave2Experts;
        c.dual_allreduce = c.is_sm120 && (tp_members == 2) && kAllowWave2AllReduce;
        return c;
    }
};

}  // namespace strata::ds4::sm120
