#pragma once
// Cleanroom ARCH-3 CUDA Attention & Indexer v2 Suite for Hy4.1-Flash:
//   1. Whole-Row Zero-Merge 8-Warp D-Split TC MLA Prefill (`mla_prefill_whole_row_tc`):
//      - Eliminates split-KV partial HBM writes + `mla_merge_k` launch on prefill!
//      - 64 latent dims/warp (32 acc regs/thread, 0 B spills across sm_86/sm_89/sm_120).
//      - Loads shared MLA K=V tile ONCE into SMEM (F16, F32, Q8_0, FP8) with hi+lo BF16 softmax
//        and exact per-head attention sinks.
//   2. 11+11+10-Bit 2048-Bin Float4 Radix Top-K Indexer (`indexer_topk_radix_v2`):
//      - Vectorized float4 loads + 2048-bin Pass 1/2 + SMEM candidate cache (<= 1024) + instant
//        min==max tie short-circuit + 1-pass deterministic ascending emit (0-ULP bit-exact with
//        Hy4.1 `select_k` / `select_fast_k` through 512K context!).
//   3. Fused Multi-Token Verify Indexer Pool/Norm/RoPE/Commit (`indexer_pool_commit_multi_v2`):
//      - Collapses 9 unfused kernels per sparse layer (108 launches/verify step!) into 1 single
//        CTA launch per sparse layer (12 launches total) for n_tok = 1..32 with optional verify
//        checkpoint writes (`verify_vg` / `window_save`).
//   4. High-Throughput 64x64 BF16 TC Indexer Scorer (`indexer_scores_bf16_tc_v2`) for prefill.
//   5. Native Ada (sm_89) / Ampere (sm_86) / Blackwell (sm_120) FP8 E4M3 Split-KV TC MLA
//      (`mla_fp8_attend_v2`) replacing scalar unsplit `mla_fp8_attend_fallback_k`, PLUS
//      multi-token sparse Planar Q8_0 TC MLA (`mla_q8_planar_attend_v2`) fixing `SM120_KV_Q8` n_tok>1.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// KV format IDs matching `strata::hy4_flash::KvFormat` (kv_cache.hpp).
constexpr int kMlaV2FmtF32  = 0;
constexpr int kMlaV2FmtF16  = 1;
constexpr int kMlaV2FmtQ8   = 2;
constexpr int kMlaV2FmtFp8  = 6;

/// Unified argument descriptor for `mla_prefill_whole_row_tc` and `mla_fp8_attend_v2`.
/// Matches Hy4.1 `attention.cu` layouts verbatim:
///   - `q_absorbed`: [n_head, n_tok, 512] FP32
///   - `q_pe`      : [n_tok, n_head, 64]  FP32
///   - `latent_out`: [n_head, n_tok, 512] FP32
struct MlaV2Args {
    const float* q_absorbed = nullptr;
    const float* q_pe = nullptr;
    const void* kv_cmpr = nullptr;        ///< F16/F32/Q8_0 latent rows, or FP8 [cap, 576] codes
    const void* k_pe = nullptr;           ///< F16/F32 rope rows, or FP8 float[cap] row scales
    const float* sinks = nullptr;         ///< optional [n_head] per-head attention sinks
    int kv_format = kMlaV2FmtF16;
    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;                      ///< multiple of 16 (32 Sparse, 64 SWA)
    int n_tok = 1;
    int n_kv = 0;                         ///< static KV length (upper bound if `d_n_kv != nullptr`)
    const std::int32_t* d_n_kv = nullptr; ///< optional device live KV length
    const std::int32_t* q_pos = nullptr;  ///< optional device [n_tok] query positions
    const std::int32_t* kv_pos = nullptr; ///< optional device [n_kv] physical slot logical positions
    int causal_window = 0;                ///< 0 = full causal; >0 = sliding window (512 for SWA)
    float kq_scale = 1.0f;                ///< 1 / sqrt(qk_head_dim)
    const std::int32_t* sel_slots = nullptr; ///< optional gathered slot list [n_tok, n_sel] (<0 skipped)
    int n_sel = 0;
    float* latent_out = nullptr;          ///< [n_head, n_tok, 512] FP32 output

    // Split-KV workspace (used ONLY by `mla_fp8_attend_v2` / `mla_q8_planar_attend_v2` when n_split > 1;
    // ignored and NOT required by `mla_prefill_whole_row_tc`!).
    float* part = nullptr;                ///< [n_head, n_tok, n_split, 512] FP32 partials
    float* pmd = nullptr;                 ///< [n_head, n_tok, n_split, 2] FP32 (max, denom)
    int n_split = 0;                      ///< 0 = automatic wave-aware split count
};

/// Planar Q8_0 KV descriptor matching `MlaSm120PlanarQ8` (kv_cache.hpp / attention.hpp).
struct MlaV2PlanarQ8Args {
    const float* q_absorbed = nullptr;    ///< [n_head, n_tok, 512] FP32
    const float* q_pe = nullptr;          ///< [n_tok, n_head, 64] FP32
    const std::int8_t* q8_codes = nullptr;///< [cap, 576] int8 (512 latent + 64 rope)
    const void* q8_scales_f16 = nullptr;  ///< [cap, 18] __half (one scale per 32 dims)
    const float* sinks = nullptr;         ///< optional [n_head]
    int n_head = 32;
    int n_tok = 1;
    int n_kv = 0;
    const std::int32_t* d_n_kv = nullptr;
    const std::int32_t* q_pos = nullptr;
    const std::int32_t* kv_pos = nullptr;
    int causal_window = 0;
    float kq_scale = 1.0f;
    const std::int32_t* sel_slots = nullptr; ///< [n_tok, n_sel] sparse slot list (supports n_tok > 1!)
    int n_sel = 0;
    float* part = nullptr;                ///< optional split-KV partials [n_head, n_tok, n_split, 512]
    float* pmd = nullptr;                 ///< optional split-KV (max, denom) [n_head, n_tok, n_split, 2]
    int n_split = 0;
    float* latent_out = nullptr;          ///< [n_head, n_tok, 512] FP32 output
};

/// 1. WHOLE_ROW=true Zero-Merge 8-Warp D-Split TC MLA Prefill (sm_80+, 0 split-KV partials, 0 merge launch).
/// Supports F16, F32, Q8_0, and FP8 KV caches, dense causal / SWA / sparse `sel_slots`, and exact sinks.
bool mla_prefill_whole_row_tc(const MlaV2Args& args, void* stream);

/// 2. Native Ada (sm_89) / Ampere (sm_86) / Blackwell (sm_120) FP8 E4M3 Split-KV TC MLA Attention.
/// Replaces scalar unsplit `mla_fp8_attend_fallback_k` for decode, verify, and sparse prefill!
/// Uses hardware `cvt.rn.f16x2.e4m3x2` on sm_89+ and 512 B SMEM LUT on sm_80..86 + FP16 TC MMA.
int mla_fp8_v2_suggest_splits(int n_head, int n_tok, int n_kv_eff, int device = -1);
std::size_t mla_fp8_v2_scratch_bytes(int n_head, int n_tok, int n_split);
bool mla_fp8_attend_v2(const MlaV2Args& args, void* stream);

/// 3. Multi-Token Sparse Planar Q8_0 Split-KV / Whole-Row TC MLA Attention (fixes `SM120_KV_Q8` n_tok > 1).
bool mla_q8_planar_attend_v2(const MlaV2PlanarQ8Args& args, void* stream);

/// 4. 11+11+10-Bit 2048-Bin Float4 Radix Top-K Indexer (drop-in replacement for `select_fast_k` / `select_k`).
/// Bit-exact ascending pool/token output with lowest-index tie-breaking and optional forced causal tail.
bool indexer_topk_radix_v2(const float* scores, std::int32_t* sel_out,
                           int n_tok, int pool_stride, int n_sel, int kpool, int n_keep,
                           const std::int32_t* q_pos, bool select_tail, void* stream);

/// 5. Fused Multi-Token Verify Indexer Pool + RMSNorm + Tail-RoPE + Commit + Carry Update (n_tok = 1..32).
/// Collapses 9 unfused launches per sparse layer (108 launches/verify step) into 1 launch per layer (12 total)!
/// Supports optional `verify_vg` and `window_save` checkpoint writes for lossless speculative rollback.
bool indexer_pool_commit_multi_v2(const float* iv, const float* ig,
                                  float* vg_carry, const float* ape,
                                  const float* compressor_norm, float* pooled_keys,
                                  int key_dim, int kpool, int n_tok, int n_rot,
                                  float freq_base, float rms_eps,
                                  const std::int32_t* cnt,
                                  float* verify_vg_opt, float* window_save_opt,
                                  void* stream);

/// 6. 64x64 4-Warp BF16 Tensor Core Sparse Indexer Scorer (sm_80+, prefill n_tok >= 16).
/// Computes `score[t, j] = sum_{h=0..15} wgt[t, h] * relu(dot(iq[t, h], pooled[j]))` for j < n_live.
bool indexer_scores_bf16_tc_v2(const float* iq, const float* wgt, const float* pooled,
                               float* score, int pool_stride, int n_tok, int kpool,
                               const std::int32_t* cnt, int max_pool, void* stream);

/// 7. W2-5: Ampere (sm_80/sm_86) XOR-Swizzled `cp.async.cg` 2-Stage + `ldmatrix.x4.trans` Split-KV MLA
///    for F16 and Q8_0 KV (16-row panel dequant, exact sinks, W8A8=OFF preserved!).
bool mla_ampere_sm86_xor_attend(const MlaV2Args& args, void* stream);

/// Zero-env dispatch telemetry counters for Wave-B / QA sign-off.
struct MlaIndexerV2Stats {
    std::uint64_t whole_row_mla_calls = 0;
    std::uint64_t fp8_mla_v2_calls = 0;
    std::uint64_t q8_planar_mla_calls = 0;
    std::uint64_t sm86_xor_mla_calls = 0;
    std::uint64_t radix_topk_calls = 0;
    std::uint64_t fused_pool_multi_calls = 0;
    std::uint64_t tc_score_bf16_calls = 0;
};

MlaIndexerV2Stats mla_indexer_v2_stats() noexcept;
void mla_indexer_v2_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
