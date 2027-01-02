// engine/include/strata/core/mtp_indirect_contract.hpp
// Pure host+device contract for STRATA_BATCH_MTP_INDIRECT=0|1|2:
//   - Mode 0 (default / unset): 100% stock MtpDrafter::draft_slots() (+0 B VRAM).
//   - Mode 1: Indirect device pool/R-row descriptor tables copied via mapped memory
//     INSIDE the captured CUDA graph + single-launch indirect KV append + indirect
//     QSA decode attention (including Blackwell daily pre75 kernel) + collapsed
//     graph cache key (n_cu, chunk, kv_mode_tag) (<= 9 graphs for chunk=8, ZERO
//     eviction thrashing, 0-ULP draft-identical).
//   - Mode 2: Mode 1 + solo batch workspace bm_work_t_ / chunk_cap widened up to 16
//     when B >= 16 and STRATA_VERIFY_MAX_T >= 16 (while keeping max_t_ <= 8 untouched
//     for solo draft/chain/prefill, and dispatching moe_grouped_s2_window for T > 8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::core::mtp_indirect {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
inline constexpr bool kBackendSupported = true;
#else
inline constexpr bool kBackendSupported = false;
#endif

inline constexpr int kStockMaxChunkM = 8;
inline constexpr int kMaxChunkM = 16;
inline constexpr int kMoeGroupMaxEntries = 128;
inline constexpr uint64_t kAttnSlotsBudgetStockBytes = 32ull * 1024ull * 1024ull;
inline constexpr uint64_t kAttnSlotsBudgetWideBytes = 64ull * 1024ull * 1024ull;
inline constexpr uintptr_t kIndirectKeyMagic = static_cast<uintptr_t>(0x4D545049u);  // "MTPI"

/// Strict parser for STRATA_BATCH_MTP_INDIRECT: only "1" and "2" enable on CUDA;
/// nullptr, "", "0", or any unknown value fail closed to 0.
inline int parse_mode(const char* env) noexcept {
    if (!kBackendSupported || env == nullptr || env[0] == '\0') return 0;
    if (env[0] == '1' && env[1] == '\0') return 1;
    if (env[0] == '2' && env[1] == '\0') return 2;
    return 0;
}

/// Requested solo batch workspace width (`bm_work_t_`) for STRATA_BATCH_MTP_INDIRECT=2.
/// Returns 0 when disabled, when B < 16, or when the build's verify_max_t < 16
/// (default MAX_T=8 builds never allocate or launch T > 8). Solo max_t_ stays <= 8.
inline int solo_batch_slot_cap(int mode, bool fused_on, bool batch_mtp, bool batch_df2,
                               bool single_stage, int batch_n, int verify_max_t) noexcept {
    if (!kBackendSupported || mode < 2 || !fused_on || !batch_mtp || batch_df2 ||
        !single_stage || batch_n < 16 || verify_max_t < kMaxChunkM) {
        return 0;
    }
    const int lim = verify_max_t < kMaxChunkM ? verify_max_t : kMaxChunkM;
    return batch_n < lim ? batch_n : lim;
}

/// Effective solo batch workspace width (`bm_work_t_`) given solo `max_t_` (<= 8),
/// optional requested `bm_req_cap_`, `is_shared`, and build `verify_max_t`.
inline int resolve_work_t(int max_t, int req_cap, bool is_shared, int verify_max_t) noexcept {
    if (!kBackendSupported || is_shared || req_cap <= max_t || verify_max_t < kMaxChunkM) {
        return max_t;
    }
    const int lim = verify_max_t < kMaxChunkM ? verify_max_t : kMaxChunkM;
    const int want = req_cap < lim ? req_cap : lim;
    return want > max_t ? want : max_t;
}

/// Maximum chunk size for MtpDrafter::draft_slots() respecting work_t, mode cap,
/// build verify_max_t, kQsaAttnMaxSlots, and moe_group_resident's 128-entry limit.
inline int chunk_cap(int work_t, int mode, int verify_max_t, int attn_max_slots,
                     int64_t top_k) noexcept {
    const int mode_cap = (kBackendSupported && mode >= 2 && verify_max_t >= kMaxChunkM)
                             ? kMaxChunkM
                             : kStockMaxChunkM;
    int cap = work_t < mode_cap ? work_t : mode_cap;
    if (verify_max_t < cap) cap = verify_max_t;
    if (attn_max_slots < cap) cap = attn_max_slots;
    if (top_k > 0) {
        const int moe_cap = static_cast<int>(kMoeGroupMaxEntries / top_k);
        if (moe_cap < cap) cap = moe_cap;
    }
    return cap < 0 ? 0 : cap;
}

/// True when `T` exceeds `moe_grouped_s2`'s GMAX=8 single-pass limit and requires
/// `moe_grouped_s2_wide` (via `moe_grouped_s2_window`).
inline bool needs_wide_s2(int T) noexcept {
    return T > kStockMaxChunkM;
}

/// Auto-enable byte threshold for bm_attn_scratch_ (fused qsa_decode_attn_slots_indirect).
inline uint64_t attn_slots_budget_bytes(int mode) noexcept {
    return (kBackendSupported && mode >= 2) ? kAttnSlotsBudgetWideBytes : kAttnSlotsBudgetStockBytes;
}

/// Deterministic KV format tag for graph-cache separation (prevents cross-mode aliasing).
inline uint32_t kv_mode_tag(bool kv_q4, bool kv_int8, bool kv_fp8, bool kv_rot) noexcept {
    uint32_t tag = 0u;
    if (kv_q4) tag |= 1u;
    if (kv_int8) tag |= 2u;
    if (kv_fp8) tag |= 4u;
    if (kv_rot) tag |= 8u;
    return tag;
}

/// Numeric KV mode matching qsa_decode_attn.cu's attn_kv_mode():
/// 0 = FP16, 1 = INT8/FP8, 2 = Q4_0.
inline int attn_kv_mode_of(bool kv_q4, bool kv_int8) noexcept {
    if (kv_q4) return 2;
    if (kv_int8) return 1;
    return 0;
}

/// Collapsed 4-word graph cache key independent of host QsaState* pointers.
/// For fixed (chunk, kv_tag, tier), n_cu in [0..chunk] produces at most chunk+1 keys
/// (<= 9 for chunk=8, <= 17 for chunk=16), eliminating all 256..1024-mask thrashing.
inline std::array<uintptr_t, 4> make_graph_key(int n_cu, int chunk, uint32_t kv_tag,
                                               int tier = 0) noexcept {
    const uint32_t meta = (kv_tag & 0xffffu) | (static_cast<uint32_t>(tier & 0xff) << 16);
    return {
        kIndirectKeyMagic,
        static_cast<uintptr_t>(n_cu),
        static_cast<uintptr_t>(chunk),
        static_cast<uintptr_t>(meta),
    };
}

/// Precondition check for indirect pool/R-gather graph path.
/// Falls back cleanly to direct stock path if any slot has host-spilled KV,
/// hybrid KV, mismatched KV mode, non-native RoPE, split attention, or latched failure.
inline bool can_use_indirect_pools(int mode, bool buffers_ready, bool any_host_spill,
                                   bool any_kv_hybrid, bool all_same_kv_mode,
                                   bool native_rope_on, bool split_attn_on = false,
                                   bool indirect_disabled = false,
                                   bool any_kv_fp8 = false) noexcept {
    return kBackendSupported && mode >= 1 && buffers_ready && !any_host_spill &&
           !any_kv_hybrid && all_same_kv_mode && native_rope_on && !split_attn_on &&
           !indirect_disabled && !any_kv_fp8;
}

}  // namespace strata::core::mtp_indirect
