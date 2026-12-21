// include/strata/kernels/attn_pre75_pipe.hpp - opt-in (default OFF) 0-ULP pipelining, KV_FP8 specialization,
// SMEM bank-conflict elimination, and empty-chunk dead-write suppression for pre75 QSA decode attention.
//
// Header-only policy and bijective layout helpers shared between engine/src/kernels/cuda/qsa_decode_attn.cu
// and CPU unit tests (engine/tests/core/attn_pre75_pipe_test.cpp).
#pragma once

#include <cstdlib>

namespace strata::kernels {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_ATTN_PIPE_HD __host__ __device__
#else
#define STRATA_ATTN_PIPE_HD
#endif

/// Modes for STRATA_ATTN_PRE75_PIPE (default 0 = stock a88dd1868 untouched):
///   0: OFF (byte-identical stock attn_chunk_*_pre75_kernel path)
///   1: Full ATTN-PIPE (KV_FP8 template specialization + sq/spt SMEM conflict fix
///      + 1-stage register-buffered K/V lookahead + skip dead empty-chunk writes when merge_v2 is active)
///   2: Stage-1 ablation (KV_FP8 template + sq/spt SMEM conflict fix only; no lookahead, keep dead writes)
///   3: Stage-1+2 ablation (KV_FP8 template + sq/spt SMEM conflict fix + 1-stage K/V lookahead; keep dead writes)
/// Out-of-range or malformed values fall back safely to 0 (OFF).
inline int attn_pre75_pipe_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    if (v[0] == '3') return 3;
    return 0;
}

inline int attn_pre75_pipe_mode() noexcept {
    static const int mode = attn_pre75_pipe_parse(std::getenv("STRATA_ATTN_PRE75_PIPE"));
    return mode;
}

inline constexpr bool attn_pre75_pipe_use_lookahead(int mode) noexcept {
    return mode == 1 || mode == 3;
}

/// Skipping empty-chunk part_m/part_l writes is strictly 0-ULP ONLY when attn_merge_v2_kernel is active,
/// because attn_merge_v2_kernel bounds its loop by n_act = ceil(width / CHUNK) and never reads c >= n_act.
/// When attn_merge_kernel (v2 == 0) is active, empty chunks MUST still write -FLT_MAX / 0.0f.
inline constexpr bool attn_pre75_pipe_skip_dead_writes(int mode, bool merge_v2_active) noexcept {
    return mode == 1 && merge_v2_active;
}

/// Bijective XOR swizzle on query dimension d in [0, 255] inside sq[G][256]:
/// swaps the two float4 halves of every odd 8-element lane group (lanes with bit 2 set),
/// eliminating the exact 2-way LDS.128 bank conflict at sq[h][lane * 8] while keeping 16-byte alignment
/// and 0-conflict STS.32 stores (d >> 3 has constant bit 2 within every 32-lane warp).
STRATA_ATTN_PIPE_HD inline constexpr int attn_pre75_sq_col(int d) noexcept {
    return d ^ ((d >> 3) & 4);
}

/// Padded row stride (in floats) for cell-major probabilities spt[CHUNK][stride] overlaid on sq[G][HD].
/// Keeps 16-byte alignment (multiple of 4) for float4 broadcast loads in fold_cell<G>, achieves the exact
/// 4-way lower bound (gcd(stride, 32) = 4) for all valid G in {4, 8, 12, 16} (cutting G=8 from 8-way to 4-way
/// and G=16 from 16-way to 4-way), and fits inside sq with +0 B SMEM.
STRATA_ATTN_PIPE_HD inline constexpr int attn_pre75_spt_stride(int g) noexcept {
    return (g > 0 && (g % 8) == 0) ? (g + 4) : g;
}

/// Exact active-chunk count matching attn_merge_v2_kernel: chunk c is read iff c < n_act,
/// which is equivalent to n_here = min(CHUNK, width - c * CHUNK) > 0.
STRATA_ATTN_PIPE_HD inline constexpr int attn_pre75_active_chunks(int width, int chunk_size, int n_chunks) noexcept {
    if (width <= 0 || chunk_size <= 0 || n_chunks <= 0) return 0;
    const int n_act = (width - 1) / chunk_size + 1;
    return n_act < n_chunks ? n_act : n_chunks;
}

#undef STRATA_ATTN_PIPE_HD

}  // namespace strata::kernels
