// include/strata/kernels/q8_tc_exact_v2_contract.hpp - Pure-C++17 host/device
// contract for STRATA_Q8_TC_EXACT_V2=1|2|3 (opt-in 0-ULP Q8_0 INT8 Tensor Core
// v2 single & multi-matrix MMVQ for ncols = 5..16, sm_80+).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Design summary (0-ULP bitwise parity with SmallTraits<Q80Block, 8> +
// native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, 4, 1|2>):
//   - Paired K_CHUNK=512 (2 x 256-elem sub-chunks of the SAME warp-slice w)
//     halves cp.async barriers (4 stages for n_in=2048, 8 for n_in=4096) with
//     ZERO extra accumulator registers (sum_w + tmp_w = 32 regs for BM=16,
//     16 regs for BM=8 -> REG <= 63, STACK:0).
//   - Even kw uses 4B-aligned LDS.32 + __funnelshift_r(u[i], u[i+1], 16)
//     (zero bank conflicts); odd kw uses direct 4B-aligned LDS.32.
//   - Output-only zero-C PTX 9.5 mma.sync.aligned.{m16n8k16,m8n8k16}.row.col.s32.s8.s8.s32
//     (RZ C-inputs) decomposes every 32-elem Q8_0 block into its exact 4 x 8-elem
//     int32 sub-dots (|d| <= 131,072 < 2^22).
//   - Multi-matrix scalar-arg routing (1/2/3 matrices sharing xq_) fuses
//     40x sh_gate+sh_up [512+512], 10x QSA wq+wk+wv [8192+512+512], and
//     30x GDN wqkv+wg [8192+4096] in a single launch with +0 B persistent VRAM.
//   - BM=8 (mma.m8n8k16_z) covers small total_out (e.g. fused sh_gate+sh_up
//     1024 -> 128 CTAs, standalone 512 -> 64 CTAs; mode=2 also covers 2048 ->
//     256 CTAs) with ZERO scratch VRAM and ZERO second fold launch, strictly
//     dominating exact-lane KS=4 (which requires 512 B/(row,col) = 8 MiB scratch
//     to preserve 0-ULP because stock folds w=0..3 per lane before warp_sum).
//   - Extends exact 0-ULP coverage to T = 5..8 (256 thr, TW=1, 18-26.5 KiB SMEM)
//     on both MAX_T=8 and MAX_T=16 builds, and T = 9..16 (512 thr, TW=2,
//     27.5-36.0 KiB SMEM) on MAX_T>8 builds.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRATA_Q8_TC_EXACT_V2_HD __host__ __device__
#else
#define STRATA_Q8_TC_EXACT_V2_HD
#endif

namespace strata::kernels::q8_tc_exact_v2 {

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
inline constexpr bool kBackendSupported = false;
#else
inline constexpr bool kBackendSupported = true;
#endif

// Q8_0 weight & Q8_1 activation geometry (32-elem blocks)
inline constexpr int kBlockElems = 32;
inline constexpr int kBlockWBytes = 34;     // fp16 d (2B) + int8 qs[32] (32B)
inline constexpr int kBlockXBytes = 36;     // half2 ds (4B) + int8 qs[32] (32B)
inline constexpr int kSubChunkBlocks = 8;   // 8 blocks = 256 elems per warp-slice sub-chunk
inline constexpr int kSubChunkElems = kSubChunkBlocks * kBlockElems;   // 256
inline constexpr int kSubChunkWBytes = kSubChunkBlocks * kBlockWBytes; // 272 (17 x 16B)
inline constexpr int kSubChunkXBytes = kSubChunkBlocks * kBlockXBytes; // 288 (18 x 16B)
inline constexpr int kSubChunkWU4 = kSubChunkWBytes / 16;              // 17
inline constexpr int kSubChunkXU4 = kSubChunkXBytes / 16;              // 18

// Zero-bank-conflict SMEM row strides (16B-aligned for cp.async.cg):
//   sw: 272B = 68 words -> 68 % 32 = 4  -> g * 4  % 32 covers all 8 distinct bank quads (0-way)
//   sx: 304B = 76 words -> 76 % 32 = 12 -> g * 12 % 32 covers all 8 distinct bank quads (0-way)
inline constexpr int kSmemWStride = 272;
inline constexpr int kSmemXStride = 304;
inline constexpr int kSubChunksPerStage = 2;  // paired K_CHUNK=512 (2 x 256 elems of same w)

// Column & tile bounds
inline constexpr int kMinColsT8 = 5;
inline constexpr int kMaxColsT8 = 8;
inline constexpr int kMinColsT16 = 9;
inline constexpr int kMaxColsT16 = 16;
inline constexpr int kMinTotalOut = 256;
inline constexpr int kBm8ThresholdMode1 = 2048;   // mode 1|3: total_out < 2048 uses BM=8
inline constexpr int kBm8ThresholdMode2 = 2049;   // mode 2:   total_out <= 2048 uses BM=8
inline constexpr int kMaxMatrices = 3;
inline constexpr int kTypeIdQ8_0 = 8;

static_assert(kSubChunkWBytes == 272 && (kSubChunkWBytes % 16) == 0, "sw sub-chunk must be 16B-aligned");
static_assert(kSubChunkXBytes == 288 && (kSubChunkXBytes % 16) == 0, "sx sub-chunk must be 16B-aligned");
static_assert((kSmemWStride % 16) == 0 && ((kSmemWStride / 4) % 32) == 4, "sw stride must be 0-bank-conflict");
static_assert((kSmemXStride % 16) == 0 && ((kSmemXStride / 4) % 32) == 12, "sx stride must be 0-bank-conflict");
static_assert(kSmemXStride >= kSubChunkXBytes, "sx stride must hold 8 Q8_1 blocks");

// Static SMEM sizes for all 4 (BM, TW) kernel instantiations (all <= 36 KiB < 48 KiB default limit)
template<int BM, int TW>
struct Layout {
    static constexpr int kTileRows = BM;
    static constexpr int kTileCols = TW * 8;
    static constexpr int kThreads = TW * 8 * 32;   // 256 (TW=1) or 512 (TW=2)
    static constexpr int kStageWTransfers = BM * kSubChunkWU4;
    static constexpr int kStageXTransfers = kTileCols * kSubChunkXU4;
    static constexpr int kStageXBaseTid = kThreads - kStageXTransfers;
    static constexpr bool kSinglePassEpilogue = !(BM == 16 && TW == 2);
    static constexpr int kRedSlices = kSinglePassEpilogue ? 4 : 2;
    static constexpr std::size_t kStageBytes =
        std::size_t(2) * std::size_t(kSubChunksPerStage) *
        (std::size_t(BM) * std::size_t(kSmemWStride) + std::size_t(kTileCols) * std::size_t(kSmemXStride));
    static constexpr std::size_t kRedBytes =
        std::size_t(8) * std::size_t(kRedSlices) * std::size_t(kTileCols) * std::size_t(BM) * sizeof(float);
    static constexpr std::size_t kSmemBytes = (kStageBytes > kRedBytes) ? kStageBytes : kRedBytes;

    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    static_assert(TW == 1 || TW == 2, "TW must be 1 or 2");
    static_assert(kStageXBaseTid >= 0, "enough threads to assign 1 sx cp.async per thread");
    static_assert(kRedBytes <= kStageBytes, "epilogue union must fit inside staging SMEM");
    static_assert(kSmemBytes <= 49152u, "static SMEM must stay <= 48 KiB");
};

static_assert(Layout<16, 2>::kSmemBytes == 36864u, "BM=16 TW=2 SMEM must be 36.0 KiB");
static_assert(Layout<8, 2>::kSmemBytes == 28160u, "BM=8 TW=2 SMEM must be 27.5 KiB");
static_assert(Layout<16, 1>::kSmemBytes == 27136u, "BM=16 TW=1 SMEM must be 26.5 KiB");
static_assert(Layout<8, 1>::kSmemBytes == 18432u, "BM=8 TW=1 SMEM must be 18.0 KiB");

/// Strict parse for STRATA_Q8_TC_EXACT_V2:
///   unset / "" / "0" -> 0 (default OFF, byte-identical stock)
///   "1"              -> 1 (full T=5..16, BM=8 for total_out < 2048, BM=16 for >= 2048, multi-matrix)
///   "2"              -> 2 (same as 1, but BM=8 for total_out <= 2048, promoting n_out=2048 to 256 CTAs)
///   "3"              -> 3 (T=9..16 only, same BM=8/16 + multi-matrix as 1, for clean T=5..8 ablation)
///   anything else    -> 0 (safe reject)
STRATA_Q8_TC_EXACT_V2_HD constexpr int parse_mode(const char* v) noexcept {
    if (!kBackendSupported) return 0;
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '3' && v[1] == '\0') return 3;
    return 0;
}

STRATA_Q8_TC_EXACT_V2_HD constexpr int min_cols_for_mode(int mode) noexcept {
    return (mode == 3) ? kMinColsT16 : ((mode == 1 || mode == 2) ? kMinColsT8 : (kMaxColsT16 + 1));
}

STRATA_Q8_TC_EXACT_V2_HD constexpr bool use_bm8(int mode, int total_out) noexcept {
    return (mode == 2) ? (total_out < kBm8ThresholdMode2) : (total_out < kBm8ThresholdMode1);
}

STRATA_Q8_TC_EXACT_V2_HD constexpr int tile_rows_for(int mode, int total_out) noexcept {
    return use_bm8(mode, total_out) ? 8 : 16;
}

STRATA_Q8_TC_EXACT_V2_HD constexpr bool valid_ptr_w(std::uintptr_t p) noexcept {
    return p != 0u && (p & 15u) == 0u;
}

STRATA_Q8_TC_EXACT_V2_HD constexpr bool valid_ptr_x(std::uintptr_t p) noexcept {
    return p != 0u && (p & 15u) == 0u;
}

STRATA_Q8_TC_EXACT_V2_HD constexpr bool valid_ptr_y(std::uintptr_t p) noexcept {
    return p != 0u && (p & 3u) == 0u;
}

/// Eligibility check for 1, 2, or 3 Q8_0 matrices sharing x_q8_1.
STRATA_Q8_TC_EXACT_V2_HD constexpr bool eligible_multi(
    int mode, bool multi_exact, int n_in, int ncols, int max_cols, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok) return false;
    if (mode < 1 || mode > 3) return false;
    if (!multi_exact) return false;
    const int min_c = min_cols_for_mode(mode);
    const int cap_c = (max_cols < kMaxColsT16) ? max_cols : kMaxColsT16;
    if (ncols < min_c || ncols > cap_c) return false;
    if (n_in < kSubChunkElems || (n_in % kSubChunkElems) != 0) return false;
    if (!valid_ptr_x(x_ptr)) return false;

    if (n0 <= 0 || !valid_ptr_w(w0) || !valid_ptr_y(y0)) return false;
    if (n1 < 0 || n2 < 0) return false;
    if (n1 == 0 && n2 > 0) return false;
    if (n1 > 0 && (!valid_ptr_w(w1) || !valid_ptr_y(y1))) return false;
    if (n2 > 0 && (!valid_ptr_w(w2) || !valid_ptr_y(y2))) return false;

    const std::int64_t total_out = std::int64_t(n0) + std::int64_t(n1) + std::int64_t(n2);
    if (total_out < kMinTotalOut || total_out > 0x3fffffff) return false;
    return true;
}

STRATA_Q8_TC_EXACT_V2_HD constexpr bool eligible_single(
    int mode, bool multi_exact, int n_in, int n_out, int ncols, int max_cols,
    std::uintptr_t w_ptr, std::uintptr_t x_ptr, std::uintptr_t y_ptr,
    bool backend_ok = kBackendSupported) noexcept {
    return eligible_multi(mode, multi_exact, n_in, ncols, max_cols, x_ptr,
                          w_ptr, y_ptr, n_out, 0u, 0u, 0, 0u, 0u, 0, backend_ok);
}

/// Whether STRATA_Q8_TC_EXACT_V2 takes precedence over non-0-ULP dense_i8_tc in native_mmvq.
STRATA_Q8_TC_EXACT_V2_HD constexpr bool blocks_dense_tc(
    int mode, bool multi_exact, int type_id, int n_out, int ncols, int max_cols,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok || mode < 1 || mode > 3 || !multi_exact) return false;
    if (type_id != kTypeIdQ8_0) return false;
    if (n_out < kMinTotalOut) return false;
    const int min_c = min_cols_for_mode(mode);
    const int cap_c = (max_cols < kMaxColsT16) ? max_cols : kMaxColsT16;
    return ncols >= min_c && ncols <= cap_c;
}

/// Exact paired K_CHUNK=512 stage descriptor for warp-slice w (0..3) and iteration it (0, 2, 4, ...).
/// Each stage packs up to 2 consecutive 256-elem chunks of the SAME warp-slice w:
///   chunk0 = w + 4 * it        (always in [0, chunks))
///   chunk1 = w + 4 * (it + 1)  (if < chunks, else -1)
struct StageSpec {
    int w;
    int chunk0;
    int chunk1;
    bool is_first;
    bool is_last;
};

STRATA_Q8_TC_EXACT_V2_HD constexpr StageSpec stage_spec(int w, int it, int chunks) noexcept {
    const int c0 = w + 4 * it;
    const int c1 = (w + 4 * (it + 1) < chunks) ? (w + 4 * (it + 1)) : -1;
    const bool first = (it == 0);
    const bool last = (w + 4 * (it + 2) >= chunks);
    return StageSpec{w, c0, c1, first, last};
}

STRATA_Q8_TC_EXACT_V2_HD constexpr StageSpec next_stage_spec(int w, int it, int chunks) noexcept {
    const bool last = (w + 4 * (it + 2) >= chunks);
    const int nw = last ? (w + 1) : w;
    const int nit = last ? 0 : (it + 2);
    if (nw >= 4 || nw >= chunks) {
        return StageSpec{-1, -1, -1, false, false};
    }
    return stage_spec(nw, nit, chunks);
}

STRATA_Q8_TC_EXACT_V2_HD constexpr int cta_count(int n, int bm) noexcept {
    return (n > 0) ? ((n + bm - 1) / bm) : 0;
}

}  // namespace strata::kernels::q8_tc_exact_v2

#undef STRATA_Q8_TC_EXACT_V2_HD
