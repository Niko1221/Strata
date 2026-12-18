// engine/include/strata/kernels/q8_tc_exact_w32_contract.hpp
// Pure host+device contract for single-pass 0-ULP Q8_0 Tensor Core MMVQ at T = 17..32
// (sm_80+, opt-in via STRATA_BATCH_WINDOW_PLANNER=1|2 on STRATA_WINDOW_MAX_T > 16 builds).
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRATA_Q8_TC_EXACT_W32_HD __host__ __device__
#else
#define STRATA_Q8_TC_EXACT_W32_HD
#endif

namespace strata::kernels::q8_tc_exact_w32 {

// Backend support: CUDA only; compile-time OFF on HIP, gfx906, Metal, and SYCL.
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
inline constexpr bool kBackendSupported = true;
#else
inline constexpr bool kBackendSupported = false;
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
inline constexpr int kSubChunksPerStage = 1;  // single K_CHUNK=256 double-buffered (<= 32 KiB SMEM)

// Column & tile bounds (strictly covers T = 17..32; T <= 16 belongs to stock / q8-tc-exact-v2)
inline constexpr int kMinCols = 17;
inline constexpr int kMaxCols = 32;
inline constexpr int kTileWarpsT = 4;        // TW = 4 -> 4 x 8 = 32 token columns
inline constexpr int kTileCols = kTileWarpsT * 8;   // 32
inline constexpr int kThreads = kTileWarpsT * 8 * 32;  // 1024 (8 KW x 4 TW x 32 lanes)
inline constexpr int kMinTotalOut = 256;
inline constexpr int kBm8MaxTotalOut = 2048;  // total_out <= 2048 -> BM=8 (256 CTAs @ 2048, 1-pass epi)
inline constexpr int kMaxMatrices = 3;
inline constexpr int kTypeIdQ8_0 = 8;

static_assert(kSubChunkWBytes == 272 && (kSubChunkWBytes % 16) == 0, "sw sub-chunk must be 16B-aligned");
static_assert(kSubChunkXBytes == 288 && (kSubChunkXBytes % 16) == 0, "sx sub-chunk must be 16B-aligned");
static_assert((kSmemWStride % 16) == 0 && ((kSmemWStride / 4) % 32) == 4, "sw stride must be 0-bank-conflict");
static_assert((kSmemXStride % 16) == 0 && ((kSmemXStride / 4) % 32) == 12, "sx stride must be 0-bank-conflict");
static_assert(kSmemXStride >= kSubChunkXBytes, "sx stride must hold 8 Q8_1 blocks");

// Static SMEM & thread-staging layout for BM=8 and BM=16 (both exact 32.0 KiB <= 48 KiB limit).
template<int BM>
struct Layout {
    static constexpr int kTileRows = BM;
    static constexpr int kTileColsW = kTileCols;
    static constexpr int kBlockThreads = kThreads;
    static constexpr int kStageWTransfers = BM * kSubChunkWU4;            // 272 (BM=16) or 136 (BM=8)
    static constexpr int kStageXTransfers = kTileCols * kSubChunkXU4;     // 576 (32 x 18)
    static constexpr int kStageXBaseTid = kBlockThreads - kStageXTransfers;  // 448
    static constexpr bool kSinglePassEpilogue = (BM == 8);
    static constexpr int kRedSlices = kSinglePassEpilogue ? 4 : 2;
    static constexpr std::size_t kStageBytes =
        std::size_t(2) * std::size_t(kSubChunksPerStage) *
        (std::size_t(BM) * std::size_t(kSmemWStride) + std::size_t(kTileCols) * std::size_t(kSmemXStride));
    static constexpr std::size_t kRedBytes =
        std::size_t(8) * std::size_t(kRedSlices) * std::size_t(kTileCols) * std::size_t(BM) * sizeof(float);
    static constexpr std::size_t kSmemBytes = (kStageBytes > kRedBytes) ? kStageBytes : kRedBytes;

    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    static_assert(kStageWTransfers <= kStageXBaseTid, "W and X cp.async.cg thread ranges must be disjoint");
    static_assert(kSmemBytes <= 49152u, "static SMEM must stay <= 48 KiB default limit");
};

static_assert(Layout<16>::kStageBytes == 28160u, "BM=16 staging SMEM must be 27.5 KiB");
static_assert(Layout<8>::kStageBytes == 23808u, "BM=8 staging SMEM must be 23.25 KiB");
static_assert(Layout<16>::kRedBytes == 32768u, "BM=16 2-pass epilogue SMEM must be 32.0 KiB");
static_assert(Layout<8>::kRedBytes == 32768u, "BM=8 1-pass epilogue SMEM must be 32.0 KiB");
static_assert(Layout<16>::kSmemBytes == 32768u, "BM=16 total SMEM must be 32.0 KiB");
static_assert(Layout<8>::kSmemBytes == 32768u, "BM=8 total SMEM must be 32.0 KiB");

STRATA_Q8_TC_EXACT_W32_HD constexpr bool use_bm8(int total_out) noexcept {
    return total_out <= kBm8MaxTotalOut;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr int tile_rows_for(int total_out) noexcept {
    return use_bm8(total_out) ? 8 : 16;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr bool valid_ptr_w(std::uintptr_t p) noexcept {
    return p != 0u && (p & 15u) == 0u;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr bool valid_ptr_x(std::uintptr_t p) noexcept {
    return p != 0u && (p & 15u) == 0u;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr bool valid_ptr_y(std::uintptr_t p) noexcept {
    return p != 0u && (p & 3u) == 0u;
}

/// Eligibility check for 1, 2, or 3 Q8_0 matrices sharing x_q8_1 at T = 17..32.
/// Strictly gated on planner_mode > 0 and max_verify_t > 16 so default-OFF and MAX_T<=16 stay untouched.
STRATA_Q8_TC_EXACT_W32_HD constexpr bool eligible_multi(
    int planner_mode, bool multi_exact, int n_in, int ncols, int max_verify_t, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok) return false;
    if (planner_mode <= 0) return false;
    if (!multi_exact) return false;
    if (max_verify_t <= 16) return false;
    const int cap_c = (max_verify_t < kMaxCols) ? max_verify_t : kMaxCols;
    if (ncols < kMinCols || ncols > cap_c) return false;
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

STRATA_Q8_TC_EXACT_W32_HD constexpr bool eligible_single(
    int planner_mode, bool multi_exact, int n_in, int n_out, int ncols, int max_verify_t,
    std::uintptr_t w_ptr, std::uintptr_t x_ptr, std::uintptr_t y_ptr,
    bool backend_ok = kBackendSupported) noexcept {
    return eligible_multi(planner_mode, multi_exact, n_in, ncols, max_verify_t, x_ptr,
                          w_ptr, y_ptr, n_out, 0u, 0u, 0, 0u, 0u, 0, backend_ok);
}

/// Scalar-arg CTA grid partitioning for 1..3 matrices sharing x_q8_1.
struct MultiGrid {
    int b0 = 0;      // CTAs for matrix 0
    int b1 = 0;      // prefix CTAs for matrices 0 + 1
    int total = 0;   // total CTAs for matrices 0 + 1 + 2
};

STRATA_Q8_TC_EXACT_W32_HD constexpr MultiGrid compute_multi_grid(int bm, int n0, int n1, int n2) noexcept {
    MultiGrid mg{};
    if (bm <= 0 || n0 <= 0) return mg;
    const int c0 = (n0 + bm - 1) / bm;
    const int c1 = (n1 > 0) ? ((n1 + bm - 1) / bm) : 0;
    const int c2 = (n2 > 0) ? ((n2 + bm - 1) / bm) : 0;
    mg.b0 = c0;
    mg.b1 = c0 + c1;
    mg.total = c0 + c1 + c2;
    return mg;
}

/// Stage descriptor for exact 4-warp-slice traversal (w = 0..3, chunk = w + 4 * it).
struct StageSpec {
    int w = 0;
    int chunk = -1;
    bool is_first = false;
    bool is_last = false;
};

STRATA_Q8_TC_EXACT_W32_HD constexpr int warp_slice_count(int w, int chunks) noexcept {
    if (w < 0 || w >= 4 || chunks <= w) return 0;
    return (chunks - 1 - w) / 4 + 1;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr StageSpec stage_spec(int w, int it, int chunks) noexcept {
    StageSpec s{};
    const int n_w = warp_slice_count(w, chunks);
    if (n_w <= 0 || it < 0 || it >= n_w) return s;
    s.w = w;
    s.chunk = w + 4 * it;
    s.is_first = (it == 0);
    s.is_last = (it + 1 >= n_w);
    return s;
}

STRATA_Q8_TC_EXACT_W32_HD constexpr StageSpec next_stage_spec(int w, int it, int chunks) noexcept {
    const int n_w = warp_slice_count(w, chunks);
    if (it + 1 < n_w) return stage_spec(w, it + 1, chunks);
    for (int nw = w + 1; nw < 4; ++nw) {
        if (warp_slice_count(nw, chunks) > 0) return stage_spec(nw, 0, chunks);
    }
    return StageSpec{};
}

}  // namespace strata::kernels::q8_tc_exact_w32
