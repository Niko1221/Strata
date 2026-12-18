// engine/include/strata/kernels/t32_dense_exact_contract.hpp
// Pure host+device contract for STRATA_T32_DENSE_EXACT=1|2|3:
//   - 512-thread (2 CTAs/SM) single-pass 0-ULP Q6_K Tensor Core MMVQ for T = 17..32
//     (eliminates 2x16 scalar DP4A split on 420 MiB Q6_K lm_head & Q6_K dense projections)
//   - 512-thread (2 CTAs/SM) single-pass 0-ULP Q8_0 Tensor Core MMVQ for T = 17..32
//     (1/2/3-matrix fused, 2x sw register reuse across NTILES=2, hides barrier stalls)
// Strictly default-OFF (unset / 0 -> 100% stock), CUDA sm_80+ only, compiled only when
// STRATA_VERIFY_MAX_T > 16 (+0 B on MAX_T<=16 and B=1).
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRATA_T32_DENSE_EXACT_HD __host__ __device__
#else
#define STRATA_T32_DENSE_EXACT_HD
#endif

namespace strata::kernels::t32_dense_exact {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
inline constexpr bool kBackendSupported = true;
#else
inline constexpr bool kBackendSupported = false;
#endif

// Common T=17..32 512-thread (2 CTAs/SM) geometry: 8 KW x 2 TW x 32 lanes, NTILES=2 (32 cols)
inline constexpr int kTypeQ8_0 = 8;
inline constexpr int kTypeQ6_K = 14;
inline constexpr int kMinCols = 17;
inline constexpr int kMaxCols = 32;
inline constexpr int kTileRows = 8;          // BM = 8 (mma.m8n8k16_z, 2x CTAs/SM, 0 spill)
inline constexpr int kTileCols = 32;         // BN = 32 (TW=2 x NTILES=2 x 8)
inline constexpr int kWarpsK = 8;
inline constexpr int kWarpsT = 2;
inline constexpr int kNTiles = 2;
inline constexpr int kThreads = kWarpsK * kWarpsT * 32;  // 512 threads (2 CTAs/SM on sm_80..sm_120)
inline constexpr int kBlockElems = 32;
inline constexpr int kChunkElems = 256;      // 8 Q8_0 / 8 Q8_1 blocks = 1 Q6_K superblock
inline constexpr int kBlockXBytes = 36;      // sizeof(Q81Block)
inline constexpr int kChunkXBytes = 8 * kBlockXBytes;  // 288 B = 18 x 16 B
inline constexpr int kChunkXU4 = kChunkXBytes / 16;    // 18
inline constexpr int kSmemXStride = 304;     // 76 words -> 76 % 32 = 12 (0 bank conflicts)
inline constexpr int kStageXTotal = kTileCols * kChunkXU4;  // 576 uint4s (512 + 64)
inline constexpr int kMinTotalOut = 256;

// Q8_0 2-CTA/SM fast layout (23.25 KiB SMEM -> 46.5 KiB for 2 CTAs/SM <= 100 KiB)
inline constexpr int kQ8BlockWBytes = 34;
inline constexpr int kQ8ChunkWBytes = 8 * kQ8BlockWBytes;  // 272 B = 17 x 16 B
inline constexpr int kQ8ChunkWU4 = kQ8ChunkWBytes / 16;    // 17
inline constexpr int kQ8SmemWStride = 272;                 // 68 words -> 68 % 32 = 4 (0 bank conflicts)
inline constexpr int kQ8StageWCount = kTileRows * kQ8ChunkWU4;  // 136 uint4s (<= 512)
inline constexpr std::size_t kQ8StageBytes =
    std::size_t(2) * (std::size_t(kTileRows) * kQ8SmemWStride + std::size_t(kTileCols) * kSmemXStride);
inline constexpr std::size_t kQ8RedBytes =
    std::size_t(kWarpsK) * 2u * kTileCols * kTileRows * sizeof(float);  // 16,384 B (2-pass epi)
inline constexpr std::size_t kQ8SmemBytes = (kQ8StageBytes > kQ8RedBytes) ? kQ8StageBytes : kQ8RedBytes;

static_assert(kQ8StageBytes == 23808u, "Q8 fast staging SMEM must be 23.25 KiB");
static_assert(kQ8RedBytes == 16384u && kQ8RedBytes <= kQ8StageBytes, "Q8 2-pass epilogue fits inside staging union");
static_assert(kQ8SmemBytes == 23808u && 2u * (kQ8SmemBytes + 1024u) <= 101376u, "Q8 fast fits 2 CTAs/SM");
static_assert(kQ8StageWCount <= kThreads, "Q8 W staging <= 1 cp.async/thread");

// Q6_K 2-CTA/SM w32 layout (45.25 KiB SMEM <= 48 KiB default, 2 CTAs/SM <= 99 KiB carveout)
inline constexpr int kQ6BlockWBytes = 210;   // ql[128] + qh[64] + scales[16] + half d
inline constexpr int kQ6StageWU4 = 14;       // ceil((14 + 210) / 16) = 14 uint4s (224 B)
inline constexpr int kQ6SmemWStride = 240;   // 60 words -> 60 % 32 = 28 (0 bank conflicts)
inline constexpr int kQ6StageWCount = kTileRows * kQ6StageWU4;  // 112 uint4s (<= 512)
inline constexpr int kQ6SmemWSlotBytes = kTileRows * kQ6SmemWStride;  // 1,920 B
inline constexpr std::size_t kQ6SmemWBytes = 2u * std::size_t(kQ6SmemWSlotBytes);  // 3,840 B
inline constexpr std::size_t kQ6SmemXBytes = std::size_t(kTileCols) * kSmemXStride;  // 9,728 B
inline constexpr std::size_t kQ6SmemSumBytes =
    std::size_t(kWarpsK) * 4u * kTileCols * kTileRows * sizeof(float);  // 32,768 B (1-pass epi)
inline constexpr std::size_t kQ6SmemTotalBytes = kQ6SmemWBytes + kQ6SmemXBytes + kQ6SmemSumBytes;  // 46,336 B

static_assert(kQ6StageWU4 * 16 == 224 && (14 + kQ6BlockWBytes) <= kQ6StageWU4 * 16,
              "14 uint4s must cover any 2B-aligned 210B Q6_K superblock");
static_assert(kQ6SmemTotalBytes == 46336u && (kQ6SmemTotalBytes + 1024u) <= 49152u,
              "Q6_K w32 SMEM must stay <= 48 KiB static limit");
static_assert(2u * (kQ6SmemTotalBytes + 1024u) <= 101376u,
              "Q6_K w32 must fit 2 CTAs/SM inside 99 KiB carveout");
static_assert(kQ6StageWCount <= kThreads, "Q6 W staging <= 1 cp.async/thread");
static_assert(kStageXTotal <= 2 * kThreads, "X staging <= 2 cp.async/thread");

/// Strict fail-closed parser for STRATA_T32_DENSE_EXACT:
///   unset / "" / "0" / invalid -> 0 (OFF, 100% byte-identical stock)
///   "1"                        -> 1 (ON: Q8_0 2-CTA/SM fast + Q6_K w32 single-pass, T=17..32)
///   "2"                        -> 2 (ON: Q6_K w32 single-pass ONLY, T=17..32)
///   "3"                        -> 3 (ON: Q8_0 2-CTA/SM fast ONLY, T=17..32)
STRATA_T32_DENSE_EXACT_HD constexpr int parse_mode(const char* v, bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok) return 0;
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    if (v[0] == '3') return 3;
    return 0;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool q8_enabled(int mode) noexcept {
    return mode == 1 || mode == 3;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool q6_enabled(int mode) noexcept {
    return mode == 1 || mode == 2;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool valid_ptr_16(std::uintptr_t p) noexcept {
    return p != 0u && (p & 15u) == 0u;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool valid_ptr_4(std::uintptr_t p) noexcept {
    return p != 0u && (p & 3u) == 0u;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool valid_ptr_2(std::uintptr_t p) noexcept {
    return p != 0u && (p & 1u) == 0u;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool eligible_q8_multi(
    int mode, bool multi_exact, int n_in, int ncols, int max_verify_t, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok || !q8_enabled(mode) || !multi_exact || max_verify_t <= 16) return false;
    const int cap_c = (max_verify_t < kMaxCols) ? max_verify_t : kMaxCols;
    if (ncols < kMinCols || ncols > cap_c) return false;
    if (n_in < kChunkElems || (n_in % kChunkElems) != 0) return false;
    if (!valid_ptr_16(x_ptr)) return false;
    if (n0 <= 0 || !valid_ptr_16(w0) || !valid_ptr_4(y0)) return false;
    if (n1 < 0 || n2 < 0) return false;
    if (n1 == 0 && n2 > 0) return false;
    if (n1 > 0 && (!valid_ptr_16(w1) || !valid_ptr_4(y1))) return false;
    if (n2 > 0 && (!valid_ptr_16(w2) || !valid_ptr_4(y2))) return false;
    const std::int64_t total_out = std::int64_t(n0) + std::int64_t(n1) + std::int64_t(n2);
    return total_out >= kMinTotalOut && total_out <= 0x3fffffff;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool eligible_q6_single(
    int mode, bool multi_exact, int n_in, int n_out, int ncols, int max_verify_t,
    std::uintptr_t w_ptr, std::uintptr_t x_ptr, std::uintptr_t y_ptr,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok || !q6_enabled(mode) || !multi_exact || max_verify_t <= 16) return false;
    const int cap_c = (max_verify_t < kMaxCols) ? max_verify_t : kMaxCols;
    if (ncols < kMinCols || ncols > cap_c) return false;
    if (n_in < kChunkElems || (n_in % kChunkElems) != 0) return false;
    if (n_out < kMinTotalOut) return false;
    return valid_ptr_2(w_ptr) && valid_ptr_16(x_ptr) && valid_ptr_4(y_ptr);
}

struct MultiGrid {
    int b0 = 0;
    int b1 = 0;
    int total = 0;
};

STRATA_T32_DENSE_EXACT_HD constexpr MultiGrid compute_multi_grid(int n0, int n1, int n2) noexcept {
    MultiGrid mg{};
    if (n0 <= 0) return mg;
    const int c0 = (n0 + kTileRows - 1) / kTileRows;
    const int c1 = (n1 > 0) ? ((n1 + kTileRows - 1) / kTileRows) : 0;
    const int c2 = (n2 > 0) ? ((n2 + kTileRows - 1) / kTileRows) : 0;
    mg.b0 = c0;
    mg.b1 = c0 + c1;
    mg.total = c0 + c1 + c2;
    return mg;
}

// Exact Q6KTraits lane = 4*kw + w4 coordinate map
struct Q6KwCoords {
    int n;
    int sub32;
    int half16;
    int b0;
    int b1;
    int ql_off;
    int qh_off;
    int vh_shift;
    int sc0_idx;
    int sc1_idx;
};

STRATA_T32_DENSE_EXACT_HD constexpr Q6KwCoords q6_kw_coords(int kw) noexcept {
    const int n = kw >> 2;
    const int sub32 = (kw >> 1) & 1;
    const int half16 = kw & 1;
    const int b0 = 4 * n + sub32;
    const int sc0 = 8 * n + 2 * sub32 + half16;
    return {n, sub32, half16, b0, b0 + 2, 16 * kw, 32 * n + 16 * half16, 2 * sub32, sc0, sc0 + 4};
}

// Exact 4-warp-slice chunk schedule (kbx = w + 4*it for w=0..3)
STRATA_T32_DENSE_EXACT_HD constexpr bool chunk_is_first_it(int chunk) noexcept {
    return chunk < 4;
}

STRATA_T32_DENSE_EXACT_HD constexpr bool chunk_is_last_it(int chunk, int chunks) noexcept {
    return (chunk + 4) >= chunks;
}

STRATA_T32_DENSE_EXACT_HD constexpr int chunk_warp(int chunk) noexcept {
    return chunk & 3;
}

STRATA_T32_DENSE_EXACT_HD constexpr int next_chunk(int chunk, int chunks) noexcept {
    return ((chunk + 4) >= chunks) ? ((chunk & 3) + 1) : (chunk + 4);
}

}  // namespace strata::kernels::t32_dense_exact
