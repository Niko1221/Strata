// include/strata/kernels/q8_tc_exact_contract.hpp - Pure-C++ geometry, parser, schedule, and
// SMEM/eligibility contract for STRATA_Q8_TC_EXACT=1|2 (opt-in 0-ULP coalesced cp.async.cg +
// exact-8 mma.m16n8k16 Q8_0 wide MMVQ for ncols = 9..16, CUDA sm_80+).
//
// Dependency-free header shared verbatim between q8_tc_exact.cuh, native_mmvq.cu, and host CPU tests.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q8_TC_EXACT_HD __host__ __device__
#else
#define STRATA_Q8_TC_EXACT_HD
#endif

namespace strata::kernels::q8_tc_exact {

constexpr int kTypeQ80 = 8;
constexpr int kBlockElems = 32;
constexpr int kBlockWBytes = 34;          // sizeof(Q80Block): half d (2B) + int8_t qs[32] (32B)
constexpr int kBlockXBytes = 36;          // sizeof(Q81Block): half2 ds (4B) + int8_t qs[32] (32B)
constexpr int kChunkBlocks = 8;           // 8 Q8_0 / Q8_1 blocks = 256 elements per chunk
constexpr int kChunkElems = kChunkBlocks * kBlockElems;    // 256
constexpr int kChunkWBytes = kChunkBlocks * kBlockWBytes;  // 272 B = 17 * 16 B (0 mod 16 exact!)
constexpr int kChunkXBytes = kChunkBlocks * kBlockXBytes;  // 288 B = 18 * 16 B (0 mod 16 exact!)
constexpr int kChunkWU4 = kChunkWBytes / 16;               // 17 uint4s per row per chunk
constexpr int kChunkXU4 = kChunkXBytes / 16;               // 18 uint4s per col per chunk

constexpr int kTileRows = 16;             // BM = 16 rows per CTA
constexpr int kTileCols = 16;             // BN = 16 padded token cols (TW = 2 x 8 cols)
constexpr int kWarpsK = 8;                // KW = 8 warps (1 block b_w = kw per warp)
constexpr int kWarpsT = 2;                // TW = 2 warps (nt = 0 for cols 0..7, nt = 1 for cols 8..15)
constexpr int kThreadsPerCta = kWarpsK * kWarpsT * 32;     // 512 threads

constexpr int kStageWCount = kTileRows * kChunkWU4;        // 16 * 17 = 272 uint4s (tid < 272 -> 1 cp.async/thr)
constexpr int kStageXCount = kTileCols * kChunkXU4;        // 16 * 18 = 288 uint4s (tid >= 224 -> 1 cp.async/thr)
constexpr int kStageXBaseTid = kThreadsPerCta - kStageXCount;  // 224

// Pad sx row stride 288 -> 304 B (76 words = 19 * 16 B; 76 mod 32 == 12 -> 0 SMEM bank conflicts across g=0..7).
constexpr int kSmemXStride = 304;
constexpr int kSmemWBytes = 2 * kTileRows * kChunkWBytes;  // 8,704 B
constexpr int kSmemXBytes = 2 * kTileCols * kSmemXStride;  // 9,728 B
constexpr int kSmemStageBytes = kSmemWBytes + kSmemXBytes; // 18,432 B (18.00 KiB)
constexpr int kRedStride = 16;                             // 16-float stride -> 0 bank conflicts on epilogue read
constexpr int kSmemRedBytes = kWarpsK * 2 * kTileCols * kRedStride * 4;  // 16,384 B (<= 18,432 B union!)
constexpr int kSmemTotalBytes = kSmemStageBytes > kSmemRedBytes ? kSmemStageBytes : kSmemRedBytes;

static_assert(kChunkWBytes == 272 && (kChunkWBytes % 16) == 0, "Q8_0 256-elem chunk must be 16B aligned");
static_assert(kChunkXBytes == 288 && (kChunkXBytes % 16) == 0, "Q8_1 256-elem chunk must be 16B aligned");
static_assert(kSmemXStride == 304 && (kSmemXStride % 16) == 0, "padded sx stride must be 16B aligned");
static_assert(kSmemStageBytes == 18432 && kSmemRedBytes <= kSmemStageBytes, "reduction union must fit in 18 KiB");
static_assert(kStageWCount <= kThreadsPerCta && kStageXCount <= kThreadsPerCta, "1 cp.async per thread per stage");

/// Strict parse for STRATA_Q8_TC_EXACT:
///   "1" -> mode 1: ncols in [9..16], n_out >= 256 (all dense Q8_0 projections)
///   "2" -> mode 2: ncols in [9..16], n_out >= 1024 (large Q8_0 projections; smaller n_out uses fallback)
///   anything else (nullptr, "", "0", "01", "3", "true", ...) -> 0 (OFF, stock path byte-identical)
STRATA_Q8_TC_EXACT_HD constexpr int parse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return 0;
}

/// Minimum n_out threshold for the selected mode (0 if mode disabled).
STRATA_Q8_TC_EXACT_HD constexpr int min_n_out_for_mode(int mode) noexcept {
    return mode == 1 ? 256 : (mode == 2 ? 1024 : 0);
}

/// Host-testable shape, alignment, and eligibility predicate.
STRATA_Q8_TC_EXACT_HD constexpr bool eligible(int mode, bool multi_exact, int n_in, int n_out, int ncols,
                                              int max_cols, std::uintptr_t w_addr, std::uintptr_t x_addr,
                                              std::uintptr_t y_addr, bool is_device_mem,
                                              bool arch_sm80_ok) noexcept {
    const int min_no = min_n_out_for_mode(mode);
    return min_no > 0 && multi_exact && arch_sm80_ok && is_device_mem &&
           (n_in >= kChunkElems) && ((n_in % kChunkElems) == 0) &&
           (n_out >= min_no) &&
           (ncols > 8) && (ncols <= kTileCols) && (ncols <= max_cols) &&
           ((w_addr & 15u) == 0u) && ((x_addr & 15u) == 0u) && ((y_addr & 3u) == 0u);
}

/// Whether STRATA_Q8_TC_EXACT=1|2 takes precedence over non-0-ULP dense_i8_tc in native_mmvq.
/// Blocks dense_i8_tc ONLY for Q8_0 (type 8) in ncols=9..16 when active, leaving Q6_K/Q4_K/Q5_K/IQ4_XS untouched.
STRATA_Q8_TC_EXACT_HD constexpr bool blocks_dense_tc(int mode, int ggml_type, int ncols, int max_cols) noexcept {
    return mode > 0 && ggml_type == kTypeQ80 && ncols > 8 && ncols <= kTileCols && ncols <= max_cols;
}

/// Exact (w, it) -> chunk step metadata matching native_mmvq_multi_kernel's WARPS=4 (kbx = b_w + 8*w + 32*it) order.
struct StepInfo {
    int w;             // [0..3] equivalent to threadIdx.y in native_mmvq_multi_kernel
    int it;            // [0..ceil(chunks/4)-1] equivalent to kbx += 32 loop iteration
    int chunk;         // w + 4 * it in [0..chunks-1]
    bool is_first_it;  // it == 0 (start fresh tmp_w = 0.0f)
    bool is_last_it;   // w + 4*(it+1) >= chunks (fold tmp_w into sum_w in exact w=0..3 order)
};

STRATA_Q8_TC_EXACT_HD constexpr StepInfo step_info(int w, int it, int chunks) noexcept {
    return {w, it, w + 4 * it, it == 0, (w + 4 * (it + 1)) >= chunks};
}

STRATA_Q8_TC_EXACT_HD constexpr int next_chunk_after(int w, int it, int chunks) noexcept {
    const bool last = (w + 4 * (it + 1)) >= chunks;
    return last ? (w + 1) : (w + 4 * (it + 1));
}

}  // namespace strata::kernels::q8_tc_exact

#undef STRATA_Q8_TC_EXACT_HD
