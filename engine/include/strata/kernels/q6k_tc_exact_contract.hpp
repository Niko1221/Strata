// include/strata/kernels/q6k_tc_exact_contract.hpp - Pure-C++ geometry, parser, schedule, and
// SMEM/eligibility contract for STRATA_Q6K_TC_EXACT=1|2 (opt-in 0-ULP coalesced cp.async.cg +
// exact-4 mma.m16n8k16 Q6_K wide MMVQ for ncols = 9..16, CUDA sm_80+).
//
// Dependency-free header shared verbatim between q6k_tc_exact.cuh, native_mmvq.cu, and host CPU tests.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q6K_TC_EXACT_HD __host__ __device__
#else
#define STRATA_Q6K_TC_EXACT_HD
#endif

namespace strata::kernels::q6k_tc_exact {

constexpr int kTypeQ6K = 14;
constexpr int kBlockElems = 256;          // 1 Q6_K superblock = 256 elements = 8 Q8_1 blocks
constexpr int kBlockWBytes = 210;         // sizeof(Q6KBlock): ql[128] + qh[64] + scales[16] + half d (2B)
constexpr int kBlockXBytes = 36;          // sizeof(Q81Block): half2 ds (4B) + int8_t qs[32] (32B)
constexpr int kQ8BlocksPerChunk = 8;      // 8 Q8_1 blocks per Q6_K superblock
constexpr int kChunkXBytes = kQ8BlocksPerChunk * kBlockXBytes;  // 288 B = 18 * 16 B (0 mod 16 exact)
constexpr int kStageWU4 = 14;             // ceil((14 + 210) / 16) = 14 uint4s (224 B) cover any 2B-aligned block
constexpr int kChunkXU4 = kChunkXBytes / 16;  // 18 uint4s per col per superblock

constexpr int kTileRows = 16;             // BM = 16 rows per CTA
constexpr int kTileCols = 16;             // BN = 16 padded token cols (TW = 2 x 8 cols)
constexpr int kWarpsK = 8;                // KW = 8 warps: kw = (n<<2) | (sub32<<1) | half16 == lane >> 2
constexpr int kWarpsT = 2;                // TW = 2 warps: tw = 0 (cols 0..7), tw = 1 (cols 8..15)
constexpr int kThreadsPerCta = kWarpsK * kWarpsT * 32;  // 512 threads

// Exact disjoint 512-thread cp.async.cg staging partition (1 load per thread, 0 overlap, 0 idle threads):
//   tid in [0..223]:   224 weight uint4s  (16 rows x 14 segments)
//   tid in [224..511]: 288 activation uint4s (16 cols x 18 segments)
constexpr int kStageWCount = kTileRows * kStageWU4;     // 224
constexpr int kStageXCount = kTileCols * kChunkXU4;     // 288
constexpr int kStageXBaseTid = kStageWCount;            // 224

// Pad sw row stride 224 -> 240 B (60 words = 15 * 16 B; 60 mod 32 == 28 -> 0 SMEM bank conflicts across g=0..7, tig=0..3).
// Pad sx row stride 288 -> 304 B (76 words = 19 * 16 B; 76 mod 32 == 12 -> 0 SMEM bank conflicts across g=0..7, tig=0..3).
// Double-buffered sw (7.5 KiB) + single-buffered L2-resident sx (4.75 KiB) + persistent sm.sum (32 KiB)
// eliminates all 16 sum_w registers (cutting peak live GPRs from ~84 -> ~52 so __launch_bounds__(512, 2)
// compiles at REG <= 64, STACK:0, LOCAL:0 with 2 CTAs/SM = 32 warps/SM on sm_80..sm_120!) and merges
// the 2-pass epilogue into a single 0-bank-conflict reduction pass.
constexpr int kSmemWStride = 240;
constexpr int kSmemXStride = 304;
constexpr int kSmemWSlotBytes = kTileRows * kSmemWStride;      // 3,840 B per sw double-buffer slot
constexpr int kSmemWBytes = 2 * kSmemWSlotBytes;               // 7,680 B (7.50 KiB)
constexpr int kSmemXBytes = kTileCols * kSmemXStride;          // 4,864 B (4.75 KiB, single-buffered L2-resident)
constexpr int kRedStride = 16;                                 // 16-float stride -> 0 bank conflicts on epilogue read
constexpr int kSmemSumBytes = kWarpsK * 4 * kTileCols * kRedStride * 4;  // 32,768 B (32.00 KiB)
constexpr int kSmemTotalBytes = kSmemWBytes + kSmemXBytes + kSmemSumBytes;  // 45,312 B (44.25 KiB <= 48 KiB static)

static_assert(kStageWU4 * 16 == 224 && (14 + kBlockWBytes) <= kStageWU4 * 16,
              "14 uint4s must cover any 2-byte aligned 210B Q6_K superblock");
static_assert(kChunkXBytes == 288 && (kChunkXBytes % 16) == 0, "Q8_1 256-elem chunk must be 16B aligned");
static_assert(kStageWCount + kStageXCount == kThreadsPerCta,
              "weight + activation cp.async loads must partition 512 threads 1:1");
static_assert(kSmemWStride == 240 && (kSmemWStride % 16) == 0 && kSmemWStride >= kStageWU4 * 16,
              "padded sw stride must be 16B aligned and >= 224 B");
static_assert(kSmemXStride == 304 && (kSmemXStride % 16) == 0 && kSmemXStride >= kChunkXBytes,
              "padded sx stride must be 16B aligned and >= 288 B");
static_assert(kSmemTotalBytes == 45312 && (kSmemTotalBytes + 1024) <= 49152 &&
                  2 * (kSmemTotalBytes + 1024) <= 101376,
              "static SMEM must fit <= 48 KiB default limit and 2 CTAs/SM inside 99 KiB opt-in carveout");

/// Strict parse for STRATA_Q6K_TC_EXACT:
///   "1" -> mode 1: ncols in [9..16], n_out >= 256 (all dense Q6_K projections)
///   "2" -> mode 2: ncols in [9..16], n_out >= 1024 (large Q6_K projections incl. lm_head)
///   anything else (nullptr, "", "0", "01", "3", "true", ...) -> 0 (OFF, stock path byte-identical)
STRATA_Q6K_TC_EXACT_HD constexpr int parse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return 0;
}

/// Minimum n_out threshold for the selected mode (0 if mode disabled).
STRATA_Q6K_TC_EXACT_HD constexpr int min_n_out_for_mode(int mode) noexcept {
    return mode == 1 ? 256 : (mode == 2 ? 1024 : 0);
}

/// Host-testable shape, alignment, and eligibility predicate.
/// Note: Q6KBlock has alignof == 2 (210B stride), so weights only requires 2B alignment;
/// unaligned 16B edge slices are handled with zero-OOB cp.async.cg + scalar boundary fixup.
STRATA_Q6K_TC_EXACT_HD constexpr bool eligible(int mode, bool multi_exact, int n_in, int n_out, int ncols,
                                               int max_cols, std::uintptr_t w_addr, std::uintptr_t x_addr,
                                               std::uintptr_t y_addr, bool is_device_mem,
                                               bool arch_sm80_ok) noexcept {
    const int min_no = min_n_out_for_mode(mode);
    return min_no > 0 && multi_exact && arch_sm80_ok && is_device_mem &&
           (n_in >= kBlockElems) && ((n_in % kBlockElems) == 0) &&
           (n_out >= min_no) &&
           (ncols > 8) && (ncols <= kTileCols) && (ncols <= max_cols) &&
           ((w_addr & 1u) == 0u) && ((x_addr & 15u) == 0u) && ((y_addr & 3u) == 0u);
}

/// Whether STRATA_Q6K_TC_EXACT=1|2 should be tried before non-0-ULP dense_i8_tc in native_mmvq.
/// True ONLY for Q6_K (type 14) in ncols=9..16 with multi_exact enabled and n_out >= min_n_out_for_mode(mode),
/// leaving Q8_0/Q4_K/Q5_K/IQ4_XS, small n_out under mode=2, and !multi_exact untouched.
STRATA_Q6K_TC_EXACT_HD constexpr bool blocks_dense_tc(int mode, bool multi_exact, int ggml_type,
                                                      int n_out, int ncols, int max_cols) noexcept {
    const int min_no = min_n_out_for_mode(mode);
    return min_no > 0 && multi_exact && ggml_type == kTypeQ6K &&
           n_out >= min_no && ncols > 8 && ncols <= kTileCols && ncols <= max_cols;
}

/// Exact warp kw (0..7) coordinate mapping matching Q6KTraits lane = 4 * kw + w4 (w4 in 0..3).
struct KwCoords {
    int n;          // 0..1 (128-elem superblock half = lane / 16)
    int sub32;      // 0..1 (pair index within half = (lane % 16) / 8)
    int half16;     // 0..1 (16-elem half inside Q8_1 block = (lane % 8) / 4)
    int b0;         // 0,1,4,5 (Q8_1 block for i=0 = 4*n + sub32)
    int b1;         // 2,3,6,7 (Q8_1 block for i=1 = b0 + 2)
    int ql_off;     // 16 * kw (byte offset into Q6KBlock::ql[128])
    int qh_off;     // 32 * n + 16 * half16 (byte offset into Q6KBlock::qh[64])
    int vh_shift;   // 2 * sub32 (0 or 2)
    int sc0_idx;    // 8 * n + 2 * sub32 + half16 (index into Q6KBlock::scales[16] for i=0)
    int sc1_idx;    // sc0_idx + 4 (index into Q6KBlock::scales[16] for i=1)
};

STRATA_Q6K_TC_EXACT_HD constexpr KwCoords kw_coords(int kw) noexcept {
    const int n = kw >> 2;
    const int sub32 = (kw >> 1) & 1;
    const int half16 = kw & 1;
    const int b0 = 4 * n + sub32;
    const int sc0 = 8 * n + 2 * sub32 + half16;
    return {n, sub32, half16, b0, b0 + 2, 16 * kw, 32 * n + 16 * half16, 2 * sub32, sc0, sc0 + 4};
}

/// Exact single-register chunk step schedule matching native_mmvq_multi_kernel's WARPS=4
/// (kbx = w + 4 * it for w = 0..3, it = 0..nit(w)-1).
STRATA_Q6K_TC_EXACT_HD constexpr bool chunk_is_first_it(int chunk) noexcept {
    return chunk < 4;
}

STRATA_Q6K_TC_EXACT_HD constexpr bool chunk_is_last_it(int chunk, int chunks) noexcept {
    return (chunk + 4) >= chunks;
}

STRATA_Q6K_TC_EXACT_HD constexpr int chunk_warp(int chunk) noexcept {
    return chunk & 3;
}

STRATA_Q6K_TC_EXACT_HD constexpr int next_chunk(int chunk, int chunks) noexcept {
    return ((chunk + 4) >= chunks) ? ((chunk & 3) + 1) : (chunk + 4);
}

}  // namespace strata::kernels::q6k_tc_exact

#undef STRATA_Q6K_TC_EXACT_HD
