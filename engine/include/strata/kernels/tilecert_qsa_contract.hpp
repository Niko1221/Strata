// include/strata/kernels/tilecert_qsa_contract.hpp - Pure-C++17 TileCert contract for
// STRATA_TILECERT_QSA=1 (opt-in, default 0=OFF, +0 B SMEM, 0-ULP):
//   - TC-1: STS.128-preserving rotated uint4 write order into SmemTcV2Clean::sK[32][64]
//           eliminating the sm_120 2-way STS.128 bank conflict (4-way at source STS.64)
//           while writing bit-identical bytes at identical SMEM addresses (0 reader change).
//   - TC-2: SmemTcV2Clean::red[4][16][40] (TC_NB + 8 = 40; 10,240 B <= 16,384 B sK union ->
//           +0 B SMEM) + float2 STS.64 epilogue stores eliminating the 4-way scalar STS bank
//           conflict of stock TC_NB + 1 = 33 and halving epilogue SMEM store instructions.
//   - TC-3: 16-byte (4-float) alignment of Prefill::max_blocks (rounding max_cells/idx_block+2
//           up to a multiple of 4: e.g. 8194->8196, 16386->16388, 32770->32772, +2 KiB total
//           across 256 sel_batch rows) so every even AND odd query row scores + qi*max_blocks
//           is 16B aligned (eliminating 50% odd-query lead=2 scalar fallback in QSA top-k/band).
//
// Dependency-free C++17 header: compiles cleanly across CUDA, HIP, Metal, SYCL, and CPU tests.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TILECERT_QSA_HD __host__ __device__
#else
#define STRATA_TILECERT_QSA_HD
#endif

namespace strata::kernels::tilecert_qsa {

constexpr int kIdxHeads = 4;
constexpr int kTcQt = 16;
constexpr int kTcNb = 32;
constexpr int kTc2Bk = 64;

// TC-1 / TC-2 shared-memory geometry inside SmemTcV2Clean union.
constexpr int kSmemSkBytes = kTcNb * kTc2Bk * 8;                    // 16,384 B (uint2[32][64])
constexpr int kRedStrideStock = kTcNb + 1;                          // 33 floats (8,448 B; 4-way scalar STS!)
constexpr int kRedStrideClean = kTcNb + 8;                          // 40 floats (10,240 B; 1-way STS.64!)
constexpr int kSmemRedCleanBytes = kIdxHeads * kTcQt * kRedStrideClean * 4;  // 10,240 B

static_assert(kSmemSkBytes == 16384, "SmemTcV2 sK must stay 16,384 B");
static_assert(kSmemRedCleanBytes == 10240 && kSmemRedCleanBytes <= kSmemSkBytes,
              "TC-2 padded red[4][16][40] must fit inside 16 KiB sK union with +0 B SMEM");
static_assert((kRedStrideClean & 1) == 0 && (kRedStrideClean % 32) == 8,
              "TC-2 stride 40 must be 8B-aligned (STS.64) and 8 mod 32 (1-way bank bijection)");

/// Strict parse for STRATA_TILECERT_QSA:
///   "1" -> 1 (opt-in TC-1 + TC-2 + TC-3)
///   anything else (nullptr, "", "0", "01", "2", "true", ...) -> 0 (OFF, stock path byte-identical)
STRATA_TILECERT_QSA_HD inline constexpr int parse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    return v[0] == '1' ? 1 : 0;
}

/// TC-1: existing XOR-swizzled uint2 column base for row r in [0..31], float4 col c in [0..15].
STRATA_TILECERT_QSA_HD inline constexpr int sk_c_swz(int r, int c) noexcept {
    return (c ^ (r & 3)) * 4;
}

/// TC-1: STS.128-preserving quarter-warp bank-conflict-free uint4 store order (returns uint2 offset 0 or 2).
/// For k in {0, 1}: c in 0..3 and c in 4..7 write opposite 16B halves in the same STS.128 wave,
/// covering all 32 SMEM banks once (2-way -> 1-way) with identical final SMEM bytes.
STRATA_TILECERT_QSA_HD inline constexpr int sk_u4_half_offset(int c, int k) noexcept {
    return (k ^ ((c >> 2) & 1)) * 2;
}

/// TC-1: true when lane c writes the upper 16B half (h2,l2,h3,l3) first (k=0) and lower half second (k=1).
STRATA_TILECERT_QSA_HD inline constexpr bool sk_u4_flip_first(int c) noexcept {
    return ((c >> 2) & 1) != 0;
}

/// TC-3: max_blocks row stride for sel_scores[sel_batch, max_blocks].
/// Off (tilecert_on == false): exact stock formula `max_cells / idx_block + 2`.
/// On  (tilecert_on == true):  rounded up to multiple of 4 floats (16B row alignment for all even & odd qi).
STRATA_TILECERT_QSA_HD inline constexpr int64_t align_max_blocks(int64_t max_cells, int64_t idx_block,
                                                                 bool tilecert_on) noexcept {
    const int64_t base = (idx_block > 0) ? (max_cells / idx_block + 2) : 2;
    return tilecert_on ? ((base + 3) & ~int64_t(3)) : base;
}

/// TC-3: float lead peel count (0..3) required to 16B-align row `qi` starting from a 16B-aligned base.
STRATA_TILECERT_QSA_HD inline constexpr int row_align_lead_floats(int64_t qi, int64_t max_blocks) noexcept {
    const unsigned byte_off = static_cast<unsigned>((qi * max_blocks * 4) & 15);
    return static_cast<int>(((16u - byte_off) >> 2) & 3u);
}

}  // namespace strata::kernels::tilecert_qsa

#undef STRATA_TILECERT_QSA_HD
