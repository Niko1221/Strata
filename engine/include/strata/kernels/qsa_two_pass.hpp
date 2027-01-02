// include/strata/kernels/qsa_two_pass.hpp - STRATA_SELECT_TWO_PASS: the prompt path's QSA block scores in two
// precisions with the same selection.  Header-only and host/device: the CUDA scorer (qsa_select.cu) and the GPU-free
// test (tests/prefill/qsa_two_pass_test.cpp) read the same constants.
//
// Today (qsa_block_scores_tc, sm_80+) every block score is 3xTF32: per indexer head h and pooled key k, with
// qh = tf32(q), ql = tf32(q - qh), kh = tf32(k), kl = tf32(k - kh) (cvt.rna), the chain of 16 m16n8k8 steps adds
// ql*kh, qh*kl, qh*kh into one FP32 accumulator (48 MMAs), and the score is relu(head 0) + ... + relu(head 3).
// The two-pass scorer computes S1 (qh*kh only, 16 MMAs per head) for every block, bounds |S1 - S3| per block, and
// computes S3 again, bit for bit as today, only for the blocks whose bound reaches the top-k cut-off.  Every other
// block keeps S1, which lies strictly on the same side of the cut-off as its S3, so qsa_block_topk returns exactly
// today's cells in today's order (the threshold key, the count above it and the tied cells are unchanged).
//
// THE BOUND (per query q, block b; derived for the PR, conservative on purpose):
//   S1_h - S3_h = -(qh.kl + ql.kh) + (accumulation error of S1) - (accumulation error of S3)
//   |qh.kl + ql.kh| <= |qh| |kl| + |ql| |kh|                      (Cauchy-Schwarz, exact TF32 operands)
//   accumulation: each MMA's FP32 result is taken to be within kUlps * 2^-23 of the absolute sum of its 9 addends
//     (the accumulator and 8 exact TF32 products).  A truncating alignment with no guard bits gives at most 9 such
//     ulps (8 truncated addends plus the final rounding), so 16 is a margin, not a fit.  Over a chain of n MMAs the
//     error is at most n * kUlps * 2^-23 * A, A = the chain's absolute sum of products:
//       A(S1) <= |qh| |kh|,   A(S3) <= |qh| |kh| + |qh| |kl| + |ql| |kh|
//   relu is 1-Lipschitz; the head sums ((r0 + r1) + r2) + r3 add at most 3 * 2^-24 relative each (folded into kG3).
//   Summed over the four heads, with a = sum_h |qh_h|, c = sum_h |ql_h| (per query) and kh = |kh_b|, kl = |kl_b|:
//     eps_b = kl * P + kh * Q + kAbs,   P = (1 + kG3) a s,   Q = ((1 + kG3) c + (kG1 + kG3) a) s,   s = kSlack
//   kAbs (2^-100) covers flushed subnormals (inputs, products, accumulators); kSlack the second-order terms.
//   All norms are upper bounds (double, rounded up), eps is rounded up and the interval [S1 - eps, S1 + eps] is
//   rounded outwards (CUDA __f*_rd / __f*_ru), so the interval is an enclosure of S3 under the stated MMA model.
//
// THE CUT-OFF RULE (per query): T = the width-th largest S3 cell key, the threshold qsa_block_topk computes.  With
// T1 = the width-th largest S1 and E = the largest eps over the candidate blocks, T lies in [T1 - E, T1 + E]: the
// width cells with S1 >= T1 have S3 >= T1 - E, and every block with S3 > T1 + E has S1 > T1.  A block with
// S1 - eps > T1 + E is above T for certain, one with S1 + eps < T1 - E below it; every other block (including every
// block whose S3 equals T, so the ties) is scored again with today's 3xTF32 arithmetic.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TP_HD __host__ __device__
#else
#define STRATA_TP_HD
#endif

namespace strata::kernels::two_pass {

constexpr int kSteps = 16;                    ///< K = 128 in m16n8k8 steps, one chain per head
constexpr double kUlps = 16.0;                ///< accumulation allowance per MMA, FP32 ulps of its absolute sum
constexpr double kG1 = kSteps * kUlps * 0x1p-23;               ///< the single-pass chain: 16 MMAs
constexpr double kG3 = 3 * kSteps * kUlps * 0x1p-23 + 0x1p-21;  ///< the 3xTF32 chain: 48 MMAs, plus the head sums
constexpr double kSlack = 1.0 + 0x1p-10;
constexpr float kAbs = 0x1p-100f;
constexpr float kMaxEps = 1e30f;              ///< larger bounds (or non-finite norms) mean: score this query again

/// STRATA_SELECT_F16_EXACT=1: single-pass FP16 (m16n8k16) Pass 1 bounded against exact 3xTF32 (48 m16n8k8 MMAs).
/// For every IEEE-754 binary32 x with |x| <= 65504.0f (largest finite binary16), xf = f16_rn(x) is finite and exact
/// in TF32, delta_x = ((double)xh - (double)xf) + (double)xl is exact in binary64, and with
/// r_x = max(|delta_x|, |xl|) we have |xl| <= r_x, |delta_x| <= r_x, and |xh| <= |xf| + 2*r_x unconditionally.
/// Expanding D3 - D1 = (qh+ql).(kh+kl) - ql.kl - qf.kf = qf.dk + dq.kf + dq.dk - ql.kl gives:
///   |D3_h - D1_h| <= |qf_h| |r_k| + |r_{q,h}| |kf| + 2 |r_{q,h}| |r_k|
/// and A3 <= |qf| |kf| + 3 |qf| |r_k| + 3 |r_q| |kf| + 8 |r_q| |r_k|.
/// Each m16n8k16 FP16 MMA accumulates 17 addends (accumulator + 16 exact FP16 products), bounded with kUlpsF16 = 32
/// (worst-case no-guard-bit truncation <= 18) across kStepsF16 = 8 steps plus 3 non-negative head-sum additions.
/// Any |x| > kF16MaxFinite or non-finite element sets norm = +inf so the query falls back to exact 3xTF32.
constexpr int kStepsF16 = 8;                  ///< K = 128 in m16n8k16 FP16 steps, one chain per head
constexpr double kUlpsF16 = 32.0;             ///< accumulation allowance per m16n8k16 MMA (17 addends + margin)
constexpr double kG1F16 = kStepsF16 * kUlpsF16 * 0x1p-23 + 0x1p-21;
constexpr float kF16MaxFinite = 65504.0f;     ///< max finite IEEE-754 binary16 value (overflow guard threshold)

/// Candidate blocks per query held by the band kernel (shared memory); more, and the query is scored again in full.
constexpr int kCandCap = 5120;
/// Blocks re-scored per query and per column residue (b % 8): eight lists of this many; more is a full re-score.
constexpr int kResCap = 128;
constexpr int kSampleStride = 32;             ///< the candidate threshold comes from every 32nd block, as the
                                              ///< prompt top-k's sample kernel does
/// The calls (a batch of up to 256 queries) that take the two-pass path by default: the batch's last query has at
/// least this many blocks (16,384 cells).  STRATA_SELECT_TWO_PASS_MIN=<blocks> moves it (0: every call).
constexpr int64_t kMinBlocksDefault = 4096;

/// The per-query coefficients of eps_b = kl_b * P + kh_b * Q (+ kAbs), from the head norm sums a and c.
STRATA_TP_HD inline void coefficients(double a, double c, double& P, double& Q) {
    P = (1.0 + kG3) * a * kSlack;
    Q = ((1.0 + kG3) * c + (kG1 + kG3) * a) * kSlack;
}

/// The per-query coefficients of eps_b = kd_b * P + kf_b * Q (+ kAbs) for STRATA_SELECT_F16_EXACT=1,
/// from head norm sums a = sum_h |qf_h| and c = sum_h |r_{q,h}| (where r_x = max(|(xh - xf) + xl|, |xl|)).
STRATA_TP_HD inline void coefficients_f16(double a, double c, double& P, double& Q) {
    P = ((1.0 + 3.0 * kG3) * a + (2.0 + 8.0 * kG3) * c) * kSlack;
    Q = ((1.0 + 3.0 * kG3) * c + (kG1F16 + kG3) * a) * kSlack;
}

/// Exact binary32 round-UP constants for STRATA_SELECT_F16_FP32_NORM=1 (zero FP64 instructions on device).
constexpr float kF16CoeffPaRu = 0x1.00521ep+0f;   ///< ceil_f32((1 + 3 * kG3) * kSlack)
constexpr float kF16CoeffPcRu = 0x1.005828p+1f;   ///< ceil_f32((2 + 8 * kG3) * kSlack)
constexpr float kF16CoeffQaRu = 0x1.024080p-13f;  ///< ceil_f32((kG1F16 + kG3) * kSlack) (exact in binary32)
static_assert((double) kF16CoeffPaRu >= (1.0 + 3.0 * kG3) * kSlack, "kF16CoeffPaRu must upper-bound exact coeff");
static_assert((double) kF16CoeffPcRu >= (2.0 + 8.0 * kG3) * kSlack, "kF16CoeffPcRu must upper-bound exact coeff");
static_assert((double) kF16CoeffQaRu >= (kG1F16 + kG3) * kSlack, "kF16CoeffQaRu must upper-bound exact coeff");

/// Pure-FP32 directed-rounding upper bound on coefficients_f16(a, c) for non-negative a, c.
/// Guarantees P >= P_exact and Q >= Q_exact with zero FP64 instructions; non-finite/overflow inputs produce +inf.
STRATA_TP_HD inline void coefficients_f16_f32_ru(float a, float c, float& P, float& Q) {
#if defined(__CUDA_ARCH__)
    P = __fmaf_ru(kF16CoeffPaRu, a, __fmul_ru(kF16CoeffPcRu, c));
    Q = __fmaf_ru(kF16CoeffPaRu, c, __fmul_ru(kF16CoeffQaRu, a));
#else
    auto f32_ru_nonneg = [](double x, double err = 0.0) -> float {
        if (!(x <= 3.4028234663852886e+38)) {
            const uint32_t inf_b = 0x7f800000u;
            float inf_f;
            std::memcpy(&inf_f, &inf_b, 4);
            return inf_f;
        }
        if (x < 0.0 || (x == 0.0 && err <= 0.0)) return 0.0f;
        float f = (float) x;
        if ((double) f < x || ((double) f == x && err > 0.0)) {
            uint32_t b;
            std::memcpy(&b, &f, 4);
            ++b;
            std::memcpy(&f, &b, 4);
        }
        return f;
    };
    auto f32_fma_ru_nonneg = [&](float x, float y, float z) -> float {
        const double p = (double) x * (double) y;   // exact in binary64 (24+24 <= 53 bits)
        const double dz = (double) z;
        const double s = p + dz;
        const double bb = s - p;
        const double err = (p - (s - bb)) + (dz - bb);
        return f32_ru_nonneg(s, err);
    };
    const float pc = f32_ru_nonneg((double) kF16CoeffPcRu * (double) c);
    const float qa = f32_ru_nonneg((double) kF16CoeffQaRu * (double) a);
    P = f32_fma_ru_nonneg(kF16CoeffPaRu, a, pc);
    Q = f32_fma_ru_nonneg(kF16CoeffPaRu, c, qa);
#endif
}

/// qsa_select.cu's order_key: the float's order as an unsigned key (NaN lowest, -0 as +0).
STRATA_TP_HD inline uint32_t order_key_host(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/// The float of a key order_key produced (the inverse, for keys of non-NaN values).
STRATA_TP_HD inline float key_float_host(uint32_t k) {
    const uint32_t b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// cvt.rna.tf32.f32 on the host: round to nearest, ties away from zero, 10 explicit mantissa bits (low 13 bits 0).
inline float tf32_rna_host(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;   // Inf and NaN unchanged
    b = (b + 0x1000u) & 0xffffe000u;                   // magnitude rounding; a carry moves into the exponent
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

/// IEEE-754 binary32 -> binary16 round-to-nearest-even (matches PTX cvt.rn.f16.f32 / cvt.rn.f16x2.f32).
inline uint16_t f32_to_f16_bits_host(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const uint32_t exp = (b >> 23) & 0xffu;
    const uint32_t mant = b & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return (uint16_t) (sign | 0x7c00u);
        return (uint16_t) (sign | 0x7e00u | (mant >> 13));
    }
    const int unbiased = (int) exp - 127;
    if (unbiased > 15) return (uint16_t) (sign | 0x7c00u);
    if (unbiased >= -14) {
        const uint32_t h_exp = (uint32_t) (unbiased + 15);
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        uint32_t res = sign | (h_exp << 10) | h_mant;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) res += 1u;
        return (uint16_t) res;
    }
    if (unbiased < -25) return (uint16_t) sign;
    const uint32_t sig = 0x00800000u | mant;
    const int shift = -1 - unbiased;   // 14..24
    const uint32_t h_mant = sig >> shift;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t res = sign | h_mant;
    if (rem > half || (rem == half && (h_mant & 1u))) res += 1u;
    return (uint16_t) res;
}

/// IEEE-754 binary16 -> binary32 (exact; matches PTX cvt.f32.f16).
inline float f16_bits_to_f32_host(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t b = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            b = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            b = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        b = sign | 0x7f800000u | (mant << 13);
    } else {
        b = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// Host mirror of cvt.rn.f16.f32 followed by cvt.f32.f16.
inline float f16_rn_host(float x) { return f16_bits_to_f32_host(f32_to_f16_bits_host(x)); }

/// Round-UP conversion of a non-negative FP32 upper-bound norm to BF16 (16 bits).
/// Guarantees bf16_to_f32_host(f32_to_bf16_ru_host(x)) >= x for every non-negative finite x,
/// and maps > max finite BF16, negative, +inf, or NaN to +inf (0x7f80, fail-closed).
inline uint16_t f32_to_bf16_ru_host(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7fffffffu) == 0u) return 0u;
    if ((b & 0x80000000u) != 0u) return 0x7f80u;
    if (b > 0x7f7f0000u) return 0x7f80u;
    return (uint16_t) ((b + 0x0000ffffu) >> 16);
}
inline float bf16_to_f32_host(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline uint32_t pack_kn_bf16_host(float kf, float kd) {
    return (uint32_t) f32_to_bf16_ru_host(kf) | ((uint32_t) f32_to_bf16_ru_host(kd) << 16);
}
inline void unpack_kn_bf16_host(uint32_t p, float& kf, float& kd) {
    kf = bf16_to_f32_host((uint16_t) (p & 0xffffu));
    kd = bf16_to_f32_host((uint16_t) (p >> 16));
}

/// STRATA_SELECT_F16_EXACT=2|3 (v2) per-query and per-16-query-tile capacities.
/// Definite winners |W| < ceil(width/4) + 1 <= 514 for width <= 2051; kWinCap = 1024 provides ~2x headroom.
/// Ambiguous band |B| <= kBandCap = 1024 per query; tile union <= kTileUnionCap = 8192 per 16-query tile.
/// Overflow of any cap fails closed to exact 3xTF32 full-tile rescore + full top-k.
constexpr int kWinCap = 1024;
constexpr int kBandCap = 1024;
constexpr int kTileUnionCap = 8192;

/// Scratch the two-pass scorer takes from the caller (bytes, 256-aligned parts): the key norms of every block
/// (one layer, one chunk) and, per call of at most nq_cap queries, the coefficients, modes, residue counts, re-score
/// lists and the 16-query tile flags.
struct Layout {
    uint64_t kn = 0, qc = 0, mode = 0, cnt = 0, ids = 0, tiles = 0, total = 0;
};
inline Layout layout(int64_t nq_cap, int64_t max_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    Layout l;
    uint64_t o = 0;
    l.kn = o;    o += up((uint64_t) max_blocks * 8u);
    l.qc = o;    o += up((uint64_t) nq_cap * 8u);
    l.mode = o;  o += up((uint64_t) nq_cap * 4u);
    l.cnt = o;   o += up((uint64_t) nq_cap * 8u * 4u);
    l.ids = o;   o += up((uint64_t) nq_cap * 8u * (uint64_t) kResCap * 4u);
    l.tiles = o; o += up((uint64_t) ((nq_cap + 15) / 16) * 4u);
    l.total = o;
    return l;
}

/// Scratch layout for STRATA_SELECT_F16_EXACT=2|3 (v2):
///   - kn_bf16    : [max_blocks] packed uint32_t {bf16_ru(kf), bf16_ru(kd)} (4 B/block, 2x smaller than v1)
///   - qc         : [nq_cap] float2 {P, Q}
///   - mode       : [nq_cap] int (0 identity, 1 fast band, 2 fallback)
///   - tiles      : [qtiles] int (0 fast, 1 full 3xTF32 tile fallback)
///   - tile_ucnt  : [qtiles] int (unique blocks requested across the 16-query tile)
///   - tile_mask  : [qtiles * mask_words] uint32_t (dedup bitmap; mask_words rounded to multiple of 4 for uint4 zeroing)
///   - tile_ublk  : [qtiles * kTileUnionCap] int32_t (deduplicated union blocks to rescore in 16-query 3xTF32 tiles)
///   - win_cnt    : [nq_cap] int (number of definite-winner blocks with L(b) > thi_k)
///   - win_cells  : [nq_cap] int (total cell weight of definite winners)
///   - band_cnt   : [nq_cap] int (number of ambiguous band blocks with U(b) >= tlo_k && L(b) <= thi_k)
///   - win_blk    : [nq_cap * kWinCap] int32_t
///   - band_blk   : [nq_cap * kBandCap] int32_t
///   - cand_hi    : [nq_cap * kCandCap] uint32_t (sequential L2 upper-key buffer eliminating Step 4b/5 gathers)
struct LayoutV2 {
    uint64_t kn_bf16 = 0, qc = 0, mode = 0, tiles = 0, tile_ucnt = 0, tile_mask = 0, tile_ublk = 0;
    uint64_t win_cnt = 0, win_cells = 0, band_cnt = 0, win_blk = 0, band_blk = 0, cand_hi = 0, total = 0;
    int64_t mask_words = 0;
};
inline LayoutV2 layout_v2(int64_t nq_cap, int64_t max_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    LayoutV2 l;
    const uint64_t qtiles = (uint64_t) ((nq_cap + 15) / 16);
    l.mask_words = ((max_blocks + 127) / 128) * 4;
    if (l.mask_words < 4) l.mask_words = 4;
    uint64_t o = 0;
    l.kn_bf16   = o; o += up((uint64_t) max_blocks * 4u);
    l.qc        = o; o += up((uint64_t) nq_cap * 8u);
    l.mode      = o; o += up((uint64_t) nq_cap * 4u);
    l.tiles     = o; o += up(qtiles * 4u);
    l.tile_ucnt = o; o += up(qtiles * 4u);
    l.tile_mask = o; o += up(qtiles * (uint64_t) l.mask_words * 4u);
    l.tile_ublk = o; o += up(qtiles * (uint64_t) kTileUnionCap * 4u);
    l.win_cnt   = o; o += up((uint64_t) nq_cap * 4u);
    l.win_cells = o; o += up((uint64_t) nq_cap * 4u);
    l.band_cnt  = o; o += up((uint64_t) nq_cap * 4u);
    l.win_blk   = o; o += up((uint64_t) nq_cap * (uint64_t) kWinCap * 4u);
    l.band_blk  = o; o += up((uint64_t) nq_cap * (uint64_t) kBandCap * 4u);
    l.cand_hi   = o; o += up((uint64_t) nq_cap * (uint64_t) kCandCap * 4u);
    l.total     = o;
    return l;
}

/// The engine's counters (qsa_two_pass_stats): what the scorer did, and with STRATA_SELECT_TWO_PASS_CHECK=1 what
/// the comparison against today's scorer found.
enum Stat : int {
    kStCalls = 0,       ///< two-pass calls
    kStQueries,         ///< their queries with a sparse selection (n_kv > width)
    kStIdentity,        ///< their queries whose selection is every cell (nothing to score)
    kStFull,            ///< queries flagged for a full re-score (no bound, a list full, too few cells above F)
    kStFullTiles,       ///< 16-query tiles scored again in full (3xTF32, today's kernel; every query of the tile)
    kStBand,            ///< blocks scored again (3xTF32) next to the cut-off
    kStBandMax,         ///< the most blocks scored again for one query
    kStCand,            ///< candidate blocks (the band kernel's shared list)
    kStCandMax,
    kStBlocks,          ///< blocks scored once (single-pass) in two-pass calls
    kChkQueries,        ///< check: queries compared (ids)
    kChkIdQueries,      ///< check: queries whose ids differ from today's
    kChkIdEntries,      ///< check: id entries that differ
    kChkRescored,       ///< check: scored-again blocks compared bitwise with today's score
    kChkRescoredDiff,   ///< check: ... that differ (must be 0)
    kChkKept,           ///< check: blocks that kept S1 (compared against eps)
    kChkKeptOut,        ///< check: ... with |S1 - S3| > eps (must be 0)
    kChkRatioMax,       ///< check: the largest |S1 - S3| / eps seen, as float bits
    kStatCount
};

}  // namespace strata::kernels::two_pass
