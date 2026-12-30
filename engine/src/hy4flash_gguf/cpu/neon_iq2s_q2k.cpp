// engine/src/hy4flash_gguf/cpu/neon_iq2s_q2k.cpp
// Clean-room ARM64 NEON (+ SDOT) SIMD kernels for IQ2_S, Q2_K, IQ3_S, Q5_K, IQ4_XS, and IQ4_NL.
// Uses canonical read-only codebooks exported by own_rows::tables::* and reproduces the exact
// 32-lane xor-butterfly reduction contract of own_rows.hpp bit-for-bit (0-ULP).
#if defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "neon_iq2s_q2k.hpp"

#include "own/swiglu_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define STRATA_NEON_V2_ARM64 1
#else
#define STRATA_NEON_V2_ARM64 0
#endif

namespace strata::hy4_flash::cpu::neon_v2 {

using own::ActBlock;
namespace rows = own_rows;

void NeonExtStats::reset() noexcept {
    iq2_s_calls.store(0, std::memory_order_relaxed);
    q2_k_calls.store(0, std::memory_order_relaxed);
    iq3_s_calls.store(0, std::memory_order_relaxed);
    q5_k_calls.store(0, std::memory_order_relaxed);
    iq4_xs_calls.store(0, std::memory_order_relaxed);
    iq4_nl_calls.store(0, std::memory_order_relaxed);
    fused_gu_calls.store(0, std::memory_order_relaxed);
}

NeonExtStats& neon_ext_stats() noexcept {
    static NeonExtStats s;
    return s;
}

bool neon_ext_compiled() noexcept {
#if STRATA_NEON_V2_ARM64
    return true;
#else
    return false;
#endif
}

bool neon_ext_has_dotprod() noexcept {
#if STRATA_NEON_V2_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
}

namespace {

inline float swiglu_scalar(float g, float u, float c) {
    if (c > 0.0f) {
        g = std::fmin(g, c);
        u = std::fmax(-c, std::fmin(u, c));
    }
    const float s = own::own_silu(g);
    volatile float h = s * u;
    return h;
}

#if STRATA_NEON_V2_ARM64

inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}
inline std::uint32_t rd32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

/// Exact int32 dot product of 16 signed int8s using hardware SDOT when available,
/// otherwise widening vmull_s8 + vpaddlq_s16 (zero overflow for all int8 x int8).
inline int dot16_s8(int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

/// Exact int32 dot product of 32 signed int8s split into two 16-byte vectors.
inline int dot32_s8_vec(int8x16_t w0, int8x16_t w1, int8x16_t a0, int8x16_t a1) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, a0);
    acc = vdotq_s32(acc, w1, a1);
    return vaddvq_s32(acc);
#else
    return dot16_s8(w0, a0) + dot16_s8(w1, a1);
#endif
}

/// Exact int32 sum of 16 signed int8 bytes (for Q2_K activation half-sums).
inline int hsum16_s8(int8x16_t a) {
    return static_cast<int>(vaddlvq_s8(a));
}

/// Vectorized 32-lane xor-butterfly (16, 8, 4, 2, 1), bit-identical to scalar butterfly32.
inline float butterfly32_vec(const float v[32]) {
    const float32x4_t s0 = vaddq_f32(vld1q_f32(v +  0), vld1q_f32(v + 16));  // xor 16: lanes 0..3
    const float32x4_t s1 = vaddq_f32(vld1q_f32(v +  4), vld1q_f32(v + 20));  // xor 16: lanes 4..7
    const float32x4_t s2 = vaddq_f32(vld1q_f32(v +  8), vld1q_f32(v + 24));  // xor 16: lanes 8..11
    const float32x4_t s3 = vaddq_f32(vld1q_f32(v + 12), vld1q_f32(v + 28));  // xor 16: lanes 12..15
    const float32x4_t u0 = vaddq_f32(s0, s2);                                // xor 8:  lanes 0..3
    const float32x4_t u1 = vaddq_f32(s1, s3);                                // xor 8:  lanes 4..7
    const float32x4_t w  = vaddq_f32(u0, u1);                                // xor 4:  lanes 0..3
    // xor 2: [w0+w2, w1+w3, w2+w0, w3+w1]
    const float32x2_t x  = vadd_f32(vget_low_f32(w), vget_high_f32(w));
    // xor 1: (w0+w2) + (w1+w3)
    return vget_lane_f32(vpadd_f32(x, x), 0);
}

/// Apply 16 sign bits packed into two bytes (s0 for lanes 0..7, s1 for lanes 8..15) to signed magnitudes
/// (max grid byte <= 43, so vnegq_s8 never overflows).
inline int8x16_t apply_signs16(int8x16_t mag, std::uint8_t s0, std::uint8_t s1, uint8x16_t bit_mask) {
    const uint8x16_t sb = vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1));
    const uint8x16_t neg = vtstq_u8(sb, bit_mask);
    return vbslq_s8(neg, vnegq_s8(mag), mag);
}

/// Load two uint64 grid entries (8 bytes each, max byte 43) into a 16-byte signed vector.
inline int8x16_t load_iq2s_pair(const std::uint64_t* grid, int idx0, int idx1) {
    const uint64x2_t u = vcombine_u64(vcreate_u64(grid[idx0]), vcreate_u64(grid[idx1]));
    return vreinterpretq_s8_u64(u);
}

/// Load four uint32 grid entries (4 bytes each, max byte 15) into a 16-byte signed vector.
inline int8x16_t load_iq3s_quad(const std::uint32_t* grid, int i0, int i1, int i2, int i3) {
    alignas(16) const std::uint32_t tmp[4] = {grid[i0], grid[i1], grid[i2], grid[i3]};
    return vreinterpretq_s8_u32(vld1q_u32(tmp));
}

/// Contiguous L1 activation pack for 1-token / multi-token reuse across rows.
constexpr int kNeonActCacheBlocks = 128;

struct NeonActPack {
    alignas(16) std::int8_t q[rows::kMaxTokens][kNeonActCacheBlocks * 32];
    alignas(16) float d[rows::kMaxTokens][kNeonActCacheBlocks];
    alignas(16) float s[rows::kMaxTokens][kNeonActCacheBlocks];
    alignas(16) std::int32_t qsum0[rows::kMaxTokens][kNeonActCacheBlocks];
    alignas(16) std::int32_t qsum1[rows::kMaxTokens][kNeonActCacheBlocks];
    bool cached = false;

    void fill(const void* const* act, int t0, int nn, int n32, bool need_qsum) {
        cached = (n32 <= kNeonActCacheBlocks);
        if (!cached) return;
        for (int t = 0; t < nn; ++t) {
            const ActBlock* a = ab(act[t0 + t]);
            for (int b = 0; b < n32; ++b) {
                d[t][b] = a[b].d;
                s[t][b] = a[b].s;
                const int8x16_t q0 = vld1q_s8(a[b].q);
                const int8x16_t q1 = vld1q_s8(a[b].q + 16);
                vst1q_s8(q[t] + 32 * b, q0);
                vst1q_s8(q[t] + 32 * b + 16, q1);
                if (need_qsum) {
                    qsum0[t][b] = hsum16_s8(q0);
                    qsum1[t][b] = hsum16_s8(q1);
                }
            }
        }
    }
};

// ---- 1. IQ2_S (type 22): 256 vals, 82 B; lane = 8*(sb&3) + ib -------------------------------------------------------
void iq2_s_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                     const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const std::uint64_t* const grid = rows::tables::iq2s_grid();
    const uint8x16_t bit_mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8, false);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            float* out0 = out[t0];
            // 2-row unrolled NEON loop: shares activation loads a0, a1 and a.d across 2 weight rows.
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int sb = 0; sb < nsb; ++sb) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(sb) * 82;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(sb) * 82;
                    const float d0 = rows::half_to_float(rd16(b0));
                    const float d1 = rows::half_to_float(rd16(b1));
                    const std::uint8_t *qs0 = b0 + 2, *sg0 = b0 + 34, *qh0 = b0 + 66, *sc0 = b0 + 74;
                    const std::uint8_t *qs1 = b1 + 2, *sg1 = b1 + 34, *qh1 = b1 + 66, *sc1 = b1 + 74;
                    const int sbl = sb & 3;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int8x16_t a0 = vld1q_s8(aq + 256 * sb + 32 * ib);
                        const int8x16_t a1 = vld1q_s8(aq + 256 * sb + 32 * ib + 16);
                        const float da = ad[8 * sb + ib];
                        // Row 0
                        {
                            const int h = qh0[ib];
                            const int8x16_t w0 = apply_signs16(
                                load_iq2s_pair(grid, qs0[4 * ib + 0] | ((h << 8) & 0x300),
                                               qs0[4 * ib + 1] | ((h << 6) & 0x300)),
                                sg0[4 * ib + 0], sg0[4 * ib + 1], bit_mask);
                            const int8x16_t w1 = apply_signs16(
                                load_iq2s_pair(grid, qs0[4 * ib + 2] | ((h << 4) & 0x300),
                                               qs0[4 * ib + 3] | ((h << 2) & 0x300)),
                                sg0[4 * ib + 2], sg0[4 * ib + 3], bit_mask);
                            const int is0 = dot16_s8(w0, a0);
                            const int is1 = dot16_s8(w1, a1);
                            const float db0 = (d0 * (0.5f + static_cast<float>(sc0[ib] & 0x0Fu))) * 0.25f;
                            const float db1 = (d0 * (0.5f + static_cast<float>(sc0[ib] >> 4))) * 0.25f;
                            float v = lane0[8 * sbl + ib];
                            v = std::fmaf(static_cast<float>(is0), db0 * da, v);
                            v = std::fmaf(static_cast<float>(is1), db1 * da, v);
                            lane0[8 * sbl + ib] = v;
                        }
                        // Row 1
                        {
                            const int h = qh1[ib];
                            const int8x16_t w0 = apply_signs16(
                                load_iq2s_pair(grid, qs1[4 * ib + 0] | ((h << 8) & 0x300),
                                               qs1[4 * ib + 1] | ((h << 6) & 0x300)),
                                sg1[4 * ib + 0], sg1[4 * ib + 1], bit_mask);
                            const int8x16_t w1 = apply_signs16(
                                load_iq2s_pair(grid, qs1[4 * ib + 2] | ((h << 4) & 0x300),
                                               qs1[4 * ib + 3] | ((h << 2) & 0x300)),
                                sg1[4 * ib + 2], sg1[4 * ib + 3], bit_mask);
                            const int is0 = dot16_s8(w0, a0);
                            const int is1 = dot16_s8(w1, a1);
                            const float db0 = (d1 * (0.5f + static_cast<float>(sc1[ib] & 0x0Fu))) * 0.25f;
                            const float db1 = (d1 * (0.5f + static_cast<float>(sc1[ib] >> 4))) * 0.25f;
                            float v = lane1[8 * sbl + ib];
                            v = std::fmaf(static_cast<float>(is0), db0 * da, v);
                            v = std::fmaf(static_cast<float>(is1), db1 * da, v);
                            lane1[8 * sbl + ib] = v;
                        }
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 82;
                const float d = rows::half_to_float(rd16(blk));
                const std::uint8_t *qs = blk + 2, *sg = blk + 34, *qh = blk + 66, *sc = blk + 74;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const int h = qh[ib];
                    const int8x16_t w0 = apply_signs16(
                        load_iq2s_pair(grid, qs[4 * ib + 0] | ((h << 8) & 0x300),
                                       qs[4 * ib + 1] | ((h << 6) & 0x300)),
                        sg[4 * ib + 0], sg[4 * ib + 1], bit_mask);
                    const int8x16_t w1 = apply_signs16(
                        load_iq2s_pair(grid, qs[4 * ib + 2] | ((h << 4) & 0x300),
                                       qs[4 * ib + 3] | ((h << 2) & 0x300)),
                        sg[4 * ib + 2], sg[4 * ib + 3], bit_mask);
                    const float db0 = (d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu))) * 0.25f;
                    const float db1 = (d * (0.5f + static_cast<float>(sc[ib] >> 4))) * 0.25f;
                    for (int t = 0; t < nn; ++t) {
                        const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q);
                        const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib + 16)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q + 16);
                        const float da = ap.cached ? ap.d[t][8 * sb + ib] : ab(act[t0 + t])[8 * sb + ib].d;
                        const int is0 = dot16_s8(w0, a0);
                        const int is1 = dot16_s8(w1, a1);
                        float v = lane[t][8 * sbl + ib];
                        v = std::fmaf(static_cast<float>(is0), db0 * da, v);
                        v = std::fmaf(static_cast<float>(is1), db1 * da, v);
                        lane[t][8 * sbl + ib] = v;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

// ---- 2. Q2_K (type 10): 256 vals, 84 B; lane = 8*(sb&3) + ib --------------------------------------------------------
void q2_k_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                    const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const uint8x16_t m3 = vdupq_n_u8(3);
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8, true);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            const std::int32_t* qs0_buf = ap.qsum0[0];
            const std::int32_t* qs1_buf = ap.qsum1[0];
            float* out0 = out[t0];
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int sb = 0; sb < nsb; ++sb) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(sb) * 84;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(sb) * 84;
                    const float d0 = rows::half_to_float(rd16(b0 + 80));
                    const float dm0 = rows::half_to_float(rd16(b0 + 82));
                    const float d1 = rows::half_to_float(rd16(b1 + 80));
                    const float dm1 = rows::half_to_float(rd16(b1 + 82));
                    const int sbl = sb & 3;
                    for (int n128 = 0; n128 < 2; ++n128) {
                        uint8x16_t q0_lo = vld1q_u8(b0 + 16 + 32 * n128);
                        uint8x16_t q0_hi = vld1q_u8(b0 + 16 + 32 * n128 + 16);
                        uint8x16_t q1_lo = vld1q_u8(b1 + 16 + 32 * n128);
                        uint8x16_t q1_hi = vld1q_u8(b1 + 16 + 32 * n128 + 16);
                        for (int sub = 0; sub < 4; ++sub) {
                            const int ib = 4 * n128 + sub;
                            const int8x16_t a0 = vld1q_s8(aq + 256 * sb + 32 * ib);
                            const int8x16_t a1 = vld1q_s8(aq + 256 * sb + 32 * ib + 16);
                            const float da = ad[8 * sb + ib];
                            const int qsum0 = qs0_buf[8 * sb + ib];
                            const int qsum1 = qs1_buf[8 * sb + ib];
                            // Row 0
                            {
                                const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(q0_lo, m3));
                                const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(q0_hi, m3));
                                const int s0 = dot16_s8(w0, a0);
                                const int s1 = dot16_s8(w1, a1);
                                const int sc0 = b0[2 * ib] & 0x0Fu, m0 = b0[2 * ib] >> 4;
                                const int sc1 = b0[2 * ib + 1] & 0x0Fu, m1 = b0[2 * ib + 1] >> 4;
                                float v = lane0[8 * sbl + ib];
                                v = std::fmaf(static_cast<float>(s0 * sc0 + s1 * sc1), d0 * da, v);
                                v = std::fmaf(-static_cast<float>(qsum0 * m0 + qsum1 * m1), dm0 * da, v);
                                lane0[8 * sbl + ib] = v;
                            }
                            // Row 1
                            {
                                const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(q1_lo, m3));
                                const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(q1_hi, m3));
                                const int s0 = dot16_s8(w0, a0);
                                const int s1 = dot16_s8(w1, a1);
                                const int sc0 = b1[2 * ib] & 0x0Fu, m0 = b1[2 * ib] >> 4;
                                const int sc1 = b1[2 * ib + 1] & 0x0Fu, m1 = b1[2 * ib + 1] >> 4;
                                float v = lane1[8 * sbl + ib];
                                v = std::fmaf(static_cast<float>(s0 * sc0 + s1 * sc1), d1 * da, v);
                                v = std::fmaf(-static_cast<float>(qsum0 * m0 + qsum1 * m1), dm1 * da, v);
                                lane1[8 * sbl + ib] = v;
                            }
                            q0_lo = vshrq_n_u8(q0_lo, 2);
                            q0_hi = vshrq_n_u8(q0_hi, 2);
                            q1_lo = vshrq_n_u8(q1_lo, 2);
                            q1_hi = vshrq_n_u8(q1_hi, 2);
                        }
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 84;
                const float d = rows::half_to_float(rd16(blk + 80));
                const float dmin = rows::half_to_float(rd16(blk + 82));
                const int sbl = sb & 3;
                for (int n128 = 0; n128 < 2; ++n128) {
                    uint8x16_t q_lo = vld1q_u8(blk + 16 + 32 * n128);
                    uint8x16_t q_hi = vld1q_u8(blk + 16 + 32 * n128 + 16);
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ib = 4 * n128 + sub;
                        const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(q_lo, m3));
                        const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(q_hi, m3));
                        const int sc0 = blk[2 * ib] & 0x0Fu, m0 = blk[2 * ib] >> 4;
                        const int sc1 = blk[2 * ib + 1] & 0x0Fu, m1 = blk[2 * ib + 1] >> 4;
                        for (int t = 0; t < nn; ++t) {
                            const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib)
                                                           : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q);
                            const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib + 16)
                                                           : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q + 16);
                            const float da = ap.cached ? ap.d[t][8 * sb + ib] : ab(act[t0 + t])[8 * sb + ib].d;
                            const int qsum0 = ap.cached ? ap.qsum0[t][8 * sb + ib] : hsum16_s8(a0);
                            const int qsum1 = ap.cached ? ap.qsum1[t][8 * sb + ib] : hsum16_s8(a1);
                            const int s0 = dot16_s8(w0, a0);
                            const int s1 = dot16_s8(w1, a1);
                            float v = lane[t][8 * sbl + ib];
                            v = std::fmaf(static_cast<float>(s0 * sc0 + s1 * sc1), d * da, v);
                            v = std::fmaf(-static_cast<float>(qsum0 * m0 + qsum1 * m1), dmin * da, v);
                            lane[t][8 * sbl + ib] = v;
                        }
                        q_lo = vshrq_n_u8(q_lo, 2);
                        q_hi = vshrq_n_u8(q_hi, 2);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

// ---- 3. IQ3_S (type 21): 256 vals, 110 B; lane = 8*(sb&3) + ib ------------------------------------------------------
void iq3_s_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                     const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const std::uint32_t* const grid = rows::tables::iq3s_grid();
    const uint8x16_t bit_mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8, false);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            float* out0 = out[t0];
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int sb = 0; sb < nsb; ++sb) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(sb) * 110;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(sb) * 110;
                    const float d0 = rows::half_to_float(rd16(b0));
                    const float d1 = rows::half_to_float(rd16(b1));
                    const std::uint8_t *qs0 = b0 + 2, *qh0 = b0 + 66, *sg0 = b0 + 74, *sc0 = b0 + 106;
                    const std::uint8_t *qs1 = b1 + 2, *qh1 = b1 + 66, *sg1 = b1 + 74, *sc1 = b1 + 106;
                    const int sbl = sb & 3;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int8x16_t a0 = vld1q_s8(aq + 256 * sb + 32 * ib);
                        const int8x16_t a1 = vld1q_s8(aq + 256 * sb + 32 * ib + 16);
                        const float da = ad[8 * sb + ib];
                        // Row 0
                        {
                            const int h = qh0[ib];
                            const int8x16_t w0 = apply_signs16(
                                load_iq3s_quad(grid,
                                               qs0[8 * ib + 0] | ((h << 8) & 0x100),
                                               qs0[8 * ib + 1] | ((h << 7) & 0x100),
                                               qs0[8 * ib + 2] | ((h << 6) & 0x100),
                                               qs0[8 * ib + 3] | ((h << 5) & 0x100)),
                                sg0[4 * ib + 0], sg0[4 * ib + 1], bit_mask);
                            const int8x16_t w1 = apply_signs16(
                                load_iq3s_quad(grid,
                                               qs0[8 * ib + 4] | ((h << 4) & 0x100),
                                               qs0[8 * ib + 5] | ((h << 3) & 0x100),
                                               qs0[8 * ib + 6] | ((h << 2) & 0x100),
                                               qs0[8 * ib + 7] | ((h << 1) & 0x100)),
                                sg0[4 * ib + 2], sg0[4 * ib + 3], bit_mask);
                            const int isum = dot32_s8_vec(w0, w1, a0, a1);
                            const int snib = (ib & 1) ? (sc0[ib >> 1] >> 4) : (sc0[ib >> 1] & 0x0Fu);
                            const float db = d0 * (1.0f + 2.0f * static_cast<float>(snib));
                            lane0[8 * sbl + ib] = std::fmaf(static_cast<float>(isum), db * da, lane0[8 * sbl + ib]);
                        }
                        // Row 1
                        {
                            const int h = qh1[ib];
                            const int8x16_t w0 = apply_signs16(
                                load_iq3s_quad(grid,
                                               qs1[8 * ib + 0] | ((h << 8) & 0x100),
                                               qs1[8 * ib + 1] | ((h << 7) & 0x100),
                                               qs1[8 * ib + 2] | ((h << 6) & 0x100),
                                               qs1[8 * ib + 3] | ((h << 5) & 0x100)),
                                sg1[4 * ib + 0], sg1[4 * ib + 1], bit_mask);
                            const int8x16_t w1 = apply_signs16(
                                load_iq3s_quad(grid,
                                               qs1[8 * ib + 4] | ((h << 4) & 0x100),
                                               qs1[8 * ib + 5] | ((h << 3) & 0x100),
                                               qs1[8 * ib + 6] | ((h << 2) & 0x100),
                                               qs1[8 * ib + 7] | ((h << 1) & 0x100)),
                                sg1[4 * ib + 2], sg1[4 * ib + 3], bit_mask);
                            const int isum = dot32_s8_vec(w0, w1, a0, a1);
                            const int snib = (ib & 1) ? (sc1[ib >> 1] >> 4) : (sc1[ib >> 1] & 0x0Fu);
                            const float db = d1 * (1.0f + 2.0f * static_cast<float>(snib));
                            lane1[8 * sbl + ib] = std::fmaf(static_cast<float>(isum), db * da, lane1[8 * sbl + ib]);
                        }
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
                const float d = rows::half_to_float(rd16(blk));
                const std::uint8_t *qs = blk + 2, *qh = blk + 66, *sg = blk + 74, *sc = blk + 106;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const int h = qh[ib];
                    const int8x16_t w0 = apply_signs16(
                        load_iq3s_quad(grid,
                                       qs[8 * ib + 0] | ((h << 8) & 0x100),
                                       qs[8 * ib + 1] | ((h << 7) & 0x100),
                                       qs[8 * ib + 2] | ((h << 6) & 0x100),
                                       qs[8 * ib + 3] | ((h << 5) & 0x100)),
                        sg[4 * ib + 0], sg[4 * ib + 1], bit_mask);
                    const int8x16_t w1 = apply_signs16(
                        load_iq3s_quad(grid,
                                       qs[8 * ib + 4] | ((h << 4) & 0x100),
                                       qs[8 * ib + 5] | ((h << 3) & 0x100),
                                       qs[8 * ib + 6] | ((h << 2) & 0x100),
                                       qs[8 * ib + 7] | ((h << 1) & 0x100)),
                        sg[4 * ib + 2], sg[4 * ib + 3], bit_mask);
                    const int snib = (ib & 1) ? (sc[ib >> 1] >> 4) : (sc[ib >> 1] & 0x0Fu);
                    const float db = d * (1.0f + 2.0f * static_cast<float>(snib));
                    for (int t = 0; t < nn; ++t) {
                        const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q);
                        const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib + 16)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q + 16);
                        const float da = ap.cached ? ap.d[t][8 * sb + ib] : ab(act[t0 + t])[8 * sb + ib].d;
                        const int isum = dot32_s8_vec(w0, w1, a0, a1);
                        lane[t][8 * sbl + ib] = std::fmaf(static_cast<float>(isum), db * da, lane[t][8 * sbl + ib]);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

// ---- 4. Q5_K (type 13): 256 vals, 176 B; lane = 8*(sb&3) + j, ActBlock::s min term ----------------------------------
inline void unpack_q5k_sc(const std::uint8_t* sc, int s[8], int m[8]) {
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        s[j] = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

void q5_k_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                    const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const uint8x16_t m4 = vdupq_n_u8(15);
    const uint8x16_t m16 = vdupq_n_u8(16);
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8, false);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            const float* as = ap.s[0];
            float* out0 = out[t0];
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int sb = 0; sb < nsb; ++sb) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(sb) * 176;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(sb) * 176;
                    const float d0 = rows::half_to_float(rd16(b0)), dm0 = rows::half_to_float(rd16(b0 + 2));
                    const float d1 = rows::half_to_float(rd16(b1)), dm1 = rows::half_to_float(rd16(b1 + 2));
                    int sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_q5k_sc(b0 + 4, sc0, mn0);
                    unpack_q5k_sc(b1 + 4, sc1, mn1);
                    const uint8x16_t qh0_lo = vld1q_u8(b0 + 16), qh0_hi = vld1q_u8(b0 + 32);
                    const uint8x16_t qh1_lo = vld1q_u8(b1 + 16), qh1_hi = vld1q_u8(b1 + 32);
                    const int sbl = sb & 3;
                    for (int g = 0; g < 4; ++g) {
                        const uint8x16_t r0_lo = vld1q_u8(b0 + 48 + 32 * g);
                        const uint8x16_t r0_hi = vld1q_u8(b0 + 48 + 32 * g + 16);
                        const uint8x16_t r1_lo = vld1q_u8(b1 + 48 + 32 * g);
                        const uint8x16_t r1_hi = vld1q_u8(b1 + 48 + 32 * g + 16);
                        for (int hh = 0; hh < 2; ++hh) {
                            const int j = 2 * g + hh;
                            const uint8x16_t hm = vdupq_n_u8(static_cast<std::uint8_t>(1u << j));
                            const int8x16_t a0 = vld1q_s8(aq + 256 * sb + 32 * j);
                            const int8x16_t a1 = vld1q_s8(aq + 256 * sb + 32 * j + 16);
                            const float da = ad[8 * sb + j];
                            const float sa = as[8 * sb + j];
                            // Row 0
                            {
                                const uint8x16_t ql_lo = hh ? vshrq_n_u8(r0_lo, 4) : vandq_u8(r0_lo, m4);
                                const uint8x16_t ql_hi = hh ? vshrq_n_u8(r0_hi, 4) : vandq_u8(r0_hi, m4);
                                const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(ql_lo, vandq_u8(vtstq_u8(qh0_lo, hm), m16)));
                                const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(ql_hi, vandq_u8(vtstq_u8(qh0_hi, hm), m16)));
                                const int isum = dot32_s8_vec(w0, w1, a0, a1);
                                float v = lane0[8 * sbl + j];
                                v = std::fmaf(static_cast<float>(isum), (d0 * static_cast<float>(sc0[j])) * da, v);
                                v = std::fmaf(-(dm0 * static_cast<float>(mn0[j])), sa, v);
                                lane0[8 * sbl + j] = v;
                            }
                            // Row 1
                            {
                                const uint8x16_t ql_lo = hh ? vshrq_n_u8(r1_lo, 4) : vandq_u8(r1_lo, m4);
                                const uint8x16_t ql_hi = hh ? vshrq_n_u8(r1_hi, 4) : vandq_u8(r1_hi, m4);
                                const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(ql_lo, vandq_u8(vtstq_u8(qh1_lo, hm), m16)));
                                const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(ql_hi, vandq_u8(vtstq_u8(qh1_hi, hm), m16)));
                                const int isum = dot32_s8_vec(w0, w1, a0, a1);
                                float v = lane1[8 * sbl + j];
                                v = std::fmaf(static_cast<float>(isum), (d1 * static_cast<float>(sc1[j])) * da, v);
                                v = std::fmaf(-(dm1 * static_cast<float>(mn1[j])), sa, v);
                                lane1[8 * sbl + j] = v;
                            }
                        }
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 176;
                const float d = rows::half_to_float(rd16(blk)), dmin = rows::half_to_float(rd16(blk + 2));
                int sc[8], mn[8];
                unpack_q5k_sc(blk + 4, sc, mn);
                const uint8x16_t qh_lo = vld1q_u8(blk + 16), qh_hi = vld1q_u8(blk + 32);
                const int sbl = sb & 3;
                for (int g = 0; g < 4; ++g) {
                    const uint8x16_t r_lo = vld1q_u8(blk + 48 + 32 * g);
                    const uint8x16_t r_hi = vld1q_u8(blk + 48 + 32 * g + 16);
                    for (int hh = 0; hh < 2; ++hh) {
                        const int j = 2 * g + hh;
                        const uint8x16_t hm = vdupq_n_u8(static_cast<std::uint8_t>(1u << j));
                        const uint8x16_t ql_lo = hh ? vshrq_n_u8(r_lo, 4) : vandq_u8(r_lo, m4);
                        const uint8x16_t ql_hi = hh ? vshrq_n_u8(r_hi, 4) : vandq_u8(r_hi, m4);
                        const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(ql_lo, vandq_u8(vtstq_u8(qh_lo, hm), m16)));
                        const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(ql_hi, vandq_u8(vtstq_u8(qh_hi, hm), m16)));
                        const float dsc = d * static_cast<float>(sc[j]);
                        const float mm = dmin * static_cast<float>(mn[j]);
                        for (int t = 0; t < nn; ++t) {
                            const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * j)
                                                           : vld1q_s8(ab(act[t0 + t])[8 * sb + j].q);
                            const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * j + 16)
                                                           : vld1q_s8(ab(act[t0 + t])[8 * sb + j].q + 16);
                            const float da = ap.cached ? ap.d[t][8 * sb + j] : ab(act[t0 + t])[8 * sb + j].d;
                            const float sa = ap.cached ? ap.s[t][8 * sb + j] : ab(act[t0 + t])[8 * sb + j].s;
                            const int isum = dot32_s8_vec(w0, w1, a0, a1);
                            float v = lane[t][8 * sbl + j];
                            v = std::fmaf(static_cast<float>(isum), dsc * da, v);
                            v = std::fmaf(-mm, sa, v);
                            lane[t][8 * sbl + j] = v;
                        }
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

// ---- 5. IQ4_XS (type 23): 256 vals, 136 B; lane = 8*(sb&3) + ib -----------------------------------------------------
void iq4_xs_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int8x16_t lut = vld1q_s8(rows::tables::kvalues_iq4nl());
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8, false);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            float* out0 = out[t0];
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int sb = 0; sb < nsb; ++sb) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(sb) * 136;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(sb) * 136;
                    const float d0 = rows::half_to_float(rd16(b0)), d1 = rows::half_to_float(rd16(b1));
                    const std::uint16_t sh0 = rd16(b0 + 2), sh1 = rd16(b1 + 2);
                    const std::uint8_t *sl0 = b0 + 4, *qs0 = b0 + 8;
                    const std::uint8_t *sl1 = b1 + 4, *qs1 = b1 + 8;
                    const int sbl = sb & 3;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int8x16_t a0 = vld1q_s8(aq + 256 * sb + 32 * ib);
                        const int8x16_t a1 = vld1q_s8(aq + 256 * sb + 32 * ib + 16);
                        const float da = ad[8 * sb + ib];
                        // Row 0
                        {
                            const uint8x16_t q = vld1q_u8(qs0 + 16 * ib);
                            const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                            const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                            const int isum = dot32_s8_vec(w0, w1, a0, a1);
                            const int ls = ((sl0[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((sh0 >> (2 * ib)) & 3u) << 4);
                            const float dl = d0 * static_cast<float>(ls - 32);
                            lane0[8 * sbl + ib] = std::fmaf(static_cast<float>(isum), dl * da, lane0[8 * sbl + ib]);
                        }
                        // Row 1
                        {
                            const uint8x16_t q = vld1q_u8(qs1 + 16 * ib);
                            const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                            const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                            const int isum = dot32_s8_vec(w0, w1, a0, a1);
                            const int ls = ((sl1[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((sh1 >> (2 * ib)) & 3u) << 4);
                            const float dl = d1 * static_cast<float>(ls - 32);
                            lane1[8 * sbl + ib] = std::fmaf(static_cast<float>(isum), dl * da, lane1[8 * sbl + ib]);
                        }
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 136;
                const float d = rows::half_to_float(rd16(blk));
                const std::uint16_t sh = rd16(blk + 2);
                const std::uint8_t *sl = blk + 4, *qs = blk + 8;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8x16_t q = vld1q_u8(qs + 16 * ib);
                    const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                    const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int t = 0; t < nn; ++t) {
                        const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q);
                        const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 256 * sb + 32 * ib + 16)
                                                       : vld1q_s8(ab(act[t0 + t])[8 * sb + ib].q + 16);
                        const float da = ap.cached ? ap.d[t][8 * sb + ib] : ab(act[t0 + t])[8 * sb + ib].d;
                        const int isum = dot32_s8_vec(w0, w1, a0, a1);
                        lane[t][8 * sbl + ib] = std::fmaf(static_cast<float>(isum), dl * da, lane[t][8 * sbl + ib]);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

// ---- 6. IQ4_NL (type 20): 32 vals, 18 B; lane = b & 31 --------------------------------------------------------------
void iq4_nl_neon_impl(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out) {
    const int nb = static_cast<int>(k / 32);
    const int8x16_t lut = vld1q_s8(rows::tables::kvalues_iq4nl());
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    NeonActPack ap;
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nb, false);
        int r = r0;
        if (nn == 1 && ap.cached) {
            const std::int8_t* aq = ap.q[0];
            const float* ad = ap.d[0];
            float* out0 = out[t0];
            for (; r + 1 < r1; r += 2) {
                alignas(16) float lane0[32] = {};
                alignas(16) float lane1[32] = {};
                const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
                const std::uint8_t* row1 = row0 + rb;
                for (int b = 0; b < nb; ++b) {
                    const std::uint8_t* b0 = row0 + static_cast<std::size_t>(b) * 18;
                    const std::uint8_t* b1 = row1 + static_cast<std::size_t>(b) * 18;
                    const int8x16_t a0 = vld1q_s8(aq + 32 * b);
                    const int8x16_t a1 = vld1q_s8(aq + 32 * b + 16);
                    const float da = ad[b];
                    {
                        const uint8x16_t q = vld1q_u8(b0 + 2);
                        const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                        const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                        const int isum = dot32_s8_vec(w0, w1, a0, a1);
                        lane0[b & 31] = std::fmaf(static_cast<float>(isum), rows::half_to_float(rd16(b0)) * da, lane0[b & 31]);
                    }
                    {
                        const uint8x16_t q = vld1q_u8(b1 + 2);
                        const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                        const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                        const int isum = dot32_s8_vec(w0, w1, a0, a1);
                        lane1[b & 31] = std::fmaf(static_cast<float>(isum), rows::half_to_float(rd16(b1)) * da, lane1[b & 31]);
                    }
                }
                out0[r] = butterfly32_vec(lane0);
                out0[r + 1] = butterfly32_vec(lane1);
            }
        }
        for (; r < r1; ++r) {
            alignas(16) float lane[rows::kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
                const float d = rows::half_to_float(rd16(blk));
                const uint8x16_t q = vld1q_u8(blk + 2);
                const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(q, m4));
                const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                for (int t = 0; t < nn; ++t) {
                    const int8x16_t a0 = ap.cached ? vld1q_s8(ap.q[t] + 32 * b) : vld1q_s8(ab(act[t0 + t])[b].q);
                    const int8x16_t a1 = ap.cached ? vld1q_s8(ap.q[t] + 32 * b + 16) : vld1q_s8(ab(act[t0 + t])[b].q + 16);
                    const float da = ap.cached ? ap.d[t][b] : ab(act[t0 + t])[b].d;
                    const int isum = dot32_s8_vec(w0, w1, a0, a1);
                    lane[t][b & 31] = std::fmaf(static_cast<float>(isum), d * da, lane[t][b & 31]);
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_vec(lane[t]);
        }
    }
}

#endif  // STRATA_NEON_V2_ARM64

}  // namespace

void iq2_s_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                        const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().iq2_s_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    iq2_s_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeIQ2_S)(w, rb, k, act, nt, r0, r1, out);
#endif
}

void q2_k_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                       const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().q2_k_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    q2_k_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeQ2_K)(w, rb, k, act, nt, r0, r1, out);
#endif
}

void iq3_s_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                        const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().iq3_s_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    iq3_s_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeIQ3_S)(w, rb, k, act, nt, r0, r1, out);
#endif
}

void q5_k_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                       const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().q5_k_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    q5_k_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeQ5_K)(w, rb, k, act, nt, r0, r1, out);
#endif
}

void iq4_xs_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                         const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().iq4_xs_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    iq4_xs_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeIQ4_XS)(w, rb, k, act, nt, r0, r1, out);
#endif
}

void iq4_nl_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                         const void* const* act, int nt, int r0, int r1, float* const* out) {
    neon_ext_stats().iq4_nl_calls.fetch_add(1, std::memory_order_relaxed);
#if STRATA_NEON_V2_ARM64
    iq4_nl_neon_impl(w, rb, k, act, nt, r0, r1, out);
#else
    rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(w, rb, k, act, nt, r0, r1, out);
#endif
}

rows::DotRowsFn neon_ext_for_type(int type) noexcept {
#if STRATA_NEON_V2_ARM64
    switch (type) {
        case rows::kTypeIQ2_S:  return iq2_s_rows_neon_v2;
        case rows::kTypeQ2_K:   return q2_k_rows_neon_v2;
        case rows::kTypeIQ3_S:  return iq3_s_rows_neon_v2;
        case rows::kTypeQ5_K:   return q5_k_rows_neon_v2;
        case rows::kTypeIQ4_XS: return iq4_xs_rows_neon_v2;
        case rows::kTypeIQ4_NL: return iq4_nl_rows_neon_v2;
        default:                return nullptr;
    }
#else
    (void)type;
    return nullptr;
#endif
}

void neon_fused_gu_swiglu_quant_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                     int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                     std::int64_t k, float swiglu_clamp,
                                     const void* const* act, int nt, int r0, int r1,
                                     void* const* hq_out, float* const* ff_out_opt) {
    if (r1 <= r0 || nt <= 0) return;
    neon_ext_stats().fused_gu_calls.fetch_add(1, std::memory_order_relaxed);
    auto pick_fn = [](int tp) -> rows::DotRowsFn {
        if (rows::DotRowsFn fn = neon_ext_for_type(tp)) return fn;
        return rows::best().for_type(tp);
    };
    const rows::DotRowsFn gfn = pick_fn(gate_type);
    const rows::DotRowsFn ufn = pick_fn(up_type);
    if (!gfn || !ufn) return;

    // 32-row L1 tile: compute gate[32] and up[32] in L1, apply clamped SwiGLU + Rule-E Q8_1 immediately.
    alignas(16) float g_tile[rows::kMaxTokens][32];
    alignas(16) float u_tile[rows::kMaxTokens][32];
    alignas(16) float h_tile[32];
    float* gp[rows::kMaxTokens];
    float* up[rows::kMaxTokens];
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = std::min(rows::kMaxTokens, nt - t0);
        for (int rb0 = r0; rb0 < r1; rb0 += 32) {
            const int rb1 = std::min(rb0 + 32, r1);
            const int cnt = rb1 - rb0;
            for (int t = 0; t < nn; ++t) {
                gp[t] = g_tile[t];
                up[t] = u_tile[t];
            }
            gfn(gate_w + static_cast<std::size_t>(rb0) * gate_rb, gate_rb, k, act + t0, nn, 0, cnt, gp);
            ufn(up_w + static_cast<std::size_t>(rb0) * up_rb, up_rb, k, act + t0, nn, 0, cnt, up);
            for (int t = 0; t < nn; ++t) {
                for (int i = 0; i < cnt; ++i) {
                    const float h = swiglu_scalar(g_tile[t][i], u_tile[t][i], swiglu_clamp);
                    h_tile[i] = h;
                    if (ff_out_opt && ff_out_opt[t0 + t]) ff_out_opt[t0 + t][rb0 + i] = h;
                }
                if (hq_out && hq_out[t0 + t] && cnt == 32 && (rb0 & 31) == 0) {
                    ActBlock* dst = static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32);
                    own::quantize_act_block(h_tile, dst);
                }
            }
        }
    }
}

}  // namespace strata::hy4_flash::cpu::neon_v2
