// src/quant/x86/dot_avx2.cpp - the AVX2 tier of the quant layer's dot kernels.
//
// What is here: the registration table of the Avx2 contract (the plain kernels `avx2::dot_<N>` come from x86_dots.inc, which is included below
// and is also each optimised kernel's bit oracle) and Strata's optimised kernels
//
//     dot_{q8_0_q8_0, mxfp4_q8_0, q4_K_q8_K, q5_K_q8_K, q6_K_q8_K, iq1_s_q8_K, iq1_m_q8_K, iq2_xxs_q8_K, iq2_xs_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_opt   one weight row x one activation row
//     dot_{q8_0_q8_0, mxfp4_q8_0, q2_K_q8_K, q3_K_q8_K, q4_K_q8_K, q6_K_q8_K, iq1_s_q8_K, iq1_m_q8_K, iq2_xxs_q8_K, iq2_xs_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_x4_avx2   four weight rows x one activation row
//     dot_{mxfp4_q8_0, iq1_s_q8_K, iq1_m_q8_K, iq2_xxs_q8_K, iq2_xs_q8_K, iq3_s_q8_K}_mt_avx2         multi-token shared-decode row range
//
// All of them compute the same bits as the plain kernel of the same name.  What was measured on the plain kernels (probe_*.cpp / model_*.cpp in
// tests/clean_p2) and is reproduced here:
//   * The integer part of a block is exact and lands in 8 int32 lanes: lane l holds the products of elements 4l .. 4l+3 of every 32-element group
//     (Q6_K adds its bias term, -32 * scale * bsums, to lane t / 2 for sub-block t; Q4_K keeps 4 min lanes (sub-block pairs), Q5_K one min sum).
//   * The float part per block is acc[l] = fma(D, float(lane l), acc[l]) with D = float(d_w) * d_a (IQ3_XXS: times 0.25), blocks in order.
//   * Q5_K keeps its single min sum in a scalar float updated by ordinary C arithmetic (accm + dm * mtot), which the compiler fuses or not exactly as it
//     does in the plain kernel of the same translation unit (GCC / Clang fuse, MSVC does not): bit identity holds under either.
//   * The 8 float lanes are added as ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)); Q4_K / Q5_K subtract their min part (4 lanes added as
//     (m0 + m2) + (m1 + m3), or one float) from that sum.
//   * Where a kernel moves the sign of a weight (or of a grid sign) onto the activation with the usual abs / sign trick, an activation of -128
//     wraps; that is part of the bits and is kept (Q8_0, IQ4_XS, IQ3_XXS).  Q6_K / Q4_K / Q5_K weights are unsigned and have no such effect.
// The float chain acc = fma(D, lanes, acc) is sequential per row (it is the contract); the integer work of a block does not depend on it, so the
// blocks' integer parts overlap in the out-of-order core.
// Compiled with AVX2 + FMA + F16C only (no EVEX / ZMM instruction), MSVC-compatible intrinsics only.
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define D2_UNROLL4 _Pragma("GCC unroll 4")
#define D2_UNROLL8 _Pragma("GCC unroll 8")
#else
#define D2_UNROLL4
#define D2_UNROLL8
#endif

namespace strata::quant {
#if defined(STRATA_QUANT_AVXVNNI_TU)
#if defined(__AVXVNNI__) || defined(_MSC_VER)
#define STRATA_QUANT_USE_VNNI 1
#else
#define STRATA_QUANT_USE_VNNI 0
#endif
namespace avxvnni {
#else
#define STRATA_QUANT_USE_VNNI 0
namespace avx2 {
#endif

#include "x86_helpers.inc"
#include "x86_dots.inc"

namespace d2_ {

// ---- small helpers ---------------------------------------------------------------------------------------------------------------------------

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): the lane order of the Avx2 contract
inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // (v0+v4, v1+v5, v2+v6, v3+v7)
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));                                    // (a0+a2, a1+a3, ..)
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// (m0 + m2) + (m1 + m3)
inline float tree4(__m128 a) {
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// u8 x s8 products of 32 bytes -> int16 pair sums -> (times 16 x int16 scales) int32 lanes of 4 products
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256i madd_acc(__m256i acc, __m256i u8, __m256i s8, __m256i scale16) {
#if STRATA_QUANT_USE_VNNI
    return _mm256_dpwssd_avx_epi32(acc, _mm256_maddubs_epi16(u8, s8), scale16);
#else
    return _mm256_add_epi32(acc, madd_group(u8, s8, scale16));
#endif
}
inline __m256i dpbusd_zero(__m256i u8, __m256i s8) {
#if STRATA_QUANT_USE_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}
inline __m256i dpwssd_acc(__m256i acc, __m256i a16, __m256i b16) {
#if STRATA_QUANT_USE_VNNI
    return _mm256_dpwssd_avx_epi32(acc, a16, b16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a16, b16));
#endif
}

// a block's float accumulation step: acc += D * float(lanes), fused
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

#ifndef D2_NO_PREFETCH
inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}
#else
inline void prefetch2(const uint8_t*) {}
#endif

// Q4_K / Q5_K 6-bit scales and mins of a block (12 bytes at s12).  The eight scales go to memory as 32-bit words (scale in both halves), so that
// each sub-block's scale is one broadcast load; the eight mins come back as a register of 32-bit words (min in the low half) for the min madd.
inline __m256i unpack_scales_mins(const uint8_t* s12, uint32_t sc32[8]) {
    const uint32_t u0 = ld32(s12), u1 = ld32(s12 + 4), u2 = ld32(s12 + 8);
    const uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    const uint32_t m_lo = u1 & 0x3f3f3f3fu;
    const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
    _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
    const __m256i md = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
    return md;
}

// the min products of a block: lane j = m_j * B_j with B_j = bsums[2j] + bsums[2j+1] added as 16-bit integers (8 x int32)
inline __m256i min_products(__m256i m32, const uint8_t* bsums) {
    const __m256i bs = ld256(bsums);
    return _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m32);   // the high half of each pair is multiplied by 0
}
// Q4_K: the four min lanes m_{2k} B_{2k} + m_{2k+1} B_{2k+1} sit in the even lanes (the odd lanes hold unused values)
inline __m256i min_lanes4(__m256i mm, const uint8_t* bsums) {
    const __m256i p = min_products(mm, bsums);
    return _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
}
// (k0 + k2) + (k1 + k3) of the four min lanes held in the even lanes of v
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // lanes 0+4, 1+5, 2+6, 3+7
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));                              // (0+4) + (2+6)
}

inline __m256i bcast16p(const uint32_t* p) { return _mm256_set1_epi32((int)*p); }

// ============================================================================================================================================
// Q8_0 x Q8_0 : 34-byte blocks of 32 elements
// ============================================================================================================================================
inline __m256i q8_0_lanes(const uint8_t* w, const uint8_t* y) {
    const __m256i x = ld256(w + 2);
    const __m256i ax = _mm256_sign_epi8(x, x);                   // |x| (128 for -128, read as unsigned)
    const __m256i sy = _mm256_sign_epi8(ld256(y + 2), x);        // y with the sign of x (a y of -128 under a negative x wraps)
    return dpbusd_zero(ax, sy);
}

// ============================================================================================================================================
// Q4_K / Q5_K x Q8_K : 144 / 176-byte blocks of 256 elements; activation block 292 bytes (d float, qs[256], bsums[16] int16)
// ============================================================================================================================================
// sub-blocks j = 2g (low nibbles of qs[32g .. 32g+31]) and 2g+1 (high nibbles); aq = the activation's qs
inline __m256i q4_K_lanes(const uint8_t* wq, const uint32_t sc[8], const uint8_t* aq) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int g = 0; g < 4; ++g) {
        const __m256i q = ld256(wq + 32 * g);
        const __m256i lo = _mm256_and_si256(q, lowmask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        s0 = madd_acc(s0, lo, ld256(aq + 64 * g), bcast16p(sc + 2 * g));
        s1 = madd_acc(s1, hi, ld256(aq + 64 * g + 32), bcast16p(sc + 2 * g + 1));
    }
    return _mm256_add_epi32(s0, s1);
}

// the fifth bit of sub-block J: bit J of qh[l] for element l of the 32-group, moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    const __m256i sh = (J <= 4) ? _mm256_slli_epi16(qh, 4 - (J <= 4 ? J : 4)) : _mm256_srli_epi16(qh, (J > 4 ? J : 4) - 4);
    return _mm256_and_si256(sh, _mm256_set1_epi8(0x10));
}

template <int G>
inline void q5_pair(const uint8_t* wq, __m256i qh, const uint32_t sc[8], const uint8_t* aq, __m256i& s0, __m256i& s1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, lowmask), q5_bit<2 * G>(qh));
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask), q5_bit<2 * G + 1>(qh));
    s0 = madd_acc(s0, lo, ld256(aq + 64 * G), bcast16p(sc + 2 * G));
    s1 = madd_acc(s1, hi, ld256(aq + 64 * G + 32), bcast16p(sc + 2 * G + 1));
}

inline __m256i q5_K_lanes(const uint8_t* qh_p, const uint8_t* wq, const uint32_t sc[8], const uint8_t* aq) {
    const __m256i qh = ld256(qh_p);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    q5_pair<0>(wq, qh, sc, aq, s0, s1);
    q5_pair<1>(wq, qh, sc, aq, s0, s1);
    q5_pair<2>(wq, qh, sc, aq, s0, s1);
    q5_pair<3>(wq, qh, sc, aq, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks: ql[128], qh[64], scales[16] int8, d half
// ============================================================================================================================================
inline __m256i q6_K_lanes(const uint8_t* xb, const uint8_t* yb) {
    const uint8_t* ql = xb;
    const uint8_t* qh = xb + 128;
    alignas(32) int16_t sc16[16];
    const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
    _mm256_store_si256((__m256i*)sc16, sc16v);
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    // scale pair (sc[s0], sc[s0+1]) broadcast as 32 bits, then word 0 to the low lane and word 1 to the high lane
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int h = 0; h < 2; ++h) {
        const __m256i a = ld256(ql + 64 * h);          // low nibbles: group 0, high nibbles: group 2
        const __m256i b = ld256(ql + 64 * h + 32);     // low nibbles: group 1, high nibbles: group 3
        const __m256i hb = ld256(qh + 32 * h);         // two high bits for each of the four groups
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
        const uint8_t* aq = yb + 4 + 128 * h;
        int32_t pr[4];
        std::memcpy(&pr[0], &sc16[8 * h + 0], 4);
        std::memcpy(&pr[1], &sc16[8 * h + 2], 4);
        std::memcpy(&pr[2], &sc16[8 * h + 4], 4);
        std::memcpy(&pr[3], &sc16[8 * h + 6], 4);
        s0 = madd_acc(s0, q0, ld256(aq), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[0]), pick));
        s1 = madd_acc(s1, q1, ld256(aq + 32), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[1]), pick));
        s0 = madd_acc(s0, q2, ld256(aq + 64), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[2]), pick));
        s1 = madd_acc(s1, q3, ld256(aq + 96), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[3]), pick));
    }
    // bias: -32 * sum over sub-block pairs of scale_t * bsums_t, lane t / 2
    const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
    return _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
}

// ============================================================================================================================================
// IQ4_XS x Q8_K : 136-byte blocks: d half, scales_h u16, scales_l[4], qs[128]
// ============================================================================================================================================
// the eight group scales (ls - 32) as int16
inline __m128i iq4_xs_scales(const uint8_t* xb) {
    const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld32(xb + 4)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld16(xb + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                                          _mm256_set1_epi32(3)), 4);
    const __m256i v = _mm256_sub_epi32(_mm256_or_si256(lo, hi), _mm256_set1_epi32(32));
    return _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

inline __m256i iq4_group(__m256i kv, const uint8_t* ay, __m256i scale16) {
    const __m256i ax = _mm256_sign_epi8(kv, kv);
    const __m256i sy = _mm256_sign_epi8(ld256(ay), kv);
    return madd_group(ax, sy, scale16);
}

inline __m256i iq4_xs_lanes(const uint8_t* xb, const uint8_t* aq) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(16) int16_t ls[8];
    _mm_store_si128((__m128i*)ls, iq4_xs_scales(xb));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int k = 0; k < 4; ++k) {   // two groups per step: groups 2k and 2k + 1 share one 32-byte load
        const __m256i raw = ld256(xb + 8 + 32 * k);
        const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, lowmask));                     // low nibbles: elements 0..15 of groups 2k | 2k+1
        const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask)); // high nibbles: elements 16..31
        const __m256i kv0 = _mm256_permute2x128_si256(lo, hi, 0x20);   // group 2k
        const __m256i kv1 = _mm256_permute2x128_si256(lo, hi, 0x31);   // group 2k + 1
        s0 = _mm256_add_epi32(s0, iq4_group(kv0, aq + 64 * k, _mm256_set1_epi16(ls[2 * k])));
        s1 = _mm256_add_epi32(s1, iq4_group(kv1, aq + 64 * k + 32, _mm256_set1_epi16(ls[2 * k + 1])));
    }
    return _mm256_add_epi32(s0, s1);
}

}  // namespace d2_

// ============================================================================================================================================
// the kernels
// ============================================================================================================================================
void dot_q8_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 34;
        const uint8_t* yb = y + (size_t)i * 34;
        const float D = h2f(d2_::ld16(xb)) * h2f(d2_::ld16(yb));
        acc = d2_::acc_step(acc, D, d2_::q8_0_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q8_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 32;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 34;
        const float dy = h2f(d2_::ld16(yb));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 34;
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * dy, d2_::q8_0_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {
// one Q4_K block of one row against the activation block: float accumulators updated
inline void q4_K_block(const uint8_t* xb, const uint8_t* yb, __m256& acc, __m256& accm) {
    const float da = ldf(yb);
    alignas(32) uint32_t sc[8];
    const __m256i m = unpack_scales_mins(xb + 4, sc);
    acc = acc_step(acc, h2f(ld16(xb)) * da, q4_K_lanes(xb + 16, sc, yb + 4));
#ifndef D2_NO_MIN
    const float dm = h2f(ld16(xb + 2)) * da;
    accm = _mm256_fmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(min_lanes4(m, yb + 260)), accm);
#endif
}
}  // namespace d2_

void dot_q4_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        d2_::prefetch2(x + (size_t)(i + 3) * 144);
        d2_::q4_K_block(x + (size_t)i * 144, y + (size_t)i * 292, acc, accm);
    }
    *s = d2_::tree8(acc) - d2_::tree4_even(accm);
}

void dot_q4_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 accm[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            d2_::prefetch2(w0 + r * row_bytes + (size_t)(i + 2) * 144);
            d2_::q4_K_block(w0 + r * row_bytes + (size_t)i * 144, yb, acc[r], accm[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]) - d2_::tree4_even(accm[r]);
}

void dot_q5_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    float accm = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 176;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 176);
        const float da = d2_::ldf(yb);
        alignas(32) uint32_t sc[8];
        const __m256i m = d2_::unpack_scales_mins(xb + 4, sc);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * da, d2_::q5_K_lanes(xb + 16, xb + 48, sc, yb + 4));
        // the min part of Q5_K is one integer per block: sum_j m_j * (bsums[2j] + bsums[2j+1])
        const __m256i p = d2_::min_products(m, yb + 260);
        const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
        const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
        // plain C arithmetic on purpose: the plain kernel's scalar tail contracts into an fma exactly where the translation unit's flags allow it
        // (GCC / Clang here, not MSVC), and this must follow the same flags
        const float dm = h2f(d2_::ld16(xb + 2)) * da;
        accm = accm + dm * (float)mtot;
    }
    *s = d2_::tree8(acc) - accm;
}

void dot_q6_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 210;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 210);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb + 208)) * d2_::ldf(yb), d2_::q6_K_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q6_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 210;
            d2_::prefetch2(xb + 2 * 210);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb + 208)) * da, d2_::q6_K_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 136;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 136);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb), d2_::iq4_xs_lanes(xb, yb + 4));
    }
    *s = d2_::tree8(acc);
}

void dot_iq4_xs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 136;
            d2_::prefetch2(xb + 2 * 136);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da, d2_::iq4_xs_lanes(xb, yb + 4));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {

// 4-bit odd scale table (2*s + 1 for s in 0..15): memory-broadcast vpbroadcastw avoids 2 Port-5 uops (vmovd + vpbroadcastw) per group.
alignas(32) static const int16_t k_iq3_scales[16] = {
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};

// Hardware vpgatherdd is fast on Intel 12th-14th gen+ (Alder/Raptor/Meteor/Arrow Lake, which all report AVX-VNNI and are immune to Downfall/GDS)
// and slower than GPR loads on AMD Zen 2/3/4 or Downfall-mitigated Skylake-Rocket Lake.  STRATA_IQ3S_GATHER=0|1 overrides.
inline bool iq3_use_gather() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_IQ3S_GATHER");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return caps().avx_vnni;
    }();
    return on;
}

inline __m256i iq3_xxs_lanes(const uint8_t* xb, const uint8_t* aq, bool use_gather) {
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL8
    for (int g = 0; g < 8; ++g) {
        const uint32_t wg = ld32(xb + 66 + 4 * g);
        const uint8_t* ip = xb + 2 + 8 * g;   // 8 grid points of 4 values (value k of a point in byte k of the 32-bit table entry)
        __m256i grid;
        if (use_gather) {
            const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)ip));
            grid = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx, 4);
        } else {
            const __m128i g0 = _mm_set_epi32((int)iq3xxs_grid[ip[3]], (int)iq3xxs_grid[ip[2]], (int)iq3xxs_grid[ip[1]], (int)iq3xxs_grid[ip[0]]);
            const __m128i g1 = _mm_set_epi32((int)iq3xxs_grid[ip[7]], (int)iq3xxs_grid[ip[6]], (int)iq3xxs_grid[ip[5]], (int)iq3xxs_grid[ip[4]]);
            grid = _mm256_set_m128i(g1, g0);
        }
        // the signs of the four runs of 8 elements: ksigns64 spreads a sign byte to 8 bytes of 00 / ff
        const __m256i neg = _mm256_set_epi64x((long long)ksigns64[(wg >> 21) & 127], (long long)ksigns64[(wg >> 14) & 127],
                                              (long long)ksigns64[(wg >> 7) & 127], (long long)ksigns64[wg & 127]);
        const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(ld256(aq + 32 * g), neg), neg);   // -y where neg (a y of -128 wraps)
        const __m256i t = madd_group(grid, sy, _mm256_set1_epi16(k_iq3_scales[wg >> 28]));
        if (g & 1) s1 = _mm256_add_epi32(s1, t); else s0 = _mm256_add_epi32(s0, t);
    }
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half (0), qs[64] (2), qh[8] (66), signs[32] (74), scales[4] (106)
// Eliminates the 32-byte store -> 4-byte load forwarding stall (`union index_t`) in x86_dots.inc::dot_iq3_s_q8_K.
// Bit-exact against avx2::dot_iq3_s_q8_K for all inputs (including -128 activation wrap).
// ============================================================================================================================================
inline __m256i iq3_s_sign_mask(const uint8_t* signs4, __m256i mask1, __m256i mask2) {
    const __m256i aux = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(signs4)), mask1), mask2);
    return _mm256_cmpeq_epi8(aux, mask2);
}

inline __m256i iq3_s_grid_gpr64(const uint8_t* qs, uint32_t qh_byte) {
    const uint32_t h0 = (qh_byte << 8) & 256u;
    const uint32_t h1 = (qh_byte << 7) & 256u;
    const uint32_t h2 = (qh_byte << 6) & 256u;
    const uint32_t h3 = (qh_byte << 5) & 256u;
    const uint32_t h4 = (qh_byte << 4) & 256u;
    const uint32_t h5 = (qh_byte << 3) & 256u;
    const uint32_t h6 = (qh_byte << 2) & 256u;
    const uint32_t h7 = (qh_byte << 1) & 256u;
    const uint64_t g01 = (uint64_t)iq3s_grid[qs[0] | h0] | ((uint64_t)iq3s_grid[qs[1] | h1] << 32);
    const uint64_t g23 = (uint64_t)iq3s_grid[qs[2] | h2] | ((uint64_t)iq3s_grid[qs[3] | h3] << 32);
    const uint64_t g45 = (uint64_t)iq3s_grid[qs[4] | h4] | ((uint64_t)iq3s_grid[qs[5] | h5] << 32);
    const uint64_t g67 = (uint64_t)iq3s_grid[qs[6] | h6] | ((uint64_t)iq3s_grid[qs[7] | h7] << 32);
    return _mm256_set_epi64x((long long)g67, (long long)g45, (long long)g23, (long long)g01);
}

inline __m256i iq3_s_lanes_gpr64(const uint8_t* xb, const uint8_t* aq, __m256i mask1, __m256i mask2) {
    const uint8_t* qs = xb + 2;
    const uint8_t* qh = xb + 66;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int g = 0; g < 4; ++g) {
        const uint8_t sc = scales[g];
        const __m256i q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
        const __m256i q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
        const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
        const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
        const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
        const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
        s0 = madd_acc(s0, q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf]));
        s1 = madd_acc(s1, q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4]));
    }
    return _mm256_add_epi32(s0, s1);
}

inline __m256i iq3_s_lanes_gather(const uint8_t* xb, const uint8_t* aq,
                                  __m256i mask1, __m256i mask2,
                                  __m256i idx_shift, __m256i idx_mask) {
    const uint8_t* qs = xb + 2;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        __m256i qhv = _mm256_set1_epi32((int)ld32(xb + 66 + 4 * half));
        for (int p = 0; p < 2; ++p) {
            const int g = 2 * half + p;
            const uint8_t sc = scales[g];
            const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
            const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
            qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
            const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
            if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
            const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
            const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
            s0 = madd_acc(s0, q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf]));
            s1 = madd_acc(s1, q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4]));
        }
    }
    return _mm256_add_epi32(s0, s1);
}

// Multi-token bit-exact IQ3_S row kernel: decodes each weight block's grid & sign masks ONCE for T tokens (T in 1..4).
template <int T, bool UseGather>
inline void iq3_s_row_mt_T(int nb, const uint8_t* STRATA_RESTRICT w, const uint8_t* const* STRATA_RESTRICT acts,
                           float* STRATA_RESTRICT out_t,
                           __m256i mask1, __m256i mask2, __m256i idx_shift, __m256i idx_mask) {
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = w + (size_t)i * 110;
        prefetch2(xb + 3 * 110);
        const float dw = h2f(ld16(xb));
        const uint8_t* qs = xb + 2;
        const uint8_t* qh = xb + 66;
        const uint8_t* signs = xb + 74;
        const uint8_t* scales = xb + 106;
        __m256i sum[T];
        for (int t = 0; t < T; ++t) sum[t] = _mm256_setzero_si256();
        const size_t yoff = (size_t)i * 292;

        for (int half = 0; half < 2; ++half) {
            __m256i qhv = UseGather ? _mm256_set1_epi32((int)ld32(qh + 4 * half)) : _mm256_setzero_si256();
            for (int p = 0; p < 2; ++p) {
                const int g = 2 * half + p;
                const uint8_t sc = scales[g];

                __m256i q2_0;
                if constexpr (UseGather) {
                    const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
                    const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
                    qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
                }
                const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
                const __m256i sc0 = _mm256_set1_epi16(k_iq3_scales[sc & 0xf]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg0, q8), neg0);
                    sum[t] = madd_acc(sum[t], q2_0, q8s, sc0);
                }

                __m256i q2_1;
                if constexpr (UseGather) {
                    const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
                    const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
                    if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
                }
                const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
                const __m256i sc1 = _mm256_set1_epi16(k_iq3_scales[sc >> 4]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g + 32);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg1, q8), neg1);
                    sum[t] = madd_acc(sum[t], q2_1, q8s, sc1);
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            acc[t] = acc_step(acc[t], dw * ldf(acts[t] + yoff), sum[t]);
        }
    }
    for (int t = 0; t < T; ++t) out_t[t] = tree8(acc[t]);
}

template <bool UseGather>
void iq3_s_mt_rows_impl(int n, const uint8_t* w0, size_t row_bytes, const void* const* acts, int nt,
                        float* const* out, int r0, int r1, float scale) {
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w0 + (size_t)r * row_bytes;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const uint8_t* ap[4] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1],
                                    (const uint8_t*)acts[t + 2], (const uint8_t*)acts[t + 3]};
            float v[4];
            iq3_s_row_mt_T<4, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
            out[t + 3][r] = v[3] * scale;
        }
        const int rem = nt - t;
        if (rem == 3) {
            const uint8_t* ap[3] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1], (const uint8_t*)acts[t + 2]};
            float v[3];
            iq3_s_row_mt_T<3, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
        } else if (rem == 2) {
            const uint8_t* ap[2] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1]};
            float v[2];
            iq3_s_row_mt_T<2, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
        } else if (rem == 1) {
            const uint8_t* ap[1] = {(const uint8_t*)acts[t]};
            float v[1];
            iq3_s_row_mt_T<1, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t][r] = v[0] * scale;
        }
    }
}

}  // namespace d2_

// ============================================================================================================================================
// IQ3_XXS x Q8_K : 98-byte blocks: d half, 64 grid indices, 8 x uint32 (four 7-bit sign indices + a 4-bit scale)
// ============================================================================================================================================
void dot_iq3_xxs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 98;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 98);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb) * 0.25f, d2_::iq3_xxs_lanes(xb, yb + 4, use_gather));
    }
    *s = d2_::tree8(acc);
}

void dot_q2_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const __m256i bsums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q2_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q2_K));
            const block_q2_K& xb = *(const block_q2_K*)xp;
            const float d = dy * h2f(xb.d);
            const float dmin = -dy * h2f(xb.dmin);
            const __m128i ms = _mm_loadu_si128((const __m128i*)xb.scales);
            const __m128i sc8 = _mm_and_si128(ms, m4);
            const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
            const __m256i prod = _mm256_madd_epi16(_mm256_cvtepi8_epi16(mn8), bsums);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[r]);

            const __m256i all_sc = _mm256_cvtepi8_epi16(sc8);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));
            __m256i sumi = d2_::madd_group(_mm256_and_si256(qb0, m3), q8_0, _mm256_shuffle_epi8(sc_lo, sh0));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1, _mm256_shuffle_epi8(sc_lo, sh1));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2, _mm256_shuffle_epi8(sc_lo, sh2));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3, _mm256_shuffle_epi8(sc_lo, sh3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(qb1, m3), q8_4, _mm256_shuffle_epi8(sc_hi, sh0));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5, _mm256_shuffle_epi8(sc_hi, sh1));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6, _mm256_shuffle_epi8(sc_hi, sh2));
            sumi = d2_::madd_acc(sumi, _mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7, _mm256_shuffle_epi8(sc_hi, sh3));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_q3_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m256i b0 = _mm256_set1_epi8(1 << 0);
    const __m256i b1 = _mm256_set1_epi8(1 << 1);
    const __m256i b2 = _mm256_set1_epi8(1 << 2);
    const __m256i b3 = _mm256_set1_epi8(1 << 3);
    const __m256i b4 = _mm256_set1_epi8(1 << 4);
    const __m256i b5 = _mm256_set1_epi8(1 << 5);
    const __m256i b6 = _mm256_set1_epi8(1 << 6);
    const __m256i b7 = _mm256_set1_epi8((char)(1u << 7));
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q3_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q3_K));
            const block_q3_K& xb = *(const block_q3_K*)xp;
            const float d = dy * h2f(xb.d);

            uint32_t aux[3];
            std::memcpy(aux, xb.scales, 12);
            __m128i sc128 = _mm_set_epi32(
                (int)(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int)(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int)((aux[1] & kmask2)        | (((aux[2] >> 2) & kmask1) << 4)),
                (int)((aux[0] & kmask2)        | (((aux[2] >> 0) & kmask1) << 4)));
            sc128 = _mm_sub_epi8(sc128, m32);
            const __m256i all_sc = _mm256_cvtepi8_epi16(sc128);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i hb = _mm256_loadu_si256((const __m256i*)xb.hmask);
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));

            const __m256i h0 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b0), 2);
            const __m256i h1 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b1), 1);
            const __m256i h2 = _mm256_andnot_si256(hb, b2);
            const __m256i h3 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b3), 1);

            __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0), _mm256_maddubs_epi16(h0, q8_0));
            __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1), _mm256_maddubs_epi16(h1, q8_1));
            __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2), _mm256_maddubs_epi16(h2, q8_2));
            __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3), _mm256_maddubs_epi16(h3, q8_3));

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh0), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh1), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh2), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh3), p3);
            __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            const __m256i h4 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b4), 2);
            const __m256i h5 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b5), 3);
            const __m256i h6 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b6), 4);
            const __m256i h7 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b7), 5);

            __m256i p4 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4), _mm256_maddubs_epi16(h4, q8_4));
            __m256i p5 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5), _mm256_maddubs_epi16(h5, q8_5));
            __m256i p6 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6), _mm256_maddubs_epi16(h6, q8_6));
            __m256i p7 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7), _mm256_maddubs_epi16(h7, q8_7));

            p4 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh0), p4);
            p5 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh1), p5);
            p6 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh2), p6);
            p7 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh3), p7);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

// ---- Q2_0 x Q8_0: Strata's native AVX2 kernel, bit-identical to the scalar reference.
// It is bit-identical to dot_q2_0_q8_0_generic, the entry it replaces: the integer sum of each 32-weight half is exact (computed 32 at a time),
// and the float steps are the generic ones, in the generic order, unfused (STRATA_NOFUSE; dot_generic.cpp is -ffp-contract=off).
// A 32-weight half is 8 bytes, byte b holding weights 4b..4b+3 in bits 0-1, 2-3, 4-5, 6-7 (00 = -1, 01 = 0, 10 = +1, 11 = +2).
// Per 128-bit lane (4 bytes = 16 weights): the bytes are repeated in each dword, dword t is shifted right by 2t and masked to 2 bits, which
// gives the weights in the order (t, b); the activations are shuffled into the same order.  sum((q - 1) * y) = sum(q * y) - sum(y).
void dot_q2_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK2_0 == 0);
    const int nb = n / QK2_0;
    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m256i rep   = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
                                           4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i m3    = _mm256_set1_epi8(3);
    const __m256i yperm = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                           0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d0 = h2f(x[i].d);
        float sumi = 0.0f;
        for (int k = 0; k < 2; k++) {
            const block_q8_0* STRATA_RESTRICT yb = &y[i * 2 + k];
            int64_t q8;
            std::memcpy(&q8, &x[i].qs[k * 8], 8);
            const __m128i q128 = _mm_cvtsi64_si128(q8);
            __m256i q = _mm256_shuffle_epi8(_mm256_set_m128i(q128, q128), rep);
            q = _mm256_and_si256(_mm256_srlv_epi32(q, shift), m3);                       // 0..3, order (t, b) per lane
            const __m256i yv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) yb->qs), yperm);
            const __m256i qy = d2_::dpbusd_zero(q, yv);    // sum(q * y)
            const __m256i sy = d2_::dpbusd_zero(ones8, yv); // sum(y)
            const int sumi_block = hsum_i32_8(_mm256_sub_epi32(qy, sy));
            { float t = h2f(yb->d) * (float) sumi_block; STRATA_NOFUSE(t); sumi += t; }
        }
        { float t = d0 * sumi; STRATA_NOFUSE(t); sumf += t; }
    }
    *s = sumf;
}

void dot_iq3_xxs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        const uint8_t* aq = yb + 4;
        const uint8_t* xb = w0 + (size_t)i * 98;
        for (int r = 0; r < 4; ++r) {
            if (nb > 2) d2_::prefetch2(xb + 2 * 98);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da * 0.25f, d2_::iq3_xxs_lanes(xb, aq, use_gather));
            xb += row_bytes;
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half, qs[64], qh[8], signs[32], scales[4]
// ============================================================================================================================================
void dot_iq3_s_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc = _mm256_setzero_ps();
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gather(xb, yb + 4, mask1, mask2, idx_shift, idx_mask));
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gpr64(xb, yb + 4, mask1, mask2));
        }
    }
    *s = d2_::tree8(acc);
}

void dot_iq3_s_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gather(xb, aq, mask1, mask2, idx_shift, idx_mask));
                xb += row_bytes;
            }
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gpr64(xb, aq, mask1, mask2));
                xb += row_bytes;
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq3_s_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    if (d2_::iq3_use_gather()) {
        d2_::iq3_s_mt_rows_impl<true>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    } else {
        d2_::iq3_s_mt_rows_impl<false>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    }
}


// ============================================================================================================================================
// IQ1_S x Q8_K : 50-byte blocks: d half (0), qs[32] (2), qh[8] u16 (34)
// Vectorized 11-bit index decode (no BMI2 PDEP), double-buffered and 2-block unrolled to eliminate branch & dynamic stack indexing,
// fused vmovsd+vmovhpd direct XMM grid loads, XMM-resident int32->float bsums reduction, and exact int16 accumulation across all 8 chunks
// (max |sum16| = 8 * 2 * 15 * 128 = 30720 < 32767).  Bit-identical (0-ULP) to avx2::dot_iq1_s_q8_K for all inputs.
// ============================================================================================================================================
namespace d2_ {

inline __m256i iq_load4_64(const uint64_t* tab, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    const __m128d lo = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*)(tab + i0))), (const double*)(tab + i1));
    const __m128d hi = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*)(tab + i2))), (const double*)(tab + i3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(lo)), _mm_castpd_si128(hi), 1);
}

inline __m256i iq1_s_load4(const uint64_t* tab, const uint16_t* p) {
    uint64_t w4;
    std::memcpy(&w4, p, 8);
    return iq_load4_64(tab, (uint32_t)(w4 & 0xffffu), (uint32_t)((w4 >> 16) & 0xffffu),
                       (uint32_t)((w4 >> 32) & 0xffffu), (uint32_t)(w4 >> 48));
}

// Keep horizontal int32 -> float inside XMM (avoids FP->INT->FP cross-domain round-trip).
inline float hsum_i32_4_f(const __m128i a) {
    const __m128i sum64 = _mm_add_epi32(_mm_unpackhi_epi64(a, a), a);
    const __m128i sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(_mm_cvtepi32_ps(sum32));
}

inline float hsum_i32_8_f(const __m256i a) {
    return hsum_i32_4_f(_mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
}

inline __m128i iq1_s_decode_ix(const block_iq1_s& b, uint16_t* dst,
                               __m256i ca, __m256i cb, __m256i mul, __m256i m0e) {
    const __m128i qh128 = _mm_loadu_si128((const __m128i*)b.qh);
    const __m256i h = _mm256_broadcastsi128_si256(qh128);
    const __m256i ja = _mm256_or_si256(
        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)b.qs)),
        _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, ca), mul), m0e), 1));
    const __m256i jb = _mm256_or_si256(
        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 16))),
        _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, cb), mul), m0e), 1));
    _mm256_store_si256((__m256i*)dst, ja);
    _mm256_store_si256((__m256i*)(dst + 16), jb);
    return qh128;
}

// Precompute 8 x int16 bsums pair sums per block for 1 token; returns true iff every bsum is in [-16384, +16383] (zero int16 wrap).
inline bool iq1_s_prep_bp1(int nb, const block_q8_K* y, int16_t* bp) {
    const __m256i bias = _mm256_set1_epi16(16384);
    const __m256i signb = _mm256_set1_epi16((short)0x8000);
    __m256i bad = _mm256_setzero_si256();
    for (int i = 0; i < nb; ++i) {
        const __m256i bs = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        bad = _mm256_or_si256(bad, _mm256_add_epi16(bs, bias));
        const __m128i p = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
        _mm_store_si128((__m128i*)(bp + 8 * i), p);
    }
    return _mm256_testz_si256(bad, signb) != 0;
}

// Precompute interleaved pair sums for 2 tokens per vector: lane0 = token a, lane1 = token b.
inline bool iq1_s_prep_bp_pair(int nb, const block_q8_K* ya, const block_q8_K* yb, int16_t* bp) {
    const __m256i bias = _mm256_set1_epi16(16384);
    const __m256i signb = _mm256_set1_epi16((short)0x8000);
    __m256i bad = _mm256_setzero_si256();
    for (int i = 0; i < nb; ++i) {
        const __m256i ba = _mm256_loadu_si256((const __m256i*)ya[i].bsums);
        const __m256i bb = _mm256_loadu_si256((const __m256i*)yb[i].bsums);
        bad = _mm256_or_si256(bad, _mm256_add_epi16(ba, bias));
        bad = _mm256_or_si256(bad, _mm256_add_epi16(bb, bias));
        const __m128i pa = _mm_hadd_epi16(_mm256_castsi256_si128(ba), _mm256_extracti128_si256(ba, 1));
        const __m128i pb = _mm_hadd_epi16(_mm256_castsi256_si128(bb), _mm256_extracti128_si256(bb, 1));
        _mm256_store_si256((__m256i*)(bp + 16 * i), MM256_SET_M128I(pb, pa));
    }
    return _mm256_testz_si256(bad, signb) != 0;
}

template <bool UseBp>
inline void iq1_s_block_one(const block_iq1_s& xb, const block_q8_K& yb, const int16_t* bp_i,
                            const uint16_t* ix, __m128i qh_cur,
                            __m128i k14_128, __m128i k1_128, __m256i ones16,
                            __m256& accum, float& accum1) {
    const __m128i ls128 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh_cur, 11), k14_128), k1_128);
    const __m128i sl128 = _mm_sign_epi16(ls128, _mm_or_si128(qh_cur, k1_128));
    float sumi1f;
    if constexpr (UseBp) {
        sumi1f = hsum_i32_4_f(_mm_madd_epi16(sl128, _mm_load_si128((const __m128i*)bp_i)));
    } else {
        const __m256i sl256 = MM256_SET_M128I(_mm_unpackhi_epi16(sl128, sl128), _mm_unpacklo_epi16(sl128, sl128));
        sumi1f = hsum_i32_8_f(_mm256_madd_epi16(sl256, _mm256_loadu_si256((const __m256i*)yb.bsums)));
    }
    const __m128i ls_dup = _mm_or_si128(ls128, _mm_slli_epi16(ls128, 8));
    const __m256i L0 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16(ls_dup, ls_dup));
    const __m256i L1 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi16(ls_dup, ls_dup));
    const int8_t* q8 = yb.qs;
    __m256i sum16 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int ib = 0; ib < 8; ib += 2) {
        const uint16_t* p = ix + 4 * ib;
        const __m256i g1 = iq1_s_load4(iq1s_grid, p);
        const __m256i g2 = iq1_s_load4(iq1s_grid, p + 4);
        const __m256i Lh = ib < 4 ? L0 : L1;
        const __m256i c1 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xAA) : _mm256_shuffle_epi32(Lh, 0x00);
        const __m256i c2 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xFF) : _mm256_shuffle_epi32(Lh, 0x55);
        const __m256i d1 = _mm256_maddubs_epi16(c1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(q8 + 32 * ib)), g1));
        const __m256i d2 = _mm256_maddubs_epi16(c2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(q8 + 32 * ib + 32)), g2));
        sum16 = _mm256_add_epi16(sum16, _mm256_add_epi16(d1, d2));
    }
    const __m256i sumi = _mm256_madd_epi16(sum16, ones16);
    const float d = yb.d * h2f(xb.d);
    accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
    // Plain C arithmetic on purpose so contraction matches avx2::dot_iq1_s_q8_K under both GCC/Clang and MSVC.
    accum1 += d * sumi1f;
}

template <bool UseBp>
inline float iq1_s_row_one(int nb, const block_iq1_s* STRATA_RESTRICT x, const block_q8_K* STRATA_RESTRICT y,
                           const int16_t* STRATA_RESTRICT bp,
                           __m256i ca, __m256i cb, __m256i mul, __m256i m0e,
                           __m128i k14_128, __m128i k1_128, __m256i ones16) {
    if (nb <= 0) return 0.0f;
    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0.0f;
    alignas(32) uint16_t ix0[32];
    alignas(32) uint16_t ix1[32];
    __m128i qh0 = iq1_s_decode_ix(x[0], ix0, ca, cb, mul, m0e);
    int i = 0;
    for (; i + 2 < nb; i += 2) {
        _mm_prefetch((const char*)(x + i + 8), _MM_HINT_T0);
        const __m128i qh1 = iq1_s_decode_ix(x[i + 1], ix1, ca, cb, mul, m0e);
        iq1_s_block_one<UseBp>(x[i + 0], y[i + 0], UseBp ? (bp + 8 * (i + 0)) : nullptr, ix0, qh0, k14_128, k1_128, ones16, accum, accum1);
        qh0 = iq1_s_decode_ix(x[i + 2], ix0, ca, cb, mul, m0e);
        iq1_s_block_one<UseBp>(x[i + 1], y[i + 1], UseBp ? (bp + 8 * (i + 1)) : nullptr, ix1, qh1, k14_128, k1_128, ones16, accum, accum1);
    }
    if (i + 1 < nb) {
        const __m128i qh1 = iq1_s_decode_ix(x[i + 1], ix1, ca, cb, mul, m0e);
        iq1_s_block_one<UseBp>(x[i + 0], y[i + 0], UseBp ? (bp + 8 * (i + 0)) : nullptr, ix0, qh0, k14_128, k1_128, ones16, accum, accum1);
        iq1_s_block_one<UseBp>(x[i + 1], y[i + 1], UseBp ? (bp + 8 * (i + 1)) : nullptr, ix1, qh1, k14_128, k1_128, ones16, accum, accum1);
    } else {
        iq1_s_block_one<UseBp>(x[i], y[i], UseBp ? (bp + 8 * i) : nullptr, ix0, qh0, k14_128, k1_128, ones16, accum, accum1);
    }
    return hsum_float_8(accum) + IQ1S_DELTA * accum1;
}

// Multi-token IQ1_S row-range kernel for T tokens (T in 1..4), decoding weights once per tile.
template <int T, bool UseBp>
void iq1_s_rows_mt_T(int nb, const uint8_t* w0, size_t row_bytes,
                     const block_q8_K* const* acts, const int16_t* bp01, const int16_t* bp23,
                     float* const* out, int r0, int r1, float scale) {
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                                        4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00);
    const __m128i k14_128 = _mm_set1_epi16(14);
    const __m128i k1_128 = _mm_set1_epi16(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    alignas(32) uint16_t ix2[2][32];

    for (int r = r0; r < r1; ++r) {
        if (nb <= 0) {
            for (int t = 0; t < T; ++t) out[t][r] = 0.0f * scale;
            continue;
        }
        const block_iq1_s* x = (const block_iq1_s*)(w0 + (size_t)r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
        __m256 accf[T];
        float acc1[T];
        for (int t = 0; t < T; ++t) {
            accf[t] = _mm256_setzero_ps();
            acc1[t] = 0.0f;
        }
        __m128i qh_cur = iq1_s_decode_ix(x[0], ix2[0], ca, cb, mul, m0e);
        for (int i = 0; i < nb; ++i) {
            const __m128i qh_next = (i + 1 < nb) ? iq1_s_decode_ix(x[i + 1], ix2[(i + 1) & 1], ca, cb, mul, m0e) : qh_cur;
            _mm_prefetch((const char*)(x + i + 8), _MM_HINT_T0);
            const __m128i ls128 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh_cur, 11), k14_128), k1_128);
            const __m128i sl128 = _mm_sign_epi16(ls128, _mm_or_si128(qh_cur, k1_128));

            float s1f[T];
            if constexpr (UseBp && T == 4) {
                const __m256i sl_dup = _mm256_broadcastsi128_si256(sl128);
                const __m256i m01 = _mm256_madd_epi16(sl_dup, _mm256_load_si256((const __m256i*)(bp01 + 16 * i)));
                const __m256i m23 = _mm256_madd_epi16(sl_dup, _mm256_load_si256((const __m256i*)(bp23 + 16 * i)));
                const __m256i p0 = _mm256_add_epi32(_mm256_unpacklo_epi32(m01, m23), _mm256_unpackhi_epi32(m01, m23));
                const __m256i p1 = _mm256_add_epi32(p0, _mm256_shuffle_epi32(p0, 0x4E));
                // Pack [s0, s1, s2, s3] in XMM and convert once via vcvtdq2ps
                const __m128i lo = _mm256_castsi256_si128(p1);     // [s0, s2, ...]
                const __m128i hi = _mm256_extracti128_si256(p1, 1); // [s1, s3, ...]
                const __m128 sf = _mm_cvtepi32_ps(_mm_unpacklo_epi32(lo, hi)); // [s0, s1, s2, s3]
                _mm_storeu_ps(s1f, sf);
            } else if constexpr (UseBp && T == 3) {
                const __m256i sl_dup = _mm256_broadcastsi128_si256(sl128);
                const __m256i m01 = _mm256_madd_epi16(sl_dup, _mm256_load_si256((const __m256i*)(bp01 + 16 * i)));
                const __m128i m2 = _mm_madd_epi16(sl128, _mm_load_si128((const __m128i*)(bp23 + 8 * i)));
                s1f[0] = hsum_i32_4_f(_mm256_castsi256_si128(m01));
                s1f[1] = hsum_i32_4_f(_mm256_extracti128_si256(m01, 1));
                s1f[2] = hsum_i32_4_f(m2);
            } else if constexpr (UseBp && T == 2) {
                const __m256i sl_dup = _mm256_broadcastsi128_si256(sl128);
                const __m256i m01 = _mm256_madd_epi16(sl_dup, _mm256_load_si256((const __m256i*)(bp01 + 16 * i)));
                s1f[0] = hsum_i32_4_f(_mm256_castsi256_si128(m01));
                s1f[1] = hsum_i32_4_f(_mm256_extracti128_si256(m01, 1));
            } else if constexpr (UseBp && T == 1) {
                s1f[0] = hsum_i32_4_f(_mm_madd_epi16(sl128, _mm_load_si128((const __m128i*)(bp01 + 8 * i))));
            } else {
                const __m256i sl256 = MM256_SET_M128I(_mm_unpackhi_epi16(sl128, sl128), _mm_unpacklo_epi16(sl128, sl128));
                for (int t = 0; t < T; ++t) {
                    s1f[t] = hsum_i32_8_f(_mm256_madd_epi16(sl256, _mm256_loadu_si256((const __m256i*)acts[t][i].bsums)));
                }
            }

            const __m128i ls_dup = _mm_or_si128(ls128, _mm_slli_epi16(ls128, 8));
            const __m256i L0 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16(ls_dup, ls_dup));
            const __m256i L1 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi16(ls_dup, ls_dup));
            const uint16_t* ix = ix2[i & 1];
            __m256i sum16[T];
            for (int t = 0; t < T; ++t) sum16[t] = _mm256_setzero_si256();
            D2_UNROLL8
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i g = iq1_s_load4(iq1s_grid, ix + 4 * ib);
                const __m256i Lh = ib < 4 ? L0 : L1;
                const __m256i c = (ib & 2) ? ((ib & 1) ? _mm256_shuffle_epi32(Lh, 0xFF) : _mm256_shuffle_epi32(Lh, 0xAA))
                                           : ((ib & 1) ? _mm256_shuffle_epi32(Lh, 0x55) : _mm256_shuffle_epi32(Lh, 0x00));
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * ib));
                    sum16[t] = _mm256_add_epi16(sum16[t], _mm256_maddubs_epi16(c, _mm256_sign_epi8(q8, g)));
                }
            }
            const float dx = h2f(x[i].d);
            for (int t = 0; t < T; ++t) {
                const __m256i sumi = _mm256_madd_epi16(sum16[t], ones16);
                const float d = acts[t][i].d * dx;
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf[t]);
                acc1[t] += d * s1f[t];
            }
            qh_cur = qh_next;
        }
        for (int t = 0; t < T; ++t) {
            const float v = hsum_float_8(accf[t]) + IQ1S_DELTA * acc1[t];
            out[t][r] = v * scale;
        }
    }
}

// ============================================================================================================================================
// Shared register-only parity sign tables for IQ2_XXS & IQ2_XS (eliminates all 32 per-block sign table loads and half the lane crossings).
// Each chunk c in 0..7 has sign byte position pos(c) = ((c & 2) << 1) | ((c & 4) >> 1) | (c & 1) in grouped register T.
// ============================================================================================================================================
alignas(32) static const uint8_t k_iq2_sign_shuf[8][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,   0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1}, // c=0 (pos 0)
    { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,   2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3}, // c=1 (pos 1)
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,   8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9}, // c=2 (pos 4)
    {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,  10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11}, // c=3 (pos 5)
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,   4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5}, // c=4 (pos 2)
    { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,   6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7}, // c=5 (pos 3)
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,  12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13}, // c=6 (pos 6)
    {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,  14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15}, // c=7 (pos 7)
};

alignas(32) static const uint8_t k_iq2xs_sc_shuf[8][32] = {
    { 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1,   0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1},
    { 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3,   2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3},
    { 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5,   4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5},
    { 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7,   6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7},
    { 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9,   8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9},
    {10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,  10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11},
    {12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,  12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13},
    {14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,  14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15},
};

// ============================================================================================================================================
// IQ2_XXS x Q8_K : 66-byte blocks: d half (0), qs[32] u16 (2) = 8 chunks of [idx0..3 (u8x4), signs(4x7b)|scale(4b) (u32)]
// Register-only parity sign expansion (no sign table loads), single-cycle vpshufd scale broadcast, direct XMM vmovsd+vmovhpd grid loads.
// Bit-identical (0-ULP) to avx2::dot_iq2_xxs_q8_K for all inputs including -128 activation wrap.
// ============================================================================================================================================
template <int T>
void iq2_xxs_rows_mt_T(int nb, const uint8_t* w0, size_t row_bytes, const block_q8_K* const* acts,
                       float* const* out, int r0, int r1, float scale) {
    const __m256i m_lo14 = _mm256_set1_epi32(0x00003FFF);
    const __m256i m_hi14 = _mm256_set1_epi32(0x0FFFC000);
    const __m256i m_lo7  = _mm256_set1_epi32(0x007F007F);
    const __m256i m_hi7  = _mm256_set1_epi32(0x3F803F80);
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i k_par  = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i tsh    = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m256i one32  = _mm256_set1_epi32(1);

    for (int r = r0; r < r1; ++r) {
        if (nb <= 0) {
            for (int t = 0; t < T; ++t) out[t][r] = 0.0f * scale;
            continue;
        }
        const block_iq2_xxs* x = (const block_iq2_xxs*)(w0 + (size_t)r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
        __m256 accf[T];
        for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            _mm_prefetch((const char*)(x + i + 6), _MM_HINT_T0);
            const uint8_t* qs = (const uint8_t*)x[i].qs;
            const __m256i A = _mm256_loadu_si256((const __m256i*)qs);
            const __m256i B = _mm256_loadu_si256((const __m256i*)(qs + 32));
            const __m256i W = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(A), _mm256_castsi256_ps(B), 0xDD));
            const __m256i v = _mm256_or_si256(_mm256_and_si256(W, m_lo14), _mm256_slli_epi32(_mm256_and_si256(W, m_hi14), 2));
            const __m256i f = _mm256_or_si256(_mm256_and_si256(v, m_lo7),  _mm256_slli_epi32(_mm256_and_si256(v, m_hi7),  1));
            const __m256i s8 = _mm256_or_si256(f, _mm256_shuffle_epi8(k_par, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
            const __m256i T_sg = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s8, tsh), 0xD8);

            __m256i sc32 = _mm256_or_si256(_mm256_srli_epi32(W, 27), one32);
            sc32 = _mm256_or_si256(sc32, _mm256_slli_epi32(sc32, 16));
            const __m256i S0 = _mm256_permute2x128_si256(sc32, sc32, 0x00);
            const __m256i S1 = _mm256_permute2x128_si256(sc32, sc32, 0x11);

            __m256i sum0[T];
            __m256i sum1[T];
            for (int t = 0; t < T; ++t) {
                sum0[t] = _mm256_setzero_si256();
                sum1[t] = _mm256_setzero_si256();
            }
            D2_UNROLL8
            for (int c = 0; c < 8; ++c) {
                const uint8_t* ip = qs + 8 * c;
                const __m256i g = iq_load4_64(iq2xxs_grid, ip[0], ip[1], ip[2], ip[3]);
                const __m256i S = _mm256_shuffle_epi8(T_sg, _mm256_load_si256((const __m256i*)k_iq2_sign_shuf[c]));
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f);
                const __m256i Sh = (c & 2) ? S1 : S0;
                const __m256i sc = (c & 4) ? ((c & 1) ? _mm256_shuffle_epi32(Sh, 0xFF) : _mm256_shuffle_epi32(Sh, 0xAA))
                                           : ((c & 1) ? _mm256_shuffle_epi32(Sh, 0x55) : _mm256_shuffle_epi32(Sh, 0x00));
                for (int t = 0; t < T; ++t) {
                    const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * c)), sg);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8s), sc);
                    if (c & 1) sum1[t] = _mm256_add_epi32(sum1[t], p);
                    else sum0[t] = _mm256_add_epi32(sum0[t], p);
                }
            }
            const float dx = h2f(x[i].d);
            for (int t = 0; t < T; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * acts[t][i].d),
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(sum0[t], sum1[t])), accf[t]);
            }
        }
        for (int t = 0; t < T; ++t) out[t][r] = (0.125f * hsum_float_8(accf[t])) * scale;
    }
}

// ============================================================================================================================================
// IQ2_XS x Q8_K : 74-byte blocks: d half (0), qs[32] u16 (2), scales[8] (66)
// Register-only parity sign expansion (zero sign-table loads), single-vpshufb scale broadcast, fused vmovsd+vmovhpd grid loads.
// Bit-identical (0-ULP) to avx2::dot_iq2_xs_q8_K for all inputs including -128 activation wrap.
// ============================================================================================================================================
template <int T>
void iq2_xs_rows_mt_T(int nb, const uint8_t* w0, size_t row_bytes, const block_q8_K* const* acts,
                      float* const* out, int r0, int r1, float scale) {
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i k_par  = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i tsh    = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m128i k0f_128 = _mm_set1_epi8(0x0F);
    const __m128i one8_128 = _mm_set1_epi8(1);

    for (int r = r0; r < r1; ++r) {
        if (nb <= 0) {
            for (int t = 0; t < T; ++t) out[t][r] = 0.0f * scale;
            continue;
        }
        const block_iq2_xs* x = (const block_iq2_xs*)(w0 + (size_t)r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
        __m256 accf[T];
        for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            _mm_prefetch((const char*)(x + i + 6), _MM_HINT_T0);
            const __m256i Q0 = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i Q1 = _mm256_loadu_si256((const __m256i*)(x[i].qs + 16));
            const __m256i f = _mm256_packus_epi16(_mm256_srli_epi16(Q0, 9), _mm256_srli_epi16(Q1, 9));
            const __m256i s8 = _mm256_or_si256(f, _mm256_shuffle_epi8(k_par, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
            const __m256i T_sg = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s8, tsh), 0xD8);

            const __m128i sc8 = _mm_loadl_epi64((const __m128i*)x[i].scales);
            const __m128i lo = _mm_and_si128(sc8, k0f_128);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(sc8, 4), k0f_128);
            __m128i lh = _mm_unpacklo_epi64(lo, hi);
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8_128);
            const __m256i Z = _mm256_cvtepu8_epi16(lh);

            __m256i sum0[T];
            __m256i sum1[T];
            for (int t = 0; t < T; ++t) {
                sum0[t] = _mm256_setzero_si256();
                sum1[t] = _mm256_setzero_si256();
            }
            D2_UNROLL8
            for (int c = 0; c < 8; ++c) {
                uint64_t w4;
                std::memcpy(&w4, x[i].qs + 4 * c, 8);
                const __m256i g = iq_load4_64(iq2xs_grid,
                    (uint32_t)(w4 & 511u), (uint32_t)((w4 >> 16) & 511u),
                    (uint32_t)((w4 >> 32) & 511u), (uint32_t)((w4 >> 48) & 511u));
                const __m256i S = _mm256_shuffle_epi8(T_sg, _mm256_load_si256((const __m256i*)k_iq2_sign_shuf[c]));
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f);
                const __m256i sc = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i*)k_iq2xs_sc_shuf[c]));
                for (int t = 0; t < T; ++t) {
                    const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * c)), sg);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8s), sc);
                    if (c & 1) sum1[t] = _mm256_add_epi32(sum1[t], p);
                    else sum0[t] = _mm256_add_epi32(sum0[t], p);
                }
            }
            const float dx = h2f(x[i].d);
            for (int t = 0; t < T; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * acts[t][i].d),
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(sum0[t], sum1[t])), accf[t]);
            }
        }
        for (int t = 0; t < T; ++t) out[t][r] = (0.125f * hsum_float_8(accf[t])) * scale;
    }
}

}  // namespace d2_

void dot_iq1_s_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                                        4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00);
    const __m128i k14_128 = _mm_set1_epi16(14);
    const __m128i k1_128 = _mm_set1_epi16(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    *s = d2_::iq1_s_row_one<false>(nb, (const block_iq1_s*)vx, (const block_q8_K*)vy, nullptr,
                                   ca, cb, mul, m0e, k14_128, k1_128, ones16);
}

void dot_iq1_s_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_K == 0);
    const uint8_t* w0 = (const uint8_t*)w_base;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const int nb = n / QK_K;
    if (nb <= 0) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    alignas(32) int16_t bp[64 * 8];
    const bool use_bp = (nb <= 64) && d2_::iq1_s_prep_bp1(nb, y, bp);
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                                        4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00);
    const __m128i k14_128 = _mm_set1_epi16(14);
    const __m128i k1_128 = _mm_set1_epi16(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (use_bp) {
        for (int r = 0; r < 4; ++r) {
            if (r < 3) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
            out[r] = d2_::iq1_s_row_one<true>(nb, (const block_iq1_s*)(w0 + (size_t)r * row_bytes), y, bp,
                                              ca, cb, mul, m0e, k14_128, k1_128, ones16);
        }
    } else {
        for (int r = 0; r < 4; ++r) {
            if (r < 3) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
            out[r] = d2_::iq1_s_row_one<false>(nb, (const block_iq1_s*)(w0 + (size_t)r * row_bytes), y, nullptr,
                                               ca, cb, mul, m0e, k14_128, k1_128, ones16);
        }
    }
}

void dot_iq1_s_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    assert(n % QK_K == 0);
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    const uint8_t* w0 = (const uint8_t*)w_base;
    alignas(32) int16_t bp01[64 * 16];
    alignas(32) int16_t bp23[64 * 16];
    constexpr int kRowTile = 128;
    for (int rb0 = r0; rb0 < r1; rb0 += kRowTile) {
        const int rb1 = (rb0 + kRowTile < r1) ? (rb0 + kRowTile) : r1;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const block_q8_K* ap[4] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1],
                                       (const block_q8_K*)acts[t + 2], (const block_q8_K*)acts[t + 3]};
            float* const* op = out + t;
            const bool use_bp = (nb > 0 && nb <= 64)
                                && d2_::iq1_s_prep_bp_pair(nb, ap[0], ap[1], bp01)
                                && d2_::iq1_s_prep_bp_pair(nb, ap[2], ap[3], bp23);
            if (use_bp) {
                d2_::iq1_s_rows_mt_T<4, true>(nb, w0, row_bytes, ap, bp01, bp23, op, rb0, rb1, scale);
            } else {
                d2_::iq1_s_rows_mt_T<4, false>(nb, w0, row_bytes, ap, nullptr, nullptr, op, rb0, rb1, scale);
            }
        }
        const int rem = nt - t;
        if (rem == 3) {
            const block_q8_K* ap[3] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1], (const block_q8_K*)acts[t + 2]};
            float* const* op = out + t;
            const bool use_bp = (nb > 0 && nb <= 64)
                                && d2_::iq1_s_prep_bp_pair(nb, ap[0], ap[1], bp01)
                                && d2_::iq1_s_prep_bp1(nb, ap[2], bp23);
            if (use_bp) {
                d2_::iq1_s_rows_mt_T<3, true>(nb, w0, row_bytes, ap, bp01, bp23, op, rb0, rb1, scale);
            } else {
                d2_::iq1_s_rows_mt_T<3, false>(nb, w0, row_bytes, ap, nullptr, nullptr, op, rb0, rb1, scale);
            }
        } else if (rem == 2) {
            const block_q8_K* ap[2] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1]};
            float* const* op = out + t;
            const bool use_bp = (nb > 0 && nb <= 64) && d2_::iq1_s_prep_bp_pair(nb, ap[0], ap[1], bp01);
            if (use_bp) {
                d2_::iq1_s_rows_mt_T<2, true>(nb, w0, row_bytes, ap, bp01, nullptr, op, rb0, rb1, scale);
            } else {
                d2_::iq1_s_rows_mt_T<2, false>(nb, w0, row_bytes, ap, nullptr, nullptr, op, rb0, rb1, scale);
            }
        } else if (rem == 1) {
            const block_q8_K* ap[1] = {(const block_q8_K*)acts[t]};
            float* const* op = out + t;
            const bool use_bp = (nb > 0 && nb <= 64) && d2_::iq1_s_prep_bp1(nb, ap[0], bp01);
            if (use_bp) {
                d2_::iq1_s_rows_mt_T<1, true>(nb, w0, row_bytes, ap, bp01, nullptr, op, rb0, rb1, scale);
            } else {
                d2_::iq1_s_rows_mt_T<1, false>(nb, w0, row_bytes, ap, nullptr, nullptr, op, rb0, rb1, scale);
            }
        }
    }
}

void dot_iq2_xxs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_q8_K* ap[1] = {(const block_q8_K*)vy};
    float* op[1] = {s};
    d2_::iq2_xxs_rows_mt_T<1>(n / QK_K, (const uint8_t*)vx, 0, ap, op, 0, 1, 1.0f);
}

void dot_iq2_xxs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_K == 0);
    const block_q8_K* ap[1] = {(const block_q8_K*)a};
    float* op[1] = {out};
    d2_::iq2_xxs_rows_mt_T<1>(n / QK_K, (const uint8_t*)w_base, row_bytes, ap, op, 0, 4, 1.0f);
}

void dot_iq2_xxs_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                              float* const* out, int r0, int r1, float scale) {
    assert(n % QK_K == 0);
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    const uint8_t* w0 = (const uint8_t*)w_base;
    constexpr int kRowTile = 128;
    for (int rb0 = r0; rb0 < r1; rb0 += kRowTile) {
        const int rb1 = (rb0 + kRowTile < r1) ? (rb0 + kRowTile) : r1;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const block_q8_K* ap[4] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1],
                                       (const block_q8_K*)acts[t + 2], (const block_q8_K*)acts[t + 3]};
            d2_::iq2_xxs_rows_mt_T<4>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        }
        const int rem = nt - t;
        if (rem == 3) {
            const block_q8_K* ap[3] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1], (const block_q8_K*)acts[t + 2]};
            d2_::iq2_xxs_rows_mt_T<3>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        } else if (rem == 2) {
            const block_q8_K* ap[2] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1]};
            d2_::iq2_xxs_rows_mt_T<2>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        } else if (rem == 1) {
            const block_q8_K* ap[1] = {(const block_q8_K*)acts[t]};
            d2_::iq2_xxs_rows_mt_T<1>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        }
    }
}

void dot_iq2_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_q8_K* ap[1] = {(const block_q8_K*)vy};
    float* op[1] = {s};
    d2_::iq2_xs_rows_mt_T<1>(n / QK_K, (const uint8_t*)vx, 0, ap, op, 0, 1, 1.0f);
}

void dot_iq2_xs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_K == 0);
    const block_q8_K* ap[1] = {(const block_q8_K*)a};
    float* op[1] = {out};
    d2_::iq2_xs_rows_mt_T<1>(n / QK_K, (const uint8_t*)w_base, row_bytes, ap, op, 0, 4, 1.0f);
}

void dot_iq2_xs_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                             float* const* out, int r0, int r1, float scale) {
    assert(n % QK_K == 0);
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    const uint8_t* w0 = (const uint8_t*)w_base;
    constexpr int kRowTile = 128;
    for (int rb0 = r0; rb0 < r1; rb0 += kRowTile) {
        const int rb1 = (rb0 + kRowTile < r1) ? (rb0 + kRowTile) : r1;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const block_q8_K* ap[4] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1],
                                       (const block_q8_K*)acts[t + 2], (const block_q8_K*)acts[t + 3]};
            d2_::iq2_xs_rows_mt_T<4>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        }
        const int rem = nt - t;
        if (rem == 3) {
            const block_q8_K* ap[3] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1], (const block_q8_K*)acts[t + 2]};
            d2_::iq2_xs_rows_mt_T<3>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        } else if (rem == 2) {
            const block_q8_K* ap[2] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1]};
            d2_::iq2_xs_rows_mt_T<2>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        } else if (rem == 1) {
            const block_q8_K* ap[1] = {(const block_q8_K*)acts[t]};
            d2_::iq2_xs_rows_mt_T<1>(nb, w0, row_bytes, ap, out + t, rb0, rb1, scale);
        }
    }
}


// ============================================================================================================================================
// MXFP4 x Q8_0 : 17-byte blocks: e (E8M0 exponent), qs[16] (32 E2M1 nibbles -> kvalues_fp4)
// Uses 256-bit nibble shuffle + single vpabsb shared across tokens, 256-entry E8M0 scale LUT (zero branch / zero Int->FP crossing),
// preconverted fp16 activation scales per row tile in multi-token mode, and exact two-accumulator (even/odd block) summation plus scalar
// odd-nb tail.  Bit-identical (0-ULP) to avx2::dot_mxfp4_q8_0 for all inputs including -128 activation wrap and odd nb.
// ============================================================================================================================================
namespace d2_ {

struct Mxfp4E8m0Lut {
    float v[256];
    Mxfp4E8m0Lut() {
        for (int i = 0; i < 256; ++i) v[i] = e8m0_to_fp32_half((uint8_t)i);
    }
};
inline const Mxfp4E8m0Lut k_mxfp4_e8m0_half;

inline void mxfp4_unpack(const uint8_t* qs, __m256i vals256, __m256i m4b256, __m256i& q4b, __m256i& ax) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    const __m256i nibs = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b256);
    q4b = _mm256_shuffle_epi8(vals256, nibs);
    ax = _mm256_abs_epi8(q4b);
}

inline float mxfp4_tail_block(const block_mxfp4& xb, const block_q8_0& yb) {
    const float d = h2f(yb.d) * k_mxfp4_e8m0_half.v[xb.e];
    int sumi1 = 0;
    int sumi2 = 0;
    for (int j = 0; j < QK_MXFP4 / 2; ++j) {
        sumi1 += yb.qs[j] * kvalues_fp4[xb.qs[j] & 0xf];
        sumi2 += yb.qs[j + QK_MXFP4 / 2] * kvalues_fp4[xb.qs[j] >> 4];
    }
    float t = d * (float)(sumi1 + sumi2);
    STRATA_NOFUSE(t);
    return t;
}

inline void mxfp4_prep_dy4(int nb, const block_q8_0* const* acts, int T, float* dy_buf) {
    for (int ib = 0; ib < nb; ++ib) {
        alignas(16) uint16_t h4[4] = {
            acts[0][ib].d,
            T > 1 ? acts[1][ib].d : (uint16_t)0,
            T > 2 ? acts[2][ib].d : (uint16_t)0,
            T > 3 ? acts[3][ib].d : (uint16_t)0,
        };
        _mm_store_ps(dy_buf + 4 * ib, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)h4)));
    }
}

template <int T, bool UseDy>
void mxfp4_rows_mt_T(int nb, const uint8_t* w0, size_t row_bytes, const block_q8_0* const* acts,
                     const float* dy_buf, float* const* out, int r0, int r1, float scale) {
    const __m256i vals256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    const block_q8_0* a0 = acts[0];
    const block_q8_0* a1 = (T > 1) ? acts[1] : acts[0];
    const block_q8_0* a2 = (T > 2) ? acts[2] : acts[0];
    const block_q8_0* a3 = (T > 3) ? acts[3] : acts[0];

    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* x = (const block_mxfp4*)(w0 + (size_t)r * row_bytes);
        __m256 acc1[T];
        __m256 acc2[T];
        for (int t = 0; t < T; ++t) {
            acc1[t] = _mm256_setzero_ps();
            acc2[t] = _mm256_setzero_ps();
        }
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            // Even block -> acc1
            {
                __m256i q4b, ax;
                mxfp4_unpack(x[ib + 0].qs, vals256, m4b256, q4b, ax);
                const float ex = k_mxfp4_e8m0_half.v[x[ib + 0].e];
                if constexpr (UseDy) {
                    const __m128 d4 = _mm_mul_ps(_mm_load_ps(dy_buf + 4 * (ib + 0)), _mm_set1_ps(ex));
                    const __m256 d4v = _mm256_insertf128_ps(_mm256_castps128_ps256(d4), d4, 1);
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a0[ib + 0].qs), q4b)), mone);
                    if constexpr (T == 1) {
                        acc1[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc1[0]);
                    } else if constexpr (T == 2) {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 0].qs), q4b)), mone);
                        acc1[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc1[0]);
                        acc1[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc1[1]);
                    } else if constexpr (T == 3) {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 0].qs), q4b)), mone);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a2[ib + 0].qs), q4b)), mone);
                        acc1[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc1[0]);
                        acc1[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc1[1]);
                        acc1[2] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xAA), _mm256_cvtepi32_ps(p2), acc1[2]);
                    } else {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 0].qs), q4b)), mone);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a2[ib + 0].qs), q4b)), mone);
                        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a3[ib + 0].qs), q4b)), mone);
                        acc1[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc1[0]);
                        acc1[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc1[1]);
                        acc1[2] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xAA), _mm256_cvtepi32_ps(p2), acc1[2]);
                        acc1[3] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xFF), _mm256_cvtepi32_ps(p3), acc1[3]);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)acts[t][ib + 0].qs), q4b);
                        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), mone);
                        acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(acts[t][ib + 0].d) * ex), _mm256_cvtepi32_ps(p), acc1[t]);
                    }
                }
            }
            // Odd block -> acc2
            {
                __m256i q4b, ax;
                mxfp4_unpack(x[ib + 1].qs, vals256, m4b256, q4b, ax);
                const float ex = k_mxfp4_e8m0_half.v[x[ib + 1].e];
                if constexpr (UseDy) {
                    const __m128 d4 = _mm_mul_ps(_mm_load_ps(dy_buf + 4 * (ib + 1)), _mm_set1_ps(ex));
                    const __m256 d4v = _mm256_insertf128_ps(_mm256_castps128_ps256(d4), d4, 1);
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a0[ib + 1].qs), q4b)), mone);
                    if constexpr (T == 1) {
                        acc2[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc2[0]);
                    } else if constexpr (T == 2) {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 1].qs), q4b)), mone);
                        acc2[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc2[0]);
                        acc2[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc2[1]);
                    } else if constexpr (T == 3) {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 1].qs), q4b)), mone);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a2[ib + 1].qs), q4b)), mone);
                        acc2[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc2[0]);
                        acc2[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc2[1]);
                        acc2[2] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xAA), _mm256_cvtepi32_ps(p2), acc2[2]);
                    } else {
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a1[ib + 1].qs), q4b)), mone);
                        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a2[ib + 1].qs), q4b)), mone);
                        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a3[ib + 1].qs), q4b)), mone);
                        acc2[0] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x00), _mm256_cvtepi32_ps(p0), acc2[0]);
                        acc2[1] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0x55), _mm256_cvtepi32_ps(p1), acc2[1]);
                        acc2[2] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xAA), _mm256_cvtepi32_ps(p2), acc2[2]);
                        acc2[3] = _mm256_fmadd_ps(_mm256_permute_ps(d4v, 0xFF), _mm256_cvtepi32_ps(p3), acc2[3]);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)acts[t][ib + 1].qs), q4b);
                        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), mone);
                        acc2[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(acts[t][ib + 1].d) * ex), _mm256_cvtepi32_ps(p), acc2[t]);
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            float sumf = hsum_float_8(_mm256_add_ps(acc1[t], acc2[t]));
            if (ib < nb) sumf += mxfp4_tail_block(x[ib], acts[t][ib]);
            out[t][r] = sumf * scale;
        }
    }
}

// ============================================================================================================================================
// IQ1_M x Q8_K : 56-byte blocks: qs[32] (0), qh[16] (32), scales[8] (48)
// Vectorized 11-bit index decode (no BMI2 PDEP), double-buffered, exact int16 grid accumulation (one madd_epi16 per block), and precomputed
// 4-element Q8_K lane sums (Q4) for the delta term (eliminates all 8 delta vpmaddubsw + 8 vpsignb + 16 delta table loads per block when no
// -128 activation byte is present; automatically falls back to exact bytewise delta when -128 is detected or nb > 64).
// Bit-identical (0-ULP) to avx2::dot_iq1_m_q8_K for all inputs including -128 activation wrap.
// ============================================================================================================================================
alignas(16) static const int8_t k_iq1m_delta_pair[4][16] = {
    { 1,  1,  1,  1,  1,  1,  1,  1,   1,  1,  1,  1,  1,  1,  1,  1},
    {-1, -1, -1, -1, -1, -1, -1, -1,   1,  1,  1,  1,  1,  1,  1,  1},
    { 1,  1,  1,  1,  1,  1,  1,  1,  -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1,  -1, -1, -1, -1, -1, -1, -1, -1},
};

// Shuffle masks selecting (s_{2p}, s_{2p+1}) pairs directly from scv for madd_epi16 delta accumulation.
alignas(32) static const uint8_t k_iq1m_sc_shuf2[4][32] = {
    { 0, 1,  8, 9,   0, 1,  8, 9,   0, 1,  8, 9,   0, 1,  8, 9,    0, 1,  8, 9,   0, 1,  8, 9,   0, 1,  8, 9,   0, 1,  8, 9},
    { 2, 3, 10,11,   2, 3, 10,11,   2, 3, 10,11,   2, 3, 10,11,    2, 3, 10,11,   2, 3, 10,11,   2, 3, 10,11,   2, 3, 10,11},
    { 4, 5, 12,13,   4, 5, 12,13,   4, 5, 12,13,   4, 5, 12,13,    4, 5, 12,13,   4, 5, 12,13,   4, 5, 12,13,   4, 5, 12,13},
    { 6, 7, 14,15,   6, 7, 14,15,   6, 7, 14,15,   6, 7, 14,15,    6, 7, 14,15,   6, 7, 14,15,   6, 7, 14,15,   6, 7, 14,15},
};

// Shuffle masks placing delta sign bits into the high byte of each int16 lane (OR with ones16 -> nonzero signed word for vpsignw).
alignas(32) static const int8_t k_iq1m_sg_shuf[2][32] = {
    {-1, 0, -1, 4,  -1, 0, -1, 4,  -1, 1, -1, 5,  -1, 1, -1, 5,
     -1, 2, -1, 6,  -1, 2, -1, 6,  -1, 3, -1, 7,  -1, 3, -1, 7},
    {-1, 8, -1,12,  -1, 8, -1,12,  -1, 9, -1,13,  -1, 9, -1,13,
     -1,10, -1,14,  -1,10, -1,14,  -1,11, -1,15,  -1,11, -1,15},
};

// Precompute interleaved 4-element lane sum pairs (q4(2p, L), q4(2p+1, L)) for direct _mm256_madd_epi16 delta scoring.
// Returns true iff no activation byte equals -128 (so -q8 is exact without int8 negation wrap).
inline bool iq1_m_prep_q4(int nb, const block_q8_K* y, __m256i* q4_dst) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i m128 = _mm256_set1_epi8((char)-128);
    const __m256i inter = _mm256_setr_epi8(0, 1, 8, 9,  2, 3, 10, 11,  4, 5, 12, 13,  6, 7, 14, 15,
                                           0, 1, 8, 9,  2, 3, 10, 11,  4, 5, 12, 13,  6, 7, 14, 15);
    __m256i has_m128 = _mm256_setzero_si256();
    for (int i = 0; i < nb; ++i) {
        const int8_t* qs = y[i].qs;
        for (int p = 0; p < 4; ++p) {
            const __m256i qa = _mm256_loadu_si256((const __m256i*)(qs + 64 * p));
            const __m256i qb = _mm256_loadu_si256((const __m256i*)(qs + 64 * p + 32));
            has_m128 = _mm256_or_si256(has_m128, _mm256_or_si256(_mm256_cmpeq_epi8(qa, m128), _mm256_cmpeq_epi8(qb, m128)));
            const __m256i sa = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, qa), ones16);
            const __m256i sb = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, qb), ones16);
            _mm256_store_si256(q4_dst + 4 * i + p, _mm256_shuffle_epi8(_mm256_packs_epi32(sa, sb), inter));
        }
    }
    return _mm256_testz_si256(has_m128, has_m128) != 0;
}

inline __m128i iq1_m_decode_ix(const block_iq1_m& b, uint16_t* dst) {
    const __m128i qh = _mm_loadu_si128((const __m128i*)b.qh);
    const __m128i m7 = _mm_set1_epi8(7);
    const __m128i lo_n = _mm_and_si128(qh, m7);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(qh, 4), m7);
    const __m128i h0 = _mm_unpacklo_epi8(lo_n, hi_n);
    const __m128i h1 = _mm_unpackhi_epi8(lo_n, hi_n);
    const __m256i ja = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)b.qs)),
                                       _mm256_slli_epi16(_mm256_cvtepu8_epi16(h0), 8));
    const __m256i jb = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 16))),
                                       _mm256_slli_epi16(_mm256_cvtepu8_epi16(h1), 8));
    _mm256_store_si256((__m256i*)dst, ja);
    _mm256_store_si256((__m256i*)(dst + 16), jb);
    return qh;
}

template <int T, bool UseQ4>
void iq1_m_rows_mt_T(int nb, const uint8_t* w0, size_t row_bytes, const block_q8_K* const* acts,
                     const __m256i* const* q4_ptrs, float* const* out, int r0, int r1, float scale) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask16 = _mm256_set1_epi16(7);
    const __m256i sc_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m256i sg_sh0 = _mm256_load_si256((const __m256i*)k_iq1m_sg_shuf[0]);
    const __m256i sg_sh1 = _mm256_load_si256((const __m256i*)k_iq1m_sg_shuf[1]);
    alignas(32) uint16_t ix[32];

    for (int r = r0; r < r1; ++r) {
        if (nb <= 0) {
            for (int t = 0; t < T; ++t) out[t][r] = 0.0f * scale;
            continue;
        }
        const block_iq1_m* x = (const block_iq1_m*)(w0 + (size_t)r * row_bytes);
        if (r + 1 < r1) _mm_prefetch((const char*)(w0 + (size_t)(r + 1) * row_bytes), _MM_HINT_T0);
        __m256 acc1[T];
        __m256 acc2[T];
        for (int t = 0; t < T; ++t) {
            acc1[t] = _mm256_setzero_ps();
            acc2[t] = _mm256_setzero_ps();
        }
        for (int i = 0; i < nb; ++i) {
            _mm_prefetch((const char*)(x + i + 8), _MM_HINT_T0);
            const __m128i qh128 = iq1_m_decode_ix(x[i], ix);
            uint64_t sc64;
            std::memcpy(&sc64, x[i].scales, 8);
            const uint16_t sc0 = (uint16_t)sc64;
            const uint16_t sc1 = (uint16_t)(sc64 >> 16);
            const uint16_t sc2 = (uint16_t)(sc64 >> 32);
            const uint16_t sc3 = (uint16_t)(sc64 >> 48);
            const uint16_t dh = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
            const float dx = h2f(dh);
            __m256i scv = _mm256_srlv_epi64(_mm256_set1_epi64x((long long)sc64), sc_shift);
            scv = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(scv, mask16), 1), ones16);

            if constexpr (UseQ4) {
                // Direct madd_epi16 delta scoring from interleaved 4-element Q8_K lane sums.
                const __m128i lo_s = _mm_slli_epi16(qh128, 4);
                const __m256i S01 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi8(lo_s, qh128));
                const __m256i S23 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi8(lo_s, qh128));
                const __m256i SD0 = _mm256_sign_epi16(_mm256_shuffle_epi8(scv, _mm256_load_si256((const __m256i*)k_iq1m_sc_shuf2[0])),
                                                      _mm256_or_si256(_mm256_shuffle_epi8(S01, sg_sh0), ones16));
                const __m256i SD1 = _mm256_sign_epi16(_mm256_shuffle_epi8(scv, _mm256_load_si256((const __m256i*)k_iq1m_sc_shuf2[1])),
                                                      _mm256_or_si256(_mm256_shuffle_epi8(S01, sg_sh1), ones16));
                const __m256i SD2 = _mm256_sign_epi16(_mm256_shuffle_epi8(scv, _mm256_load_si256((const __m256i*)k_iq1m_sc_shuf2[2])),
                                                      _mm256_or_si256(_mm256_shuffle_epi8(S23, sg_sh0), ones16));
                const __m256i SD3 = _mm256_sign_epi16(_mm256_shuffle_epi8(scv, _mm256_load_si256((const __m256i*)k_iq1m_sc_shuf2[3])),
                                                      _mm256_or_si256(_mm256_shuffle_epi8(S23, sg_sh1), ones16));
                __m256i sumi2[T];
                for (int t = 0; t < T; ++t) {
                    const __m256i* qp = q4_ptrs[t] + 4 * i;
                    sumi2[t] = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_madd_epi16(SD0, _mm256_load_si256(qp + 0)),
                                         _mm256_madd_epi16(SD1, _mm256_load_si256(qp + 1))),
                        _mm256_add_epi32(_mm256_madd_epi16(SD2, _mm256_load_si256(qp + 2)),
                                         _mm256_madd_epi16(SD3, _mm256_load_si256(qp + 3))));
                }
                __m256i sum16_a[T], sum16_b[T];
                for (int t = 0; t < T; ++t) {
                    sum16_a[t] = _mm256_setzero_si256();
                    sum16_b[t] = _mm256_setzero_si256();
                }
                D2_UNROLL4
                for (int ib = 0; ib < 8; ib += 2) {
                    const __m256i g0 = iq1_s_load4(iq1s_grid, ix + 4 * ib);
                    const __m256i g1 = iq1_s_load4(iq1s_grid, ix + 4 * ib + 4);
                    const __m256i c0 = _mm256_shuffle_epi8(scv, _mm256_set1_epi8((int8_t)(2 * (ib >> 1))));
                    const __m256i c1 = _mm256_shuffle_epi8(scv, _mm256_set1_epi8((int8_t)(8 + 2 * (ib >> 1))));
                    for (int t = 0; t < T; ++t) {
                        const __m256i q0 = _mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * ib));
                        const __m256i q1 = _mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * ib + 32));
                        sum16_a[t] = _mm256_add_epi16(sum16_a[t], _mm256_maddubs_epi16(c0, _mm256_sign_epi8(q0, g0)));
                        sum16_b[t] = _mm256_add_epi16(sum16_b[t], _mm256_maddubs_epi16(c1, _mm256_sign_epi8(q1, g1)));
                    }
                }
                for (int t = 0; t < T; ++t) {
                    const __m256 d = _mm256_set1_ps(acts[t][i].d * dx);
                    acc1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(sum16_a[t], sum16_b[t]), ones16)), acc1[t]);
                    acc2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2[t]), acc2[t]);
                }
            } else {
                const uint8_t* qh = x[i].qh;
                __m256i sum16_1[T];
                __m256i sum16_2[T];
                for (int t = 0; t < T; ++t) {
                    sum16_1[t] = _mm256_setzero_si256();
                    sum16_2[t] = _mm256_setzero_si256();
                }
                D2_UNROLL8
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i g = iq1_s_load4(iq1s_grid, ix + 4 * ib);
                    const uint8_t b0 = qh[2 * ib];
                    const uint8_t b1 = qh[2 * ib + 1];
                    const __m128i dlo = _mm_load_si128((const __m128i*)k_iq1m_delta_pair[((b0 >> 3) & 1u) | ((b0 >> 6) & 2u)]);
                    const __m128i dhi = _mm_load_si128((const __m128i*)k_iq1m_delta_pair[((b1 >> 3) & 1u) | ((b1 >> 6) & 2u)]);
                    const __m256i del = MM256_SET_M128I(dhi, dlo);
                    const int8_t sidx = (int8_t)((ib & 1) ? (8 + 2 * (ib >> 1)) : (2 * (ib >> 1)));
                    const __m256i c = _mm256_shuffle_epi8(scv, _mm256_set1_epi8(sidx));
                    for (int t = 0; t < T; ++t) {
                        const __m256i q8 = _mm256_loadu_si256((const __m256i*)(acts[t][i].qs + 32 * ib));
                        sum16_1[t] = _mm256_add_epi16(sum16_1[t], _mm256_maddubs_epi16(c, _mm256_sign_epi8(q8, g)));
                        sum16_2[t] = _mm256_add_epi16(sum16_2[t], _mm256_maddubs_epi16(c, _mm256_sign_epi8(q8, del)));
                    }
                }
                for (int t = 0; t < T; ++t) {
                    const __m256 d = _mm256_set1_ps(acts[t][i].d * dx);
                    acc1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(sum16_1[t], ones16)), acc1[t]);
                    acc2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(sum16_2[t], ones16)), acc2[t]);
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const float v = hsum_float_8(acc1[t]) + IQ1M_DELTA * hsum_float_8(acc2[t]);
            out[t][r] = v * scale;
        }
    }
}
}  // namespace d2_

void dot_mxfp4_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;
    const int nb = n / QK_MXFP4;
    const __m256i vals256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        __m256i q4b_0, ax_0, q4b_1, ax_1;
        d2_::mxfp4_unpack(x[ib + 0].qs, vals256, m4b256, q4b_0, ax_0);
        d2_::mxfp4_unpack(x[ib + 1].qs, vals256, m4b256, q4b_1, ax_1);
        const __m256i sy_0 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 0].qs), q4b_0);
        const __m256i sy_1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 1].qs), q4b_1);
        const __m256i p_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_0, sy_0), mone);
        const __m256i p_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, sy_1), mone);
        const float d0 = h2f(y[ib + 0].d) * d2_::k_mxfp4_e8m0_half.v[x[ib + 0].e];
        const float d1 = h2f(y[ib + 1].d) * d2_::k_mxfp4_e8m0_half.v[x[ib + 1].e];
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p_0), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p_1), accum2);
    }
    float sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
    if (ib < nb) sumf += d2_::mxfp4_tail_block(x[ib], y[ib]);
    *s = sumf;
}

void dot_mxfp4_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_MXFP4 == 0);
    const uint8_t* w0 = (const uint8_t*)w_base;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)a;
    const int nb = n / QK_MXFP4;
    if (nb <= 0) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    alignas(32) float dy[512];
    const bool use_dy = (nb <= 512);
    if (use_dy) {
        int ib = 0;
        for (; ib + 3 < nb; ib += 4) {
            alignas(16) uint16_t h4[4] = {y[ib + 0].d, y[ib + 1].d, y[ib + 2].d, y[ib + 3].d};
            _mm_store_ps(dy + ib, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)h4)));
        }
        for (; ib < nb; ++ib) dy[ib] = h2f(y[ib].d);
    }
    const __m256i vals256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_fp4));
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    for (int r = 0; r < 4; ++r) {
        const block_mxfp4* x = (const block_mxfp4*)(w0 + (size_t)r * row_bytes);
        __m256 accum1 = _mm256_setzero_ps();
        __m256 accum2 = _mm256_setzero_ps();
        int ib = 0;
        if (use_dy) {
            for (; ib + 1 < nb; ib += 2) {
                __m256i q4b_0, ax_0, q4b_1, ax_1;
                d2_::mxfp4_unpack(x[ib + 0].qs, vals256, m4b256, q4b_0, ax_0);
                d2_::mxfp4_unpack(x[ib + 1].qs, vals256, m4b256, q4b_1, ax_1);
                const __m256i p_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 0].qs), q4b_0)), mone);
                const __m256i p_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 1].qs), q4b_1)), mone);
                accum1 = _mm256_fmadd_ps(_mm256_set1_ps(dy[ib + 0] * d2_::k_mxfp4_e8m0_half.v[x[ib + 0].e]), _mm256_cvtepi32_ps(p_0), accum1);
                accum2 = _mm256_fmadd_ps(_mm256_set1_ps(dy[ib + 1] * d2_::k_mxfp4_e8m0_half.v[x[ib + 1].e]), _mm256_cvtepi32_ps(p_1), accum2);
            }
        } else {
            for (; ib + 1 < nb; ib += 2) {
                __m256i q4b_0, ax_0, q4b_1, ax_1;
                d2_::mxfp4_unpack(x[ib + 0].qs, vals256, m4b256, q4b_0, ax_0);
                d2_::mxfp4_unpack(x[ib + 1].qs, vals256, m4b256, q4b_1, ax_1);
                const __m256i p_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 0].qs), q4b_0)), mone);
                const __m256i p_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 1].qs), q4b_1)), mone);
                accum1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 0].d) * d2_::k_mxfp4_e8m0_half.v[x[ib + 0].e]), _mm256_cvtepi32_ps(p_0), accum1);
                accum2 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 1].d) * d2_::k_mxfp4_e8m0_half.v[x[ib + 1].e]), _mm256_cvtepi32_ps(p_1), accum2);
            }
        }
        float sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
        if (ib < nb) sumf += d2_::mxfp4_tail_block(x[ib], y[ib]);
        out[r] = sumf;
    }
}

void dot_mxfp4_q8_0_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    assert(n % QK_MXFP4 == 0);
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_MXFP4;
    const uint8_t* w0 = (const uint8_t*)w_base;
    alignas(32) float dy_buf[512 * 4];
    const bool use_dy = (nb > 0 && nb <= 512);
    // Tile rows in L2-resident blocks so multi-tile nt > 4 reuses weight rows in L2 while amortizing fp16 scale conversion.
    constexpr int kRowTile = 128;
    for (int rb0 = r0; rb0 < r1; rb0 += kRowTile) {
        const int rb1 = (rb0 + kRowTile < r1) ? (rb0 + kRowTile) : r1;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const block_q8_0* ap[4] = {(const block_q8_0*)acts[t], (const block_q8_0*)acts[t + 1],
                                       (const block_q8_0*)acts[t + 2], (const block_q8_0*)acts[t + 3]};
            float* const* op = out + t;
            if (use_dy) {
                d2_::mxfp4_prep_dy4(nb, ap, 4, dy_buf);
                d2_::mxfp4_rows_mt_T<4, true>(nb, w0, row_bytes, ap, dy_buf, op, rb0, rb1, scale);
            } else {
                d2_::mxfp4_rows_mt_T<4, false>(nb, w0, row_bytes, ap, nullptr, op, rb0, rb1, scale);
            }
        }
        const int rem = nt - t;
        if (rem == 3) {
            const block_q8_0* ap[3] = {(const block_q8_0*)acts[t], (const block_q8_0*)acts[t + 1], (const block_q8_0*)acts[t + 2]};
            float* const* op = out + t;
            if (use_dy) {
                d2_::mxfp4_prep_dy4(nb, ap, 3, dy_buf);
                d2_::mxfp4_rows_mt_T<3, true>(nb, w0, row_bytes, ap, dy_buf, op, rb0, rb1, scale);
            } else {
                d2_::mxfp4_rows_mt_T<3, false>(nb, w0, row_bytes, ap, nullptr, op, rb0, rb1, scale);
            }
        } else if (rem == 2) {
            const block_q8_0* ap[2] = {(const block_q8_0*)acts[t], (const block_q8_0*)acts[t + 1]};
            float* const* op = out + t;
            if (use_dy) {
                d2_::mxfp4_prep_dy4(nb, ap, 2, dy_buf);
                d2_::mxfp4_rows_mt_T<2, true>(nb, w0, row_bytes, ap, dy_buf, op, rb0, rb1, scale);
            } else {
                d2_::mxfp4_rows_mt_T<2, false>(nb, w0, row_bytes, ap, nullptr, op, rb0, rb1, scale);
            }
        } else if (rem == 1) {
            const block_q8_0* ap[1] = {(const block_q8_0*)acts[t]};
            float* const* op = out + t;
            if (use_dy) {
                d2_::mxfp4_prep_dy4(nb, ap, 1, dy_buf);
                d2_::mxfp4_rows_mt_T<1, true>(nb, w0, row_bytes, ap, dy_buf, op, rb0, rb1, scale);
            } else {
                d2_::mxfp4_rows_mt_T<1, false>(nb, w0, row_bytes, ap, nullptr, op, rb0, rb1, scale);
            }
        }
    }
}

void dot_iq1_m_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_q8_K* ap[1] = {(const block_q8_K*)vy};
    float* op[1] = {s};
    alignas(32) __m256i q4_buf[24 * 4];
    const __m256i* qp[1] = {q4_buf};
    if (nb > 0 && nb <= 24 && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf)) {
        d2_::iq1_m_rows_mt_T<1, true>(nb, (const uint8_t*)vx, 0, ap, qp, op, 0, 1, 1.0f);
    } else {
        d2_::iq1_m_rows_mt_T<1, false>(nb, (const uint8_t*)vx, 0, ap, nullptr, op, 0, 1, 1.0f);
    }
}

void dot_iq1_m_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_q8_K* ap[1] = {(const block_q8_K*)a};
    float* op[1] = {out};
    alignas(32) __m256i q4_buf[24 * 4];
    const __m256i* qp[1] = {q4_buf};
    if (nb > 0 && nb <= 24 && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf)) {
        d2_::iq1_m_rows_mt_T<1, true>(nb, (const uint8_t*)w_base, row_bytes, ap, qp, op, 0, 4, 1.0f);
    } else {
        d2_::iq1_m_rows_mt_T<1, false>(nb, (const uint8_t*)w_base, row_bytes, ap, nullptr, op, 0, 4, 1.0f);
    }
}

// Multi-token contract for all dot_*_mt_avx2 kernels:
//   fills out[t][i] = dot(row r0 + i, acts[t]) * scale for t in [0, nt) and i in [0, r1 - r0).
void dot_iq1_m_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    assert(n % QK_K == 0);
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    const uint8_t* w0 = (const uint8_t*)w_base;
    alignas(32) __m256i q4_buf[4][64 * 4];
    const __m256i* qp[4] = {q4_buf[0], q4_buf[1], q4_buf[2], q4_buf[3]};
    constexpr int kRowTile = 128;
    for (int rb0 = r0; rb0 < r1; rb0 += kRowTile) {
        const int rb1 = (rb0 + kRowTile < r1) ? (rb0 + kRowTile) : r1;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const block_q8_K* ap[4] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1],
                                       (const block_q8_K*)acts[t + 2], (const block_q8_K*)acts[t + 3]};
            const bool use_q4 = (nb > 0 && nb <= 64)
                                && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf[0])
                                && d2_::iq1_m_prep_q4(nb, ap[1], q4_buf[1])
                                && d2_::iq1_m_prep_q4(nb, ap[2], q4_buf[2])
                                && d2_::iq1_m_prep_q4(nb, ap[3], q4_buf[3]);
            if (use_q4) d2_::iq1_m_rows_mt_T<4, true>(nb, w0, row_bytes, ap, qp, out + t, rb0, rb1, scale);
            else d2_::iq1_m_rows_mt_T<4, false>(nb, w0, row_bytes, ap, nullptr, out + t, rb0, rb1, scale);
        }
        const int rem = nt - t;
        if (rem == 3) {
            const block_q8_K* ap[3] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1], (const block_q8_K*)acts[t + 2]};
            const bool use_q4 = (nb > 0 && nb <= 64)
                                && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf[0])
                                && d2_::iq1_m_prep_q4(nb, ap[1], q4_buf[1])
                                && d2_::iq1_m_prep_q4(nb, ap[2], q4_buf[2]);
            if (use_q4) d2_::iq1_m_rows_mt_T<3, true>(nb, w0, row_bytes, ap, qp, out + t, rb0, rb1, scale);
            else d2_::iq1_m_rows_mt_T<3, false>(nb, w0, row_bytes, ap, nullptr, out + t, rb0, rb1, scale);
        } else if (rem == 2) {
            const block_q8_K* ap[2] = {(const block_q8_K*)acts[t], (const block_q8_K*)acts[t + 1]};
            const bool use_q4 = (nb > 0 && nb <= 64)
                                && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf[0])
                                && d2_::iq1_m_prep_q4(nb, ap[1], q4_buf[1]);
            if (use_q4) d2_::iq1_m_rows_mt_T<2, true>(nb, w0, row_bytes, ap, qp, out + t, rb0, rb1, scale);
            else d2_::iq1_m_rows_mt_T<2, false>(nb, w0, row_bytes, ap, nullptr, out + t, rb0, rb1, scale);
        } else if (rem == 1) {
            const block_q8_K* ap[1] = {(const block_q8_K*)acts[t]};
            const bool use_q4 = (nb > 0 && nb <= 64) && d2_::iq1_m_prep_q4(nb, ap[0], q4_buf[0]);
            if (use_q4) d2_::iq1_m_rows_mt_T<1, true>(nb, w0, row_bytes, ap, qp, out + t, rb0, rb1, scale);
            else d2_::iq1_m_rows_mt_T<1, false>(nb, w0, row_bytes, ap, nullptr, out + t, rb0, rb1, scale);
        }
    }
}
#if defined(STRATA_QUANT_AVXVNNI_TU)
}  // namespace avxvnni
#else
}  // namespace avx2
#endif

namespace {

#if defined(STRATA_QUANT_AVXVNNI_TU)
#define ENTRY(W, A, N) {avxvnni::dot_##N, Type::W, Type::A, Arith::Avx2, Isa::AvxVnni, "avxvnni_" #N}
#define ENTRY_OPT(W, A, N) {avxvnni::dot_##N##_opt, Type::W, Type::A, Arith::Avx2, Isa::AvxVnni, "avxvnni_" #N}
#define ENTRY_X4(W, A, N) {avxvnni::dot_##N##_x4_avx2, Type::W, Type::A, Arith::Avx2, Isa::AvxVnni, "avxvnni_" #N "_x4"}
#define ENTRY_MT(W, A, N) {avxvnni::dot_##N##_mt_avx2, Type::W, Type::A, Arith::Avx2, Isa::AvxVnni, "avxvnni_" #N "_mt"}
#else
#define ENTRY(W, A, N) {avx2::dot_##N, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_OPT(W, A, N) {avx2::dot_##N##_opt, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_X4(W, A, N) {avx2::dot_##N##_x4_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_x4"}
#define ENTRY_MT(W, A, N) {avx2::dot_##N##_mt_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_mt"}
#endif

const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the plain kernel: the optimised one measures at the same latency floor (measured), so no slowdown risk
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY_OPT(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY_OPT(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_OPT(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),   // keep plain single-row kernel (iq1_m_q8_K_opt regresses 0.68x on Skylake-X AVX2; _mt_avx2 keeps +1.43x multi-row win)
    ENTRY_OPT(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY_OPT(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY_OPT(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_OPT(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
};

const DotX4Kernel kX4Table[] = {
    ENTRY_X4(Q8_0, Q8_0, q8_0_q8_0),
#if !defined(STRATA_QUANT_AVXVNNI_TU)
    ENTRY_X4(MXFP4, Q8_0, mxfp4_q8_0),
#endif
    ENTRY_X4(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY_X4(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_X4(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_X4(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_X4(IQ1_S, Q8_K, iq1_s_q8_K),
    // IQ1_M x4 omitted: per-call q4 prep regresses 0.78x on Skylake-X AVX2; multi-row callers use ENTRY_MT (+1.43x).
    ENTRY_X4(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY_X4(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY_X4(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_X4(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_X4(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

const DotMtKernel kMtTable[] = {
    ENTRY_MT(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY_MT(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY_MT(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY_MT(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY_MT(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY_MT(IQ3_S, Q8_K, iq3_s_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT
#undef ENTRY_X4
#undef ENTRY_MT

}  // namespace

#if defined(STRATA_QUANT_AVXVNNI_TU)
DotTable avxvnni_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }
DotX4Table avxvnni_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }
DotMtTable avxvnni_dot_mt_table() noexcept { return {kMtTable, (int)(sizeof kMtTable / sizeof kMtTable[0])}; }
#else
DotTable avx2_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }
DotX4Table avx2_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }
DotMtTable avx2_dot_mt_table() noexcept { return {kMtTable, (int)(sizeof kMtTable / sizeof kMtTable[0])}; }
#endif

}  // namespace strata::quant
