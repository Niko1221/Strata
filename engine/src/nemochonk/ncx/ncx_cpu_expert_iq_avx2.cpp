// ncx_cpu_expert_iq_avx2.cpp - Cleanroom AVX2+FMA+F16C integer Q8_K CPU expert kernels for GGUF IQ1_M..Q8_0.
// Supports both M=1 (2 rows in parallel sharing activation loads) and M>1 (multi-RHS sharing weight decodes),
// with ReLU^2 zero-block skipping (nz32) for W2. Zero static constructors; runtime-dispatched only after cpu_has("avx2").
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#ifndef NCX_IQ_VNNI_PASS
#include "ncx_cpu_expert_impl.hpp"
#include "ncx_cpu_expert_iq.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace ncx::cpux {
namespace {

inline float h2f_avx2(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float hsum8_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Quantize x[0..K) into nsb = K/256 Q8KBlk blocks using AVX2, recording nz32/nz64 sparsity masks and 8-elem sums.
inline void quantize_q8k_avx2(const float* x, int nsb, Q8KBlk* out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);
    const __m256 v_min = _mm256_set1_ps(-127.0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i zero128 = _mm_setzero_si128();
    const __m256i shuf8 = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        __m256 am0 = _mm256_setzero_ps(), am1 = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 16) {
            am0 = _mm256_max_ps(am0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs + i)));
            am1 = _mm256_max_ps(am1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs + i + 8)));
        }
        __m256 am = _mm256_max_ps(am0, am1);
        __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
        a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
        const float amax = _mm_cvtss_f32(a128);

        Q8KBlk& b = out[s];
        if (amax == 0.0f) {
            b.d = 0.0f;
            b.nz64 = 0;
            b.nz32 = 0;
            std::memset(b.bsums8, 0, sizeof(b.bsums8));
            std::memset(b.qs, 0, sizeof(b.qs));
            continue;
        }
        b.d = amax * (1.0f / 127.0f);
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        uint8_t nz32 = 0, nz64 = 0;

        for (int ib = 0; ib < 8; ++ib) {
            const float* xb = xs + ib * 32;
            __m256i q0 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(_mm256_loadu_ps(xb + 0), inv))));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(_mm256_loadu_ps(xb + 8), inv))));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(_mm256_loadu_ps(xb + 16), inv))));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(_mm256_loadu_ps(xb + 24), inv))));

            // Pack 32 x int32 -> 32 x int8 preserving exact lane order [0..31]
            __m256i p01 = _mm256_packs_epi32(q0, q1);
            __m256i p23 = _mm256_packs_epi32(q2, q3);
            __m256i p0123 = _mm256_packs_epi16(p01, p23);
            // Fix AVX2 128-bit lane interleaving from packs:
            // q0=[0..7], q1=[8..15], q2=[16..23], q3=[24..31]
            // packs_epi32(q0,q1): lo128=[0..3, 8..11], hi128=[4..7, 12..15]
            // packs_epi16(p01,p23): lo128=[0..3, 8..11, 16..19, 24..27], hi128=[4..7, 12..15, 20..23, 28..31]
            // Permute 32-bit dwords across lanes to [0..3, 4..7, 8..11, 12..15, 16..19, 20..23, 24..27, 28..31]:
            const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            const __m256i qv = _mm256_permutevar8x32_epi32(p0123, perm);
            _mm256_store_si256(reinterpret_cast<__m256i*>(b.qs + ib * 32), qv);

            if (!_mm256_testz_si256(qv, qv)) {
                nz32 |= static_cast<uint8_t>(1u << ib);
                nz64 |= static_cast<uint8_t>(1u << (ib >> 1));
            }
            // Compute 4 x 8-element sums using sad/maddubs-free sign-extended horizontal sum
            // Or simply sum q0,q1,q2,q3 via hadd_epi32 (already in registers!)
            __m256i s01 = _mm256_hadd_epi32(q0, q1);   // lo:[q0_01, q0_23, q1_01, q1_23], hi:[q0_45, q0_67, q1_45, q1_67]
            __m256i s23 = _mm256_hadd_epi32(q2, q3);
            __m256i s0123 = _mm256_hadd_epi32(s01, s23); // lo:[q0_0..3, q1_0..3, q2_0..3, q3_0..3], hi:[q0_4..7, q1_4..7, q2_4..7, q3_4..7]
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
            __m128i s4_16 = _mm_packs_epi32(s4, zero128);
            std::memcpy(b.bsums8 + ib * 4, &s4_16, 8);
        }
        (void)ones16;
        (void)shuf8;
        b.nz32 = nz32;
        b.nz64 = nz64;
    }
}

// 32 sign bits from 4 bytes at p -> 32 bytes of -1 (bit set) / +1
inline __m256i sgn_vec_at(const uint8_t* p) {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(iq_u32(p))),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

inline void grid_indices_avx2(const uint8_t* q, uint64_t hi, uint16_t* sp) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(sp),
                     _mm_unpacklo_epi8(_mm_cvtsi64_si128(static_cast<long long>(iq_u64(q))),
                                       _mm_cvtsi64_si128(static_cast<long long>(hi))));
}

// Per-format 32-weight decoder (ib = 0..7 in a 256-weight superblock) -> unsigned mag g, sign vector {-1,+1} sgn, int16 scale sc
template <int CODE> struct IqDec32Avx2;

template <> struct IqDec32Avx2<DC_IQ2_XXS> {
    static constexpr int SBB = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = sb + 2 + ib * 8;
        const uint32_t w0 = iq_u32(q), w1 = iq_u32(q + 4);
        g = _mm256_set_epi64x(static_cast<long long>(iqtab::iq2xxs_grid[w0 >> 24]),
                              static_cast<long long>(iqtab::iq2xxs_grid[(w0 >> 16) & 255]),
                              static_cast<long long>(iqtab::iq2xxs_grid[(w0 >> 8) & 255]),
                              static_cast<long long>(iqtab::iq2xxs_grid[w0 & 255]));
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSignsIq.vec[(w1 >> 21) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[(w1 >> 14) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[(w1 >> 7) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[w1 & 127]));
        sc = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(w1 >> 28) + 1));
    }
};

template <> struct IqDec32Avx2<DC_IQ2_XS> {
    static constexpr int SBB = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[4];
        std::memcpy(v, sb + 2 + ib * 8, 8);
        g = _mm256_set_epi64x(static_cast<long long>(iqtab::iq2xs_grid[v[3] & 511]),
                              static_cast<long long>(iqtab::iq2xs_grid[v[2] & 511]),
                              static_cast<long long>(iqtab::iq2xs_grid[v[1] & 511]),
                              static_cast<long long>(iqtab::iq2xs_grid[v[0] & 511]));
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSignsIq.vec[v[3] >> 9]),
                                static_cast<long long>(kEvenSignsIq.vec[v[2] >> 9]),
                                static_cast<long long>(kEvenSignsIq.vec[v[1] >> 9]),
                                static_cast<long long>(kEvenSignsIq.vec[v[0] >> 9]));
        sc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kScaleVecsIq.s16[sb[66 + ib]]));
    }
};

template <> struct IqDec32Avx2<DC_IQ2_S> {
    static constexpr int SBB = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        alignas(16) uint16_t sp[8];
        grid_indices_avx2(sb + 2 + ib * 4, kHiSpreadIq.iq2s[sb[66 + ib]], sp);
        g = _mm256_set_epi64x(static_cast<long long>(iqtab::iq2s_grid[sp[3]]),
                              static_cast<long long>(iqtab::iq2s_grid[sp[2]]),
                              static_cast<long long>(iqtab::iq2s_grid[sp[1]]),
                              static_cast<long long>(iqtab::iq2s_grid[sp[0]]));
        sgn = sgn_vec_at(sb + 34 + ib * 4);
        sc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kScaleVecsIq.s16[sb[74 + ib]]));
    }
};

template <> struct IqDec32Avx2<DC_IQ3_XXS> {
    static constexpr int SBB = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = sb + 2 + ib * 8;
        g = _mm256_set_epi32(static_cast<int>(iqtab::iq3xxs_grid[q[7]]), static_cast<int>(iqtab::iq3xxs_grid[q[6]]),
                             static_cast<int>(iqtab::iq3xxs_grid[q[5]]), static_cast<int>(iqtab::iq3xxs_grid[q[4]]),
                             static_cast<int>(iqtab::iq3xxs_grid[q[3]]), static_cast<int>(iqtab::iq3xxs_grid[q[2]]),
                             static_cast<int>(iqtab::iq3xxs_grid[q[1]]), static_cast<int>(iqtab::iq3xxs_grid[q[0]]));
        const uint32_t aux = iq_u32(sb + 66 + ib * 4);
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSignsIq.vec[(aux >> 21) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[(aux >> 14) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[(aux >> 7) & 127]),
                                static_cast<long long>(kEvenSignsIq.vec[aux & 127]));
        sc = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux >> 28) + 1));
    }
};

template <> struct IqDec32Avx2<DC_IQ3_S> {
    static constexpr int SBB = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        alignas(16) uint16_t sp[8];
        grid_indices_avx2(sb + 2 + ib * 8, kHiSpreadIq.iq3s[sb[66 + ib]], sp);
        g = _mm256_set_epi32(static_cast<int>(iqtab::iq3s_grid[sp[7]]), static_cast<int>(iqtab::iq3s_grid[sp[6]]),
                             static_cast<int>(iqtab::iq3s_grid[sp[5]]), static_cast<int>(iqtab::iq3s_grid[sp[4]]),
                             static_cast<int>(iqtab::iq3s_grid[sp[3]]), static_cast<int>(iqtab::iq3s_grid[sp[2]]),
                             static_cast<int>(iqtab::iq3s_grid[sp[1]]), static_cast<int>(iqtab::iq3s_grid[sp[0]]));
        sgn = sgn_vec_at(sb + 74 + ib * 4);
        const uint8_t s = sb[106 + (ib >> 1)];
        const int si = (ib & 1) ? (s >> 4) : (s & 15);
        sc = _mm256_set1_epi16(static_cast<short>(2 * si + 1));
    }
};

template <> struct IqDec32Avx2<DC_IQ4_XS> {
    static constexpr int SBB = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* sb, int ib, __m256i& g, __m256i& sgn, __m256i& sc) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 8 + ib * 16));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i lo = _mm_and_si128(raw, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(iqtab::kvalues_iq4nl)));
        const __m256i q4 = _mm256_shuffle_epi8(lut, nib);
        g = _mm256_abs_epi8(q4);
        // sgn: -1 where q4 < 0, +1 otherwise
        const __m256i neg = _mm256_cmpgt_epi8(_mm256_setzero_si256(), q4);
        sgn = _mm256_or_si256(neg, _mm256_set1_epi8(1));
        const uint8_t scl = sb[4 + (ib >> 1)];
        const uint16_t sch = iq_u16(sb + 2);
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4)) - 32;
        sc = _mm256_set1_epi16(static_cast<short>(ls));
    }
};

}  // namespace
#endif  // !NCX_IQ_VNNI_PASS

#ifdef NCX_IQ_VNNI_PASS
#if defined(__GNUC__) || defined(__clang__)
#define NCX_IQ_FN __attribute__((target("avxvnni")))
#else
#define NCX_IQ_FN
#endif
namespace {
namespace iq_vnni {
NCX_IQ_FN static inline __m256i iq_madd_acc(__m256i acc, __m256i p16, __m256i sc) { return _mm256_dpwssd_avx_epi32(acc, p16, sc); }
NCX_IQ_FN static inline __m256i iq_dpbusd1(__m256i wa, __m256i xs, __m256i) { return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wa, xs); }
#else
#define NCX_IQ_FN
namespace {
namespace iq_plain {
static inline __m256i iq_madd_acc(__m256i acc, __m256i p16, __m256i sc) { return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc)); }
static inline __m256i iq_dpbusd1(__m256i wa, __m256i xs, __m256i ones16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(wa, xs), ones16); }
#endif

template <int CODE, int M>
NCX_IQ_FN void rows_iq_std_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs);

// P21: 2-row unrolled M=1 fast path sharing L1 activation loads across two output rows (100% bit-exact with 1-row)
template <int CODE>
NCX_IQ_FN void rows_iq_std_r2_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* qx0, float* out0) {
    using Dec = IqDec32Avx2<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    int i = 0;
    for (; i + 1 < nrows; i += 2) {
        const uint8_t* rowp0 = base + static_cast<size_t>(r0 + i) * rowb;
        const uint8_t* rowp1 = rowp0 + rowb;
        __m256 accf0 = _mm256_setzero_ps();
        __m256 accf1 = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            const uint8_t nz = qx0[s].nz32;
            if (!nz) continue;
            const uint8_t* sb0 = rowp0 + static_cast<size_t>(s) * Dec::SBB;
            const uint8_t* sb1 = rowp1 + static_cast<size_t>(s) * Dec::SBB;
            _mm_prefetch(reinterpret_cast<const char*>(sb0 + 2048), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(sb1 + 2048), _MM_HINT_T0);
            __m256i acci0 = _mm256_setzero_si256();
            __m256i acci1 = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                if (!(nz & static_cast<uint8_t>(1u << ib))) continue;
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0[s].qs + ib * 32));
                __m256i g0, sgn0, sc0, g1, sgn1, sc1;
                Dec::decode(sb0, ib, g0, sgn0, sc0);
                Dec::decode(sb1, ib, g1, sgn1, sc1);
                acci0 = iq_madd_acc(acci0, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(xv, sgn0)), sc0);
                acci1 = iq_madd_acc(acci1, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(xv, sgn1)), sc1);
            }
            const float xd = qx0[s].d * Dec::K;
            accf0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_avx2(iq_u16(sb0)) * xd), _mm256_cvtepi32_ps(acci0), accf0);
            accf1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_avx2(iq_u16(sb1)) * xd), _mm256_cvtepi32_ps(acci1), accf1);
        }
        out0[i + 0] = hsum8_ps(accf0);
        out0[i + 1] = hsum8_ps(accf1);
    }
    if (i < nrows) {
        const Q8KBlk* qp[1] = {qx0};
        float* op[1] = {out0 + i};
        rows_iq_std_m_avx2<CODE, 1>(base, nsb, r0 + i, 1, qp, op);
    }
}

// Generic M-token row dot for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS
template <int CODE, int M>
NCX_IQ_FN void rows_iq_std_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    using Dec = IqDec32Avx2<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * Dec::SBB;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            __m256i acci[M];
            for (int m = 0; m < M; ++m) acci[m] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                __m256i g, sgn, sc;
                Dec::decode(sb, ib, g, sgn, sc);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i xs = _mm256_sign_epi8(xv, sgn);
                    const __m256i p16 = _mm256_maddubs_epi16(g, xs);
                    acci[m] = iq_madd_acc(acci[m], p16, sc);
                }
            }
            const float dx = h2f_avx2(iq_u16(sb)) * Dec::K;
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(dx * qx[m][s].d), _mm256_cvtepi32_ps(acci[m]), accf[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// IQ1_S AVX2: w_u8 = iq1s_grid[idx] + 1 in {0,1,2}; exact integer: 8*dot(w_u8, x) - (neg?9:7)*sum32
template <int M>
NCX_IQ_FN void rows_iq1s_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 50u;
    const __m256i one8 = _mm256_set1_epi8(1);
    auto dec_blk = [&](const uint8_t* sb, int ib, __m256i& gv, __m256i& sc, int& cb) {
        const uint8_t* qs = sb + 2;
        const uint16_t hw = iq_u16(sb + 34 + ib * 2);
        const int scv = 2 * static_cast<int>((hw >> 12) & 7u) + 1;
        const uint32_t i0 = qs[ib * 4 + 0] | ((static_cast<uint32_t>(hw) & 7u) << 8);
        const uint32_t i1 = qs[ib * 4 + 1] | (((static_cast<uint32_t>(hw) >> 3) & 7u) << 8);
        const uint32_t i2 = qs[ib * 4 + 2] | (((static_cast<uint32_t>(hw) >> 6) & 7u) << 8);
        const uint32_t i3 = qs[ib * 4 + 3] | (((static_cast<uint32_t>(hw) >> 9) & 7u) << 8);
        gv = _mm256_add_epi8(
            _mm256_set_epi64x(static_cast<long long>(iqtab::iq1s_grid[i3]), static_cast<long long>(iqtab::iq1s_grid[i2]),
                              static_cast<long long>(iqtab::iq1s_grid[i1]), static_cast<long long>(iqtab::iq1s_grid[i0])), one8);
        sc = _mm256_set1_epi16(static_cast<short>(scv * 8));
        cb = scv * ((hw & 0x8000u) ? 9 : 7);
    };
    int i = 0;
    if constexpr (M == 1) {
        const Q8KBlk* q0 = qx[0];
        float* out0 = outs[0];
        for (; i + 2 <= nrows; i += 2) {
            const uint8_t* rp0 = base + static_cast<size_t>(r0 + i) * rowb;
            const uint8_t* rp1 = rp0 + rowb;
            __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
            for (int s = 0; s < nsb; ++s) {
                const uint8_t nz = q0[s].nz32;
                if (!nz) continue;
                const uint8_t* sb0 = rp0 + static_cast<size_t>(s) * 50u;
                const uint8_t* sb1 = rp1 + static_cast<size_t>(s) * 50u;
                _mm_prefetch(reinterpret_cast<const char*>(sb0 + 2048), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sb1 + 2048), _MM_HINT_T0);
                __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
                int32_t b0 = 0, b1 = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    if (!(nz & static_cast<uint8_t>(1u << ib))) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(q0[s].qs + ib * 32));
                    const int16_t* bs = q0[s].bsums8 + ib * 4;
                    const int32_t bsum = bs[0] + bs[1] + bs[2] + bs[3];
                    __m256i g0, sc0, g1, sc1; int cb0, cb1;
                    dec_blk(sb0, ib, g0, sc0, cb0); dec_blk(sb1, ib, g1, sc1, cb1);
                    ai0 = iq_madd_acc(ai0, _mm256_maddubs_epi16(g0, xv), sc0); b0 += cb0 * bsum;
                    ai1 = iq_madd_acc(ai1, _mm256_maddubs_epi16(g1, xv), sc1); b1 += cb1 * bsum;
                }
                const float sc0 = h2f_avx2(iq_u16(sb0)) * 0.125f * q0[s].d;
                const float sc1 = h2f_avx2(iq_u16(sb1)) * 0.125f * q0[s].d;
                af0 = _mm256_sub_ps(_mm256_fmadd_ps(_mm256_set1_ps(sc0), _mm256_cvtepi32_ps(ai0), af0), _mm256_setr_ps(sc0 * static_cast<float>(b0), 0, 0, 0, 0, 0, 0, 0));
                af1 = _mm256_sub_ps(_mm256_fmadd_ps(_mm256_set1_ps(sc1), _mm256_cvtepi32_ps(ai1), af1), _mm256_setr_ps(sc1 * static_cast<float>(b1), 0, 0, 0, 0, 0, 0, 0));
            }
            out0[i] = hsum8_ps(af0);
            out0[i + 1] = hsum8_ps(af1);
        }
    }
    for (; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 50u;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            const float dx = h2f_avx2(iq_u16(sb)) * 0.125f;
            __m256i acci[M];
            int32_t bias[M];
            for (int m = 0; m < M; ++m) { acci[m] = _mm256_setzero_si256(); bias[m] = 0; }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                __m256i gv, sc; int cb;
                dec_blk(sb, ib, gv, sc, cb);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    acci[m] = iq_madd_acc(acci[m], _mm256_maddubs_epi16(gv, xv), sc);
                    const int16_t* bs = qx[m][s].bsums8 + ib * 4;
                    bias[m] += cb * (bs[0] + bs[1] + bs[2] + bs[3]);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                const float scf = dx * qx[m][s].d;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(acci[m]), accf[m]);
                accf[m] = _mm256_sub_ps(accf[m], _mm256_setr_ps(scf * static_cast<float>(bias[m]), 0, 0, 0, 0, 0, 0, 0));
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// IQ1_M AVX2: w_u8 = iq1s_grid[idx] + 1 in {0,1,2}; exact integer: 8*dot(w_u8, x) - (neg?9:7)*sum8
template <int M>
NCX_IQ_FN void rows_iq1m_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 56u;
    const __m256i one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 56u;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            const uint8_t* qs = sb;
            const uint8_t* qh = sb + 32;
            const uint16_t scw[4] = {iq_u16(sb + 48), iq_u16(sb + 50), iq_u16(sb + 52), iq_u16(sb + 54)};
            const uint16_t db = static_cast<uint16_t>((scw[0] >> 12) | ((scw[1] >> 8) & 0x00F0u) |
                                                      ((scw[2] >> 4) & 0x0F00u) | (scw[3] & 0xF000u));
            const float dx = h2f_avx2(db) * 0.125f;
            __m256i acci[M];
            int32_t bias[M];
            for (int m = 0; m < M; ++m) { acci[m] = _mm256_setzero_si256(); bias[m] = 0; }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const uint16_t sw = scw[ib >> 1];
                const int sh = 6 * (ib & 1);
                const int s0 = 2 * static_cast<int>((sw >> sh) & 7u) + 1;
                const int s1 = 2 * static_cast<int>((sw >> (sh + 3)) & 7u) + 1;
                const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
                const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
                const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
                const uint32_t i2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
                const uint32_t i3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
                const __m256i gv = _mm256_add_epi8(
                    _mm256_set_epi64x(static_cast<long long>(iqtab::iq1s_grid[i3]),
                                      static_cast<long long>(iqtab::iq1s_grid[i2]),
                                      static_cast<long long>(iqtab::iq1s_grid[i1]),
                                      static_cast<long long>(iqtab::iq1s_grid[i0])),
                    one8);
                const __m256i sc = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(s0 * 8))),
                                                           _mm_set1_epi16(static_cast<short>(s1 * 8)), 1);
                const int c0 = s0 * ((h0 & 0x08u) ? 9 : 7);
                const int c1 = s0 * ((h0 & 0x80u) ? 9 : 7);
                const int c2 = s1 * ((h1 & 0x08u) ? 9 : 7);
                const int c3 = s1 * ((h1 & 0x80u) ? 9 : 7);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i p16 = _mm256_maddubs_epi16(gv, xv);
                    acci[m] = iq_madd_acc(acci[m], p16, sc);
                    const int16_t* bs = qx[m][s].bsums8 + ib * 4;
                    bias[m] += c0 * bs[0] + c1 * bs[1] + c2 * bs[2] + c3 * bs[3];
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                const float scf = dx * qx[m][s].d;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(acci[m]), accf[m]);
                accf[m] = _mm256_sub_ps(accf[m], _mm256_setr_ps(scf * static_cast<float>(bias[m]), 0, 0, 0, 0, 0, 0, 0));
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// Q4_K AVX2
template <int M>
NCX_IQ_FN void rows_q4k_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 144u;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 144u;
            const float d = h2f_avx2(iq_u16(sb));
            const float dmin = h2f_avx2(iq_u16(sb + 2));
            const uint8_t* sc12 = sb + 4;
            __m256i acci[M];
            int32_t msum[M];
            for (int m = 0; m < M; ++m) { acci[m] = _mm256_setzero_si256(); msum[m] = 0; }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                uint8_t scv = 0, mnv = 0;
                if (ib < 4) { scv = sc12[ib] & 63u; mnv = sc12[ib + 4] & 63u; }
                else { scv = (sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4); mnv = (sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4); }
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16 + ((ib >> 1) << 5)));
                const __m256i q4 = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f) : _mm256_and_si256(raw, m0f);
                const __m256i sc = _mm256_set1_epi16(static_cast<short>(scv));
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    acci[m] = iq_madd_acc(acci[m], _mm256_maddubs_epi16(q4, xv), sc);
                    const int16_t* bs = qx[m][s].bsums8 + ib * 4;
                    msum[m] += static_cast<int>(mnv) * (bs[0] + bs[1] + bs[2] + bs[3]);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(d * qx[m][s].d), _mm256_cvtepi32_ps(acci[m]), accf[m]);
                accf[m] = _mm256_sub_ps(accf[m], _mm256_setr_ps(dmin * qx[m][s].d * static_cast<float>(msum[m]), 0, 0, 0, 0, 0, 0, 0));
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// Q8_0 AVX2
template <int M>
NCX_IQ_FN void rows_q80_m_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 272u;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 272u;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const uint8_t* blk = sb + ib * 34;
                const float dw = h2f_avx2(iq_u16(blk));
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
                const __m256i wa = _mm256_abs_epi8(wv);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i xs = _mm256_sign_epi8(xv, wv);
                    const __m256i dp = iq_dpbusd1(wa, xs, ones16);
                    accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * qx[m][s].d), _mm256_cvtepi32_ps(dp), accf[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

template <int M>
NCX_IQ_FN void dispatch_iq_m_avx2(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    if constexpr (M == 1) {
        switch (code) {
            case DC_IQ2_XXS: rows_iq_std_r2_avx2<DC_IQ2_XXS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ2_XS:  rows_iq_std_r2_avx2<DC_IQ2_XS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ2_S:   rows_iq_std_r2_avx2<DC_IQ2_S>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ3_XXS: rows_iq_std_r2_avx2<DC_IQ3_XXS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ3_S:   rows_iq_std_r2_avx2<DC_IQ3_S>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ4_XS:  rows_iq_std_r2_avx2<DC_IQ4_XS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            default: break;
        }
    }
    switch (code) {
        case DC_IQ1_S:   rows_iq1s_m_avx2<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ1_M:   rows_iq1m_m_avx2<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XXS: rows_iq_std_m_avx2<DC_IQ2_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XS:  rows_iq_std_m_avx2<DC_IQ2_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_S:   rows_iq_std_m_avx2<DC_IQ2_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_XXS: rows_iq_std_m_avx2<DC_IQ3_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_S:   rows_iq_std_m_avx2<DC_IQ3_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ4_XS:  rows_iq_std_m_avx2<DC_IQ4_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q4_K:    rows_q4k_m_avx2<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q8_0:    rows_q80_m_avx2<M>(base, nsb, r0, nrows, qx, outs); break;
        default: break;
    }
}

}  // namespace iq_plain / iq_vnni
}  // namespace
#undef NCX_IQ_FN

#ifndef NCX_IQ_VNNI_PASS
#if defined(NCX_CPUX_HAVE_AVXVNNI)
#define NCX_IQ_VNNI_PASS 1
#include "ncx_cpu_expert_iq_avx2.cpp"
#undef NCX_IQ_VNNI_PASS

#if (defined(_MSC_VER) && _MSC_VER >= 1938) || (defined(__clang__) && __clang_major__ >= 16) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 13)
#define NCX_IQ_HAVE_VNNI_INT8 1
namespace {
namespace iq_vnni_int8 {
#if defined(__GNUC__) || defined(__clang__)
#define NCX_IQ_I8_FN __attribute__((target("avxvnni,avxvnniint8")))
#else
#define NCX_IQ_I8_FN
#endif

static bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        const char* no_vnni = std::getenv("STRATA_NO_AVXVNNI");
        if (no_vnni && no_vnni[0] == '1') return false;
        const char* force_isa = std::getenv("STRATA_FORCE_ISA");
        if (force_isa && (std::strcmp(force_isa, "avx2") == 0 || std::strcmp(force_isa, "avxvnni") == 0)) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int)leaf, (int)sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned)x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 12) & 1u) || !((r[2] >> 29) & 1u)) return false;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long)hi << 32) | lo;
#endif
        if ((xcr0 & 0x6u) != 0x6u) return false;
        cpuid(7, 0);
        if (!((r[1] >> 5) & 1u) || r[0] < 1) return false;
        cpuid(7, 1);
        return (((r[0] >> 4) & 1u) != 0) && (((r[3] >> 4) & 1u) != 0);
    }();
    return ok;
}

template <int M>
NCX_IQ_I8_FN void rows_q80_m(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 272u;
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 272u;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const uint8_t* blk = sb + ib * 34;
                const float dw = h2f_avx2(iq_u16(blk));
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i dp = _mm256_dpbssd_epi32(_mm256_setzero_si256(), wv, xv);
                    accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * qx[m][s].d), _mm256_cvtepi32_ps(dp), accf[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

NCX_IQ_I8_FN static inline void dec_iq4xs_q4(const uint8_t* sb, int ib, __m256i lut, __m128i m0f, __m256i& q4, __m256i& sc32) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 8 + ib * 16));
    const __m128i lo = _mm_and_si128(raw, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    q4 = _mm256_shuffle_epi8(lut, nib);
    const uint8_t scl = sb[4 + (ib >> 1)];
    const uint16_t sch = iq_u16(sb + 2);
    const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4)) - 32;
    sc32 = _mm256_set1_epi32(ls);
}

NCX_IQ_I8_FN void rows_iq4xs_r2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* qx0, float* out0) {
    const size_t rowb = static_cast<size_t>(nsb) * 136u;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(iqtab::kvalues_iq4nl)));
    int i = 0;
    for (; i + 1 < nrows; i += 2) {
        const uint8_t* rowp0 = base + static_cast<size_t>(r0 + i) * rowb;
        const uint8_t* rowp1 = rowp0 + rowb;
        __m256 accf0 = _mm256_setzero_ps(), accf1 = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            const uint8_t nz = qx0[s].nz32;
            if (!nz) continue;
            const uint8_t* sb0 = rowp0 + static_cast<size_t>(s) * 136u;
            const uint8_t* sb1 = rowp1 + static_cast<size_t>(s) * 136u;
            _mm_prefetch(reinterpret_cast<const char*>(sb0 + 2048), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(sb1 + 2048), _MM_HINT_T0);
            __m256i acci0 = _mm256_setzero_si256(), acci1 = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                if (!(nz & static_cast<uint8_t>(1u << ib))) continue;
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0[s].qs + ib * 32));
                __m256i q40, sc0, q41, sc1;
                dec_iq4xs_q4(sb0, ib, lut, m0f, q40, sc0);
                dec_iq4xs_q4(sb1, ib, lut, m0f, q41, sc1);
                acci0 = _mm256_add_epi32(acci0, _mm256_mullo_epi32(_mm256_dpbssd_epi32(_mm256_setzero_si256(), q40, xv), sc0));
                acci1 = _mm256_add_epi32(acci1, _mm256_mullo_epi32(_mm256_dpbssd_epi32(_mm256_setzero_si256(), q41, xv), sc1));
            }
            const float xd = qx0[s].d;
            accf0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_avx2(iq_u16(sb0)) * xd), _mm256_cvtepi32_ps(acci0), accf0);
            accf1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_avx2(iq_u16(sb1)) * xd), _mm256_cvtepi32_ps(acci1), accf1);
        }
        out0[i + 0] = hsum8_ps(accf0);
        out0[i + 1] = hsum8_ps(accf1);
    }
    if (i < nrows) {
        const Q8KBlk* qp[1] = {qx0};
        float* op[1] = {out0 + i};
        iq_vnni::rows_iq_std_m_avx2<DC_IQ4_XS, 1>(base, nsb, r0 + i, 1, qp, op);
    }
}

template <int M>
NCX_IQ_I8_FN void dispatch_q80(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    rows_q80_m<M>(base, nsb, r0, nrows, qx, outs);
}

#undef NCX_IQ_I8_FN
}  // namespace iq_vnni_int8
}  // namespace
#endif
#endif

void quantize_q8k_avx2_buf(const float* x, int nsb, Q8KBlk* out) {
    if (nsb <= 0 || nsb > 32) return;
    quantize_q8k_avx2(x, nsb, out);
}

void rows_dot_iq_q8k_avx2(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs) {
    if (nsb <= 0 || nsb > 32) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        const Q8KBlk* qp[4]; float* op[4];
        for (int k = 0; k < mc; ++k) { qp[k] = qx[m0 + k]; op[k] = outs[m0 + k]; }
        switch (mc) {
            case 1: iq_plain::dispatch_iq_m_avx2<1>(code, base, nsb, r0, nrows, qp, op); break;
            case 2: iq_plain::dispatch_iq_m_avx2<2>(code, base, nsb, r0, nrows, qp, op); break;
            case 3: iq_plain::dispatch_iq_m_avx2<3>(code, base, nsb, r0, nrows, qp, op); break;
            default: iq_plain::dispatch_iq_m_avx2<4>(code, base, nsb, r0, nrows, qp, op); break;
        }
    }
}

void rows_dot_iq_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    alignas(64) Q8KBlk qx[32];
    quantize_q8k_avx2(x, nsb, qx);
    const Q8KBlk* qp[1] = {qx}; float* op[1] = {out};
    iq_plain::dispatch_iq_m_avx2<1>(code, base, nsb, r0, nrows, qp, op);
}

void rows_dot_iq_m_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        alignas(64) Q8KBlk qx[4][32]; const Q8KBlk* qp[4]; float* op[4];
        for (int k = 0; k < mc; ++k) { quantize_q8k_avx2(xs[m0 + k], nsb, qx[k]); qp[k] = qx[k]; op[k] = outs[m0 + k]; }
        rows_dot_iq_q8k_avx2(code, base, nsb, r0, nrows, qp, mc, op);
    }
}

#if defined(NCX_CPUX_HAVE_AVXVNNI)
void rows_dot_iq_q8k_avxvnni(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs) {
    if (nsb <= 0 || nsb > 32) return;
#if defined(NCX_IQ_HAVE_VNNI_INT8)
    const bool use_i8 = (code == DC_Q8_0 || code == DC_IQ4_XS) && iq_vnni_int8::cpu_avxvnni_int8_ok();
#endif
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        const Q8KBlk* qp[4]; float* op[4];
        for (int k = 0; k < mc; ++k) { qp[k] = qx[m0 + k]; op[k] = outs[m0 + k]; }
#if defined(NCX_IQ_HAVE_VNNI_INT8)
        if (use_i8 && (code == DC_Q8_0 || mc == 1)) {
            if (code == DC_IQ4_XS) {
                iq_vnni_int8::rows_iq4xs_r2(base, nsb, r0, nrows, qp[0], op[0]);
            } else {
                switch (mc) {
                    case 1: iq_vnni_int8::dispatch_q80<1>(base, nsb, r0, nrows, qp, op); break;
                    case 2: iq_vnni_int8::dispatch_q80<2>(base, nsb, r0, nrows, qp, op); break;
                    case 3: iq_vnni_int8::dispatch_q80<3>(base, nsb, r0, nrows, qp, op); break;
                    default: iq_vnni_int8::dispatch_q80<4>(base, nsb, r0, nrows, qp, op); break;
                }
            }
            continue;
        }
#endif
        switch (mc) {
            case 1: iq_vnni::dispatch_iq_m_avx2<1>(code, base, nsb, r0, nrows, qp, op); break;
            case 2: iq_vnni::dispatch_iq_m_avx2<2>(code, base, nsb, r0, nrows, qp, op); break;
            case 3: iq_vnni::dispatch_iq_m_avx2<3>(code, base, nsb, r0, nrows, qp, op); break;
            default: iq_vnni::dispatch_iq_m_avx2<4>(code, base, nsb, r0, nrows, qp, op); break;
        }
    }
}

void rows_dot_iq_avxvnni(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    alignas(64) Q8KBlk qx[32];
    quantize_q8k_avx2(x, nsb, qx);
    const Q8KBlk* qp[1] = {qx}; float* op[1] = {out};
#if defined(NCX_IQ_HAVE_VNNI_INT8)
    if ((code == DC_Q8_0 || code == DC_IQ4_XS) && iq_vnni_int8::cpu_avxvnni_int8_ok()) {
        if (code == DC_IQ4_XS) iq_vnni_int8::rows_iq4xs_r2(base, nsb, r0, nrows, qp[0], op[0]);
        else iq_vnni_int8::dispatch_q80<1>(base, nsb, r0, nrows, qp, op);
        return;
    }
#endif
    iq_vnni::dispatch_iq_m_avx2<1>(code, base, nsb, r0, nrows, qp, op);
}

void rows_dot_iq_m_avxvnni(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        alignas(64) Q8KBlk qx[4][32]; const Q8KBlk* qp[4]; float* op[4];
        for (int k = 0; k < mc; ++k) { quantize_q8k_avx2(xs[m0 + k], nsb, qx[k]); qp[k] = qx[k]; op[k] = outs[m0 + k]; }
        rows_dot_iq_q8k_avxvnni(code, base, nsb, r0, nrows, qp, mc, op);
    }
}
#endif

}  // namespace ncx::cpux
#endif  // !NCX_IQ_VNNI_PASS
