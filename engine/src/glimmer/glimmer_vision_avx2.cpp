// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_avx2.cpp
// Cleanroom AVX2 + FMA + F16C CPU Vision encoder microkernels (strictly isolated TU).

#include "glimmer_vision_kernels.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::vision_cpu {
namespace {

inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

inline float hmax256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_max_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_max_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

// Accurate cleanroom IEEE-754 range-reduced degree-6 polynomial expf (< 2e-7 relative error).
inline __m256 exp256_ps(__m256 x) noexcept {
    const __m256 x_lo = _mm256_set1_ps(-87.33654475f);
    const __m256 x_hi = _mm256_set1_ps(88.0f);
    const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, log2e),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    const __m256 under = _mm256_cmp_ps(x, x_lo, _CMP_LT_OQ);
    return _mm256_andnot_ps(under, res);
}

#define VISION_AVX2_KSTEP(AP, BP)                                        \
    do {                                                                 \
        const __m256 b0 = _mm256_load_ps((BP) + 0);                      \
        const __m256 b1 = _mm256_load_ps((BP) + 8);                      \
        __m256 a;                                                        \
        a = _mm256_broadcast_ss((AP) + 0);                               \
        c00 = _mm256_fmadd_ps(a, b0, c00);                               \
        c01 = _mm256_fmadd_ps(a, b1, c01);                               \
        a = _mm256_broadcast_ss((AP) + 1);                               \
        c10 = _mm256_fmadd_ps(a, b0, c10);                               \
        c11 = _mm256_fmadd_ps(a, b1, c11);                               \
        a = _mm256_broadcast_ss((AP) + 2);                               \
        c20 = _mm256_fmadd_ps(a, b0, c20);                               \
        c21 = _mm256_fmadd_ps(a, b1, c21);                               \
        a = _mm256_broadcast_ss((AP) + 3);                               \
        c30 = _mm256_fmadd_ps(a, b0, c30);                               \
        c31 = _mm256_fmadd_ps(a, b1, c31);                               \
        a = _mm256_broadcast_ss((AP) + 4);                               \
        c40 = _mm256_fmadd_ps(a, b0, c40);                               \
        c41 = _mm256_fmadd_ps(a, b1, c41);                               \
        a = _mm256_broadcast_ss((AP) + 5);                               \
        c50 = _mm256_fmadd_ps(a, b0, c50);                               \
        c51 = _mm256_fmadd_ps(a, b1, c51);                               \
    } while (0)

} // namespace

void gemm_ukernel_6x16_avx2(int kb,
                            const float* ap,
                            const float* bp,
                            float* c,
                            int ldc,
                            int mr_valid,
                            int nr_valid,
                            const float* bias,
                            bool accum) noexcept {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    const bool full_tile = (mr_valid == 6 && nr_valid == 16);

    if (full_tile && accum) {
        c00 = _mm256_loadu_ps(c + 0 * ldc + 0); c01 = _mm256_loadu_ps(c + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(c + 1 * ldc + 0); c11 = _mm256_loadu_ps(c + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(c + 2 * ldc + 0); c21 = _mm256_loadu_ps(c + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(c + 3 * ldc + 0); c31 = _mm256_loadu_ps(c + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(c + 4 * ldc + 0); c41 = _mm256_loadu_ps(c + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(c + 5 * ldc + 0); c51 = _mm256_loadu_ps(c + 5 * ldc + 8);
    } else if (full_tile && bias != nullptr) {
        const __m256 b0 = _mm256_loadu_ps(bias + 0);
        const __m256 b1 = _mm256_loadu_ps(bias + 8);
        c00 = b0; c01 = b1;
        c10 = b0; c11 = b1;
        c20 = b0; c21 = b1;
        c30 = b0; c31 = b1;
        c40 = b0; c41 = b1;
        c50 = b0; c51 = b1;
    } else {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    }

    int k = 0;
    for (; k + 3 < kb; k += 4) {
        VISION_AVX2_KSTEP(ap + 0,  bp + 0);
        VISION_AVX2_KSTEP(ap + 6,  bp + 16);
        VISION_AVX2_KSTEP(ap + 12, bp + 32);
        VISION_AVX2_KSTEP(ap + 18, bp + 48);
        ap += 24;
        bp += 64;
    }
    for (; k < kb; ++k) {
        VISION_AVX2_KSTEP(ap, bp);
        ap += 6;
        bp += 16;
    }

    if (full_tile) {
        _mm256_storeu_ps(c + 0 * ldc + 0, c00); _mm256_storeu_ps(c + 0 * ldc + 8, c01);
        _mm256_storeu_ps(c + 1 * ldc + 0, c10); _mm256_storeu_ps(c + 1 * ldc + 8, c11);
        _mm256_storeu_ps(c + 2 * ldc + 0, c20); _mm256_storeu_ps(c + 2 * ldc + 8, c21);
        _mm256_storeu_ps(c + 3 * ldc + 0, c30); _mm256_storeu_ps(c + 3 * ldc + 8, c31);
        _mm256_storeu_ps(c + 4 * ldc + 0, c40); _mm256_storeu_ps(c + 4 * ldc + 8, c41);
        _mm256_storeu_ps(c + 5 * ldc + 0, c50); _mm256_storeu_ps(c + 5 * ldc + 8, c51);
    } else {
        alignas(32) float tmp[6][16];
        _mm256_store_ps(tmp[0] + 0, c00); _mm256_store_ps(tmp[0] + 8, c01);
        _mm256_store_ps(tmp[1] + 0, c10); _mm256_store_ps(tmp[1] + 8, c11);
        _mm256_store_ps(tmp[2] + 0, c20); _mm256_store_ps(tmp[2] + 8, c21);
        _mm256_store_ps(tmp[3] + 0, c30); _mm256_store_ps(tmp[3] + 8, c31);
        _mm256_store_ps(tmp[4] + 0, c40); _mm256_store_ps(tmp[4] + 8, c41);
        _mm256_store_ps(tmp[5] + 0, c50); _mm256_store_ps(tmp[5] + 8, c51);
        if (accum) {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] += tmp[i][j];
            }
        } else if (bias != nullptr) {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] = tmp[i][j] + bias[j];
            }
        } else {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] = tmp[i][j];
            }
        }
    }
}

void gelu_f32_avx2(float* data, size_t n) noexcept {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 half      = _mm256_set1_ps(0.5f);
    const __m256 p_c       = _mm256_set1_ps(0.3275911f);
    const __m256 a1        = _mm256_set1_ps(0.254829592f);
    const __m256 a2        = _mm256_set1_ps(-0.284496736f);
    const __m256 a3        = _mm256_set1_ps(1.421413741f);
    const __m256 a4        = _mm256_set1_ps(-1.453152027f);
    const __m256 a5        = _mm256_set1_ps(1.061405429f);

    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 x = _mm256_loadu_ps(data + i);
        const __m256 z = _mm256_mul_ps(x, inv_sqrt2);
        const __m256 sgn = _mm256_and_ps(z, sign_mask);
        const __m256 az = _mm256_andnot_ps(sign_mask, z);
        const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p_c, az, one));
        __m256 poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);
        const __m256 neg_az2 = _mm256_xor_ps(_mm256_mul_ps(az, az), sign_mask);
        const __m256 erf_abs = _mm256_fnmadd_ps(poly, exp256_ps(neg_az2), one);
        const __m256 erf_z = _mm256_or_ps(erf_abs, sgn);
        const __m256 out = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf_z));
        _mm256_storeu_ps(data + i, out);
    }
    for (; i < n; ++i) {
        const float x = data[i];
        data[i] = 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
    }
}

void softmax_tile_avx2(float* scores,
                       float* o_acc,
                       float* m_row,
                       float* l_row,
                       int bq,
                       int bk,
                       int bk_stride,
                       int d_pad,
                       float scale) noexcept {
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int i = 0; i < bq; ++i) {
        float* sr = scores + static_cast<size_t>(i) * bk_stride;
        __m256 vmax = _mm256_set1_ps(-3.402823466e+38f);
        int j = 0;
        for (; j + 7 < bk; j += 8) {
            const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(sr + j), vscale);
            _mm256_storeu_ps(sr + j, s);
            vmax = _mm256_max_ps(vmax, s);
        }
        float row_max = hmax256_ps(vmax);
        for (; j < bk; ++j) {
            const float s = sr[j] * scale;
            sr[j] = s;
            if (s > row_max) row_max = s;
        }

        const float m_old = m_row[i];
        const float m_new = (row_max > m_old) ? row_max : m_old;
        if (m_old > -1e30f && m_new > m_old) {
            const float alpha = std::exp(m_old - m_new);
            l_row[i] *= alpha;
            const __m256 valpha = _mm256_set1_ps(alpha);
            float* orow = o_acc + static_cast<size_t>(i) * d_pad;
            int d = 0;
            for (; d + 7 < d_pad; d += 8) {
                _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_loadu_ps(orow + d), valpha));
            }
            for (; d < d_pad; ++d) orow[d] *= alpha;
        }
        m_row[i] = m_new;

        const __m256 vm = _mm256_set1_ps(m_new);
        __m256 vsum = _mm256_setzero_ps();
        j = 0;
        for (; j + 7 < bk; j += 8) {
            const __m256 p = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), vm));
            _mm256_storeu_ps(sr + j, p);
            vsum = _mm256_add_ps(vsum, p);
        }
        float row_sum = hsum256_ps(vsum);
        for (; j < bk; ++j) {
            const float p = std::exp(sr[j] - m_new);
            sr[j] = p;
            row_sum += p;
        }
        for (int pad = bk; pad < bk_stride; ++pad) sr[pad] = 0.0f;
        l_row[i] += row_sum;
    }
}

namespace {

// In-register 8x8 AVX2 float transpose: writes 8 rows of 8 contiguous floats at stride 16 into dst.
inline void transpose_8x8_stride16_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                      __m256 r4, __m256 r5, __m256 r6, __m256 r7,
                                      float* dst) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_storeu_ps(dst + 0 * 16, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * 16, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * 16, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * 16, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * 16, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * 16, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * 16, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * 16, _mm256_permute2f128_ps(s3, s7, 0x31));
}

inline __m256 load_bf16_8(const uint16_t* p) noexcept {
    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16));
}

inline __m256 load_f16_8(const uint16_t* p) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

} // namespace

void pack_bf16_panel_16_avx2(const uint16_t* w_base,
                             size_t row_stride_u16,
                             int nr_valid,
                             int kb,
                             float* bp_panel) noexcept {
    const int k8 = kb & ~7;
    int j = 0;
    for (; j + 8 <= nr_valid; j += 8) {
        const uint16_t* r[8];
        for (int i = 0; i < 8; ++i) r[i] = w_base + static_cast<size_t>(j + i) * row_stride_u16;
        for (int k = 0; k < k8; k += 8) {
            transpose_8x8_stride16_ps(load_bf16_8(r[0] + k), load_bf16_8(r[1] + k), load_bf16_8(r[2] + k), load_bf16_8(r[3] + k),
                                      load_bf16_8(r[4] + k), load_bf16_8(r[5] + k), load_bf16_8(r[6] + k), load_bf16_8(r[7] + k),
                                      bp_panel + static_cast<size_t>(k) * 16 + j);
        }
        for (int k = k8; k < kb; ++k) {
            for (int i = 0; i < 8; ++i) {
                const uint32_t bits = static_cast<uint32_t>(r[i][k]) << 16;
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(float));
                bp_panel[static_cast<size_t>(k) * 16 + j + i] = f;
            }
        }
    }
    alignas(32) float tmp[8];
    for (; j < nr_valid; ++j) {
        const uint16_t* row = w_base + static_cast<size_t>(j) * row_stride_u16;
        int k = 0;
        for (; k + 7 < kb; k += 8) {
            _mm256_store_ps(tmp, load_bf16_8(row + k));
            for (int t = 0; t < 8; ++t) bp_panel[static_cast<size_t>(k + t) * 16 + j] = tmp[t];
        }
        for (; k < kb; ++k) {
            const uint32_t bits = static_cast<uint32_t>(row[k]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            bp_panel[static_cast<size_t>(k) * 16 + j] = f;
        }
    }
    if (nr_valid < 16) {
        for (int k = 0; k < kb; ++k) {
            for (int c = nr_valid; c < 16; ++c) bp_panel[static_cast<size_t>(k) * 16 + c] = 0.0f;
        }
    }
}

void pack_f16_panel_16_avx2(const uint16_t* w_base,
                            size_t row_stride_u16,
                            int nr_valid,
                            int kb,
                            float* bp_panel) noexcept {
    const int k8 = kb & ~7;
    int j = 0;
    for (; j + 8 <= nr_valid; j += 8) {
        const uint16_t* r[8];
        for (int i = 0; i < 8; ++i) r[i] = w_base + static_cast<size_t>(j + i) * row_stride_u16;
        for (int k = 0; k < k8; k += 8) {
            transpose_8x8_stride16_ps(load_f16_8(r[0] + k), load_f16_8(r[1] + k), load_f16_8(r[2] + k), load_f16_8(r[3] + k),
                                      load_f16_8(r[4] + k), load_f16_8(r[5] + k), load_f16_8(r[6] + k), load_f16_8(r[7] + k),
                                      bp_panel + static_cast<size_t>(k) * 16 + j);
        }
        for (int k = k8; k < kb; ++k) {
            for (int i = 0; i < 8; ++i) {
                const __m128i h1 = _mm_cvtsi32_si128(static_cast<int>(r[i][k]));
                bp_panel[static_cast<size_t>(k) * 16 + j + i] = _mm_cvtss_f32(_mm_cvtph_ps(h1));
            }
        }
    }
    alignas(32) float tmp[8];
    for (; j < nr_valid; ++j) {
        const uint16_t* row = w_base + static_cast<size_t>(j) * row_stride_u16;
        int k = 0;
        for (; k + 7 < kb; k += 8) {
            _mm256_store_ps(tmp, load_f16_8(row + k));
            for (int t = 0; t < 8; ++t) bp_panel[static_cast<size_t>(k + t) * 16 + j] = tmp[t];
        }
        for (; k < kb; ++k) {
            const __m128i h1 = _mm_cvtsi32_si128(static_cast<int>(row[k]));
            bp_panel[static_cast<size_t>(k) * 16 + j] = _mm_cvtss_f32(_mm_cvtph_ps(h1));
        }
    }
    if (nr_valid < 16) {
        for (int k = 0; k < kb; ++k) {
            for (int c = nr_valid; c < 16; ++c) bp_panel[static_cast<size_t>(k) * 16 + c] = 0.0f;
        }
    }
}

} // namespace strata::glimmer::vision_cpu

#endif // defined(__x86_64__) || defined(_M_X64)
