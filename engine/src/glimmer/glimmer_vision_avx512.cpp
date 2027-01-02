// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_avx512.cpp
// Cleanroom AVX-512F/BW/VL/DQ + FMA + F16C CPU Vision encoder microkernels (strictly isolated TU).

#include "glimmer_vision_kernels.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::vision_cpu {
namespace {

// Accurate cleanroom IEEE-754 range-reduced degree-6 polynomial expf (< 2e-7 relative error).
inline __m512 exp512_ps(__m512 x) noexcept {
    const __m512 x_lo = _mm512_set1_ps(-87.33654475f);
    const __m512 x_hi = _mm512_set1_ps(88.0f);
    const __m512 xc = _mm512_min_ps(_mm512_max_ps(x, x_lo), x_hi);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(xc, log2e),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm512_fnmadd_ps(kf, ln2_lo, r);

    __m512 p = _mm512_set1_ps(1.3888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3333338e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666668e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000000e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    const __m512i ki = _mm512_cvtps_epi32(kf);
    const __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    const __m512 res = _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits));
    const __mmask16 keep = _mm512_cmp_ps_mask(x, x_lo, _CMP_GE_OQ);
    return _mm512_maskz_mov_ps(keep, res);
}

#define VISION_AVX512_KSTEP(AP, BP)                                      \
    do {                                                                 \
        const __m512 b0 = _mm512_load_ps((BP) + 0);                      \
        const __m512 b1 = _mm512_load_ps((BP) + 16);                     \
        __m512 a;                                                        \
        a = _mm512_set1_ps((AP)[0]);                                     \
        c00 = _mm512_fmadd_ps(a, b0, c00);                               \
        c01 = _mm512_fmadd_ps(a, b1, c01);                               \
        a = _mm512_set1_ps((AP)[1]);                                     \
        c10 = _mm512_fmadd_ps(a, b0, c10);                               \
        c11 = _mm512_fmadd_ps(a, b1, c11);                               \
        a = _mm512_set1_ps((AP)[2]);                                     \
        c20 = _mm512_fmadd_ps(a, b0, c20);                               \
        c21 = _mm512_fmadd_ps(a, b1, c21);                               \
        a = _mm512_set1_ps((AP)[3]);                                     \
        c30 = _mm512_fmadd_ps(a, b0, c30);                               \
        c31 = _mm512_fmadd_ps(a, b1, c31);                               \
        a = _mm512_set1_ps((AP)[4]);                                     \
        c40 = _mm512_fmadd_ps(a, b0, c40);                               \
        c41 = _mm512_fmadd_ps(a, b1, c41);                               \
        a = _mm512_set1_ps((AP)[5]);                                     \
        c50 = _mm512_fmadd_ps(a, b0, c50);                               \
        c51 = _mm512_fmadd_ps(a, b1, c51);                               \
        a = _mm512_set1_ps((AP)[6]);                                     \
        c60 = _mm512_fmadd_ps(a, b0, c60);                               \
        c61 = _mm512_fmadd_ps(a, b1, c61);                               \
        a = _mm512_set1_ps((AP)[7]);                                     \
        c70 = _mm512_fmadd_ps(a, b0, c70);                               \
        c71 = _mm512_fmadd_ps(a, b1, c71);                               \
    } while (0)

} // namespace

void gemm_ukernel_8x32_avx512(int kb,
                              const float* ap,
                              const float* bp,
                              float* c,
                              int ldc,
                              int mr_valid,
                              int nr_valid,
                              const float* bias,
                              bool accum) noexcept {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
    const bool full_tile = (mr_valid == 8 && nr_valid == 32);

    if (full_tile && accum) {
        c00 = _mm512_loadu_ps(c + 0 * ldc + 0); c01 = _mm512_loadu_ps(c + 0 * ldc + 16);
        c10 = _mm512_loadu_ps(c + 1 * ldc + 0); c11 = _mm512_loadu_ps(c + 1 * ldc + 16);
        c20 = _mm512_loadu_ps(c + 2 * ldc + 0); c21 = _mm512_loadu_ps(c + 2 * ldc + 16);
        c30 = _mm512_loadu_ps(c + 3 * ldc + 0); c31 = _mm512_loadu_ps(c + 3 * ldc + 16);
        c40 = _mm512_loadu_ps(c + 4 * ldc + 0); c41 = _mm512_loadu_ps(c + 4 * ldc + 16);
        c50 = _mm512_loadu_ps(c + 5 * ldc + 0); c51 = _mm512_loadu_ps(c + 5 * ldc + 16);
        c60 = _mm512_loadu_ps(c + 6 * ldc + 0); c61 = _mm512_loadu_ps(c + 6 * ldc + 16);
        c70 = _mm512_loadu_ps(c + 7 * ldc + 0); c71 = _mm512_loadu_ps(c + 7 * ldc + 16);
    } else if (full_tile && bias != nullptr) {
        const __m512 b0 = _mm512_loadu_ps(bias + 0);
        const __m512 b1 = _mm512_loadu_ps(bias + 16);
        c00 = b0; c01 = b1; c10 = b0; c11 = b1;
        c20 = b0; c21 = b1; c30 = b0; c31 = b1;
        c40 = b0; c41 = b1; c50 = b0; c51 = b1;
        c60 = b0; c61 = b1; c70 = b0; c71 = b1;
    } else {
        c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
        c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
        c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
        c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
        c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
        c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
        c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
    }

    int k = 0;
    for (; k + 3 < kb; k += 4) {
        VISION_AVX512_KSTEP(ap + 0,  bp + 0);
        VISION_AVX512_KSTEP(ap + 8,  bp + 32);
        VISION_AVX512_KSTEP(ap + 16, bp + 64);
        VISION_AVX512_KSTEP(ap + 24, bp + 96);
        ap += 32;
        bp += 128;
    }
    for (; k < kb; ++k) {
        VISION_AVX512_KSTEP(ap, bp);
        ap += 8;
        bp += 32;
    }

    if (full_tile) {
        _mm512_storeu_ps(c + 0 * ldc + 0, c00); _mm512_storeu_ps(c + 0 * ldc + 16, c01);
        _mm512_storeu_ps(c + 1 * ldc + 0, c10); _mm512_storeu_ps(c + 1 * ldc + 16, c11);
        _mm512_storeu_ps(c + 2 * ldc + 0, c20); _mm512_storeu_ps(c + 2 * ldc + 16, c21);
        _mm512_storeu_ps(c + 3 * ldc + 0, c30); _mm512_storeu_ps(c + 3 * ldc + 16, c31);
        _mm512_storeu_ps(c + 4 * ldc + 0, c40); _mm512_storeu_ps(c + 4 * ldc + 16, c41);
        _mm512_storeu_ps(c + 5 * ldc + 0, c50); _mm512_storeu_ps(c + 5 * ldc + 16, c51);
        _mm512_storeu_ps(c + 6 * ldc + 0, c60); _mm512_storeu_ps(c + 6 * ldc + 16, c61);
        _mm512_storeu_ps(c + 7 * ldc + 0, c70); _mm512_storeu_ps(c + 7 * ldc + 16, c71);
    } else {
        alignas(64) float tmp[8][32];
        _mm512_store_ps(tmp[0] + 0, c00); _mm512_store_ps(tmp[0] + 16, c01);
        _mm512_store_ps(tmp[1] + 0, c10); _mm512_store_ps(tmp[1] + 16, c11);
        _mm512_store_ps(tmp[2] + 0, c20); _mm512_store_ps(tmp[2] + 16, c21);
        _mm512_store_ps(tmp[3] + 0, c30); _mm512_store_ps(tmp[3] + 16, c31);
        _mm512_store_ps(tmp[4] + 0, c40); _mm512_store_ps(tmp[4] + 16, c41);
        _mm512_store_ps(tmp[5] + 0, c50); _mm512_store_ps(tmp[5] + 16, c51);
        _mm512_store_ps(tmp[6] + 0, c60); _mm512_store_ps(tmp[6] + 16, c61);
        _mm512_store_ps(tmp[7] + 0, c70); _mm512_store_ps(tmp[7] + 16, c71);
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

void gelu_f32_avx512(float* data, size_t n) noexcept {
    const __m512 inv_sqrt2 = _mm512_set1_ps(0.70710678118654752440f);
    const __m512i sign_i   = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512i abs_i    = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 one       = _mm512_set1_ps(1.0f);
    const __m512 half      = _mm512_set1_ps(0.5f);
    const __m512 p_c       = _mm512_set1_ps(0.3275911f);
    const __m512 a1        = _mm512_set1_ps(0.254829592f);
    const __m512 a2        = _mm512_set1_ps(-0.284496736f);
    const __m512 a3        = _mm512_set1_ps(1.421413741f);
    const __m512 a4        = _mm512_set1_ps(-1.453152027f);
    const __m512 a5        = _mm512_set1_ps(1.061405429f);

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 x = _mm512_loadu_ps(data + i);
        const __m512 z = _mm512_mul_ps(x, inv_sqrt2);
        const __m512i zi = _mm512_castps_si512(z);
        const __m512i sgn = _mm512_and_si512(zi, sign_i);
        const __m512 az = _mm512_castsi512_ps(_mm512_and_si512(zi, abs_i));
        const __m512 t = _mm512_div_ps(one, _mm512_fmadd_ps(p_c, az, one));
        __m512 poly = _mm512_fmadd_ps(a5, t, a4);
        poly = _mm512_fmadd_ps(poly, t, a3);
        poly = _mm512_fmadd_ps(poly, t, a2);
        poly = _mm512_fmadd_ps(poly, t, a1);
        poly = _mm512_mul_ps(poly, t);
        const __m512 neg_az2 = _mm512_castsi512_ps(
            _mm512_xor_si512(_mm512_castps_si512(_mm512_mul_ps(az, az)), sign_i));
        const __m512 erf_abs = _mm512_fnmadd_ps(poly, exp512_ps(neg_az2), one);
        const __m512 erf_z = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(erf_abs), sgn));
        const __m512 out = _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, erf_z));
        _mm512_storeu_ps(data + i, out);
    }
    for (; i < n; ++i) {
        const float x = data[i];
        data[i] = 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
    }
}

void softmax_tile_avx512(float* scores,
                         float* o_acc,
                         float* m_row,
                         float* l_row,
                         int bq,
                         int bk,
                         int bk_stride,
                         int d_pad,
                         float scale) noexcept {
    const __m512 vscale = _mm512_set1_ps(scale);
    for (int i = 0; i < bq; ++i) {
        float* sr = scores + static_cast<size_t>(i) * bk_stride;
        __m512 vmax = _mm512_set1_ps(-3.402823466e+38f);
        int j = 0;
        for (; j + 15 < bk; j += 16) {
            const __m512 s = _mm512_mul_ps(_mm512_loadu_ps(sr + j), vscale);
            _mm512_storeu_ps(sr + j, s);
            vmax = _mm512_max_ps(vmax, s);
        }
        float row_max = _mm512_reduce_max_ps(vmax);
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
            const __m512 valpha = _mm512_set1_ps(alpha);
            float* orow = o_acc + static_cast<size_t>(i) * d_pad;
            int d = 0;
            for (; d + 15 < d_pad; d += 16) {
                _mm512_storeu_ps(orow + d, _mm512_mul_ps(_mm512_loadu_ps(orow + d), valpha));
            }
            for (; d < d_pad; ++d) orow[d] *= alpha;
        }
        m_row[i] = m_new;

        const __m512 vm = _mm512_set1_ps(m_new);
        __m512 vsum = _mm512_setzero_ps();
        j = 0;
        for (; j + 15 < bk; j += 16) {
            const __m512 p = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(sr + j), vm));
            _mm512_storeu_ps(sr + j, p);
            vsum = _mm512_add_ps(vsum, p);
        }
        float row_sum = _mm512_reduce_add_ps(vsum);
        for (; j < bk; ++j) {
            const float p = std::exp(sr[j] - m_new);
            sr[j] = p;
            row_sum += p;
        }
        for (int pad = bk; pad < bk_stride; ++pad) sr[pad] = 0.0f;
        l_row[i] += row_sum;
    }
}

void pack_bf16_panel_32_avx512(const uint16_t* w_base,
                               size_t row_stride_u16,
                               int nr_valid,
                               int kb,
                               float* bp_panel) noexcept {
    alignas(64) float tmp[16];
    for (int j = 0; j < nr_valid; ++j) {
        const uint16_t* row = w_base + static_cast<size_t>(j) * row_stride_u16;
        int k = 0;
        for (; k + 15 < kb; k += 16) {
            const __m256i b16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            const __m512i f32i = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16);
            _mm512_store_ps(tmp, _mm512_castsi512_ps(f32i));
            for (int t = 0; t < 16; ++t) bp_panel[(k + t) * 32 + j] = tmp[t];
        }
        for (; k < kb; ++k) {
            const uint32_t bits = static_cast<uint32_t>(row[k]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            bp_panel[k * 32 + j] = f;
        }
    }
    if (nr_valid < 32) {
        for (int k = 0; k < kb; ++k) {
            for (int j = nr_valid; j < 32; ++j) bp_panel[k * 32 + j] = 0.0f;
        }
    }
}

void pack_f16_panel_32_avx512(const uint16_t* w_base,
                              size_t row_stride_u16,
                              int nr_valid,
                              int kb,
                              float* bp_panel) noexcept {
    alignas(64) float tmp[16];
    for (int j = 0; j < nr_valid; ++j) {
        const uint16_t* row = w_base + static_cast<size_t>(j) * row_stride_u16;
        int k = 0;
        for (; k + 15 < kb; k += 16) {
            const __m256i h16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            _mm512_store_ps(tmp, _mm512_cvtph_ps(h16));
            for (int t = 0; t < 16; ++t) bp_panel[(k + t) * 32 + j] = tmp[t];
        }
        for (; k < kb; ++k) {
            const __m128i h1 = _mm_cvtsi32_si128(static_cast<int>(row[k]));
            bp_panel[k * 32 + j] = _mm_cvtss_f32(_mm_cvtph_ps(h1));
        }
    }
    if (nr_valid < 32) {
        for (int k = 0; k < kb; ++k) {
            for (int j = nr_valid; j < 32; ++j) bp_panel[k * 32 + j] = 0.0f;
        }
    }
}

} // namespace strata::glimmer::vision_cpu

#endif // defined(__x86_64__) || defined(_M_X64)
