// engine/src/nemochonk/nc_cpu_mxfp4_avxvnni.cpp - Isolated AVX-VNNI translation unit for fast MXFP4 Q8_0 GEMV.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c -mavxvnni.
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avxvnni()).
#include "nc_cpu_mxfp4.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__AVXVNNI__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && defined(__AVXVNNI__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_vnni(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float e8m0_half_vnni(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return 0.5f * f;
}

}  // namespace
#endif

void nc_mxfp4_gemv_4rows_q8_avxvnni_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base,  size_t scale_stride,
                                         const NcActQ8Deint* xa, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && defined(__AVXVNNI__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m256i lut_w = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = p0 + packed_stride;
    const uint8_t* p2 = p1 + packed_stride;
    const uint8_t* p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = s0 + scale_stride;
    const uint8_t* s2 = s1 + scale_stride;
    const uint8_t* s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xa[b].qs));
        const float xd = xa[b].d;
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0 || e == 255) return;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
            const __m256i w = _mm256_shuffle_epi8(lut_w, idx);
            const __m256i mag = _mm256_abs_epi8(w);
            const __m256i dot = _mm256_dpbusd_epi32(zero, mag, _mm256_sign_epi8(aq, w));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(xd * e8m0_half_vnni(e)), acc);
        };
        do_row(p0, s0[b], acc0);
        do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2);
        do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_vnni(acc0);
    out4[1] = hsum256_ps_vnni(acc1);
    out4[2] = hsum256_ps_vnni(acc2);
    out4[3] = hsum256_ps_vnni(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)xa; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_q8_avxvnni_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                            const NcActQ8Deint* const* xa_ptrs, int cnt, int K,
                                            float* out_m) noexcept {
#if defined(__AVX2__) && defined(__AVXVNNI__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m256i lut_w = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const float hs = e8m0_half_vnni(e);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
        const __m256i w = _mm256_shuffle_epi8(lut_w, idx);
        const __m256i mag = _mm256_abs_epi8(w);
        for (int m = 0; m < cnt; ++m) {
            const NcActQ8Deint& xb = xa_ptrs[m][b];
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            const __m256i dot = _mm256_dpbusd_epi32(zero, mag, _mm256_sign_epi8(aq, w));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(hs * xb.d), acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_vnni(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)xa_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

}  // namespace strata::nemochonk
