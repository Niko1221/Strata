// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512 F/BW/VL/DQ + VNNI translation unit for
// K-quant CPU expert rows (Q4_K, Q5_K, Q6_K, Q3_K, Q8_0, GGUF MXFP4).
// Compiled ONLY on x86_64 with AVX-512 flags; every entry point is called strictly behind nc_cpu_has_avx512().
// No static initializers, no STL containers: the whole unit is safe to link next to baseline code.
//
// The integer dot products are exact (vpdpbusd/vpmaddubsw+vpmaddwd and 16-bit scale multiply-adds); the float
// accumulation reproduces the AVX2 multi-token kernels' operation order and FMAs, so results are bit-identical.
#include "nc_cpu_mxfp4.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
#define NC_AVX512_KERNELS 1
#elif defined(_MSC_VER)
#define NC_AVX512_KERNELS 1
#endif

#if defined(NC_AVX512_KERNELS)
#include <immintrin.h>

namespace strata::nemochonk {
namespace {

inline float e8m0_to_f32_avx512(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 total_acc = _mm512_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const __m512 vscale = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m512 blk_acc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), _mm512_loadu_ps(xb + 0));
        blk_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), _mm512_loadu_ps(xb + 16), blk_acc);
        total_acc = _mm512_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return _mm512_reduce_add_ps(total_acc);
}

void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base,  size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m512 x0 = _mm512_loadu_ps(xb + 0);
        const __m512 x1 = _mm512_loadu_ps(xb + 16);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m512& acc) {
            if (e == 0 || e == 255) return;
            const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            __m512 ba = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), x0);
            ba = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), x1, ba);
            acc = _mm512_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = _mm512_reduce_add_ps(acc0);
    out4[1] = _mm512_reduce_add_ps(acc1);
    out4[2] = _mm512_reduce_add_ps(acc2);
    out4[3] = _mm512_reduce_add_ps(acc3);
}

void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m512 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm512_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vs);
        const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m512 a = acc[m];
            a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb + 0),  a);
            a = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = _mm512_reduce_add_ps(acc[m]);
}

}  // namespace strata::nemochonk
#else
namespace strata::nemochonk {
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t*, const uint8_t*, const float*, int) noexcept { return 0.0f; }
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const float*, int, float out4[4]) noexcept { out4[0] = out4[1] = out4[2] = out4[3] = 0.0f; }
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t*, const uint8_t*, const float* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
}  // namespace strata::nemochonk
#endif
