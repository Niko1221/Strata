// engine/src/universal_gguf/universal_cpu_avx512.c
// Pure C11 x86_64 AVX-512F + AVX-512BW + AVX-512VL + F16C kernels (compiled in its own TU,
// only entered via runtime CPUID + XGETBV dispatch in universal_cpu_isa.c).
#include "universal_cpu_isa.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

float strata_dot_f32_avx512(const float* a, const float* b, int64_t n) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 63 < n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i +  0), _mm512_loadu_ps(b + i +  0), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    __m512 sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    for (; i + 15 < n; i += 16) {
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum);
    }
    float res = _mm512_reduce_add_ps(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

void strata_axpy_f32_avx512(float* y, const float* x, float alpha, int64_t n) {
    __m512 va = _mm512_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 vy = _mm512_loadu_ps(y + i);
        __m512 vx = _mm512_loadu_ps(x + i);
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(vx, va, vy));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

float strata_vec_dot_f16_avx512(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i h0 = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i h1 = _mm256_loadu_si256((const __m256i*)(w + i + 16));
        s0 = _mm512_fmadd_ps(_mm512_cvtph_ps(h0), _mm512_loadu_ps(x + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtph_ps(h1), _mm512_loadu_ps(x + i + 16), s1);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) res += strata_fp16_to_f32_c(w[i]) * x[i];
    return res;
}

float strata_vec_dot_bf16_avx512(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 31 < n; i += 32) {
        __m512i b0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + i)));
        __m512i b1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + i + 16)));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(b0, 16));
        __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(b1, 16));
        s0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(x + i),      s0);
        s1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + i + 16), s1);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) res += strata_bf16_to_f32_c(w[i]) * x[i];
    return res;
}

float strata_vec_dot_q8_0_avx512(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    __m512 total = _mm512_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 34, 2);
        const __m512 vd = _mm512_set1_ps(strata_fp16_to_f32_c(dh));
        const int8_t* qs = (const int8_t*)(p + b * 34 + 2);
        const float* xb = x + b * 32;

        __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs +  0))));
        __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16))));
        __m512 acc = _mm512_fmadd_ps(q1, _mm512_loadu_ps(xb + 16),
                     _mm512_mul_ps(q0, _mm512_loadu_ps(xb + 0)));
        total = _mm512_fmadd_ps(vd, acc, total);
    }
    return _mm512_reduce_add_ps(total);
}

float strata_vec_dot_q4_0_avx512(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);
    __m512 total = _mm512_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 18, 2);
        const __m512 vd = _mm512_set1_ps(strata_fp16_to_f32_c(dh));
        const __m128i raw = _mm_loadu_si128((const __m128i*)(p + b * 18 + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias_8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias_8);
        const float* xb = x + b * 32;

        __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
        __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
        __m512 acc = _mm512_fmadd_ps(q1, _mm512_loadu_ps(xb + 16),
                     _mm512_mul_ps(q0, _mm512_loadu_ps(xb + 0)));
        total = _mm512_fmadd_ps(vd, acc, total);
    }
    return _mm512_reduce_add_ps(total);
}
#endif
