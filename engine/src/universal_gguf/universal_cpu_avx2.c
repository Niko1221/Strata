// engine/src/universal_gguf/universal_cpu_avx2.c
// Pure C11 x86_64 AVX2 + FMA + F16C kernels (compiled in its own TU with AVX2 flags,
// only entered via runtime CPUID dispatch in universal_cpu_isa.c).
#include "universal_cpu_isa.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

float strata_dot_f32_avx2(const float* a, const float* b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 31 < n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 7 < n; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    }
    float res = hsum256_ps(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

void strata_axpy_f32_avx2(float* y, const float* x, float alpha, int64_t n) {
    __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vx, va, vy));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

float strata_vec_dot_f16_avx2(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i h0 = _mm_loadu_si128((const __m128i*)(w + i));
        __m128i h1 = _mm_loadu_si128((const __m128i*)(w + i + 8));
        s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(x + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(x + i + 8), s1);
    }
    float res = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) res += strata_fp16_to_f32_c(w[i]) * x[i];
    return res;
}

float strata_vec_dot_bf16_avx2(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i b0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i)));
        __m256i b1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(b0, 16));
        __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(b1, 16));
        s0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i),     s0);
        s1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), s1);
    }
    float res = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) res += strata_bf16_to_f32_c(w[i]) * x[i];
    return res;
}

float strata_vec_dot_q8_0_avx2(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    __m256 total = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 34, 2);
        const __m256 vd = _mm256_set1_ps(strata_fp16_to_f32_c(dh));
        const int8_t* qs = (const int8_t*)(p + b * 34 + 2);
        const float* xb = x + b * 32;

        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs +  0))));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs +  8))));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16))));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 24))));

        __m256 acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xb +  0));
        acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb +  8), acc);
        acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), acc);
        acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), acc);
        total = _mm256_fmadd_ps(vd, acc, total);
    }
    return hsum256_ps(total);
}

float strata_vec_dot_q4_0_avx2(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias_8  = _mm_set1_epi8(8);
    __m256 total = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 18, 2);
        const __m256 vd = _mm256_set1_ps(strata_fp16_to_f32_c(dh));
        const __m128i raw = _mm_loadu_si128((const __m128i*)(p + b * 18 + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias_8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias_8);
        const float* xb = x + b * 32;

        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

        __m256 acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xb +  0));
        acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb +  8), acc);
        acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), acc);
        acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), acc);
        total = _mm256_fmadd_ps(vd, acc, total);
    }
    return hsum256_ps(total);
}
#endif
