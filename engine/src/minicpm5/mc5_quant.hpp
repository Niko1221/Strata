// mc5_quant.hpp — Minimal GGML-compatible dequantizers & dot products for MiniCPM5.
// Supports the v1 minimum set: F32, F16, BF16, Q8_0, Q4_K, Q6_K (covering Q4_K_M GGUFs).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define MC5_CAN_AVX2 1
#include <immintrin.h>
#else
#define MC5_CAN_AVX2 0
#endif

namespace strata::mc5 {

// GGML tensor type IDs
enum GgmlType : uint32_t {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q8_0 = 8,
    GGML_Q4_K = 12,
    GGML_Q6_K = 14,
    GGML_BF16 = 30,
};

inline bool is_supported_type(uint32_t t) noexcept {
    return t == GGML_F32 || t == GGML_F16 || t == GGML_BF16 ||
           t == GGML_Q8_0 || t == GGML_Q4_K || t == GGML_Q6_K;
}

inline const char* type_name(uint32_t t) noexcept {
    switch (t) {
        case GGML_F32: return "F32";
        case GGML_F16: return "F16";
        case GGML_BF16: return "BF16";
        case GGML_Q8_0: return "Q8_0";
        case GGML_Q4_K: return "Q4_K";
        case GGML_Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

inline size_t row_bytes(uint32_t t, size_t n_cols) noexcept {
    switch (t) {
        case GGML_F32: return n_cols * 4;
        case GGML_F16: return n_cols * 2;
        case GGML_BF16: return n_cols * 2;
        case GGML_Q8_0: return (n_cols / 32) * 34;   // 2B f16 d + 32B int8
        case GGML_Q4_K: return (n_cols / 256) * 144; // 4B (d,dmin) + 12B scales + 128B qs
        case GGML_Q6_K: return (n_cols / 256) * 210; // 128B ql + 64B qh + 16B scales + 2B f16 d
        default: return 0;
    }
}

// IEEE-754 half <-> float (portable, zero deps)
inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t fp32_to_fp16(float x) noexcept {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t f = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t fp32_to_bf16(float x) noexcept {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    const uint32_t rounding = 0x7FFFu + ((f >> 16) & 1u);
    return (uint16_t)((f + rounding) >> 16);
}

inline uint16_t read_u16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Dequantize a single row of `n_cols` elements into `dst` (float[n_cols]).
inline bool dequant_row(const uint8_t* src, uint32_t type, size_t n_cols, float* dst) noexcept {
    switch (type) {
        case GGML_F32:
            std::memcpy(dst, src, n_cols * 4);
            return true;
        case GGML_F16:
            for (size_t i = 0; i < n_cols; ++i)
                dst[i] = fp16_to_fp32(read_u16(src + i * 2));
            return true;
        case GGML_BF16:
            for (size_t i = 0; i < n_cols; ++i)
                dst[i] = bf16_to_fp32(read_u16(src + i * 2));
            return true;
        case GGML_Q8_0: {
            if (n_cols % 32 != 0) return false;
            const size_t nb = n_cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                const float d = fp16_to_fp32(read_u16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int i = 0; i < 32; ++i)
                    dst[b * 32 + i] = d * (float)qs[i];
            }
            return true;
        }
        case GGML_Q4_K: {
            if (n_cols % 256 != 0) return false;
            const size_t nb = n_cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144;
                const float d = fp16_to_fp32(read_u16(blk));
                const float dmin = fp16_to_fp32(read_u16(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                float* y = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * (float)sc;
                    const float m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * (float)sc;
                    const float m2 = dmin * (float)m;
                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) y[j + l] = d1 * (float)(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (float)(q[l] >> 4) - m2;
                    is += 2;
                }
            }
            return true;
        }
        case GGML_Q6_K: {
            if (n_cols % 256 != 0) return false;
            const size_t nb = n_cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = fp16_to_fp32(read_u16(blk + 208));
                float* y = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    const int is_base = n / 16;
                    const uint8_t* ql_n = ql + (n / 2);
                    const uint8_t* qh_n = qh + (n / 4);
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t)((ql_n[l + 0] & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql_n[l + 0] >> 4) | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                        y[n + l + 0] = d * (float)sc[is_base + is + 0] * (float)q1;
                        y[n + l + 32] = d * (float)sc[is_base + is + 2] * (float)q2;
                        y[n + l + 64] = d * (float)sc[is_base + is + 4] * (float)q3;
                        y[n + l + 96] = d * (float)sc[is_base + is + 6] * (float)q4;
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

#if MC5_CAN_AVX2
namespace avx2_detail {

inline bool has_avx2_fma_f16c() noexcept {
    static const bool ok = __builtin_cpu_supports("avx2") &&
                           __builtin_cpu_supports("fma") &&
                           __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx2,fma,f16c")))
inline float hsum_m256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_f32_avx2(const float* w, size_t n_cols, const float* x) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n_cols; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n_cols; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum_m256(_mm256_add_ps(acc0, acc1));
    for (; i < n_cols; ++i) sum += w[i] * x[i];
    return sum;
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_f16_avx2(const uint8_t* src, size_t n_cols, const float* x) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n_cols; i += 16) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2)));
        const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (i + 8) * 2)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n_cols; i += 8) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum_m256(_mm256_add_ps(acc0, acc1));
    for (; i < n_cols; ++i) sum += fp16_to_fp32(read_u16(src + i * 2)) * x[i];
    return sum;
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_bf16_avx2(const uint8_t* src, size_t n_cols, const float* x) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n_cols; i += 16) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2))), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (i + 8) * 2))), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n_cols; i += 8) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2))), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum_m256(_mm256_add_ps(acc0, acc1));
    for (; i < n_cols; ++i) sum += bf16_to_fp32(read_u16(src + i * 2)) * x[i];
    return sum;
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_q8_0_avx2(const uint8_t* src, size_t n_cols, const float* x) noexcept {
    const size_t nb = n_cols / 32;
    __m256 sum_vec = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        const float d = _cvtsh_ss(read_u16(blk));
        const uint8_t* qs = blk + 2;
        const float* xb = x + b * 32;
        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0))));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
        const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
        __m256 acc0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        __m256 acc1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xb + 8));
        acc0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), acc0);
        acc1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), acc1);
        sum_vec = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(acc0, acc1), sum_vec);
    }
    return hsum_m256(sum_vec);
}

__attribute__((target("avx2,fma,f16c")))
inline void dot_q8_0_pair_avx2(const uint8_t* src0, const uint8_t* src1, size_t n_cols, const float* x,
                               float& out0, float& out1) noexcept {
    const size_t nb = n_cols / 32;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* b0 = src0 + b * 34;
        const uint8_t* b1 = src1 + b * 34;
        const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(read_u16(b0)));
        const __m256 vd1 = _mm256_set1_ps(_cvtsh_ss(read_u16(b1)));
        const float* xb = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0);
        const __m256 x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);

        const uint8_t* qs0 = b0 + 2;
        __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs0 + 0)))), x0);
        __m256 a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs0 + 8)))), x1);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs0 + 16)))), x2, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs0 + 24)))), x3, a1);
        sum0 = _mm256_fmadd_ps(vd0, _mm256_add_ps(a0, a1), sum0);

        const uint8_t* qs1 = b1 + 2;
        __m256 c0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs1 + 0)))), x0);
        __m256 c1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs1 + 8)))), x1);
        c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs1 + 16)))), x2, c0);
        c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs1 + 24)))), x3, c1);
        sum1 = _mm256_fmadd_ps(vd1, _mm256_add_ps(c0, c1), sum1);
    }
    out0 = hsum_m256(sum0);
    out1 = hsum_m256(sum1);
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_q4_k_avx2(const uint8_t* src, size_t n_cols, const float* x) noexcept {
    const size_t nb = n_cols / 256;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 sum_vec = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 144;
        const float d = _cvtsh_ss(read_u16(blk));
        const float dmin = _cvtsh_ss(read_u16(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, sc, m);
            const __m256 vd1 = _mm256_set1_ps(d * (float)sc);
            const __m256 vm1 = _mm256_set1_ps(dmin * (float)m);
            get_scale_min_k4(is + 1, scales, sc, m);
            const __m256 vd2 = _mm256_set1_ps(d * (float)sc);
            const __m256 vm2 = _mm256_set1_ps(dmin * (float)m);
            const uint8_t* q = qs + (j / 2);

            __m256 s1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
            for (int half = 0; half < 2; ++half) {
                const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + half * 16));
                const __m128i qlo = _mm_and_si128(qbytes, mask0f);
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask0f);
                const int off = j + half * 16;
                const __m256 xlo0 = _mm256_loadu_ps(xb + off + 0);
                const __m256 xlo1 = _mm256_loadu_ps(xb + off + 8);
                const __m256 xhi0 = _mm256_loadu_ps(xb + off + 32 + 0);
                const __m256 xhi1 = _mm256_loadu_ps(xb + off + 32 + 8);
                sx1 = _mm256_add_ps(sx1, _mm256_add_ps(xlo0, xlo1));
                sx2 = _mm256_add_ps(sx2, _mm256_add_ps(xhi0, xhi1));
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo)), xlo0, s1);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo, 8))), xlo1, s1);
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi)), xhi0, s2);
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi, 8))), xhi1, s2);
            }
            sum_vec = _mm256_fmadd_ps(vd1, s1, _mm256_fnmadd_ps(vm1, sx1, sum_vec));
            sum_vec = _mm256_fmadd_ps(vd2, s2, _mm256_fnmadd_ps(vm2, sx2, sum_vec));
            is += 2;
        }
    }
    return hsum_m256(sum_vec);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256 dot16_q6k_avx2(__m128i q, const float* xp, float scale_f, __m256 bacc) noexcept {
    const __m256 s = _mm256_set1_ps(scale_f);
    const __m256 w0 = _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
    const __m256 w1 = _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))));
    bacc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), bacc);
    return _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), bacc);
}

__attribute__((target("avx2,fma,f16c")))
inline float dot_q6_k_avx2(const uint8_t* src, size_t n_cols, const float* x) noexcept {
    const size_t nb = n_cols / 256;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m128i bias32 = _mm_set1_epi8(32);
    __m256 sum_vec = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = _cvtsh_ss(read_u16(blk + 208));
        const float* xb = x + b * 256;
        __m256 bacc = _mm256_setzero_ps();
        for (int n = 0; n < 256; n += 128) {
            const int is_base = n / 16;
            const uint8_t* ql_n = ql + (n / 2);
            const uint8_t* qh_n = qh + (n / 4);
            for (int is = 0; is < 2; ++is) {
                const int l0 = is * 16;
                const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql_n + l0 + 0));
                const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql_n + l0 + 32));
                const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh_n + l0));

                const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask0f), _mm_slli_epi16(_mm_and_si128(qh0, mask03), 4)), bias32);
                const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 2), mask03), 4)), bias32);
                const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 4), mask03), 4)), bias32);
                const __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 6), mask03), 4)), bias32);

                bacc = dot16_q6k_avx2(q1, xb + n + l0 + 0,  d * (float)sc[is_base + is + 0], bacc);
                bacc = dot16_q6k_avx2(q2, xb + n + l0 + 32, d * (float)sc[is_base + is + 2], bacc);
                bacc = dot16_q6k_avx2(q3, xb + n + l0 + 64, d * (float)sc[is_base + is + 4], bacc);
                bacc = dot16_q6k_avx2(q4, xb + n + l0 + 96, d * (float)sc[is_base + is + 6], bacc);
            }
        }
        sum_vec = _mm256_add_ps(sum_vec, bacc);
    }
    return hsum_m256(sum_vec);
}

}  // namespace avx2_detail
#endif

/// Dot product of one quantized row against float vector `x[n_cols]`.
inline float dot_row(const uint8_t* src, uint32_t type, size_t n_cols, const float* x) noexcept {
#if MC5_CAN_AVX2
    if (avx2_detail::has_avx2_fma_f16c()) {
        switch (type) {
            case GGML_F32:  return avx2_detail::dot_f32_avx2(reinterpret_cast<const float*>(src), n_cols, x);
            case GGML_F16:  return avx2_detail::dot_f16_avx2(src, n_cols, x);
            case GGML_BF16: return avx2_detail::dot_bf16_avx2(src, n_cols, x);
            case GGML_Q8_0: return avx2_detail::dot_q8_0_avx2(src, n_cols, x);
            case GGML_Q4_K: return avx2_detail::dot_q4_k_avx2(src, n_cols, x);
            case GGML_Q6_K: return avx2_detail::dot_q6_k_avx2(src, n_cols, x);
            default: return 0.0f;
        }
    }
#endif
    switch (type) {
        case GGML_F32: {
            const float* w = reinterpret_cast<const float*>(src);
            float sum = 0.0f;
            for (size_t i = 0; i < n_cols; ++i) sum += w[i] * x[i];
            return sum;
        }
        case GGML_F16: {
            float sum = 0.0f;
            for (size_t i = 0; i < n_cols; ++i) sum += fp16_to_fp32(read_u16(src + i * 2)) * x[i];
            return sum;
        }
        case GGML_BF16: {
            float sum = 0.0f;
            for (size_t i = 0; i < n_cols; ++i) sum += bf16_to_fp32(read_u16(src + i * 2)) * x[i];
            return sum;
        }
        case GGML_Q8_0: {
            const size_t nb = n_cols / 32;
            float sum = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                const float d = fp16_to_fp32(read_u16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float* xb = x + b * 32;
                float acc = 0.0f;
                for (int i = 0; i < 32; ++i) acc += (float)qs[i] * xb[i];
                sum += d * acc;
            }
            return sum;
        }
        case GGML_Q4_K: {
            const size_t nb = n_cols / 256;
            float sum = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144;
                const float d = fp16_to_fp32(read_u16(blk));
                const float dmin = fp16_to_fp32(read_u16(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                const float* xb = x + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * (float)sc;
                    const float m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * (float)sc;
                    const float m2 = dmin * (float)m;
                    const uint8_t* q = qs + (j / 2);
                    float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const float xl = xb[j + l];
                        s1 += (float)(q[l] & 0x0Fu) * xl;
                        sx1 += xl;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const float xl = xb[j + 32 + l];
                        s2 += (float)(q[l] >> 4) * xl;
                        sx2 += xl;
                    }
                    sum += d1 * s1 - m1 * sx1 + d2 * s2 - m2 * sx2;
                    is += 2;
                }
            }
            return sum;
        }
        case GGML_Q6_K: {
            const size_t nb = n_cols / 256;
            float sum = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = fp16_to_fp32(read_u16(blk + 208));
                const float* xb = x + b * 256;
                float bsum = 0.0f;
                for (int n = 0; n < 256; n += 128) {
                    const int is_base = n / 16;
                    const uint8_t* ql_n = ql + (n / 2);
                    const uint8_t* qh_n = qh + (n / 4);
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t)((ql_n[l + 0] & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql_n[l + 0] >> 4) | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                        bsum += (float)sc[is_base + is + 0] * (float)q1 * xb[n + l + 0];
                        bsum += (float)sc[is_base + is + 2] * (float)q2 * xb[n + l + 32];
                        bsum += (float)sc[is_base + is + 4] * (float)q3 * xb[n + l + 64];
                        bsum += (float)sc[is_base + is + 6] * (float)q4 * xb[n + l + 96];
                    }
                }
                sum += d * bsum;
            }
            return sum;
        }
        default:
            return 0.0f;
    }
}

/// Matrix-vector multiply over row range [r0, r1): y[r] = dot_row(W[r], x).
inline void matvec_range(const uint8_t* w, uint32_t type, size_t r0, size_t r1, size_t n_cols, const float* x, float* y) noexcept {
    const size_t rb = row_bytes(type, n_cols);
#if MC5_CAN_AVX2
    if (type == GGML_Q8_0 && avx2_detail::has_avx2_fma_f16c()) {
        size_t r = r0;
        for (; r + 1 < r1; r += 2) {
            avx2_detail::dot_q8_0_pair_avx2(w + r * rb, w + (r + 1) * rb, n_cols, x, y[r], y[r + 1]);
        }
        if (r < r1) y[r] = avx2_detail::dot_q8_0_avx2(w + r * rb, n_cols, x);
        return;
    }
#endif
    for (size_t r = r0; r < r1; ++r) {
        y[r] = dot_row(w + r * rb, type, n_cols, x);
    }
}

/// Fused gate + up + SwiGLU over row range [r0, r1): out[r] = silu(dot(gate[r], x)) * dot(up[r], x).
inline void matvec_swiglu_range(
    const uint8_t* gate_w, uint32_t gate_t,
    const uint8_t* up_w, uint32_t up_t,
    size_t r0, size_t r1, size_t n_cols, const float* x, float* out) noexcept {
    const size_t g_rb = row_bytes(gate_t, n_cols);
    const size_t u_rb = row_bytes(up_t, n_cols);
#if MC5_CAN_AVX2
    if (gate_t == GGML_Q8_0 && up_t == GGML_Q8_0 && avx2_detail::has_avx2_fma_f16c()) {
        for (size_t r = r0; r < r1; ++r) {
            float g = 0.0f, u = 0.0f;
            avx2_detail::dot_q8_0_pair_avx2(gate_w + r * g_rb, up_w + r * u_rb, n_cols, x, g, u);
            out[r] = (g / (1.0f + std::exp(-g))) * u;
        }
        return;
    }
#endif
    for (size_t r = r0; r < r1; ++r) {
        const float g = dot_row(gate_w + r * g_rb, gate_t, n_cols, x);
        const float u = dot_row(up_w + r * u_rb, up_t, n_cols, x);
        out[r] = (g / (1.0f + std::exp(-g))) * u;
    }
}

/// Matrix-vector multiply: y[n_rows] = W[n_rows, n_cols] * x[n_cols].
inline void matvec(const uint8_t* w, uint32_t type, size_t n_rows, size_t n_cols, const float* x, float* y) noexcept {
    matvec_range(w, type, 0, n_rows, n_cols, x, y);
}

/// Helper: quantize float[n_cols] to Q8_0 (used by unit tests & fixtures).
inline void quantize_q8_0(const float* src, size_t n_cols, uint8_t* dst) noexcept {
    const size_t nb = n_cols / 32;
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = fp32_to_fp16(d);
        uint8_t* blk = dst + b * 34;
        std::memcpy(blk, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int)std::lrint(xb[i] * id);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            qs[i] = (int8_t)q;
        }
    }
}

}  // namespace strata::mc5
