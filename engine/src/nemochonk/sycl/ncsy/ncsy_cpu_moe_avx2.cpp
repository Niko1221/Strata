// ncsy_cpu_moe_avx2.cpp - AVX2+FMA+F16C and scalar CPU expert kernels + async overlap thread pool.
// Cleanroom implementation for NemoChonk .strata v3.1 expert codecs (S2_E8P, S3_K, S4_K, MXFP4, S2_K, S5_K, S6_K, S8_K).
#include "ncsy_cpu_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define NCSY_CPU_PAUSE() _mm_pause()
#else
#define NCSY_CPU_PAUSE() std::this_thread::yield()
#endif

namespace ncsy {

namespace {

constexpr int C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9;

inline int cpu_sb_bytes(int code) {
    switch (code) {
        case C_S2K: return 70;
        case C_S3K: return 102;
        case C_S4K: return 134;
        case C_S5K: return 166;
        case C_S6K: return 198;
        case C_E8P: return 70;
        case C_S8K: return 262;
        default: return 0;
    }
}

inline float fp16_to_f32_scalar(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            mm &= 0x03FFu;
            out = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float ld_f16_le(const uint8_t* p) {
    const uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return fp16_to_f32_scalar(u);
}

inline void fwht128_scalar_1(float* s) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = s[j], b = s[j + len];
                s[j] = a + b;
                s[j + len] = a - b;
            }
        }
    }
    constexpr float inv = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) s[i] *= inv;
}

static const float kE2M1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

inline float sb_dec_scalar(const CpuMoeTables& T, int code, const uint8_t* sb, int t) {
    const float D = ld_f16_le(sb);
    const float eff = D * T.div255[sb[2 + (t >> 6)]];
    const uint8_t* pl = sb + 6;
    switch (code) {
        case C_S8K: return eff * (float)(int8_t)pl[t];
        case C_S6K: {
            const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case C_S5K: {
            const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 3)] >> (t & 7)) & 1) << 4);
            return eff * ((float)q - 15.5f);
        }
        case C_S4K: {
            const int q = (pl[t >> 1] >> (4 * (t & 1))) & 15;
            return eff * ((float)q - 7.5f);
        }
        case C_S3K: {
            const int q = ((pl[t >> 2] >> (2 * (t & 3))) & 3) | (((pl[64 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case C_S2K: {
            const int q = (pl[t >> 2] >> (2 * (t & 3))) & 3;
            return eff * ((float)q - 1.5f);
        }
        case C_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = pl[2 * b], sg = pl[2 * b + 1];
            const float mag = (float)T.e8p_raw[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

inline void wait_backoff(unsigned& spins) {
    ++spins;
    if (spins < 256) NCSY_CPU_PAUSE();
    else if (spins < 1024) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(20));
}

}  // namespace

void CpuMoeTables::build(const uint8_t* e8p) {
    std::memcpy(e8p_raw, e8p, 2048);
    for (int i = 0; i < 256; ++i) {
        div255[i] = static_cast<float>(static_cast<double>(i) / 255.0);
        for (int k = 0; k < 8; ++k) {
            e8p_mag[i][k] = static_cast<float>(e8p[i * 8 + k]);
            sign8[i][k] = ((i >> k) & 1) ? 0x80000000u : 0u;
            s3_hi[i][k] = ((i >> k) & 1) ? 4.0f : 0.0f;
        }
        for (int k = 0; k < 4; ++k) s3_lo[i][k] = static_cast<float>((i >> (2 * k)) & 3) - 3.5f;
        mx_one[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
        mx_half[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 128);
    }
    built = true;
}

bool cpu_supports_avx2() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = ((r1[2] >> 27) & 1) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6ull) == 6ull;
    const bool avx2 = ((r7[1] >> 5) & 1) != 0;
    const bool fma = ((r1[2] >> 12) & 1) != 0;
    const bool f16c = ((r1[2] >> 29) & 1) != 0;
    return ymm && avx2 && fma && f16c;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

void cpu_rows_dot_scalar(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                         int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8) {
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        float acc = 0.f;
        if (code == C_MXFP4) {
            const uint8_t* w = base + (size_t)r * (size_t)(K >> 1);
            const uint8_t* s = base + (size_t)rows * (size_t)(K >> 1) + (size_t)r * (size_t)(K >> 5);
            if (nz8 && nnz8 >= 0) {
                for (int idx = 0; idx < nnz8; ++idx) {
                    const int g8 = nz8[idx];
                    const int k0 = g8 * 8;
                    const float sc = T.mx_one[s[g8 >> 2]];
                    float blk = 0.f;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t bt = w[(k0 >> 1) + j];
                        blk += kE2M1[bt & 15] * x[k0 + 2 * j] + kE2M1[bt >> 4] * x[k0 + 2 * j + 1];
                    }
                    acc += blk * sc;
                }
            } else {
                for (int b = 0; b < (K >> 5); ++b) {
                    float blk = 0.f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t bt = w[b * 16 + j];
                        blk += kE2M1[bt & 15] * x[b * 32 + 2 * j] + kE2M1[bt >> 4] * x[b * 32 + 2 * j + 1];
                    }
                    acc += blk * T.mx_one[s[b]];
                }
            }
        } else {
            const int sbb = cpu_sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int sb_i = 0; sb_i < (K >> 8); ++sb_i) {
                const uint8_t* sb = rowp + (size_t)sb_i * (size_t)sbb;
                for (int t = 0; t < 256; ++t) acc += sb_dec_scalar(T, code, sb, t) * x[sb_i * 256 + t];
            }
        }
        out[i] = acc;
    }
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_scale_avx2(const CpuMoeTables& T, const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)(sb[0] | (sb[1] << 8)))));
    return D * T.div255[sb[2 + j]];
}

template <int R>
inline void rows_e8p_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            uint64_t qw[R][2];
            for (int r = 0; r < R; ++r) std::memcpy(qw[r], rowp0 + (size_t)r * rowb + (size_t)s * 70 + 6 + 16 * j, 16);
            __m256 b[R][2];
            for (int u = 0; u < 8; ++u) {
                const __m256 xv = _mm256_loadu_ps(xs + 64 * j + 8 * u);
                for (int r = 0; r < R; ++r) {
                    const uint32_t pr = (uint32_t)(qw[r][u >> 2] >> (16 * (u & 3)));
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[pr & 0xFFu]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[(pr >> 8) & 0xFFu])));
                    if (u < 2) b[r][u] = _mm256_mul_ps(w, xv);
                    else b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 70;
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale_avx2(T, sb, j)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_s3_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R][2];
    for (int r = 0; r < R; ++r) { acc[r][0] = _mm256_setzero_ps(); acc[r][1] = _mm256_setzero_ps(); }
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[R][2];
            for (int r = 0; r < R; ++r) { b[r][0] = _mm256_setzero_ps(); b[r][1] = _mm256_setzero_ps(); }
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 xv = _mm256_loadu_ps(xs + 8 * g);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 102;
                    const uint8_t* lo = sb + 6;
                    const uint8_t* hi = sb + 70;
                    const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 102;
                acc[r][j & 1] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale_avx2(T, sb, j)), acc[r][j & 1]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(_mm256_add_ps(acc[r][0], acc[r][1]));
}

inline __m256 mx_blk32_avx2(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8)));
    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1));
    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8)));
    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
    __m256 b = _mm256_mul_ps(f1, _mm256_loadu_ps(xs + 8));
    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xs + 16), a);
    b = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xs + 24), b);
    return _mm256_add_ps(a, b);
}

// Sparse MXFP4 W2 exploiting ReLU^2 sparsity: iterate ONLY over non-zero 8-element activation groups, 4 output rows at once!
template <int R>
inline void rows_mx_sparse_avx2(const CpuMoeTables& T, const uint8_t* w0, const uint8_t* sc0,
                                size_t rb, size_t sb, const float* x, const int* nz8, int nnz8, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int idx = 0; idx < nnz8; ++idx) {
        const int g8 = nz8[idx];
        const int boff = g8 * 4;
        const int soff = g8 >> 2;
        const __m256 xv = _mm256_loadu_ps(x + g8 * 8);
        for (int r = 0; r < R; ++r) {
            uint32_t raw32;
            std::memcpy(&raw32, w0 + (size_t)r * rb + boff, 4);
            const __m128i raw = _mm_cvtsi32_si128((int)raw32);
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
            const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // 8 signed int8 (2*E2M1)
            const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
            const __m256 sc = _mm256_set1_ps(T.mx_half[sc0[(size_t)r * sb + soff]]);
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(wf, sc), xv, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

inline float row_mx_dense_avx2(const CpuMoeTables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm256_fmadd_ps(mx_blk32_avx2(w + 16 * b, x + 32 * b, lut, m0f), _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
        acc1 = _mm256_fmadd_ps(mx_blk32_avx2(w + 16 * (b + 1), x + 32 * (b + 1), lut, m0f), _mm256_set1_ps(T.mx_half[sc[b + 1]]), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 tanh8_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

inline void post128_avx2_impl(float* h, bool do_relu2, bool do_fwht) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(h + 8 * i);
    if (do_relu2) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) {
            const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8_avx2(_mm256_mul_ps(v[i], inv))), z);
            v[i] = _mm256_mul_ps(r, r);
        }
    }
    if (do_fwht) {
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int len = 1; len < 8; len <<= 1) {
            const __m256i idx = _mm256_xor_si256(iota, _mm256_set1_epi32(len));
            const __m256 hi = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(iota, _mm256_set1_epi32(len)), _mm256_set1_epi32(len)));
            for (int i = 0; i < 16; ++i) {
                const __m256 p = _mm256_permutevar8x32_ps(v[i], idx);
                v[i] = _mm256_blendv_ps(_mm256_add_ps(v[i], p), _mm256_sub_ps(p, v[i]), hi);
            }
        }
        for (int d = 1; d < 16; d <<= 1) {
            for (int i = 0; i < 16; ++i) {
                if (!(i & d)) {
                    const __m256 a = v[i], b = v[i + d];
                    v[i] = _mm256_add_ps(a, b);
                    v[i + d] = _mm256_sub_ps(a, b);
                }
            }
        }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 16; ++i) v[i] = _mm256_mul_ps(v[i], s);
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(h + 8 * i, v[i]);
}

}  // namespace

void cpu_rows_dot_avx2(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                       int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8) {
    if (code == C_MXFP4 && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        // Exploit ReLU^2 sparsity when <65% of 8-element groups are active!
        if (nz8 && nnz8 >= 0 && nnz8 * 3 < (K >> 3) * 2) {
            int i = 0;
            for (; i + 4 <= nrows; i += 4)
                rows_mx_sparse_avx2<4>(T, base + (size_t)(r0 + i) * rb, scb + (size_t)(r0 + i) * sb, rb, sb, x, nz8, nnz8, out + i);
            for (; i < nrows; ++i)
                rows_mx_sparse_avx2<1>(T, base + (size_t)(r0 + i) * rb, scb + (size_t)(r0 + i) * sb, rb, sb, x, nz8, nnz8, out + i);
            return;
        }
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx_dense_avx2(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    if (code == C_E8P && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * 70;
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_e8p_r_avx2<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        if (i < nrows) rows_e8p_r_avx2<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        return;
    }
    if (code == C_S3K && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * 102;
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_s3_r_avx2<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        if (i < nrows) rows_s3_r_avx2<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        return;
    }
    cpu_rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out, nz8, nnz8);
}

void cpu_fwht128_buf(float* x, int nblocks) {
    for (int b = 0; b < nblocks; ++b) post128_avx2_impl(x + b * 128, false, true);
}

void cpu_post128_relu2_fwht(float* h, bool do_fwht) {
    post128_avx2_impl(h, true, do_fwht);
}

#else

void cpu_rows_dot_avx2(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                       int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8) {
    cpu_rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out, nz8, nnz8);
}

void cpu_fwht128_buf(float* x, int nblocks) {
    for (int b = 0; b < nblocks; ++b) fwht128_scalar_1(x + b * 128);
}

void cpu_post128_relu2_fwht(float* h, bool do_fwht) {
    for (int i = 0; i < 128; ++i) {
        const float v = h[i];
        const float r = (v > 0.f) ? (16.0f * std::tanh(v * (1.0f / 16.0f))) : 0.f;
        h[i] = r * r;
    }
    if (do_fwht) fwht128_scalar_1(h);
}

#endif

// =============================================================================
// Persistent async thread pool for overlapped GPU/CPU MoE execution
// =============================================================================
CpuMoePool::CpuMoePool(const uint8_t* e8p_table, int threads) {
    T.build(e8p_table);
    use_avx2 = cpu_supports_avx2();
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    if (threads <= 0) {
        if (const char* env = std::getenv("NCSY_CPU_THREADS")) threads = std::atoi(env);
    }
    if (threads <= 0) threads = (int)std::min<unsigned>(16u, std::max<unsigned>(2u, hw / 2));
    nthreads = std::max(1, std::min(32, threads));
    h_buf_.resize((size_t)MAX_JOBS * (size_t)W1_N);
    nz8_buf_.resize((size_t)MAX_JOBS * (size_t)(W1_N / 8));
    for (int i = 0; i < MAX_JOBS; ++i) {
        p1_left_[i].store(0, std::memory_order_relaxed);
        nnz8_[i].store(-1, std::memory_order_relaxed);
    }
    // Spawn nthreads workers (all work can execute concurrently while caller drives GPU!)
    for (int i = 0; i < nthreads; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
}

CpuMoePool::~CpuMoePool() {
    wait();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
    for (auto& th : workers_) th.join();
}

void CpuMoePool::run_item(int item) {
    if (item < p1_total_) {
        const int j = item / P1_ITEMS;
        const int b = item % P1_ITEMS;
        const CpuMoeJob& job = jobs_[j];
        float* hm = h_buf_.data() + (size_t)j * W1_N + (size_t)b * P1_BLK;
        const float* x1 = job.rot1 ? job.x_rot : job.x_raw;
        if (use_avx2) cpu_rows_dot_avx2(T, job.w1_code, job.slab, W1_N, W1_K, b * P1_BLK, P1_BLK, x1, hm, nullptr, -1);
        else cpu_rows_dot_scalar(T, job.w1_code, job.slab, W1_N, W1_K, b * P1_BLK, P1_BLK, x1, hm, nullptr, -1);
        cpu_post128_relu2_fwht(hm, job.rot2 != 0);
        if (p1_left_[j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Last W1 block of job j finished: build non-zero 8-group list for MXFP4 sparse W2!
            if (job.w2_code == C_MXFP4 && !job.rot2) {
                const float* hj = h_buf_.data() + (size_t)j * W1_N;
                int* dst = nz8_buf_.data() + (size_t)j * (W1_N / 8);
                int cnt = 0;
                for (int g = 0; g < W1_N / 8; ++g) {
                    const float* p = hj + g * 8;
                    if (p[0] != 0.f || p[1] != 0.f || p[2] != 0.f || p[3] != 0.f ||
                        p[4] != 0.f || p[5] != 0.f || p[6] != 0.f || p[7] != 0.f) {
                        dst[cnt++] = g;
                    }
                }
                nnz8_[j].store(cnt, std::memory_order_release);
            } else {
                nnz8_[j].store(-1, std::memory_order_release);
            }
            p1_done_jobs_.fetch_add(1, std::memory_order_release);
        }
    } else {
        const int p2 = item - p1_total_;
        const int j = p2 / P2_ITEMS;
        const int b = p2 % P2_ITEMS;
        // Wait until job j's W1 phase completes (almost always already done since P1 precedes P2 in queue)
        unsigned sp = 0;
        while (p1_left_[j].load(std::memory_order_acquire) > 0) wait_backoff(sp);
        // Also wait for nz8_buf_ publication if MXFP4 unrotated
        const CpuMoeJob& job = jobs_[j];
        const int* nz = nullptr;
        int nnz = -1;
        if (job.w2_code == C_MXFP4 && !job.rot2) {
            while ((nnz = nnz8_[j].load(std::memory_order_acquire)) < -1) wait_backoff(sp);
            nz = nz8_buf_.data() + (size_t)j * (W1_N / 8);
        }
        const float* hj = h_buf_.data() + (size_t)j * W1_N;
        if (use_avx2) cpu_rows_dot_avx2(T, job.w2_code, job.slab + job.w2_off, W2_N, W2_K, b * P2_BLK, P2_BLK, hj, job.out + b * P2_BLK, nz, nnz);
        else cpu_rows_dot_scalar(T, job.w2_code, job.slab + job.w2_off, W2_N, W2_K, b * P2_BLK, P2_BLK, hj, job.out + b * P2_BLK, nz, nnz);
    }
    done_items_.fetch_add(1, std::memory_order_release);
}

void CpuMoePool::drain_items() {
    for (;;) {
        const int64_t idx = ctr_.fetch_add(1, std::memory_order_acq_rel);
        if (idx < 0 || idx >= total_items_) break;
        run_item((int)idx);
    }
}

void CpuMoePool::worker_loop(int) {
    uint32_t seen = 0;
    for (;;) {
        // Brief spin before sleeping to eliminate OS wakeup jitter between consecutive layers (~100 us)
        unsigned sp = 0;
        while (wake_gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
            if (sp < 2000) { NCSY_CPU_PAUSE(); ++sp; }
            else {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&] { return wake_gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_relaxed); });
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = wake_gen_.load(std::memory_order_acquire);
        drain_items();
    }
}

void CpuMoePool::submit(const CpuMoeJob* jobs, int n) {
    if (n <= 0) return;
    if (n > MAX_JOBS) n = MAX_JOBS;
    jobs_ = jobs;
    njobs_ = n;
    p1_total_ = n * P1_ITEMS;
    total_items_ = n * (P1_ITEMS + P2_ITEMS);
    done_items_.store(0, std::memory_order_relaxed);
    p1_done_jobs_.store(0, std::memory_order_relaxed);
    for (int j = 0; j < n; ++j) {
        p1_left_[j].store(P1_ITEMS, std::memory_order_relaxed);
        nnz8_[j].store(-2, std::memory_order_relaxed);
    }
    active_batch_.store(true, std::memory_order_release);
    ctr_.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
}

void CpuMoePool::wait() {
    if (!active_batch_.load(std::memory_order_acquire)) return;
    drain_items();
    unsigned sp = 0;
    while (done_items_.load(std::memory_order_acquire) < total_items_) wait_backoff(sp);
    ctr_.store(CLOSED, std::memory_order_release);
    active_batch_.store(false, std::memory_order_release);
}

}  // namespace ncsy
