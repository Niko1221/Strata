// ncx_cpu_expert_avx2.cpp - AVX2+FMA+F16C row kernels for the CPU expert path (compiled with -mavx2 -mfma -mf16c,
// called only after a runtime CPU check). Float activations; weights are decoded to float in registers:
//   S2_E8P: 8 weights = one (idx, sign) byte pair -> float magnitude row from a 256x8 table, sign by xor with a
//           256x8 sign-mask table
//   S3_K:   8 weights = 2 low-bit bytes + 1 high-bit byte -> (q-3.5) from two small float tables, added
//   MXFP4:  32 weights = 16 nibble bytes -> pshufb with the 2x E2M1 int8 LUT (idea from PR #10138 nc_cpu_mxfp4_avx2.cpp)
//           -> int32 -> float, one FMA per 8, block scale 0.5*2^(e-127)
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _cvtsh_ss((unsigned short)(sb[0] | (sb[1] << 8)));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

inline float row_e8p(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        const uint8_t* q = sb + 6;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[4];
            for (int u = 0; u < 4; ++u) {
                const int g = 8 * j + u;
                const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[q[2 * g]]),
                                               _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[q[2 * g + 1]])));
                b[u] = _mm256_mul_ps(w, _mm256_loadu_ps(xs + 8 * g));
            }
            for (int u = 0; u < 4; ++u) {
                const int g = 8 * j + 4 + u;
                const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[q[2 * g]]),
                                               _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[q[2 * g + 1]])));
                b[u] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs + 8 * g), b[u]);
            }
            const __m256 blk = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline float row_s3(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[4];
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                if (u < 4) b[u] = _mm256_mul_ps(w, _mm256_loadu_ps(xs + 8 * g));
                else b[u - 4] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs + 8 * g), b[u - 4]);
            }
            const __m256 blk = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 mx_blk(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // elements 0..15
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);  // 16..31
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

inline float row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm256_fmadd_ps(mx_blk(w + 16 * b, x + 32 * b, lut, m0f), _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
        acc1 = _mm256_fmadd_ps(mx_blk(w + 16 * (b + 1), x + 32 * (b + 1), lut, m0f), _mm256_set1_ps(T.mx_half[sc[b + 1]]), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

}  // namespace

void rows_dot_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out) {
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = code == DC_E8P ? row_e8p(T, rowp, nsb, x) : row_s3(T, rowp, nsb, x);
        }
        return;
    }
    rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out);
}

}  // namespace ncx::cpux
