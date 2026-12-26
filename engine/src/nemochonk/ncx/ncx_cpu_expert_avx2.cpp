// ncx_cpu_expert_avx2.cpp - AVX2+FMA+F16C row kernels for the CPU expert path (compiled with -mavx2 -mfma -mf16c,
// called only after a runtime CPU check). Float activations; weights are decoded to float in registers:
//   S2_E8P: 8 weights = one (idx, sign) byte pair -> float magnitude row from a 256x8 table, sign by xor with a
//           256x8 sign-mask table; two rows per pass share the activation loads
//   S3_K:   8 weights = 2 low-bit bytes + 1 high-bit byte -> (q-3.5) from two small float tables, added
//   MXFP4:  32 weights = 16 nibble bytes -> pshufb with the 2x E2M1 int8 LUT (idea from PR #10138 nc_cpu_mxfp4_avx2.cpp)
//           -> int32 -> float, one FMA per 8, block scale 0.5*2^(e-127)
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

// R rows at once (x loaded once per group for all rows); the 16 (idx, sign) bytes of a 64-weight sub-block come in as
// two u64 and are split with shifts instead of 16 byte loads
template <int R>
inline void rows_e8p_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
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
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale(sb, j)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_s3_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        const uint8_t* sbp[R];
        for (int r = 0; r < R; ++r) sbp[r] = rowp0 + (size_t)r * rowb + (size_t)s * 102;
        for (int j = 0; j < 4; ++j) {
            __m256 b[R][2];
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 xv = _mm256_loadu_ps(xs + 8 * g);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* lo = sbp[r] + 6;
                    const uint8_t* hi = sbp[r] + 70;
                    const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    if (u < 2) b[r][u] = _mm256_mul_ps(w, xv);
                    else b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r)
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale(sbp[r], j)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

// ReLU^2-sparse MXFP4 32-weight block dot product (skip zero 8-float quarters, bit-exact with dense mx_blk).
inline __m256 mx_blk_sp(const uint8_t* wp, const float* xs, uint8_t qmask, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
    if (qmask & 3u) {
        const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // elements 0..15
        if (qmask & 1u) a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), _mm256_loadu_ps(xs));
        if (qmask & 2u) b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), _mm256_loadu_ps(xs + 8));
    }
    if (qmask & 12u) {
        const __m128i e1 = _mm_unpackhi_epi8(lo, hi);  // elements 16..31
        if (qmask & 4u) a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), _mm256_loadu_ps(xs + 16), a);
        if (qmask & 8u) b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), _mm256_loadu_ps(xs + 24), b);
    }
    return _mm256_add_ps(a, b);
}

template <int R>
inline void rows_mx_r(const Tables& T, const uint8_t* base, const uint8_t* scb, size_t rb, size_t sb, int r0, int nb,
                      const float* x, const uint8_t* nz4, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    const uint8_t* wr[R];
    const uint8_t* sr[R];
    for (int r = 0; r < R; ++r) {
        wr[r] = base + (size_t)(r0 + r) * rb;
        sr[r] = scb + (size_t)(r0 + r) * sb;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t m = nz4[b];
        if (!m) continue;
        const float* xb = x + 32 * b;
        for (int r = 0; r < R; ++r)
            acc[r] = _mm256_fmadd_ps(mx_blk_sp(wr[r] + 16 * b, xb, m, lut, m0f), _mm256_set1_ps(T.mx_half[sr[r][b]]), acc[r]);
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

// Branchless 4-row-at-a-time dense MXFP4 kernel (used for dense W1 where K=768 has ~0% sparsity; bit-exact with rows_mx_r).
inline void rows_mx_dense4(const Tables& T, const uint8_t* base, const uint8_t* scb, size_t rb, size_t sb, int r0,
                           int nrows, int nb, const float* x, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    int i = 0;
    for (; i + 4 <= nrows; i += 4) {
        const uint8_t* wr[4];
        const uint8_t* sr[4];
        __m256 acc[4];
        for (int r = 0; r < 4; ++r) {
            wr[r] = base + (size_t)(r0 + i + r) * rb;
            sr[r] = scb + (size_t)(r0 + i + r) * sb;
            acc[r] = _mm256_setzero_ps();
        }
        if (i + 8 <= nrows) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* pw = base + (size_t)(r0 + i + 4 + r) * rb;
                _mm_prefetch((const char*)pw, _MM_HINT_T0);
                _mm_prefetch((const char*)(pw + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(pw + 256), _MM_HINT_T0);
            }
        }
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + 32 * b;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            for (int r = 0; r < 4; ++r) {
                const __m128i raw = _mm_loadu_si128((const __m128i*)(wr[r] + 16 * b));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
                const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
                __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), x0);
                __m256 c = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), x1);
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), x2, a);
                c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), x3, c);
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(a, c), _mm256_set1_ps(T.mx_half[sr[r][b]]), acc[r]);
            }
        }
        for (int r = 0; r < 4; ++r) out[i + r] = hsum8(acc[r]);
    }
    if (i < nrows) {
        uint8_t nz4[256];
        for (int b = 0; b < nb; ++b) nz4[b] = 15u;
        for (; i + 2 <= nrows; i += 2) rows_mx_r<2>(T, base, scb, rb, sb, r0 + i, nb, x, nz4, out + i);
        if (i < nrows) rows_mx_r<1>(T, base, scb, rb, sb, r0 + i, nb, x, nz4, out + i);
    }
}

}  // namespace

void rows_dot_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out) {
    if (code == DC_MX && (K & 63) == 0 && K <= 8192) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const int nb = K >> 5;
        const uint8_t* scb = base + (size_t)rows * rb;
        if (K == 768) {
            rows_mx_dense4(T, base, scb, rb, sb, r0, nrows, nb, x, out);
            return;
        }
        // Precompute 4-bit quarter-nonzero mask per 32-element MXFP4 block (exploits 85.6% ReLU^2 sparsity in W2 with zero extra RAM).
        uint8_t nz4[256];
        const __m256 z = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + 32 * b;
            uint8_t m = 0;
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb), z, _CMP_NEQ_OQ))) m |= 1u;
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8), z, _CMP_NEQ_OQ))) m |= 2u;
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ))) m |= 4u;
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ))) m |= 8u;
            nz4[b] = m;
        }
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_mx_r<2>(T, base, scb, rb, sb, r0 + i, nb, x, nz4, out + i);
        if (i < nrows) rows_mx_r<1>(T, base, scb, rb, sb, r0 + i, nb, x, nz4, out + i);
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        if (code == DC_E8P) {
            int i = 0;
            for (; i + 2 <= nrows; i += 2) rows_e8p_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            if (i < nrows) rows_e8p_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            return;
        }
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_s3_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        if (i < nrows) rows_s3_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        return;
    }
    if (code >= 32 && code <= 40 && (K & 255) == 0 && K <= 8192) {
        rows_dot_iq_avx2(code, base, K, r0, nrows, x, out);
        return;
    }
    rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out);
}

// ---------------- clamped relu^2 + FWHT128 on 16 ymm ----------------
namespace {
// rational tanh approximation (the float coefficients of Eigen's generic_fast_tanh_float), clamp at +-7.9053
inline __m256 tanh8(__m256 x) {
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
}  // namespace

void post128_avx2(float* h, int mode) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(h + 8 * i);
    if (mode & 1) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) {
            if (_mm256_movemask_ps(_mm256_cmp_ps(v[i], z, _CMP_GT_OQ)) == 0) {
                v[i] = z;
            } else {
                const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8(_mm256_mul_ps(v[i], inv))), z);
                v[i] = _mm256_mul_ps(r, r);
            }
        }
    }
    if (mode & 2) {
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int len = 1; len < 8; len <<= 1) {
            const __m256i idx = _mm256_xor_si256(iota, _mm256_set1_epi32(len));
            const __m256 hi = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(iota, _mm256_set1_epi32(len)), _mm256_set1_epi32(len)));
            for (int i = 0; i < 16; ++i) {
                const __m256 p = _mm256_permutevar8x32_ps(v[i], idx);
                v[i] = _mm256_blendv_ps(_mm256_add_ps(v[i], p), _mm256_sub_ps(p, v[i]), hi);  // lanes with the bit: partner - self
            }
        }
        for (int d = 1; d < 16; d <<= 1)
            for (int i = 0; i < 16; ++i)
                if (!(i & d)) {
                    const __m256 a = v[i], b = v[i + d];
                    v[i] = _mm256_add_ps(a, b);
                    v[i + d] = _mm256_sub_ps(a, b);
                }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 16; ++i) v[i] = _mm256_mul_ps(v[i], s);
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(h + 8 * i, v[i]);
}

// ---------------- multi-RHS (M <= 4 per pass): decode each weight vector once, M FMAs ----------------
namespace {

template <int M>
void rows_e8p_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
                float* const* outs) {
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 70;
            const uint8_t* q = sb + 6;
            for (int j = 0; j < 4; ++j) {
                __m256 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = _mm256_setzero_ps();
                for (int u = 0; u < 8; ++u) {
                    const int g = 8 * j + u;
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[q[2 * g]]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[q[2 * g + 1]])));
                    const int off = s * 256 + 8 * g;
                    for (int m = 0; m < M; ++m) blk[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm256_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_s3_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
               float* const* outs) {
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int s = s0; s < nsb; ++s) {
            const uint8_t* sb = rowp + (size_t)s * 102;
            const uint8_t* lo = sb + 6;
            const uint8_t* hi = sb + 70;
            for (int j = 0; j < 4; ++j) {
                __m256 blk[M];
                for (int m = 0; m < M; ++m) blk[m] = _mm256_setzero_ps();
                for (int u = 0; u < 8; ++u) {
                    const int g = 8 * j + u;
                    const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    const int off = s * 256 + 8 * g;
                    for (int m = 0; m < M; ++m) blk[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = _mm256_fmadd_ps(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_mx_m(const Tables& T, const uint8_t* base, int rows, int K, int b0, int b1, int r0, int nrows, const float* const* xs, float* const* outs) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
    const uint8_t* scb = base + (size_t)rows * rb;
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        const uint8_t* wr = base + (size_t)r * rb;
        const uint8_t* sc = scb + (size_t)r * sbn;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int b = b0; b < b1; ++b) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)(wr + 16 * b));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
            const __m128i e0 = _mm_unpacklo_epi8(lo, hi), e1 = _mm_unpackhi_epi8(lo, hi);
            const __m256 s = _mm256_set1_ps(T.mx_half[sc[b]]);
            const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), s);
            const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), s);
            const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), s);
            const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), s);
            for (int m = 0; m < M; ++m) {
                const float* xb = xs[m] + 32 * b;
                acc[m] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb), acc[m]);
                acc[m] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc[m]);
                acc[m] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), acc[m]);
                acc[m] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (b0 ? outs[m][i] : 0.f) + hsum8(acc[m]);
    }
}

template <int M>
void rows_m_dispatch(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* const* xs,
                     float* const* outs) {
    if (code == DC_MX) {
        const int cb = 8 * (6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1), nb = K >> 5;
        for (int rr = 0; rr < nrows; rr += 16) {  // 16-row blocks stay in L1/L2 across the K-chunks
            float* o2[M];
            for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
            const int nr = nrows - rr < 16 ? nrows - rr : 16;
            for (int b0 = 0; b0 < nb; b0 += cb) rows_mx_m<M>(T, base, rows, K, b0, b0 + cb < nb ? b0 + cb : nb, r0 + rr, nr, xs, o2);
        }
        return;
    }
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
    const int cs = 6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1;  // superblocks per K-chunk: ~24 KiB of inputs stay in L1
    for (int rr = 0; rr < nrows; rr += 16) {
        float* o2[M];
        for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
        const int nr = nrows - rr < 16 ? nrows - rr : 16;
        for (int s0 = 0; s0 < nsb; s0 += cs) {
            const int s1 = s0 + cs < nsb ? s0 + cs : nsb;
            if (code == DC_E8P) rows_e8p_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
            else rows_s3_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
        }
    }
}

}  // namespace

void rows_dot_m_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* const* xs, int M, float* const* outs) {
    if (code >= 32 && code <= 40 && (K & 255) == 0 && K <= 8192) {
        rows_dot_iq_m_avx2(code, base, K, r0, nrows, xs, M, outs);
        return;
    }
    const bool ok = (code == DC_MX && (K & 63) == 0) || ((code == DC_E8P || code == DC_S3) && (K & 255) == 0);
    if (!ok) {
        for (int m = 0; m < M; ++m) rows_dot_avx2(T, code, base, rows, K, r0, nrows, xs[m], outs[m]);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = M - m0 < 4 ? M - m0 : 4;
        switch (mc) {
            case 1: rows_dot_avx2(T, code, base, rows, K, r0, nrows, xs[m0], outs[m0]); break;
            case 2: rows_m_dispatch<2>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            case 3: rows_m_dispatch<3>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            default: rows_m_dispatch<4>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
        }
    }
}

// ---------------- Column-major blocked MXFP4 w2 with exact ReLU^2 zero-column skipping ----------------
// Layout: 6 strips (128 rows) x 128 groups (32 cols) x (32 x 64B cache-line columns + 128B E8M0 scales).
namespace {

inline int ctz32(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return (int)idx;
#else
    return __builtin_ctz(v);
#endif
}

inline __m256 e8m0_to_f32_8(const uint8_t* sc, __m256i c255) {
    const __m256i ev = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sc));
    const __m256i m255 = _mm256_cmpeq_epi32(ev, c255);
    return _mm256_castsi256_ps(_mm256_andnot_si256(m255, _mm256_slli_epi32(ev, 23)));
}

inline uint32_t nz_mask32(const float* xb) {
    const __m256 z = _mm256_setzero_ps();
    const uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb), z, _CMP_NEQ_OQ));
    const uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8), z, _CMP_NEQ_OQ));
    const uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ));
    const uint32_t m3 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ));
    return m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
}

inline void pf_col_group(const uint8_t* strip_base, int b, uint32_t mask) {
    const uint8_t* grp = strip_base + (size_t)b * 2176u;
    while (mask) {
        const int k = ctz32(mask);
        mask &= mask - 1u;
        _mm_prefetch((const char*)(grp + (size_t)k * 64u), _MM_HINT_T0);
    }
    _mm_prefetch((const char*)(grp + 2048u), _MM_HINT_T0);
    _mm_prefetch((const char*)(grp + 2112u), _MM_HINT_T0);
}

inline void decode_half64(const uint8_t* col_half, __m256i lut256, __m256i m0f, __m256 (&w)[8]) {
    const __m256i raw = _mm256_loadu_si256((const __m256i*)col_half);
    const __m256i lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, m0f));
    const __m256i hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
    const __m128i lo0 = _mm256_castsi256_si128(lo), lo1 = _mm256_extracti128_si256(lo, 1);
    const __m128i hi0 = _mm256_castsi256_si128(hi), hi1 = _mm256_extracti128_si256(hi, 1);
    w[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
    w[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
    w[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
    w[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
    w[4] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
    w[5] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
    w[6] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
    w[7] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));
}

template <int M>
void w2_col_m_avx2_t(const uint8_t* w2_col, int strip, int b0, int b1, const float* const* xs, float* const* outs128) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i c255 = _mm256_set1_epi32(255);
    alignas(32) float acc[M][128] = {};
    const uint8_t* strip_base = w2_col + (size_t)strip * (128u * 2176u);

    uint32_t umasks[128], mmasks[128][M];
    int active_b[128], na = 0;
    for (int b = b0; b < b1; ++b) {
        uint32_t u = 0;
        for (int m = 0; m < M; ++m) { mmasks[b][m] = nz_mask32(xs[m] + 32 * b); u |= mmasks[b][m]; }
        umasks[b] = u;
        if (u) active_b[na++] = b;
    }
    if (na > 0) pf_col_group(strip_base, active_b[0], umasks[active_b[0]]);
    if (na > 1) pf_col_group(strip_base, active_b[1], umasks[active_b[1]]);

    for (int ai = 0; ai < na; ++ai) {
        if (ai + 2 < na) pf_col_group(strip_base, active_b[ai + 2], umasks[active_b[ai + 2]]);
        const int b = active_b[ai];
        int nz_k[32], nnz = 0;
        float nz_x[M][32];
        for (uint32_t tmp = umasks[b]; tmp; tmp &= tmp - 1u) {
            const int k = ctz32(tmp);
            nz_k[nnz] = k;
            for (int m = 0; m < M; ++m) nz_x[m][nnz] = 0.5f * xs[m][32 * b + k];
            ++nnz;
        }
        const uint8_t* grp = strip_base + (size_t)b * 2176u;
        const uint8_t* sc = grp + 2048u;
        for (int half = 0; half < 2; ++half) {
            const int h_off = half * 32, r_off = half * 64;
            if constexpr (M == 1) {
                __m256 blk[8];
                for (int q = 0; q < 8; ++q) blk[q] = _mm256_setzero_ps();
                for (int i = 0; i < nnz; ++i) {
                    __m256 w[8];
                    decode_half64(grp + (size_t)nz_k[i] * 64u + (size_t)h_off, lut256, m0f, w);
                    const __m256 xv = _mm256_set1_ps(nz_x[0][i]);
                    for (int q = 0; q < 8; ++q) blk[q] = _mm256_fmadd_ps(w[q], xv, blk[q]);
                }
                for (int q = 0; q < 8; ++q) {
                    const __m256 sv = e8m0_to_f32_8(sc + r_off + q * 8, c255);
                    float* am = acc[0] + r_off + q * 8;
                    _mm256_store_ps(am, _mm256_fmadd_ps(blk[q], sv, _mm256_load_ps(am)));
                }
            } else {
                alignas(32) float blk[M][64] = {};
                for (int i = 0; i < nnz; ++i) {
                    __m256 w[8];
                    decode_half64(grp + (size_t)nz_k[i] * 64u + (size_t)h_off, lut256, m0f, w);
                    for (int m = 0; m < M; ++m) {
                        const float xvf = nz_x[m][i];
                        if (xvf == 0.0f) continue;
                        const __m256 xv = _mm256_set1_ps(xvf);
                        for (int q = 0; q < 8; ++q)
                            _mm256_store_ps(blk[m] + q * 8, _mm256_fmadd_ps(w[q], xv, _mm256_load_ps(blk[m] + q * 8)));
                    }
                }
                for (int q = 0; q < 8; ++q) {
                    const __m256 sv = e8m0_to_f32_8(sc + r_off + q * 8, c255);
                    for (int m = 0; m < M; ++m) {
                        if (!mmasks[b][m]) continue;
                        float* am = acc[m] + r_off + q * 8;
                        _mm256_store_ps(am, _mm256_fmadd_ps(_mm256_load_ps(blk[m] + q * 8), sv, _mm256_load_ps(am)));
                    }
                }
            }
        }
    }
    for (int m = 0; m < M; ++m) std::memcpy(outs128[m], acc[m], 128u * sizeof(float));
}

}  // namespace

void w2_col_avx2(const Tables&, const uint8_t* w2_col, int strip, int b0, int b1, const float* x, float* out128) {
    const float* xs[1] = {x};
    float* outs[1] = {out128};
    w2_col_m_avx2_t<1>(w2_col, strip, b0, b1, xs, outs);
}

void w2_col_m_avx2(const Tables&, const uint8_t* w2_col, int strip, int b0, int b1, const float* const* xs, int M,
                   float* const* outs128) {
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = M - m0 < 4 ? M - m0 : 4;
        switch (mc) {
            case 1: w2_col_m_avx2_t<1>(w2_col, strip, b0, b1, xs + m0, outs128 + m0); break;
            case 2: w2_col_m_avx2_t<2>(w2_col, strip, b0, b1, xs + m0, outs128 + m0); break;
            case 3: w2_col_m_avx2_t<3>(w2_col, strip, b0, b1, xs + m0, outs128 + m0); break;
            default: w2_col_m_avx2_t<4>(w2_col, strip, b0, b1, xs + m0, outs128 + m0); break;
        }
    }
}

}  // namespace ncx::cpux
