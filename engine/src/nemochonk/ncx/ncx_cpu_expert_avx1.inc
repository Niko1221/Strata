// ncx_cpu_expert_avx1.inc - AVX1 + SSE4.2 row kernels for the CPU expert path (non-AVX2 x86 CPUs: Sandy/Ivy Bridge).
// Included by ncx_cpu_expert.cpp inside a target("avx,sse4.2,ssse3") region. Runtime-selected after a CPUID check.
// Port of the AVX2 kernels: float activations; 8 weights per vector op; E8P sign-mask table, S3 low/high
// tables, MXFP4 nibble LUT via 128-bit pshufb + 128-bit sign extension; FWHT128 vectorised on 8-wide adds.
#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline __m256 avx1_muladd(__m256 a, __m256 b, __m256 c) {
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
}

inline float avx1_hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float avx1_sb_scale(const uint8_t* sb, int j) {
    return ld_half_le(sb) * ((float)sb[2 + j] * (1.0f / 255.0f));
}

// 8 signed bytes in the low half of b -> 8 floats (2x128 int32 sign extension, 2x ymm convert)
inline __m256 avx1_cvt8_i8_ps(__m128i b) {
    const __m128i lo = _mm_cvtepi8_epi32(b);
    const __m128i hi = _mm_cvtepi8_epi32(_mm_srli_si128(b, 4));
    return _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
}

// ---------------- single-RHS rows ----------------
template <int R>
inline void avx1_rows_e8p_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            uint64_t qw[R][2];
            for (int r = 0; r < R; ++r) std::memcpy(qw[r], rowp0 + (size_t)r * rowb + (size_t)s * 70 + 6 + 16 * j, 16);
            __m256 b[R][2];
            for (int r = 0; r < R; ++r) b[r][0] = b[r][1] = _mm256_setzero_ps();
            for (int u = 0; u < 8; ++u) {
                const __m256 xv = _mm256_loadu_ps(xs + 64 * j + 8 * u);
                for (int r = 0; r < R; ++r) {
                    const uint32_t pr = (uint32_t)(qw[r][u >> 2] >> (16 * (u & 3)));
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[pr & 0xFFu]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[(pr >> 8) & 0xFFu])));
                    b[r][u & 1] = avx1_muladd(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 70;
                acc[r] = avx1_muladd(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(avx1_sb_scale(sb, j)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = avx1_hsum8(acc[r]);
}

inline float avx1_row_s3(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[4];
            for (int u = 0; u < 4; ++u) b[u] = _mm256_setzero_ps();
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m128 q0 = _mm_load_ps(T.s3_lo[lo[2 * g]]);
                const __m128 q1 = _mm_load_ps(T.s3_lo[lo[2 * g + 1]]);
                const __m256 qlh = _mm256_insertf128_ps(_mm256_castps128_ps256(q0), q1, 1);
                const __m256 w = _mm256_add_ps(qlh, _mm256_load_ps(T.s3_hi[hi[g]]));
                b[u & 3] = avx1_muladd(w, _mm256_loadu_ps(xs + 8 * g), b[u & 3]);
            }
            const __m256 blk = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
            if (j & 1) acc1 = avx1_muladd(blk, _mm256_set1_ps(avx1_sb_scale(sb, j)), acc1);
            else acc0 = avx1_muladd(blk, _mm256_set1_ps(avx1_sb_scale(sb, j)), acc0);
        }
    }
    return avx1_hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 avx1_mx_blk(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);  // elements 0..15
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);  // elements 16..31
    const __m256 f0 = avx1_cvt8_i8_ps(e0);
    const __m256 f1 = avx1_cvt8_i8_ps(_mm_srli_si128(e0, 8));
    const __m256 f2 = avx1_cvt8_i8_ps(e1);
    const __m256 f3 = avx1_cvt8_i8_ps(_mm_srli_si128(e1, 8));
    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
    __m256 b = _mm256_mul_ps(f1, _mm256_loadu_ps(xs + 8));
    a = avx1_muladd(f2, _mm256_loadu_ps(xs + 16), a);
    b = avx1_muladd(f3, _mm256_loadu_ps(xs + 24), b);
    return _mm256_add_ps(a, b);
}

inline float avx1_row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const __m256 v = avx1_mx_blk(w + 16 * b, x + 32 * b, lut, m0f);
        if (b & 1) acc1 = avx1_muladd(v, _mm256_set1_ps(T.mx_half[sc[b]]), acc1);
        else acc0 = avx1_muladd(v, _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
    }
    return avx1_hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 avx1_tanh8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = avx1_muladd(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = avx1_muladd(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = avx1_muladd(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = avx1_muladd(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = avx1_muladd(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = avx1_muladd(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = avx1_muladd(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = avx1_muladd(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = avx1_muladd(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

template <int M>
void avx1_rows_e8p_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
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
                    for (int m = 0; m < M; ++m) blk[m] = avx1_muladd(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(avx1_sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = avx1_muladd(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + avx1_hsum8(acc[m]);
    }
}

template <int M>
void avx1_rows_s3_m(const Tables& T, const uint8_t* base, size_t rowb, int s0, int nsb, int r0, int nrows, const float* const* xs,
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
                    const __m256 ql = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(T.s3_lo[lo[2 * g]])), _mm_load_ps(T.s3_lo[lo[2 * g + 1]]), 1);
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    const int off = s * 256 + 8 * g;
                    for (int m = 0; m < M; ++m) blk[m] = avx1_muladd(w, _mm256_loadu_ps(xs[m] + off), blk[m]);
                }
                const __m256 sc = _mm256_set1_ps(avx1_sb_scale(sb, j));
                for (int m = 0; m < M; ++m) acc[m] = avx1_muladd(blk[m], sc, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (s0 ? outs[m][i] : 0.f) + avx1_hsum8(acc[m]);
    }
}

template <int M>
void avx1_rows_mx_m(const Tables& T, const uint8_t* base, int rows, int K, int b0, int b1, int r0, int nrows, const float* const* xs,
                    float* const* outs) {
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
            const __m256 f0 = _mm256_mul_ps(avx1_cvt8_i8_ps(e0), s);
            const __m256 f1 = _mm256_mul_ps(avx1_cvt8_i8_ps(_mm_srli_si128(e0, 8)), s);
            const __m256 f2 = _mm256_mul_ps(avx1_cvt8_i8_ps(e1), s);
            const __m256 f3 = _mm256_mul_ps(avx1_cvt8_i8_ps(_mm_srli_si128(e1, 8)), s);
            for (int m = 0; m < M; ++m) {
                const float* xb = xs[m] + 32 * b;
                acc[m] = avx1_muladd(f0, _mm256_loadu_ps(xb), acc[m]);
                acc[m] = avx1_muladd(f1, _mm256_loadu_ps(xb + 8), acc[m]);
                acc[m] = avx1_muladd(f2, _mm256_loadu_ps(xb + 16), acc[m]);
                acc[m] = avx1_muladd(f3, _mm256_loadu_ps(xb + 24), acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = (b0 ? outs[m][i] : 0.f) + avx1_hsum8(acc[m]);
    }
}

template <int M>
void avx1_rows_m_dispatch(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* const* xs,
                          float* const* outs) {
    if (code == DC_MX) {
        const int cb = 8 * (6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1), nb = K >> 5;
        for (int rr = 0; rr < nrows; rr += 16) {
            float* o2[M];
            for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
            const int nr = nrows - rr < 16 ? nrows - rr : 16;
            for (int b0 = 0; b0 < nb; b0 += cb)
                avx1_rows_mx_m<M>(T, base, rows, K, b0, b0 + cb < nb ? b0 + cb : nb, r0 + rr, nr, xs, o2);
        }
        return;
    }
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
    const int cs = 6144 / (256 * M) > 0 ? 6144 / (256 * M) : 1;
    for (int rr = 0; rr < nrows; rr += 16) {
        float* o2[M];
        for (int m = 0; m < M; ++m) o2[m] = outs[m] + rr;
        const int nr = nrows - rr < 16 ? nrows - rr : 16;
        for (int s0 = 0; s0 < nsb; s0 += cs) {
            const int s1 = s0 + cs < nsb ? s0 + cs : nsb;
            if (code == DC_E8P) avx1_rows_e8p_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
            else avx1_rows_s3_m<M>(T, base, rowb, s0, s1, r0 + rr, nr, xs, o2);
        }
    }
}

}  // namespace

void rows_dot_avx1(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out) {
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = avx1_row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        if (code == DC_E8P) {
            int i = 0;
            for (; i + 2 <= nrows; i += 2) avx1_rows_e8p_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            if (i < nrows) avx1_rows_e8p_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
            return;
        }
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = avx1_row_s3(T, rowp, nsb, x);
        }
        return;
    }
    rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out);
}

void post128_avx1(float* h, int mode) {
    if (mode & 1) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            const __m256 v = _mm256_loadu_ps(h + i);
            const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, avx1_tanh8(_mm256_mul_ps(v, inv))), z);
            _mm256_storeu_ps(h + i, _mm256_mul_ps(r, r));
        }
    }
    if (mode & 2) {
        for (int len = 1; len < 128; len <<= 1) {
            if (len >= 8) {
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = i; j < i + len; j += 8) {
                        const __m256 a = _mm256_loadu_ps(h + j), b = _mm256_loadu_ps(h + j + len);
                        _mm256_storeu_ps(h + j, _mm256_add_ps(a, b));
                        _mm256_storeu_ps(h + j + len, _mm256_sub_ps(a, b));
                    }
            } else {
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = i; j < i + len; ++j) {
                        const float a = h[j], b = h[j + len];
                        h[j] = a + b;
                        h[j + len] = a - b;
                    }
            }
        }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_loadu_ps(h + i), s));
    }
}

void rows_dot_m_avx1(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* const* xs, int M, float* const* outs) {
    const bool ok = (code == DC_MX && (K & 63) == 0) || ((code == DC_E8P || code == DC_S3) && (K & 255) == 0);
    if (!ok) {
        for (int m = 0; m < M; ++m) rows_dot_avx1(T, code, base, rows, K, r0, nrows, xs[m], outs[m]);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = M - m0 < 4 ? M - m0 : 4;
        switch (mc) {
            case 1: rows_dot_avx1(T, code, base, rows, K, r0, nrows, xs[m0], outs[m0]); break;
            case 2: avx1_rows_m_dispatch<2>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            case 3: avx1_rows_m_dispatch<3>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
            default: avx1_rows_m_dispatch<4>(T, code, base, rows, K, r0, nrows, xs + m0, outs + m0); break;
        }
    }
}

}  // namespace ncx::cpux
