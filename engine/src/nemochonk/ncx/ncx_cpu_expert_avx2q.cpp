// ncx_cpu_expert_avx2q.cpp - Zen2-optimized AVX2 int8-activation row kernels & vectorized single-codec quantizer.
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

inline float hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

inline float sb_d_inv255(const uint8_t* sb) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8)))) * (1.0f / 255.0f);
}

inline float row_e8p_q(const Tables& T, const uint8_t* rowp, int nsb, const int8_t* xq, const float* d) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 13, 13,
                                         15, 15, 15, 15, 15, 15, 15, 15);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        const float D = sb_d_inv255(sb);
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = sb + 6 + 16 * j;
            uint64_t w0, w1;
            std::memcpy(&w0, q, 8);
            std::memcpy(&w1, q + 8, 8);
            const __m256i mA = _mm256_setr_epi64x((long long)t64[w0 & 0xFF], (long long)t64[(w0 >> 16) & 0xFF],
                                                  (long long)t64[(w0 >> 32) & 0xFF], (long long)t64[(w0 >> 48) & 0xFF]);
            const __m256i mB = _mm256_setr_epi64x((long long)t64[w1 & 0xFF], (long long)t64[(w1 >> 16) & 0xFF],
                                                  (long long)t64[(w1 >> 32) & 0xFF], (long long)t64[(w1 >> 48) & 0xFF]);
            const __m256i p = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            const __m256i sA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shA), bits), bits);
            const __m256i sB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shB), bits), bits);
            const int sub = 4 * s + j;
            const __m256i xA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub));
            const __m256i xB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub + 32));
            const __m256i pA = _mm256_maddubs_epi16(mA, _mm256_sub_epi8(_mm256_xor_si256(xA, sA), sA));
            const __m256i pB = _mm256_maddubs_epi16(mB, _mm256_sub_epi8(_mm256_xor_si256(xB, sB), sB));
            const __m256i dp = _mm256_madd_epi16(_mm256_add_epi16(pA, pB), ones16);
            const __m256 sc = _mm256_set1_ps(D * (float)sb[2 + j] * d[sub]);
            if (j & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc1);
            else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

template <int R>
inline void rows_s3_q_r(const uint8_t* rowp0, size_t rowb, int nsb, const int8_t* xq, const float* d, const float* qs, float* out) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[R];
    float bias[R];
    for (int r = 0; r < R; ++r) { acc[r] = _mm256_setzero_ps(); bias[r] = 0.f; }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb[R];
        float D[R];
        for (int r = 0; r < R; ++r) {
            sb[r] = rowp0 + (size_t)r * rowb + (size_t)s * 102;
            D[r] = sb_d_inv255(sb[r]);
        }
        for (int j = 0; j < 4; ++j) {
            const int sub = 4 * s + j;
            const __m256i xA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub));
            const __m256i xB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub + 32));
            const float ds = d[sub], qss = qs[sub];
            for (int r = 0; r < R; ++r) {
                const __m128i L = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb[r] + 6 + 16 * j));
                const __m128i H = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb[r] + 70 + 8 * j));
                const __m128i N = _mm_unpacklo_epi8(_mm_and_si128(H, m15), _mm_and_si128(_mm_srli_epi16(H, 4), m15));
                const __m128i q0 = _mm_or_si128(_mm_and_si128(L, m3), _mm_and_si128(_mm_slli_epi16(N, 2), m4));
                const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 2), m3), _mm_and_si128(_mm_slli_epi16(N, 1), m4));
                const __m128i q2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 4), m3), _mm_and_si128(N, m4));
                const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 6), m3), _mm_and_si128(_mm_srli_epi16(N, 1), m4));
                const __m256i pA = _mm256_maddubs_epi16(_mm256_set_m128i(q1, q0), xA);
                const __m256i pB = _mm256_maddubs_epi16(_mm256_set_m128i(q3, q2), xB);
                const __m256i dp = _mm256_madd_epi16(_mm256_add_epi16(pA, pB), ones16);
                const float sc = D[r] * (float)sb[r][2 + j] * ds;
                bias[r] += sc * qss;
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]) - 3.5f * bias[r];
}

template <int R>
inline void rows_mx_q_r(const Tables& T, const uint8_t* w0, size_t rb, const uint8_t* sc0, size_t sbn, int K, const int8_t* xq, const float* d, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    const int n64 = K >> 6;
    for (int sub = 0; sub < n64; ++sub) {
        const float ds = d[sub];
        if (ds == 0.f) continue;
        const int c0 = sub * 2;
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32 * c0));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32 * c0 + 32));
        for (int r = 0; r < R; ++r) {
            const uint8_t* wr = w0 + (size_t)r * rb + (size_t)c0 * 16;
            const uint8_t* sr = sc0 + (size_t)r * sbn + (size_t)c0;
            {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
                const __m256i W = _mm256_set_m128i(hi, lo);
                const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(W), _mm256_sign_epi8(x0, W)), ones16);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(T.mx_half[sr[0]] * ds), acc[r]);
            }
            {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + 16));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
                const __m256i W = _mm256_set_m128i(hi, lo);
                const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(W), _mm256_sign_epi8(x1, W)), ones16);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(T.mx_half[sr[1]] * ds), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

// Pack 32 floats -> 32 int8 (round-to-nearest) using AVX2
inline __m256i quant32_avx2(const float* p, __m256 vinv) {
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), vinv));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 8), vinv));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 16), vinv));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 24), vinv));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    const __m256i b = _mm256_packs_epi16(p01, p23);
    // Fix AVX2 lane interleaving from packs_epi32 + packs_epi16:
    // lanes are [0..3, 8..11, 16..19, 24..27 | 4..7, 12..15, 20..23, 28..31] -> permute 32-bit words!
    return _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

}  // namespace

void quant_act_code_avx2(const float* x, int n, int code, int8_t* qn, int8_t* qs3, int8_t* qmx, float* d, float* qsum) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128i mx_shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i s3_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int b = 0; b < n; b += 64) {
        const float* xb = x + b;
        __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(xb), absmask);
        __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(xb + 8), absmask);
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 16), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 24), absmask));
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 32), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 40), absmask));
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 48), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 56), absmask));
        const float amax = hmax8(_mm256_max_ps(m0, m1));
        const float dd = amax * (1.0f / 127.0f);
        d[b >> 6] = dd;
        if (amax == 0.f) {
            const __m256i z = _mm256_setzero_si256();
            if (code == DC_E8P) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b + 32), z);
            } else if (code == DC_MX) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qmx + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qmx + b + 32), z);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs3 + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs3 + b + 32), z);
                qsum[b >> 6] = 0.f;
            }
            continue;
        }
        const __m256 vinv = _mm256_set1_ps(127.0f / amax);
        const __m256i q0 = quant32_avx2(xb, vinv);
        const __m256i q1 = quant32_avx2(xb + 32, vinv);
        if (code == DC_E8P) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b), q0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b + 32), q1);
        } else if (code == DC_MX) {
            // Per 32-block: 16 even elements then 16 odd elements
            auto pack_mx32 = [&](__m256i qv, int8_t* dst) {
                const __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(qv), mx_shuf);  // [e0..e7 | o0..o7]
                const __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(qv, 1), mx_shuf); // [e8..e15 | o8..o15]
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_unpacklo_epi64(lo, hi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi64(lo, hi));
            };
            pack_mx32(q0, qmx + b);
            pack_mx32(q1, qmx + b + 32);
        } else {
            // S3_K AVX2 order: position 16h + i = element 4i + h (h=0..3, i=0..15)
            // Group every 16-byte lane by mod-4 (4 bytes each of h=0,1,2,3), then transpose 4x4 of 32-bit words!
            const __m256i g0 = _mm256_shuffle_epi8(q0, s3_shuf); // [A0 A1 A2 A3 | B0 B1 B2 B3] (u32 each)
            const __m256i g1 = _mm256_shuffle_epi8(q1, s3_shuf); // [C0 C1 C2 C3 | D0 D1 D2 D3]
            const __m128i A = _mm256_castsi256_si128(g0), B = _mm256_extracti128_si256(g0, 1);
            const __m128i C = _mm256_castsi256_si128(g1), D = _mm256_extracti128_si256(g1, 1);
            const __m128i t0 = _mm_unpacklo_epi32(A, B); // [A0 B0 A1 B1]
            const __m128i t1 = _mm_unpackhi_epi32(A, B); // [A2 B2 A3 B3]
            const __m128i t2 = _mm_unpacklo_epi32(C, D); // [C0 D0 C1 D1]
            const __m128i t3 = _mm_unpackhi_epi32(C, D); // [C2 D2 C3 D3]
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b +  0), _mm_unpacklo_epi64(t0, t2)); // h=0
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 16), _mm_unpackhi_epi64(t0, t2)); // h=1
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 32), _mm_unpacklo_epi64(t1, t3)); // h=2
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 48), _mm_unpackhi_epi64(t1, t3)); // h=3
            // Sum of all 64 int8 values via maddubs(1, q)
            const __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, q0), _mm256_maddubs_epi16(ones8, q1));
            const __m256i s32 = _mm256_madd_epi16(s16, ones16);
            __m128i h4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            h4 = _mm_add_epi32(h4, _mm_srli_si128(h4, 8));
            h4 = _mm_add_epi32(h4, _mm_srli_si128(h4, 4));
            qsum[b >> 6] = (float)_mm_cvtsi128_si32(h4);
        }
    }
}

void rows_dot_q_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     const QAct& q, float* out) {
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        int i = 0;
        for (; i + 2 <= nrows; i += 2) {
            const int r = r0 + i;
            rows_mx_q_r<2>(T, base + (size_t)r * rb, rb, scb + (size_t)r * sbn, sbn, K, q.qmx, q.d, out + i);
        }
        if (i < nrows) {
            const int r = r0 + i;
            rows_mx_q_r<1>(T, base + (size_t)r * rb, rb, scb + (size_t)r * sbn, sbn, K, q.qmx, q.d, out + i);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        int i = 0;
        if (code == DC_E8P) {
            for (; i < nrows; ++i)
                out[i] = row_e8p_q(T, base + (size_t)(r0 + i) * rowb, nsb, q.qn, q.d);
        } else {
            for (; i + 2 <= nrows; i += 2)
                rows_s3_q_r<2>(base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qs3, q.d, q.qsum, out + i);
            if (i < nrows)
                rows_s3_q_r<1>(base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qs3, q.d, q.qsum, out + i);
        }
        return;
    }
    rows_dot_avx2(T, code, base, rows, K, r0, nrows, x, out);
}

namespace {

template <int M>
inline void row_e8p_qm(const Tables& T, const uint8_t* rowp, int nsb, const QAct* qs, float* const* outs, int row_idx) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 13, 13,
                                         15, 15, 15, 15, 15, 15, 15, 15);
    __m256 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        const float D = sb_d_inv255(sb);
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = sb + 6 + 16 * j;
            uint64_t w0, w1;
            std::memcpy(&w0, q, 8);
            std::memcpy(&w1, q + 8, 8);
            const __m256i mA = _mm256_setr_epi64x((long long)t64[w0 & 0xFF], (long long)t64[(w0 >> 16) & 0xFF],
                                                  (long long)t64[(w0 >> 32) & 0xFF], (long long)t64[(w0 >> 48) & 0xFF]);
            const __m256i mB = _mm256_setr_epi64x((long long)t64[w1 & 0xFF], (long long)t64[(w1 >> 16) & 0xFF],
                                                  (long long)t64[(w1 >> 32) & 0xFF], (long long)t64[(w1 >> 48) & 0xFF]);
            const __m256i p = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            const __m256i sA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shA), bits), bits);
            const __m256i sB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shB), bits), bits);
            const float wsc = D * (float)sb[2 + j];
            const int sub = 4 * s + j;
            for (int m = 0; m < M; ++m) {
                const __m256i xA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qn + 64 * sub));
                const __m256i xB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qn + 64 * sub + 32));
                const __m256i pA = _mm256_maddubs_epi16(mA, _mm256_sub_epi8(_mm256_xor_si256(xA, sA), sA));
                const __m256i pB = _mm256_maddubs_epi16(mB, _mm256_sub_epi8(_mm256_xor_si256(xB, sB), sB));
                const __m256i dp = _mm256_madd_epi16(_mm256_add_epi16(pA, pB), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(wsc * qs[m].d[sub]), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]);
}

template <int M>
inline void row_s3_qm(const uint8_t* rowp, int nsb, const QAct* qs, float* const* outs, int row_idx) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[M];
    float bias[M];
    for (int m = 0; m < M; ++m) { acc[m] = _mm256_setzero_ps(); bias[m] = 0.f; }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const float D = sb_d_inv255(sb);
        for (int j = 0; j < 4; ++j) {
            const __m128i L = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 6 + 16 * j));
            const __m128i H = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb + 70 + 8 * j));
            const __m128i N = _mm_unpacklo_epi8(_mm_and_si128(H, m15), _mm_and_si128(_mm_srli_epi16(H, 4), m15));
            const __m128i q0 = _mm_or_si128(_mm_and_si128(L, m3), _mm_and_si128(_mm_slli_epi16(N, 2), m4));
            const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 2), m3), _mm_and_si128(_mm_slli_epi16(N, 1), m4));
            const __m128i q2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 4), m3), _mm_and_si128(N, m4));
            const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 6), m3), _mm_and_si128(_mm_srli_epi16(N, 1), m4));
            const __m256i qA = _mm256_set_m128i(q1, q0);
            const __m256i qB = _mm256_set_m128i(q3, q2);
            const float wsc = D * (float)sb[2 + j];
            const int sub = 4 * s + j;
            for (int m = 0; m < M; ++m) {
                const __m256i xA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qs3 + 64 * sub));
                const __m256i xB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qs3 + 64 * sub + 32));
                const __m256i pA = _mm256_maddubs_epi16(qA, xA);
                const __m256i pB = _mm256_maddubs_epi16(qB, xB);
                const __m256i dp = _mm256_madd_epi16(_mm256_add_epi16(pA, pB), ones16);
                const float sc = wsc * qs[m].d[sub];
                bias[m] += sc * qs[m].qsum[sub];
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]) - 3.5f * bias[m];
}

template <int M>
inline void row_mx_qm(const Tables& T, const uint8_t* wr0, const uint8_t* sr0, int K, const QAct* qs, float* const* outs, int row_idx) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
    const int n64 = K >> 6;
    for (int sub = 0; sub < n64; ++sub) {
        bool any_nz = false;
        for (int m = 0; m < M; ++m) if (qs[m].d[sub] != 0.f) { any_nz = true; break; }
        if (!any_nz) continue;
        const int c0 = sub * 2;
        const uint8_t* wr = wr0 + (size_t)c0 * 16;
        const uint8_t* sr = sr0 + (size_t)c0;
        {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
            const __m256i W = _mm256_set_m128i(hi, lo);
            const __m256i aW = _mm256_abs_epi8(W);
            const float mx0 = T.mx_half[sr[0]];
            for (int m = 0; m < M; ++m) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qmx + 32 * c0));
                const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(aW, _mm256_sign_epi8(x0, W)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(mx0 * qs[m].d[sub]), acc[m]);
            }
        }
        {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + 16));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
            const __m256i W = _mm256_set_m128i(hi, lo);
            const __m256i aW = _mm256_abs_epi8(W);
            const float mx1 = T.mx_half[sr[1]];
            for (int m = 0; m < M; ++m) {
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[m].qmx + 32 * c0 + 32));
                const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(aW, _mm256_sign_epi8(x1, W)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(mx1 * qs[m].d[sub]), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]);
}

template <int M>
inline void rows_dot_qm_fixed(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                              const QAct* qs, float* const* outs) {
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)K / 2, sbn = (size_t)K / 32;
        const uint8_t* sc = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i)
            row_mx_qm<M>(T, base + (size_t)(r0 + i) * rb, sc + (size_t)(r0 + i) * sbn, K, qs, outs, i);
        return;
    }
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
    if (code == DC_E8P) {
        for (int i = 0; i < nrows; ++i)
            row_e8p_qm<M>(T, base + (size_t)(r0 + i) * rowb, nsb, qs, outs, i);
    } else {
        for (int i = 0; i < nrows; ++i)
            row_s3_qm<M>(base + (size_t)(r0 + i) * rowb, nsb, qs, outs, i);
    }
}

}  // namespace

void rows_dot_qm_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                      const float* const* xs, const QAct* qs, int M, float* const* outs) {
    const bool ok = (code == DC_MX && (K & 63) == 0) || ((code == DC_E8P || code == DC_S3) && (K & 255) == 0);
    if (!ok) {
        rows_dot_m_avx2(T, code, base, rows, K, r0, nrows, xs, M, outs);
        return;
    }
    int m = 0;
    while (m < M) {
        const int rem = M - m;
        if (rem >= 4) { rows_dot_qm_fixed<4>(T, code, base, rows, K, r0, nrows, qs + m, outs + m); m += 4; }
        else if (rem == 3) { rows_dot_qm_fixed<3>(T, code, base, rows, K, r0, nrows, qs + m, outs + m); m += 3; }
        else if (rem == 2) { rows_dot_qm_fixed<2>(T, code, base, rows, K, r0, nrows, qs + m, outs + m); m += 2; }
        else { rows_dot_q_avx2(T, code, base, rows, K, r0, nrows, xs[m], qs[m], outs[m]); m += 1; }
    }
}

}  // namespace ncx::cpux
