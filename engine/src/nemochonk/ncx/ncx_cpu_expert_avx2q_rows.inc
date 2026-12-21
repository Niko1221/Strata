// ncx_cpu_expert_avx2q_rows.inc - parameterized int8-activation row kernels included twice by
// ncx_cpu_expert_avx2q.cpp: once for plain AVX2 (NCX_Q_VNNI=0, fused vpmaddubsw+vpmaddwd) and once
// under target("avxvnni") (NCX_Q_VNNI=1, VEX vpdpbusd). Both produce bit-identical sums because
// the max per-pair magnitude is <= 2 * 12 * 127 = 3048 (E8P <= 2032, S3_K <= 3556, no int16 saturation).
// Expects: NCX_Q_VNNI (0 or 1), NCX_Q_FN (target attribute or empty), hsum8(), sb_d_inv255().

NCX_Q_FN static inline __m256i q_dpbusd(__m256i acc, __m256i u, __m256i s) {
#if NCX_Q_VNNI
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

// Paired 32-element dot products: exact int32 sum of dot(uA, sA) + dot(uB, sB).
// On plain AVX2 fuses the two vpmaddubsw results in int16 before a single vpmaddwd.
// Exact for E8P (max |pA+pB| = 2032) and S3_K (max |pA+pB| = 3556), well below 32767.
NCX_Q_FN static inline __m256i q_dpbusd2(__m256i uA, __m256i sA, __m256i uB, __m256i sB) {
#if NCX_Q_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), uA, sA), uB, sB);
#else
    const __m256i pA = _mm256_maddubs_epi16(uA, sA);
    const __m256i pB = _mm256_maddubs_epi16(uB, sB);
    return _mm256_madd_epi16(_mm256_add_epi16(pA, pB), _mm256_set1_epi16(1));
#endif
}

template <int R>
NCX_Q_FN static inline void rows_e8p_q_r(const Tables& T, const uint8_t* rowp0, size_t rowb, int nsb,
                                  const int8_t* xq, const float* d, float* out) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    // sign byte of group g sits at byte 2g+1 of the 16 pair bytes; spread it over the 8 bytes of that group
    const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3,
                                         5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11,
                                         13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sbp[R];
        float D[R];
        for (int r = 0; r < R; ++r) {
            sbp[r] = rowp0 + (size_t)r * rowb + (size_t)s * 70;
            D[r] = sb_d_inv255(sbp[r]);
        }
        for (int j = 0; j < 4; ++j) {
            const int sub = 4 * s + j;
            const __m256i xA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub));
            const __m256i xB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 64 * sub + 32));
            const float dsub = d[sub];
            for (int r = 0; r < R; ++r) {
                const uint8_t* q = sbp[r] + 6 + 16 * j;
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
                const __m256i dp = q_dpbusd2(mA, _mm256_sub_epi8(_mm256_xor_si256(xA, sA), sA),
                                             mB, _mm256_sub_epi8(_mm256_xor_si256(xB, sB), sB));
                const __m256 sc = _mm256_set1_ps(D[r] * (float)sbp[r][2 + j] * dsub);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
NCX_Q_FN static inline void rows_s3_q_r(const uint8_t* rowp0, size_t rowb, int nsb,
                                 const int8_t* xq, const float* d, const float* qs, float* out) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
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
                const __m256i dp = q_dpbusd2(_mm256_set_m128i(q1, q0), xA, _mm256_set_m128i(q3, q2), xB);
                const float sc = D[r] * (float)sb[r][2 + j] * ds;
                bias[r] += sc * qss;
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]) - 3.5f * bias[r];
}

// ReLU^2-sparse row-major MXFP4 int8 kernel: skips all-zero 32-element blocks (nz[c] == 0 or ds == 0) with zero extra RAM.
template <int R>
NCX_Q_FN static inline void rows_mx_q_r(const Tables& T, const uint8_t* base, const uint8_t* scb, size_t rb, size_t sbn,
                                 int r0, int nb, const int8_t* xq, const float* d, const uint8_t* nz, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
    __m256 acc[R];
    const uint8_t* wr[R];
    const uint8_t* sc[R];
    for (int r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
        wr[r] = base + (size_t)(r0 + r) * rb;
        sc[r] = scb + (size_t)(r0 + r) * sbn;
    }
    for (int c = 0; c < nb; ++c) {
        const float dc = d[c >> 1];
        if (dc == 0.f || !nz[c]) continue;
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32 * c));
        for (int r = 0; r < R; ++r) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr[r] + 16 * c));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));
            const __m256i W = _mm256_set_m128i(hi, lo);
            const __m256i dp = q_dpbusd(_mm256_setzero_si256(), _mm256_abs_epi8(W), _mm256_sign_epi8(x, W));
            const __m256 s = _mm256_set1_ps(T.mx_half[sc[r][c]] * dc);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), s, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

NCX_Q_FN void rows_dot_q_impl(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                                     const float* x, const QAct& q, float* out) {
    if (code == DC_MX && (K & 63) == 0 && K <= 8192) {
        const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
        const int nb = K >> 5;
        const uint8_t* scb = base + (size_t)rows * rb;
        uint8_t nz[256];
        for (int c = 0; c < nb; ++c) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.qmx + 32 * c));
            nz[c] = _mm256_testz_si256(xv, xv) ? 0u : 1u;
        }
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_mx_q_r<2>(T, base, scb, rb, sbn, r0 + i, nb, q.qmx, q.d, nz, out + i);
        if (i < nrows) rows_mx_q_r<1>(T, base, scb, rb, sbn, r0 + i, nb, q.qmx, q.d, nz, out + i);
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        int i = 0;
        if (code == DC_E8P) {
            for (; i + 2 <= nrows; i += 2)
                rows_e8p_q_r<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qn, q.d, out + i);
            if (i < nrows)
                rows_e8p_q_r<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, q.qn, q.d, out + i);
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

template <int M>
NCX_Q_FN static inline void row_e8p_qm(const Tables& T, const uint8_t* rowp, int nsb, const QAct* qs, float* const* outs, int row_idx) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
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
                const __m256i dp = q_dpbusd2(mA, _mm256_sub_epi8(_mm256_xor_si256(xA, sA), sA),
                                             mB, _mm256_sub_epi8(_mm256_xor_si256(xB, sB), sB));
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(wsc * qs[m].d[sub]), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]);
}

template <int M>
NCX_Q_FN static inline void row_s3_qm(const uint8_t* rowp, int nsb, const QAct* qs, float* const* outs, int row_idx) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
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
                const __m256i dp = q_dpbusd2(qA, xA, qB, xB);
                const float sc = wsc * qs[m].d[sub];
                bias[m] += sc * qs[m].qsum[sub];
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]) - 3.5f * bias[m];
}

template <int M>
NCX_Q_FN static inline void row_mx_qm(const Tables& T, const uint8_t* wr0, const uint8_t* sr0, int K, const QAct* qs, float* const* outs, int row_idx) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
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
                const __m256i dp = q_dpbusd(_mm256_setzero_si256(), aW, _mm256_sign_epi8(x0, W));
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
                const __m256i dp = q_dpbusd(_mm256_setzero_si256(), aW, _mm256_sign_epi8(x1, W));
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(mx1 * qs[m].d[sub]), acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) outs[m][row_idx] = hsum8(acc[m]);
}

template <int M>
NCX_Q_FN static void rows_dot_qm_fixed(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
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

NCX_Q_FN void rows_dot_qm_impl(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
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
        else { rows_dot_q_impl(T, code, base, rows, K, r0, nrows, xs[m], qs[m], outs[m]); m += 1; }
    }
}
