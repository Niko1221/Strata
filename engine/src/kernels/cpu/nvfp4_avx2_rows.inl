// src/kernels/cpu/nvfp4_avx2_rows.inl - included by nvfp4_avx2.cpp for AVX2 (tier 0), AVX-VNNI (tier 1), and
// AVX-VNNI-INT8 (tier 2).  Every tier sums each 16-value sub-block identically in int32 and accumulates (0, 1) then
// (2, 3) into one __m256 accumulator per (row, token), matching ggml_vec_dot_nvfp4_q8_0 bit-for-bit.

// Decode 16 packed bytes (sub-blocks 2h and 2h+1) into 32 bytes in element order with one 256-bit vpshufb + vpermq.
STRATA_NVFP4_FN static inline __m256i decode32(const uint8_t* qs, const __m256i lut, const __m256i m4) {
    const __m128i q = _mm_loadu_si128((const __m128i*) qs);
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4);
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(lut, nib), 0xD8);
}

#if NVFP4_TIER == 1
using ActsT = ActsBias;
#else
using ActsT = Acts;
#endif

template <int R, int NT>
STRATA_NVFP4_FN static inline void rows_dot(const uint8_t* const rows[R], const ActsT& a, float res[R][NT]) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
#if NVFP4_TIER == 1
    // Biased unsigned doubled E2M1 table (kvalues_fp4 + 12 in [0, 24]) for vpdpbusd.
    const __m256i lut = _mm256_add_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4)),
                                        _mm256_set1_epi8(12));
#else
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
#endif
#if NVFP4_TIER == 0
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    const int prefetch_ahead = prefetch_distance();
    const block_nvfp4* x[R];
    for (int k = 0; k < R; ++k) x[k] = (const block_nvfp4*) rows[k];

    for (int ib = 0; ib < a.nb; ++ib) {
        if (prefetch_ahead > 0) {
            for (int k = 0; k < R; ++k) _mm_prefetch((const char*) (x[k] + ib) + prefetch_ahead, _MM_HINT_T0);
        }
        __m256i v01[R], v23[R];
#if NVFP4_TIER == 0
        __m256i a01[R], a23[R];
#endif
        __m256 u01[R], u23[R];
        for (int k = 0; k < R; ++k) {
            const block_nvfp4& bk = x[k][ib];
            v01[k] = decode32(bk.qs, lut, m4);
            v23[k] = decode32(bk.qs + 16, lut, m4);
#if NVFP4_TIER == 0
            a01[k] = _mm256_sign_epi8(v01[k], v01[k]);
            a23[k] = _mm256_sign_epi8(v23[k], v23[k]);
#endif
            u01[k] = _mm256_set_m128(_mm_set1_ps(kUe4m3.v[bk.d[1]]), _mm_set1_ps(kUe4m3.v[bk.d[0]]));
            u23[k] = _mm256_set_m128(_mm_set1_ps(kUe4m3.v[bk.d[3]]), _mm_set1_ps(kUe4m3.v[bk.d[2]]));
        }
        for (int t = 0; t < NT; ++t) {
            const size_t idx = (size_t) t * 2 * a.nb + 2 * ib;
            const block_q8_0* yb = a.y[t] + 2 * ib;
            const __m256i q01 = _mm256_loadu_si256((const __m256i*) yb[0].qs);
            const __m256i q23 = _mm256_loadu_si256((const __m256i*) yb[1].qs);
            const __m256 dy0 = _mm256_broadcast_ss(a.dy + idx);
            const __m256 dy1 = _mm256_broadcast_ss(a.dy + idx + 1);
#if NVFP4_TIER == 1
            const __m256i b01 = _mm256_load_si256((const __m256i*) (a.bias + idx * 8));
            const __m256i b23 = _mm256_load_si256((const __m256i*) (a.bias + (idx + 1) * 8));
#elif NVFP4_TIER == 2
            const __m256i zero = _mm256_setzero_si256();
#endif
            for (int k = 0; k < R; ++k) {
#if NVFP4_TIER == 2
                const __m256i p1 = _mm256_dpbssd_epi32(zero, v01[k], q01);
                const __m256i p2 = _mm256_dpbssd_epi32(zero, v23[k], q23);
#elif NVFP4_TIER == 1
                const __m256i p1 = _mm256_dpbusd_avx_epi32(b01, v01[k], q01);
                const __m256i p2 = _mm256_dpbusd_avx_epi32(b23, v23[k], q23);
#else
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a01[k], _mm256_sign_epi8(q01, v01[k])), ones);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a23[k], _mm256_sign_epi8(q23, v23[k])), ones);
#endif
                acc[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(u01[k], dy0), _mm256_cvtepi32_ps(p1), acc[k][t]);
                acc[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(u23[k], dy1), _mm256_cvtepi32_ps(p2), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum8(acc[k][t]);
}

template <int NT>
STRATA_NVFP4_FN static void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, const ActsT& a, float* const* ff,
                                    int r0, int r1, float sg, float su) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* ptrs[2] = {blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row};
        float res[2][NT];
        constexpr int kFuseMaxNt = (NVFP4_TIER == 0) ? 1 : 2;
        if constexpr (NT <= kFuseMaxNt) {
            // Fuse gate + up rows together so each Q8_0 activation load serves both rows without YMM spills.
            rows_dot<2, NT>(ptrs, a, res);
        } else {
            const uint8_t* p0[1] = {ptrs[0]};
            const uint8_t* p1[1] = {ptrs[1]};
            float r_g[1][NT], r_u[1][NT];
            rows_dot<1, NT>(p0, a, r_g);
            rows_dot<1, NT>(p1, a, r_u);
            for (int t = 0; t < NT; ++t) { res[0][t] = r_g[0][t]; res[1][t] = r_u[0][t]; }
        }
        for (int t = 0; t < NT; ++t) {   // native_gu_rows' ggml path, operation for operation
            const float gs = res[0][t] * sg, us = res[1][t] * su;
            ff[t][r] = (gs / (1.f + std::exp(-gs))) * us;
        }
    }
}

template <int NT>
STRATA_NVFP4_FN static void dot_rows(const uint8_t* w, size_t row_bytes, const ActsT& a, float* const* out, int r0,
                                     int r1, float scale) {
    int r = r0;
    constexpr int kFuseMaxNt = (NVFP4_TIER == 0) ? 1 : 2;
    if constexpr (NT <= kFuseMaxNt) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* ptrs[2] = {w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes};
            float res[2][NT];
            rows_dot<2, NT>(ptrs, a, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t] * scale;
                out[t][r + 1] = res[1][t] * scale;
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* ptrs[1] = {w + (size_t) r * row_bytes};
        float res[1][NT];
        rows_dot<1, NT>(ptrs, a, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * scale;
    }
}

STRATA_NVFP4_NOINLINE STRATA_NVFP4_FN static void dispatch_gu(const uint8_t* blob, size_t gu_row, size_t up_off,
                                                              const ActsT& a, float* const* f, int r0, int r1,
                                                              float sg, float su) {
    switch (a.nt) {
        case 1: gu_rows<1>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 2: gu_rows<2>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 3: gu_rows<3>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 4: gu_rows<4>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 5: gu_rows<5>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 6: gu_rows<6>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        case 7: gu_rows<7>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
        default: gu_rows<8>(blob, gu_row, up_off, a, f, r0, r1, sg, su); break;
    }
}

STRATA_NVFP4_NOINLINE STRATA_NVFP4_FN static void dispatch_dot(const uint8_t* w, size_t row_bytes, const ActsT& a,
                                                               float* const* o, int r0, int r1, float scale) {
    switch (a.nt) {
        case 1: dot_rows<1>(w, row_bytes, a, o, r0, r1, scale); break;
        case 2: dot_rows<2>(w, row_bytes, a, o, r0, r1, scale); break;
        case 3: dot_rows<3>(w, row_bytes, a, o, r0, r1, scale); break;
        case 4: dot_rows<4>(w, row_bytes, a, o, r0, r1, scale); break;
        case 5: dot_rows<5>(w, row_bytes, a, o, r0, r1, scale); break;
        case 6: dot_rows<6>(w, row_bytes, a, o, r0, r1, scale); break;
        case 7: dot_rows<7>(w, row_bytes, a, o, r0, r1, scale); break;
        default: dot_rows<8>(w, row_bytes, a, o, r0, r1, scale); break;
    }
}
