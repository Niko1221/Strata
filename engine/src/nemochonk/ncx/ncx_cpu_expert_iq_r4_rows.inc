// ncx_cpu_expert_iq_r4_rows.inc - Parameterized AVX2 / AVX-VNNI bit-exact R4 W1 row kernels.
// Included twice by ncx_cpu_expert_iq_r4_avx2.cpp: NCX_R4_VNNI=0 (plain AVX2) and NCX_R4_VNNI=1 (target("avxvnni")).
// Zero codebook lookups: 1x vpshufb decodes 32 4-bit codes into unsigned bytes [0..86], followed by vpmaddubsw + vpdpwssd.

NCX_R4_FN inline __m256i r4_dpwssd(__m256i acc, __m256i a, __m256i b) {
#if NCX_R4_VNNI
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

NCX_R4_FN inline int32_t r4_hsum_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// M=1 R-row parallel R4 kernel (R=4 for main loop, R=2/1 for tails)
template <int R, int BIAS>
NCX_R4_FN inline void rows_r4_m1_r(const CpuR4Blk* base, int nsb, int r0, const Q8KBlk* qx,
                                   const int32_t (*sum16)[16], __m256i lut_u8, float* out) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const CpuR4Blk* rowp[R];
    float accf[R];
    for (int r = 0; r < R; ++r) {
        rowp[r] = base + static_cast<size_t>(r0 + r) * static_cast<size_t>(nsb);
        accf[r] = 0.0f;
    }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t nz = qx[s].nz32;
        if (!nz) continue;
        const CpuR4Blk* sb[R];
        __m256i acci[R];
        int32_t bsum[R];
        for (int r = 0; r < R; ++r) {
            sb[r] = rowp[r] + s;
            _mm_prefetch(reinterpret_cast<const char*>(sb[r] + 12), _MM_HINT_T0);
            acci[r] = _mm256_setzero_si256();
            bsum[r] = 0;
        }
        const int32_t* s16 = sum16[s];
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t bit = static_cast<uint8_t>(1u << ib);
            if (!(nz & bit)) continue;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[s].qs + ib * 32));
            const int32_t xsum0 = s16[ib * 2 + 0];
            const int32_t xsum1 = s16[ib * 2 + 1];
            for (int r = 0; r < R; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb[r]->qs + ib * 16));
                const __m128i lo  = _mm_and_si128(raw, m0f);
                const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i u8  = _mm256_shuffle_epi8(lut_u8, nib);
                const uint8_t scb = sb[r]->sc[ib];
                const __m256i sc  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kScaleVecsIq.s16[scb]));
                const __m256i p16 = _mm256_maddubs_epi16(u8, xv);
                acci[r] = r4_dpwssd(acci[r], p16, sc);
                const int32_t sc0 = 2 * static_cast<int32_t>(scb & 15u) + 1;
                const int32_t sc1 = 2 * static_cast<int32_t>(scb >> 4) + 1;
                bsum[r] += sc0 * xsum0 + sc1 * xsum1;
            }
        }
        const float xd = qx[s].d;
        for (int r = 0; r < R; ++r) {
            const int32_t dot = r4_hsum_i32(acci[r]) - BIAS * bsum[r];
            accf[r] += (sb[r]->d_k * xd) * static_cast<float>(dot);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = accf[r];
}

// Generic M-token R4 row dot (M = 1..4)
template <int M, int BIAS>
NCX_R4_FN void rows_r4_m(const CpuR4Blk* base, int nsb, int r0, int nrows,
                         const Q8KBlk* const* qx, __m256i lut_u8, float* const* outs) {
    int32_t sum16[M][16][16];  // up to nsb=16 (W1 has nsb=3)
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < nsb; ++s) {
            const int16_t* bs = qx[m][s].bsums8;
            for (int ib = 0; ib < 8; ++ib) {
                sum16[m][s][ib * 2 + 0] = static_cast<int32_t>(bs[ib * 4 + 0]) + static_cast<int32_t>(bs[ib * 4 + 1]);
                sum16[m][s][ib * 2 + 1] = static_cast<int32_t>(bs[ib * 4 + 2]) + static_cast<int32_t>(bs[ib * 4 + 3]);
            }
        }
    }
    if constexpr (M == 1) {
        int i = 0;
        for (; i + 4 <= nrows; i += 4) rows_r4_m1_r<4, BIAS>(base, nsb, r0 + i, qx[0], sum16[0], lut_u8, outs[0] + i);
        for (; i + 2 <= nrows; i += 2) rows_r4_m1_r<2, BIAS>(base, nsb, r0 + i, qx[0], sum16[0], lut_u8, outs[0] + i);
        if (i < nrows) rows_r4_m1_r<1, BIAS>(base, nsb, r0 + i, qx[0], sum16[0], lut_u8, outs[0] + i);
        return;
    }
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int i = 0; i < nrows; ++i) {
        const CpuR4Blk* rowp = base + static_cast<size_t>(r0 + i) * static_cast<size_t>(nsb);
        float accf[M];
        for (int m = 0; m < M; ++m) accf[m] = 0.0f;
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const CpuR4Blk* sb = rowp + s;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 12), _MM_HINT_T0);
            __m256i acci[M];
            int32_t bsum[M];
            for (int m = 0; m < M; ++m) {
                acci[m] = _mm256_setzero_si256();
                bsum[m] = 0;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb->qs + ib * 16));
                const __m128i lo  = _mm_and_si128(raw, m0f);
                const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i u8  = _mm256_shuffle_epi8(lut_u8, nib);
                const uint8_t scb = sb->sc[ib];
                const __m256i sc  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kScaleVecsIq.s16[scb]));
                const int32_t sc0 = 2 * static_cast<int32_t>(scb & 15u) + 1;
                const int32_t sc1 = 2 * static_cast<int32_t>(scb >> 4) + 1;
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i p16 = _mm256_maddubs_epi16(u8, xv);
                    acci[m] = r4_dpwssd(acci[m], p16, sc);
                    bsum[m] += sc0 * sum16[m][s][ib * 2 + 0] + sc1 * sum16[m][s][ib * 2 + 1];
                }
            }
            const float dk = sb->d_k;
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                const int32_t dot = r4_hsum_i32(acci[m]) - BIAS * bsum[m];
                accf[m] += (dk * qx[m][s].d) * static_cast<float>(dot);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = accf[m];
    }
}

template <int M>
NCX_R4_FN void dispatch_r4_m(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows,
                             const Q8KBlk* const* qx, float* const* outs) {
    static constexpr uint8_t kLutIq3s[16]   = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    static constexpr uint8_t kLutIq3xxs[16] = {0, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 62};
    static constexpr uint8_t kLutIq2[16]    = {0, 18, 35, 51, 68, 86, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static constexpr uint8_t kLutIq1m[16]   = {0, 2, 8, 10, 16, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    switch (kind) {
        case R4_KIND_IQ3S:
            rows_r4_m<M, 15>(base, nsb, r0, nrows, qx, _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kLutIq3s))), outs);
            break;
        case R4_KIND_IQ3XXS:
            rows_r4_m<M, 31>(base, nsb, r0, nrows, qx, _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kLutIq3xxs))), outs);
            break;
        case R4_KIND_IQ2:
            rows_r4_m<M, 43>(base, nsb, r0, nrows, qx, _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kLutIq2))), outs);
            break;
        case R4_KIND_IQ1M:
            rows_r4_m<M, 9>(base, nsb, r0, nrows, qx, _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kLutIq1m))), outs);
            break;
        default: break;
    }
}
