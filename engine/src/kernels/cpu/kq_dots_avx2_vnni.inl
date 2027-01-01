// src/kernels/cpu/kq_dots_avx2_vnni.inl - AVX-VNNI (vpdpwssd / vpdpbusd) and AVX-VNNI-INT8 (Q3_K vpdpbssd)
// variants of the multi-token k-quant / Q5_1 dot kernels in kq_dots_avx2.cpp.
// Every function produces bit-identical int32 lanes and FP32 accumulation order to the plain AVX2 path.

#if STRATA_AVXVNNI
namespace vnni {

STRATA_KQ_AVXVNNI_FN static inline __m256i dp_group(__m256i acc, __m256i u8, __m256i s8, __m256i scale16) {
    return _mm256_dpwssd_avx_epi32(acc, _mm256_maddubs_epi16(u8, s8), scale16);
}

#ifdef STRATA_Q4_LITE
template<int NT>
STRATA_KQ_NOINLINE STRATA_KQ_AVXVNNI_FN static void q2k_dot_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 84;
        if (i + 4 < nb) {
            _mm_prefetch((const char*)(xb + 4 * 84), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 4 * 84 + 64), _MM_HINT_T0);
        }
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)xb);
        const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4));
        alignas(32) int16_t sc16[16];
        _mm256_store_si256((__m256i*)sc16, _mm256_cvtepi8_epi16(_mm_and_si128(mins_and_scales, m4)));
        const float dw = h2f(ld16(xb + 80));
        const float dm = h2f(ld16(xb + 82));
        const size_t yoff = (size_t)i * 292;
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float dmin = -ldf(yb) * dm;
            const __m256i prod = _mm256_madd_epi16(mins, ld256(yb + 260));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);
        }
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        for (int j = 0; j < 2; ++j) {
            const __m256i q2bits = ld256(xb + 16 + 32 * j);
            const size_t base = yoff + 4 + (size_t)(128 * j);
            for (int k = 0; k < 4; ++k) {
                const __m256i w = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2 * k), m3);
                int32_t pr; std::memcpy(&pr, &sc16[8 * j + 2 * k], 4);
                const __m256i sc = _mm256_shuffle_epi8(_mm256_set1_epi32(pr), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = dp_group(s[t], w, ld256((const uint8_t*)act[t] + base + (size_t)(32 * k)), sc);
            }
        }
        for (int t = 0; t < NT; ++t)
            acc[t] = acc_step(acc[t], ldf((const uint8_t*)act[t] + yoff) * dw, s[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

template<int NT>
STRATA_KQ_NOINLINE STRATA_KQ_AVXVNNI_FN static void q3k_dot_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 110;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 110), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 110 + 64), _MM_HINT_T0);
        }
        const uint32_t a0 = ld32(xb + 96), a1 = ld32(xb + 100), a2 = ld32(xb + 104);
        __m128i scales128 = _mm_set_epi32(
            (int)(((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4)),
            (int)(((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4)),
            (int)((a1 & kmask2) | (((a2 >> 2) & kmask1) << 4)),
            (int)((a0 & kmask2) | (((a2 >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        alignas(32) int16_t sc16[16];
        _mm256_store_si256((__m256i*)sc16, _mm256_cvtepi8_epi16(scales128));
        const __m256i hbits = ld256(xb);
        const size_t yoff = (size_t)i * 292;
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        for (int j = 0; j < 2; ++j) {
            const __m256i qb = ld256(xb + 32 + 32 * j);
            const size_t base = yoff + 4 + (size_t)(128 * j);
            for (int k = 0; k < 4; ++k) {
                const int b = 4 * j + k;
                const __m256i wl = _mm256_and_si256(_mm256_srli_epi16(qb, 2 * k), m3);
                const __m256i hm = _mm256_andnot_si256(hbits, _mm256_set1_epi8((char)(1u << b)));
                const __m256i wh = (b <= 2) ? _mm256_slli_epi16(hm, 2 - b) : _mm256_srli_epi16(hm, b - 2);
                int32_t pr; std::memcpy(&pr, &sc16[2 * b], 4);
                const __m256i sc = _mm256_shuffle_epi8(_mm256_set1_epi32(pr), pick);
                const size_t aoff = base + (size_t)(32 * k);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8 = ld256((const uint8_t*)act[t] + aoff);
                    const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(wl, q8), _mm256_maddubs_epi16(wh, q8));
                    s[t] = _mm256_dpwssd_avx_epi32(s[t], sc, p);
                }
            }
        }
        const float dw = h2f(ld16(xb + 108));
        for (int t = 0; t < NT; ++t)
            acc[t] = acc_step(acc[t], ldf((const uint8_t*)act[t] + yoff) * dw, s[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}
#endif

template<int NT>
STRATA_KQ_NOINLINE STRATA_KQ_AVXVNNI_FN static void q4k_dot_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(32) __m256 acc[NT];
    alignas(32) __m256 accm[NT];
    for (int t = 0; t < NT; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 144), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 144 + 64), _MM_HINT_T0);
        }
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        const size_t yoff = (size_t)i * 292;
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            const __m256i w0 = _mm256_and_si256(q, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
            const __m256i sc0 = _mm256_set1_epi32((int)sc32[2 * g]);
            const __m256i sc1 = _mm256_set1_epi32((int)sc32[2 * g + 1]);
            const size_t aoff = yoff + 4 + (size_t)(64 * g);
            for (int t = 0; t < NT; ++t) {
                const uint8_t* a = (const uint8_t*)act[t] + aoff;
                s[t] = dp_group(s[t], w0, ld256(a), sc0);
                s[t] = dp_group(s[t], w1, ld256(a + 32), sc1);
            }
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            acc[t] = acc_step(acc[t], dw * da, s[t]);
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

template<int NT>
STRATA_KQ_NOINLINE STRATA_KQ_AVXVNNI_FN static void q6k_dot_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 210), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 210 + 128), _MM_HINT_T0);
        }
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        alignas(32) int16_t sc16[16];
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        _mm256_store_si256((__m256i*)sc16, sc16v);
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        const size_t yoff = (size_t)i * 292;
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i hb = ld256(qh + 32 * h);
            const size_t base = yoff + 4 + (size_t)(128 * h);
            {
                const __m256i w0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
                int32_t pr0; std::memcpy(&pr0, &sc16[8 * h + 0], 4);
                const __m256i sc0 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr0), pick);
                for (int t = 0; t < NT; ++t) s[t] = dp_group(s[t], w0, ld256((const uint8_t*)act[t] + base), sc0);
            }
            {
                const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
                int32_t pr2; std::memcpy(&pr2, &sc16[8 * h + 4], 4);
                const __m256i sc2 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr2), pick);
                for (int t = 0; t < NT; ++t) s[t] = dp_group(s[t], w2, ld256((const uint8_t*)act[t] + base + 64), sc2);
            }
            const __m256i b = ld256(ql + 64 * h + 32);
            {
                const __m256i w1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
                int32_t pr1; std::memcpy(&pr1, &sc16[8 * h + 2], 4);
                const __m256i sc1 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr1), pick);
                for (int t = 0; t < NT; ++t) s[t] = dp_group(s[t], w1, ld256((const uint8_t*)act[t] + base + 32), sc1);
            }
            {
                const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
                int32_t pr3; std::memcpy(&pr3, &sc16[8 * h + 6], 4);
                const __m256i sc3 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr3), pick);
                for (int t = 0; t < NT; ++t) s[t] = dp_group(s[t], w3, ld256((const uint8_t*)act[t] + base + 96), sc3);
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

template<int NT>
STRATA_KQ_NOINLINE STRATA_KQ_AVXVNNI_FN static void q5_1_dot_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 24;
        if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 24), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
        const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
        const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
        const __m256i q5 = _mm256_or_si256(nib, fifth);
        const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 36;
            const __m256i lanes = _mm256_dpbusd_avx_epi32(zero, q5, ld256(yb + 4));
            acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
            summs[t] += mw * h2f(ld16(yb + 2));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + summs[t];
}

}  // namespace vnni
#endif  // STRATA_AVXVNNI
