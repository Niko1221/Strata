// exl3_avx2_kern.inc - Parameterized 256-bit AVX2 / AVX-VNNI EXL3 CPU compute kernels.
// Included twice by exl3_cpu.cpp: once with EXL3_K_VNNI=0 (AVX2) and once with EXL3_K_VNNI=1 (VEX AVX-VNNI).
#ifndef EXL3_K_VNNI
#define EXL3_K_VNNI 0
#endif

struct Avx2Consts {
    __m256i mult, ones8, ones16, low16;
};
EXL3_K_INLINE Avx2Consts avx2_consts() {
    return {_mm256_set1_epi32((int) kMul1), _mm256_set1_epi8(1), _mm256_set1_epi16(1), _mm256_set1_epi32(0xffff)};
}

// row R's half H: its 8 states, and their codebook byte sums as F32
template <int K, int R, int H>
EXL3_K_INLINE __m256 avx2_sums(const __m256i (&C)[K], const Avx2Consts& k) {
    constexpr const Avx2Tab<K>& T = kAvx2Tab<K>;
    constexpr int sh = T.sh[R][H];
    const __m256i b = avx2_gather<K, R, H, 1>(C);
    __m256i st;
    if constexpr (T.one[R][H] && sh == 16) {
        st = _mm256_srli_epi32(b, 16);
    } else if constexpr (T.one[R][H]) {
        st = _mm256_and_si256(_mm256_srli_epi32(b, sh), k.low16);
    } else {
        const __m256i a = avx2_gather<K, R, H, 0>(C);
        st = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(b, sh), _mm256_slli_epi32(a, 32 - sh)), k.low16);
    }
#if EXL3_K_VNNI
    return _mm256_cvtepi32_ps(
        _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_mullo_epi32(st, k.mult), k.ones8));
#else
    return _mm256_cvtepi32_ps(
        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32(st, k.mult), k.ones8), k.ones16));
#endif
}

template <int K, int R>
EXL3_K_INLINE void avx2_rows(const __m256i (&C)[K], const float* xk, __m256& lo, __m256& hi, const Avx2Consts& k) {
    if constexpr (R < 16) {
        const __m256 xv = _mm256_broadcast_ss(xk + R);
        lo = _mm256_fmadd_ps(avx2_sums<K, R, 0>(C, k), xv, lo);
        hi = _mm256_fmadd_ps(avx2_sums<K, R, 1>(C, k), xv, hi);
        avx2_rows<K, R + 1>(C, xk, lo, hi, k);
    }
}

template <int K>
EXL3_K_FN void band_avx2(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* out /* 128 */) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2];   // the band's 8 tiles (16 registers: in memory, a tile's two taken at a time)
    for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        // the band's 8 tiles of this slice are contiguous; the next slices' are one row of tiles on
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk = xh + ks * 16;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            __m256 lo = acc[t][0], hi = acc[t][1];
            avx2_rows<K, 0>(C, xk, lo, hi, k);
            acc[t][0] = lo;
            acc[t][1] = hi;
        }
    }
    for (int t = 0; t < 8; ++t) {
        _mm256_storeu_ps(out + t * 16, acc[t][0]);
        _mm256_storeu_ps(out + t * 16 + 8, acc[t][1]);
    }
}

// band_avx2 for N activations at once, as band_avx512_n: a half row's states summed once, then one FMA per
// activation - activation i's FMAs are band_avx2's for it alone, in its order, so out[i] is the same bit for bit.
// Up to 3 activations both halves of a tile at once (2N accumulators, one broadcast a row and activation); more, a
// tile's halves one after the other (N accumulators, not 2N: 16 registers) - 2 activations 1.55 -> 1.34 ms an
// expert-token on one Zen 3 core, 3: 1.18 -> 1.11
template <int N, int... I>
EXL3_K_INLINE void avx2_fma_n(__m256 f, const float* const (&xk)[N], int r, __m256 (&a)[N],
                                 std::integer_sequence<int, I...>) {
    ((a[I] = _mm256_fmadd_ps(f, _mm256_broadcast_ss(xk[I] + r), a[I])), ...);
}
template <int K, int N, int H, int R>
EXL3_K_INLINE void avx2_rows_n(const __m256i (&C)[K], const float* const (&xk)[N], __m256 (&a)[N],
                                  const Avx2Consts& k) {
    if constexpr (R < 16) {
        avx2_fma_n<N>(avx2_sums<K, R, H>(C, k), xk, R, a, std::make_integer_sequence<int, N>{});
        avx2_rows_n<K, N, H, R + 1>(C, xk, a, k);
    }
}
template <int N, int... I>
EXL3_K_INLINE void avx2_fma_n2(__m256 f0, __m256 f1, const float* const (&xk)[N], int r, __m256 (&lo)[N],
                                  __m256 (&hi)[N], std::integer_sequence<int, I...>) {
    ((lo[I] = _mm256_fmadd_ps(f0, _mm256_broadcast_ss(xk[I] + r), lo[I]),
      hi[I] = _mm256_fmadd_ps(f1, _mm256_broadcast_ss(xk[I] + r), hi[I])),
     ...);
}
template <int K, int N, int R>
EXL3_K_INLINE void avx2_rows_n2(const __m256i (&C)[K], const float* const (&xk)[N], __m256 (&lo)[N],
                                   __m256 (&hi)[N], const Avx2Consts& k) {
    if constexpr (R < 16) {
        avx2_fma_n2<N>(avx2_sums<K, R, 0>(C, k), avx2_sums<K, R, 1>(C, k), xk, R, lo, hi,
                       std::make_integer_sequence<int, N>{});
        avx2_rows_n2<K, N, R + 1>(C, xk, lo, hi, k);
    }
}
template <int K, int N>
EXL3_K_FN void band_avx2_n(const Exl3Part& m, const float* const* xh, int tc0, int ks0, int ks1,
                           float* const* out /* N x 128 */) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2][N];
    for (int t = 0; t < 8; ++t)
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < N; ++i) acc[t][h][i] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i) lo[i] = acc[t][0][i], hi[i] = acc[t][1][i];
                avx2_rows_n2<K, N, 0>(C, xk, lo, hi, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = lo[i], acc[t][1][i] = hi[i];
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = acc[t][0][i];
                avx2_rows_n<K, N, 0, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = a[i], a[i] = acc[t][1][i];
                avx2_rows_n<K, N, 1, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][1][i] = a[i];
            }
        }
    }
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 8; ++t) {
            _mm256_storeu_ps(out[i] + t * 16, acc[t][0][i]);
            _mm256_storeu_ps(out[i] + t * 16 + 8, acc[t][1][i]);
        }
}

// #188's split-K piece (rows_avx512_n) on the AVX2 tier: slices [ks0, ks1) of EVERY column for N activations, the
// tile rows in memory order, a tile's sums in acc between slices; each row's decode and FMAs are band_avx2's, so acc[i]
// is the band kernel's for its columns and xh[i] alone, bit for bit (and rows_avx512_n's)
template <int K, int N>
EXL3_K_FN void rows_avx2_n(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                           float* const* acc) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 8) _mm256_storeu_ps(acc[i] + c, _mm256_setzero_ps());
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = t0; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * W;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W : row + row_words + (size_t) (t + 16 - span) * W;
            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
            __m256i C[K];
            avx2_classes<K>(w, C);
            if constexpr (N == 1) {
                __m256 lo = _mm256_loadu_ps(acc[0] + t * 16), hi = _mm256_loadu_ps(acc[0] + t * 16 + 8);
                avx2_rows<K, 0>(C, xk[0], lo, hi, k);
                _mm256_storeu_ps(acc[0] + t * 16, lo);
                _mm256_storeu_ps(acc[0] + t * 16 + 8, hi);
            } else if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i)
                    lo[i] = _mm256_loadu_ps(acc[i] + t * 16), hi[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n2<K, N, 0>(C, xk, lo, hi, k);
                for (int i = 0; i < N; ++i)
                    _mm256_storeu_ps(acc[i] + t * 16, lo[i]), _mm256_storeu_ps(acc[i] + t * 16 + 8, hi[i]);
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = _mm256_loadu_ps(acc[i] + t * 16);
                avx2_rows_n<K, N, 0, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16, a[i]), a[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n<K, N, 1, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16 + 8, a[i]);
            }
        }
    }
}

// #188's band GEMM (decode_chunk + gemm_tile) on the AVX2 tier: a chunk of a band's byte sums decoded once into F32,
// then TB activations x 32 columns a pass, the sums in registers (12 of the 16 with TB 3) - each column's FMAs in the
// band kernel's order (k ascending; x w + a as band_avx2's s x + a), so the same bits as gemm_tile on AVX-512
template <int K, int R>
EXL3_K_INLINE void avx2_decode_rows(const __m256i (&C)[K], float* wr, int t, const Avx2Consts& k) {
    if constexpr (R < 16) {
        _mm256_store_ps(wr + R * 128 + t * 16, avx2_sums<K, R, 0>(C, k));
        _mm256_store_ps(wr + R * 128 + t * 16 + 8, avx2_sums<K, R, 1>(C, k));
        avx2_decode_rows<K, R + 1>(C, wr, t, k);
    }
}
template <int K>
EXL3_K_FN void decode_chunk_avx2(const Exl3Part& m, int tc0, int ks0, int ks1, float* wc /* (ks1 - ks0) 16 x 128 */) {
    constexpr int W = 8 * K;
    const size_t row_words = (size_t) (m.n / 16) * W;
    const Avx2Consts k = avx2_consts();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        float* wr = wc + (size_t) (ks - ks0) * 16 * 128;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            avx2_decode_rows<K, 0>(C, wr, t, k);
        }
    }
}
