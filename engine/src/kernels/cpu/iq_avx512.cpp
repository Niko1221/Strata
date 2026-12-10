// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).  IQ1_M stays on ggml-cpu (no shipped
// model has IQ1_M expert rows: the 'Coder IQ1_M' pack's gate/up are IQ2_S / IQ3_XXS / IQ3_S).
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
const bool gather = [] {
    const char* v = std::getenv("STRATA_IQ_GATHER");
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : cpu_gather_fast();
}();
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// 8x 64-bit table lookups assembled in vector registers (vbroadcastsd + vpblendd + vinserti64x4): avoids scalar GPR->ZMM packs when !gather
inline __m256i tab4_u64(const uint64_t* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256i va = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + a)));
    const __m256i vb = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + b)));
    const __m256i vc = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + c)));
    const __m256i vd = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + d)));
    return _mm256_blend_epi32(_mm256_blend_epi32(va, vb, 0x0C), _mm256_blend_epi32(vc, vd, 0xC0), 0xF0);
}
inline __m512i tab8_u64(const uint64_t* t, size_t i0, size_t i1, size_t i2, size_t i3,
                        size_t i4, size_t i5, size_t i6, size_t i7) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(tab4_u64(t, i0, i1, i2, i3)), tab4_u64(t, i4, i5, i6, i7), 1);
}
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : tab8_u64(iq2xxs_grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24,
                              b0 & 255, (b0 >> 8) & 255, (b0 >> 16) & 255, b0 >> 24);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                              v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = tab8_u64(iq2s_grid, qs[0] | ((h0 << 8) & 0x300), qs[1] | ((h0 << 6) & 0x300),
                     qs[2] | ((h0 << 4) & 0x300), qs[3] | ((h0 << 2) & 0x300),
                     qs[4] | ((h1 << 8) & 0x300), qs[5] | ((h1 << 6) & 0x300),
                     qs[6] | ((h1 << 4) & 0x300), qs[7] | ((h1 << 2) & 0x300));
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        // E-2: one gather of the 16 grid words (the scalar lookups assembled with set_epi32 cost ~30 uops)
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)), _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)), _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales4(ls0, ls0, ls1, ls1);
    }
};

template <bool Singleton> struct RowAccumulator;
template <> struct RowAccumulator<false> { using Type = __m512; };
template <> struct RowAccumulator<true> { using Type = __m256; };

template <int TY, int NT, bool Singleton = false>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename RowAccumulator<Singleton>::Type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Fmt<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                // Preserve ggml AVX2's eight integer lanes BEFORE floating conversion.
                const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]),
                                                       _mm512_extracti64x4_epi64(acci[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                         _mm256_cvtepi32_ps(folded), accf[t]);
            }
        } else {
            const float dx = h2f(u16(blk)) * Fmt<TY>::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) {
            __m128 sum = _mm256_extractf128_ps(accf[t], 1);
            sum = _mm_add_ps(sum, _mm256_castps256_ps128(accf[t]));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            res[t] = Fmt<TY>::K * _mm_cvtss_f32(sum);
        }
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT, Singleton>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT, Singleton>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, bool Singleton = false>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

template <int TY>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}


// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512x_supported() asks for it.)
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

template <int TY> struct FmtX : Fmt<TY> {};
template <> struct FmtX<16> : Fmt<16> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : tab8_u64(iq2xxs_grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24,
                              b0 & 255, (b0 >> 8) & 255, (b0 >> 16) & 255, b0 >> 24);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};
template <> struct FmtX<17> : Fmt<17> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : tab8_u64(iq2xs_grid, v[0] & 511, v[1] & 511, v[2] & 511, v[3] & 511,
                              v[4] & 511, v[5] & 511, v[6] & 511, v[7] & 511);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};
template <> struct FmtX<18> : Fmt<18> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// ---- the DeepSeek CPU lane's exact rows (iq512x_rows): the same 64-value decode, but summed as ggml's AVX2 dots sum, so a
// token's row is ggml-cpu's vec_dot bit for bit at any number of tokens: the integer sums of a block fold to ggml's eight lanes
// (low half = the even 32-value chunk, high half = the odd one), the block scale is f16(d) * y.d, eight float lanes accumulate
// across blocks, and K * ggml's hsum comes last.  vpdpwssd is the madd and the add in one.
inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int TY, int NT>
inline void row_dot_x(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FmtX<TY>::bytes;
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = FmtX<TY>::K * hsum8_ggml(accf[t]);
}

template <int TY, int NT>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_x<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

// many tokens an expert (the prompt): signed int8 weights decoded once per block, activations as u8 (q8 + 128, once a call),
// sum(w * q) = sum(w * (q + 128)) - 128 * sum(w) with the second sum once a weight block; tokens in tiles of 16 and rows in
// groups of 8 so the tile's slice of a block and the group's accumulators stay in L1 (the AVX2 form's layout)
template <int TY>
void dot_rows_wide(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int T, float* const* out, int r0, int r1) {
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    static thread_local std::vector<uint8_t> ubuf;
    static thread_local std::vector<float> accb;
    ubuf.resize((size_t) (T < kTile ? T : kTile) * n);
    accb.resize((size_t) kRows * kTile * 8);
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1), flip = _mm512_set1_epi8((char) 0x80);
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int tt = T - t0 < kTile ? T - t0 : kTile;
        const block_q8_K* y[kTile];
        for (int t = 0; t < tt; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            uint8_t* u = ubuf.data() + (size_t) t * n;
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    _mm512_storeu_si512((void*) (u + (size_t) i * 256 + 64 * j),
                                        _mm512_xor_si512(_mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)), flip));
        }
        for (int rg = r0; rg < r1; rg += kRows) {
            const int rr = r1 - rg < kRows ? r1 - rg : kRows;
            for (int k = 0; k < rr * tt; ++k) _mm256_storeu_ps(&accb[(size_t) k * 8], _mm256_setzero_ps());
            for (int i = 0; i < nb; ++i)
                for (int q = 0; q < rr; ++q) {
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + (size_t) i * FmtX<TY>::bytes;
                    if (prefetch_ahead > 0) {
                        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                        _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i g, s;
                        __mmask64 m;
                        FmtX<TY>::decode(blk, j, g, m, s);
                        w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                        sc[j] = s;
                        corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = ubuf.data() + (size_t) t * n + (size_t) i * 256;
                        __m512i a = zero;
                        for (int j = 0; j < 4; ++j)
                            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_loadu_si512((const void*) (u + 64 * j)), w8[j]), sc[j]);
                        const __m256i s = _mm256_sub_epi32(fold256(a), corr128);
                        float* ap = accq + (size_t) t * 8;
                        _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), _mm256_loadu_ps(ap)));
                    }
                }
            for (int q = 0; q < rr; ++q)
                for (int t = 0; t < tt; ++t)
                    out[t0 + t][rg + q] = FmtX<TY>::K * hsum8_ggml(_mm256_loadu_ps(&accb[((size_t) q * tt + t) * 8]));
        }
    }
}

template <int TY>
void dot_rows_x_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: dot_rows_x<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows_x<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows_x<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows_x<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows_x<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows_x<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        default: dot_rows_wide<TY>(w, row_bytes, n, act, nt, out, r0, r1); break;
    }
}


// ---- IQ1_S (19) & IQ1_M (29), AVX-512 VNNI (F/BW/VL/DQ/VNNI + BMI2, no VBMI/BITALG), 1..6 tokens:
// ggml's AVX2 dot bit for bit.  Because iq1s_grid bytes are in {-1, 0, +1} and sub-block scales are in {1..15},
// |g| * sc fits in u8 (0..15) so each 64-value step uses one maskz_mov + one vpdpbusd instead of abs + maddubs + dpwssd.
inline int hsum_i32_8(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

template <int NT, int J>
inline void iq1s_step(const uint8_t* qs, const uint8_t* qh_bytes, __m512i ls8, __m512i zero,
                      const __m512i* yvs, __m512i* acc) {
    const uint32_t q0 = u32(qs + 8 * J), q1 = u32(qs + 8 * J + 4), h01 = u32(qh_bytes + 4 * J);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(h01 & 0xffffu, 0x0700070007000700ULL);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64(h01 >> 16, 0x0700070007000700ULL);
    const __m512i g = tab8_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff,
                               p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT>
void rows_1s(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_dup = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll,
                                          0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll,
                                          0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll);
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            float acc10[NT], acc11[NT];
            for (int t = 0; t < NT; ++t) {
                accf0[t] = accf1[t] = _mm256_setzero_ps();
                acc10[t] = acc11[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                if (prefetch_ahead > 0) {
                    _mm_prefetch((const char*) b0 + prefetch_ahead, _MM_HINT_T0);
                    _mm_prefetch((const char*) b1 + prefetch_ahead, _MM_HINT_T0);
                }
                const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                const __m512i lsb0 = _mm512_broadcast_i32x4(ls0);
                const __m512i lsb1 = _mm512_broadcast_i32x4(ls1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = zero;
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s0), zero, yvs, a0);
                    iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s0), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s1), zero, yvs, a0);
                    iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s1), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s2), zero, yvs, a0);
                    iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s2), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(lsb0, c_s3), zero, yvs, a0);
                    iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(lsb1, c_s3), zero, yvs, a1);
                }
                const float dx0 = h2f(u16(b0)), dx1 = h2f(u16(b1));
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float d0 = y[t][i].d * dx0, d1 = y[t][i].d * dx1;
                    accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(fold256(a0[t])), accf0[t]);
                    acc10[t] += d0 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                    accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(fold256(a1[t])), accf1[t]);
                    acc11[t] += d1 * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                }
            }
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum8_ggml(accf0[t]) + IQ1S_DELTA * acc10[t];
                out[t][r + 1] = hsum8_ggml(accf1[t]) + IQ1S_DELTA * acc11[t];
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        float acc1[NT];
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_setzero_ps();
            acc1[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * sizeof(block_iq1_s);
            if (prefetch_ahead > 0) _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
            const __m128i qh = _mm_loadu_si128((const __m128i*) (b + 34));
            const __m128i ls = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), c_mask7), 1), c_one16);
            const __m256i sl = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls, _mm_or_si128(qh, c_one16))));
            const __m512i lsb = _mm512_broadcast_i32x4(ls);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = zero;
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s0), zero, yvs, a);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s1), zero, yvs, a);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s2), zero, yvs, a);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(b + 2, b + 34, _mm512_shuffle_epi8(lsb, c_s3), zero, yvs, a);
            }
            const float dx = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float d = y[t][i].d * dx;
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold256(a[t])), accf[t]);
                acc1[t] += d * (float) hsum_i32_8(_mm256_madd_epi16(bs, sl));
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(accf[t]) + IQ1S_DELTA * acc1[t];
    }
}

void rows_1s_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* o[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; o[t] = out[t0 + t]; }
        switch (k) {
            case 1: rows_1s<1>(w, rb, n, y, o, r0, r1); break;
            case 2: rows_1s<2>(w, rb, n, y, o, r0, r1); break;
            case 3: rows_1s<3>(w, rb, n, y, o, r0, r1); break;
            case 4: rows_1s<4>(w, rb, n, y, o, r0, r1); break;
            case 5: rows_1s<5>(w, rb, n, y, o, r0, r1); break;
            default: rows_1s<6>(w, rb, n, y, o, r0, r1); break;
        }
    }
}

template <int NT>
void gu_fused_1s(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_dup = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll, 0x0202020202020202ll,
                                          0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll, 0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll, 0x0606060606060606ll,
                                          0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll, 0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all, 0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll, 0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell, 0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll, 0x0c0c0c0c0c0c0c0cll);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 accfg[NT], accfu[NT];
        float acc1g[NT], acc1u[NT];
        for (int t = 0; t < NT; ++t) {
            accfg[t] = accfu[t] = _mm256_setzero_ps();
            acc1g[t] = acc1u[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = gr + (size_t) i * sizeof(block_iq1_s);
            const uint8_t* bu = ur + (size_t) i * sizeof(block_iq1_s);
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) bg + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) bu + prefetch_ahead, _MM_HINT_T0);
            }
            const __m128i qhg = _mm_loadu_si128((const __m128i*) (bg + 34));
            const __m128i qhu = _mm_loadu_si128((const __m128i*) (bu + 34));
            const __m128i lsg = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg, 12), c_mask7), 1), c_one16);
            const __m128i lsu = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu, 12), c_mask7), 1), c_one16);
            const __m256i slg = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg, _mm_or_si128(qhg, c_one16))));
            const __m256i slu = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu, _mm_or_si128(qhu, c_one16))));
            const __m512i lsbg = _mm512_broadcast_i32x4(lsg);
            const __m512i lsbu = _mm512_broadcast_i32x4(lsu);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = zero;
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s0), zero, yvs, ag);
                iq1s_step<NT, 0>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s0), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s1), zero, yvs, ag);
                iq1s_step<NT, 1>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s1), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s2), zero, yvs, ag);
                iq1s_step<NT, 2>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s2), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsbg, c_s3), zero, yvs, ag);
                iq1s_step<NT, 3>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsbu, c_s3), zero, yvs, au);
            }
            const float dxg = h2f(u16(bg)), dxu = h2f(u16(bu));
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float dg = y[t][i].d * dxg, du = y[t][i].d * dxu;
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(fold256(ag[t])), accfg[t]);
                acc1g[t] += dg * (float) hsum_i32_8(_mm256_madd_epi16(bs, slg));
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(fold256(au[t])), accfu[t]);
                acc1u[t] += du * (float) hsum_i32_8(_mm256_madd_epi16(bs, slu));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = hsum8_ggml(accfg[t]) + IQ1S_DELTA * acc1g[t];
            const float u = hsum8_ggml(accfu[t]) + IQ1S_DELTA * acc1u[t];
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

void gu_fused_1s_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* f[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; f[t] = ff[t0 + t]; }
        switch (k) {
            case 1: gu_fused_1s<1>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 2: gu_fused_1s<2>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 3: gu_fused_1s<3>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 4: gu_fused_1s<4>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 5: gu_fused_1s<5>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            default: gu_fused_1s<6>(blob, gu_row, up_off, n, y, f, r0, r1); break;
        }
    }
}

// ---- IQ1_M (29), AVX-512 VNNI, 1..6 tokens: in-register pair sums (no thread_local scratch pass),
// maskz_mov + single vpdpbusd for the grid dot, 2-row unrolled down and fused gate/up.
template <int NT>
inline void iq1m_step(const uint8_t* b, int j, __m512i sc512, __m512i sc_idx, __m512i zero,
                      const __m512i* yvs, const __m512i* ypair, __m512i* acc, __m512i* accd) {
    const uint32_t q0 = u32(b + 8 * j), q1 = u32(b + 8 * j + 4), h32 = u32(b + 32 + 4 * j);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(h32 & 0x7777u, 0x0f000f000f000f00ULL);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64((h32 >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
    const __m512i g = tab8_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff,
                               p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m512i sc16 = _mm512_permutexvar_epi16(sc_idx, sc512);
    const __m512i sc8 = _mm512_or_si512(sc16, _mm512_slli_epi16(sc16, 8));
    const __mmask32 dneg = (__mmask32) (_pdep_u32(_pext_u32(h32, 0x88888888u), 0x11111111u) * 15u);
    const __m512i ssc = _mm512_mask_sub_epi16(sc16, dneg, zero, sc16);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_sc = _mm512_maskz_mov_epi8(nz, sc8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_sc, ys);
        accd[t] = _mm512_dpwssd_epi32(accd[t], ypair[t], ssc);
    }
}

template <int NT>
void rows_m(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7), c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(12, 12, 12, 12, 12, 12, 12, 12, 8, 8, 8, 8, 8, 8, 8, 8,
                                            4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 a0f[NT], a0d[NT], a1f[NT], a1d[NT];
            for (int t = 0; t < NT; ++t) a0f[t] = a0d[t] = a1f[t] = a1d[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_m);
                if (prefetch_ahead > 0) {
                    _mm_prefetch((const char*) b0 + prefetch_ahead, _MM_HINT_T0);
                    _mm_prefetch((const char*) b1 + prefetch_ahead, _MM_HINT_T0);
                }
                const uint64_t sw0 = u64(b0 + 48), sw1 = u64(b1 + 48);
                const uint16_t d0h = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
                const uint16_t d1h = (uint16_t) (((sw1 >> 12) & 0x000f) | ((sw1 >> 24) & 0x00f0) | ((sw1 >> 36) & 0x0f00) | ((sw1 >> 48) & 0xf000));
                __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
                sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
                __m256i sc1 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw1), c_shifts), c_mask7);
                sc1 = _mm256_add_epi16(_mm256_add_epi16(sc1, sc1), c_one16);
                const __m512i sc0_512 = _mm512_castsi256_si512(sc0), sc1_512 = _mm512_castsi256_si512(sc1);
                __m512i s0[NT], sd0[NT], s1[NT], sd1[NT];
                for (int t = 0; t < NT; ++t) s0[t] = sd0[t] = s1[t] = sd1[t] = zero;
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                    }
                    iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, s0, sd0);
                    iq1m_step<NT>(b1, j, sc1_512, c_idx[j], zero, yvs, ypair, s1, sd1);
                }
                const float dx0 = h2f(d0h), dx1 = h2f(d1h);
                for (int t = 0; t < NT; ++t) {
                    const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0), d1 = _mm256_set1_ps(y[t][i].d * dx1);
                    a0f[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(fold256(s0[t])), a0f[t]);
                    a0d[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(fold256(sd0[t])), a0d[t]);
                    a1f[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(fold256(s1[t])), a1f[t]);
                    a1d[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(fold256(sd1[t])), a1d[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum8_ggml(a0f[t]) + IQ1M_DELTA * hsum8_ggml(a0d[t]);
                out[t][r + 1] = hsum8_ggml(a1f[t]) + IQ1M_DELTA * hsum8_ggml(a1d[t]);
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) a1[t] = a2[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq1_m);
            if (prefetch_ahead > 0) _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
            const uint64_t sw = u64(blk + 48);
            const uint16_t d16 = (uint16_t) (((sw >> 12) & 0x000f) | ((sw >> 24) & 0x00f0) | ((sw >> 36) & 0x0f00) | ((sw >> 48) & 0xf000));
            __m256i sc = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw), c_shifts), c_mask7);
            sc = _mm256_add_epi16(_mm256_add_epi16(sc, sc), c_one16);
            const __m512i sctab = _mm512_castsi256_si512(sc);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                }
                iq1m_step<NT>(blk, j, sctab, c_idx[j], zero, yvs, ypair, s1, s2);
            }
            const float dx = h2f(d16);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
                a1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s1[t])), a1[t]);
                a2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s2[t])), a2[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(a1[t]) + IQ1M_DELTA * hsum8_ggml(a2[t]);
    }
}

void rows_m_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* o[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; o[t] = out[t0 + t]; }
        switch (k) {
            case 1: rows_m<1>(w, rb, n, y, o, r0, r1); break;
            case 2: rows_m<2>(w, rb, n, y, o, r0, r1); break;
            case 3: rows_m<3>(w, rb, n, y, o, r0, r1); break;
            case 4: rows_m<4>(w, rb, n, y, o, r0, r1); break;
            case 5: rows_m<5>(w, rb, n, y, o, r0, r1); break;
            default: rows_m<6>(w, rb, n, y, o, r0, r1); break;
        }
    }
}

template <int NT>
void gu_fused_1m(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7), c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(12, 12, 12, 12, 12, 12, 12, 12, 8, 8, 8, 8, 8, 8, 8, 8,
                                            4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 agf[NT], agd[NT], auf[NT], aud[NT];
        for (int t = 0; t < NT; ++t) agf[t] = agd[t] = auf[t] = aud[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = gr + (size_t) i * sizeof(block_iq1_m);
            const uint8_t* bu = ur + (size_t) i * sizeof(block_iq1_m);
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) bg + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) bu + prefetch_ahead, _MM_HINT_T0);
            }
            const uint64_t swg = u64(bg + 48), swu = u64(bu + 48);
            const uint16_t dgh = (uint16_t) (((swg >> 12) & 0x000f) | ((swg >> 24) & 0x00f0) | ((swg >> 36) & 0x0f00) | ((swg >> 48) & 0xf000));
            const uint16_t duh = (uint16_t) (((swu >> 12) & 0x000f) | ((swu >> 24) & 0x00f0) | ((swu >> 36) & 0x0f00) | ((swu >> 48) & 0xf000));
            __m256i scg = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swg), c_shifts), c_mask7);
            scg = _mm256_add_epi16(_mm256_add_epi16(scg, scg), c_one16);
            __m256i scu = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swu), c_shifts), c_mask7);
            scu = _mm256_add_epi16(_mm256_add_epi16(scu, scu), c_one16);
            const __m512i scg512 = _mm512_castsi256_si512(scg), scu512 = _mm512_castsi256_si512(scu);
            __m512i sg[NT], sdg[NT], su[NT], sdu[NT];
            for (int t = 0; t < NT; ++t) sg[t] = sdg[t] = su[t] = sdu[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one8, yvs[t]);
                }
                iq1m_step<NT>(bg, j, scg512, c_idx[j], zero, yvs, ypair, sg, sdg);
                iq1m_step<NT>(bu, j, scu512, c_idx[j], zero, yvs, ypair, su, sdu);
            }
            const float dxg = h2f(dgh), dxu = h2f(duh);
            for (int t = 0; t < NT; ++t) {
                const __m256 dg = _mm256_set1_ps(y[t][i].d * dxg), du = _mm256_set1_ps(y[t][i].d * dxu);
                agf[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(fold256(sg[t])), agf[t]);
                agd[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(fold256(sdg[t])), agd[t]);
                auf[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(fold256(su[t])), auf[t]);
                aud[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(fold256(sdu[t])), aud[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = hsum8_ggml(agf[t]) + IQ1M_DELTA * hsum8_ggml(agd[t]);
            const float u = hsum8_ggml(auf[t]) + IQ1M_DELTA * hsum8_ggml(aud[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

void gu_fused_1m_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* f[6];
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_K*) act[t0 + t]; f[t] = ff[t0 + t]; }
        switch (k) {
            case 1: gu_fused_1m<1>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 2: gu_fused_1m<2>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 3: gu_fused_1m<3>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 4: gu_fused_1m<4>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            case 5: gu_fused_1m<5>(blob, gu_row, up_off, n, y, f, r0, r1); break;
            default: gu_fused_1m<6>(blob, gu_row, up_off, n, y, f, r0, r1); break;
        }
    }
}

}  // namespace

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// The linked ggml AVX2 singleton order, for the formats validated against its production dot.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 18: gu_rows_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

bool iq512_gather_on() noexcept { return gather; }

bool iq512x_supported(int type) noexcept {
    if (type == 19 || type == 29) return true;
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22);
}

void iq512x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    switch (type) {
        case 16: dot_rows_x_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_x_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_x_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 19: rows_1s_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_x_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_x_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_x_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: rows_m_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// ---- gate + up in ONE pass over the activations (the idea of PR 5243's row_gu_dot, bsorensen110): the weights of the two rows are decoded side by
// side and each token's 64 activation bytes are loaded once and applied to both.  The sums are ggml's AVX2 dot's (the integer lanes folded to eight,
// f16 scale times y.d, eight float lanes, its hsum, K last), so a token's gate and up are ggml-cpu's vec_dot bit for bit at any token count: the
// same bits as the one-token path of native_expert.cpp (which runs ggml's dot), and the 2+ token rows differ from the 16-lane i-quant rows by
// rounding only.  The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from VPOPCNTDQ (FmtX).
namespace {

template <int TY, int NT>
void gu_fused(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 ag[NT], au[NT];
        for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* gb = gr + (size_t) i * FmtX<TY>::bytes;
            const uint8_t* ub = ur + (size_t) i * FmtX<TY>::bytes;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) gb + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) gb + prefetch_ahead + 64, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead + 64, _MM_HINT_T0);
            }
            __m512i ig[NT], iu[NT];
            for (int t = 0; t < NT; ++t) ig[t] = iu[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i gg, gs, ug, us;
                __mmask64 gm, um;
                FmtX<TY>::decode(gb, j, gg, gm, gs);
                FmtX<TY>::decode(ub, j, ug, um, us);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ig[t] = _mm512_dpwssd_epi32(ig[t], _mm512_maddubs_epi16(gg, _mm512_mask_sub_epi8(yv, gm, zero, yv)), gs);
                    iu[t] = _mm512_dpwssd_epi32(iu[t], _mm512_maddubs_epi16(ug, _mm512_mask_sub_epi8(yv, um, zero, yv)), us);
                }
            }
            const float dg = h2f(u16(gb)), du = h2f(u16(ub));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                ag[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg * yd), _mm256_cvtepi32_ps(fold256(ig[t])), ag[t]);
                au[t] = _mm256_fmadd_ps(_mm256_set1_ps(du * yd), _mm256_cvtepi32_ps(fold256(iu[t])), au[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = FmtX<TY>::K * hsum8_ggml(ag[t]), u = FmtX<TY>::K * hsum8_ggml(au[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

template <int TY>
void gu_fused_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_fused<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_fused<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_fused<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_fused<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_fused<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_fused<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 6) {
                const int k = nt - t0 < 6 ? nt - t0 : 6;
                gu_fused_nt<TY>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
    }
}

}  // namespace

bool iq512f_supported(int type) noexcept {
    if (type == 19 || type == 29) return true;
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22);
}

void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_fused_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_fused_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_fused_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 19: gu_fused_1s_nt(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_fused_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_fused_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 29: gu_fused_1m_nt(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks a vector, the weights of a block pair decoded once for
// every token.  The arithmetic is ggml-cpu's AVX2 dot, order for order: per block the 8 integer lanes (values 4l .. 4l+3 of the
// block, one vpdpbusd lane each), converted, scaled by f16(dx) * f16(dy) and fused into ONE eight-lane float accumulator in block order,
// hsum last: a token's row is ggml-cpu's dot bit for bit.  An odd block count ends on a 256-bit block.  (An IQ4_NL version of the same
// shape measured 5-11% SLOWER than iq4nl256_down_rows on Zen 4 at 2-4 tokens and was dropped.)
namespace {

inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a Q5_0 block: the nibble (low plane, then high plane) minus 16 where the fifth bit is clear
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)), _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const int nb = n / 32;
    const int pf = prefetch_ahead;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            if (pf > 0) { _mm_prefetch((const char*) b0 + pf, _MM_HINT_T0); _mm_prefetch((const char*) b0 + pf + 64, _MM_HINT_T0); }
            const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b0)), q50_weights((const block_q5_0*) (b0 + kBlk)), 1);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            const float d1 = h2f(((const block_q5_0*) (b0 + kBlk))->d);
            const __m512i aw = _mm512_abs_epi8(wq);
            const __mmask64 neg = _mm512_movepi8_mask(wq);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, _mm512_mask_sub_epi8(yv, neg, _mm512_setzero_si512(), yv));
                const __m256 lo = _mm256_cvtepi32_ps(_mm512_castsi512_si256(p));
                const __m256 hi = _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(p, 1));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), lo, acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), hi, acc[t]);
            }
        }
        if (ib < nb) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            const __m256i wq = q50_weights((const block_q5_0*) b0);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
            }
    }
}

}  // namespace

void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

}  // namespace strata::kernels::cpu
