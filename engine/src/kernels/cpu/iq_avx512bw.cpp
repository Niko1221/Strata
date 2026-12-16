// src/kernels/cpu/iq_avx512bw.cpp - the AVX-512BW tier: i-quant expert rows for the CPUs that have AVX-512 F/BW/DQ/VL and no
// VNNI (Skylake-X / Skylake-SP / Skylake-W, 2017-2018).  iq_avx512.cpp needs VNNI's dot products, so these CPUs ran the AVX-2 rows;
// these rows use the wider integer instructions they do have (masked byte operations, 32 and 64 lanes a step) and no VNNI,
// VBMI or gather instruction.  Every row gives the bits of the path it replaces: the one-token dot's float order
// (GgmlOrder: hsum8_ggml) or the AVX-2 multi-token rows' (hsum8_iq256), each integer sum exact.
//
// Two widths, for how these CPUs lower their clock under AVX-512 (a Skylake core drops it in two steps, the second under heavy
// 512-bit work):
//   - NT <= 4 (a decode window): 256-bit AVX-512VL + BW only, no ZMM, so the core keeps the AVX-2 frequency.  32 YMM registers,
//     the sign handling in one masked vpsubb, scale vectors from constexpr tables.
//   - NT >= 5 (the CPU share of the prompt): 512-bit integer ops only, no 512-bit float op; the tokens' sums stay in ZMM until
//     one fold per block.
// No static initialiser and no template code here (tools/check_isa_guard.py, #2324): the tables are constexpr.

#include "strata/kernels/cpu/iq_avx512bw.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(_MSC_VER) && !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__))
#error "iq_avx512bw.cpp needs AVX-512 F, BW, DQ, and VL"
#endif

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// Exact hsum_float_8 of x86_helpers.inc / dot_avx2.cpp: ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7))
inline float hsum8_ggml(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Exact hsum8 of iq_avx2.cpp: ((v0+v4)+(v1+v5)) + ((v2+v6)+(v3+v7))
inline float hsum8_iq256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline __m256i fold256(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

// E-2 (iq_avx512.cpp), the same switch: STRATA_IQ_PREFETCH is the distance in bytes (0 = off, default 2048).
inline int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

inline void pf_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
}

struct ScaleTables {
    alignas(64) int16_t s32[16][16];    // all 16 lanes = 2*s + 1
    alignas(64) int16_t s16[256][16];   // lanes 0..7 = 2*(b&15)+1, 8..15 = 2*(b>>4)+1
    constexpr ScaleTables() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
alignas(64) static constexpr ScaleTables kSc{};

inline __m512i sc512_pair(int s0, int s1) {
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_load_si256((const __m256i*) kSc.s32[s0])),
        _mm256_load_si256((const __m256i*) kSc.s32[s1]), 1);
}

inline __m512i sc512_s16_pair(uint8_t b0, uint8_t b1) {
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_load_si256((const __m256i*) kSc.s16[b0])),
        _mm256_load_si256((const __m256i*) kSc.s16[b1]), 1);
}

// IQ1_M 3-bit scales land in lane order [0,4,8,12, 2,6,10,14, 1,5,9,13, 3,7,11,15] after srlv_epi64(0,6,3,9).
alignas(64) static constexpr int16_t kIq1mScIdxZmm[4][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  8, 8, 8, 8, 8, 8, 8, 8,  4, 4, 4, 4, 4, 4, 4, 4, 12,12,12,12,12,12,12,12},
    { 1, 1, 1, 1, 1, 1, 1, 1,  9, 9, 9, 9, 9, 9, 9, 9,  5, 5, 5, 5, 5, 5, 5, 5, 13,13,13,13,13,13,13,13},
    { 2, 2, 2, 2, 2, 2, 2, 2, 10,10,10,10,10,10,10,10,  6, 6, 6, 6, 6, 6, 6, 6, 14,14,14,14,14,14,14,14},
    { 3, 3, 3, 3, 3, 3, 3, 3, 11,11,11,11,11,11,11,11,  7, 7, 7, 7, 7, 7, 7, 7, 15,15,15,15,15,15,15,15},
};

alignas(32) static constexpr int16_t kIq1mScIdxYmm[8][16] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  8, 8, 8, 8, 8, 8, 8, 8},
    { 4, 4, 4, 4, 4, 4, 4, 4, 12,12,12,12,12,12,12,12},
    { 1, 1, 1, 1, 1, 1, 1, 1,  9, 9, 9, 9, 9, 9, 9, 9},
    { 5, 5, 5, 5, 5, 5, 5, 5, 13,13,13,13,13,13,13,13},
    { 2, 2, 2, 2, 2, 2, 2, 2, 10,10,10,10,10,10,10,10},
    { 6, 6, 6, 6, 6, 6, 6, 6, 14,14,14,14,14,14,14,14},
    { 3, 3, 3, 3, 3, 3, 3, 3, 11,11,11,11,11,11,11,11},
    { 7, 7, 7, 7, 7, 7, 7, 7, 15,15,15,15,15,15,15,15},
};

struct DeltaMaskTable {
    uint16_t v[256];
    constexpr DeltaMaskTable() : v{} {
        for (int h = 0; h < 256; ++h)
            v[h] = (uint16_t) (((h & 0x08) ? 0x00FFu : 0u) | ((h & 0x80) ? 0xFF00u : 0u));
    }
};
alignas(64) static constexpr DeltaMaskTable kDeltaMask{};

// 8 bytes of 7-bit sign indices (bit 7 = 0) -> 64-bit mask with even-parity bit 7 reconstructed by vpshufb
inline uint64_t parity_bits8(__m128i idx8) {
    const __m128i bh = _mm_setr_epi8(0x00, (char) 0x80, (char) 0x80, 0x00, (char) 0x80, 0x00, 0x00, (char) 0x80,
                                     (char) 0x80, 0x00, 0x00, (char) 0x80, 0x00, (char) 0x80, (char) 0x80, 0x00);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i p = _mm_xor_si128(_mm_shuffle_epi8(bh, _mm_and_si128(idx8, m4)),
                                    _mm_shuffle_epi8(bh, _mm_srli_epi16(_mm_andnot_si128(m4, idx8), 4)));
    return (uint64_t) _mm_cvtsi128_si64(_mm_or_si128(idx8, p));
}

inline uint64_t sign_bits_xxs(uint32_t a, uint32_t c) {
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) a)), _mm_set1_epi32((int) c), 1);
    const __m256i s = _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
    return parity_bits8(_mm256_cvtepi32_epi8(s));
}

inline __m256i iq3s_grid_ymm(const uint8_t* q, uint8_t h) {
    __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
    idx = _mm256_mask_add_epi32(idx, (__mmask8) h, idx, _mm256_set1_epi32(256));
    alignas(32) uint32_t ix[8];
    _mm256_store_si256((__m256i*) ix, idx);
#define P64(a, b) ((long long) ((uint64_t) iq3s_grid[ix[a]] | ((uint64_t) iq3s_grid[ix[b]] << 32)))
    return _mm256_set_epi64x(P64(6, 7), P64(4, 5), P64(2, 3), P64(0, 1));
#undef P64
}

inline __m512i iq3s_grid_zmm(const uint8_t* q, uint8_t h0, uint8_t h1) {
    __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
    idx = _mm512_mask_add_epi32(idx, (__mmask16) ((uint32_t) h0 | ((uint32_t) h1 << 8)), idx, _mm512_set1_epi32(256));
    alignas(64) uint32_t ix[16];
    _mm512_store_si512((__m512i*) ix, idx);
#define P64(a, b) ((long long) ((uint64_t) iq3s_grid[ix[a]] | ((uint64_t) iq3s_grid[ix[b]] << 32)))
    return _mm512_set_epi64(P64(14, 15), P64(12, 13), P64(10, 11), P64(8, 9),
                            P64(6, 7), P64(4, 5), P64(2, 3), P64(0, 1));
#undef P64
}

// ---- IQ3_S (21): VL 256-bit, no ZMM (the AVX-2 frequency) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT, bool GgmlOrder>
inline void row_dot_iq3s(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 110;
            pf_ahead(b, pf);
            __m256i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const __m256i g0 = iq3s_grid_ymm(b + 2 + 16 * j, b[66 + 2 * j]);
                const __m256i g1 = iq3s_grid_ymm(b + 10 + 16 * j, b[67 + 2 * j]);
                const __mmask32 m0 = _cvtu32_mask32(u32(b + 74 + 8 * j));
                const __mmask32 m1 = _cvtu32_mask32(u32(b + 78 + 8 * j));
                const uint8_t sb = b[106 + j];
                const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s32[sb & 15]);
                const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s32[sb >> 4]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, m0, zero, y0)), sc0));
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, m1, zero, y1)), sc1));
                }
            }
            const float dw = h2f(u16(b));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0[t], s1[t])), accf[t]);
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 110;
            pf_ahead(b, pf);
            __m512i s[NT];
            for (int t = 0; t < NT; ++t) s[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const __m512i g = iq3s_grid_zmm(b + 2 + 16 * j, b[66 + 2 * j], b[67 + 2 * j]);
                const __mmask64 m = _cvtu64_mask64(u64(b + 74 + 8 * j));
                const uint8_t sb = b[106 + j];
                const __m512i sc = sc512_pair(sb & 15, sb >> 4);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    s[t] = _mm512_add_epi32(s[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc));
                }
            }
            const float dw = h2f(u16(b));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(fold256(s[t])), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = GgmlOrder ? hsum8_ggml(accf[t]) : hsum8_iq256(accf[t]);
}

// ---- IQ2_S (22): VL 256-bit, no ZMM (the AVX-2 frequency; L1 scale table frees Port 5) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT, bool GgmlOrder>
inline void row_dot_iq2s(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 82;
            pf_ahead(b, pf);
            __m256i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* qs = b + 2 + 8 * j;
                const uint32_t h0 = b[66 + 2 * j], h1 = b[67 + 2 * j];
                const __m256i g0 = _mm256_set_epi64x(
                    (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                    (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
                const __m256i g1 = _mm256_set_epi64x(
                    (long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                    (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)]);
                const __mmask32 m0 = _cvtu32_mask32(u32(b + 34 + 8 * j));
                const __mmask32 m1 = _cvtu32_mask32(u32(b + 38 + 8 * j));
                const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s16[b[74 + 2 * j]]);
                const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s16[b[75 + 2 * j]]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, m0, zero, y0)), sc0));
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, m1, zero, y1)), sc1));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0[t], s1[t])), accf[t]);
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 82;
            pf_ahead(b, pf);
            __m512i s[NT];
            for (int t = 0; t < NT; ++t) s[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* qs = b + 2 + 8 * j;
                const uint32_t h0 = b[66 + 2 * j], h1 = b[67 + 2 * j];
                const __m512i g = _mm512_set_epi64(
                    (long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                    (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                    (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                    (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
                const __mmask64 m = _cvtu64_mask64(u64(b + 34 + 8 * j));
                const __m512i sc = sc512_s16_pair(b[74 + 2 * j], b[75 + 2 * j]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    s[t] = _mm512_add_epi32(s[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(s[t])), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = GgmlOrder ? 0.125f * hsum8_ggml(accf[t]) : hsum8_iq256(accf[t]);
}

// ---- IQ2_XXS (16): VL 256-bit, no ZMM (the AVX-2 frequency) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT, bool GgmlOrder>
inline void row_dot_iq2xxs(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 66;
            pf_ahead(b, pf);
            __m256i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
                const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                const __m256i g0 = _mm256_set_epi64x((long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                                                     (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
                const __m256i g1 = _mm256_set_epi64x((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                                                     (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255]);
                const uint64_t sm = sign_bits_xxs(a1, b1);
                const __mmask32 m0 = _cvtu32_mask32((uint32_t) sm), m1 = _cvtu32_mask32((uint32_t) (sm >> 32));
                const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s32[a1 >> 28]);
                const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s32[b1 >> 28]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, m0, zero, y0)), sc0));
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, m1, zero, y1)), sc1));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0[t], s1[t])), accf[t]);
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 66;
            pf_ahead(b, pf);
            __m512i s[NT];
            for (int t = 0; t < NT; ++t) s[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
                const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                const __m512i g = _mm512_set_epi64(
                    (long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                    (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                    (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                    (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
                const __mmask64 m = _cvtu64_mask64(sign_bits_xxs(a1, b1));
                const __m512i sc = sc512_pair((int) (a1 >> 28), (int) (b1 >> 28));
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    s[t] = _mm512_add_epi32(s[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(s[t])), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = GgmlOrder ? 0.125f * hsum8_ggml(accf[t]) : hsum8_iq256(accf[t]);
}

// ---- IQ2_XS (17): VL 256-bit, no ZMM (the AVX-2 frequency; L1 scale table) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT, bool GgmlOrder>
inline void row_dot_iq2xs(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 74;
            pf_ahead(b, pf);
            __m256i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
                const __m128i qv = _mm_loadu_si128((const __m128i*) q);
                uint16_t v[8];
                std::memcpy(v, q, 16);
                const uint64_t sm = parity_bits8(_mm_cvtepi16_epi8(_mm_srli_epi16(qv, 9)));
                const __m256i g0 = _mm256_set_epi64x((long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                                                     (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
                const __m256i g1 = _mm256_set_epi64x((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                                                     (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511]);
                const __mmask32 m0 = _cvtu32_mask32((uint32_t) sm), m1 = _cvtu32_mask32((uint32_t) (sm >> 32));
                const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s16[b[66 + 2 * j]]);
                const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s16[b[67 + 2 * j]]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, m0, zero, y0)), sc0));
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, m1, zero, y1)), sc1));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0[t], s1[t])), accf[t]);
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 74;
            pf_ahead(b, pf);
            __m512i s[NT];
            for (int t = 0; t < NT; ++t) s[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
                const __m128i qv = _mm_loadu_si128((const __m128i*) q);
                uint16_t v[8];
                std::memcpy(v, q, 16);
                const __m512i g = _mm512_set_epi64(
                    (long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                    (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                    (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                    (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
                const __mmask64 m = _cvtu64_mask64(parity_bits8(_mm_cvtepi16_epi8(_mm_srli_epi16(qv, 9))));
                const __m512i sc = sc512_s16_pair(b[66 + 2 * j], b[67 + 2 * j]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    s[t] = _mm512_add_epi32(s[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc));
                }
            }
            const float dx = GgmlOrder ? h2f(u16(b)) : h2f(u16(b)) * 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(s[t])), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = GgmlOrder ? 0.125f * hsum8_ggml(accf[t]) : hsum8_iq256(accf[t]);
}

// ---- IQ3_XXS (18): VL 256-bit, no ZMM (the AVX-2 frequency) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT, bool GgmlOrder>
inline void row_dot_iq3xxs(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 98;
            pf_ahead(b, pf);
            __m256i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
#define P64(a, c) ((long long) ((uint64_t) iq3xxs_grid[q[a]] | ((uint64_t) iq3xxs_grid[q[c]] << 32)))
                const __m256i g0 = _mm256_set_epi64x(P64(6, 7), P64(4, 5), P64(2, 3), P64(0, 1));
                const __m256i g1 = _mm256_set_epi64x(P64(14, 15), P64(12, 13), P64(10, 11), P64(8, 9));
#undef P64
                const uint32_t a = u32(b + 66 + 8 * j), c = u32(b + 70 + 8 * j);
                const uint64_t sm = sign_bits_xxs(a, c);
                const __mmask32 m0 = _cvtu32_mask32((uint32_t) sm), m1 = _cvtu32_mask32((uint32_t) (sm >> 32));
                const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s32[a >> 28]);
                const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s32[c >> 28]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_mask_sub_epi8(y0, m0, zero, y0)), sc0));
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_mask_sub_epi8(y1, m1, zero, y1)), sc1));
                }
            }
            const float dw = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                const float scf = GgmlOrder ? (dw * y[t][i].d * 0.25f) : ((dw * 0.25f) * y[t][i].d);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(_mm256_add_epi32(s0[t], s1[t])), accf[t]);
            }
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 98;
            pf_ahead(b, pf);
            __m512i s[NT];
            for (int t = 0; t < NT; ++t) s[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = b + 2 + 16 * j;
#define P64(a, c) ((long long) ((uint64_t) iq3xxs_grid[q[a]] | ((uint64_t) iq3xxs_grid[q[c]] << 32)))
                const __m512i g = _mm512_set_epi64(P64(14, 15), P64(12, 13), P64(10, 11), P64(8, 9),
                                                   P64(6, 7), P64(4, 5), P64(2, 3), P64(0, 1));
#undef P64
                const uint32_t a = u32(b + 66 + 8 * j), c = u32(b + 70 + 8 * j);
                const __mmask64 m = _cvtu64_mask64(sign_bits_xxs(a, c));
                const __m512i sc = sc512_pair((int) (a >> 28), (int) (c >> 28));
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    s[t] = _mm512_add_epi32(s[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc));
                }
            }
            const float dw = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                const float scf = GgmlOrder ? (dw * y[t][i].d * 0.25f) : ((dw * 0.25f) * y[t][i].d);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(fold256(s[t])), accf[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = GgmlOrder ? hsum8_ggml(accf[t]) : hsum8_iq256(accf[t]);
}

// ---- IQ1_M (29): VL 256-bit, no ZMM (the AVX-2 frequency) for NT <= 4, ZMM 512-bit (License 1) for NT >= 5 ----
template <int NT>
inline void row_dot_iq1m(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    const __m256i m7 = _mm256_set1_epi16(7), m1 = _mm256_set1_epi16(1);
    const __m256i sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc1[NT], acc2[NT];
    for (int t = 0; t < NT; ++t) acc1[t] = acc2[t] = _mm256_setzero_ps();
    if constexpr (NT <= 4) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones8 = _mm256_set1_epi8(1);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 56;
            pf_ahead(b, pf);
            const uint8_t* qs = b;
            const uint8_t* qh = b + 32;
            const uint8_t* scb = b + 48;
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t dh = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i sc16 = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) u64(scb)), sshift);
            sc16 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(sc16, m7), 1), m1);
            __m256i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = qs + 8 * j;
                const uint8_t* h = qh + 4 * j;
                const __m256i q0 = _mm256_set_epi64x(
                    (long long) iq1s_grid[q[3] | (((uint16_t) h[1] << 4) & 0x700)], (long long) iq1s_grid[q[2] | (((uint16_t) h[1] << 8) & 0x700)],
                    (long long) iq1s_grid[q[1] | (((uint16_t) h[0] << 4) & 0x700)], (long long) iq1s_grid[q[0] | (((uint16_t) h[0] << 8) & 0x700)]);
                const __m256i q1 = _mm256_set_epi64x(
                    (long long) iq1s_grid[q[7] | (((uint16_t) h[3] << 4) & 0x700)], (long long) iq1s_grid[q[6] | (((uint16_t) h[3] << 8) & 0x700)],
                    (long long) iq1s_grid[q[5] | (((uint16_t) h[2] << 4) & 0x700)], (long long) iq1s_grid[q[4] | (((uint16_t) h[2] << 8) & 0x700)]);
                const __m256i ax0 = _mm256_abs_epi8(q0), ax1 = _mm256_abs_epi8(q1);
                const __mmask32 mn0 = _mm256_movepi8_mask(q0), mn1 = _mm256_movepi8_mask(q1);
                const __mmask32 md0 = _cvtu32_mask32((uint32_t) kDeltaMask.v[h[0]] | ((uint32_t) kDeltaMask.v[h[1]] << 16));
                const __mmask32 md1 = _cvtu32_mask32((uint32_t) kDeltaMask.v[h[2]] | ((uint32_t) kDeltaMask.v[h[3]] << 16));
                const __m256i sc_a = _mm256_permutexvar_epi16(_mm256_load_si256((const __m256i*) kIq1mScIdxYmm[2 * j]), sc16);
                const __m256i sc_b = _mm256_permutexvar_epi16(_mm256_load_si256((const __m256i*) kIq1mScIdxYmm[2 * j + 1]), sc16);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_mask_sub_epi8(y0, mn0, zero, y0)), sc_a);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_mask_sub_epi8(y1, mn1, zero, y1)), sc_b);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_mask_sub_epi8(y0, md0, zero, y0)), sc_a);
                    const __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_mask_sub_epi8(y1, md1, zero, y1)), sc_b);
                    s1[t] = _mm256_add_epi32(s1[t], _mm256_add_epi32(p1, p2));
                    s2[t] = _mm256_add_epi32(s2[t], _mm256_add_epi32(p3, p4));
                }
            }
            const float dw = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dw);
                acc1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s1[t]), acc1[t]);
                acc2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s2[t]), acc2[t]);
            }
        }
    } else {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i ones8 = _mm512_set1_epi8(1);
        const __m512i si[4] = {
            _mm512_load_si512((const __m512i*) kIq1mScIdxZmm[0]), _mm512_load_si512((const __m512i*) kIq1mScIdxZmm[1]),
            _mm512_load_si512((const __m512i*) kIq1mScIdxZmm[2]), _mm512_load_si512((const __m512i*) kIq1mScIdxZmm[3]),
        };
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 56;
            pf_ahead(b, pf);
            const uint8_t* qs = b;
            const uint8_t* qh = b + 32;
            const uint8_t* scb = b + 48;
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t dh = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i sc256 = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) u64(scb)), sshift);
            sc256 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(sc256, m7), 1), m1);
            const __m512i sc16 = _mm512_castsi256_si512(sc256);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = qs + 8 * j;
                const uint8_t* h = qh + 4 * j;
                const __m512i q1 = _mm512_set_epi64(
                    (long long) iq1s_grid[q[7] | (((uint16_t) h[3] << 4) & 0x700)],
                    (long long) iq1s_grid[q[6] | (((uint16_t) h[3] << 8) & 0x700)],
                    (long long) iq1s_grid[q[5] | (((uint16_t) h[2] << 4) & 0x700)],
                    (long long) iq1s_grid[q[4] | (((uint16_t) h[2] << 8) & 0x700)],
                    (long long) iq1s_grid[q[3] | (((uint16_t) h[1] << 4) & 0x700)],
                    (long long) iq1s_grid[q[2] | (((uint16_t) h[1] << 8) & 0x700)],
                    (long long) iq1s_grid[q[1] | (((uint16_t) h[0] << 4) & 0x700)],
                    (long long) iq1s_grid[q[0] | (((uint16_t) h[0] << 8) & 0x700)]);
                const __m512i ax = _mm512_abs_epi8(q1);
                const __mmask64 mn = _mm512_movepi8_mask(q1);
                const uint64_t dm =
                    (uint64_t) kDeltaMask.v[h[0]] | ((uint64_t) kDeltaMask.v[h[1]] << 16) |
                    ((uint64_t) kDeltaMask.v[h[2]] << 32) | ((uint64_t) kDeltaMask.v[h[3]] << 48);
                const __mmask64 md = _cvtu64_mask64(dm);
                const __m512i sc = _mm512_permutexvar_epi16(si[j], sc16);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    const __m512i dot1 = _mm512_maddubs_epi16(ax, _mm512_mask_sub_epi8(yv, mn, zero, yv));
                    const __m512i dot2 = _mm512_maddubs_epi16(ones8, _mm512_mask_sub_epi8(yv, md, zero, yv));
                    s1[t] = _mm512_add_epi32(s1[t], _mm512_madd_epi16(dot1, sc));
                    s2[t] = _mm512_add_epi32(s2[t], _mm512_madd_epi16(dot2, sc));
                }
            }
            const float dw = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dw);
                acc1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s1[t])), acc1[t]);
                acc2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s2[t])), acc2[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8_ggml(acc1[t]) + IQ1M_DELTA * hsum8_ggml(acc2[t]);
}

template <int TY, int NT, bool GgmlOrder>
inline void row_dot_any(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, int pf) {
    if constexpr (TY == 21) row_dot_iq3s<NT, GgmlOrder>(row, nb, y, res, pf);
    else if constexpr (TY == 22) row_dot_iq2s<NT, GgmlOrder>(row, nb, y, res, pf);
    else if constexpr (TY == 16) row_dot_iq2xxs<NT, GgmlOrder>(row, nb, y, res, pf);
    else if constexpr (TY == 17) row_dot_iq2xs<NT, GgmlOrder>(row, nb, y, res, pf);
    else if constexpr (TY == 18) row_dot_iq3xxs<NT, GgmlOrder>(row, nb, y, res, pf);
    else if constexpr (TY == 29) row_dot_iq1m<NT>(row, nb, y, res, pf);
}

template <int TY, int NT, bool GgmlOrder>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf = prefetch_distance();
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_any<TY, NT, GgmlOrder>(blob + (size_t) r * gu_row, nb, y, g, pf);
        row_dot_any<TY, NT, GgmlOrder>(blob + up_off + (size_t) r * gu_row, nb, y, u, pf);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT>
void down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act,
               float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf = prefetch_distance();
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_any<TY, NT, true>(w + (size_t) r * row_bytes, nb, y, res, pf);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, bool GgmlOrder>
void gu_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
           const void* const* act, float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 8: gu_rows<TY, 8, GgmlOrder>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                gu_nt<TY, GgmlOrder>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
            break;
    }
}

template <int TY>
void down_nt(int nt, const uint8_t* w, size_t row_bytes, int n,
             const void* const* act, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: down_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: down_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: down_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: down_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: down_rows<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: down_rows<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: down_rows<TY, 7>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: down_rows<TY, 8>(w, row_bytes, n, act, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                down_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
            }
            break;
    }
}

}  // namespace

void iq512bw_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1, bool ggml_order) {
    if (ggml_order) {
        switch (type) {
            case 16: gu_nt<16, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 17: gu_nt<17, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 18: gu_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 21: gu_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 22: gu_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 29: gu_nt<29, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            default: break;
        }
    } else {
        switch (type) {
            case 16: gu_nt<16, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 17: gu_nt<17, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 18: gu_nt<18, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 21: gu_nt<21, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 22: gu_nt<22, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            case 29: gu_nt<29, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
            default: break;
        }
    }
}

void iq512bw_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    switch (type) {
        case 16: down_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: down_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: down_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: down_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: down_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: down_nt<29>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace strata::kernels::cpu
