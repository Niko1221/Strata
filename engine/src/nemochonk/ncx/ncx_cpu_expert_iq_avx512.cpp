// ncx_cpu_expert_iq_avx512.cpp - Cleanroom AVX-512 (F/BW/VL/DQ + BMI2) integer Q8_K CPU expert kernels for GGUF IQ1_M..Q8_0.
// Processes 64 weights per iteration using 512-bit masked sign negation + maddubs_epi16 + madd_epi16, with ReLU^2 nz64 skipping.
// Zero static constructors; runtime-dispatched only after cpu_has("avx512").
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_cpu_expert_impl.hpp"
#include "ncx_cpu_expert_iq.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

namespace ncx::cpux {
namespace {

inline float h2f_512(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline __m512i scales4_512(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
                                         1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = static_cast<uint64_t>(static_cast<uint16_t>(s0)) |
                            (static_cast<uint64_t>(static_cast<uint16_t>(s1)) << 16) |
                            (static_cast<uint64_t>(static_cast<uint16_t>(s2)) << 32) |
                            (static_cast<uint64_t>(static_cast<uint16_t>(s3)) << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64(static_cast<long long>(packed)));
}

// Quantize x[0..K) into nsb = K/256 Q8KBlk blocks using AVX-512, recording nz32/nz64 sparsity masks and 8-elem sums.
inline void quantize_q8k_avx512(const float* x, int nsb, Q8KBlk* out) {
    const __m512 v_max = _mm512_set1_ps(127.0f);
    const __m512 v_min = _mm512_set1_ps(-127.0f);
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        __m512 am0 = _mm512_setzero_ps(), am1 = _mm512_setzero_ps();
        for (int i = 0; i < 256; i += 32) {
            am0 = _mm512_max_ps(am0, _mm512_abs_ps(_mm512_loadu_ps(xs + i)));
            am1 = _mm512_max_ps(am1, _mm512_abs_ps(_mm512_loadu_ps(xs + i + 16)));
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(am0, am1));
        Q8KBlk& b = out[s];
        if (amax == 0.0f) {
            b.d = 0.0f;
            b.nz64 = 0;
            b.nz32 = 0;
            std::memset(b.bsums8, 0, sizeof(b.bsums8));
            std::memset(b.qs, 0, sizeof(b.qs));
            continue;
        }
        b.d = amax * (1.0f / 127.0f);
        const __m512 inv = _mm512_set1_ps(127.0f / amax);
        uint8_t nz32 = 0, nz64 = 0;
        for (int j = 0; j < 4; ++j) {
            const float* xj = xs + j * 64;
            const __m512i q0 = _mm512_cvtps_epi32(_mm512_max_ps(v_min, _mm512_min_ps(v_max, _mm512_mul_ps(_mm512_loadu_ps(xj + 0), inv))));
            const __m512i q1 = _mm512_cvtps_epi32(_mm512_max_ps(v_min, _mm512_min_ps(v_max, _mm512_mul_ps(_mm512_loadu_ps(xj + 16), inv))));
            const __m512i q2 = _mm512_cvtps_epi32(_mm512_max_ps(v_min, _mm512_min_ps(v_max, _mm512_mul_ps(_mm512_loadu_ps(xj + 32), inv))));
            const __m512i q3 = _mm512_cvtps_epi32(_mm512_max_ps(v_min, _mm512_min_ps(v_max, _mm512_mul_ps(_mm512_loadu_ps(xj + 48), inv))));

            const __m128i b0 = _mm512_cvtsepi32_epi8(q0);
            const __m128i b1 = _mm512_cvtsepi32_epi8(q1);
            const __m128i b2 = _mm512_cvtsepi32_epi8(q2);
            const __m128i b3 = _mm512_cvtsepi32_epi8(q3);

            const __m256i v_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
            const __m256i v_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(b.qs + j * 64 + 0), v_lo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(b.qs + j * 64 + 32), v_hi);

            const bool nz_lo = !_mm256_testz_si256(v_lo, v_lo);
            const bool nz_hi = !_mm256_testz_si256(v_hi, v_hi);
            if (nz_lo) nz32 |= static_cast<uint8_t>(1u << (2 * j));
            if (nz_hi) nz32 |= static_cast<uint8_t>(1u << (2 * j + 1));
            if (nz_lo || nz_hi) nz64 |= static_cast<uint8_t>(1u << j);

            // 8 x 8-elem sums for j*64..j*64+63
            auto sum8_pair = [&](__m512i q, int16_t* dst) {
                const __m256i lo = _mm512_castsi512_si256(q);
                const __m256i hi = _mm512_extracti64x4_epi64(q, 1);
                __m256i s = _mm256_hadd_epi32(lo, hi);
                s = _mm256_hadd_epi32(s, s);
                const __m128i r = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                dst[0] = static_cast<int16_t>(_mm_extract_epi32(r, 0));
                dst[1] = static_cast<int16_t>(_mm_extract_epi32(r, 1));
            };
            sum8_pair(q0, b.bsums8 + j * 8 + 0);
            sum8_pair(q1, b.bsums8 + j * 8 + 2);
            sum8_pair(q2, b.bsums8 + j * 8 + 4);
            sum8_pair(q3, b.bsums8 + j * 8 + 6);
        }
        b.nz32 = nz32;
        b.nz64 = nz64;
    }
}

// Per-format 64-weight decoder (j = 0..3 in a 256-weight superblock) -> unsigned mag g, 64-bit sign mask m, int16 scale sc
template <int CODE> struct IqDec64Avx512;

template <> struct IqDec64Avx512<DC_IQ2_XXS> {
    static constexpr int SBB = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = sb + 2 + 16 * j;
        const uint32_t a0 = iq_u32(q), a1 = iq_u32(q + 4), b0 = iq_u32(q + 8), b1 = iq_u32(q + 12);
        g = _mm512_set_epi64(
            static_cast<long long>(iqtab::iq2xxs_grid[b0 >> 24]), static_cast<long long>(iqtab::iq2xxs_grid[(b0 >> 16) & 255]),
            static_cast<long long>(iqtab::iq2xxs_grid[(b0 >> 8) & 255]), static_cast<long long>(iqtab::iq2xxs_grid[b0 & 255]),
            static_cast<long long>(iqtab::iq2xxs_grid[a0 >> 24]), static_cast<long long>(iqtab::iq2xxs_grid[(a0 >> 16) & 255]),
            static_cast<long long>(iqtab::iq2xxs_grid[(a0 >> 8) & 255]), static_cast<long long>(iqtab::iq2xxs_grid[a0 & 255]));
        const uint64_t s =
            static_cast<uint64_t>(kEvenSignsIq.mask[a1 & 127]) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a1 >> 7) & 127]) << 8) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a1 >> 14) & 127]) << 16) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a1 >> 21) & 127]) << 24) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[b1 & 127]) << 32) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(b1 >> 7) & 127]) << 40) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(b1 >> 14) & 127]) << 48) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(b1 >> 21) & 127]) << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * static_cast<int>(a1 >> 28) + 1;
        const int sbv = 2 * static_cast<int>(b1 >> 28) + 1;
        sc = scales4_512(sa, sa, sbv, sbv);
    }
};

template <> struct IqDec64Avx512<DC_IQ2_XS> {
    static constexpr int SBB = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        uint16_t v[8];
        std::memcpy(v, sb + 2 + 16 * j, 16);
        g = _mm512_set_epi64(
            static_cast<long long>(iqtab::iq2xs_grid[v[7] & 511]), static_cast<long long>(iqtab::iq2xs_grid[v[6] & 511]),
            static_cast<long long>(iqtab::iq2xs_grid[v[5] & 511]), static_cast<long long>(iqtab::iq2xs_grid[v[4] & 511]),
            static_cast<long long>(iqtab::iq2xs_grid[v[3] & 511]), static_cast<long long>(iqtab::iq2xs_grid[v[2] & 511]),
            static_cast<long long>(iqtab::iq2xs_grid[v[1] & 511]), static_cast<long long>(iqtab::iq2xs_grid[v[0] & 511]));
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= static_cast<uint64_t>(kEvenSignsIq.mask[v[l] >> 9]) << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = sb[66 + 2 * j], s1 = sb[66 + 2 * j + 1];
        sc = scales4_512(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct IqDec64Avx512<DC_IQ2_S> {
    static constexpr int SBB = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = sb + 2 + 8 * j;
        const uint8_t h0 = sb[66 + 2 * j], h1 = sb[66 + 2 * j + 1];
        g = _mm512_set_epi64(
            static_cast<long long>(iqtab::iq2s_grid[qs[7] | ((h1 << 2) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[6] | ((h1 << 4) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[5] | ((h1 << 6) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[4] | ((h1 << 8) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[3] | ((h0 << 2) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[2] | ((h0 << 4) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[1] | ((h0 << 6) & 0x300u)]),
            static_cast<long long>(iqtab::iq2s_grid[qs[0] | ((h0 << 8) & 0x300u)]));
        m = _cvtu64_mask64(iq_u64(sb + 34 + 8 * j));
        const uint8_t s0 = sb[74 + 2 * j], s1 = sb[74 + 2 * j + 1];
        sc = scales4_512(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct IqDec64Avx512<DC_IQ3_XXS> {
    static constexpr int SBB = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = sb + 2 + 16 * j;
        g = _mm512_set_epi32(
            static_cast<int>(iqtab::iq3xxs_grid[q[15]]), static_cast<int>(iqtab::iq3xxs_grid[q[14]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[13]]), static_cast<int>(iqtab::iq3xxs_grid[q[12]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[11]]), static_cast<int>(iqtab::iq3xxs_grid[q[10]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[9]]),  static_cast<int>(iqtab::iq3xxs_grid[q[8]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[7]]),  static_cast<int>(iqtab::iq3xxs_grid[q[6]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[5]]),  static_cast<int>(iqtab::iq3xxs_grid[q[4]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[3]]),  static_cast<int>(iqtab::iq3xxs_grid[q[2]]),
            static_cast<int>(iqtab::iq3xxs_grid[q[1]]),  static_cast<int>(iqtab::iq3xxs_grid[q[0]]));
        const uint32_t a = iq_u32(sb + 66 + 8 * j), c = iq_u32(sb + 66 + 8 * j + 4);
        const uint64_t s =
            static_cast<uint64_t>(kEvenSignsIq.mask[a & 127]) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a >> 7) & 127]) << 8) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a >> 14) & 127]) << 16) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(a >> 21) & 127]) << 24) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[c & 127]) << 32) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(c >> 7) & 127]) << 40) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(c >> 14) & 127]) << 48) |
            (static_cast<uint64_t>(kEvenSignsIq.mask[(c >> 21) & 127]) << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * static_cast<int>(a >> 28) + 1, sbv = 2 * static_cast<int>(c >> 28) + 1;
        sc = scales4_512(sa, sa, sbv, sbv);
    }
};

template <> struct IqDec64Avx512<DC_IQ3_S> {
    static constexpr int SBB = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = sb + 2 + 16 * j;
        const uint32_t h0 = sb[66 + 2 * j], h1 = sb[66 + 2 * j + 1];
        auto g3 = [&](int k, uint32_t h, int bit) -> int {
            return static_cast<int>(iqtab::iq3s_grid[q[k] | (((h >> bit) & 1u) << 8)]);
        };
        g = _mm512_set_epi32(
            g3(15, h1, 7), g3(14, h1, 6), g3(13, h1, 5), g3(12, h1, 4),
            g3(11, h1, 3), g3(10, h1, 2), g3(9, h1, 1),  g3(8, h1, 0),
            g3(7, h0, 7),  g3(6, h0, 6),  g3(5, h0, 5),  g3(4, h0, 4),
            g3(3, h0, 3),  g3(2, h0, 2),  g3(1, h0, 1),  g3(0, h0, 0));
        m = _cvtu64_mask64(iq_u64(sb + 74 + 8 * j));
        const uint8_t s = sb[106 + j];
        const int sa = 2 * (s & 15) + 1, sbv = 2 * (s >> 4) + 1;
        sc = scales4_512(sa, sa, sbv, sbv);
    }
};

template <> struct IqDec64Avx512<DC_IQ4_XS> {
    static constexpr int SBB = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* sb, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(iqtab::kvalues_iq4nl)));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = sb[4 + j];
        const uint16_t sh = static_cast<uint16_t>(iq_u16(sb + 2) >> (4 * j));
        const int ls0 = static_cast<int>((sl & 0x0Fu) | ((sh << 4) & 0x30u)) - 32;
        const int ls1 = static_cast<int>((sl >> 4) | ((sh << 2) & 0x30u)) - 32;
        sc = scales4_512(ls0, ls0, ls1, ls1);
    }
};

template <int CODE, int M>
void rows_iq_std_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs);

// P21: 4-row unrolled M=1 fast path sharing 512-bit L1 activation loads across 4 output rows (100% bit-exact with 1-row)
template <int CODE>
void rows_iq_std_r4_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* qx0, float* out0) {
    using Dec = IqDec64Avx512<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    const __m512i zero = _mm512_setzero_si512();
    int i = 0;
    for (; i + 3 < nrows; i += 4) {
        const uint8_t* rp0 = base + static_cast<size_t>(r0 + i + 0) * rowb;
        const uint8_t* rp1 = rp0 + rowb;
        const uint8_t* rp2 = rp1 + rowb;
        const uint8_t* rp3 = rp2 + rowb;
        __m512 accf0 = _mm512_setzero_ps(), accf1 = _mm512_setzero_ps();
        __m512 accf2 = _mm512_setzero_ps(), accf3 = _mm512_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            const uint8_t nz = qx0[s].nz64;
            if (!nz) continue;
            const size_t sbo = static_cast<size_t>(s) * Dec::SBB;
            const uint8_t* sb0 = rp0 + sbo;
            const uint8_t* sb1 = rp1 + sbo;
            const uint8_t* sb2 = rp2 + sbo;
            const uint8_t* sb3 = rp3 + sbo;
            // The weights come from RAM: fetch the same block of the next four rows (a block is larger than a cache line).
            for (const uint8_t* sb : {sb0, sb1, sb2, sb3}) {
                _mm_prefetch(reinterpret_cast<const char*>(sb + 4 * rowb), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sb + 4 * rowb + 64), _MM_HINT_T0);
            }
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (int j = 0; j < 4; ++j) {
                if (!(nz & static_cast<uint8_t>(1u << j))) continue;
                const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx0[s].qs + j * 64));
                __m512i g, sc;
                __mmask64 sm;
                Dec::decode(sb0, j, g, sm, sc);
                a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(xv, sm, zero, xv)), sc));
                Dec::decode(sb1, j, g, sm, sc);
                a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(xv, sm, zero, xv)), sc));
                Dec::decode(sb2, j, g, sm, sc);
                a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(xv, sm, zero, xv)), sc));
                Dec::decode(sb3, j, g, sm, sc);
                a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(xv, sm, zero, xv)), sc));
            }
            const float xd = qx0[s].d * Dec::K;
            accf0 = _mm512_fmadd_ps(_mm512_set1_ps(h2f_512(iq_u16(sb0)) * xd), _mm512_cvtepi32_ps(a0), accf0);
            accf1 = _mm512_fmadd_ps(_mm512_set1_ps(h2f_512(iq_u16(sb1)) * xd), _mm512_cvtepi32_ps(a1), accf1);
            accf2 = _mm512_fmadd_ps(_mm512_set1_ps(h2f_512(iq_u16(sb2)) * xd), _mm512_cvtepi32_ps(a2), accf2);
            accf3 = _mm512_fmadd_ps(_mm512_set1_ps(h2f_512(iq_u16(sb3)) * xd), _mm512_cvtepi32_ps(a3), accf3);
        }
        out0[i + 0] = _mm512_reduce_add_ps(accf0);
        out0[i + 1] = _mm512_reduce_add_ps(accf1);
        out0[i + 2] = _mm512_reduce_add_ps(accf2);
        out0[i + 3] = _mm512_reduce_add_ps(accf3);
    }
    if (i < nrows) {
        const Q8KBlk* qp[1] = {qx0};
        float* op[1] = {out0 + i};
        rows_iq_std_m_avx512<CODE, 1>(base, nsb, r0 + i, nrows - i, qp, op);
    }
}

template <int CODE, int M>
void rows_iq_std_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    using Dec = IqDec64Avx512<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m512 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm512_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz64;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * Dec::SBB;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            __m512i acci[M];
            for (int m = 0; m < M; ++m) acci[m] = zero;
            for (int j = 0; j < 4; ++j) {
                const uint8_t bit = static_cast<uint8_t>(1u << j);
                if (!(any_nz & bit)) continue;
                __m512i g, sc;
                __mmask64 sm;
                Dec::decode(sb, j, g, sm, sc);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz64 & bit)) continue;
                    const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx[m][s].qs + j * 64));
                    const __m512i xs = _mm512_mask_sub_epi8(xv, sm, zero, xv);
                    const __m512i p16 = _mm512_maddubs_epi16(g, xs);
                    acci[m] = _mm512_add_epi32(acci[m], _mm512_madd_epi16(p16, sc));
                }
            }
            const float dx = h2f_512(iq_u16(sb)) * Dec::K;
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz64) continue;
                accf[m] = _mm512_fmadd_ps(_mm512_set1_ps(dx * qx[m][s].d), _mm512_cvtepi32_ps(acci[m]), accf[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = _mm512_reduce_add_ps(accf[m]);
    }
}

// IQ1_S AVX-512 (64 weights / iter)
template <int M>
void rows_iq1s_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 50u;
    const __m512i one8 = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m512 accf[M];
        float bacc[M];
        for (int m = 0; m < M; ++m) { accf[m] = _mm512_setzero_ps(); bacc[m] = 0.0f; }
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz64;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 50u;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            const float dx = h2f_512(iq_u16(sb)) * 0.125f;
            const uint8_t* qs = sb + 2;
            const uint8_t* qh = sb + 34;
            __m512i acci[M];
            int32_t bias[M];
            for (int m = 0; m < M; ++m) { acci[m] = zero; bias[m] = 0; }
            for (int j = 0; j < 4; ++j) {
                const uint8_t bit = static_cast<uint8_t>(1u << j);
                if (!(any_nz & bit)) continue;
                const uint16_t hw0 = iq_u16(qh + (2 * j + 0) * 2);
                const uint16_t hw1 = iq_u16(qh + (2 * j + 1) * 2);
                const int s0 = 2 * static_cast<int>((hw0 >> 12) & 7u) + 1;
                const int s1 = 2 * static_cast<int>((hw1 >> 12) & 7u) + 1;
                const uint8_t* q = qs + j * 8;
                const __m512i gv = _mm512_add_epi8(
                    _mm512_set_epi64(
                        static_cast<long long>(iqtab::iq1s_grid[q[7] | (((static_cast<uint32_t>(hw1) >> 9) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[6] | (((static_cast<uint32_t>(hw1) >> 6) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[5] | (((static_cast<uint32_t>(hw1) >> 3) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[4] | ((static_cast<uint32_t>(hw1) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[3] | (((static_cast<uint32_t>(hw0) >> 9) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[2] | (((static_cast<uint32_t>(hw0) >> 6) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[1] | (((static_cast<uint32_t>(hw0) >> 3) & 7u) << 8)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[0] | ((static_cast<uint32_t>(hw0) & 7u) << 8)])),
                    one8);
                const __m512i sc = scales4_512(s0 * 8, s0 * 8, s1 * 8, s1 * 8);
                const int cb0 = s0 * ((hw0 & 0x8000u) ? 9 : 7);
                const int cb1 = s1 * ((hw1 & 0x8000u) ? 9 : 7);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz64 & bit)) continue;
                    const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx[m][s].qs + j * 64));
                    acci[m] = _mm512_add_epi32(acci[m], _mm512_madd_epi16(_mm512_maddubs_epi16(gv, xv), sc));
                    const int16_t* bs = qx[m][s].bsums8 + j * 8;
                    bias[m] += cb0 * (bs[0] + bs[1] + bs[2] + bs[3]) +
                               cb1 * (bs[4] + bs[5] + bs[6] + bs[7]);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz64) continue;
                const float scf = dx * qx[m][s].d;
                accf[m] = _mm512_fmadd_ps(_mm512_set1_ps(scf), _mm512_cvtepi32_ps(acci[m]), accf[m]);
                bacc[m] += scf * static_cast<float>(bias[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = _mm512_reduce_add_ps(accf[m]) - bacc[m];
    }
}

// IQ1_M AVX-512 (64 weights / iter)
template <int M>
void rows_iq1m_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 56u;
    const __m512i one8 = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m512 accf[M];
        float bacc[M];
        for (int m = 0; m < M; ++m) { accf[m] = _mm512_setzero_ps(); bacc[m] = 0.0f; }
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz64;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 56u;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            const uint8_t* qs = sb;
            const uint8_t* qh = sb + 32;
            const uint16_t scw[4] = {iq_u16(sb + 48), iq_u16(sb + 50), iq_u16(sb + 52), iq_u16(sb + 54)};
            const uint16_t db = static_cast<uint16_t>((scw[0] >> 12) | ((scw[1] >> 8) & 0x00F0u) |
                                                      ((scw[2] >> 4) & 0x0F00u) | (scw[3] & 0xF000u));
            const float dx = h2f_512(db) * 0.125f;
            __m512i acci[M];
            int32_t bias[M];
            for (int m = 0; m < M; ++m) { acci[m] = zero; bias[m] = 0; }
            for (int j = 0; j < 4; ++j) {
                const uint8_t bit = static_cast<uint8_t>(1u << j);
                if (!(any_nz & bit)) continue;
                const uint16_t sw = scw[j];
                const int s0 = 2 * static_cast<int>(sw & 7u) + 1;
                const int s1 = 2 * static_cast<int>((sw >> 3) & 7u) + 1;
                const int s2 = 2 * static_cast<int>((sw >> 6) & 7u) + 1;
                const int s3 = 2 * static_cast<int>((sw >> 9) & 7u) + 1;
                const uint8_t h0 = qh[j * 4 + 0], h1 = qh[j * 4 + 1], h2 = qh[j * 4 + 2], h3 = qh[j * 4 + 3];
                const uint8_t* q = qs + j * 8;
                const __m512i gv = _mm512_add_epi8(
                    _mm512_set_epi64(
                        static_cast<long long>(iqtab::iq1s_grid[q[7] | ((static_cast<uint32_t>(h3) << 4) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[6] | ((static_cast<uint32_t>(h3) << 8) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[5] | ((static_cast<uint32_t>(h2) << 4) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[4] | ((static_cast<uint32_t>(h2) << 8) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u)]),
                        static_cast<long long>(iqtab::iq1s_grid[q[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u)])),
                    one8);
                const __m512i sc = scales4_512(s0 * 8, s1 * 8, s2 * 8, s3 * 8);
                const int c0 = s0 * ((h0 & 0x08u) ? 9 : 7), c1 = s0 * ((h0 & 0x80u) ? 9 : 7);
                const int c2 = s1 * ((h1 & 0x08u) ? 9 : 7), c3 = s1 * ((h1 & 0x80u) ? 9 : 7);
                const int c4 = s2 * ((h2 & 0x08u) ? 9 : 7), c5 = s2 * ((h2 & 0x80u) ? 9 : 7);
                const int c6 = s3 * ((h3 & 0x08u) ? 9 : 7), c7 = s3 * ((h3 & 0x80u) ? 9 : 7);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz64 & bit)) continue;
                    const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx[m][s].qs + j * 64));
                    acci[m] = _mm512_add_epi32(acci[m], _mm512_madd_epi16(_mm512_maddubs_epi16(gv, xv), sc));
                    const int16_t* bs = qx[m][s].bsums8 + j * 8;
                    bias[m] += c0 * bs[0] + c1 * bs[1] + c2 * bs[2] + c3 * bs[3] +
                               c4 * bs[4] + c5 * bs[5] + c6 * bs[6] + c7 * bs[7];
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz64) continue;
                const float scf = dx * qx[m][s].d;
                accf[m] = _mm512_fmadd_ps(_mm512_set1_ps(scf), _mm512_cvtepi32_ps(acci[m]), accf[m]);
                bacc[m] += scf * static_cast<float>(bias[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = _mm512_reduce_add_ps(accf[m]) - bacc[m];
    }
}

// Q4_K AVX-512 (64 weights / iter)
template <int M>
void rows_q4k_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 144u;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m512 accf[M];
        float bacc[M];
        for (int m = 0; m < M; ++m) { accf[m] = _mm512_setzero_ps(); bacc[m] = 0.0f; }
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz64;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 144u;
            const float d = h2f_512(iq_u16(sb));
            const float dmin = h2f_512(iq_u16(sb + 2));
            const uint8_t* sc12 = sb + 4;
            __m512i acci[M];
            int32_t msum[M];
            for (int m = 0; m < M; ++m) { acci[m] = zero; msum[m] = 0; }
            for (int j = 0; j < 4; ++j) {
                const uint8_t bit = static_cast<uint8_t>(1u << j);
                if (!(any_nz & bit)) continue;
                const int ib0 = 2 * j, ib1 = 2 * j + 1;
                uint8_t sc0, mn0, sc1, mn1;
                if (ib0 < 4) { sc0 = sc12[ib0] & 63u; mn0 = sc12[ib0 + 4] & 63u; sc1 = sc12[ib1] & 63u; mn1 = sc12[ib1 + 4] & 63u; }
                else {
                    sc0 = (sc12[ib0 + 4] & 0x0Fu) | ((sc12[ib0 - 4] >> 6) << 4);
                    mn0 = (sc12[ib0 + 4] >> 4) | ((sc12[ib0] >> 6) << 4);
                    sc1 = (sc12[ib1 + 4] & 0x0Fu) | ((sc12[ib1 - 4] >> 6) << 4);
                    mn1 = (sc12[ib1 + 4] >> 4) | ((sc12[ib1] >> 6) << 4);
                }
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16 + j * 32));
                const __m256i lo = _mm256_and_si256(raw, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                const __m512i q4 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i sc = scales4_512(sc0, sc0, sc1, sc1);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz64 & bit)) continue;
                    const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx[m][s].qs + j * 64));
                    acci[m] = _mm512_add_epi32(acci[m], _mm512_madd_epi16(_mm512_maddubs_epi16(q4, xv), sc));
                    const int16_t* bs = qx[m][s].bsums8 + j * 8;
                    msum[m] += static_cast<int>(mn0) * (bs[0] + bs[1] + bs[2] + bs[3]) +
                               static_cast<int>(mn1) * (bs[4] + bs[5] + bs[6] + bs[7]);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz64) continue;
                accf[m] = _mm512_fmadd_ps(_mm512_set1_ps(d * qx[m][s].d), _mm512_cvtepi32_ps(acci[m]), accf[m]);
                bacc[m] += dmin * qx[m][s].d * static_cast<float>(msum[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = _mm512_reduce_add_ps(accf[m]) - bacc[m];
    }
}

// Q8_0 AVX-512 (64 weights / iter = two 32-weight Q8_0 blocks)
template <int M>
void rows_q80_m_avx512(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 272u;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m512 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm512_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz64;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 272u;
            for (int j = 0; j < 4; ++j) {
                const uint8_t bit = static_cast<uint8_t>(1u << j);
                if (!(any_nz & bit)) continue;
                const uint8_t* b0 = sb + (2 * j) * 34;
                const uint8_t* b1 = b0 + 34;
                const float d0 = h2f_512(iq_u16(b0)), d1 = h2f_512(iq_u16(b1));
                const __m512i wv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2)), 1);
                const __m512i wa = _mm512_abs_epi8(wv);
                const __mmask64 sm = _mm512_movepi8_mask(wv);
                const __m512 dv = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz64 & bit)) continue;
                    const __m512i xv = _mm512_load_si512(reinterpret_cast<const void*>(qx[m][s].qs + j * 64));
                    const __m512i xs = _mm512_mask_sub_epi8(xv, sm, zero, xv);
                    const __m512i dp = _mm512_madd_epi16(_mm512_maddubs_epi16(wa, xs), ones16);
                    accf[m] = _mm512_fmadd_ps(_mm512_mul_ps(dv, _mm512_set1_ps(qx[m][s].d)), _mm512_cvtepi32_ps(dp), accf[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = _mm512_reduce_add_ps(accf[m]);
    }
}

template <int M>
void dispatch_iq_m_avx512(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    if constexpr (M == 1) {
        switch (code) {
            case DC_IQ2_XXS: rows_iq_std_r4_avx512<DC_IQ2_XXS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ2_XS:  rows_iq_std_r4_avx512<DC_IQ2_XS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ2_S:   rows_iq_std_r4_avx512<DC_IQ2_S>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ3_XXS: rows_iq_std_r4_avx512<DC_IQ3_XXS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ3_S:   rows_iq_std_r4_avx512<DC_IQ3_S>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            case DC_IQ4_XS:  rows_iq_std_r4_avx512<DC_IQ4_XS>(base, nsb, r0, nrows, qx[0], outs[0]); return;
            default: break;
        }
    }
    switch (code) {
        case DC_IQ1_S:   rows_iq1s_m_avx512<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ1_M:   rows_iq1m_m_avx512<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XXS: rows_iq_std_m_avx512<DC_IQ2_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XS:  rows_iq_std_m_avx512<DC_IQ2_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_S:   rows_iq_std_m_avx512<DC_IQ2_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_XXS: rows_iq_std_m_avx512<DC_IQ3_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_S:   rows_iq_std_m_avx512<DC_IQ3_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ4_XS:  rows_iq_std_m_avx512<DC_IQ4_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q4_K:    rows_q4k_m_avx512<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q8_0:    rows_q80_m_avx512<M>(base, nsb, r0, nrows, qx, outs); break;
        default: break;
    }
}

}  // namespace

void rows_dot_iq_avx512(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    alignas(64) Q8KBlk qx[32];
    quantize_q8k_avx512(x, nsb, qx);
    const Q8KBlk* qp[1] = {qx};
    float* op[1] = {out};
    dispatch_iq_m_avx512<1>(code, base, nsb, r0, nrows, qp, op);
}

void rows_dot_iq_m_avx512(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs) {
    const int nsb = K >> 8;
    if ((K & 255) != 0 || nsb <= 0 || nsb > 32) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        alignas(64) Q8KBlk qx[4][32];
        const Q8KBlk* qp[4];
        float* op[4];
        for (int k = 0; k < mc; ++k) {
            quantize_q8k_avx512(xs[m0 + k], nsb, qx[k]);
            qp[k] = qx[k];
            op[k] = outs[m0 + k];
        }
        switch (mc) {
            case 1: dispatch_iq_m_avx512<1>(code, base, nsb, r0, nrows, qp, op); break;
            case 2: dispatch_iq_m_avx512<2>(code, base, nsb, r0, nrows, qp, op); break;
            case 3: dispatch_iq_m_avx512<3>(code, base, nsb, r0, nrows, qp, op); break;
            default: dispatch_iq_m_avx512<4>(code, base, nsb, r0, nrows, qp, op); break;
        }
    }
}

}  // namespace ncx::cpux
