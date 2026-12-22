// Cleanroom Q4_K x Q8_K block dot product for optional x86-64 CPU FFN decode.
// Implements the 144-byte block layout directly (fp16 d, fp16 dmin, 12 packed
// 6-bit scale/min bytes, 128 packed 4-bit weight bytes) with one activation
// scale per 256 elements and eight 32-element sub-block sums.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef MUSE_CPU_Q8_AVX2
#if defined(__AVX2__) && ((defined(__F16C__) && defined(__FMA__)) || defined(_MSC_VER))
#include <immintrin.h>
#define MUSE_CPU_Q8_AVX2 1
#else
#define MUSE_CPU_Q8_AVX2 0
#endif
#elif MUSE_CPU_Q8_AVX2
#include <immintrin.h>
#endif

namespace muse_cpu_q8 {

struct Block {
    int8_t q[256];
    int16_t sums[8];
    float d;
};

namespace detail {

inline float f16_to_f32(uint16_t bits) {
#if MUSE_CPU_Q8_AVX2
    return _cvtsh_ss(bits);
#else
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = float(mant) * (1.0f / float(1u << 24));
            return (bits & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void decode_scale_min(const uint8_t* packed, int sub, int& sc, int& mn) {
    if (sub < 4) {
        sc = packed[sub] & 0x3Fu;
        mn = packed[sub + 4] & 0x3Fu;
    } else {
        sc = (packed[sub + 4] & 0x0Fu) | ((packed[sub - 4] >> 6) << 4);
        mn = (packed[sub + 4] >> 4) | ((packed[sub] >> 6) << 4);
    }
}

#if MUSE_CPU_Q8_AVX2
inline int32_t hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i s1 = _mm_add_epi32(lo, hi);
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0x4E));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    return _mm_cvtsi128_si32(s3);
}
#endif

}  // namespace detail

inline void quantize(const float* x, Block& b) {
    float abs_max = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float v = x[i];
        if (!std::isfinite(v)) {
            b = {};
            b.d = v;
            return;
        }
        abs_max = std::max(abs_max, std::fabs(v));
    }
    if (abs_max == 0.0f) {
        b = {};
        return;
    }
    b.d = abs_max * (1.0f / 127.0f);
    const float scale = 127.0f / abs_max;
    const bool finite_scale = std::isfinite(scale);
    for (int g = 0; g < 8; ++g) {
        int group_sum = 0;
        const int base = g * 32;
        for (int i = 0; i < 32; ++i) {
            const float raw = finite_scale ? (x[base + i] * scale) : ((x[base + i] / abs_max) * 127.0f);
            const float rounded = std::max(-127.0f, std::min(127.0f, std::nearbyint(raw)));
            const int8_t qv = static_cast<int8_t>(rounded);
            b.q[base + i] = qv;
            group_sum += qv;
        }
        b.sums[g] = static_cast<int16_t>(group_sum);
    }
}

inline float dot(const uint8_t* row, const Block* x, int blocks) {
    double total = 0.0;
    double min_corr = 0.0;
    for (int k = 0; k < blocks; ++k, row += 144) {
        const float d_w = detail::f16_to_f32(detail::load_u16(row));
        const float dm_w = detail::f16_to_f32(detail::load_u16(row + 2));
        const float d_x = x[k].d;
        const uint8_t* sm = row + 4;
        const uint8_t* qs = row + 16;

        int32_t block_scaled_dot = 0;
        int32_t block_min_sum = 0;

#if MUSE_CPU_Q8_AVX2
        const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
        __m256i acc_i32 = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            int sc_lo = 0, mn_lo = 0, sc_hi = 0, mn_hi = 0;
            detail::decode_scale_min(sm, pair * 2, sc_lo, mn_lo);
            detail::decode_scale_min(sm, pair * 2 + 1, sc_hi, mn_hi);
            block_min_sum += mn_lo * int32_t(x[k].sums[pair * 2]);
            block_min_sum += mn_hi * int32_t(x[k].sums[pair * 2 + 1]);

            const __m256i wbytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + pair * 32));
            const __m256i wlo = _mm256_and_si256(wbytes, nibble_mask);
            const __m256i whi = _mm256_and_si256(_mm256_srli_epi16(wbytes, 4), nibble_mask);
            const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[k].q + pair * 64));
            const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[k].q + pair * 64 + 32));

            // Unsigned 4-bit weight [0..15] x signed int8 activation [-127..127];
            // sum of two products fits cleanly in signed int16 (max |3810|).
            const __m256i plo = _mm256_maddubs_epi16(wlo, xlo);
            const __m256i phi = _mm256_maddubs_epi16(whi, xhi);
            const __m256i vsc_lo = _mm256_set1_epi16(static_cast<int16_t>(sc_lo));
            const __m256i vsc_hi = _mm256_set1_epi16(static_cast<int16_t>(sc_hi));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(plo, vsc_lo));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(phi, vsc_hi));
        }
        block_scaled_dot = detail::hsum_epi32(acc_i32);
#else
        for (int pair = 0; pair < 4; ++pair) {
            int sc_lo = 0, mn_lo = 0, sc_hi = 0, mn_hi = 0;
            detail::decode_scale_min(sm, pair * 2, sc_lo, mn_lo);
            detail::decode_scale_min(sm, pair * 2 + 1, sc_hi, mn_hi);
            block_min_sum += mn_lo * int32_t(x[k].sums[pair * 2]);
            block_min_sum += mn_hi * int32_t(x[k].sums[pair * 2 + 1]);

            int32_t dlo = 0;
            int32_t dhi = 0;
            const uint8_t* wp = qs + pair * 32;
            const int8_t* xp0 = x[k].q + pair * 64;
            const int8_t* xp1 = xp0 + 32;
            for (int i = 0; i < 32; ++i) {
                dlo += int32_t(wp[i] & 0x0Fu) * int32_t(xp0[i]);
                dhi += int32_t(wp[i] >> 4) * int32_t(xp1[i]);
            }
            block_scaled_dot += sc_lo * dlo + sc_hi * dhi;
        }
#endif
        total += (double(d_w) * double(d_x)) * double(block_scaled_dot);
        min_corr += (double(dm_w) * double(d_x)) * double(block_min_sum);
    }
    return static_cast<float>(total - min_corr);
}

}  // namespace muse_cpu_q8
