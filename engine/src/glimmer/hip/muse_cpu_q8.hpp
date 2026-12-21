#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace muse_cpu_q8 {

struct Block {
    int8_t q[256];
    int16_t sums[8];
    float d;
};

inline void quantize(const float* x, Block& b) {
    float peak = 0;
    bool finite = true;
    for (int i = 0; i < 256; ++i) {
        finite &= std::isfinite(x[i]);
        peak = std::max(peak, std::abs(x[i]));
    }
    // A NaN or infinity has no code. Mark the block so every dot that
    // reads it returns NaN instead of a finite value.
    if (!finite) {
        b = {};
        b.d = std::nanf("");
        return;
    }
    b.d = peak / 127.f;
    if (b.d == 0) {
        b = {};
        return;
    }

    // Bound the conversion even if the scale rounded to a subnormal.
    for (int g = 0; g < 8; ++g) {
        int sum = 0;
        for (int i = 32 * g; i < 32 * (g + 1); ++i) {
            const float code = std::nearbyint(x[i] / b.d);
            b.q[i] = static_cast<int8_t>(std::min(127.f, std::max(-127.f, code)));
            sum += b.q[i];
        }
        b.sums[g] = static_cast<int16_t>(sum);
    }
}

// Return eight scales followed by eight minima, one byte per coefficient.
inline __m128i coefficients(__m128i header) {
    // Header words 1 and 2 hold the first four scales and minima in bits
    // 0..5 of each byte. For groups 4..7, take a nibble from word 3 and
    // put bits 6..7 of the corresponding earlier byte in positions 4..5.
    const __m128i arranged = _mm_shuffle_epi32(header, _MM_SHUFFLE(3, 2, 3, 1));
    const __m128i low = _mm_srlv_epi32(arranged, _mm_setr_epi32(0, 0, 0, 4));
    const __m128i high = _mm_srli_epi16(_mm_shuffle_epi32(header, _MM_SHUFFLE(2, 2, 1, 1)), 2);
    return _mm_or_si128(_mm_and_si128(low, _mm_set1_epi64x(0x0f0f0f0f3f3f3f3f)),
                        _mm_and_si128(high, _mm_set1_epi64x(0x3030303000000000)));
}

inline __m256i group_dot(__m256i codes, const int8_t* q, __m256i scales, int group) {
    const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    // Each pair fits in int16 even for -128: 2 * 15 * 128 = 3840.
    const __m256i pairs = _mm256_maddubs_epi16(codes, values);
    // Shuffle one scale into the low byte of every word, zeroing the high byte.
    const __m256i scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(-256 + group));
    return _mm256_madd_epi16(pairs, scale);
}

// A 144-byte Q4_K block stores four pairs of groups after its 16-byte
// header. The low and high nibbles address consecutive groups of 32.
inline float dot(const uint8_t* row, const Block* x, int blocks) {
    __m256d total = _mm256_setzero_pd();
    __m256d bias = _mm256_setzero_pd();
    const __m256i mask = _mm256_set1_epi8(15);
    for (int k = 0; k < blocks; ++k, row += 144) {
        const __m128i header = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        const __m128i coeff = coefficients(header);
        const __m256i scales = _mm256_broadcastq_epi64(coeff);
        __m256i products = _mm256_setzero_si256();
        for (int g = 0; g < 8; g += 2) {
            const auto* p = reinterpret_cast<const __m256i*>(row + 16 + g * 16);
            const __m256i packed = _mm256_loadu_si256(p);
            const __m256i lo = _mm256_and_si256(packed, mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
            const int8_t* q = x[k].q + g * 32;
            const __m256i a = group_dot(lo, q, scales, g);
            const __m256i b = group_dot(hi, q + 32, scales, g + 1);
            products = _mm256_add_epi32(products, _mm256_add_epi32(a, b));
        }

        // Each group shares a minimum, so subtract it once using the saved sum.
        const __m128i mins = _mm_unpackhi_epi8(coeff, _mm_setzero_si128());
        const __m128i sums = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[k].sums));
        const __m128i offsets = _mm_madd_epi16(mins, sums);
        const __m128i weights = _mm_add_epi32(_mm256_castsi256_si128(products),
                                             _mm256_extracti128_si256(products, 1));

        // Apply both half scales to the activation scale. Accumulate the
        // two terms separately in double and reduce only once per row.
        const __m128 factors = _mm_cvtph_ps(_mm_loadu_si32(row));
        const __m128d scaled = _mm_cvtps_pd(_mm_mul_ps(factors, _mm_set1_ps(x[k].d)));
        const __m256d d = _mm256_broadcastsd_pd(scaled);
        const __m256d dm = _mm256_broadcastsd_pd(_mm_unpackhi_pd(scaled, scaled));
        total = _mm256_fmadd_pd(d, _mm256_cvtepi32_pd(weights), total);
        bias = _mm256_fmadd_pd(dm, _mm256_cvtepi32_pd(offsets), bias);
    }
    total = _mm256_sub_pd(total, bias);
    const __m128d halves = _mm_add_pd(_mm256_castpd256_pd128(total), _mm256_extractf128_pd(total, 1));
    return static_cast<float>(_mm_cvtsd_f64(_mm_add_sd(halves, _mm_unpackhi_pd(halves, halves))));
}

}  // namespace muse_cpu_q8
