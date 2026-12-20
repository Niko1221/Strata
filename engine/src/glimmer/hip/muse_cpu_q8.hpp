// Q4_K x Q8_K AVX2 dot adapted from ggml_vec_dot_q4_K_q8_K in
// llama.cpp cd2112da8, ggml/src/ggml-cpu/arch/x86/quants.c.
// The temporary activation format here uses one sum per 32 values.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace muse_cpu_q8 {

// Quantize each activation block once for all output rows. These temporary
// bytes have no connection to the KV cache or the serialized model.
struct Block {
    int8_t q[256];
    int16_t sums[8];
    float d;
};

inline void quantize(const float* x, Block& b) {
    float peak = 0;
    for (int i = 0; i < 256; ++i) {
        if (!std::isfinite(x[i])) {
            b = {};
            b.d = x[i];  // propagate invalid input without a float-to-integer cast
            return;
        }
        peak = std::max(peak, std::fabs(x[i]));
    }
    if (peak == 0) {
        b = {};
        return;
    }
    b.d = peak / 127.f;
    const float inv = 127.f / peak;
    for (int j = 0; j < 8; ++j) {
        int sum = 0;
        for (int i = j * 32; i < j * 32 + 32; ++i) {
            const float q = std::isfinite(inv) ? x[i] * inv : (x[i] / peak) * 127.f;
            b.q[i] = static_cast<int8_t>(std::nearbyint(q));
            sum += b.q[i];
        }
        b.sums[j] = static_cast<int16_t>(sum);
    }
}

// Expand 12 packed bytes into eight scale bytes followed by eight minima.
// The 16-byte load includes four unused bytes from the same Q4_K block.
inline __m128i coefficients(const uint8_t* p) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i first = _mm_and_si128(packed, _mm_set1_epi8(63));
    const __m128i nibbles = _mm_unpackhi_epi32(packed, _mm_srli_epi16(packed, 4));
    const __m128i last = _mm_or_si128(_mm_and_si128(nibbles, _mm_set1_epi8(15)),
                                     _mm_and_si128(_mm_srli_epi16(packed, 2), _mm_set1_epi8(48)));
    return _mm_unpacklo_epi32(first, last);
}

inline float dot(const uint8_t* row, const Block* x, int blocks) {
    const __m256i mask = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    __m128 correction = _mm_setzero_ps();
    for (int k = 0; k < blocks; ++k, row += 144) {
        const __m128 dm = _mm_cvtph_ps(_mm_loadu_si32(row));
        const __m128i params = coefficients(row + 4);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(params, 8));
        const __m128i sums = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[k].sums));
        const __m128 m = _mm_mul_ps(_mm_shuffle_ps(dm, dm, 0x55), _mm_set1_ps(x[k].d));
        correction = _mm_fnmadd_ps(m, _mm_cvtepi32_ps(_mm_madd_epi16(mins, sums)), correction);

        // Each unsigned nibble multiplies one signed byte. A pair sums to
        // at most 3810 in magnitude, so maddubs cannot saturate.
        const __m256i scales = _mm256_broadcastsi128_si256(_mm_cvtepu8_epi16(params));
        __m256i dots = _mm256_setzero_si256();
        for (int j = 0; j < 8; j += 2) {
            const auto* w = reinterpret_cast<const __m256i*>(row + 16 + j * 16);
            const auto* v = reinterpret_cast<const __m256i*>(x[k].q + j * 32);
            const __m256i packed = _mm256_loadu_si256(w);
            const __m256i lo = _mm256_and_si256(packed, mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
            const __m256i sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + j * 0x0202));
            const __m256i sh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0302 + j * 0x0202));
            const __m256i a = _mm256_maddubs_epi16(lo, _mm256_loadu_si256(v));
            const __m256i b = _mm256_maddubs_epi16(hi, _mm256_loadu_si256(v + 1));
            dots = _mm256_add_epi32(dots, _mm256_add_epi32(_mm256_madd_epi16(a, sl),
                                                         _mm256_madd_epi16(b, sh)));
        }
        const __m256 d = _mm256_set1_ps(_mm_cvtss_f32(dm) * x[k].d);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dots), acc);
    }
    const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 pair = _mm_hadd_ps(sum, correction);
    const __m128 halves = _mm_hadd_ps(pair, pair);
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_movehdup_ps(halves)));
}

}  // namespace muse_cpu_q8
