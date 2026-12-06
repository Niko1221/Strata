// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_cpu_experts.cpp - CPU kernels for routed MXFP4 experts (AVX-512 with scalar fallback).

#include "ergo_cpu_experts.hpp"

#include <cmath>
#include <cstring>

#include "ergo_mxfp4.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define STRATA_ERGO_X86_DISPATCH 1
#endif

namespace strata::ergo {

namespace {

// UE8M0 block scale times 0.5 (the E2M1 table below holds twice the value so that it fits int8).
struct ScaleLut {
    float half[256];
    ScaleLut() noexcept {
        for (int e = 0; e < 256; ++e) half[e] = 0.5f * ue8m0_to_float(static_cast<uint8_t>(e));
    }
};
const ScaleLut kScaleLut;

void gemv_scalar(const uint8_t* packed, const uint8_t* scales, const float* x, float* y, int rows, int cols) noexcept {
    const size_t p_stride = static_cast<size_t>(cols / 2);
    const size_t s_stride = static_cast<size_t>(cols / 32);
    for (int r = 0; r < rows; ++r) {
        y[r] = mxfp4_dot_row_f32(packed + static_cast<size_t>(r) * p_stride, scales + static_cast<size_t>(r) * s_stride, x, cols);
    }
}

#ifdef STRATA_ERGO_X86_DISPATCH
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,ssse3")))
void gemv_avx512(const uint8_t* packed, const uint8_t* scales, const float* x, float* y, int rows, int cols) noexcept {
    const int n_blocks = cols >> 5;
    const size_t p_stride = static_cast<size_t>(cols >> 1);
    // E2M1 code -> 2 * value (bit 3 is the sign).
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i nib = _mm_set1_epi8(0x0F);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* p = packed + static_cast<size_t>(r) * p_stride;
        const uint8_t* s = scales + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < n_blocks; b += 2) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (static_cast<size_t>(b) << 4)));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (static_cast<size_t>(b + 1) << 4)));
            const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(b0, nib));
            const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
            const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(b1, nib));
            const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
            const float* xb = x + (static_cast<size_t>(b) << 5);
            // Low nibble = even column, high nibble = odd column.
            const __m512 w00 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpacklo_epi8(lo0, hi0)));
            const __m512 w01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpackhi_epi8(lo0, hi0)));
            const __m512 w10 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpacklo_epi8(lo1, hi1)));
            const __m512 w11 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpackhi_epi8(lo1, hi1)));
            const __m512 t0 = _mm512_fmadd_ps(w00, _mm512_loadu_ps(xb), _mm512_mul_ps(w01, _mm512_loadu_ps(xb + 16)));
            const __m512 t1 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(xb + 32), _mm512_mul_ps(w11, _mm512_loadu_ps(xb + 48)));
            acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(kScaleLut.half[s[b]]), acc0);
            acc1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(kScaleLut.half[s[b + 1]]), acc1);
        }
        for (; b < n_blocks; ++b) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (static_cast<size_t>(b) << 4)));
            const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(b0, nib));
            const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
            const float* xb = x + (static_cast<size_t>(b) << 5);
            const __m512 w00 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpacklo_epi8(lo0, hi0)));
            const __m512 w01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpackhi_epi8(lo0, hi0)));
            const __m512 t0 = _mm512_fmadd_ps(w00, _mm512_loadu_ps(xb), _mm512_mul_ps(w01, _mm512_loadu_ps(xb + 16)));
            acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(kScaleLut.half[s[b]]), acc0);
        }
        y[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}

bool cpu_has_avx512() noexcept {
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    return ok;
}
#endif

}  // namespace

bool ergo_cpu_mxfp4_is_vectorised() noexcept {
#ifdef STRATA_ERGO_X86_DISPATCH
    return cpu_has_avx512();
#else
    return false;
#endif
}

void ergo_cpu_mxfp4_gemv(const uint8_t* packed, const uint8_t* scales, const float* x, float* y, int rows, int cols) noexcept {
#ifdef STRATA_ERGO_X86_DISPATCH
    if (cpu_has_avx512() && (cols % 32) == 0) {
        gemv_avx512(packed, scales, x, y, rows, cols);
        return;
    }
#endif
    gemv_scalar(packed, scales, x, y, rows, cols);
}

void ergo_cpu_expert_forward(const uint8_t* up_packed, const uint8_t* up_scale,
                             const uint8_t* down_packed, const uint8_t* down_scale,
                             const float* norm_scale, const float* x, int H, int I,
                             float eps, float weight, bool use_norm,
                             float* hid, float* out) noexcept {
    ergo_cpu_mxfp4_gemv(up_packed, up_scale, x, hid, I, H);
    ergo_cpu_relu2(hid, I);
    ergo_cpu_mxfp4_gemv(down_packed, down_scale, hid, out, H, I);
    ergo_cpu_expert_finish(norm_scale, H, eps, weight, use_norm, out);
}

void ergo_cpu_relu2(float* v, int n) noexcept {
    for (int i = 0; i < n; ++i) {
        const float t = v[i] > 0.0f ? v[i] : 0.0f;
        v[i] = t * t;
    }
}

void ergo_cpu_expert_finish(const float* norm_scale, int H, float eps, float weight, bool use_norm, float* out) noexcept {
    if (use_norm) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) ss += static_cast<double>(out[i]) * static_cast<double>(out[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps)));
        for (int i = 0; i < H; ++i) out[i] = weight * (out[i] * inv * norm_scale[i]);
    } else {
        for (int i = 0; i < H; ++i) out[i] *= weight;
    }
}

}  // namespace strata::ergo
