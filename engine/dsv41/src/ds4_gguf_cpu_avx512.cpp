// engine/dsv41/src/ds4_gguf_cpu_avx512.cpp
//
// Dedicated AVX-512 translation unit for DeepSeek-V4.1 CPU MXFP4 expert rows.
// Compiled exclusively with /arch:AVX512 (MSVC) or -mavx512f -mavx512bw -mavx512dq -mavx512vl (GCC/Clang)
// so baseline translation units remain 100% portable to non-AVX-512 and non-AVX2 CPUs.
// Dispatched at runtime ONLY after CPUID(7,0).EBX[F,BW] + OSXSAVE + XCR0[7:5,2:1]==0xE6 verification.
//
// Microarchitecture tuning:
//   - 2x-unrolled dual ZMM accumulators (acc0/acc1) break the 4-cycle VFMADD231PS
//     dependency chain on Zen 4/5 & Intel AVX-512 dual-port FMA units.
//   - Software L1 prefetch (_mm_prefetch _MM_HINT_T0) streams upcoming weight blocks
//     ahead of the dequantize-FMA pipeline.
#include "ds4_gguf_cpu.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__AVX512F__) || defined(_MSC_VER))
#define DS4_BUILD_AVX512 1
#include <immintrin.h>
#endif

namespace strata::ds4::gguf {

namespace {
constexpr int kBlock = 32;
constexpr int kBytes = 17;

inline float e8m0_half_512(uint32_t e) noexcept {
    const uint32_t bits = e < 2u ? (0x00200000u << e) : ((e - 1u) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
}  // namespace

#if defined(DS4_BUILD_AVX512)
void mx_cpu_rows_avx512(const uint8_t* w, size_t rb, int k, int r0, int r1,
                        const float* const* x, int n, float* const* y) {
    if (w == nullptr || x == nullptr || y == nullptr || n <= 0 || k < kBlock || r0 < 0 || r1 <= r0) {
        return;
    }
    // Chunk activations by kMxCpuMaxN to guarantee zero stack buffer overflow regardless of caller's n.
    for (int i0 = 0; i0 < n; i0 += kMxCpuMaxN) {
        const int nc = (n - i0) < kMxCpuMaxN ? (n - i0) : kMxCpuMaxN;
        for (int i = 0; i < nc; ++i) {
            if (x[i0 + i] == nullptr || y[i0 + i] == nullptr) return;
        }
        // 16-entry signed int8 MXFP4 LUT: 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12
        const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const int nb = k / kBlock;

        for (int r = r0; r < r1; ++r) {
            const uint8_t* p = w + static_cast<size_t>(r) * rb;
            __m512 acc0[kMxCpuMaxN];
            __m512 acc1[kMxCpuMaxN];
            for (int i = 0; i < nc; ++i) {
                acc0[i] = _mm512_setzero_ps();
                acc1[i] = _mm512_setzero_ps();
            }

            int b = 0;
            for (; b + 1 < nb; b += 2, p += 2 * kBytes) {
                if (b + 8 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(p + 8 * kBytes), _MM_HINT_T0);
                }
                const uint8_t* p0 = p;
                const uint8_t* p1 = p + kBytes;

                const __m512 d0 = _mm512_set1_ps(e8m0_half_512(p0[0]));
                const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 1));
                const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(q0, m4));
                const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m4));
                const __m512 w0a = _mm512_mul_ps(d0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)));
                const __m512 w0b = _mm512_mul_ps(d0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)));

                const __m512 d1 = _mm512_set1_ps(e8m0_half_512(p1[0]));
                const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 1));
                const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(q1, m4));
                const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), m4));
                const __m512 w1a = _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)));
                const __m512 w1b = _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)));

                const size_t xoff = static_cast<size_t>(b) * static_cast<size_t>(kBlock);
                for (int i = 0; i < nc; ++i) {
                    const float* xb = x[i0 + i] + xoff;
                    acc0[i] = _mm512_fmadd_ps(w0a, _mm512_loadu_ps(xb), acc0[i]);
                    acc1[i] = _mm512_fmadd_ps(w0b, _mm512_loadu_ps(xb + 16), acc1[i]);
                    acc0[i] = _mm512_fmadd_ps(w1a, _mm512_loadu_ps(xb + 32), acc0[i]);
                    acc1[i] = _mm512_fmadd_ps(w1b, _mm512_loadu_ps(xb + 48), acc1[i]);
                }
            }
            for (; b < nb; ++b, p += kBytes) {
                const __m512 d = _mm512_set1_ps(e8m0_half_512(p[0]));
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                const __m512 w0 = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)));
                const __m512 w1 = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)));
                const size_t xoff = static_cast<size_t>(b) * static_cast<size_t>(kBlock);
                for (int i = 0; i < nc; ++i) {
                    const float* xb = x[i0 + i] + xoff;
                    acc0[i] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), acc0[i]);
                    acc1[i] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), acc1[i]);
                }
            }
            for (int i = 0; i < nc; ++i) {
                y[i0 + i][r - r0] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[i], acc1[i]));
            }
        }
    }
}
#else
void mx_cpu_rows_avx512(const uint8_t* w, size_t rb, int k, int r0, int r1,
                        const float* const* x, int n, float* const* y) {
    mx_cpu_rows(w, rb, k, r0, r1, x, n, y);
}
#endif

}  // namespace strata::ds4::gguf
