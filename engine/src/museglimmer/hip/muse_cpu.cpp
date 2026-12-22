// Optional CPU cold FFN decode (AVX2/FMA/F16C on x86-64, portable scalar
// fallback elsewhere). Read the same pinned GGUF bytes that prefill streams
// to the GPU. Only the activation and result cross PCIe.
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && ((defined(__FMA__) && defined(__F16C__)) || defined(_MSC_VER))
#include <immintrin.h>
#define MUSE_CPU_AVX2 1
#else
#define MUSE_CPU_AVX2 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "muse_cpu_q8.hpp"

namespace {

constexpr int kBlock = 256;
constexpr int kBytes = 144;

inline float half_at(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
#if MUSE_CPU_AVX2
    return _cvtsh_ss(bits);
#else
    return muse_cpu_q8::detail::f16_to_f32(bits);
#endif
}

#if MUSE_CPU_AVX2
// Scale and minimum each occupy six bits per group. The high two
// bits of groups 4..7 live alongside the low six bits of groups 0..3.
inline void coeff(const uint8_t* q, int j, float d, float dm, __m256& scale, __m256& minimum) {
    const int sc = j < 4 ? q[j] & 63 : (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
    const int mn = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    scale = _mm256_set1_ps(d * sc);
    minimum = _mm256_set1_ps(dm * mn);
}

inline __m256 dot8(__m256 acc, __m128i bytes, __m256 scale, __m256 minimum, const float* x) {
    const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    const __m256 w = _mm256_fmsub_ps(q, scale, minimum);
    return _mm256_fmadd_ps(w, _mm256_loadu_ps(x), acc);
}

// GGUF Q4_K, FP32 activations. Four independent accumulators per row.
// Reduction order differs from a GPU block reduction.
float dot_q4(const uint8_t* row, const float* x, int width) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a;
    const __m128i mask = _mm_set1_epi8(15);
    for (int k = 0; k < width; k += kBlock, row += kBytes) {
        const float d = half_at(row), dm = half_at(row + 2);
        for (int j = 0; j < 8; j += 2) {
            __m256 s0, m0, s1, m1;
            coeff(row + 4, j, d, dm, s0, m0);
            coeff(row + 4, j + 1, d, dm, s1, m1);
            const uint8_t* p = row + 16 + 16 * j;
            for (int i = 0; i < 32; i += 16) {
                const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
                const __m128i lo = _mm_and_si128(packed, mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
                const float* v = x + k + 32 * j + i;
                a = dot8(a, lo, s0, m0, v);
                b = dot8(b, _mm_srli_si128(lo, 8), s0, m0, v + 8);
                c = dot8(c, hi, s1, m1, v + 32);
                e = dot8(e, _mm_srli_si128(hi, 8), s1, m1, v + 40);
            }
        }
    }
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, e));
    const __m128 v = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const __m128 pair = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 0x55)));
}
#else
// Portable scalar fallback for non-x86 or builds without AVX2/FMA/F16C.
float dot_q4(const uint8_t* row, const float* x, int width) {
    float acc = 0.0f;
    for (int k = 0; k < width; k += kBlock, row += kBytes) {
        const float d = half_at(row);
        const float dm = half_at(row + 2);
        const uint8_t* q = row + 4;
        for (int j = 0; j < 8; j += 2) {
            int sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            muse_cpu_q8::detail::decode_scale_min(q, j, sc0, mn0);
            muse_cpu_q8::detail::decode_scale_min(q, j + 1, sc1, mn1);
            const float s0 = d * static_cast<float>(sc0);
            const float m0 = dm * static_cast<float>(mn0);
            const float s1 = d * static_cast<float>(sc1);
            const float m1 = dm * static_cast<float>(mn1);
            const uint8_t* p = row + 16 + 16 * j;
            const float* v = x + k + 32 * j;
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = p[i];
                const float w0 = static_cast<float>(byte & 0x0Fu) * s0 - m0;
                const float w1 = static_cast<float>(byte >> 4) * s1 - m1;
                acc += w0 * v[i] + w1 * v[i + 32];
            }
        }
    }
    return acc;
}
#endif

// Use one quantized copy of each input for both projections. The single
// thread entering the function owns scratch, shared via ordinary pointers.
void ffn_q8(const uint8_t* gate, const uint8_t* up, const uint8_t* down,
            const float* x, float* y, int N, int FF, float* hidden) {
    using namespace muse_cpu_q8;
    const int in_blocks = N / kBlock, out_blocks = FF / kBlock;
    const size_t in_stride = size_t(in_blocks) * kBytes;
    const size_t out_stride = size_t(out_blocks) * kBytes;
    thread_local std::vector<Block> blocks;
    blocks.resize(std::max(in_blocks, out_blocks));
    Block* q = blocks.data();
    for (int i = 0; i < in_blocks; ++i) quantize(x + i * kBlock, q[i]);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < FF; ++i) {
            const float g = dot(gate + i * in_stride, q, in_blocks);
            const float u = dot(up + i * in_stride, q, in_blocks);
            hidden[i] = (g / (1.f + std::exp(-g))) * u;
        }
        // Both implicit barriers are required. Finish reading q before
        // reusing it, then publish every hidden block before the down dot.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < out_blocks; ++i) quantize(hidden + i * kBlock, q[i]);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < N; ++i)
            y[i] = dot(down + i * out_stride, q, out_blocks);
    }
}

}  // namespace

// One token. The caller checks the three Q4_K tensors and block-aligned
// widths. Post-FFN normalization and residual addition stay on the GPU.
void muse_cpu_ffn(const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                  const float* x, float* y, int N, int FF) {
    const size_t in_stride = size_t(N / kBlock) * kBytes;
    const size_t out_stride = size_t(FF / kBlock) * kBytes;
    thread_local std::vector<float> scratch;
    scratch.resize(FF);
    float* hidden = scratch.data();
    const char* mode = std::getenv("MUSE_CPU_FFN_Q8");
    if (mode && std::strcmp(mode, "1") == 0)
        return ffn_q8(gate, up, down, x, y, N, FF, hidden);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < FF; ++i) {
            const float g = dot_q4(gate + i * in_stride, x, N);
            const float u = dot_q4(up + i * in_stride, x, N);
            hidden[i] = (g / (1.f + std::exp(-g))) * u;
        }
        // The implicit barrier above makes all hidden elements available.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < N; ++i)
            y[i] = dot_q4(down + i * out_stride, hidden, FF);
    }
}
