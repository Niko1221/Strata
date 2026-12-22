// engine/src/glimmer/glimmer_vision.cpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF

#include "glimmer_runtime_flags.hpp"
#include "glimmer_vision.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#if defined(STRATA_VISION_CUDA)
#include "glimmer_vision_cuda.hpp"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define GLIMMER_VISION_GCC_X64_DISPATCH 1
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(__AVX2__)
#define GLIMMER_VISION_MSVC_AVX2 1
#include <immintrin.h>
#include <intrin.h>
#endif

namespace strata::glimmer {

namespace {

inline float gelu_f32(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

inline float dot_row_q4_k_scalar(const uint8_t* wrow, const float* x, int n_in) noexcept {
    const int nb = n_in >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 144;
        const float d = fp16_bits_to_f32(rd_u16_le(blk));
        const float dmin = fp16_bits_to_f32(rd_u16_le(blk + 2));
        const uint8_t* sc12 = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;
        int is = 0;
        for (int g = 0; g < 4; ++g) {
            uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
            decode_k4_scale_min(is + 0, sc12, s0, m0);
            decode_k4_scale_min(is + 1, sc12, s1, m1);
            const float d0 = d * static_cast<float>(s0), mn0 = dmin * static_cast<float>(m0);
            const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
            float qsum0 = 0.0f, xsum0 = 0.0f;
            float qsum1 = 0.0f, xsum1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x0 = xb[g * 64 + l];
                const float x1 = xb[g * 64 + 32 + l];
                qsum0 += static_cast<float>(qs[l] & 0x0Fu) * x0;
                xsum0 += x0;
                qsum1 += static_cast<float>(qs[l] >> 4) * x1;
                xsum1 += x1;
            }
            acc += (d0 * qsum0 - mn0 * xsum0) + (d1 * qsum1 - mn1 * xsum1);
            qs += 32;
            is += 2;
        }
    }
    return acc;
}

float dot_row_scalar(int qtype, const uint8_t* wrow, const float* x, int n_in) {
    float acc = 0.0f;
    if (qtype == 0) {
        const float* wf = reinterpret_cast<const float*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += wf[i] * x[i];
        return acc;
    }
    if (qtype == 30) {
        for (int i = 0; i < n_in; ++i) {
            acc += bf16_bits_to_f32(rd_u16_le(wrow + static_cast<size_t>(i) * 2)) * x[i];
        }
        return acc;
    }
    if (qtype == 1) {
        for (int i = 0; i < n_in; ++i) {
            acc += fp16_bits_to_f32(rd_u16_le(wrow + static_cast<size_t>(i) * 2)) * x[i];
        }
        return acc;
    }
    if (qtype == 8) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += static_cast<float>(qs[j]) * xb[j];
            acc += d * s;
        }
        return acc;
    }
    if (qtype == 3) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float m = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint8_t* qs = blk + 4;
            const float* xb = x + b * 32;
            float s = 0.0f, sx = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = qs[j];
                const float x0 = xb[j];
                const float x1 = xb[j + 16];
                s  += static_cast<float>(qb & 0x0Fu) * x0 + static_cast<float>(qb >> 4) * x1;
                sx += x0 + x1;
            }
            acc += d * s + m * sx;
        }
        return acc;
    }
    if (qtype == 12) {
        return dot_row_q4_k_scalar(wrow, x, n_in);
    }
    // Generic fallback for any other GGUF quant format (Q4_0, Q5_*, Q6_K, IQ*, MXFP4, NVFP4, Q2_0).
    thread_local std::vector<float> tmp_row;
    if (static_cast<int>(tmp_row.size()) < n_in) tmp_row.resize(static_cast<size_t>(n_in));
    if (!dequant_row(qtype, wrow, tmp_row.data(), n_in)) {
        throw std::runtime_error("Unsupported vision weight qtype: " + std::to_string(qtype));
    }
    for (int i = 0; i < n_in; ++i) acc += tmp_row[i] * x[i];
    return acc;
}

#if defined(GLIMMER_VISION_GCC_X64_DISPATCH)
__attribute__((target("avx2,fma")))
inline float hsum256_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
float dot_row_avx2(int qtype, const uint8_t* wrow, const float* x, int n_in) {
    if (qtype == 0) {
        __m256 vsum = _mm256_setzero_ps();
        const float* wf = reinterpret_cast<const float*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), vsum);
        }
        float acc = hsum256_avx2(vsum);
        for (; i < n_in; ++i) acc += wf[i] * x[i];
        return acc;
    }
    if (qtype == 30) {
        __m256 vsum = _mm256_setzero_ps();
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
            const __m256i f32i = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            vsum = _mm256_fmadd_ps(_mm256_castsi256_ps(f32i), _mm256_loadu_ps(x + i), vsum);
        }
        float acc = hsum256_avx2(vsum);
        for (; i < n_in; ++i) acc += bf16_bits_to_f32(wb[i]) * x[i];
        return acc;
    }
    if (qtype == 8) {
        float acc = 0.0f;
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            const float* xb = x + b * 32;
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), s);
            acc += d * hsum256_avx2(s);
        }
        return acc;
    }
    if (qtype == 3) {
        float acc = 0.0f;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float m = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo = _mm_and_si128(qb, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, s);
            const __m256 sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            acc += d * hsum256_avx2(s) + m * hsum256_avx2(sx);
        }
        return acc;
    }
    if (qtype == 12) {
        float acc = 0.0f;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = n_in >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 144;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float dmin = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + b * 256;
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                decode_k4_scale_min(is + 0, sc12, s0, m0);
                decode_k4_scale_min(is + 1, sc12, s1, m1);
                const float d0 = d * static_cast<float>(s0), mn0 = dmin * static_cast<float>(m0);
                const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
                __m256 qsum0 = _mm256_setzero_ps(), xsum0 = _mm256_setzero_ps();
                __m256 qsum1 = _mm256_setzero_ps(), xsum1 = _mm256_setzero_ps();
                for (int h = 0; h < 2; ++h) {
                    const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + h * 16));
                    const __m128i lo = _mm_and_si128(qb, mask0f);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
                    const float* x0p = xb + g * 64 + h * 16;
                    const float* x1p = xb + g * 64 + 32 + h * 16;
                    const __m256 x0a = _mm256_loadu_ps(x0p + 0);
                    const __m256 x0b = _mm256_loadu_ps(x0p + 8);
                    const __m256 x1a = _mm256_loadu_ps(x1p + 0);
                    const __m256 x1b = _mm256_loadu_ps(x1p + 8);
                    qsum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0a, qsum0);
                    qsum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x0b, qsum0);
                    xsum0 = _mm256_add_ps(xsum0, _mm256_add_ps(x0a, x0b));
                    qsum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x1a, qsum1);
                    qsum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x1b, qsum1);
                    xsum1 = _mm256_add_ps(xsum1, _mm256_add_ps(x1a, x1b));
                }
                acc += (d0 * hsum256_avx2(qsum0) - mn0 * hsum256_avx2(xsum0)) +
                       (d1 * hsum256_avx2(qsum1) - mn1 * hsum256_avx2(xsum1));
                qs += 32;
                is += 2;
            }
        }
        return acc;
    }
    return dot_row_scalar(qtype, wrow, x, n_in);
}

inline bool cpu_has_avx2_fma() noexcept {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#elif defined(GLIMMER_VISION_MSVC_AVX2)
inline float hsum256_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

float dot_row_avx2(int qtype, const uint8_t* wrow, const float* x, int n_in) {
    if (qtype == 0) {
        __m256 vsum = _mm256_setzero_ps();
        const float* wf = reinterpret_cast<const float*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), vsum);
        }
        float acc = hsum256_avx2(vsum);
        for (; i < n_in; ++i) acc += wf[i] * x[i];
        return acc;
    }
    if (qtype == 8) {
        float acc = 0.0f;
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            const float* xb = x + b * 32;
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), s);
            acc += d * hsum256_avx2(s);
        }
        return acc;
    }
    if (qtype == 3) {
        float acc = 0.0f;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float m = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo = _mm_and_si128(qb, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, s);
            const __m256 sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            acc += d * hsum256_avx2(s) + m * hsum256_avx2(sx);
        }
        return acc;
    }
    return dot_row_scalar(qtype, wrow, x, n_in);
}

inline bool cpu_has_avx2_fma() noexcept {
    static const bool ok = []() {
        int info[4] = {};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 7, 0);
        const bool avx2 = (info[1] & (1 << 5)) != 0;
        __cpuid(info, 1);
        const bool fma = (info[2] & (1 << 12)) != 0;
        return avx2 && fma;
    }();
    return ok;
}
#endif

inline float dot_row(int qtype, const uint8_t* wrow, const float* x, int n_in) {
#if defined(GLIMMER_VISION_GCC_X64_DISPATCH) || defined(GLIMMER_VISION_MSVC_AVX2)
    if (cpu_has_avx2_fma()) return dot_row_avx2(qtype, wrow, x, n_in);
#endif
    return dot_row_scalar(qtype, wrow, x, n_in);
}

struct RawTensor {
    const uint8_t* data = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct LayerWeights {
    RawTensor ln1_w, ln1_b, ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    RawTensor ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b;
};

#if defined(STRATA_VISION_CUDA)
inline bool vision_cuda_env_allowed() noexcept {
    static const bool ok = []() {
        const char* e = std::getenv("MUSE_VISION_CPU");
        return !(e && *e && *e != '0');
    }();
    return ok;
}

inline uint16_t f32_to_bf16_rne_host(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}
#endif

void linear_batch(const RawTensor& w, const float* bias, const float* x, float* y, int T, int n_threads,
                  bool use_gpu = false, bool x_staged = false) {
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0) return;
    (void)use_gpu;
    (void)x_staged;
#if defined(STRATA_VISION_CUDA)
    if (use_gpu && vision_cuda_env_allowed() && w.data != nullptr) {
        bool gpu_ok = false;
        if (vision_cuda::has_cached_weight(w.data)) {
            gpu_ok = vision_cuda::linear_bf16(w.data, nullptr, K, N, x, y, T, x_staged);
        } else if (w.qtype == 30 && w.row_bytes == static_cast<size_t>(K) * 2u) {
            gpu_ok = vision_cuda::linear_bf16(
                w.data, reinterpret_cast<const uint16_t*>(w.data), K, N, x, y, T, x_staged);
        } else {
            // One-time host dequant to BF16 for Q8_0/F32/F16/Q4_* mmproj weights, then cached on GPU.
            std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * static_cast<size_t>(K));
            std::vector<float> tmp_row(static_cast<size_t>(K));
            bool deq_ok = true;
            for (int n = 0; n < N; ++n) {
                const uint8_t* wrow = w.data + static_cast<size_t>(n) * w.row_bytes;
                if (!dequant_row(w.qtype, wrow, tmp_row.data(), K)) {
                    deq_ok = false;
                    break;
                }
                uint16_t* dst = w_bf16.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
                for (int k = 0; k < K; ++k) dst[k] = f32_to_bf16_rne_host(tmp_row[static_cast<size_t>(k)]);
            }
            if (deq_ok) {
                gpu_ok = vision_cuda::linear_bf16(w.data, w_bf16.data(), K, N, x, y, T, x_staged);
            }
        }
        if (gpu_ok) {
            if (bias) {
                for (int t = 0; t < T; ++t) {
                    float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(N);
                    for (int n = 0; n < N; ++n) yt[n] += bias[n];
                }
            }
            return;
        }
    }
#endif
    const int workers = std::max(1, std::min(n_threads, N));
    auto run_range = [&](int r0, int r1) {
        for (int n = r0; n < r1; ++n) {
            const uint8_t* wrow = w.data + static_cast<size_t>(n) * w.row_bytes;
            const float b = bias ? bias[n] : 0.0f;
            for (int t = 0; t < T; ++t) {
                y[static_cast<size_t>(t) * N + n] =
                    dot_row(w.qtype, wrow, x + static_cast<size_t>(t) * K, K) + b;
            }
        }
    };
    if (workers <= 1) {
        run_range(0, N);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    const int per = (N + workers - 1) / workers;
    for (int i = 0; i < workers; ++i) {
        const int r0 = i * per;
        const int r1 = std::min(N, r0 + per);
        if (r0 < r1) pool.emplace_back(run_range, r0, r1);
    }
    for (auto& th : pool) th.join();
}

void layer_norm_batch(const float* x, const float* w, const float* b, float* y, int T, int H, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * H;
        float* yr = y + static_cast<size_t>(t) * H;
        double mean = 0.0;
        for (int i = 0; i < H; ++i) mean += xr[i];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (int i = 0; i < H; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            yr[i] = (xr[i] - static_cast<float>(mean)) * inv * w[i] + (b ? b[i] : 0.0f);
        }
    }
}

void rms_norm_inplace_no_weight(float* x, int T, int H, float eps) noexcept {
    for (int t = 0; t < T; ++t) {
        float* row = x + static_cast<size_t>(t) * H;
        double sum_sq = 0.0;
        for (int i = 0; i < H; ++i) {
            const double v = static_cast<double>(row[i]);
            sum_sq += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            row[i] *= inv;
        }
    }
}

inline bool env_flag_enabled(const char* name) noexcept {
    return parse_env_bool(std::getenv(name), false);
}

} // namespace

struct GlimmerVision::Impl {
    GgufReader reader;
    mutable std::vector<std::vector<uint8_t>> owned_bufs;
    mutable std::mutex gpu_mu;
    mutable vision_detail::CudaVisionStatePtr gpu_state;

    int image_size = 896;
    int patch_size = 14;
    int merge_size = 2;
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layers = 50;
    int n_head = 16;
    int proj_dim = 6656;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std_v[3] = {0.5f, 0.5f, 0.5f};

    RawTensor patch_w0, patch_w1, pos_embd;
    RawTensor pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    RawTensor mm0, mm1, mm2;
    std::vector<LayerWeights> layers;

    RawTensor get_tensor(const std::string& name, bool required = true) {
        size_t sidx = 0;
        const GgufTensorInfo* ti = reader.find_tensor(name, &sidx);
        if (!ti) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        if (!reader.tensor_in_bounds(*ti, sidx)) {
            throw std::runtime_error("mmproj tensor out of bounds: " + name);
        }
        RawTensor r;
        r.qtype = ti->qtype;
        constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (ti->dims.size() == 1) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = 1;
        } else if (ti->dims.size() >= 2) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt ||
                ti->dims[1] == 0 || ti->dims[1] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = static_cast<int>(ti->dims[1]);
        }
        r.row_bytes = qtype_row_bytes(r.qtype, r.n_in);
        if (r.n_in <= 0 || r.n_out <= 0 || r.row_bytes == 0) {
            throw std::runtime_error("mmproj tensor has invalid shape or qtype: " + name);
        }
        if (ti->dims.size() > 2) {
            const uint64_t max_rows = std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(r.row_bytes);
            uint64_t n_rows = 1;
            for (size_t d = 1; d < ti->dims.size(); ++d) {
                if (ti->dims[d] == 0 || ti->dims[d] > max_rows / n_rows) {
                    throw std::runtime_error("mmproj tensor exceeds bounds: " + name);
                }
                n_rows *= ti->dims[d];
            }
        }
        const uint8_t* ptr = reader.shard(sidx).tensor_ptr(*ti);
        if (!ptr) {
            std::vector<uint8_t> buf;
            reader.read_tensor_bytes(name, buf);
            owned_bufs.push_back(std::move(buf));
            ptr = owned_bufs.back().data();
        }
        r.data = ptr;
        return r;
    }

    static const float* as_f32(const RawTensor& t, const std::string& label) {
        if (!t.data || t.qtype != 0) {
            throw std::runtime_error("mmproj expected F32 tensor for " + label +
                                     " (got qtype " + std::to_string(t.qtype) + ")");
        }
        return reinterpret_cast<const float*>(t.data);
    }
};

GlimmerVision::GlimmerVision() : impl_(std::make_unique<Impl>()) {}
GlimmerVision::~GlimmerVision() {
    release_gpu_cache();
}

void GlimmerVision::set_use_gpu(bool enable) {
    if (use_gpu_ && !enable) {
        release_gpu_cache();
    }
    use_gpu_ = enable;
}

void GlimmerVision::set_gpu_mode(VisionGpuMode mode) {
    gpu_opt_explicit_ = true;
    gpu_mode_ = mode;
    if (mode != VisionGpuMode::Resident && impl_) {
        std::lock_guard<std::mutex> lk(impl_->gpu_mu);
        impl_->gpu_state.reset();
    }
}

void GlimmerVision::set_gpu_options(bool enabled, bool resident) {
    if (!enabled) {
        set_gpu_mode(VisionGpuMode::Off);
    } else {
        set_gpu_mode(resident ? VisionGpuMode::Resident : VisionGpuMode::Stream2Slot);
    }
}

void GlimmerVision::release_gpu_cache() {
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->gpu_mu);
        impl_->gpu_state.reset();
    }
#if defined(STRATA_VISION_CUDA)
    vision_cuda::clear_cache();
#endif
}

bool GlimmerVision::load(const std::string& mmproj_gguf, std::string& err) {
    release_gpu_cache();
    try {
        impl_->owned_bufs.clear();
        impl_->reader = GgufReader::open(mmproj_gguf, /*use_mmap=*/true);

        impl_->proj_dim   = impl_->reader.get_i32("clip.vision.projection_dim", impl_->proj_dim);
        impl_->image_size = impl_->reader.get_i32("clip.vision.image_size", impl_->image_size);
        impl_->patch_size = impl_->reader.get_i32("clip.vision.patch_size", impl_->patch_size);
        impl_->n_embd     = impl_->reader.get_i32("clip.vision.embedding_length", impl_->n_embd);
        impl_->n_ff       = impl_->reader.get_i32("clip.vision.feed_forward_length", impl_->n_ff);
        impl_->n_layers   = impl_->reader.get_i32("clip.vision.block_count", impl_->n_layers);
        impl_->n_head     = impl_->reader.get_i32("clip.vision.attention.head_count", impl_->n_head);
        impl_->merge_size = impl_->reader.get_i32("clip.vision.spatial_merge_size", impl_->merge_size);
        impl_->eps        = impl_->reader.get_f32("clip.vision.attention.layer_norm_epsilon", impl_->eps);

        const auto mean_arr = impl_->reader.get_f32_array("clip.vision.image_mean");
        if (mean_arr.size() == 3) std::memcpy(impl_->mean, mean_arr.data(), 12);
        const auto std_arr = impl_->reader.get_f32_array("clip.vision.image_std");
        if (std_arr.size() == 3) std::memcpy(impl_->std_v, std_arr.data(), 12);

        impl_->patch_w0 = impl_->get_tensor("v.patch_embd.weight");
        impl_->patch_w1 = impl_->get_tensor("v.patch_embd.weight.1", false);
        impl_->pos_embd = impl_->get_tensor("v.position_embd.weight");
        impl_->pre_ln_w = impl_->get_tensor("v.pre_ln.weight");
        impl_->pre_ln_b = impl_->get_tensor("v.pre_ln.bias");
        impl_->post_ln_w = impl_->get_tensor("v.post_ln.weight");
        impl_->post_ln_b = impl_->get_tensor("v.post_ln.bias");
        impl_->mm0 = impl_->get_tensor("mm.0.weight");
        impl_->mm1 = impl_->get_tensor("mm.1.weight");
        impl_->mm2 = impl_->get_tensor("mm.2.weight");
        impl_->layers.resize(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& lw = impl_->layers[l];
            lw.ln1_w = impl_->get_tensor(pfx + "ln1.weight");
            lw.ln1_b = impl_->get_tensor(pfx + "ln1.bias");
            lw.ln2_w = impl_->get_tensor(pfx + "ln2.weight");
            lw.ln2_b = impl_->get_tensor(pfx + "ln2.bias");
            lw.q_w = impl_->get_tensor(pfx + "attn_q.weight");
            lw.q_b = impl_->get_tensor(pfx + "attn_q.bias");
            lw.k_w = impl_->get_tensor(pfx + "attn_k.weight");
            lw.k_b = impl_->get_tensor(pfx + "attn_k.bias");
            lw.v_w = impl_->get_tensor(pfx + "attn_v.weight");
            lw.v_b = impl_->get_tensor(pfx + "attn_v.bias");
            lw.out_w = impl_->get_tensor(pfx + "attn_out.weight");
            lw.out_b = impl_->get_tensor(pfx + "attn_out.bias");
            lw.ffn_up_w = impl_->get_tensor(pfx + "ffn_up.weight");
            lw.ffn_up_b = impl_->get_tensor(pfx + "ffn_up.bias");
            lw.ffn_down_w = impl_->get_tensor(pfx + "ffn_down.weight");
            lw.ffn_down_b = impl_->get_tensor(pfx + "ffn_down.bias");
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    patch_size_ = impl_->patch_size;
    merge_size_ = impl_->merge_size;
    loaded_ = true;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const {
    return encode_image_file_traced(image_path, out, nullptr, err);
}

bool GlimmerVision::encode_image_file_traced(const std::string& image_path, VisionImageResult& out,
                                             VisionTrace* trace, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }

    VisionGpuMode mode = gpu_mode_;
    if (!gpu_opt_explicit_) {
        if (env_flag_enabled("GLIMMER_VISION_GPU_FAST")) {
            mode = env_flag_enabled("GLIMMER_VISION_GPU_RESIDENT")
                       ? VisionGpuMode::Resident
                       : VisionGpuMode::Stream2Slot;
        } else {
            mode = VisionGpuMode::Off;
        }
    }
    const bool use_gpu_fast = (mode != VisionGpuMode::Off);

    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char* raw = stbi_load(image_path.c_str(), &img_w, &img_h, &img_c, 3);
    if (!raw) { err = "failed to decode image: " + image_path; return false; }

    const int P = impl_->patch_size;
    const int H = impl_->n_embd;
    const int I = impl_->n_ff;
    const int n_head = impl_->n_head;
    const int head_dim = H / n_head;
    const int M = impl_->merge_size;
    const int align = P * M;
    const int req = std::max(img_w, img_h);
    const int S = std::max(align * 8, std::min(impl_->image_size, ((req + align - 1) / align) * align));
    const int grid = S / P;
    const int n_patches = grid * grid;
    int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (const char* lim = std::getenv("NCXV_THREADS")) {
        char* end = nullptr;
        const long v = std::strtol(lim, &end, 10);
        if (end == lim || *end != '\0' || v <= 0) {
            stbi_image_free(raw);
            err = "NCXV_THREADS must be a positive integer";
            return false;
        }
        const long max_i = static_cast<long>(std::numeric_limits<int>::max());
        n_threads = std::min(n_threads, static_cast<int>(std::min(v, max_i)));
    }

    // Bilinear resize to S x S and normalize with (x/255 - mean) / std
    std::vector<float> pix(static_cast<size_t>(3) * S * S);
    for (int y = 0; y < S; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(S) - 0.5f;
        const int y0 = std::max(0, std::min(img_h - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(img_h - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int x = 0; x < S; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(S) - 0.5f;
            const int x0 = std::max(0, std::min(img_w - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(img_w - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            for (int c = 0; c < 3; ++c) {
                const float v00 = raw[(y0 * img_w + x0) * 3 + c];
                const float v01 = raw[(y0 * img_w + x1) * 3 + c];
                const float v10 = raw[(y1 * img_w + x0) * 3 + c];
                const float v11 = raw[(y1 * img_w + x1) * 3 + c];
                const float v0 = v00 + (v01 - v00) * fx;
                const float v1 = v10 + (v11 - v10) * fx;
                const float v = (v0 + (v1 - v0) * fy) / 255.0f;
                pix[(static_cast<size_t>(c) * S + y) * S + x] = (v - impl_->mean[c]) / impl_->std_v[c];
            }
        }
    }
    stbi_image_free(raw);

    // Patch embedding: [n_patches, H]
    const int patch_k = 3 * P * P;
    const float* pw0 = Impl::as_f32(impl_->patch_w0, "patch_w0");
    const float* pw1 = impl_->patch_w1.data ? Impl::as_f32(impl_->patch_w1, "patch_w1") : nullptr;
    std::vector<float> x(static_cast<size_t>(n_patches) * H, 0.0f);
    std::vector<float> patch_buf(static_cast<size_t>(patch_k));

    for (int py = 0; py < grid; ++py) {
        for (int px = 0; px < grid; ++px) {
            const int pid = py * grid + px;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    const size_t src = (static_cast<size_t>(c) * S + (py * P + dy)) * S + (px * P);
                    std::memcpy(patch_buf.data() + (c * P + dy) * P, pix.data() + src, P * sizeof(float));
                }
            }
            float* dst = x.data() + static_cast<size_t>(pid) * H;
            for (int h = 0; h < H; ++h) {
                const float* w0 = pw0 + static_cast<size_t>(h) * patch_k;
                float acc = 0.0f;
                for (int k = 0; k < patch_k; ++k) acc += w0[k] * patch_buf[k];
                if (pw1) {
                    const float* w1 = pw1 + static_cast<size_t>(h) * patch_k;
                    for (int k = 0; k < patch_k; ++k) acc += w1[k] * patch_buf[k];
                }
                dst[h] = acc;
            }
        }
    }

    // Add learned position embeddings (bilinearly interpolated from 32x32 if grid != 32)
    const int pos_n = impl_->pos_embd.n_out;
    const int pos_g = static_cast<int>(std::round(std::sqrt(static_cast<double>(pos_n))));
    const float* pe = Impl::as_f32(impl_->pos_embd, "pos_embd");
    for (int py = 0; py < grid; ++py) {
        const float sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
        const int y0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(pos_g - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int px = 0; px < grid; ++px) {
            const float sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
            const int x0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(pos_g - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            const float* p00 = pe + static_cast<size_t>(y0 * pos_g + x0) * H;
            const float* p01 = pe + static_cast<size_t>(y0 * pos_g + x1) * H;
            const float* p10 = pe + static_cast<size_t>(y1 * pos_g + x0) * H;
            const float* p11 = pe + static_cast<size_t>(y1 * pos_g + x1) * H;
            float* dst = x.data() + static_cast<size_t>(py * grid + px) * H;
            for (int h = 0; h < H; ++h) {
                const float v0 = p00[h] + (p01[h] - p00[h]) * fx;
                const float v1 = p10[h] + (p11[h] - p10[h]) * fx;
                dst[h] += v0 + (v1 - v0) * fy;
            }
        }
    }

    // Opt-in two-mode cuBLAS BF16 ViT path (strictly OFF by default; activated only via
    // GLIMMER_VISION_GPU_FAST=1 or explicit set_gpu_mode/set_gpu_options).
    if (use_gpu_fast) {
        auto to_view = [](const RawTensor& t) -> vision_detail::TensorView {
            vision_detail::TensorView v;
            v.data = t.data;
            v.type = t.qtype;
            v.n_in = t.n_in;
            v.n_out = t.n_out;
            v.row_bytes = t.row_bytes;
            return v;
        };
        std::vector<vision_detail::LayerView> lviews(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const auto& lw = impl_->layers[static_cast<size_t>(l)];
            auto& lv = lviews[static_cast<size_t>(l)];
            lv.ln1_w = Impl::as_f32(lw.ln1_w, "ln1_w");
            lv.ln1_b = Impl::as_f32(lw.ln1_b, "ln1_b");
            lv.ln2_w = Impl::as_f32(lw.ln2_w, "ln2_w");
            lv.ln2_b = Impl::as_f32(lw.ln2_b, "ln2_b");
            lv.q_w = to_view(lw.q_w);
            lv.q_b = Impl::as_f32(lw.q_b, "q_b");
            lv.k_w = to_view(lw.k_w);
            lv.k_b = Impl::as_f32(lw.k_b, "k_b");
            lv.v_w = to_view(lw.v_w);
            lv.v_b = Impl::as_f32(lw.v_b, "v_b");
            lv.out_w = to_view(lw.out_w);
            lv.out_b = Impl::as_f32(lw.out_b, "out_b");
            lv.ffn_up_w = to_view(lw.ffn_up_w);
            lv.ffn_up_b = Impl::as_f32(lw.ffn_up_b, "ffn_up_b");
            lv.ffn_down_w = to_view(lw.ffn_down_w);
            lv.ffn_down_b = Impl::as_f32(lw.ffn_down_b, "ffn_down_b");
        }
        vision_detail::ModelView mv;
        mv.n_embd = H;
        mv.n_ff = I;
        mv.n_layers = impl_->n_layers;
        mv.n_head = n_head;
        mv.merge_size = M;
        mv.proj_dim = impl_->mm2.n_out;
        mv.eps = impl_->eps;
        mv.pre_ln_w = Impl::as_f32(impl_->pre_ln_w, "pre_ln_w");
        mv.pre_ln_b = Impl::as_f32(impl_->pre_ln_b, "pre_ln_b");
        mv.post_ln_w = Impl::as_f32(impl_->post_ln_w, "post_ln_w");
        mv.post_ln_b = Impl::as_f32(impl_->post_ln_b, "post_ln_b");
        mv.mm0 = to_view(impl_->mm0);
        mv.mm1 = to_view(impl_->mm1);
        mv.mm2 = to_view(impl_->mm2);
        mv.layers = lviews.data();

        vision_detail::GpuResult gres;
        {
            std::lock_guard<std::mutex> lk(impl_->gpu_mu);
            if (!vision_detail::cuda_vision_encode(mv, x.data(), grid, mode,
                                                   trace != nullptr, impl_->gpu_state, gres, err)) {
                return false;
            }
        }
        const int nx = grid / M;
        const int ny = grid / M;
        out.n_tokens = nx * ny;
        out.nx = nx;
        out.ny = ny;
        out.proj_dim = impl_->mm2.n_out;
        out.emb = std::move(gres.proj_out);
        if (trace) {
            trace->grid = grid;
            trace->n_patches = n_patches;
            trace->n_embd = H;
            trace->n_layers = impl_->n_layers;
            trace->mid_layer = impl_->n_layers / 2;
            trace->final_layer = impl_->n_layers - 1;
            trace->patch_out.resize(static_cast<size_t>(n_patches) * H);
            layer_norm_batch(x.data(), mv.pre_ln_w, mv.pre_ln_b,
                             trace->patch_out.data(), n_patches, H, impl_->eps);
            trace->layer0_out = std::move(gres.layer0_out);
            trace->mid_out = std::move(gres.mid_out);
            trace->final_out = std::move(gres.final_out);
            trace->merged_out = std::move(gres.merged_out);
            trace->proj_out = out.emb;
        }
        return true;
    }

    // Pre-LN
    std::vector<float> norm(static_cast<size_t>(n_patches) * H);
    std::vector<float> q(static_cast<size_t>(n_patches) * H);
    std::vector<float> k(static_cast<size_t>(n_patches) * H);
    std::vector<float> v(static_cast<size_t>(n_patches) * H);
    std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
    std::vector<float> branch(static_cast<size_t>(n_patches) * H);
    std::vector<float> ffn(static_cast<size_t>(n_patches) * I);

    layer_norm_batch(x.data(), Impl::as_f32(impl_->pre_ln_w, "pre_ln_w"),
                     Impl::as_f32(impl_->pre_ln_b, "pre_ln_b"),
                     x.data(), n_patches, H, impl_->eps);

    const int mid_layer = impl_->n_layers / 2;
    if (trace) {
        trace->grid = grid;
        trace->n_patches = n_patches;
        trace->n_embd = H;
        trace->n_layers = impl_->n_layers;
        trace->mid_layer = mid_layer;
        trace->final_layer = impl_->n_layers - 1;
        trace->patch_out = x;
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int l = 0; l < impl_->n_layers; ++l) {
        const auto& lw = impl_->layers[l];
        layer_norm_batch(x.data(), Impl::as_f32(lw.ln1_w, "ln1_w"),
                         Impl::as_f32(lw.ln1_b, "ln1_b"),
                         norm.data(), n_patches, H, impl_->eps);
        const bool gpu_on = use_gpu_;
        linear_batch(lw.q_w, Impl::as_f32(lw.q_b, "q_b"), norm.data(), q.data(), n_patches, n_threads, gpu_on, false);
        linear_batch(lw.k_w, Impl::as_f32(lw.k_b, "k_b"), norm.data(), k.data(), n_patches, n_threads, gpu_on, true);
        linear_batch(lw.v_w, Impl::as_f32(lw.v_b, "v_b"), norm.data(), v.data(), n_patches, n_threads, gpu_on, true);

        // 2D RoPE (rope_base=10000): first half of head_dim uses 1-indexed width pos, second half uses height pos.
        const int half_d = head_dim >> 1;
        const int qtr_d = half_d >> 1;
        auto apply_rope_2d = [&](float* buf) {
            for (int t = 0; t < n_patches; ++t) {
                const float pos_w = static_cast<float>((t % grid) + 1);
                const float pos_h = static_cast<float>((t / grid) + 1);
                for (int hd = 0; hd < n_head; ++hd) {
                    float* vptr = buf + static_cast<size_t>(t) * H + hd * head_dim;
                    for (int i = 0; i < qtr_d; ++i) {
                        const float freq = std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));
                        const float aw = pos_w * freq;
                        const float cw = std::cos(aw), sw = std::sin(aw);
                        const float x0 = vptr[2 * i], x1 = vptr[2 * i + 1];
                        vptr[2 * i]     = x0 * cw - x1 * sw;
                        vptr[2 * i + 1] = x0 * sw + x1 * cw;

                        const float ah = pos_h * freq;
                        const float ch = std::cos(ah), sh = std::sin(ah);
                        const float y0 = vptr[half_d + 2 * i], y1 = vptr[half_d + 2 * i + 1];
                        vptr[half_d + 2 * i]     = y0 * ch - y1 * sh;
                        vptr[half_d + 2 * i + 1] = y0 * sh + y1 * ch;
                    }
                }
            }
        };
        apply_rope_2d(q.data());
        apply_rope_2d(k.data());

        // Multi-head bidirectional self-attention: GPU path when gated on VisionDeviceMode::Gpu, CPU fallback otherwise.
        bool attn_done = false;
#if defined(STRATA_VISION_CUDA)
        if (gpu_on && vision_cuda_env_allowed()) {
            attn_done = vision_cuda::attention_heads(
                q.data(), k.data(), v.data(), attn_out.data(),
                n_patches, H, head_dim, n_head, attn_scale);
        }
#endif
        if (!attn_done) {
            std::vector<std::thread> pool;
            const int heads_per = std::max(1, (n_head + n_threads - 1) / n_threads);
            for (int th = 0; th < n_threads; ++th) {
                const int h0 = th * heads_per;
                const int h1 = std::min(n_head, h0 + heads_per);
                if (h0 >= h1) break;
                pool.emplace_back([&, h0, h1]() {
                    std::vector<float> scores(static_cast<size_t>(n_patches));
                    for (int hd = h0; hd < h1; ++hd) {
                        const int d0 = hd * head_dim;
                        for (int t = 0; t < n_patches; ++t) {
                            const float* qt = q.data() + static_cast<size_t>(t) * H + d0;
                            float mx = -std::numeric_limits<float>::infinity();
                            for (int s = 0; s < n_patches; ++s) {
                                const float* ks = k.data() + static_cast<size_t>(s) * H + d0;
                                float dot = 0.0f;
                                for (int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
                                dot *= attn_scale;
                                scores[s] = dot;
                                if (dot > mx) mx = dot;
                            }
                            float sum = 0.0f;
                            for (int s = 0; s < n_patches; ++s) {
                                scores[s] = std::exp(scores[s] - mx);
                                sum += scores[s];
                            }
                            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                            float* ot = attn_out.data() + static_cast<size_t>(t) * H + d0;
                            for (int d = 0; d < head_dim; ++d) ot[d] = 0.0f;
                            for (int s = 0; s < n_patches; ++s) {
                                const float w = scores[s] * inv;
                                const float* vs = v.data() + static_cast<size_t>(s) * H + d0;
                                for (int d = 0; d < head_dim; ++d) ot[d] += w * vs[d];
                            }
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        linear_batch(lw.out_w, Impl::as_f32(lw.out_b, "out_b"), attn_out.data(), branch.data(), n_patches, n_threads, gpu_on);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];

        layer_norm_batch(x.data(), Impl::as_f32(lw.ln2_w, "ln2_w"),
                         Impl::as_f32(lw.ln2_b, "ln2_b"),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b"), norm.data(), ffn.data(), n_patches, n_threads, gpu_on);
        for (float& val : ffn) val = gelu_f32(val);
        linear_batch(lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"), ffn.data(), branch.data(), n_patches, n_threads, gpu_on);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];

        if (trace) {
            if (l == 0) trace->layer0_out = x;
            if (l == mid_layer) trace->mid_out = x;
        }
    }

    // Post-LN
    layer_norm_batch(x.data(), Impl::as_f32(impl_->post_ln_w, "post_ln_w"),
                     Impl::as_f32(impl_->post_ln_b, "post_ln_b"),
                     x.data(), n_patches, H, impl_->eps);
    if (trace) {
        trace->final_out = x;
    }

    // 2x2 pixel-shuffle downsample -> [nx * ny, H * 4] channel-outer: out[c*(ds*ds)+s]
    const int nx = grid / M;
    const int ny = grid / M;
    const int n_tok = nx * ny;
    const int mm = M * M;
    const int merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    for (int my = 0; my < ny; ++my) {
        for (int mx = 0; mx < nx; ++mx) {
            float* dst = merged.data() + static_cast<size_t>(my * nx + mx) * merged_dim;
            int s = 0;
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = x.data() + static_cast<size_t>((my * M + dy) * grid + (mx * M + dx)) * H;
                    for (int c = 0; c < H; ++c) {
                        dst[c * mm + s] = src[c];
                    }
                    ++s;
                }
            }
        }
    }

    // Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2 -> perception_emb_norm (weight-less RMSNorm, eps=1e-5)
    if (trace) {
        trace->merged_out = merged;
    }
    std::vector<float> h0(static_cast<size_t>(n_tok) * impl_->mm0.n_out);
    std::vector<float> h1(static_cast<size_t>(n_tok) * impl_->mm1.n_out);
    out.n_tokens = n_tok;
    out.nx = nx;
    out.ny = ny;
    out.proj_dim = impl_->mm2.n_out;
    out.emb.resize(static_cast<size_t>(n_tok) * out.proj_dim);

    linear_batch(impl_->mm0, nullptr, merged.data(), h0.data(), n_tok, n_threads, use_gpu_);
    for (float& val : h0) val = gelu_f32(val);
    linear_batch(impl_->mm1, nullptr, h0.data(), h1.data(), n_tok, n_threads, use_gpu_);
    for (float& val : h1) val = gelu_f32(val);
    linear_batch(impl_->mm2, nullptr, h1.data(), out.emb.data(), n_tok, n_threads, use_gpu_);

    constexpr float kPerceptionEmbNormEps = 1e-5f;
    rms_norm_inplace_no_weight(out.emb.data(), n_tok, out.proj_dim, kPerceptionEmbNormEps);
    if (trace) {
        trace->proj_out = out.emb;
    }
    return true;
}

#if !defined(STRATA_VISION_CUDA)
namespace vision_detail {

struct CudaVisionState {};

void CudaVisionStateDeleter::operator()(CudaVisionState*) const noexcept {}

bool cuda_vision_available() noexcept {
    return false;
}

bool cuda_vision_encode(const ModelView&, const float*, int, VisionGpuMode, bool,
                        CudaVisionStatePtr&, GpuResult&, std::string& err) {
    err = "GLIMMER_VISION_GPU_FAST requested but CUDA BF16 vision backend is not compiled in this build";
    return false;
}

} // namespace vision_detail
#endif

} // namespace strata::glimmer
