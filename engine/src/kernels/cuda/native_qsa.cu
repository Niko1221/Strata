// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu}.
//
// MIT License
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

#include "strata/kernels/native_qsa.hpp"
#include <cuda_runtime.h>
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/qsa.hpp"
#include <cfloat>
#endif
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template<int BlockSize>
__global__ void norm(const float* input, const float* __restrict__ gamma, float* output,
                     int n_cols, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row_offset = std::size_t(blockIdx.x) * n_cols;
    input += row_offset; output += row_offset;
    float partial = 0.0f;
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
        const float x = input[col];
        partial += x * x;
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    // All reads of input for the reduction precede this barrier. Afterwards,
    // each thread reads/writes only its own elements, allowing exact in-place use.
    __syncthreads();
    partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize)
        output[col] = scale * input[col] * gamma[col];
}
// As norm, with gamma[groups * n_cols]: row r is group r % groups and reads its own slice of gamma.
template<int BlockSize>
__global__ void norm_grouped(const float* input, const float* __restrict__ gamma, float* output,
                             int n_cols, int groups, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row_offset = std::size_t(blockIdx.x) * n_cols;
    input += row_offset; output += row_offset;
    gamma += std::size_t(blockIdx.x % unsigned(groups)) * n_cols;
    float partial = 0.0f;
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
        const float x = input[col];
        partial += x * x;
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize)
        output[col] = scale * input[col] * gamma[col];
}
__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,
                     int n_head, int head_dim) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_head) * head_dim) return;
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    output[i] = attn[i] * sigmoid;
}
std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 || std::uint64_t(cols) * rows > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native QSA requires positive bounded dimensions");
    return std::size_t(cols) * rows;
}
bool valid(const void* ptr, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return ptr && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes,
             float* output, void* stream) {
    if (!stream || !valid(input, in_bytes) || !valid(weight, weight_bytes) || !valid(output, in_bytes) ||
        overlap(input, in_bytes, weight, weight_bytes) || overlap(output, in_bytes, weight, weight_bytes) ||
        (input != output && overlap(input, in_bytes, output, in_bytes)))
        throw std::invalid_argument("native QSA requires a stream, aligned spans, and disjoint buffers or exact input/output alias");
}
void check_launch() {
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("native QSA launch: ") + cudaGetErrorString(result));
}
} // namespace

void native_qsa_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream) {
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
    buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    if (n_cols < 1024)
        norm<256><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    else
        norm<1024><<<unsigned(n_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    check_launch();
}
void native_qsa_rms_norm_grouped(const float* input, const float* gamma, float* output,
                                 int n_cols, int groups, int n_rows, float epsilon, void* stream) {
    if (groups < 1) throw std::invalid_argument("native QSA requires positive bounded dimensions");
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
    buffers(input, count * 4, gamma, std::size_t(n_cols) * groups * 4, output, stream);
    if (n_cols < 1024)
        norm_grouped<256><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols,
                                                                                         groups, epsilon);
    else
        norm_grouped<1024><<<unsigned(n_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols,
                                                                                           groups, epsilon);
    check_launch();
}
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream) {
    const auto count = elements(head_dim, n_head);
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    gate<<<unsigned((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output, n_head, head_dim);
    check_launch();
}

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)

// This TU is built with --use_fast_math, as is native_mmvq.cu.  The merge it
// replaces is not. Pin the merge's IEEE operations, including subnormal handling.
// qsa_decode_attn.cu emits ex2.approx.f32 for __expf, whereas this TU would emit
// ex2.approx.ftz.f32. A tiny normalized weight may still multiply
// a large partial, so retain the full non-FTZ instruction sequence.
namespace {
__device__ __forceinline__ float merge_max_rn(float x, float y) {
    float z;
    asm("max.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
__device__ __forceinline__ float merge_weight(float m, float M) {
    float w;
    asm("{ .reg .f32 d;\n"
        "  sub.rn.f32 d, %1, %2;\n"
        "  mul.rn.f32 d, d, 0f3FB8AA3B;\n"
        "  ex2.approx.f32 %0, d; }"
        : "=f"(w) : "f"(m), "f"(M));
    return w;
}
__device__ __forceinline__ float merge_fma_rn(float x, float y, float z) {
    float out;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(out) : "f"(x), "f"(y), "f"(z));
    return out;
}
__device__ __forceinline__ float merge_normalize(float acc, float L) {
    // IEEE L > 0, including positive subnormals, excluding NaNs.
    const unsigned bits = __float_as_uint(L);
    if (!bits || bits > 0x7f800000u) return 0.0f;
    float out;
    asm("div.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(acc), "f"(L));
    return out;
}

struct alignas(4) MergeQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(MergeQ81) == 36, "native Q8_1 layout");

// Each CTA owns 4 Q8_1 blocks. At T=1 the grid has 32 CTAs.
// pm and pl are strided by 8 across chunks. Read each scalar once per CTA.
// Fetch partial sums while computing the max, then share the weights.
// The sign sentinel skips a masked accumulator even if its contents are NaN.
__global__ void __launch_bounds__(128) sm89_merge_gate_kernel(
        const float* __restrict__ scratch, const int32_t* __restrict__ steps,
        const float* __restrict__ q_full, MergeQ81* __restrict__ dst,
        int stride) {
    constexpr int NC = 33, NH = 16, D = 256, GROUP = 8;
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int d = 128 * int(blockIdx.z) + t;
    const int i = (row * NH + h) * D + d;
    const int width = steps[row * kStepCount + kStepWidth];
    const int n = width <= 0 ? 0 : min(NC, 1 + (width - 1) / 64);
    const int base = (h / GROUP) * NC * GROUP + (h % GROUP);
    const float* const row_data = scratch + row * stride;
    const float* const pm = row_data + NC * NH * D + base;
    const float* const pl = pm + NC * NH;
    const float* const pa = row_data + base * D + d;
    const float raw = q_full[(i / D) * (2 * D) + D + d];

    __shared__ float m[NC], l[NC], wt[NC];
    if (t < NC) {
        m[t] = t < n ? pm[t * GROUP] : -FLT_MAX;
        l[t] = t < n ? pl[t * GROUP] : 0.0f;
    }
    float a[NC];
    if (n == NC) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[c] = pa[c * GROUP * D];
    } else {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[c] = c < n ? pa[c * GROUP * D] : 0.0f;
    }
    __syncthreads();
    if (t < NC) {
        float M = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < NC; ++c) M = merge_max_rn(M, m[c]);
        wt[t] = m[t] == -FLT_MAX ? -1.0f : merge_weight(m[t], M);
    }
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float w = wt[c];
        if (w != -1.0f) {
            L = merge_fma_rn(l[c], w, L);
            acc = merge_fma_rn(a[c], w, acc);
        }
    }
    const float val = merge_normalize(acc, L);

    // Same fast-math expression, XOR reduction and finite Q8_1 conversion
    // as native_mmvq.cu::ad102_qsa_gate_quant_kernel.
    const float xi = val * (1.0f / (1.0f + expf(-raw)));
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
    const float sum = warp_sum(xi);
    const float sc = q8_1_finite(amax / 127.0f);
    dst[i / 32].qs[i % 32] = q8_1_quant(xi, sc, amax);
    if (i % 32 == 0) dst[i / 32].ds = q8_1_ds(sc, sum);
}
} // namespace

void sm89_merge_gate_launch(const float* scratch, const int32_t* steps, const float* q_full,
                            void* dst, int rows, int stride, void* stream) {
    sm89_merge_gate_kernel<<<dim3(16, unsigned(rows), 2), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        scratch, steps, q_full, static_cast<MergeQ81*>(dst), stride);
    check_launch();
}
#endif
} // namespace strata::kernels
