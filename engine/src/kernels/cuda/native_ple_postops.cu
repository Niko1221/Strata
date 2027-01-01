// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#ifdef STRATA_Q4_LITE
#include <atomic>
#include <cstdio>
#endif
#include <cstdint>
#ifdef STRATA_Q4_LITE
#include <cstdlib>
#endif
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale) {
    // SUM_ROWS selects 512 threads for four rows on the target GPU. Preserve
    // its eight partial lanes and materialized MUL rounding (never a dot FMA).
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[blockIdx.x * N + d], query[blockIdx.x * N + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                    const uint16_t* weights, const float* hidden,
                                    const float* gated, float* conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// Preserve rms_rep_kernel's 1024-thread lane order and both reduction
// trees. The first launch computes the independent key and query rows
// in a single grid (key is in-place). The second mode materializes the
// rounded gated input while computing its sum of squares. There is no
// inter-CTA dependency and the scratch outputs keep their public layout.
template<bool Broadcast>
__global__ void ple_rms_rows_kernel(const float* x0, const float* gamma0, float* out0,
                                     const float* x1, const float* gamma1, float* out1,
                                     const float* gate, float* gated) {
    constexpr int BlockSize = 1024;
    constexpr int Span = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const size_t row = blockIdx.x, offset = row * N;
    const bool second = blockIdx.y != 0;
    const float* input = Broadcast ? x0 + (row / H) * N : (second ? x1 : x0) + offset;
    const float* gamma = (second ? gamma1 : gamma0) + (row % H) * N;
    float* output = (second ? out1 : out0) + offset;
    float values[Span];
    float partial = 0.0f;
#pragma unroll
    for (int i = 0; i < Span; ++i) {
        const int col = tid + i * BlockSize;
        if (col < N) {
            float x = input[col];
            if constexpr (Broadcast) {
                x = __fmul_rn(x, gate[row]);
                gated[offset + col] = x;
            }
            values[i] = x;
            partial += x * x;
        }
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = norm_warp_sum(sums[lane]);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
#pragma unroll
    for (int i = 0; i < Span; ++i) {
        const int col = tid + i * BlockSize;
        if (col < N) output[col] = scale * values[i] * gamma[col];
    }
}
#endif

__global__ void rms_rep_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                               float* __restrict__ output) {
    constexpr int BlockSize = 1024;             // native_gr_rms_norm_weighted's choice for 2560 columns
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
    for (int col = tid; col < N; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x 10240): pure copies,
// the values T history advances (ple_history_advance) leave
__global__ void history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

constexpr int kPleTreeMaxT = 32;

__device__ __forceinline__ void ple_tree_anc_table(const int32_t* __restrict__ d_parent, int T,
                                                   int s_anc[kPleTreeMaxT][kPleTreeMaxT],
                                                   int s_depth[kPleTreeMaxT]) {
    __shared__ int s_par[kPleTreeMaxT];
    __shared__ int s_rev[kPleTreeMaxT];
    if (threadIdx.x == 0) {
        for (int u = 0; u < T; ++u) s_par[u] = d_parent[u];
        for (int u = 0; u < T; ++u) {
            int len = 0;
            int cur = u;
            while (cur >= 0 && len < kPleTreeMaxT) {
                s_rev[len++] = cur;
                cur = s_par[cur];
            }
            s_depth[u] = len - 1;
            for (int k = 0; k < len; ++k) s_anc[u][k] = s_rev[len - 1 - k];
        }
    }
    __syncthreads();
}

__global__ void conv_residual_tree_kernel(const float* __restrict__ history,
                                          const float* __restrict__ normalized,
                                          const uint16_t* __restrict__ weights,
                                          float* __restrict__ hidden,
                                          const float* __restrict__ gated, int T,
                                          const int32_t* __restrict__ d_parent) {
    __shared__ int s_anc[kPleTreeMaxT][kPleTreeMaxT];
    __shared__ int s_depth[kPleTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int u = int(i / D), c = int(i % D);
    const int depth = s_depth[u];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = depth - HISTORY + 3 * k;
        const float x = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c]
                                 : history[size_t(c) * HISTORY + (HISTORY + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = (k == 0) ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}

__global__ void history_tree_snap_kernel(const float* __restrict__ history,
                                         const float* __restrict__ normalized, int T,
                                         const int32_t* __restrict__ d_parent,
                                         float* __restrict__ snap) {
    __shared__ int s_anc[kPleTreeMaxT][kPleTreeMaxT];
    __shared__ int s_depth[kPleTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= D) return;
    const float* h_c = history + size_t(c) * HISTORY;
    for (int u = 0; u < T; ++u) {
        const int depth = s_depth[u];
        float* out = snap + size_t(u) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + depth + 1 - HISTORY;
            out[r] = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c] : h_c[r + depth + 1];
        }
    }
}

struct PleSlotHistories { float* p[kWindowMaxT]; int group[kWindowMaxT]; };

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_PLE_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_PLE_GRID_CONSTANT const
#endif

// One thread owns one channel of a slot. Proposals of the same slot advance its history in row order;
// different slots and channels are independent. This also avoids a device-side pointer-array upload.
__global__ void postops_slots_kernel(STRATA_PLE_GRID_CONSTANT PleSlotHistories histories, const float* normalized, const uint16_t* weights,
                                     float* hidden, const float* gated, int T, int groups, float* snap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(groups) * D) return;
    const int group = int(i / D), c = int(i % D);
    float* h = histories.p[group] + size_t(c) * HISTORY;
    const int first = groups == T ? group : 0;
    const int end = groups == T ? group + 1 : T;
    for (int t = first; t < end; ++t) {
        if (histories.group[t] != group) continue;
        const size_t row = size_t(t) * D + c;
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = k == 3 ? normalized[row] : h[3 * k];
            const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
            const float term = __fmul_rn(x, w);
            sum = k == 0 ? term : __fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + expf(-sum));
        hidden[row] = __fadd_rn(hidden[row], __fadd_rn(gated[row], activation));
#pragma unroll
        for (int r = 0; r < HISTORY - 1; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = normalized[row];
        if (snap) {
            float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) out[r] = h[r];
        }
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    broadcast_kernel<<<D/256,256,0,st>>>(value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
    conv_residual_kernel<<<D/256,256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
    static const bool fused = [] {
        const char* v = std::getenv("STRATA_PLE_BATCH_FUSED");
        return v && v[0] == '1' && v[1] == 0;
    }();
    if (N == 2048 && fused) {
        static std::atomic<uint64_t> g_ple_fused_hits{0};
        static const bool reg = [] {
            std::atexit([] {
                const uint64_t h = g_ple_fused_hits.load(std::memory_order_relaxed);
                if (h > 0) std::fprintf(stderr, "strata q4-dispatch: ple_batch_fused=%llu\n", (unsigned long long) h);
            });
            return true;
        }();
        (void) reg;
        g_ple_fused_hits.fetch_add(1, std::memory_order_relaxed);
        ple_rms_rows_kernel<false><<<dim3(rows, 2), 1024, 0, st>>>(
            key, w.norm_key, key, hidden, w.norm_query, query_norm, nullptr, nullptr);
        gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
        ple_rms_rows_kernel<true><<<rows, 1024, 0, st>>>(
            value, w.norm_conv, query_norm, nullptr, nullptr, nullptr, gate, gated);
    } else
#endif
    {
        rms_rep_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key);
        rms_rep_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm);
        gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
        broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
        rms_rep_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm);
    }
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_snap_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T, snap);
    launch_check();
}

void native_ple_postops_tree_snap(float* key, float* hidden, const float* value,
                                  const float* history, const PleWeights& w,
                                  float* query_norm, float* gated, float* gate,
                                  int T, const int32_t* d_parent, float* snap, void* stream) {
    if (!stream || T <= 0 || T > kPleTreeMaxT || !key || !hidden || !value || !history ||
        !query_norm || !gated || !gate || !d_parent || !snap) {
        throw std::invalid_argument("native PLE postops tree (snapshots): invalid arguments");
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_tree_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, d_parent);
    history_tree_snap_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, d_parent, snap);
    launch_check();
}

void native_ple_postops_slot_batch(float* key, float* hidden, const float* value, float* const* histories,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream) {
    if (!stream || T <= 0 || T > kWindowMaxT || !key || !hidden || !value || !histories || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE slot batch: null input or invalid batch");
    PleSlotHistories hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (!histories[t]) throw std::invalid_argument("native PLE slot batch: null history");
        int group = 0;
        while (group < groups && hs.p[group] != histories[t]) ++group;
        if (group == groups) hs.p[groups++] = histories[t];
        hs.group[t] = group;
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    const unsigned slot_blocks = unsigned((size_t(groups) * D + 255) / 256);
    postops_slots_kernel<<<slot_blocks, 256, 0, st>>>(hs, query_norm, w.conv1d_f16, hidden, gated, T, groups, snap);
    launch_check();
}
} // namespace strata::kernels
