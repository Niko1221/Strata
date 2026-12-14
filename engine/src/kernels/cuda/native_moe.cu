// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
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
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/dp4a.hpp"   // strata_spin_pause (STRATA_WAIT_FUSE's wait in combine_cpu_k10_vec4)
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // 10 for Flash-Next: the combine kernels below are written for exactly this many ranks (<= 16: the hit mask is an int)
static_assert(KU >= 1 && KU <= 16, "native_moe: top-k must be 1..16");
std::atomic<bool> enabled{false};
// GATED (S26 STRATA_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before
template<bool ZADD = false, bool GATED = false>
__global__ void combine(const float* parts_, const float* weights_,
                        const float* shared_, float* output_,
                        int64_t n_embd, int k, const float* sg_ = nullptr) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT parts = parts_;
    const float* STRATA_PDL_RESTRICT weights = weights_;
    const float* STRATA_PDL_RESTRICT shared = shared_;
    float* STRATA_PDL_RESTRICT output = output_;
    const float* STRATA_PDL_RESTRICT sg = sg_;
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    // ZADD: a part is 0.0f + hit (the zeroed row plus moe_hit_add of the verify window), rounded as that add
    float p0 = parts[col];
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum += p * weights[expert];
    }
    if constexpr (GATED) {
        // contraction off in this block only: the product is rounded on its own (scale_rows' store), then added
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
#if defined(__HIPCC__)
        const float sh = shared[col] * g;
#else
        const float sh = __fmul_rn(shared[col], g);   // nvcc ignores the clang pragma and fuses the product into the add (#5100): a rounded multiply by hand
#endif
        sum += sh;
    } else {
        if (shared) sum += shared[col];
    }
    output[col] = sum;
}
template<bool ZADD = false, bool GATED = false>
__global__ void combine_k_vec4(const float4* parts4_, const float* weights_,
                               const float4* shared4_, float4* output4_,
                               int64_t n4, const float* sg_ = nullptr) {
    pdl_trigger();
    pdl_wait();
    const float4* STRATA_PDL_RESTRICT parts4 = parts4_;
    const float* STRATA_PDL_RESTRICT weights = weights_;
    const float4* STRATA_PDL_RESTRICT shared4 = shared4_;
    float4* STRATA_PDL_RESTRICT output4 = output4_;
    const float* STRATA_PDL_RESTRICT sg = sg_;
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    if (shared4) shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = weights[0];
    float4 p0 = parts4[c4];
    if constexpr (ZADD) {
        p0.x = 0.0f + p0.x;
        p0.y = 0.0f + p0.y;
        p0.z = 0.0f + p0.z;
        p0.w = 0.0f + p0.w;
    }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = weights[expert];
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if constexpr (ZADD) {
            p.x = 0.0f + p.x;
            p.y = 0.0f + p.y;
            p.z = 0.0f + p.z;
            p.w = 0.0f + p.w;
        }
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        const float4 sh = shared4[c4];
#if defined(__HIPCC__)
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
#else
        sum.x += __fmul_rn(sh.x, g);
        sum.y += __fmul_rn(sh.y, g);
        sum.z += __fmul_rn(sh.z, g);
        sum.w += __fmul_rn(sh.w, g);
#endif
    } else if (shared4) {
        const float4 sh = shared4[c4];
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    output4[c4] = sum;
}
__global__ void combine_k10_vec4_hits(const float4* parts4_, const float4* hits4_,
                                      const int32_t* dst_, const int32_t* count_,
                                      const float* weights_, const float4* shared4_,
                                      float4* output4_, int64_t n4) {
    pdl_trigger();
    pdl_wait();
    const float4* STRATA_PDL_RESTRICT parts4 = parts4_;
    const float4* STRATA_PDL_RESTRICT hits4 = hits4_;
    const int32_t* STRATA_PDL_RESTRICT dst = dst_;
    const int32_t* STRATA_PDL_RESTRICT count = count_;
    const float* STRATA_PDL_RESTRICT weights = weights_;
    const float4* STRATA_PDL_RESTRICT shared4 = shared4_;
    float4* STRATA_PDL_RESTRICT output4 = output4_;
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    __syncthreads();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / KU == (int) tk) atomicOr(&hit_mask, 1 << (r % KU));
    }
    __syncthreads();
    const int mask = hit_mask;
    parts4 += tk * KU * n4;
    hits4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = weights[0];
    float4 p0 = parts4[c4];
    if (mask & 1) { const float4 hh = hits4[c4]; p0.x += hh.x; p0.y += hh.y; p0.z += hh.z; p0.w += hh.w; }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = weights[expert];
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if ((mask >> expert) & 1) { const float4 hh = hits4[int64_t(expert) * n4 + c4]; p.x += hh.x; p.y += hh.y; p.z += hh.z; p.w += hh.w; }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
// STRATA_COMBINE_CPU: combine_k10_vec4 with each part read where the window left it (see native_moe_combine_multi_cpu)
template <bool GATED>
__global__ void combine_cpu_k10_vec4(const volatile float4* cpu4, const float4* __restrict__ hit4,
                                     const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                                     const float* __restrict__ weights, const float4* __restrict__ shared4,
                                     const float* __restrict__ sg, float4* __restrict__ output4, int64_t n4,
                                     const volatile uint32_t* flag, uint32_t value) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit[10];
    if (flag != nullptr && threadIdx.x == 0) {   // STRATA_WAIT_FUSE: the CPU-share wait in every block
#if defined(__HIPCC__) && defined(_WIN32)
        // as wait_flag_ge_kernel (verify_kernels.cu): Windows WDDM's 2 s TdrDelay, one spin capped at 1.2 s
#if defined(STRATA_HIP_GFX906)
        constexpr unsigned long long kTicksPerNs = 40ull;   // (strata_now_ns: wall_clock64 * 40 on gfx906, * 10 elsewhere)
#else
        constexpr unsigned long long kTicksPerNs = 10ull;
#endif
        const unsigned long long t0 = wall_clock64();
        uint32_t iter = 0;
        while (*flag < value) {
            strata_spin_pause();
            if ((++iter & 255u) == 0u && (wall_clock64() - t0) * kTicksPerNs > 1'200'000'000ull) break;
        }
#else
        while (*flag < value) strata_spin_pause();
#endif
        __threadfence_system();
    }
    if (threadIdx.x < 10) {
        const int row = (int) tk * 10 + (int) threadIdx.x, c = *count;
        int h = 0;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit[threadIdx.x] = h;
    }
    __syncthreads();
    if (flag != nullptr) __threadfence_system();   // every wave's acquire: no stale line of the reused mapped rows
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    float4 p[10];
#pragma unroll
    for (int e = 0; e < 10; ++e) {
        const int64_t o = (tk * 10 + e) * n4 + c4;
        if (hit[e]) {
            const float4 h = hit4[o];
            p[e] = make_float4(0.0f + h.x, 0.0f + h.y, 0.0f + h.z, 0.0f + h.w);
        } else {
            p[e] = const_cast<const float4*>(cpu4)[o];
        }
    }
    weights += tk * 10;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(p[0].x * w0, p[0].y * w0, p[0].z * w0, p[0].w * w0);
#pragma unroll
    for (int e = 1; e < 10; ++e) {
        const float w = __ldg(weights + e);
        sum.x = fmaf(p[e].x, w, sum.x);
        sum.y = fmaf(p[e].y, w, sum.y);
        sum.z = fmaf(p[e].z, w, sum.z);
        sum.w = fmaf(p[e].w, w, sum.w);
    }
    float4 sh = shared4[tk * n4 + c4];
    if constexpr (GATED) {
        // as combine<.., GATED> above: the product rounded on its own (scale_rows' store), then added
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
#if defined(__HIPCC__)
        sh.x *= g; sh.y *= g; sh.z *= g; sh.w *= g;
#else
        // nvcc ignores the clang pragma and would fuse the product into the add (#5100): rounded multiplies by hand
        sh.x = __fmul_rn(sh.x, g); sh.y = __fmul_rn(sh.y, g); sh.z = __fmul_rn(sh.z, g); sh.w = __fmul_rn(sh.w, g);
#endif
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    } else {
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    }
    output4[tk * n4 + c4] = sum;
}
bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
bool vec4_combine_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k) {
    return k == KU && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}
template<bool ZADD, bool GATED>
void launch_combine(const float* parts, const float* weights, const float* shared, float* output,
                    int64_t n_embd, int64_t k, int n_tok, cudaStream_t s, const float* sg = nullptr) {
    // 0.1.75.1 ran the zero-add / gated combines on the scalar kernel; their vec4 forms are #8211 parts (opt-in, strata/core/nv8211.hpp)
    if (vec4_combine_supported(parts, shared, output, n_embd, k) && (!GATED || shared != nullptr) &&
        ((!ZADD && !GATED) || strata::nv8211_current())) {
        const int64_t n4 = n_embd >> 2;
        launch_pdl(combine_k_vec4<ZADD, GATED>, dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), dim3(128), 0, s,
                   reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                   reinterpret_cast<float4*>(output), n4, sg);
    } else {
        launch_pdl(combine<ZADD, GATED>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0, s,
                   parts, weights, shared, output, n_embd, int(k), sg);
    }
}
}
void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    if (shared != nullptr) {
        launch_combine<false, false>(parts, weights, shared, output, n_embd, k, 1, static_cast<cudaStream_t>(stream));
    } else {
        launch_pdl(combine<false, false>, dim3(unsigned((n_embd + 255) / 256)), dim3(256), 0,
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k), nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return shared != nullptr && n_tok >= 1 && n_tok <= kVerifyMaxT &&
           vec4_combine_supported(parts, shared, output, n_embd, k);
}
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) || ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k = 10, aligned spans, 1..8 tokens (16 in a wide build)");
    const int64_t n4 = n_embd >> 2;
    launch_pdl(combine_k10_vec4_hits, dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), dim3(128), 0,
               static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts),
               reinterpret_cast<const float4*>(hits), dst, count, weights, reinterpret_cast<const float4*>(shared),
               reinterpret_cast<float4*>(output), n4);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    if (shared != nullptr) {
        launch_combine<false, false>(parts, weights, shared, output, n_embd, k, n_tok, static_cast<cudaStream_t>(stream));
    } else {
        launch_pdl(combine<false, false>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0,
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k), nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    launch_combine<true, true>(hits, weights, shared, output, n_embd, k, n_tok, static_cast<cudaStream_t>(stream), shared_gate);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens");
    launch_combine<true, false>(hits, weights, shared, output, n_embd, k, n_tok, static_cast<cudaStream_t>(stream));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_cpu(const float* cpu, const float* hit, const int32_t* hit_rows, const int32_t* count,
                                  const float* weights, const float* shared, const float* shared_gate, float* output,
                                  int64_t n_embd, int n_tok, void* stream, const uint32_t* wait_flag, uint32_t wait_value) {
    if (!stream || n_embd <= 0 || (n_embd & 3) != 0 || n_tok < 1 || !shared ||
        (((uintptr_t) cpu | (uintptr_t) hit | (uintptr_t) shared | (uintptr_t) output) & 15u) != 0)
        throw std::invalid_argument("native MoE combine (cpu) requires a stream, aligned rows of a width of 4s, tokens");
    const int64_t n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + 63) / 64), (unsigned) n_tok);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (shared_gate)
        combine_cpu_k10_vec4<true><<<grid, 64, 0, st>>>(reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit),
            hit_rows, count, weights, reinterpret_cast<const float4*>(shared), shared_gate, reinterpret_cast<float4*>(output), n4, wait_flag, wait_value);
    else
        combine_cpu_k10_vec4<false><<<grid, 64, 0, st>>>(reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit),
            hit_rows, count, weights, reinterpret_cast<const float4*>(shared), nullptr, reinterpret_cast<float4*>(output), n4, wait_flag, wait_value);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
