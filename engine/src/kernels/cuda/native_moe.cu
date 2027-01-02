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
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../../backends/cuda/prepared_moe.hpp"
#endif
#include "strata/kernels/pdl.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/kernels/verify_kernels.hpp"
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
                        int64_t n_embd, int k, const float* sg_ = nullptr
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                        , int* mark = nullptr
#endif
                        ) {
    pdl_trigger();
    pdl_wait();
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (mark != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) atomicAdd(mark, 1);
#endif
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
                               int64_t n4, const float* sg_ = nullptr
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                               , int* mark = nullptr
#endif
                               ) {
    pdl_trigger();
    pdl_wait();
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (mark != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) atomicAdd(mark, 1);   // the layer's experts are done (STRATA_L2_LOADER)
#endif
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
    float4 p0;
    if (mask & 1) {
        const float4 hh = hits4[c4];
        p0 = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
    } else {
        p0 = parts4[c4];
    }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = weights[expert];
        float4 p;
        if ((mask >> expert) & 1) {
            const float4 hh = hits4[int64_t(expert) * n4 + c4];
            p = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
        } else {
            p = parts4[int64_t(expert) * n4 + c4];
        }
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
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
thread_local int* t_mark = nullptr;   // native_moe_mark: for the next combine this thread launches
thread_local int t_marks = 0;
int* take_mark() {
    int* m = t_mark;
    t_mark = nullptr;
    if (m != nullptr) ++t_marks;
    return m;
}
#endif
template<bool ZADD, bool GATED>
bool launch_selected(bool vector, const float* parts, const float* weights, const float* shared, float* output,
                    int64_t n_embd, int64_t k, int n_tok, cudaStream_t s, const float* sg) {
    if (vector) {
        const int64_t n4 = n_embd >> 2;
        launch_pdl(combine_k_vec4<ZADD, GATED>, dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), dim3(128), 0, s,
                   reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                   reinterpret_cast<float4*>(output), n4, sg
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                   , take_mark()
#endif
                   );
        return true;
    } else {
        launch_pdl(combine<ZADD, GATED>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0, s,
                   parts, weights, shared, output, n_embd, int(k), sg
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                   , take_mark()
#endif
                   );
    }
    return false;
}
template<bool ZADD, bool GATED>
bool launch_combine(const float* parts, const float* weights, const float* shared, float* output,
                    int64_t n_embd, int64_t k, int n_tok, cudaStream_t s, const float* sg = nullptr) {
    // 0.1.75.1 ran the zero-add / gated combines on the scalar kernel; their vec4 forms are #8211 parts (opt-in, strata/core/nv8211.hpp).
    // Opt-in STRATA_WIDE_LFUSE_16=1 at T=9..16 keeps combine_k_vec4<ZADD,true> so non-nv8211 CUDA / HIP never demote 4x to scalar.
    const bool wide_gated_vec4 =
        strata::core::wide_lfuse_16_gated_vec4_allowed(strata::core::wide_lfuse_16_enabled(), GATED, n_tok);
    const bool vector = (vec4_combine_supported(parts, shared, output, n_embd, k) && (!GATED || shared != nullptr) &&
        ((!ZADD && !GATED) || strata::nv8211_current() || wide_gated_vec4));
    return launch_selected<ZADD, GATED>(vector, parts, weights, shared, output, n_embd, k, n_tok, s, sg);
}
}
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
void native_moe_mark(int* counter) { t_mark = counter; }
int native_moe_marks() { return t_marks; }
#endif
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
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k), nullptr
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                   , take_mark()
#endif
                   );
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
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k), nullptr
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                   , take_mark()
#endif
                   );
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
}

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
namespace strata::cuda_provider {
GatedKernel launch_gated(GatedKernel expected, const operations::MoEBlockDesc& op, const CombineBindings& b) {
    const auto stream = static_cast<cudaStream_t>(b.stream);
    const bool vector = kernels::launch_selected<true, true>(expected == GatedKernel::vector4,
        b.parts, b.weights, b.shared, b.output, op.geometry.hidden, op.geometry.routes, op.rows, stream, b.gate);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return vector ? GatedKernel::vector4 : GatedKernel::scalar;
}
} // namespace strata::cuda_provider
#endif
