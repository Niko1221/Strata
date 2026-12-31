#pragma once
// nemochonk_ops_sm120.cuh — the small kernels of a NemoChonk block that no other header has, for NVIDIA Blackwell (sm_120 / sm_120a), M = 1 .. 8 tokens.
//
//   launch_activation()     act(x) = (16 tanh(max(x, 0) / 16))^2 on the rows of the experts or of a dense feed-forward part, quantiser in the same launch
//   launch_index_norm()     LayerNorm with bias of the attention's input: the input of the index query
//   launch_pick_quantise()  top-k of the router and, beside it, the quantiser of the experts' input: two operations that do not depend on each other, one launch
//   launch_streams_activation()  write of the attention's result to the streams and read for the shared expert; beside it, the activation of the routed experts
//   launch_norm_activation()  the norm of the routed sum and, beside it, the activation of the shared expert, both with their quantisers
//
// Public definition of the model, own notation:  LN(a; w, c) = (a - mean(a)) / sqrt(var(a) + eps) * w + c, var divides by n.
//
// PDL. Every kernel waits before its first load; one warp then fences and triggers. No pointer has __restrict__. early = true triggers before the wait instead:
// allowed only if every later kernel waits before it reads anything that a kernel in front of this one wrote.

#include "streams_nemochonk_sm120.cuh"

namespace strata::cuda::sm120_v3::nemochonk_ops {

constexpr int kRow = 256, kIndexDim = 128, kProjected = 2 * kRow + kIndexDim;

struct SoftRelu2 {  // for glue::launch_activation()
    static constexpr int kInputs = 1;
    __device__ __forceinline__ static float apply(float x, float, float limit) {
        const float t = __fmul_rn(limit, tanhf(__fdiv_rn(fmaxf(x, 0.0f), limit)));
        return __fmul_rn(t, t);
    }
};

namespace detail {

__device__ __forceinline__ float warp_sum(float s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    return s;
}
__device__ __forceinline__ float sum4(float4 v) { return __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w)); }
__device__ __forceinline__ float4 minus(float4 v, float m) { return make_float4(__fsub_rn(v.x, m), __fsub_rn(v.y, m), __fsub_rn(v.z, m), __fsub_rn(v.w, m)); }
__device__ __forceinline__ float square4(float4 v) { return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x)))); }
__device__ __forceinline__ float inverse_deviation(float squares, int n, float eps) { return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(squares, static_cast<float>(n)), eps))); }
__device__ __forceinline__ float4 affine(float4 v, float r, float4 w, float4 c) {
    return make_float4(__fmaf_rn(__fmul_rn(v.x, r), w.x, c.x), __fmaf_rn(__fmul_rn(v.y, r), w.y, c.y), __fmaf_rn(__fmul_rn(v.z, r), w.z, c.z), __fmaf_rn(__fmul_rn(v.w, r), w.w, c.w));
}

// One block per token, one float4 per thread. The mean is taken first and subtracted before the squares are added: a row with a large mean keeps its digits.
template <int = 0>
__global__ void index_norm_kernel(const float* x, const float* w, const float* c, float* y, int K, float eps, bool early) {
    __shared__ float part[2][32];
    if (early) pdl_trigger();
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, warps = static_cast<int>(blockDim.x >> 5), words = K >> 2;
    if (warp == 0) pdl_wait_fence_trigger();
    else pdl_wait();
    const bool live = t < words;
    const std::size_t at = static_cast<std::size_t>(blockIdx.x) * words + t;
    float4 v = glue::load4(x, at, live);
    float s = warp_sum(sum4(v));
    if (lane == 0) part[0][warp] = s;
    __syncthreads();
    s = warp_sum(lane < warps ? part[0][lane] : 0.0f);
    if (live) v = minus(v, __fdiv_rn(s, static_cast<float>(K)));
    s = warp_sum(square4(v));
    if (lane == 0) part[1][warp] = s;
    __syncthreads();
    s = warp_sum(lane < warps ? part[1][lane] : 0.0f);
    if (live) reinterpret_cast<float4*>(y)[at] = affine(v, inverse_deviation(s, K, eps), glue::load4(w, t, true), glue::load4(c, t, true));
}

// Blocks 0 .. M-1: glue::router_pairs_kernel. The others: act::act_quantize_kernel. Both with the device functions of those kernels, so the same bits.
template <int = 0>
__global__ void pick_quantise_kernel(glue::Router r, const float* x, std::int16_t* q, Q81Meta* meta, int words, bool early) {
    __shared__ glue::Pick lists[16][glue::kMaxTopK];
    if (early) pdl_trigger();
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block < r.M) {
        const glue::Pick p = glue::select_topk(r, block, lists);
        if (t < r.k) {
            r.ids[block * r.k + t] = p.id;
            r.gate[block * r.k + t] = p.score;
        }
        return;
    }
    const int w = (block - r.M) * 512 + t;
    const bool live = w < words;
    glue::emit4<std::int16_t>({nullptr, q, meta}, static_cast<std::size_t>(w), glue::load4(x, static_cast<std::size_t>(w), live), live);
}

// Blocks 0 .. M-1: glue::rmsnorm_kernel for one token. The others: glue::activation_kernel with SoftRelu2. 256 threads.
template <int = 0>
__global__ void norm_activation_kernel(const float* x, const float* gamma, glue::Out<std::int16_t> normed, int K, float eps, const float* in, glue::Out<std::int16_t> out, int words, int M, bool early) {
    __shared__ float chunk[glue::kMaxChunks];
    if (early) pdl_trigger();
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block < M) {
        const std::size_t row = static_cast<std::size_t>(block) * (K >> 2);
        const bool live = t < (K >> 2);
        const float4 v[1] = {glue::load4(x, row + t, live)};
        const float4 g = glue::load4(gamma, t, live);
        const float r = glue::inverse_rms<1>(v, chunk, (K + 127) >> 7, K, eps);
        glue::emit4<std::int16_t>(normed, row + t, glue::scale4(v[0], r, g), live);
        return;
    }
    const std::size_t w = static_cast<std::size_t>(block - M) * 256 + t;
    const bool live = w < static_cast<std::size_t>(words);
    const float4 a = glue::load4(in, w, live);
    glue::emit4<std::int16_t>(out, w, make_float4(SoftRelu2::apply(a.x, 0.0f, 16.0f), SoftRelu2::apply(a.y, 0.0f, 16.0f), SoftRelu2::apply(a.z, 0.0f, 16.0f), SoftRelu2::apply(a.w, 0.0f, 16.0f)), live);
}

// Blocks 0 .. M-1: streams::nemo_step_kernel with one read. The others: glue::activation_kernel with SoftRelu2. K / 4 threads, rounded up to whole warps, and one warp that
// has no loads under way and triggers.
template <int = 0>
__global__ void streams_activation_kernel(streams::NemoStep a, glue::Out<std::int16_t> read, const float* in, glue::Out<std::int16_t> out, int words, int M) {
    __shared__ float chunk[32];
    const int t = static_cast<int>(threadIdx.x), workers = static_cast<int>(blockDim.x) - 32, block = static_cast<int>(blockIdx.x), lane = t & 31;
    if (t >= workers) {
        pdl_wait_fence_trigger();
        if (block < M) __syncthreads();
        return;
    }
    if (block >= M) {
        pdl_wait();
        const std::size_t w = static_cast<std::size_t>(block - M) * workers + t;
        const bool live = w < static_cast<std::size_t>(words);
        const float4 v = glue::load4(in, w, live);
        glue::emit4<std::int16_t>(out, w, make_float4(SoftRelu2::apply(v.x, 0.0f, 16.0f), SoftRelu2::apply(v.y, 0.0f, 16.0f), SoftRelu2::apply(v.z, 0.0f, 16.0f), SoftRelu2::apply(v.w, 0.0f, 16.0f)), live);
        return;
    }
    const int row = a.K >> 2;
    const bool live = t < row;
    const std::size_t m = static_cast<std::size_t>(block);
    const float4 g = glue::load4(a.r[0].gamma, t, live);
    pdl_wait();
    float4 h[streams::kNemoStreams], v[1];
    streams::nemo_values<1>(a, m, t, live, h, v);
    if (a.w.y != nullptr && live) {
#pragma unroll
        for (int s = 0; s < streams::kNemoStreams; ++s) reinterpret_cast<float4*>(a.H)[(m * streams::kNemoStreams + s) * row + t] = h[s];
    }
    float s = warp_sum(streams::nemo_square(v[0]));
    if (lane == 0) chunk[t >> 5] = s;
    __syncthreads();
    s = warp_sum(lane < (row + 31) >> 5 ? chunk[lane] : 0.0f);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(s, static_cast<float>(a.K)) + a.eps));
    glue::emit4<std::int16_t>(read, m * row + t, glue::scale4(v[0], r, g), live);
}

inline bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

}  // namespace detail

// in: rows (e, m) of `width` values. ids: the slots' expert ids, or null for a dense part (count = 1). See glue::launch_activation().
template <typename Q>
inline cudaError_t launch_activation(const float* in, const glue::Out<Q>& out, const std::int32_t* ids, int count, int M, int width, cudaStream_t s, bool pdl, bool early = false) {
    return glue::launch_activation<SoftRelu2, Q>(in, out, ids, count, M, width, 16.0f, s, pdl, early ? glue::Trigger::kEarly : glue::Trigger::kAfterWait);
}

// x, y: [M][K], K up to 4096 and a multiple of 32; w, c: [K]
inline cudaError_t launch_index_norm(const float* x, const float* w, const float* c, float* y, int M, int K, float eps, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    if (M < 1 || K < 32 || K > 4096 || K % 32 != 0 || !aligned16(x) || !aligned16(w) || !aligned16(c) || !aligned16(y)) return cudaErrorInvalidValue;
    return launch(detail::index_norm_kernel<>, dim3(static_cast<unsigned>(M)), dim3(static_cast<unsigned>((K / 4 + 31) / 32 * 32)), 0, s, pdl, x, w, c, y, K, eps, early);
}

// r: pairs form (slots = k * M). x: [M][K] -> ActQ16.
inline cudaError_t launch_pick_quantise(const glue::Router& r, const float* x, std::int16_t* q, Q81Meta* meta, int K, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    if (r.M < 1 || r.M > glue::kMaxRouterTokens || r.experts < 1 || r.experts > glue::kMaxExperts || r.k < 1 || r.k > glue::kMaxTopK || r.k > r.experts || r.slots != r.k * r.M || !glue::row_ok(K) || !aligned16(x) || !aligned16(q) ||
        !aligned16(meta)) {
        return cudaErrorInvalidValue;
    }
    const int words = r.M * K / 4;
    return launch(detail::pick_quantise_kernel<>, dim3(static_cast<unsigned>(r.M) + glue::pieces(words, 512)), dim3(512), 0, s, pdl, r, x, q, meta, words, early);
}

// a, read: as streams::launch_nemo_step() with one read. in: [rows][width] -> act(in), all rows, also those of empty expert slots.
inline cudaError_t launch_streams_activation(const streams::NemoStep& a, const glue::Out<std::int16_t>& read, const float* in, const glue::Out<std::int16_t>& out, int rows, int width, int M, cudaStream_t s, bool pdl) {
    if (M < 1 || rows < 1 || !glue::row_ok(a.K) || a.K > 3968 || a.r[0].gamma == nullptr || a.r[1].gamma != nullptr || !glue::row_ok(width) || !detail::aligned16(in)) return cudaErrorInvalidValue;
    const int words = rows * (width / 4), workers = (a.K / 4 + 31) / 32 * 32;
    return launch(detail::streams_activation_kernel<>, dim3(static_cast<unsigned>(M) + glue::pieces(words, workers)), dim3(static_cast<unsigned>(workers) + 32), 0, s, pdl, a, read, in, out, words, M);
}

// x: [M][K], K up to 1024 -> rms(x) * gamma. in: [M][width] -> act(in).
inline cudaError_t launch_norm_activation(const float* x, const float* gamma, const glue::Out<std::int16_t>& normed, int K, float eps, const float* in, const glue::Out<std::int16_t>& out, int width, int M, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    if (M < 1 || !glue::row_ok(K) || K > 1024 || !glue::row_ok(width) || !aligned16(x) || !aligned16(gamma) || !aligned16(in)) return cudaErrorInvalidValue;
    const int words = M * width / 4;
    return launch(detail::norm_activation_kernel<>, dim3(static_cast<unsigned>(M) + glue::pieces(words, 256)), dim3(256), 0, s, pdl, x, gamma, normed, K, eps, in, out, words, M, early);
}

}  // namespace strata::cuda::sm120_v3::nemochonk_ops
