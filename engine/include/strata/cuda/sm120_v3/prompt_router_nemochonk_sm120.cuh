#pragma once
// prompt_router_nemochonk_sm120.cuh — NemoChonk's two FP32 products for a block of M tokens on NVIDIA Blackwell: router scores of 512 experts, weights of the four index heads.
//
//   launch_router_scores({x, w, logits, M}, stream, pdl)      logits[m][e] = sum over k of x[m][k] w[e][k],  x [M][3072], w [512][3072]
//   launch_index_weights({x, w, y, M}, stream, pdl)           y[m][h] = the same with w [4][3072]
// The choice of the 10 experts behind the first one is glue::launch_router_topk(), which takes any number of rows in the form SlotForm::kPairs.
// The first product is the kernel of Qwen4's prompt step (prompt_router_sm120.cuh) with other sizes. FP32 throughout; the terms are added in another order than in the decoder's
// kernels, so last bits can differ.
// PDL: everything that changes is read after the wait; the trigger comes after wait and fence.
#include "nemochonk_weights.hpp"
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::nemochonk_prompt {

namespace nc = strata::nemochonk;

struct FloatProduct {
    const float *x, *w;
    float* logits;
    int M;
};

namespace detail {

constexpr int kRDim = nc::kHidden, kRExperts = nc::kExperts, kRTile = 32, kRStage = 32, kRParts = 4, kRCols = kRDim / kRParts;

struct RouterMemory {
    float4 x[kRParts][kRStage][kRTile / 4];  // [part][column][tokens]
    float4 w[kRParts][kRStage][kRTile / 4];  // [part][column][experts]
};
// Grid: 16 (experts) x tiles of tokens. 8 warps: two for each quarter of the columns; the 64 threads of such a pair have 4 experts x 4 tokens each.
template <int = 0>
__global__ void router_kernel(const FloatProduct a) {
    extern __shared__ float4 s_raw[];  // two stages, 64 KB
    RouterMemory* s = reinterpret_cast<RouterMemory*>(s_raw);
    const int t = static_cast<int>(threadIdx.x), e0 = static_cast<int>(blockIdx.x) * kRTile, m0 = static_cast<int>(blockIdx.y) * kRTile;
    const int part = t >> 6, g = (t >> 3) & 7, q = t & 7;
    // 32 rows x 32 columns of every part, turned round on the way: 4 pieces of 4 values per thread for each of the two matrices
    const auto load = [&](int slot, int k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = 256 * i + t, p = piece >> 8, row = (piece >> 3) & 31, col = 4 * (piece & 7);
            const std::size_t at = static_cast<std::size_t>(p * kRCols + k + col);
            const float4 w = *reinterpret_cast<const float4*>(a.w + static_cast<std::size_t>(e0 + row) * kRDim + at);
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + row < a.M) x = *reinterpret_cast<const float4*>(a.x + static_cast<std::size_t>(m0 + row) * kRDim + at);
            const float ws[4] = {w.x, w.y, w.z, w.w}, xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                reinterpret_cast<float*>(s[slot].w[p][col + j])[row] = ws[j];
                reinterpret_cast<float*>(s[slot].x[p][col + j])[row] = xs[j];
            }
        }
    };
    if (t < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    load(0, 0);
    float total[4][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) total[i >> 2][i & 3] = 0.0f;
#pragma unroll 1
    for (int k = 0; k < kRCols; k += kRStage) {
        const int slot = (k / kRStage) & 1;
        __syncthreads();
        if (k + kRStage < kRCols) load(slot ^ 1, k + kRStage);
        float sum[4][4];
#pragma unroll
        for (int i = 0; i < 16; ++i) sum[i >> 2][i & 3] = 0.0f;
#pragma unroll 4
        for (int c = 0; c < kRStage; ++c) {
            const float4 w = s[slot].w[part][c][g], x = s[slot].x[part][c][q];
            const float ws[4] = {w.x, w.y, w.z, w.w}, xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 16; ++i) sum[i >> 2][i & 3] = fmaf(ws[i >> 2], xs[i & 3], sum[i >> 2][i & 3]);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) total[i >> 2][i & 3] += sum[i >> 2][i & 3];
        __syncthreads();
    }
    // The quarters are added in the order of the columns.
    float* parts = reinterpret_cast<float*>(&s[0]);  // [part][thread of the pair][16]
#pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(parts + (t * 4 + i) * 4) = make_float4(total[i][0], total[i][1], total[i][2], total[i][3]);
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int p = 0; p < kRParts; ++p) {
            const float4 v = *reinterpret_cast<const float4*>(parts + ((t + 64 * p) * 4 + i) * 4);
            y = make_float4(y.x + v.x, y.y + v.y, y.z + v.z, y.w + v.w);
        }
        const float v[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + 4 * q + j;
            if (m < a.M) a.logits[static_cast<std::size_t>(m) * kRExperts + e0 + 4 * g + i] = v[j];
        }
    }
}

// One block of 256 threads per token, 12 columns per thread.
template <int = 0>
__global__ void index_weights_kernel(const FloatProduct a) {
    __shared__ float s_sum[8][4];
    const int t = static_cast<int>(threadIdx.x), warp = t >> 5;
    if (warp == 0) pdl_wait_fence_trigger();
    else pdl_wait();
    static_assert(nc::kHidden == 256 * 12);
    const float* x = a.x + static_cast<std::size_t>(blockIdx.x) * nc::kHidden;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = 4 * (256 * i + t);
        const float4 v = *reinterpret_cast<const float4*>(x + at);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 w = *reinterpret_cast<const float4*>(a.w + static_cast<std::size_t>(h) * nc::kHidden + at);
            sum[h] = fmaf(v.x, w.x, fmaf(v.y, w.y, fmaf(v.z, w.z, fmaf(v.w, w.w, sum[h]))));
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], o);
        if ((t & 31) == 0) s_sum[warp][h] = sum[h];
    }
    __syncthreads();
    if (t >= 4) return;
    float y = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) y += s_sum[i][t];
    a.logits[4 * static_cast<std::size_t>(blockIdx.x) + t] = y;
}

}  // namespace detail

inline bool bad_product(const FloatProduct& a) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    return bad(a.x) || bad(a.w) || bad(a.logits) || a.M < 1;
}
inline cudaError_t launch_router_scores(const FloatProduct& a, cudaStream_t s, bool pdl) {
    if (bad_product(a)) return cudaErrorInvalidValue;
    return launch(detail::router_kernel<>, dim3(detail::kRExperts / detail::kRTile, static_cast<unsigned>((a.M + detail::kRTile - 1) / detail::kRTile)), dim3(256), 2 * sizeof(detail::RouterMemory), s, pdl, a);
}
inline cudaError_t launch_index_weights(const FloatProduct& a, cudaStream_t s, bool pdl) {
    if (bad_product(a)) return cudaErrorInvalidValue;
    return launch(detail::index_weights_kernel<>, dim3(static_cast<unsigned>(a.M)), dim3(256), 0, s, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::nemochonk_prompt
