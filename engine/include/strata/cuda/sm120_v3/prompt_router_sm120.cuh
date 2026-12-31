#pragma once
// prompt_router_sm120.cuh — the router of Qwen4 for a block of M tokens on NVIDIA Blackwell: scores of 256 experts, the 8 best, their weights.
//
//   Router r{x, w, logits, ids, gates, forced, M};
//     1. launch_router_scores(r, stream, pdl)     logits[m][e] = sum over k of x[m][k] w[e][k]          FP32 throughout, as in the decoder's own router
//     2. launch_router_choice(r, stream, pdl)     ids[m][8]: the 8 largest, ascending ids (equal scores: the lower id wins); gates[m][8] = exp(l - max) / sum over the 8
//
// launch_front() and launch_pick() of qwen4_moe_sm120.cuh do the same for 1, 4 and 8 tokens. The second kernel here uses their sorting network; the logits are added up in
// another order, so their last bits can differ.
// HOW 1: a block computes 32 tokens x 32 experts, each pair of its 8 warps for a quarter of the columns. Every thread keeps 16 sums, 4 experts x 4 tokens. Stages of 32 columns go
// through shared memory with both matrices turned round, so that two 16-byte loads feed 16 multiply-adds (the first version did 4 with 20 bytes and took 59 us for 512 tokens
// on an RTX 5090). Every stage is summed on its own and then added, which keeps the sums short.
// PDL: everything that changes is read after the wait; the trigger comes after wait and fence.
#include "qwen4_moe_sm120.cuh"

namespace strata::cuda::sm120_v3::qwen4_prompt {

struct Router {
    const float* x;              // [M][2048]
    const float* w;              // [256][2048]
    float* logits;               // [M][256]
    std::int32_t* ids;           // [M][8]
    float* gates;                // [M][8]
    const std::int32_t* forced;  // tests: [M][8], or nullptr. A row whose first id is below 0 chooses by itself
    int M;
};

namespace detail {

constexpr int kRDim = 2048, kRExperts = 256, kRTile = 32, kRStage = 32, kRParts = 4, kRCols = kRDim / kRParts;

struct RouterMemory {
    float4 x[kRParts][kRStage][kRTile / 4];  // [part][column][tokens]
    float4 w[kRParts][kRStage][kRTile / 4];  // [part][column][experts]
};
// Grid: 8 (experts) x tiles of tokens. 8 warps: two for each quarter of the columns; the 64 threads of such a pair have 4 experts x 4 tokens each.
template <int = 0>
__global__ void router_kernel(const Router a) {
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

// One block of 256 threads per token.
template <bool Forced>
__global__ void best_kernel(const Router a) {
    __shared__ __align__(16) std::uint8_t s_lists[sizeof(glue::Pick) * 8 * 16];
    glue::Pick (*lists)[16] = reinterpret_cast<glue::Pick (*)[16]>(s_lists);
    constexpr int kTop = qwen4_moe::kTopK;
    const int m = static_cast<int>(blockIdx.x), lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp == 0) pdl_wait_fence_trigger();
    else pdl_wait();
    const float* logits = a.logits + static_cast<std::size_t>(m) * kRExperts;
    glue::Pick p = qwen4_moe::detail::best_of_256(logits, lists);
    if (warp != 0) return;
    if constexpr (Forced) {
        const std::int32_t* given = a.forced + static_cast<std::size_t>(m) * kTop;
        if (given[0] >= 0) {
            p = glue::Pick{0u, 0x7FFFFFFF, 0.0f};
            if (lane < kTop) {
                p.id = given[lane] & (kRExperts - 1);
                p.score = logits[p.id];
            }
#pragma unroll
            for (int size = 2; size <= 32; size <<= 1) glue::merge_halves<true>(p, size);
        }
    }
    const bool live = lane < kTop;
    float top = live ? p.score : -3.4e38f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    const float e = live ? __expf(p.score - top) : 0.0f;
    float sum = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (live) {
        a.ids[static_cast<std::size_t>(m) * kTop + lane] = p.id;
        a.gates[static_cast<std::size_t>(m) * kTop + lane] = __fdiv_rn(e, sum);
    }
}

}  // namespace detail

inline bool bad_router(const Router& a) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    return bad(a.x) || bad(a.w) || !a.logits || !a.ids || !a.gates || a.M < 1;
}
inline cudaError_t launch_router_scores(const Router& a, cudaStream_t s, bool pdl) {
    if (bad_router(a)) return cudaErrorInvalidValue;
    return launch(detail::router_kernel<>, dim3(detail::kRExperts / detail::kRTile, static_cast<unsigned>((a.M + detail::kRTile - 1) / detail::kRTile)), dim3(256), 2 * sizeof(detail::RouterMemory), s, pdl, a);
}
inline cudaError_t launch_router_choice(const Router& a, cudaStream_t s, bool pdl) {
    if (bad_router(a)) return cudaErrorInvalidValue;
    return launch(a.forced != nullptr ? detail::best_kernel<true> : detail::best_kernel<false>, dim3(static_cast<unsigned>(a.M)), dim3(256), 0, s, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::qwen4_prompt
