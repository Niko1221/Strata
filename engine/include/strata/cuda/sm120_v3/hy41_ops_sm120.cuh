#pragma once
// hy41_ops_sm120.cuh — the small kernel of a Hy4.1 layer that no other header has, for NVIDIA Blackwell (sm_120 / sm_120a), M = 1 .. 8 tokens.
//
//   launch_pick()    three operations that do not depend on each other, one launch: top-k of the router with the gates; quantiser of the experts' input; SwiGLU
//                    of the shared expert (without a limit, FP32 result)
//
// PDL. Every kernel waits before its first load of anything that changes; one warp then fences and triggers. No pointer has __restrict__. early = true triggers
// before the wait instead: allowed only if every later kernel waits before it reads anything that a kernel in front of this one wrote.

#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41_ops {

struct Pick {
    glue::Router router;              // pairs form: ids and gates [M][k], ascending ids
    const std::int32_t* forced_ids;   // tests: [M][k], a first id below 0: choose. nullptr: always choose
    const float* forced_gates;        // tests: [M][k]; nullptr: the forced experts get gates from the own scores
    const float* latent;              // [M][K] -> lq, lm
    std::int16_t* lq;
    Q81Meta* lm;
    int K;
    const float* gate_up;             // [M][2 * width], gate values first -> hidden[m * hidden_stride + n]
    float* hidden;
    int width, hidden_stride;
    std::int32_t* chosen;             // tests: [M][k] the own choice, also where another one is forced; or nullptr
};
namespace detail {

__device__ __forceinline__ void enter(bool early) {
    if (early) pdl_trigger();
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
}
__device__ __forceinline__ float silu_times(float g, float u) { return __fmul_rn(__fmul_rn(g, glue::sigmoid(g)), u); }

// Blocks 0 .. M-1: router. M .. 2 M - 1: quantiser. 2 M .. 3 M - 1: SwiGLU. 512 threads, one float4 each.
template <int = 0>
__global__ void pick_kernel(Pick a, bool early) {
    __shared__ glue::Pick lists[16][glue::kMaxTopK];
    enter(early);
    const glue::Router& r = a.router;
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block < r.M) {
        glue::Pick p = glue::select_topk(r, block, lists);
        if (t >= 32) return;
        const bool live = t < r.k;
        if (live && a.chosen != nullptr) a.chosen[block * r.k + t] = p.id;
        if (a.forced_ids != nullptr && a.forced_ids[block * r.k] >= 0) {
            const int at = block * r.k + (live ? t : 0);
            p.id = a.forced_ids[at];
            p.score = live ? glue::router_score(r.kind, r.logits[static_cast<std::size_t>(block) * r.experts + p.id]) : 0.0f;
            float sum = p.score;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            p.score = a.forced_gates != nullptr ? a.forced_gates[at] : __fmul_rn(p.score, __fdiv_rn(r.gate_scale, __fadd_rn(sum, 1e-20f)));
        }
        if (live) {
            r.ids[block * r.k + t] = p.id;
            r.gate[block * r.k + t] = p.score;
        }
        return;
    }
    if (block < 2 * r.M) {
        const int words = a.K >> 2, m = block - r.M;
        const bool live = t < words;
        const std::size_t w = static_cast<std::size_t>(m) * words + t;
        glue::emit4<std::int16_t>({nullptr, a.lq, a.lm}, w, glue::load4(a.latent, w, live), live);
        return;
    }
    const int words = a.width >> 2, m = block - 2 * r.M;
    if (t >= words) return;
    const float4* in = reinterpret_cast<const float4*>(a.gate_up) + static_cast<std::size_t>(2 * m) * words;
    const float4 g = in[t], u = in[words + t];
    reinterpret_cast<float4*>(a.hidden + static_cast<std::size_t>(m) * a.hidden_stride)[t] = make_float4(silu_times(g.x, u.x), silu_times(g.y, u.y), silu_times(g.z, u.z), silu_times(g.w, u.w));
}

inline bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

}  // namespace detail

inline cudaError_t launch_pick(const Pick& a, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    const glue::Router& r = a.router;
    if (r.M < 1 || r.M > glue::kMaxRouterTokens || r.experts < 1 || r.experts > glue::kMaxExperts || r.k < 1 || r.k > glue::kMaxTopK || r.k > r.experts || r.slots != r.k * r.M) return cudaErrorInvalidValue;
    if (!glue::row_ok(a.K) || a.K > 2048 || !glue::row_ok(a.width) || a.width > 2048 || a.hidden_stride < a.width || a.hidden_stride % 4 != 0 || !aligned16(a.latent) || !aligned16(a.lq) || !aligned16(a.lm) || !aligned16(a.gate_up) || !aligned16(a.hidden)) return cudaErrorInvalidValue;
    return launch(detail::pick_kernel<>, dim3(static_cast<unsigned>(3 * r.M)), dim3(512), 0, s, pdl, a, early);
}
}  // namespace strata::cuda::sm120_v3::hy41_ops
