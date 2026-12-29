#pragma once
// prompt_shared_sm120.cuh — the shared expert of a Qwen4 layer for a prompt block, next to the routed ones of prompt_experts_sm120.cuh:
//   y[m] = sum over j of gate_j * routed row_j  +  sigmoid(g . x[m]) * down( SiLU(gate x[m]) * (up x[m]) )
//
//   1. launch_matrix<kQ8_0>(gate and up as one matrix of 2 H rows, gate first; x) -> gate_up [M][2 H]          prompt_matrix_sm120.cuh; H = 512, K = 2048
//   2. launch_shared_act({gate_up, x, g, h, h_meta, sigma, M, H, K}, sm_count, stream, pdl);                   h: ActQ16, [M][H] and [M][H / 32]; sigma: [M]
//   3. launch_matrix<kQ8_0>(down, h) -> shared [M][N]
//   4. launch_expert_sum_shared(p, {shared, sigma}, cfg, stream, pdl);                                         instead of launch_expert_sum(): writes p.y
//   Steps 1 to 3 need nothing of the routed experts and may run before, between or after them; step 4 needs both.
//
// PDL: everything is read after the wait; the trigger comes after wait and fence. Results are the same bits in every run.
#include "prompt_experts_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

struct SharedAct {
    const float* gate_up = nullptr;  // [M][2 H]
    ActQ16 x{};                      // [M][K]
    const float* g = nullptr;        // [K]; nullptr: no sigmoid gate (Hy4.1's shared experts and dense layer); x, sigma and K are not used then
    std::int16_t* h = nullptr;       // [M][H]
    Q81Meta* h_meta = nullptr;       // [M][H / 32], with the sums
    float* sigma = nullptr;          // [M]
    int M = 0, H = 0, K = 0;
};
struct SharedRows {
    const float* rows = nullptr;   // [M][N]
    const float* sigma = nullptr;  // [M]
};

namespace detail {
constexpr int kActWarps = 8;
template <int kDummy = 0>
__global__ __launch_bounds__(32 * kActWarps) void prompt_shared_act(const SharedAct a, bool trigger_first) {
    __shared__ float s_part[kActWarps];
    if (trigger_first) pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (warp == 0 && !trigger_first) pdl_wait_fence_trigger();
    else pdl_wait();
#pragma unroll 1
    for (int m = blockIdx.x; m < a.M; m += gridDim.x) {
        // g . x: every thread adds its columns, then the threads of a warp, then the warps, always in the same order.
        const std::int16_t* q = a.x.q + static_cast<std::size_t>(m) * a.K;
        const Q81Meta* meta = a.x.meta + static_cast<std::size_t>(m) * (a.K >> 5);
        float part = 0.0f;
#pragma unroll 1
        for (int k = tid; k < (a.g ? a.K : 0); k += 32 * kActWarps) part = fmaf(a.g[k], meta[k >> 5].scale * static_cast<float>(static_cast<int>(q[k])), part);
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) part += __shfl_xor_sync(0xFFFFFFFFu, part, i);
        if (lane == 0) s_part[warp] = part;
        // A warp takes 32 neighbouring outputs, which are rounded with one scale.
        const float* v = a.gate_up + static_cast<std::size_t>(m) * static_cast<std::size_t>(2 * a.H);
#pragma unroll 1
        for (int b = warp; b < a.H >> 5; b += kActWarps) {
            const float g = v[32 * b + lane], h = g / (1.0f + expf(-g)) * v[a.H + 32 * b + lane];
            float top = fabsf(h);
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, i));
            const float scale = top * (1.0f / 32767.0f);
            const bool zero = !(scale > 1.2e-38f);  // all zero, or so small that 1 / scale overflows
            const int r = zero ? 0 : max(-32767, min(32767, round_to_int(h * (32767.0f / top))));
            int sum = r;
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, i);
            a.h[static_cast<std::size_t>(m) * a.H + 32 * b + lane] = static_cast<std::int16_t>(r);
            if (lane == 0) *reinterpret_cast<uint2*>(a.h_meta + static_cast<std::size_t>(m) * (a.H >> 5) + b) = make_uint2(__float_as_uint(zero ? 0.0f : scale), static_cast<std::uint32_t>(sum));
        }
        __syncthreads();
        if (tid == 0 && a.g) {
            float all = 0.0f;
#pragma unroll
            for (int w = 0; w < kActWarps; ++w) all += s_part[w];
            a.sigma[m] = 1.0f / (1.0f + expf(-all));
        }
        __syncthreads();
    }
}

template <int kDummy = 0>
__global__ __launch_bounds__(kSumThreads) void prompt_expert_sum_shared(const SumArgs a, const SharedRows shared) {
    if (a.trigger_first) pdl_trigger();
    if (threadIdx.x < 32 && !a.trigger_first) pdl_wait_fence_trigger();
    else pdl_wait();
    const BlockList list(a.list, a.M * a.k, a.E);
#pragma unroll 1
    for (int i = blockIdx.x; i < a.M * a.segments; i += gridDim.x) {
        const int m = div_any(i, a.inv_segments, a.segments), at = (i - m * a.segments) * 4 * kSumThreads + 4 * threadIdx.x;
        if (at >= a.N) continue;
        const uint4 own = load_stream16(shared.rows + static_cast<std::size_t>(m) * a.N + at);
        const float sigma = shared.sigma[m];
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const auto add = [&](float g, const uint4& r) {
            y.x = fmaf(g, __uint_as_float(r.x), y.x);
            y.y = fmaf(g, __uint_as_float(r.y), y.y);
            y.z = fmaf(g, __uint_as_float(r.z), y.z);
            y.w = fmaf(g, __uint_as_float(r.w), y.w);
        };
#pragma unroll 1
        for (int j = 0; j < a.k; j += 4) {
            uint4 r[4];
            float g[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int p = j + c < a.k ? list.pair_of[m * a.k + j + c] : -1;
                g[c] = p < 0 ? 0.0f : list.pair[p].gate;
                r[c] = p < 0 ? make_uint4(0u, 0u, 0u, 0u) : load_stream16(a.rows + static_cast<std::size_t>(p) * a.N + at);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) add(g[c], r[c]);
        }
        add(sigma, own);  // the routed experts first, then the shared one
        *reinterpret_cast<float4*>(a.y + static_cast<std::size_t>(m) * a.N + at) = y;
    }
}
}  // namespace detail

inline cudaError_t launch_shared_act(const SharedAct& a, int sm_count, cudaStream_t stream, bool pdl) {
    if (!a.gate_up || !a.h || !a.h_meta || a.M < 1 || a.H < 32 || a.H % 32 != 0 || sm_count < 1 || (a.g && (!a.x.q || !a.x.meta || !a.sigma || a.K < 32 || a.K % 32 != 0))) return cudaErrorInvalidValue;
    const int grid = 4 * sm_count;
    return sm120_v3::launch(detail::prompt_shared_act<>, dim3(static_cast<unsigned>(a.M < grid ? a.M : grid)), dim3(32 * detail::kActWarps), 0, stream, pdl, a, !pdl);
}
inline cudaError_t launch_expert_sum_shared(const ExpertBlock& p, const SharedRows& shared, const ExpertConfig& c, cudaStream_t stream, bool pdl) {
    using namespace detail;
    if (bad_block(p, c) || not16(p.rows) || not16(p.y) || not16(shared.rows) || !shared.sigma || p.N < 4 || p.N % 4 != 0) return cudaErrorInvalidValue;
    SumArgs a{};
    a.list = p.list;
    a.rows = p.rows;
    a.y = p.y;
    a.M = p.M;
    a.k = p.k;
    a.E = p.E;
    a.N = p.N;
    a.segments = (p.N + 4 * kSumThreads - 1) / (4 * kSumThreads);
    a.inv_segments = divider(a.segments);
    a.trigger_first = c.early_trigger || !pdl;
    const int all = p.M * a.segments, grid = 4 * c.ctas;
    return sm120_v3::launch(prompt_expert_sum_shared<>, dim3(static_cast<unsigned>(all < grid ? all : grid)), dim3(kSumThreads), 0, stream, pdl, a, shared);
}
}  // namespace strata::cuda::sm120_v3::prompt