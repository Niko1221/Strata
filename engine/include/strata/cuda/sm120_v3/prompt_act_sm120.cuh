#pragma once
// prompt_act_sm120.cuh — NemoChonk's activation for a prompt block, between two launches of launch_matrix(): dense layers (ffn_up, ffn_down) and shared experts.
//   h[m][i] = max(0, limit * tanh(v[m][i] / limit))^2, limit = 16, rounded to ActQ16 (with the sums)
//   launch_matrix(up, x) -> v [M][H];   launch_square_act({v, h, h_meta, M, H}, sm_count, stream, pdl);   launch_matrix(down, {h, h_meta}) -> y [M][N]
// H is a multiple of 32. PDL: v is read after the wait; the trigger comes after wait and fence. The same bits in every run.
#include "prompt_core_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

struct SquareAct {
    const float* v = nullptr;    // [M][H], 16-byte aligned
    std::int16_t* h = nullptr;   // [M][H]
    Q81Meta* h_meta = nullptr;   // [M][H / 32]
    int M = 0, H = 0;
};

namespace detail {
template <int kDummy = 0>
__global__ __launch_bounds__(256) void prompt_square_act(const SquareAct a, std::size_t blocks, bool trigger_first) {
    if (trigger_first) pdl_trigger();
    if (threadIdx.x < 32 && !trigger_first) pdl_wait_fence_trigger();
    else pdl_wait();
    const int lane = threadIdx.x & 31;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * 8;
    // A warp takes 32 neighbouring values, which are rounded with one scale.
#pragma unroll 1
    for (std::size_t b = static_cast<std::size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5); b < blocks; b += step) {
        const float r = fmaxf(16.0f * tanhf(a.v[32 * b + lane] * 0.0625f), 0.0f), h = r * r;
        float top = h;
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, i));
        const float scale = top * (1.0f / 32767.0f);
        const bool zero = !(scale > 1.2e-38f);  // all zero, or so small that 1 / scale overflows
        const int q = zero ? 0 : min(32767, round_to_int(h * (32767.0f / top)));
        int sum = q;
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, i);
        a.h[32 * b + lane] = static_cast<std::int16_t>(q);
        if (lane == 0) *reinterpret_cast<uint2*>(a.h_meta + b) = make_uint2(__float_as_uint(zero ? 0.0f : scale), static_cast<std::uint32_t>(sum));
    }
}
}  // namespace detail

inline cudaError_t launch_square_act(const SquareAct& a, int sm_count, cudaStream_t stream, bool pdl) {
    if (!a.v || !a.h || !a.h_meta || a.M < 1 || a.H < 32 || a.H % 32 != 0 || sm_count < 1) return cudaErrorInvalidValue;
    const std::size_t blocks = static_cast<std::size_t>(a.M) * static_cast<std::size_t>(a.H / 32), grid = 4 * static_cast<std::size_t>(sm_count);
    return sm120_v3::launch(detail::prompt_square_act<>, dim3(static_cast<unsigned>((blocks + 7) / 8 < grid ? (blocks + 7) / 8 : grid)), dim3(256), 0, stream, pdl, a, blocks, !pdl);
}
}  // namespace strata::cuda::sm120_v3::prompt