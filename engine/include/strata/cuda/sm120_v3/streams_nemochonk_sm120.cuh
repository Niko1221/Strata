#pragma once
// streams_nemochonk_sm120.cuh — the three residual streams of NemoChonk on NVIDIA Blackwell (sm_120 / sm_120a), any number of tokens.
//
// State per token: H[3][3072]. All factors are constant after loading (GGUF: hc_*_mix, hc_*_write, hc_*_read, final values):
//   write:  H_s = mix_s * H_s + write_s * (y + y2)             y: result of the part before, y2: a second one, for example routed + shared
//   read:   v = sum over s of read_s * H_s,   x = gamma * v / sqrt(mean(v^2) + eps)
// Start: H_s = embedding for all s. End: a read with hc_head_read and output_norm.
//
// launch_nemo_step() does one write and one or two reads in ONE launch, quantiser included. The places in a decoder block:
//   in front of the attention      write of the block before     reads: hc_attn_read + attn_norm, and in a MoE block hc_moe_read + ffn_pre_exp_norm
//   behind the attention           write of the attention        read:  hc_ffn_read + ffn_norm (dense part, or the shared expert)
// The second read of the first place feeds the routed experts, which do not depend on the attention of their block. So they can run next to
// it; their result comes back as y2 of the next step.
//
// Factors are launch parameters, because they never change; a captured graph holds them. y = nullptr: only read, H stays as it is.
// Prompt blocks: 1.05 to 1.7 times faster than one launch per write and read, and a tie (0.98 to 1.03) where the streams of the block just fill the L2:
// 2048 tokens on an RTX 5090, 1024 on an RTX 5070.
//
// Layout of H: [token][stream][K]. Q is std::int8_t (ActQ81) or std::int16_t (ActQ16), with or without the FP32 copy.
//
// Every step with y adds it to H: running a step twice adds y twice.
//
// PDL: the kernel waits before it loads anything that changes. Trigger::kAfterWait (default) is safe in front of any kernel and makes the step a checkpoint.
//
// EARLY TRIGGERS, the full rule. A kernel that triggers after its own wait is a checkpoint: when the kernel behind it starts, everything that was launched
// before the checkpoint is complete. Behind a kernel that triggers early nothing newer than the last checkpoint allows is certain. So a kernel may read before
// its own wait only constant data, and those results of the chain that were written in front of the last checkpoint. An early trigger is allowed only
// where every later kernel keeps to this; usually that means: every kernel waits before it reads anything that the chain writes. A chain needs at least one checkpoint per
// layer. Ordinary tests hardly ever see a violation: test with a late producer at the kernel that wrote the data.

#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::streams {

constexpr int kNemoStreams = 3;
constexpr float kNemoChonkEps = 1e-5f;  // NemoStep::eps

struct NemoWrite {
    const float *y, *y2;  // [M][K]; y2 may be null
    float mix[kNemoStreams], write[kNemoStreams];
};
struct NemoReadSpec {
    const float* gamma;  // [K]
    float read[kNemoStreams];
};

struct NemoStep {
    float* H;  // [M][3][K], updated in place
    NemoWrite w;
    NemoReadSpec r[2];
    int K;
    float eps;
};

// New H of one thread's four columns, and the mixes that the reads want.
template <int R>
__device__ __forceinline__ void nemo_values(const NemoStep& a, std::size_t m, int w, bool live, float4 (&h)[kNemoStreams], float4 (&v)[R]) {
    const int words = a.K >> 2;
    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.w.y != nullptr) y = glue::load4(a.w.y, m * words + w, live);
    if (a.w.y != nullptr && a.w.y2 != nullptr) y = glue::add4(y, glue::load4(a.w.y2, m * words + w, live));
#pragma unroll
    for (int s = 0; s < kNemoStreams; ++s) h[s] = glue::load4(a.H, (m * kNemoStreams + s) * words + w, live);
    if (a.w.y != nullptr) {
#pragma unroll
        for (int s = 0; s < kNemoStreams; ++s) {
            const float p = a.w.mix[s], q = a.w.write[s];
            h[s] = make_float4(__fmaf_rn(q, y.x, __fmul_rn(p, h[s].x)), __fmaf_rn(q, y.y, __fmul_rn(p, h[s].y)), __fmaf_rn(q, y.z, __fmul_rn(p, h[s].z)),
                               __fmaf_rn(q, y.w, __fmul_rn(p, h[s].w)));
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float* c = a.r[i].read;
        v[i] = make_float4(__fmaf_rn(c[2], h[2].x, __fmaf_rn(c[1], h[1].x, __fmul_rn(c[0], h[0].x))), __fmaf_rn(c[2], h[2].y, __fmaf_rn(c[1], h[1].y, __fmul_rn(c[0], h[0].y))),
                           __fmaf_rn(c[2], h[2].z, __fmaf_rn(c[1], h[1].z, __fmul_rn(c[0], h[0].z))), __fmaf_rn(c[2], h[2].w, __fmaf_rn(c[1], h[1].w, __fmul_rn(c[0], h[0].w))));
    }
}
__device__ __forceinline__ float nemo_square(float4 v) { return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x)))); }

// One block per token, one float4 of every array per thread. The last warp has no loads under way and triggers; the others fetch the norm weights before the wait.
template <typename Q, int R, bool kEarly>
__global__ void nemo_step_kernel(NemoStep a, glue::Out<Q> out0, glue::Out<Q> out1) {
    __shared__ float chunk[R][32];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, words = a.K >> 2, chunks = (words + 31) >> 5;
    const std::size_t m = blockIdx.x;
    const bool live = t < words;
    if constexpr (kEarly) pdl_trigger();
    float4 g[R];
    if (t >= static_cast<int>(blockDim.x) - 32) {
        if constexpr (kEarly) pdl_wait();
        else pdl_wait_fence_trigger();
        __syncthreads();
        return;
    }
#pragma unroll
    for (int i = 0; i < R; ++i) g[i] = glue::load4(a.r[i].gamma, t, live);
    pdl_wait();
    float4 h[kNemoStreams], v[R];
    nemo_values<R>(a, m, t, live, h, v);
    if (a.w.y != nullptr && live) {
#pragma unroll
        for (int s = 0; s < kNemoStreams; ++s) reinterpret_cast<float4*>(a.H)[(m * kNemoStreams + s) * words + t] = h[s];
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float s = nemo_square(v[i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) chunk[i][warp] = s;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float s = lane < chunks ? chunk[i][lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        const float f = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(s, static_cast<float>(a.K)) + a.eps));
        glue::emit4<Q>(i == 0 ? out0 : out1, m * words + t, glue::scale4(v[i], f, g[i]), live);
    }
}

// Trigger::kEarly: no. Between single products it gained or lost, depending on the product behind it, and both complete decoders lost with it in the stream kernels.
inline bool nemo_early_pays(const Card&, int) { return false; }
// a.K: up to 3968, a multiple of 32. out1 is used if a.r[1].gamma is set.
template <typename Q>
inline cudaError_t launch_nemo_step(const NemoStep& a, const glue::Out<Q>& out0, const glue::Out<Q>& out1, int M, cudaStream_t s, bool pdl,
                                    glue::Trigger trigger = glue::Trigger::kAfterWait) {
    if (M < 1 || !glue::row_ok(a.K) || a.K > 3968 || a.r[0].gamma == nullptr) return cudaErrorInvalidValue;
    const bool two = a.r[1].gamma != nullptr, early = trigger == glue::Trigger::kEarly;
    void (*kernel)(NemoStep, glue::Out<Q>, glue::Out<Q>) = two ? (early ? nemo_step_kernel<Q, 2, true> : nemo_step_kernel<Q, 2, false>)
                                                               : (early ? nemo_step_kernel<Q, 1, true> : nemo_step_kernel<Q, 1, false>);
    return launch(kernel, dim3(static_cast<unsigned>(M)), dim3(static_cast<unsigned>((a.K / 4 + 31) / 32 * 32 + 32)), 0, s, pdl, a, out0, out1);
}

}  // namespace strata::cuda::sm120_v3::streams
