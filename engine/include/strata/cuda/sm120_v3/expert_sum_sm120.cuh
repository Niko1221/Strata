#pragma once
// expert_sum_sm120.cuh — the sum over the experts of a token in the launch BEHIND the weight kernel, together with what follows it, for NVIDIA Blackwell.
//
// A weight launch that adds its experts up needs a fence, counters and a second read of all rows at its end. Behind it runs a small launch anyway that reads
// the sum once (norm, quantiser). This one takes the experts' rows instead and adds them up on the way:
//   out  = q( gamma * rms( sum over e of gate[e] * rows[e] ) )            for each of M tokens
//   out2 = q( f(in) )                                                      optional, in blocks of its own: an activation that is due at the same time
//
//   list_part(..., /*work=*/nullptr, rows, N, K, book)                     // joint_sm120.cuh with the rows [M * k][N] as result; the same with sum = false in xl
//   joint::SumNorm n{rows, gates, ids, gamma, N, k, M, eps};
//   joint::launch_sum_norm<std::int16_t, MyFunction>(n, {nullptr, q, meta}, hidden, {nullptr, hq, hmeta}, width, limit, stream, /*pdl=*/true);
//
// WHERE IT PAYS: on an RTX 5070 behind joint_sm120.cuh (5%, NemoChonk's shared up + experts w2, M = 1). On an RTX 5090 it loses 1 to 4%: leave the sum in the weight launch.
// With xl_sm120.cuh in front it has not been measured.
//
// Order of the additions: the list, starting from 0, like the sums of joint_sm120.cuh and xl_sm120.cuh; norm and quantiser as in glue::launch_rmsnorm(): same bits.
// gamma = nullptr: no norm. Entries with ids[e] < 0 are skipped, ids = nullptr: all are there. Entry m * k + r belongs to token m. An empty entry with a valid id
// (null pointer in the table) has no rows: do not use this launch then, or give it the gate 0 and clear its rows.
// PDL: everything is read after the wait. early_trigger: only if every later kernel waits before it reads what a kernel in front of this one wrote.
#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::joint {

struct SumNorm {
    const float* rows;        // [M * k][N], 16-byte aligned
    const float* gate;        // [M * k]
    const std::int32_t* ids;  // [M * k] or nullptr
    const float* gamma;       // [N] or nullptr
    int N, k, M;              // N: a multiple of 32, at most 4096; k at most 64
    float eps;
};
struct NoFunction {
    static constexpr int kInputs = 1;
    __device__ __forceinline__ static float apply(float x, float, float) { return x; }
};

namespace detail {

// Four values of the sum for token m. Eight loads under way at a time: one after the other they would cost k times the latency of the L2.
__device__ __forceinline__ float4 gated_sum4(const SumNorm& a, int m, int word, bool live) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (int r = 0; r < a.k; r += 8) {
        float4 x[8];
        float g[8];
        bool there[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = m * a.k + r + i;
            there[i] = live && r + i < a.k && (a.ids == nullptr || a.ids[r + i < a.k ? e : 0] >= 0);
            x[i] = glue::load4(a.rows, static_cast<std::size_t>(r + i < a.k ? e : 0) * static_cast<std::size_t>(a.N >> 2) + word, there[i]);
            g[i] = there[i] ? a.gate[e] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (there[i]) v = make_float4(__fmaf_rn(g[i], x[i].x, v.x), __fmaf_rn(g[i], x[i].y, v.y), __fmaf_rn(g[i], x[i].z, v.z), __fmaf_rn(g[i], x[i].w, v.w));
        }
    }
    return v;
}

// Blocks 0 .. M - 1: one token each. The others: the activation.
template <class F, typename Q>
__global__ void sum_norm_kernel(SumNorm a, glue::Out<Q> out, const float* in, glue::Out<Q> out2, int width, float limit, bool early) {
    __shared__ float chunk[glue::kMaxChunks];
    if (early) pdl_trigger();
    if (threadIdx.x < 32 && !early) pdl_wait_fence_trigger();
    else pdl_wait();
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block < a.M) {
        const int words = a.N >> 2;
        const bool live = t < words;
        float4 v[1] = {gated_sum4(a, block, t, live)};
        if (a.gamma != nullptr) {
            const float r = glue::inverse_rms<1>(v, chunk, (a.N + 127) >> 7, a.N, a.eps);
            v[0] = glue::scale4(v[0], r, glue::load4(a.gamma, t, live));
        }
        glue::emit4<Q>(out, static_cast<std::size_t>(block) * words + t, v[0], live);
        return;
    }
    const int words = a.M * (width >> 2), w = (block - a.M) * static_cast<int>(blockDim.x) + t;  // rows of `width`, a multiple of 32
    const bool live = w < words;
    float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q = p;
    if constexpr (F::kInputs == 2) {  // rows of two halves
        const int half = width >> 2;
        int m = 0;
#pragma unroll 1
        while ((m + 1) * half <= w && m + 1 < a.M) ++m;
        p = glue::load4(in, static_cast<std::size_t>(w) + m * half, live);
        q = glue::load4(in, static_cast<std::size_t>(w) + (m + 1) * half, live);
    } else {
        p = glue::load4(in, w, live);
    }
    glue::emit4<Q>(out2, w, make_float4(F::apply(p.x, q.x, limit), F::apply(p.y, q.y, limit), F::apply(p.z, q.z, limit), F::apply(p.w, q.w, limit)), live);
}

}  // namespace detail

// F: a function as in glue::launch_activation(), applied to in [M][F::kInputs * width]; in = nullptr: only the sum.
template <typename Q, class F = NoFunction>
inline cudaError_t launch_sum_norm(const SumNorm& a, const glue::Out<Q>& out, const float* in, const glue::Out<Q>& out2, int width, float limit, cudaStream_t stream, bool pdl, bool early_trigger = false) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (!glue::row_ok(a.N) || a.N > 4096 || a.k < 1 || a.k > 64 || a.M < 1 || bad(a.rows) || !a.gate || (a.gamma && bad(a.gamma)) || (in && (bad(in) || !glue::row_ok(width)))) return cudaErrorInvalidValue;
    const int row = (a.N / 4 + 31) / 32 * 32, threads = row > 256 ? row : 256;
    const unsigned blocks = static_cast<unsigned>(a.M) + (in ? glue::pieces(a.M * (width / 4), threads) : 0u);
    return sm120_v3::launch(detail::sum_norm_kernel<F, Q>, dim3(blocks), dim3(static_cast<unsigned>(threads)), 0, stream, pdl, a, out, in, out2, width, limit, early_trigger);
}

}  // namespace strata::cuda::sm120_v3::joint