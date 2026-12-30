#pragma once
// ngram_hy41_sm120.cuh — the n-gram ("engram") layers 1, 11, 21 and 31 of Hy4.1 on NVIDIA Blackwell. Each runs in front of the attention of its layer.
//
//   1. launch_fetch()     ngram_fetch_sm120.cuh, once per step for all four layers: 64 rows of 96 values, normalised, times engram_lookup_norm
//                         (FetchArgs::row_norm = [4][16][96]); by_layer = true gives e[4][M][1536]
//   2. dense::launch()    y = engram_kv e: 15360 x 1536, BF16 or Q8_0, FP32 activations.     per layer, x = e + layer * M * 1536
//   3. launch_mix()       bias, norms, gates and the sum.                                    per layer
//
// EQUATIONS (streams i = 0..3 of 3072 values, n(v) = v / sqrt(mean(v^2) + eps), y' = y + engram_kv_b = [key_0 .. key_3 | value])
//   d = sum(engram_gate_i * n(key_i) * n(X_i)) / sqrt(3072)     g = sigmoid(sign(d) sqrt(max(|d|, 1e-6)))
//   v = engram_pre_gamma * n(value)                             X_i += (g + engram_hc_scale_i) * v
// Tokens whose id is in `skip` (padding, image, video) change nothing. There is no state, so rejected draft tokens need no action.
// Rows from a host thread can fail: read WITH THE HOST THREAD in ngram_fetch_sm120.cuh.
// Checked with the real weights, table and token map on real residual streams against the lab's PyTorch model, positions 400, 1024 and 3072, M = 1, 4 and 8.
// eps = 2^-23 = 1.2e-7, the machine epsilon of FP32, for all four norms: PyTorch's RMSNorm without an explicit eps, as the authors use it (settled by the lab's
// reference model, which agrees with the authors' public class). It is the default of MixArgs::eps; give FetchArgs::eps = kEps for the rows.

#include "dense_sm120.cuh"
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::ngram::hy41 {

constexpr int kStreams = 4, kDim = 3072, kWide = kStreams * kDim, kProduct = kWide + kDim, kRow = 1536, kLayers = 4;
constexpr float kEps = 1.1920929e-07f;  // 2^-23, see above

struct MixArgs {
    const float* y;            // [M][15360]
    const float* bias;         // engram_kv_b [5][3072]
    const float* x;            // [M][4][3072]
    float* x_out;              // may be x itself
    const float* gate;         // [4][3072]
    const float* hc_scale;     // [4][3072]
    const float* pre_gamma;    // [3072]
    const std::int32_t* step;    // the step state; with `tokens`, word 0 is the position of row 0
    const std::int32_t* tokens;  // nullptr: ids from the window of the step state (M <= 8)
    std::int32_t skip[4];        // -1: unused
    float eps = kEps;
    int M;
    bool pdl;
};

// Setting for step 2 with BF16 weights.
inline dense::Config product_config(const Card& card, int M) {
    dense::Config c = dense::default_config<ActF32>(card, dense::Fmt::BF16, M, kProduct, kRow);
    if (card.tier == Tier::BW_BIG && M == 1) {  // measured inside the chain on an RTX 5090: 4% faster there than the general rule
        c.plain = true;
        c.warps = 16;
        c.split = c.fat_rows = c.lane_rows = 1;
        c.ahead = 2;
        c.max_ctas = 0;
    }
    return c;
}

// Grid: x = stream, y = token. 768 threads with four neighbouring channels each.
template <int = 0>
__global__ void mix_kernel(MixArgs a) {
    __shared__ float part[4][24];
    const int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    // Warp 0 triggers before it loads anything. The others load the weights, which no kernel writes, while they wait.
    float4 kb, vb, w, h, p;
    const auto constants = [&] {
        kb = reinterpret_cast<const float4*>(a.bias + s * kDim)[t];
        vb = reinterpret_cast<const float4*>(a.bias + kWide)[t];
        w = reinterpret_cast<const float4*>(a.gate + s * kDim)[t];
        h = reinterpret_cast<const float4*>(a.hc_scale + s * kDim)[t];
        p = reinterpret_cast<const float4*>(a.pre_gamma)[t];
    };
    if (!a.pdl) pdl_trigger();
    if (t >= 32) constants();
    if (t < 32 && a.pdl) pdl_wait_fence_trigger();
    else pdl_wait();
    if (t < 32) constants();
    const std::int32_t id = a.tokens ? a.tokens[a.step[0] + m] : a.step[12 + m];
    const bool skipped = id == a.skip[0] || id == a.skip[1] || id == a.skip[2] || id == a.skip[3];
    if (skipped && a.x == a.x_out) return;
    const float* y = a.y + static_cast<std::size_t>(m) * kProduct;
    const std::size_t at = (static_cast<std::size_t>(m) * kStreams + s) * kDim;
    const float4 k0 = reinterpret_cast<const float4*>(y + s * kDim)[t];
    const float4 v0 = reinterpret_cast<const float4*>(y + kWide)[t];
    const float4 x = reinterpret_cast<const float4*>(a.x + at)[t];
    const float4 k = make_float4(k0.x + kb.x, k0.y + kb.y, k0.z + kb.z, k0.w + kb.w), v = make_float4(v0.x + vb.x, v0.y + vb.y, v0.z + vb.z, v0.w + vb.w);
    float sum[4] = {k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w, x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w,
                    k.x * x.x * w.x + k.y * x.y * w.y + k.z * x.z * w.z + k.w * x.w * w.w, v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[i] += __shfl_down_sync(0xFFFFFFFFu, sum[i], o);
        if ((t & 31) == 0) part[i][t >> 5] = sum[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 24; ++j) sum[i] += part[i][j];
    }
    constexpr float kMean = 1.0f / kDim;
    const float d = sum[2] / (sqrtf(sum[0] * kMean + a.eps) * sqrtf(sum[1] * kMean + a.eps)) * 0.018042195912175804f;  // 1 / sqrt(3072)
    const float root = sqrtf(fmaxf(fabsf(d), 1e-6f)), signed_root = d > 0.0f ? root : d < 0.0f ? -root : 0.0f;
    const float g = 1.0f / (1.0f + expf(-signed_root)), r = 1.0f / sqrtf(sum[3] * kMean + a.eps);
    const float4 out = make_float4(x.x + (g + h.x) * (p.x * (v.x * r)), x.y + (g + h.y) * (p.y * (v.y * r)), x.z + (g + h.z) * (p.z * (v.z * r)), x.w + (g + h.w) * (p.w * (v.w * r)));
    reinterpret_cast<float4*>(a.x_out + at)[t] = skipped ? x : out;  // x + 0 would turn -0 into +0
}

inline cudaError_t launch_mix(MixArgs a, cudaStream_t s, bool pdl) {
    if (a.M < 1 || !a.y || !a.x || !a.x_out || !a.step || (!a.tokens && a.M > 8)) return cudaErrorInvalidValue;
    a.pdl = pdl;
    return launch(mix_kernel<>, dim3(kStreams, a.M), dim3(kDim / 4), 0, s, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::ngram::hy41
