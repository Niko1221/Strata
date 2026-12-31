#pragma once
// ngram_qwen4_sm120.cuh — the n-gram layer of Qwen4 (block 1, in front of the attention) on NVIDIA Blackwell.
//
//   1. launch_fetch()     ngram_fetch_sm120.cuh: hash, table rows -> e[M][2048].             needs only the token ids
//   2. dense::launch()    p = W e, W = ple_key (8192 rows) followed by ple_value (2048 rows).  needs only e
//   3. launch_mix()       everything else: norms, gate, convolution over t, t-3, t-6, t-9, sum. needs p and the residual streams
// Steps 1 and 2 do not depend on the residual streams: capture them as a branch beside block 0.
//
// EQUATIONS (streams s = 0..3 of 2048 values, rms(x) = sqrt(mean(x^2) + eps))
//   K = P / rms(P) * nk    Q = H / rms(H) * nq    g = K.Q / sqrt(2048)    a = sigmoid(sign(g) sqrt(max(|g|, 1e-6)))
//   A = a V    B = A / rms(A) * nb    H' = H + A + silu(w0 B[t-9] + w1 B[t-6] + w2 B[t-3] + w3 B[t])
// B of a token is one number per stream times V times nb, so only V and four numbers are kept per token: 8 KB instead of 32 KB. prepare() folds the
// weights: kq = nk nq and cw = w nb.
//
// STATE: a ring of 32 tokens, indexed by absolute position. A row counts once the position in the step state has moved past it, so rejected draft
// tokens need no action: the next step overwrites them. M + 9 <= 32 for steps, any advance from 0 to M.
// PROMPT BLOCKS (M > 8) write the ring in a second small kernel, and only the last 9 rows that count. So the kernel has to know how many count: all M (then
// the next position must be pos + M), or the first *valid rows, if the block is only partly filled (then the next position must be pos + *valid).
// A block that is followed by any other position gives wrong tokens afterwards, without an error.
// FAULTS: give MixArgs::fault = RowServer::fault_word() if rows come from the host thread (ngram_fetch_sm120.cuh, WITH THE HOST THREAD). After a fault the ring
// is not written, so it still holds the 9 tokens in front of the first bad step, and running that step again gives the right result.
// TEXT ONLY: the file names an image token (ple.image_token_id 248056), but the fact sheet does not say what the layer does with it. It is hashed like any other.
// USAGE  MixArgs a{...}; launch_mix(a, stream, pdl);   h_out must be another buffer than h: rows of one launch read the streams of earlier rows.

#include "dense_sm120.cuh"
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::ngram::qwen4 {

constexpr int kStreams = 4, kDim = 2048, kWide = kStreams * kDim, kProduct = kWide + kDim;
constexpr int kRing = 32, kTaps = 4, kStride = 3;
constexpr int kMaxStep = 8;  // more rows than this are a prompt block

struct MixArgs {
    const float* p;            // [M][10240]: key product, then value product
    const float* h;            // [M][4][2048]
    float* h_out;              // the same shape, another buffer
    const float* kq;           // [4][2048] = norm_key * norm_query
    const float* cw;           // [4][2048][4] = conv weight * norm_conv, oldest tap first
    float* ring_v;             // [32][2048]
    float* ring_c;             // [32][4]
    float* coef;               // [M][4], only for M > 8
    const std::int32_t* step;  // word 0: position of row 0
    const std::int32_t* valid; // only for M > 8, device memory: rows of the block that count, 0 .. M. nullptr: all M
    const std::uint32_t* fault;  // device memory: not 0 = leave the ring alone. nullptr: rows never come from a host thread
    float eps;
    int M;
    bool pdl;
};

// Setting for step 2 (10240 x 2048, BF16, FP32 activations). Fastest of about 80 settings on an RTX 5090 (big) and an RTX 5070 (small), in PDL chains.
inline dense::Config product_config(const Card& card, int M) {
    dense::Config c;
    c.fmt = dense::Fmt::BF16;
    c.plain = true;
    c.warps = card.tier != Tier::BW_SMALL && M > 1 ? 8 : 4;
    if (card.tier == Tier::BW_SMALL) {
        c.split = M == 8 ? 2 : 4;
        c.fat_rows = M == 8 ? 4 : 2;  // M = 1, 4: 39 and 62 registers. M = 8: 154, because the best setting within 64 is 5.6% slower on an RTX 5070
        c.ahead = 1;
    } else {
        c.split = M == 4 ? 1 : 2;
        c.fat_rows = M == 1 ? 2 : 4;
        c.ahead = 2;
        if (M == 8) {  // the main loop of dense_sm120.cuh, up to 4% faster in the chain than the plain one
            c.plain = false;
            c.warps = 4;
            c.split = 1;
        }
    }
    return c;
}

// Folds the weights of the file (GGUF form: norms already contain the 1 +) into what the kernel reads. conv: [4][2048][4], tap 0 is the oldest token.
inline void prepare(const float* norm_key, const float* norm_query, const float* norm_conv, const float* conv, float* kq, float* cw) {
    for (int i = 0; i < kWide; ++i) {
        kq[i] = norm_key[i] * norm_query[i];
        for (int k = 0; k < kTaps; ++k) cw[i * kTaps + k] = conv[i * kTaps + k] * norm_conv[i];
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Grid: x = stream, y = token. 512 threads with four neighbouring channels each.
template <int = 0>
__global__ void mix_kernel(MixArgs a) {
    __shared__ float part[kTaps][4][16];
    const int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    // Warp 0 triggers before it loads anything. The others load the weights, which no kernel writes, while they wait.
    float4 w, cw[4];
    const auto constants = [&] {
        w = reinterpret_cast<const float4*>(a.kq + s * kDim)[t];
#pragma unroll
        for (int i = 0; i < 4; ++i) cw[i] = reinterpret_cast<const float4*>(a.cw + s * kDim * kTaps)[4 * t + i];
    };
    if (!a.pdl) pdl_trigger();
    if (warp != 0) constants();
    if (warp == 0 && a.pdl) pdl_wait_fence_trigger();
    else pdl_wait();
    if (warp == 0) constants();
    const std::int32_t pos = a.step[0];

    // Token m - 3k: its V, and the factor c between V * nb and B. Rows of this launch are worked out here, older ones come from the ring.
    float4 v[kTaps];
    float c[kTaps], gate = 0.0f;
#pragma unroll
    for (int k = 0; k < kTaps; ++k) {
        const int r = m - kStride * k;
        v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        c[k] = 0.0f;
        if (r >= 0) {
            const float* row = a.p + static_cast<std::size_t>(r) * kProduct;
            const float4 p = reinterpret_cast<const float4*>(row + s * kDim)[t], h = reinterpret_cast<const float4*>(a.h + (static_cast<std::size_t>(r) * kStreams + s) * kDim)[t];
            v[k] = reinterpret_cast<const float4*>(row + kWide)[t];
            float sum[4] = {p.x * p.x + p.y * p.y + p.z * p.z + p.w * p.w, h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w,
                            p.x * h.x * w.x + p.y * h.y * w.y + p.z * h.z * w.z + p.w * h.w * w.w, v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum[i] += __shfl_down_sync(0xFFFFFFFFu, sum[i], o);
                if (lane == 0) part[k][i][warp] = sum[i];
            }
        } else if (pos + r >= 0) {
            const int at = (pos + r) & (kRing - 1);
            v[k] = reinterpret_cast<const float4*>(a.ring_v + at * kDim)[t];
            c[k] = a.ring_c[at * kStreams + s];
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kTaps; ++k) {
        if (m - kStride * k < 0) continue;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 16; ++j) sum[i] += part[k][i][j];
        constexpr float kMean = 1.0f / kDim;
        const float g = sum[2] / (sqrtf(sum[0] * kMean + a.eps) * sqrtf(sum[1] * kMean + a.eps)) * 0.02209708691207961f;  // 1 / sqrt(2048)
        const float root = sqrtf(fmaxf(fabsf(g), 1e-6f)), act = sigmoid(g > 0.0f ? root : g < 0.0f ? -root : 0.0f);
        c[k] = act / sqrtf(act * act * (sum[3] * kMean) + a.eps);
        if (k == 0) gate = act;
    }

    const float4 h = reinterpret_cast<const float4*>(a.h + (static_cast<std::size_t>(m) * kStreams + s) * kDim)[t];
    const float b[4][4] = {{c[3] * v[3].x, c[2] * v[2].x, c[1] * v[1].x, c[0] * v[0].x}, {c[3] * v[3].y, c[2] * v[2].y, c[1] * v[1].y, c[0] * v[0].y},
                           {c[3] * v[3].z, c[2] * v[2].z, c[1] * v[1].z, c[0] * v[0].z}, {c[3] * v[3].w, c[2] * v[2].w, c[1] * v[1].w, c[0] * v[0].w}};
    const float x[4] = {h.x, h.y, h.z, h.w}, u[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
    float out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float y = cw[i].x * b[i][0] + cw[i].y * b[i][1] + cw[i].z * b[i][2] + cw[i].w * b[i][3];
        out[i] = x[i] + (gate * u[i] + y * sigmoid(y));
    }
    reinterpret_cast<float4*>(a.h_out + (static_cast<std::size_t>(m) * kStreams + s) * kDim)[t] = make_float4(out[0], out[1], out[2], out[3]);
    if (a.M <= kMaxStep) {
        if (a.fault && *a.fault != 0) return;
        const int at = (pos + m) & (kRing - 1);
        if (s == 0) reinterpret_cast<float4*>(a.ring_v + at * kDim)[t] = v[0];
        if (t == 0) a.ring_c[at * kStreams + s] = c[0];
    } else if (t == 0) {
        a.coef[m * kStreams + s] = c[0];
    }
}

// Prompt blocks: the last 9 tokens that count into the ring, once no block of mix_kernel reads it any more. If fewer count, the ring already holds the older ones.
template <int = 0>
__global__ void keep_kernel(MixArgs a) {
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    if (a.fault && *a.fault != 0) return;
    const int count = a.valid ? min(max(*a.valid, 0), a.M) : a.M;
    const int m = count - 1 - static_cast<int>(blockIdx.x), t = threadIdx.x, at = (a.step[0] + m) & (kRing - 1);
    if (m < 0) return;
    reinterpret_cast<float4*>(a.ring_v + at * kDim)[t] = reinterpret_cast<const float4*>(a.p + static_cast<std::size_t>(m) * kProduct + kWide)[t];
    if (t < kStreams) a.ring_c[at * kStreams + t] = a.coef[m * kStreams + t];
}

inline cudaError_t launch_mix(MixArgs a, cudaStream_t s, bool pdl) {
    if (a.M < 1 || !a.p || !a.h || !a.h_out || a.h == a.h_out || (a.M > kMaxStep && !a.coef) || (a.M <= kMaxStep && a.valid)) return cudaErrorInvalidValue;
    a.pdl = pdl;
    const cudaError_t e = launch(mix_kernel<>, dim3(kStreams, a.M), dim3(kDim / 4), 0, s, pdl, a);
    if (e != cudaSuccess || a.M <= kMaxStep) return e;
    return launch(keep_kernel<>, dim3((kTaps - 1) * kStride), dim3(kDim / 4), 0, s, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::ngram::qwen4
