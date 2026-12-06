// src/mimo2/mimo2_kernels.cu - the W2/W3 device kernels (see mimo2_kernels.cuh).  The numerics are the CPU
// reference's: F32 accumulate, the softmax's max subtraction over the row (the sink column included), the
// router's +1e-20 denominator.  One block a (query, head) in the attention; the expert GEMMs are ds4_iq's.
#include "mimo2_kernels.cuh"

#include <math_constants.h>

namespace strata::mimo2::kern {

namespace {

// ---- partial RoPE: one block a row (a head's row of the q or k section), one thread a half-pair
__global__ void rope_partial_k(float* __restrict__ rows, int hd, int rope_dims, const float* __restrict__ inv_freq,
                               int pos0) {
    const int row = blockIdx.x;
    float* h = rows + (size_t) row * hd;
    const int i = threadIdx.x;
    if (i < rope_dims / 2) {
        const float ang = (float) (pos0 + row) * inv_freq[i];
        const float cs = __cosf(ang), sn = __sinf(ang);
        const float a = h[i], b = h[i + rope_dims / 2];
        h[i] = a * cs - b * sn;
        h[i + rope_dims / 2] = a * sn + b * cs;
    }
}

// ---- GQA window attention: one block a (query, head); the scores over the visible span in shared, the softmax
// with the sink column, the V accumulation by dv-strided threads.  The ring reads slot = position % window.
constexpr int kAttnThreads = 128;
constexpr int kMaxWindow = 256;   // scores a block holds (window + 1)

__global__ void attention_k(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                            const float* __restrict__ sinks, float* __restrict__ out, int pos0, int n_head,
                            int kv_heads, int dk, int dv, bool ring, int window, float scale) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int pos = pos0 + t;
    const int kvh = h / (n_head / kv_heads);
    const float* qh = q + ((size_t) t * n_head + h) * dk;
    const bool has_sink = sinks != nullptr;
    const int lo = ring ? max(0, pos - window + 1) : 0;
    const int n_vis = pos - lo + 1;
    const int n_col = n_vis + (has_sink ? 1 : 0);

    __shared__ float sc[kMaxWindow];
    __shared__ float mx, z;

    for (int j = threadIdx.x; j < n_vis; j += kAttnThreads) {
        const int src = ring ? (lo + j) % window : lo + j;
        const float* kh = kc + ((size_t) src * kv_heads + kvh) * dk;
        float acc = 0.0f;
        for (int d = 0; d < dk; ++d) acc += qh[d] * kh[d];
        sc[j] = acc * scale;
    }
    if (has_sink && threadIdx.x == 0) sc[n_vis] = sinks[h];
    __syncthreads();
    // the row max and the sum (the sink column included), one pass a warp-width sweep
    if (threadIdx.x == 0) {
        float m = -CUDART_INF_F;
        for (int j = 0; j < n_col; ++j) m = fmaxf(m, sc[j]);
        mx = m;
        float sum = 0.0f;
        for (int j = 0; j < n_col; ++j) {
            sc[j] = __expf(sc[j] - m);
            sum += sc[j];
        }
        z = sum;
    }
    __syncthreads();
    const float inv_z = 1.0f / z;

    float* oh = out + ((size_t) t * n_head + h) * dv;
    for (int d = threadIdx.x; d < dv; d += kAttnThreads) {
        float acc = 0.0f;
        for (int j = 0; j < n_vis; ++j) {
            const int src = ring ? (lo + j) % window : lo + j;
            acc += sc[j] * inv_z * vc[((size_t) src * kv_heads + kvh) * dv + d];
        }
        oh[d] = acc;   // the sink's probability is dropped: it only renormalised the window's mass
    }
}

// ---- the router: one block a token; sigmoid, the biased top-k (the selection's tie goes to the lower expert,
// the CPU reference's), the norm_topk_prob weights of the bare scores
__global__ void route_topk_k(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ out_idx,
                             float* __restrict__ out_w, int n_expert, int top_k, float routed_scale,
                             bool norm_topk) {
    const int t = blockIdx.x;
    const float* lr = logits + (size_t) t * n_expert;
    extern __shared__ float sh[];   // [n_expert] scores then [top_k] weights
    float* s = sh;
    float* w = sh + n_expert;

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x)
        s[e] = 1.0f / (1.0f + __expf(-lr[e]));
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int m = 0; m < top_k; ++m) {
            int best = -1;
            float bv = -CUDART_INF_F;
            for (int e = 0; e < n_expert; ++e) {
                bool taken = false;
                for (int u = 0; u < m; ++u) taken = taken || out_idx[(size_t) t * top_k + u] == e;
                if (taken) continue;
                const float v = s[e] + (bias ? bias[e] : 0.0f);
                if (v > bv) {
                    bv = v;
                    best = e;
                }
            }
            out_idx[(size_t) t * top_k + m] = best;
            w[m] = s[best];
        }
        if (norm_topk) {
            float sum = 1e-20f;
            for (int m = 0; m < top_k; ++m) sum += w[m];
            for (int m = 0; m < top_k; ++m) w[m] /= sum;
        }
        for (int m = 0; m < top_k; ++m) out_w[(size_t) t * top_k + m] = w[m] * routed_scale;
    }
}

}  // namespace

void rope_partial(float* rows, int rows_here, int hd, int rope_dims, const float* inv_freq, int pos0,
                  cudaStream_t s) {
    if (rows_here <= 0) return;
    rope_partial_k<<<rows_here, rope_dims / 2, 0, s>>>(rows, hd, rope_dims, inv_freq, pos0);
}

void attention(const float* q, const float* kc, const float* vc, const float* sinks, float* out, int t, int pos0,
               int n_head, int kv_heads, int dk, int dv, bool ring, int window, float scale, cudaStream_t s) {
    if (t <= 0) return;
    const dim3 grid(t, n_head);
    attention_k<<<grid, kAttnThreads, 0, s>>>(q, kc, vc, sinks, out, pos0, n_head, kv_heads, dk, dv, ring, window,
                                              scale);
}

void route_topk(const float* logits, const float* bias, int* out_idx, float* out_w, int t, int n_expert,
                int top_k, float routed_scale, bool norm_topk, cudaStream_t s) {
    if (t <= 0) return;
    const size_t sh = (size_t) (n_expert + top_k) * sizeof(float);
    route_topk_k<<<t, 128, sh, s>>>(logits, bias, out_idx, out_w, n_expert, top_k, routed_scale, norm_topk);
}

}  // namespace strata::mimo2::kern
