// src/ling32/ling32_layers.cu - the layer kernels of Ling-3.2-Air: KDA (conv + L2 + the delta-rule recurrence with a per-channel decay vector),
// absorbed MLA (latent KV cache, pair-interleaved RoPE, absorbed attention), the ALF-LB router (also the lookahead ranking), SwiGLU with the
// per-layer clamp, and the routed-expert GEMVs.  The maths is the upstream modeling file's (BailingMoeV3*) and fla's KDA kernels.
#include "ling32_dev.cuh"
#include "strata/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// AMD only (kda_chunk_seq2_kernel): an empty asm that takes and returns the values, so the instructions that use them cannot be scheduled ahead of it
#if defined(STRATA_USE_HIP)
#define L32_DEP_BARRIER(a, b, c, d, e) asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e))
#else
#define L32_DEP_BARRIER(a, b, c, d, e) ((void)0)
#endif

namespace strata::ling32::gpu {
namespace {

using namespace dev;

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
// sm: >= 33 floats.  Every thread of the block must call; all get the sum.
__device__ float block_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : 0.0f;
        r = warp_sum(r);
        if (lane == 0) sm[32] = r;
    }
    __syncthreads();
    return sm[32];
}
__device__ float block_max(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : -FLT_MAX;
        r = warp_max(r);
        if (lane == 0) sm[32] = r;
    }
    __syncthreads();
    return sm[32];
}

// ============================================================================================ KDA
// conv(4 taps, the current token on the LAST tap) + SiLU for q, k, v; headwise L2 norm of q and k (x * rsqrt(sum x^2 + 1e-6)), q also * hd^-0.5.
// grid (N, H), block hd.  hist [3][C][3] holds the previous 3 raw projection values (oldest first) of q, k, v.
__global__ void kda_prep_kernel(const float* __restrict__ proj, int ps, const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ vw,
                                const float* __restrict__ hist, float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vc, int H, int hd) {
    const int t = blockIdx.x, h = blockIdx.y, C = H * hd, c = h * hd + threadIdx.x;
    __shared__ float sm[40];
    float y[3];
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t - 3 + j;
            const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
            acc += w[j] * x;
        }
        y[which] = siluf(acc);
    }
    const float qs = block_sum(y[0] * y[0], sm), ks = block_sum(y[1] * y[1], sm);
    const size_t o = static_cast<size_t>(t) * C + c;
    qn[o] = y[0] * (1.0f / sqrtf(qs + 1e-6f)) * rsqrtf(static_cast<float>(hd));
    kn[o] = y[1] * (1.0f / sqrtf(ks + 1e-6f));
    vc[o] = y[2];
}

// new history = the last 3 raw values of the sequence [old hist, batch]; each thread owns its own (which, channel) entries
__global__ void kda_hist_kernel(const float* __restrict__ proj, int ps, float* __restrict__ hist, int N, int C, float* __restrict__ ext, int ext_len) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, which = blockIdx.y;
    if (c >= C) return;
    float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
    const float old[3] = {hp[0], hp[1], hp[2]};
    if (ext) {   // speculative verify: the raw sequence [old history, the N rows], so that any accepted prefix can rebuild its history
        float* e = ext + (static_cast<size_t>(which) * C + c) * ext_len;
        e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
        for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
    }
    float nw[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = N - 3 + j;  // raw index in the batch, or negative: into the old history
        nw[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
    }
    hp[0] = nw[0]; hp[1] = nw[1]; hp[2] = nw[2];
}

// the recurrence: per head, thread v owns column v of S[h][d][v] in registers for the whole batch.
//   S *= exp(g)[d];  pred = k^T S;  S += k (beta (v - pred))^T;  o = q^T S;  y = RMSNorm(o) * o_norm * sigmoid(g_proj)
// The sequential KDA step with the causal conv / SiLU / L2 norm of kda_prep and the conv-history update folded in (one launch instead of three; the arithmetic is the same).
template <int HD>
__global__ void __launch_bounds__(HD) kda_step_fused_kernel(float* __restrict__ S, const float* __restrict__ proj, int ps, const float* __restrict__ qw, const float* __restrict__ kw,
                                                            const float* __restrict__ vw, float* __restrict__ hist, const float* __restrict__ beta_raw, const float* __restrict__ A_log,
                                                            const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound, float eps, float* __restrict__ out, int N, int H,
                                                            float* __restrict__ snap, float* __restrict__ ext, int ext_len, const float* __restrict__ bw, const float* __restrict__ hv, int Dm) {
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD, c = h * HD + v;
    __shared__ float sk[HD], sq[HD], sg[HD];
    __shared__ float sm[40];
    __shared__ float sbeta;
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int t = 0; t < N; ++t) {
        if (bw && v < 32) {   // this head's beta logit of token t = row h of b_proj . h_t, in the arithmetic of gemv_f32_kernel (warp 0: float4 per lane, ascending, butterfly); the barriers of block_sum below order it
            const float4* wr = reinterpret_cast<const float4*>(bw + static_cast<size_t>(h) * Dm);
            const float4* xr = reinterpret_cast<const float4*>(hv + static_cast<size_t>(t) * Dm);
            float acc = 0.0f;
            for (int i = v; i < (Dm >> 2); i += 32) {
                const float4 w = wr[i];
                const float4 xv = xr[i];
                acc += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (v == 0) sbeta = acc;
        }
        float y[3];
#pragma unroll
        for (int which = 0; which < 3; ++which) {
            const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
                acc += w[j] * x;
            }
            y[which] = siluf(acc);
        }
        const float qs = block_sum(y[0] * y[0], sm), ks = block_sum(y[1] * y[1], sm);
        sq[v] = y[0] * (1.0f / sqrtf(qs + 1e-6f)) * rsqrtf(static_cast<float>(HD));
        sk[v] = y[1] * (1.0f / sqrtf(ks + 1e-6f));
        sg[v] = expf(lower_bound * sigmoidf(a_exp * (proj[static_cast<size_t>(t) * ps + 3 * C + c] + dt_bias[c])));
        __syncthreads();
        const float beta = sigmoidf(bw ? sbeta : beta_raw[static_cast<size_t>(t) * H + h]);
        const float vt = y[2];
        float pred = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] *= sg[d];
            pred += sk[d] * s[d];
        }
        const float delta = beta * (vt - pred);
        float o = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] += sk[d] * delta;
            o += sq[d] * s[d];
        }
        if (snap && t < N - 1) {   // speculative verify: S after token t
            float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
        }
        const float ss = block_sum(o * o, sm);
        const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
        out[static_cast<size_t>(t) * C + c] = o * r * o_norm[v] * sigmoidf(proj[static_cast<size_t>(t) * ps + 4 * C + c]);
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
    // conv history: the last 3 raw projections of this channel (only this thread reads and writes them)
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
        const float old[3] = {hp[0], hp[1], hp[2]};
        if (ext) {   // speculative verify: the raw sequence [old history, the N rows] (any accepted prefix rebuilds its history from it)
            float* e = ext + (static_cast<size_t>(which) * C + c) * ext_len;
            e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
            for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = N - 3 + j;
            hp[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
        }
    }
}

template <int HD>
__global__ void __launch_bounds__(HD) kda_step_kernel(float* __restrict__ S, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vc,
                                                      const float* __restrict__ f_raw, int fs, const float* __restrict__ g_raw, int gs, const float* __restrict__ beta_raw,
                                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound,
                                                      float eps, float* __restrict__ out, int N, int H, float* __restrict__ snap) {
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD;
    __shared__ float sk[HD], sq[HD], sg[HD];
    __shared__ float sm[40];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int t = 0; t < N; ++t) {
        sk[v] = kn[static_cast<size_t>(t) * C + h * HD + v];
        sq[v] = qn[static_cast<size_t>(t) * C + h * HD + v];
        sg[v] = expf(lower_bound * sigmoidf(a_exp * (f_raw[static_cast<size_t>(t) * fs + h * HD + v] + dt_bias[h * HD + v])));
        __syncthreads();
        const float beta = sigmoidf(beta_raw[static_cast<size_t>(t) * H + h]);
        const float vt = vc[static_cast<size_t>(t) * C + h * HD + v];
        float pred = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] *= sg[d];
            pred += sk[d] * s[d];
        }
        const float delta = beta * (vt - pred);
        float o = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] += sk[d] * delta;
            o += sq[d] * s[d];
        }
        if (snap && t < N - 1) {   // speculative verify: S after token t (a rejected tail restores from here)
            float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
        }
        const float ss = block_sum(o * o, sm);
        const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
        out[static_cast<size_t>(t) * C + h * HD + v] = o * r * o_norm[v] * sigmoidf(g_raw[static_cast<size_t>(t) * gs + h * HD + v]);
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}


// The chunk-parallel (UT / WY) form of the same recurrence, float32, chunks of CH tokens: inside a chunk with G = cumsum(g) (every exponent below is <= 0)
//   A[t][i]  = sum_d k[t][d] k[i][d] e^(G[t][d] - G[i][d])           (i < t)       Aq[t][i] = the same with q[t] (i <= t)
//   U[t]     = beta[t] (v[t] - (k[t] e^G[t])^T S0 - sum_{i<t} A[t][i] U[i])
//   o[t]     = (q[t] e^G[t])^T S0 + sum_{i<=t} Aq[t][i] U[i]
//   S'       = e^G[last] S0 + sum_i (k[i] e^(G[last] - G[i])) U[i]^T
// The sequential recurrence of the kernel above accumulates fp32 rounding over thousands of tokens (each step feeds its error back through k^T S); this form rounds once
// per chunk, and the result tracks an exact (float64) recurrence far better on long prompts.  Same thread layout: thread v owns column v of S.
template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_kernel(float* __restrict__ S, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vc,
                                                       const float* __restrict__ f_raw, int fs, const float* __restrict__ g_raw, int gs, const float* __restrict__ beta_raw,
                                                       const float* __restrict__ A_log, const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound,
                                                       float eps, float* __restrict__ out, int N, int H) {
    constexpr int LD = HD + 1;  // row stride: odd, so a column of the [CH][HD] tiles hits distinct banks
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD;
    extern __shared__ float dyn[];
    float* k_s = dyn;
    float* q_s = k_s + CH * LD;
    float* G_s = q_s + CH * LD;
    float* kE_s = G_s + CH * LD;
    float* qE_s = kE_s + CH * LD;
    float* A_s = qE_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    __shared__ float red[40];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int s0 = 0; s0 < N; s0 += CH) {
        const int c = min(CH, N - s0);
        float run = 0.0f, vt[CH];
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            vt[t] = 0.0f;
            if (t < c) {
                const size_t tok = static_cast<size_t>(s0 + t);
                k_s[t * LD + v] = kn[tok * C + h * HD + v];
                q_s[t * LD + v] = qn[tok * C + h * HD + v];
                run += lower_bound * sigmoidf(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
                G_s[t * LD + v] = run;
                vt[t] = vc[tok * C + h * HD + v];
            }
        }
        if (v < c) b_s[v] = sigmoidf(beta_raw[static_cast<size_t>(s0 + v) * H + h]);
        __syncthreads();
        for (int p = v; p < c * c; p += HD) {
            const int t = p / c, i = p % c;
            if (i > t) continue;
            float a = 0.0f, aq = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float kk = k_s[i * LD + d] * expf(G_s[t * LD + d] - G_s[i * LD + d]);
                a += k_s[t * LD + d] * kk;
                aq += q_s[t * LD + d] * kk;
            }
            A_s[t * CH + i] = (i < t) ? a : 0.0f;
            Aq_s[t * CH + i] = aq;
        }
        __syncthreads();
        {
            const float Gl = G_s[(c - 1) * LD + v];
            eGl[v] = expf(Gl);
            for (int t = 0; t < c; ++t) {
                const float e = expf(G_s[t * LD + v]), kv = k_s[t * LD + v];
                kE_s[t * LD + v] = kv * e;
                qE_s[t * LD + v] = q_s[t * LD + v] * e;
                k_s[t * LD + v] = kv * expf(Gl - G_s[t * LD + v]);  // k e^(G_last - G_i), for the state update
            }
        }
        __syncthreads();
        float U[CH];
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            U[t] = 0.0f;
            if (t < c) {
                float acc = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; ++d) acc += kE_s[t * LD + d] * s[d];
                float sub = 0.0f;
#pragma unroll
                for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                const float bt = b_s[t];
                U[t] = bt * (vt[t] - acc) - bt * sub;
            }
        }
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            if (t < c) {  // uniform over the block
                float o = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; ++d) o += qE_s[t * LD + d] * s[d];
#pragma unroll
                for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                const float ss = block_sum(o * o, red);
                const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
                const size_t tok = static_cast<size_t>(s0 + t);
                out[tok * C + h * HD + v] = o * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
            }
        }
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            float acc = eGl[d] * s[d];
#pragma unroll
            for (int i = 0; i < CH; ++i)
                if (i < c) acc += k_s[i * LD + d] * U[i];
            s[d] = acc;
        }
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}

// ------------------------------------------------------------------------------------------------ chunk-parallel KDA in two kernels (same arithmetic as kda_chunk_kernel)
// Everything of a chunk that does not depend on the state S (the cumulative gate, the A / Aq matrices, the k e^G, q e^G and k e^(Gl - G) tiles, beta, e^Gl) is computed by one block per
// (head, chunk) and stored in a scratch buffer: 32 heads x (N / CH) blocks instead of 32 blocks.  The second kernel walks the chunks of a head in order: U, the outputs (the 32 row norms
// reduced together instead of one by one: the same warp_sum / cross-warp sum per row), and the state update.
template <int HD, int CH>
constexpr size_t kda_chunk_scr_floats() { return 3ull * CH * HD + 2ull * CH * CH + CH + HD; }

template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_pre_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ f_raw, int fs, const float* __restrict__ beta_raw,
                                                           const float* __restrict__ A_log, const float* __restrict__ dt_bias, float lower_bound, int N, int H, float* __restrict__ scr) {
    constexpr int LD = HD + 1;
    const int h = blockIdx.x, ci = blockIdx.y, v = threadIdx.x, C = H * HD;
    const int s0 = ci * CH, c = min(CH, N - s0);
    extern __shared__ float dyn[];
    float* k_s = dyn;
    float* q_s = k_s + CH * LD;
    float* G_s = q_s + CH * LD;
    float* kE_s = G_s + CH * LD;
    float* qE_s = kE_s + CH * LD;
    float* A_s = qE_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    const float a_exp = expf(A_log[h]);
    float run = 0.0f;
#pragma unroll
    for (int t = 0; t < CH; ++t) {
        if (t < c) {
            const size_t tok = static_cast<size_t>(s0 + t);
            k_s[t * LD + v] = kn[tok * C + h * HD + v];
            q_s[t * LD + v] = qn[tok * C + h * HD + v];
            run += lower_bound * sigmoidf(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
            G_s[t * LD + v] = run;
        }
    }
    if (v < c) b_s[v] = sigmoidf(beta_raw[static_cast<size_t>(s0 + v) * H + h]);
    __syncthreads();
    for (int p = v; p < c * c; p += HD) {
        const int t = p / c, i = p % c;
        if (i > t) continue;
        float a = 0.0f, aq = 0.0f;
        for (int d = 0; d < HD; ++d) {
            const float kk = k_s[i * LD + d] * expf(G_s[t * LD + d] - G_s[i * LD + d]);
            a += k_s[t * LD + d] * kk;
            aq += q_s[t * LD + d] * kk;
        }
        A_s[t * CH + i] = (i < t) ? a : 0.0f;
        Aq_s[t * CH + i] = aq;
    }
    __syncthreads();
    {
        const float Gl = G_s[(c - 1) * LD + v];
        eGl[v] = expf(Gl);
        for (int t = 0; t < c; ++t) {
            const float e = expf(G_s[t * LD + v]), kv = k_s[t * LD + v];
            kE_s[t * LD + v] = kv * e;
            qE_s[t * LD + v] = q_s[t * LD + v] * e;
            k_s[t * LD + v] = kv * expf(Gl - G_s[t * LD + v]);
        }
    }
    __syncthreads();
    float* dst = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
    for (int t = 0; t < c; ++t) {
        dst[t * HD + v] = kE_s[t * LD + v];
        dst[CH * HD + t * HD + v] = qE_s[t * LD + v];
        dst[2 * CH * HD + t * HD + v] = k_s[t * LD + v];
    }
    float* dA = dst + 3 * CH * HD;
    for (int p = v; p < c * CH; p += HD) {   // rows t < c of A and Aq (columns i <= t are the written ones)
        dA[p] = A_s[p];
        dA[CH * CH + p] = Aq_s[p];
    }
    float* dB = dA + 2 * CH * CH;
    if (v < c) dB[v] = b_s[v];
    dB[CH + v] = eGl[v];
}

template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_seq_kernel(float* __restrict__ S, const float* __restrict__ vc, const float* __restrict__ g_raw, int gs, const float* __restrict__ o_norm, float eps,
                                                           float* __restrict__ out, int N, int H, const float* __restrict__ scr) {
    constexpr int LD = HD + 1, NW = HD / 32;
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD, w = v >> 5, lane = v & 31;
    extern __shared__ float dyn[];
    float* kE_s = dyn;
    float* qE_s = kE_s + CH * LD;
    float* k_s = qE_s + CH * LD;
    float* vc_s = k_s + CH * LD;
    float* A_s = vc_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    __shared__ float parts[CH * NW], ssv[CH];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        const float* src = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                kE_s[t * LD + v] = src[t * HD + v];
                qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                vc_s[t * LD + v] = vc[static_cast<size_t>(s0 + t) * C + h * HD + v];
            }
        const float* sA = src + 3 * CH * HD;
        for (int p = v; p < c * CH; p += HD) {
            A_s[p] = sA[p];
            Aq_s[p] = sA[CH * CH + p];
        }
        const float* sB = sA + 2 * CH * CH;
        if (v < c) b_s[v] = sB[v];
        eGl[v] = sB[CH + v];
        __syncthreads();
        // U: the products k e^G . S of all rows are independent chains (each in the order d = 0 .. HD - 1): interleaved, then the short recurrence over the rows
        float U[CH];
        {
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) accd[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) accd[t] += kE_s[t * LD + d] * sd;   // rows t >= c hold stale tiles: their results are never used
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                U[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                    const float bt = b_s[t];
                    U[t] = bt * (vc_s[t * LD + v] - accd[t]) - bt * sub;
                }
            }
        }
        float O[CH];
        {
#pragma unroll
            for (int t = 0; t < CH; ++t) O[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) O[t] += qE_s[t * LD + d] * sd;
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                if (t < c) {
                    float o = O[t];
#pragma unroll
                    for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                    O[t] = o;
                    const float wsum = warp_sum(o * o);
                    if (lane == 0) parts[t * NW + w] = wsum;
                }
            }
        }
        __syncthreads();
        for (int t = w; t < c; t += NW) {   // the cross-warp sum of block_sum, per row
            float r = lane < NW ? parts[t * NW + lane] : 0.0f;
            r = warp_sum(r);
            if (lane == 0) ssv[t] = r;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                const float r = 1.0f / sqrtf(ssv[t] / static_cast<float>(HD) + eps);
                const size_t tok = static_cast<size_t>(s0 + t);
                out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
            }
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            float acc = eGl[d] * s[d];
#pragma unroll
            for (int i = 0; i < CH; ++i)
                if (i < c) acc += k_s[i * LD + d] * U[i];
            s[d] = acc;
        }
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}

// The same chunk walk with TWO threads per state column (256 threads per head): thread (v, hf) keeps the state rows d in [hf * HD / 2, (hf + 1) * HD / 2) of column v, i.e. 64 registers instead of 128.
// kda_chunk_seq_kernel needs more than the 256 VGPRs a wave can have on AMD and spills 3.3 KB per lane: the shared-memory tile reads (kE_s[t][d] for 8 rows and 128 columns, one dword at a time)
// were merged in pairs by the load optimizer, each pair with its own base address, and those address registers were hoisted out of the chunk loop.  Here the tiles have a row stride of 132
// floats and every read is one float4 (ds_load_b128, immediate offset), 4 consecutive columns d of one row.
// The arithmetic and its ORDER are unchanged: every sum over d keeps the order d = 0 .. HD - 1 (the first half accumulates d < HD / 2 from 0 and hands its partial sums to the second half through
// shared memory, which continues them), and the U recurrence, the norms and the state update are the same expressions.  The second half owns the row results (U, O) and writes the output; the
// state update runs on both halves.
template <int HD, int CH>
__global__ void __launch_bounds__(2 * HD) kda_chunk_seq2_kernel(float* __restrict__ S, const float* __restrict__ vc, const float* __restrict__ g_raw, int gs, const float* __restrict__ o_norm, float eps,
                                                                float* __restrict__ out, int N, int H, const float* __restrict__ scr) {
    static_assert(CH % 4 == 0 && HD % 8 == 0, "float4 tiles");
    // The two spots where a product pair meets a sum are written with explicit operations, so that the result does not depend on the compiler's contraction choice (two toolchains,
    // AMD clang 23 and 24, fused them differently and moved the long_4k golden KL from 1e-5 to 3e-4): U = fma(bt, x, -(bt sub)), and the first term of the state update fma(k0, U0, e s).
    // These are the choices that reproduce kda_chunk_seq_kernel bit for bit on both toolchains (nine variants were compared, fm3 of them).
    constexpr int LD = HD + 4, NW = HD / 32, HH = HD / 2;
    const int tid = threadIdx.x, v = tid & (HD - 1), hf = tid / HD, h = blockIdx.x, C = H * HD, w = v >> 5, lane = v & 31, wid = tid >> 5;
    extern __shared__ __align__(16) float dyn[];
    float* kE_s = dyn;
    float* qE_s = kE_s + CH * LD;
    float* k_s = qE_s + CH * LD;
    float* vc_s = k_s + CH * LD;
    float* A_s = vc_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    float* pacc = eGl + HD;     // [CH][HD] partial sums k e^G . S over d < HD / 2
    float* pO = pacc + CH * HD;   // [CH][HD] partial sums q e^G . S
    float* Ush = pO + CH * HD;    // [CH][HD] U of the chunk rows, for the state update of both halves
    __shared__ float parts[CH * NW], ssv[CH];
    float s[HH];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int j = 0; j < HH; ++j) s[j] = Sh[static_cast<size_t>(hf * HH + j) * HD + v];
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        const float* src = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
        if (hf == 0) {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    kE_s[t * LD + v] = src[t * HD + v];
                    qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                }
        } else {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                    vc_s[t * LD + v] = vc[static_cast<size_t>(s0 + t) * C + h * HD + v];
                }
            const float* sA = src + 3 * CH * HD;
            for (int p = v; p < c * CH; p += HD) {
                A_s[p] = sA[p];
                Aq_s[p] = sA[CH * CH + p];
            }
            const float* sB = sA + 2 * CH * CH;
            if (v < c) b_s[v] = sB[v];
            eGl[v] = sB[CH + v];
        }
        __syncthreads();
        float O[CH];
        float U[CH];
        if (hf == 0) {   // d = 0 .. HD / 2 - 1, from zero
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) { accd[t] = 0.0f; O[t] = 0.0f; }
#pragma unroll
            for (int tg = 0; tg < CH; tg += 2) {   // two rows at a time: fewer live tile registers (the chains of different rows are independent, so the order of every sum is unchanged)
#pragma unroll
                for (int d = 0; d < HH; d += 4) {
                    // the tile address of this step depends (through an empty asm) on the accumulators of the previous step: the reads cannot be hoisted ahead of it, which the scheduler
                    // otherwise does for the whole unrolled loop and spills
                    int dd = d;
                    L32_DEP_BARRIER(dd, accd[tg], accd[tg + 1], O[tg], O[tg + 1]);
#pragma unroll
                    for (int t = tg; t < tg + 2; ++t) {
                        const float4 ke = *reinterpret_cast<const float4*>(&kE_s[t * LD + dd]);
                        const float4 qe = *reinterpret_cast<const float4*>(&qE_s[t * LD + dd]);
                        accd[t] += ke.x * s[d];
                        accd[t] += ke.y * s[d + 1];
                        accd[t] += ke.z * s[d + 2];
                        accd[t] += ke.w * s[d + 3];
                        O[t] += qe.x * s[d];
                        O[t] += qe.y * s[d + 1];
                        O[t] += qe.z * s[d + 2];
                        O[t] += qe.w * s[d + 3];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) { pacc[t * HD + v] = accd[t]; pO[t * HD + v] = O[t]; }
        }
        __syncthreads();
        if (hf == 1) {   // d = HD / 2 .. HD - 1, continuing the partial sums
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) { accd[t] = pacc[t * HD + v]; O[t] = pO[t * HD + v]; }
#pragma unroll
            for (int tg = 0; tg < CH; tg += 2) {   // two rows at a time: fewer live tile registers (the chains of different rows are independent, so the order of every sum is unchanged)
#pragma unroll
                for (int d = 0; d < HH; d += 4) {
                    // the tile address of this step depends (through an empty asm) on the accumulators of the previous step: the reads cannot be hoisted ahead of it, which the scheduler
                    // otherwise does for the whole unrolled loop and spills
                    int dd = d;
                    L32_DEP_BARRIER(dd, accd[tg], accd[tg + 1], O[tg], O[tg + 1]);
#pragma unroll
                    for (int t = tg; t < tg + 2; ++t) {
                        const float4 ke = *reinterpret_cast<const float4*>(&kE_s[t * LD + HH + dd]);
                        const float4 qe = *reinterpret_cast<const float4*>(&qE_s[t * LD + HH + dd]);
                        accd[t] += ke.x * s[d];
                        accd[t] += ke.y * s[d + 1];
                        accd[t] += ke.z * s[d + 2];
                        accd[t] += ke.w * s[d + 3];
                        O[t] += qe.x * s[d];
                        O[t] += qe.y * s[d + 1];
                        O[t] += qe.z * s[d + 2];
                        O[t] += qe.w * s[d + 3];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                U[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                    const float bt = b_s[t];
                    const float xx = vc_s[t * LD + v] - accd[t];
                    U[t] = __fmaf_rn(bt, xx, -__fmul_rn(bt, sub));
                }
                Ush[t * HD + v] = U[t];
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                if (t < c) {
                    float o = O[t];
#pragma unroll
                    for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                    O[t] = o;
                    const float wsum = warp_sum(o * o);
                    if (lane == 0) parts[t * NW + w] = wsum;
                }
            }
        }
        __syncthreads();
        for (int t = wid; t < c; t += 2 * NW) {   // the cross-warp sum of block_sum, per row
            float r = lane < NW ? parts[t * NW + lane] : 0.0f;
            r = warp_sum(r);
            if (lane == 0) ssv[t] = r;
        }
        __syncthreads();
        if (hf == 1) {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    const float r = 1.0f / sqrtf(ssv[t] / static_cast<float>(HD) + eps);
                    const size_t tok = static_cast<size_t>(s0 + t);
                    out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
                }
        }
        {   // the state update of this half's rows
            float Uv[CH];
#pragma unroll
            for (int i = 0; i < CH; ++i) Uv[i] = Ush[i * HD + v];
#pragma unroll
            for (int j = 0; j < HH; j += 4) {
                const int d0 = hf * HH + j;
                const float4 eg = *reinterpret_cast<const float4*>(&eGl[d0]);
                float a0, a1, a2, a3;
                {   // the first term of the sum (row 0 of the chunk; c >= 1 always): e s and k0 U0 meet
                    const float4 k0 = *reinterpret_cast<const float4*>(&k_s[d0]);
                    const float u0 = Uv[0];
                    a0 = __fmaf_rn(k0.x, u0, __fmul_rn(eg.x, s[j])); a1 = __fmaf_rn(k0.y, u0, __fmul_rn(eg.y, s[j + 1]));
                    a2 = __fmaf_rn(k0.z, u0, __fmul_rn(eg.z, s[j + 2])); a3 = __fmaf_rn(k0.w, u0, __fmul_rn(eg.w, s[j + 3]));
                }
#pragma unroll
                for (int i = 1; i < CH; ++i)
                    if (i < c) {
                        const float4 kk = *reinterpret_cast<const float4*>(&k_s[i * LD + d0]);
                        a0 = __fmaf_rn(kk.x, Uv[i], a0);
                        a1 = __fmaf_rn(kk.y, Uv[i], a1);
                        a2 = __fmaf_rn(kk.z, Uv[i], a2);
                        a3 = __fmaf_rn(kk.w, Uv[i], a3);
                    }
                s[j] = a0; s[j + 1] = a1; s[j + 2] = a2; s[j + 3] = a3;
                asm volatile("" ::: "memory");
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < HH; ++j) Sh[static_cast<size_t>(hf * HH + j) * HD + v] = s[j];
}

// ============================================================================================ MLA
// angle of rotary pair j at `pos`: double precision by default (the angle reduced to [0, 2 pi) before the float sin / cos); rope_f32 = what a float32 framework
// does (inv_freq and pos * inv_freq in float32), to compare with a float32 reference
__device__ __forceinline__ void rope_pair(double theta, int j, int rope, double pos, float& c, float& s, int rope_f32 = 0) {
    if (rope_f32) {
        const float inv = 1.0f / powf(static_cast<float>(theta), static_cast<float>(2 * j) / static_cast<float>(rope));
        sincosf(static_cast<float>(pos) * inv, &s, &c);
        return;
    }
    const double inv = pow(theta, -2.0 * j / static_cast<double>(rope));
    double a = fmod(pos * inv, 6.283185307179586);
    sincosf(static_cast<float>(a), &s, &c);
}
// latent cache element access: fp16 (default) or fp32
__device__ __forceinline__ float ldc(const void* c, size_t i, int f32) { return f32 ? static_cast<const float*>(c)[i] : __half2float(static_cast<const __half*>(c)[i]); }
__device__ __forceinline__ void stc(void* c, size_t i, float v, int f32) {
    if (f32) static_cast<float*>(c)[i] = v; else static_cast<__half*>(c)[i] = __float2half(v);
}

// ---- latent cache precision: bf16 rounding and Q8_0-style block quantisation (32 values, one per lane of a warp; fp16 scale = amax / qmax)
__device__ __forceinline__ float bf16_round(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;
    b += 0x7fffu + ((b >> 16) & 1u);
    return __uint_as_float(b & 0xffff0000u);
}
__device__ __forceinline__ float blk_quant(float x, int qmax, int& qi, __half& sc_h) {
    float am = fabsf(x);
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    sc_h = __float2half_rn(am / static_cast<float>(qmax));
    const float d = __half2float(sc_h);
    qi = d > 0.0f ? static_cast<int>(fminf(fmaxf(rintf(x / d), -static_cast<float>(qmax)), static_cast<float>(qmax))) : 0;
    return static_cast<float>(qi) * d;
}
// the rope key: study rounding of an fp32 cache (emul_pe: 1 fp16, 3 bf16)
__device__ __forceinline__ float pe_round(float v, int emul) { return emul == 1 ? __half2float(__float2half_rn(v)) : emul == 3 ? bf16_round(v) : v; }

// per token: c_lat = RMSNorm(ckv[:kv_lora]) * ln -> cache; k_pe = rope(ckv[kv_lora:]) -> cache; q's rope part rotated in place.  grid N, block 256.
// fmt 0: fp32 rows [c_lat | k_pe] (optionally rounded by emul_lat / emul_pe), 1: fp16 rows, 2: Q8 planes (int8 c_lat, fp16 block scales, fp16 k_pe; see ling32_latent.hpp).
__global__ void mla_prep_kernel(float* __restrict__ q, const float* __restrict__ ckv, int cs, const float* __restrict__ ln, void* __restrict__ cache, const int* __restrict__ d_pos0, int H,
                                int nope, int rope, int kv_lora, double theta, float eps, int fmt, int max_ctx, int emul_lat, int emul_pe, int rope_f32, const int* __restrict__ d_mpos, const int* __restrict__ d_rdelta) {
    const int t = blockIdx.x, pos = *d_pos0 + t, W = kv_lora + rope;
    // rotary angle position of pair j: the cache row (text), shifted by rdelta after a prompt with pictures, or the picture's own (T, H, W) triple (M-RoPE)
    const int rtext = pos + (d_rdelta ? *d_rdelta : 0);
    auto rpos = [&](int j) { return d_mpos ? d_mpos[t * 3 + (j < 24 ? (j % 2 == 0 ? 1 : 2) : 0)] : rtext; };
    if (blockIdx.y > 0) {   // blocks 1..H: the rotary part of head (blockIdx.y - 1)'s query (the pairs are independent; the arithmetic is the one of the former single-block loop)
        const int h = blockIdx.y - 1;
        float* qh = q + static_cast<size_t>(t) * H * (nope + rope) + h * (nope + rope) + nope;
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            float* p = qh + 2 * j;
            const float xe = p[0], xo = p[1];
            p[0] = xe * c - xo * s;
            p[1] = xo * c + xe * s;
        }
        return;
    }
    __shared__ float sm[40];
    const float* cr = ckv + static_cast<size_t>(t) * cs;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += cr[i] * cr[i];
    ss = block_sum(ss, sm);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(kv_lora) + eps);
    const size_t cl = static_cast<size_t>(pos) * W;
    if (fmt <= 1 && emul_lat == 0 && emul_pe == 0) {   // the exact default and the fp16 cache: unchanged
        const int cache_f32 = fmt == 0;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) stc(cache, cl + i, cr[i] * r * ln[i], cache_f32);
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            stc(cache, cl + kv_lora + 2 * j, xe * c - xo * s, cache_f32);
            stc(cache, cl + kv_lora + 2 * j + 1, xo * c + xe * s, cache_f32);
        }
        return;
    }
    if (fmt == 3) {   // pre-split fp16 planes (LatentFmt::F16X2): row = [hi[W] | lo[W]], hi = fp16(x), lo = fp16((x - hi) * 2048)
        __half* row = static_cast<__half*>(cache) + static_cast<size_t>(pos) * 2 * W;
        auto put = [&](int i, float v) {
            const __half hi = __float2half_rn(v);
            row[i] = hi;
            row[W + i] = __float2half_rn((v - __half2float(hi)) * 2048.0f);
        };
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) put(i, cr[i] * r * ln[i]);
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            put(kv_lora + 2 * j, xe * c - xo * s);
            put(kv_lora + 2 * j + 1, xo * c + xe * s);
        }
        return;
    }
    if (fmt == 0 && emul_lat >= 8) {   // study: Hadamard rotation (blocks of 128 / 512) before the block quantisation; the cache holds the rotated-quantised-unrotated values (the same numbers a rotated query would see)
        __shared__ float rv[512], rsc[16];
        const int n = emul_lat == 8 ? 128 : 512, bs = emul_lat == 10 ? 128 : 32;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) rv[i] = cr[i] * r * ln[i];
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            for (int h = 1; h < n; h <<= 1) {   // fast Walsh-Hadamard transform, in place, 256 butterflies per stage
                const int p = threadIdx.x, b = p / (n / 2), q = p % (n / 2), i = b * n + (q / h) * 2 * h + (q % h), j = i + h;
                if (p < kv_lora / 2) { const float u = rv[i], v = rv[j]; rv[i] = u + v; rv[j] = u - v; }
                __syncthreads();
            }
            const float nrm = rsqrtf(static_cast<float>(n));
            for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) rv[i] *= nrm;
            __syncthreads();
            if (pass == 0) {   // quantise in the rotated domain: blocks of bs, fp16 scale amax / 127
                if (threadIdx.x < kv_lora / bs) {
                    float am = 0.0f;
                    for (int k = 0; k < bs; ++k) am = fmaxf(am, fabsf(rv[threadIdx.x * bs + k]));
                    rsc[threadIdx.x] = __half2float(__float2half_rn(am / 127.0f));
                }
                __syncthreads();
                for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) {
                    const float d = rsc[i / bs];
                    rv[i] = d > 0.0f ? fminf(fmaxf(rintf(rv[i] / d), -127.0f), 127.0f) * d : 0.0f;
                }
                __syncthreads();
            }
        }
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) static_cast<float*>(cache)[cl + i] = rv[i];
        for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
            float c, s;
            rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            static_cast<float*>(cache)[cl + kv_lora + 2 * j] = pe_round(xe * c - xo * s, emul_pe);
            static_cast<float*>(cache)[cl + kv_lora + 2 * j + 1] = pe_round(xo * c + xe * s, emul_pe);
        }
        return;
    }
    // Q8 planes, or an fp32 cache with rounded values (study): the latent goes through blocks of 32 (one warp lane each)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int qmax_emul = emul_lat == 2 ? 127 : emul_lat == 4 ? 511 : emul_lat == 5 ? 2047 : emul_lat == 6 ? 8191 : 32767;
    for (int b = wid; b < kv_lora / 32; b += nw) {
        const int i = b * 32 + lane;
        const float v = cr[i] * r * ln[i];
        if (fmt == 2) {
            int qi;
            __half sh;
            blk_quant(v, 127, qi, sh);
            static_cast<int8_t*>(cache)[static_cast<size_t>(pos) * kv_lora + i] = static_cast<int8_t>(qi);
            if (lane == 0) reinterpret_cast<__half*>(static_cast<char*>(cache) + static_cast<size_t>(max_ctx) * kv_lora)[static_cast<size_t>(pos) * (kv_lora / 32) + b] = sh;
        } else {
            float w = v;
            if (emul_lat == 1) w = __half2float(__float2half_rn(v));
            else if (emul_lat == 3) w = bf16_round(v);
            else if (emul_lat >= 2) { int qi; __half sh; w = blk_quant(v, qmax_emul, qi, sh); }
            static_cast<float*>(cache)[cl + i] = w;
        }
    }
    for (int j = threadIdx.x; j < rope / 2; j += blockDim.x) {
        float c, s;
        rope_pair(theta, j, rope, rpos(j), c, s, rope_f32);
        const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
        const float ye = xe * c - xo * s, yo = xo * c + xe * s;
        if (fmt == 2) {
            __half* pe = reinterpret_cast<__half*>(static_cast<char*>(cache) + static_cast<size_t>(max_ctx) * kv_lora + static_cast<size_t>(max_ctx) * (kv_lora / 32) * 2);
            pe[static_cast<size_t>(pos) * rope + 2 * j] = __float2half_rn(ye);
            pe[static_cast<size_t>(pos) * rope + 2 * j + 1] = __float2half_rn(yo);
        } else {
            static_cast<float*>(cache)[cl + kv_lora + 2 * j] = pe_round(ye, emul_pe);
            static_cast<float*>(cache)[cl + kv_lora + 2 * j + 1] = pe_round(yo, emul_pe);
        }
    }
}

// q_abs[t][h][k] = sum_d q_nope[t][h][d] * wk_b[h][d][k].  grid N*H, block 256
__global__ void mla_qabs_kernel(const float* __restrict__ q, const uint16_t* __restrict__ wk, float* __restrict__ qabs, int H, int nope, int rope, int kv_lora) {
    const int th = blockIdx.x, h = th % H;
    extern __shared__ float qs[];
    for (int d = threadIdx.x; d < nope; d += blockDim.x) qs[d] = q[static_cast<size_t>(th) * (nope + rope) + d];
    __syncthreads();
    const int k = blockIdx.y * blockDim.x + threadIdx.x;   // one output column per thread, the columns of a head split over blockIdx.y
    if (k < kv_lora) {
        float acc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < nope; ++d) acc += qs[d] * bf16f(wk[(static_cast<size_t>(h) * nope + d) * kv_lora + k]);
        qabs[static_cast<size_t>(th) * kv_lora + k] = acc;
    }
}

// absorbed attention over the latent cache (online softmax, 256 keys per step).  grid (N, H), block 256; dynamic smem (kv_lora + rope + 256) floats
constexpr int kAttBlk = 256;
__global__ void mla_attn_kernel(const float* __restrict__ qabs, const float* __restrict__ q, const void* __restrict__ cache, const int* __restrict__ d_pos0, float* __restrict__ ctx, int H,
                                int nope, int rope, int kv_lora, float scale, int cache_f32) {
    const int t = blockIdx.x, h = blockIdx.y, th = t * H + h, W = kv_lora + rope, L = *d_pos0 + t + 1;
    extern __shared__ float sh[];
    float* qa = sh;
    float* qp = sh + kv_lora;
    float* pr = sh + kv_lora + rope;
    __shared__ float sm[40];
    for (int k = threadIdx.x; k < kv_lora; k += blockDim.x) qa[k] = qabs[static_cast<size_t>(th) * kv_lora + k];
    for (int i = threadIdx.x; i < rope; i += blockDim.x) qp[i] = q[static_cast<size_t>(th) * (nope + rope) + nope + i];
    __syncthreads();
    constexpr int kMaxAcc = 2;  // kv_lora <= 512
    float acc[kMaxAcc] = {0.0f, 0.0f};
    float m = -FLT_MAX, l = 0.0f;
    for (int j0 = 0; j0 < L; j0 += kAttBlk) {
        const int n = min(kAttBlk, L - j0);
        float sc = -FLT_MAX;
        if (threadIdx.x < n) {
            const size_t row = static_cast<size_t>(j0 + threadIdx.x) * W;
            float a = 0.0f;
            for (int k = 0; k < kv_lora; ++k) a += qa[k] * ldc(cache, row + k, cache_f32);
            for (int i = 0; i < rope; ++i) a += qp[i] * ldc(cache, row + kv_lora + i, cache_f32);
            sc = a * scale;
        }
        const float cm = block_max(sc, sm);
        const float mn = fmaxf(m, cm);
        const float corr = expf(m - mn);
        const float p = threadIdx.x < n ? expf(sc - mn) : 0.0f;
        pr[threadIdx.x] = p;
        const float ps = block_sum(p, sm);  // also the barrier that publishes pr
        l = l * corr + ps;
#pragma unroll
        for (int r = 0; r < kMaxAcc; ++r) acc[r] *= corr;
        m = mn;
#pragma unroll
        for (int r = 0; r < kMaxAcc; ++r) {
            const int k = threadIdx.x + r * kAttBlk;
            if (k < kv_lora) {
                float a = 0.0f;
                for (int i = 0; i < n; ++i) a += pr[i] * ldc(cache, static_cast<size_t>(j0 + i) * W + k, cache_f32);
                acc[r] += a;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kMaxAcc; ++r) {
        const int k = threadIdx.x + r * kAttBlk;
        if (k < kv_lora) ctx[static_cast<size_t>(th) * kv_lora + k] = acc[r] / l;
    }
}

// out[t][h][v] = (sum_k ctx[t][h][k] * wv_b[h][v][k]) * sigmoid(gate_logit[t][h]).  grid (N, H), block 128
__global__ void mla_out_kernel(const float* __restrict__ ctx, const uint16_t* __restrict__ wv, const float* __restrict__ gate, float* __restrict__ out, int H, int vhead,
                               int kv_lora) {
    const int t = blockIdx.x, h = blockIdx.y, th = t * H + h;
    const int rows_per = (vhead + gridDim.z - 1) / gridDim.z, v0 = blockIdx.z * rows_per, v1 = min(vhead, v0 + rows_per);   // the rows of a head split over blockIdx.z
    extern __shared__ float cs[];
    for (int k = threadIdx.x; k < kv_lora; k += blockDim.x) cs[k] = ctx[static_cast<size_t>(th) * kv_lora + k];
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const float g = sigmoidf(gate[th]);
    for (int v = v0 + w; v < v1; v += nw) {
        const uint16_t* row = wv + (static_cast<size_t>(h) * vhead + v) * kv_lora;
        float a = 0.0f;
#pragma unroll 8
        for (int k = lane; k < kv_lora; k += 32) a += cs[k] * bf16f(row[k]);
        a = warp_sum(a);
        if (lane == 0) out[static_cast<size_t>(th) * vhead + v] = a * g;
    }
}

// ============================================================================================ router (ALF-LB)
// One warp per token.  score = sigmoid(logit [+ add_bias]) + sel_bias; group score = sum of the top 2 scores of its group; the top `topk_group` groups
// stay; the `top_n` best masked scores are returned best first (ties: lower id first).  The weights (do_w) are the UNBIASED sigmoid of the chosen
// ones, / (sum + 1e-20) * scale.  top_n = top_k for the router, a longer list for the lookahead ranking.
// The same routing as alflb_kernel (same arithmetic, same tie-breaking: higher score first, then the lower expert id), one block of 256 threads per token instead of one warp:
// the group scores in parallel (a warp per group), the selected groups' experts compacted, and the top-n by RANK (an expert's rank = how many candidates beat it) instead of n argmax rounds.
__global__ void __launch_bounds__(256) alflb_par_kernel(const float* __restrict__ logits, const float* __restrict__ add_bias, const float* __restrict__ sel_bias, int E, int n_group, int topk_group,
                                                        int top_n, float scale, int do_w, int* __restrict__ out_idx, float* __restrict__ out_w) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    extern __shared__ float sh[];
    float* sig = sh;                    // [E]
    float* sc = sh + E;                 // [E]
    float* scc = sh + 2 * E;            // [ncand] scores of the candidates
    int* eid = reinterpret_cast<int*>(sh + 3 * E);   // [ncand] their expert ids
    __shared__ float gscore[16];
    __shared__ int gkeep[16], glist[16];
    __shared__ int chosen[64];
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = tid; e < E; e += blockDim.x) {
        const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncthreads();
    const int per = E / n_group;
    for (int g = warp; g < n_group; g += nwarp) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < per; i += 32) {
            const float v = sc[g * per + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float b1 = __shfl_xor_sync(0xFFFFFFFFu, m1, o), b2 = __shfl_xor_sync(0xFFFFFFFFu, m2, o);
            const float n1 = fmaxf(m1, b1);
            m2 = fmaxf(fminf(m1, b1), fmaxf(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[g] = m1 + m2;
    }
    __syncthreads();
    if (tid == 0) {
        for (int g = 0; g < n_group; ++g) gkeep[g] = 0;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            for (int g = 0; g < n_group; ++g)
                if (!gkeep[g] && (best < 0 || gscore[g] > gscore[best])) best = g;
            gkeep[best] = 1;
            glist[k] = best;
        }
    }
    __syncthreads();
    const int ncand = topk_group * per;
    for (int c = tid; c < ncand; c += blockDim.x) {
        const int e = glist[c / per] * per + c % per;
        eid[c] = e;
        scc[c] = sc[e];
    }
    __syncthreads();
    for (int c = tid; c < ncand; c += blockDim.x) {
        const float v = scc[c];
        const int e = eid[c];
        int r = 0;
        for (int f = 0; f < ncand; ++f) r += (scc[f] > v || (scc[f] == v && eid[f] < e)) ? 1 : 0;
        if (r < top_n) chosen[r] = e;
    }
    __syncthreads();
    if (tid < top_n) out_idx[static_cast<size_t>(t) * top_n + tid] = chosen[tid];
    if (do_w && tid < top_n) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        out_w[static_cast<size_t>(t) * top_n + tid] = sig[chosen[tid]] * (scale / (tot + 1e-20f));
    }
}

// ------------------------------------------------------------------------------------------------ fused router (decode, N = 1)
// rmsnorm (post_ln) + the fp32 gate GEMV + the ALF-LB routing in ONE launch, bit-identical to rmsnorm_kernel -> gemv_f32_kernel -> alflb_kernel:
//   * every block redoes the (tiny) rmsnorm with the identical code (256 threads, same reduction order) into shared memory; block 0 writes `cur` for the experts;
//   * 8 rows of the gate matrix per block, one warp per row, all 20 weight float4 of a lane loaded up front (memory-level parallelism) and summed in the same order as gemv_f32_kernel;
//   * the last block to finish (atomic counter, self-resetting) routes: group scores, top groups, top-8 by warp argmax rounds, weights.
#if defined(STRATA_USE_HIP)
#define L32_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // the data of other blocks, read after their fence
#else
#define L32_LDCG(p) __ldcg(p)
#endif
constexpr int RF_D = 2560, RF_E = 512, RF_KV = RF_D / 128;
__global__ void __launch_bounds__(256) router_fused_kernel(const float* x, const float* __restrict__ gamma, float eps, float* cur, const float* __restrict__ gate_w,
                                                           const float* __restrict__ sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx,
                                                           float* out_w) {
    __shared__ __align__(16) float ys[RF_D];
    __shared__ float part[32];
    __shared__ float sig[RF_E], sc[RF_E];
    __shared__ float gscore[8], cv[8][8];
    __shared__ int ci[8][8], chosen[8];
    __shared__ int keep_mask, s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x * 8 + warp;
    {   // token blockIdx.y: every pointer of the single-token kernel moved to its row
        const int tk = blockIdx.y;
        x += static_cast<size_t>(tk) * RF_D;
        cur += static_cast<size_t>(tk) * RF_D;
        rlog += static_cast<size_t>(tk) * RF_E;
        counter += tk;
        out_idx += tk * 8;
        out_w += tk * 8;
    }
    float4 w[RF_KV];
    const float4* wr = reinterpret_cast<const float4*>(gate_w + static_cast<size_t>(row) * RF_D);
#pragma unroll
    for (int j = 0; j < RF_KV; ++j) w[j] = __ldg(wr + lane + 32 * j);
    // rmsnorm: the code of rmsnorm_kernel (blockDim 256)
    float ss = 0.0f;
    for (int i = tid; i < RF_D; i += 256) ss += x[i] * x[i];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? part[tid] : 0.0f;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) part[0] = v;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(RF_D) + eps);
    for (int i = tid; i < RF_D; i += 256) {
        const float y = x[i] * r * gamma[i];
        ys[i] = y;
        if (blockIdx.x == 0) cur[i] = y;
    }
    __syncthreads();
    // the gate GEMV row of this warp: gemv_f32_kernel's arithmetic
    const float4* ys4 = reinterpret_cast<const float4*>(ys);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RF_KV; ++j) {
        const float4 xv = ys4[lane + 32 * j];
        acc += w[j].x * xv.x + w[j].y * xv.y + w[j].z * xv.z + w[j].w * xv.w;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) rlog[row] = acc;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(counter, 1u);
        s_last = (prev == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // ---- the last block routes (alflb_kernel's arithmetic)
    for (int e = tid; e < RF_E; e += 256) {
        const float z = L32_LDCG(rlog + e) + 0.0f;
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncthreads();
    {   // warp g = group g (64 experts)
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < 64; i += 32) {
            const float v = sc[warp * 64 + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float b1 = __shfl_xor_sync(0xFFFFFFFFu, m1, o), b2 = __shfl_xor_sync(0xFFFFFFFFu, m2, o);
            const float n1 = fmaxf(m1, b1);
            m2 = fmaxf(fminf(m1, b1), fmaxf(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[warp] = m1 + m2;
    }
    __syncthreads();
    if (tid == 0) {
        int mask = 0;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            for (int g = 0; g < 8; ++g)
                if (!((mask >> g) & 1) && (best < 0 || gscore[g] > gscore[best])) best = g;
            mask |= 1 << best;
        }
        keep_mask = mask;
    }
    __syncthreads();
    if ((keep_mask >> warp) & 1) {   // the top 8 of this group: warp argmax rounds (higher score first, then the lower expert id)
        float v0 = sc[warp * 64 + lane], v1 = sc[warp * 64 + lane + 32];
        const int i0 = warp * 64 + lane, i1 = i0 + 32;
        for (int k = 0; k < 8; ++k) {
            float bv = v0;
            int bi = i0;
            if (v1 > bv) { bv = v1; bi = i1; }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { cv[warp][k] = bv; ci[warp][k] = bi; }
            if (bi == i0) v0 = -INFINITY; else if (bi == i1) v1 = -INFINITY;
        }
    }
    __syncthreads();
    if (warp == 0) {   // the best 8 of the (at most 4 x 8) group candidates, by rank
        const int q = lane >> 3, kk = lane & 7;
        int g = -1, cnt = 0;
        for (int b = 0; b < 8; ++b)
            if ((keep_mask >> b) & 1) { if (cnt == q) g = b; ++cnt; }
        float v = -INFINITY;
        int id = 0x7FFFFFFF;
        if (g >= 0) { v = cv[g][kk]; id = ci[g][kk]; }
        int rank = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float vj = __shfl_sync(0xFFFFFFFFu, v, j);
            const int ij = __shfl_sync(0xFFFFFFFFu, id, j);
            rank += (vj > v || (vj == v && ij < id)) ? 1 : 0;
        }
        if (rank < 8) chosen[rank] = id;
        __syncwarp();
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sig[chosen[k]];
        const float wk = scale / (tot + 1e-20f);
        if (lane < 8) {
            out_idx[lane] = chosen[lane];
            out_w[lane] = sig[chosen[lane]] * wk;
        }
        if (lane == 0) *counter = 0u;
    }
}

__global__ void alflb_kernel(const float* __restrict__ logits, const float* __restrict__ add_bias, const float* __restrict__ sel_bias, int E, int n_group, int topk_group,
                             int top_n, float scale, int do_w, int* __restrict__ out_idx, float* __restrict__ out_w) {
    const int t = blockIdx.x, lane = threadIdx.x;
    extern __shared__ float sh[];
    float* sig = sh;
    float* sc = sh + E;
    unsigned char* flag = reinterpret_cast<unsigned char*>(sh + 2 * E);  // 1 = selectable, 2 = chosen
    __shared__ float gscore[16];
    __shared__ int gkeep[16];
    __shared__ int chosen[64];
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = lane; e < E; e += 32) {
        const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
        sig[e] = sigmoidf(z);
        sc[e] = sig[e] + sel_bias[e];
    }
    __syncwarp();
    const int per = E / n_group;
    for (int g = 0; g < n_group; ++g) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = lane; i < per; i += 32) {
            const float v = sc[g * per + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float b1 = __shfl_xor_sync(0xFFFFFFFFu, m1, o), b2 = __shfl_xor_sync(0xFFFFFFFFu, m2, o);
            const float n1 = fmaxf(m1, b1);
            m2 = fmaxf(fminf(m1, b1), fmaxf(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[g] = m1 + m2;
    }
    __syncwarp();
    if (lane == 0) {
        for (int g = 0; g < n_group; ++g) gkeep[g] = 0;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            for (int g = 0; g < n_group; ++g)
                if (!gkeep[g] && (best < 0 || gscore[g] > gscore[best])) best = g;
            gkeep[best] = 1;
        }
    }
    __syncwarp();
    for (int e = lane; e < E; e += 32) flag[e] = gkeep[e / per] ? 1 : 0;
    __syncwarp();
    for (int it = 0; it < top_n; ++it) {
        float bv = -FLT_MAX;
        int bi = 0x7FFFFFFF;
        for (int e = lane; e < E; e += 32)
            if (flag[e] == 1 && sc[e] > bv) { bv = sc[e]; bi = e; }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi == 0x7FFFFFFF) bi = 0;  // fewer selectable experts than top_n (cannot happen with the real shapes)
        if (lane == 0) { chosen[it] = bi; flag[bi] = 2; }
        __syncwarp();
    }
    if (lane < top_n) out_idx[static_cast<size_t>(t) * top_n + lane] = chosen[lane];
    if (lane + 32 < top_n) out_idx[static_cast<size_t>(t) * top_n + lane + 32] = chosen[lane + 32];
    if (do_w) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        const float k = scale / (tot + 1e-20f);
        if (lane < top_n) out_w[static_cast<size_t>(t) * top_n + lane] = sig[chosen[lane]] * k;
    }
}

// ============================================================================================ SwiGLU
// post_silu: min(silu(g), lim) * clamp(u, -lim, lim)  (upstream BailingMoeV3MLP); else silu(min(g, lim)) * clamp(u).  lim <= 0: no clamp.
__device__ __forceinline__ float swiglu1(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(siluf(g), lim) : siluf(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return siluf(g) * u;
}
__global__ void swiglu_kernel(const float* __restrict__ g, int gs, const float* __restrict__ u, int us, float lim, int post_silu, float* __restrict__ out, int os, int I) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < I) out[static_cast<size_t>(t) * os + i] = swiglu1(g[static_cast<size_t>(t) * gs + i], u[static_cast<size_t>(t) * us + i], lim, post_silu);
}

// ============================================================================================ routed experts
template <int CODE, bool Q8>
__device__ __forceinline__ void rowdot1(const uint8_t* rowp, int K, const void* act, int lane, float& acc) {
    float a[1] = {0.0f};
    row_dot<CODE, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a);
    acc = a[0];
}

// pair p = token * top_k + slot; DN = false: gu[p][r] = W_gu(row r) . act[token] (rows 2I, K = D);  DN = true: ye[p][r] = W_dn(row r) . act2[p] (rows D, K = I)
// ------------------------------------------------------------------------------------------------ the routed experts of a single token in ONE kernel
// gate/up GEMV -> swiglu / S_xd / FWHT-128 -> down GEMV of the 8 experts, bit-identical to moe_gemv_kernel (gu), moe_act_kernel and moe_gemv_kernel (down): a persistent grid takes work units from a queue
// (6 weight rows per unit, one per warp): the gate/up rows of all experts first, then the down rows.  A down unit of expert p waits until all gate/up units of p are done (a counter per expert; the queue order
// guarantees that every unit it waits for is already running, so there is no deadlock for any grid size), builds the expert's activation vector in shared memory (the arithmetic of moe_act_kernel, once per
// block and expert) and streams its rows.  One launch instead of three: no ramp/tail of the weight streams between the stages.  The last block to leave resets the queue and the counters.
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

#ifndef L32_FUSED_R
#define L32_FUSED_R 4
#endif
__global__ void __launch_bounds__(192) moe_experts_fused_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                                                const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr,
                                                                const uint8_t* const* __restrict__ slab_ptrs) {
    __shared__ __align__(16) float act_s[768];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int R = L32_FUSED_R;   // rows per warp per unit: fewer queue grabs / barriers
    const int rows1 = 2 * I, u1 = (rows1 + 6 * R - 1) / (6 * R), u2 = (D + 6 * R - 1) / (6 * R);
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1;
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of expert slot p
            const int p = u / u1, rbase = ((u % u1) * 6 + warp) * R;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            for (int r = 0; r < R; ++r) {
                const int row = rbase + r;
                if (!slab || row >= rows1) break;
                const int code = d.gu_code;
                const int sbb = dev::sk_sb_bytes(code);
                const uint8_t* rowp = slab + 2 * I + static_cast<size_t>(row) * (D >> 8) * sbb;
                float acc = 0.0f;
                switch (code) {
                case 2: rowdot1<2, false>(rowp, D, act_in, lane, acc); break;
                case 3: rowdot1<3, false>(rowp, D, act_in, lane, acc); break;
                case 4: rowdot1<4, false>(rowp, D, act_in, lane, acc); break;
                case 5: rowdot1<5, false>(rowp, D, act_in, lane, acc); break;
                case 6: rowdot1<6, false>(rowp, D, act_in, lane, acc); break;
                default: rowdot1<8, false>(rowp, D, act_in, lane, acc); break;
                }
                acc = warp_sum(acc);
                if (lane == 0) gu[static_cast<size_t>(p) * rows1 + row] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of expert slot p
            const int v = u - n1, p = v / u2, rbase2 = ((v % u2) * 6 + warp) * R;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {   // the activation vector of this expert: wait for its gate/up rows, then the arithmetic of moe_act_kernel
                if (tid == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 || defined(STRATA_USE_HIP)
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                __syncthreads();
                const __half* sxd = reinterpret_cast<const __half*>(slab);
                const float* g = gu + static_cast<size_t>(p) * rows1;
                float vv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = warp * 128 + lane * 4 + i;
                    vv[i] = swiglu1(L32_LDCG(g + e), L32_LDCG(g + I + e), lim, post_silu) / __half2float(sxd[e]);
                }
                fwht128_warp(vv, lane);
                *reinterpret_cast<float4*>(act_s + warp * 128 + lane * 4) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                __syncthreads();
                cur = p;
            }
            for (int r = 0; r < R; ++r) {
                const int row = rbase2 + r;
                if (row >= D) break;
                const int code = d.dn_code;
                const int sbb = dev::sk_sb_bytes(code);
                const uint8_t* rowp = slab + d.dn_off + static_cast<size_t>(row) * (I >> 8) * sbb;
                float acc = 0.0f;
                switch (code) {
                case 2: rowdot1<2, false>(rowp, I, act_s, lane, acc); break;
                case 3: rowdot1<3, false>(rowp, I, act_s, lane, acc); break;
                case 4: rowdot1<4, false>(rowp, I, act_s, lane, acc); break;
                case 5: rowdot1<5, false>(rowp, I, act_s, lane, acc); break;
                case 6: rowdot1<6, false>(rowp, I, act_s, lane, acc); break;
                default: rowdot1<8, false>(rowp, I, act_s, lane, acc); break;
                }
                acc = warp_sum(acc);
                if (lane == 0) ye[static_cast<size_t>(p) * D + row] = acc;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

template <bool DN, bool Q8>
__global__ void __launch_bounds__(128) moe_gemv_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx,
                                                       int top_k, int E, int rows, int K, const void* __restrict__ act, float* __restrict__ out,
                                                       const uint8_t* const* __restrict__ slab_ptrs) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int p = blockIdx.y, lane = threadIdx.x & 31;
    const int token = p / top_k;
    const ExpertDesc d = desc[layer_base + idx[p]];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
    if (!slab) return;   // a null entry of the table: this expert belongs to another pass of the layer (tiering)
    const int code = DN ? d.dn_code : d.gu_code;
    const int sbb = dev::sk_sb_bytes(code);
    const uint8_t* rowp = slab + (DN ? d.dn_off : 0) + (DN ? 0 : 2 * (rows / 2)) /* S_xd: I fp16 = 2I bytes = rows bytes (rows = 2I) */ + static_cast<size_t>(row) * (K >> 8) * sbb;
    const size_t a_off = static_cast<size_t>(DN ? p : token);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    float acc = 0.0f;
    switch (code) {
    case 2: rowdot1<2, Q8>(rowp, K, a, lane, acc); break;
    case 3: rowdot1<3, Q8>(rowp, K, a, lane, acc); break;
    case 4: rowdot1<4, Q8>(rowp, K, a, lane, acc); break;
    case 5: rowdot1<5, Q8>(rowp, K, a, lane, acc); break;
    case 6: rowdot1<6, Q8>(rowp, K, a, lane, acc); break;
    default: rowdot1<8, Q8>(rowp, K, a, lane, acc); break;
    }
    acc = warp_sum(acc);
    if (lane == 0) out[static_cast<size_t>(p) * rows + row] = acc;
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  grid P, block (I / 128) * 32
template <bool Q8>
__global__ void moe_act_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu,
                               int I, float lim, int post_silu, void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;   // another pass of the layer (tiering)
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = b * 128 + lane * 4 + i;
        v[i] = swiglu1(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
    }
    fwht128_warp(v, lane);
    if (Q8) q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}


// out[t][r] = swiglu(W_gate[r] . x[t], W_up[r] . x[t]): one pass over both S8_K matrices (shared experts, dense MLP), float activations, up to 16 tokens
template <int NT>
__global__ void __launch_bounds__(128) gemv2_swiglu_kernel(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int rows, int K, const float* __restrict__ act, int N, float lim, int post_silu,
                                                           float* __restrict__ out, int out_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
    row_dot<8, NT, false>(Wg + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, ag);
    row_dot<8, NT, false>(Wu + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, au);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ag[t] += __shfl_xor_sync(0xFFFFFFFFu, ag[t], off);
            au[t] += __shfl_xor_sync(0xFFFFFFFFu, au[t], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = swiglu1(ag[t], au[t], lim, post_silu);
    }
}

// moe_combine + the NEXT layer's input rmsnorm in one kernel: the combine writes x, and the block that owns the token row keeps its 10 values per thread in registers and normalises them with the
// code of rmsnorm_kernel (256 threads, same reduction order), so x and h are bit-identical to moe_combine_kernel -> rmsnorm_kernel.
__global__ void __launch_bounds__(256) moe_combine_norm_kernel(float* __restrict__ x, const float* __restrict__ ye, const float* __restrict__ w, int top_k, int D, const float* __restrict__ ysh,
                                                               const float* __restrict__ gamma, float eps, float* __restrict__ hout) {
    const int t = blockIdx.x;
    float xv[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += 256, ++n) {
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        const float v = (ysh ? x[at] + ysh[at] : x[at]) + s;
        x[at] = v;
        xv[n] = v;
        ss += v * v;
    }
    __shared__ float part[32];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(D) + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += 256, ++n) hout[static_cast<size_t>(t) * D + d] = xv[n] * r * gamma[d];
}

__global__ void moe_combine_kernel(float* __restrict__ x, const float* __restrict__ ye, const float* __restrict__ w, int top_k, int D, const float* __restrict__ ysh) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        x[at] = (ysh ? x[at] + ysh[at] : x[at]) + s;   // (x + shared) + routed, the order of the two accumulating GEMVs
    }
}

__global__ void argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out) {
    const float* r = logits + static_cast<size_t>(blockIdx.x) * V;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (r[i] > bv) { bv = r[i]; bi = i; }
    __shared__ float sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        int i = si[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w)
            if (sv[w] > b || (sv[w] == b && si[w] < i)) { b = sv[w]; i = si[w]; }
        out[blockIdx.x] = i;
    }
}

}  // namespace

// ============================================================================================ host launchers
void kda_prep(const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, float* qn, float* kn, float* vc, int N, int H, int hd, cudaStream_t s, float* hist_ext,
              int ext_len) {
    kda_prep_kernel<<<dim3(N, H), hd, 0, s>>>(proj, ps, qw, kw, vw, hist, qn, kn, vc, H, hd);
    const int C = H * hd;
    kda_hist_kernel<<<dim3((C + 127) / 128, 3), 128, 0, s>>>(proj, ps, hist, N, C, hist_ext, ext_len);
}


void kda_step_fused(float* S, const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias,
                    const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, cudaStream_t s, float* snap, float* hist_ext, int ext_len, const float* b_proj, const float* hvec, int Dm) {
    if (hd == 128) kda_step_fused_kernel<128><<<H, 128, 0, s>>>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm);
    else if (hd == 64) kda_step_fused_kernel<64><<<H, 64, 0, s>>>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm);
    else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
}

int g_kda_chunk_force = 0;
// the two-threads-per-column chunk walk (kda_chunk_seq2_kernel): on by default on AMD, where the one-thread form spills; STRATA_L32_KDA_SEQ2=0 / 1 forces it off / on
static bool kda_seq2_on() {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_L32_KDA_SEQ2")) return std::atoi(e) != 0 ? 1 : 0;
#if defined(STRATA_USE_HIP)
        return 1;
#else
        return 0;
#endif
    }();
    return v != 0;
}

void kda_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int fs, const float* g_raw, int gs, const float* beta_raw, const float* A_log,
              const float* dt_bias, const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, bool chunked, cudaStream_t s, float* snap, float* scratch, size_t scratch_floats) {
    if (chunked && N > 1 && !snap && scratch) {   // the two-kernel form: the state-independent part of every chunk in parallel, then the sequential walk
        const int ch = g_kda_chunk_force ? g_kda_chunk_force : 8;   // 8-token chunks: fastest measured (shorter dependent chains, no register spills) and ~22 KiB of shared memory on every device
        auto go = [&](auto pre, auto seq, int HDv, int CHv, size_t fl) {
            const int nch = (N + CHv - 1) / CHv;
            const size_t smem1 = (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float), smem2 = (4ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float);
            const size_t static2 = (static_cast<size_t>(CHv) * (HDv / 32) + CHv) * sizeof(float);
            if (static_cast<size_t>(nch) * H * fl > scratch_floats) { std::fprintf(stderr, "ling32: KDA chunk scratch too small\n"); std::abort(); }
            set_dyn_smem(pre, smem1, 0, "kda_chunk_pre_kernel");
            set_dyn_smem(seq, smem2, static2, "kda_chunk_seq_kernel");
            pre<<<dim3(H, nch), HDv, smem1, s>>>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch);
            seq<<<H, HDv, smem2, s>>>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch);
            check_cuda(cudaGetLastError(), "kda_chunk_pre / kda_chunk_seq launch");
        };
        if (hd == 128 && ch == 8 && kda_seq2_on()) {   // two threads per state column (no register spills on AMD), same arithmetic
            const int CHv = 8, HDv = 128;
            const int nch = (N + CHv - 1) / CHv;
            const size_t fl = kda_chunk_scr_floats<128, 8>();
            const size_t smem1 = (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float), smem2 = (4ull * CHv * (HDv + 4) + 2ull * CHv * CHv + CHv + HDv + 3ull * CHv * HDv) * sizeof(float);   // seq2: tiles with a row stride of HD + 4
            const size_t static2 = (static_cast<size_t>(CHv) * (HDv / 32) + CHv) * sizeof(float);
            if (static_cast<size_t>(nch) * H * fl > scratch_floats) { std::fprintf(stderr, "ling32: KDA chunk scratch too small\n"); std::abort(); }
            set_dyn_smem(kda_chunk_pre_kernel<128, 8>, smem1, 0, "kda_chunk_pre_kernel");
            set_dyn_smem(kda_chunk_seq2_kernel<128, 8>, smem2, static2, "kda_chunk_seq2_kernel");
            kda_chunk_pre_kernel<128, 8><<<dim3(H, nch), HDv, smem1, s>>>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch);
            kda_chunk_seq2_kernel<128, 8><<<H, 2 * HDv, smem2, s>>>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch);
            check_cuda(cudaGetLastError(), "kda_chunk_pre / kda_chunk_seq2 launch");
            return;
        }
        if (hd == 128) {
            if (ch == 32) go(kda_chunk_pre_kernel<128, 32>, kda_chunk_seq_kernel<128, 32>, 128, 32, kda_chunk_scr_floats<128, 32>());
            else if (ch == 8) go(kda_chunk_pre_kernel<128, 8>, kda_chunk_seq_kernel<128, 8>, 128, 8, kda_chunk_scr_floats<128, 8>());
            else go(kda_chunk_pre_kernel<128, 16>, kda_chunk_seq_kernel<128, 16>, 128, 16, kda_chunk_scr_floats<128, 16>());
        } else if (hd == 64) {
            if (ch == 32) go(kda_chunk_pre_kernel<64, 32>, kda_chunk_seq_kernel<64, 32>, 64, 32, kda_chunk_scr_floats<64, 32>());
            else if (ch == 8) go(kda_chunk_pre_kernel<64, 8>, kda_chunk_seq_kernel<64, 8>, 64, 8, kda_chunk_scr_floats<64, 8>());
            else go(kda_chunk_pre_kernel<64, 16>, kda_chunk_seq_kernel<64, 16>, 64, 16, kda_chunk_scr_floats<64, 16>());
        } else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
        return;
    }
    if (chunked && N > 1 && !snap) {
        // chunk length by the device: the 32-token tiles of head dim 128 need ~91 KiB of dynamic shared memory, the 16-token ones ~44 KiB
        auto smem_for = [&](int CHv, int HDv) { return (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float); };
        const int ch = g_kda_chunk_force ? g_kda_chunk_force : (smem_for(32, hd) + 256 <= static_cast<size_t>(device_smem_optin()) ? 32 : 16);
        auto run = [&](auto kern, int HDv, size_t smem) {
            set_dyn_smem(kern, smem, 160, "kda_chunk_kernel (chunk-parallel KDA)");
            kern<<<H, HDv, smem, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H);
            check_cuda(cudaGetLastError(), "kda_chunk_kernel launch");
        };
        if (hd == 128) { if (ch == 32) run(kda_chunk_kernel<128, 32>, 128, smem_for(32, 128)); else run(kda_chunk_kernel<128, 16>, 128, smem_for(16, 128)); }
        else if (hd == 64) { if (ch == 32) run(kda_chunk_kernel<64, 32>, 64, smem_for(32, 64)); else run(kda_chunk_kernel<64, 16>, 64, smem_for(16, 64)); }
        else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
        return;
    }
    if (hd == 128) kda_step_kernel<128><<<H, 128, 0, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap);
    else if (hd == 64) kda_step_kernel<64><<<H, 64, 0, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap);
    else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
}

size_t kda_chunk_scratch_floats(int N, int H, int hd) {
    const auto fl = [&](int CHv) { const size_t nch = (static_cast<size_t>(N) + CHv - 1) / CHv; return nch * H * (hd == 64 ? (CHv == 32 ? kda_chunk_scr_floats<64, 32>() : CHv == 16 ? kda_chunk_scr_floats<64, 16>() : kda_chunk_scr_floats<64, 8>()) : (CHv == 32 ? kda_chunk_scr_floats<128, 32>() : CHv == 16 ? kda_chunk_scr_floats<128, 16>() : kda_chunk_scr_floats<128, 8>())); };
    return std::max(std::max(fl(32), fl(16)), fl(8));
}

void mla_prep(float* q, const float* ckv, int cs, const float* ln, void* cache, const int* d_pos0, int N, int H, int nope, int rope, int kv_lora, double theta, float eps, LatentFmt fmt,
              int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) {
    mla_prep_kernel<<<dim3(N, 1 + H), 256, 0, s>>>(q, ckv, cs, ln, cache, d_pos0, H, nope, rope, kv_lora, theta, eps, static_cast<int>(fmt), max_ctx, fmt == LatentFmt::F32 ? emul_lat : 0,
                                                    fmt == LatentFmt::F32 ? emul_pe : 0, rope_f32 ? 1 : 0, d_mpos, d_rdelta);
}

__global__ void embed_override_kernel(float* __restrict__ x, const float* __restrict__ emb, const uint8_t* __restrict__ flag, int D) {
    const int t = blockIdx.x;
    if (!flag[t]) return;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[static_cast<size_t>(t) * D + i] = emb[static_cast<size_t>(t) * D + i];
}
void embed_override(float* x, const float* emb, const uint8_t* flag, int N, int D, cudaStream_t s) { embed_override_kernel<<<N, 256, 0, s>>>(x, emb, flag, D); }

void mla_qabs(const float* q, const uint16_t* wk_b, float* qabs, int N, int H, int nope, int rope, int kv_lora, cudaStream_t s) {
    mla_qabs_kernel<<<dim3(N * H, (kv_lora + 127) / 128), 128, nope * sizeof(float), s>>>(q, wk_b, qabs, H, nope, rope, kv_lora);
}

void mla_attn(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, bool cache_f32, cudaStream_t s) {
    mla_attn_kernel<<<dim3(N, H), kAttBlk, (kv_lora + rope + kAttBlk) * sizeof(float), s>>>(qabs, q, cache, d_pos0, ctx, H, nope, rope, kv_lora, scale, cache_f32 ? 1 : 0);
}

// study (age-mixed cache): the same rows as mla_prep writes, rounded by emul_lat / emul_pe, into a second fp32 cache; no query work
void mla_prep_old(const float* ckv, int cs, const float* ln, void* cache_old, const int* d_pos0, int N, int nope, int rope, int kv_lora, double theta, float eps, int max_ctx, int emul_lat, int emul_pe,
                  bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) {
    mla_prep_kernel<<<dim3(N, 1), 256, 0, s>>>(nullptr, ckv, cs, ln, cache_old, d_pos0, 0, nope, rope, kv_lora, theta, eps, 0, max_ctx, emul_lat, emul_pe, rope_f32 ? 1 : 0, d_mpos, d_rdelta);
}

static strata::kernels::MlaLatentArgs mla_fast_args(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope,
                                                    int kv_lora, float scale, LatentFmt fmt, int max_ctx, int mode) {
    namespace sk = strata::kernels;
    sk::MlaLatentArgs a;
    a.n_head = H; a.n_tok = N; a.R = kv_lora; a.P = rope; a.scale = scale;
    a.q_abs = qabs; a.qa_tok = static_cast<int64_t>(H) * kv_lora; a.qa_head = kv_lora;
    a.q_rope = q + nope; a.qr_tok = static_cast<int64_t>(H) * (nope + rope); a.qr_head = nope + rope;
    if (fmt == LatentFmt::F16X2) {   // pre-split fp16 planes, AMD WMMA kernel
        a.lat = cache; a.type = sk::MlaCacheType::kF16x2; a.lat_stride = 2 * (kv_lora + rope);
    } else if (fmt == LatentFmt::Q8) {   // three planes in one allocation (ling32_latent.hpp): int8 c_lat, fp16 block scales, fp16 k_pe
        const LatentQ8Planes pl = latent_q8_planes(const_cast<void*>(cache), max_ctx, kv_lora, rope);
        a.lat = pl.lat; a.type = sk::MlaCacheType::kQ8_0; a.lat_stride = kv_lora;
        a.lat_scales = pl.scales; a.scale_stride = kv_lora / 32;
        a.pe = pl.pe; a.pe_stride = rope;
    } else {
        a.lat = cache; a.type = fmt == LatentFmt::F32 ? sk::MlaCacheType::kF32 : sk::MlaCacheType::kF16; a.lat_stride = kv_lora + rope;
    }
    a.kv_base_dev = d_pos0; a.max_kv = max_ctx;
    // Batch invariance: for the batches a verify step uses (up to 16 tokens) the split-K partition is that of a one-token call, so row j of an N-token call is bit-identical
    // to the one-token call at its position.  Prompt chunks (more tokens) size the partition from the batch instead (the scratch for 16+ tokens x 48 splits would be large).
    a.bit_exact_per_query = N <= 16;
    a.out = ctx; a.out_tok = static_cast<int64_t>(H) * kv_lora; a.out_head = kv_lora;
    a.precision = mode == 2 ? sk::MlaPrecision::kTcSplit : mode == 3 ? sk::MlaPrecision::kTcFast : sk::MlaPrecision::kSimt;
    return a;
}

size_t mla_attn_fast_workspace(int n_max, int H, int nope, int rope, int kv_lora, int max_ctx, LatentFmt fmt, int mode) {
    // only the plan is evaluated here: any aligned non-null pointers will do
    const float* dummy = reinterpret_cast<const float*>(static_cast<uintptr_t>(4096));
    size_t mx = 0;
    for (int n = 1; n <= n_max; ++n) {
        strata::kernels::MlaLatentArgs a = mla_fast_args(dummy, dummy, dummy, reinterpret_cast<const int*>(dummy), const_cast<float*>(dummy), n, H, nope, rope, kv_lora, 1.0f, fmt, max_ctx, mode);
        strata::kernels::MlaLatentPlan p;
        if (strata::kernels::mla_latent_plan(a, &p) == cudaSuccess && p.workspace_bytes > mx) mx = p.workspace_bytes;
    }
    return mx;
}

void mla_attn_fast(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, LatentFmt fmt,
                   int max_ctx, int mode, void* ws, size_t ws_bytes, cudaStream_t s, const void* cache_old, int recent) {
    strata::kernels::MlaLatentArgs a = mla_fast_args(qabs, q, cache, d_pos0, ctx, N, H, nope, rope, kv_lora, scale, fmt, max_ctx, mode);
    if (cache_old) { a.lat_old = cache_old; a.recent = recent; }
    a.workspace = ws; a.workspace_bytes = ws_bytes;
    const cudaError_t e = strata::kernels::mla_latent_attn(a, s);
    if (e != cudaSuccess) { std::fprintf(stderr, "ling32: mla_latent_attn failed: %s\n", cudaGetErrorString(e)); std::abort(); }
}

void mla_out(const float* ctx, const uint16_t* wv_b, const float* gate_logit, float* out, int N, int H, int vhead, int kv_lora, cudaStream_t s) {
    mla_out_kernel<<<dim3(N, H, 8), 128, kv_lora * sizeof(float), s>>>(ctx, wv_b, gate_logit, out, H, vhead, kv_lora);
}

bool router_fused_ok(int D, int E, int n_group, int top_n, int topk_group) { return D == RF_D && E == RF_E && n_group == 8 && top_n == 8 && topk_group >= 1 && topk_group <= 4; }

void router_fused(const float* x, const float* gamma, float eps, float* cur, const float* gate_w, const float* sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx,
                  float* out_w, int N, cudaStream_t s) {
    router_fused_kernel<<<dim3(RF_E / 8, N), 256, 0, s>>>(x, gamma, eps, cur, gate_w, sel_bias, rlog, counter, topk_group, scale, out_idx, out_w);
}

int g_alflb_ref = 0;   // 1: always the one-warp reference kernel (tests)
// the lookahead lists (top_n > 8) on the parallel kernel: +5% decode on an R9700 (HIP), -1.3..-2% on an RTX 5090 (CUDA, same ids; the one-block kernel competes with the main stream there), so it defaults
// on for HIP only; STRATA_L32_ALFLB_LOOKAHEAD=0/1 overrides
static int alflb_look_default() {
    const char* e = std::getenv("STRATA_L32_ALFLB_LOOKAHEAD");
    if (e && e[0]) return std::atoi(e) != 0;
#if defined(STRATA_USE_HIP)
    return 1;
#else
    return 0;
#endif
}
int g_alflb_look = alflb_look_default();

void alflb_route(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, bool weights, int* out_idx,
                 float* out_w, int N, cudaStream_t s) {
    const int ncand = topk_group * (E / n_group);
    // the shape of Ling-3.2-Air, verified bit-identical to the one-warp kernel (other shapes use the reference kernel): the router's top 8 and the lookahead lists (top_n up to 64: 32 ranked experts) with up
    // to 4 selected groups.  Measured on an RTX 3060: the 32-expert lookahead route 34.6 -> 19.6 us per layer; with all 8 groups selectable (512 candidates) the rank loop is slower than the warp kernel
    // (66 against 42 us), so that case stays on the reference kernel
    if (E == 512 && n_group == 8 && top_n >= 1 && top_n <= (g_alflb_look ? 64 : 8) && topk_group >= 1 && topk_group <= 4 && ncand >= top_n && !g_alflb_ref) {
        alflb_par_kernel<<<N, 256, (3 * E + ncand) * sizeof(float), s>>>(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w);
        return;
    }
    alflb_kernel<<<N, 32, (2 * E) * sizeof(float) + E, s>>>(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w);
}

// Dynamic expert skip (opt-in measurement, STRATA_L32_SKIP_TAU; NOT exact): per token, a routed expert whose share of the token's routing weight is below tau is dropped (the top expert is always kept):
// its slot gets the token's top expert id with weight 0 (the id is resident for the layer anyway, so the tier store fetches nothing for it, and the kernels add an exact zero), and the weights of the kept
// experts are scaled so that the sum of the token's routing weights stays the same.
__global__ void prune_experts_kernel(int* ridx, float* rw, int N, int top_k, float tau) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    int* ix = ridx + static_cast<size_t>(t) * top_k;
    float* w = rw + static_cast<size_t>(t) * top_k;
    float sum = 0.0f, wmax = -1.0f;
    int imax = 0;
    for (int j = 0; j < top_k; ++j) {
        sum += w[j];
        if (w[j] > wmax) { wmax = w[j]; imax = j; }
    }
    if (!(sum > 0.0f)) return;
    float kept = 0.0f;
    int drops = 0;
    for (int j = 0; j < top_k; ++j) {
        if (j != imax && w[j] < tau * sum) ++drops; else kept += w[j];
    }
    if (drops == 0 || !(kept > 0.0f)) return;
    const float scale = sum / kept;
    const int top_id = ix[imax];
    for (int j = 0; j < top_k; ++j) {
        if (j != imax && w[j] < tau * sum) { ix[j] = top_id; w[j] = 0.0f; }
        else w[j] *= scale;
    }
}

void prune_experts(int* ridx, float* rw, int N, int top_k, float tau, cudaStream_t s) {
    prune_experts_kernel<<<(N + 31) / 32, 32, 0, s>>>(ridx, rw, N, top_k, tau);
}

void swiglu(const float* g, int gs, const float* u, int us, float lim, bool post_silu, float* out, int os, int N, int I, cudaStream_t s) {
    swiglu_kernel<<<dim3((I + 255) / 256, N), 256, 0, s>>>(g, gs, u, us, lim, post_silu ? 1 : 0, out, os, I);
}


void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s) {
    if (N <= 1) gemv2_swiglu_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else if (N <= 4) gemv2_swiglu_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else gemv2_swiglu_kernel<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
}

bool moe_experts_fused_ok(int top_k, int D, int I) { return top_k == 8 && I == 768 && (D & 255) == 0 && (I & 255) == 0; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load();
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n);
    }
    const int units = top_k * ((2 * I + 6 * L32_FUSED_R - 1) / (6 * L32_FUSED_R)) + top_k * ((D + 6 * L32_FUSED_R - 1) / (6 * L32_FUSED_R));
    static const int mult = std::getenv("L32_FUSED_BLK") ? std::atoi(std::getenv("L32_FUSED_BLK")) : 4;
    const int blocks = std::min(units, mult * n);
    moe_experts_fused_kernel<<<blocks, 192, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    const dim3 grid((2 * I + 3) / 4, N * top_k);
    if (act_q8) moe_gemv_kernel<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, 2 * I, D, act, gu, slab_ptrs);
    else moe_gemv_kernel<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, 2 * I, D, act, gu, slab_ptrs);
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (out_q8) moe_act_kernel<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else moe_act_kernel<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    const dim3 grid((D + 3) / 4, N * top_k);
    if (act_q8) moe_gemv_kernel<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, D, I, act, ye, slab_ptrs);
    else moe_gemv_kernel<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, D, I, act, ye, slab_ptrs);
}

void moe_combine(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh) { moe_combine_kernel<<<N, 256, 0, s>>>(x, ye, w, top_k, D, ysh); }

void moe_combine_norm(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh, const float* gamma, float eps, float* hout) {
    moe_combine_norm_kernel<<<N, 256, 0, s>>>(x, ye, w, top_k, D, ysh, gamma, eps, hout);
}

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) { argmax_kernel<<<N, 256, 0, s>>>(logits, V, out); }

}  // namespace strata::ling32::gpu
