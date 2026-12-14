// src/q4lite/q4_glue.cu - see q4_glue.hpp
#include "q4_glue.hpp"

#include <cstdint>
#include <cstdlib>

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#else
#include <hip/hip_fp16.h>
#endif

namespace strata::q4lite::gpu {

namespace {
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// block-wide sum of v over blockDim.x threads (<= 1024); every thread gets the result
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];   // fixed order: deterministic
    return r;
}

// grid (N, hc), block 256: one group of D values per block
__global__ void hc_norm_kernel(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn) {
    __shared__ float sh[32];
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const size_t wb = static_cast<size_t>(blockIdx.y) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
}

__global__ void hc_down_act_kernel(float* __restrict__ t, int total, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) t[i] = siluf_(t[i] * inv_hc);
}

__global__ void hc_mix_kernel(const float* __restrict__ u, const float* __restrict__ hn, int hc, int D, float* __restrict__ x) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        s += sigmoidf_(u[at]) * hn[at];
    }
    x[static_cast<size_t>(t) * D + d] = s / static_cast<float>(hc);
}

__global__ void hc_inject_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D) {
    __shared__ float sw[16];
    const int t = blockIdx.y;
    const bool use_sw = (hc <= 16);
    if (use_sw && threadIdx.x < hc) sw[threadIdx.x] = 2.0f * sigmoidf_(raw[t * hc + threadIdx.x] / static_cast<float>(hc));
    __syncthreads();
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const bool aligned16 = ((D & 3) == 0) && (((reinterpret_cast<uintptr_t>(h) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u);
    if (use_sw && aligned16) {
        if (d4 >= (D >> 2)) return;
        const float4 yv = reinterpret_cast<const float4*>(y + static_cast<size_t>(t) * D)[d4];
        for (int c = 0; c < hc; ++c) {
            const float wgt = sw[c];
            float4* hp = reinterpret_cast<float4*>(h + (static_cast<size_t>(t) * hc + c) * D) + d4;
            float4 hv = *hp;
            hv.x = fmaf(yv.x, wgt, hv.x);
            hv.y = fmaf(yv.y, wgt, hv.y);
            hv.z = fmaf(yv.z, wgt, hv.z);
            hv.w = fmaf(yv.w, wgt, hv.w);
            *hp = hv;
        }
    } else {
        if (d4 >= D) return;
        const float yv = y[static_cast<size_t>(t) * D + d4];
        for (int c = 0; c < hc; ++c) {
            const float wgt = use_sw ? sw[c] : (2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc)));
            h[(static_cast<size_t>(t) * hc + c) * D + d4] = fmaf(yv, wgt, h[(static_cast<size_t>(t) * hc + c) * D + d4]);
        }
    }
}

__global__ void hc_repeat_kernel(const float* __restrict__ x, int hc, int D, float* __restrict__ h) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float v = x[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
}

// Fused S8_K embed lookup + FWHT-128 + hc_repeat: Grid (N, D / 256), Block 64 (2 warps = two 128-slices per 256-weight S8_K superblock).
__global__ void __launch_bounds__(64)
k_bw_embed_fwht_hc_s8k(const uint8_t* __restrict__ emb, int D, const int* __restrict__ ids, int N, int hc, float* __restrict__ h) {
    const int t = static_cast<int>(blockIdx.x);
    const int sb = static_cast<int>(blockIdx.y);
    if (t >= N) return;
    const int warp = threadIdx.x >> 5;   // 0 or 1 (128-element slice inside the 256-element superblock)
    const int lane = threadIdx.x & 31;
    const int id = ids[t];
    const int nsb = D >> 8;
    const uint8_t* blk = emb + (static_cast<size_t>(id) * nsb + sb) * 262u;
    const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float dh = __half2float(__ushort_as_half(dh_bits));
    const int g = warp * 2 + (lane >> 4);   // 0..3
    const float eff = dh * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f));
    const int off = warp * 128 + lane * 4;
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 6 + off);
    float v[4] = {
        static_cast<float>(qs[0]) * eff,
        static_cast<float>(qs[1]) * eff,
        static_cast<float>(qs[2]) * eff,
        static_cast<float>(qs[3]) * eff
    };
    strata::ling32::gpu::dev::fwht128_warp(v, lane);
    const int d = sb * 256 + off;
    const float4 v4 = make_float4(v[0], v[1], v[2], v[3]);
    for (int c = 0; c < hc; ++c) {
        *reinterpret_cast<float4*>(h + (static_cast<size_t>(t) * hc + c) * D + d) = v4;
    }
}

// one block per token, E <= 1024 threads (one expert per thread); the top_k rounds pick the max (lowest index on ties)
__global__ void route_topk_kernel(const float* __restrict__ logits, int E, int top_k, int norm_topk, int* __restrict__ idx, float* __restrict__ w) {
    extern __shared__ float sm[];   // [E] probabilities, then 2 x 32 reduction scratch
    float* p = sm;
    float* redv = sm + E;
    int* redi = reinterpret_cast<int*>(sm + E + 32);
    const int t = blockIdx.x, e = threadIdx.x;
    const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : -INFINITY;
    // softmax
    float m = v;
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if ((e & 31) == 0) redv[e >> 5] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) m = fmaxf(m, redv[i]);
    __syncthreads();
    const float ex = e < E ? expf(v - m) : 0.0f;
    float ssum = ex;
    for (int off = 16; off >= 1; off >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, off);
    if ((e & 31) == 0) redv[e >> 5] = ssum;
    __syncthreads();
    ssum = 0.0f;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) ssum += redv[i];
    __syncthreads();
    if (e < E) p[e] = ex / ssum;
    __syncthreads();
    float chosen_sum = 0.0f;
    float outv[16];
    for (int k = 0; k < top_k; ++k) {
        float bv = e < E ? p[e] : -1.0f;
        int bi = e;
        float mv = bv;
        int mi = bi;
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
        __syncthreads();
        mv = -2.0f; mi = 0x7fffffff;
        for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i)
            if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
        __syncthreads();
        if (e == 0) { idx[t * top_k + k] = mi; outv[k] = mv; }
        if (e == mi) p[e] = -1.0f;
        chosen_sum += mv;
        __syncthreads();
    }
    if (e == 0)
        for (int k = 0; k < top_k; ++k) w[t * top_k + k] = norm_topk ? outv[k] / chosen_sum : outv[k];
}

__global__ void moe_merge_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, int top_k, int D, float* __restrict__ y) {
    __shared__ float sw[16];
    __shared__ float s_sg;
    const int t = blockIdx.y;
    const bool use_sw = (top_k <= 16);
    if (use_sw && threadIdx.x < top_k) sw[threadIdx.x] = w[t * top_k + threadIdx.x];
    if (threadIdx.x == 0) s_sg = sigmoidf_(sg[t]);
    __syncthreads();
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const bool aligned16 = ((D & 3) == 0) && (((reinterpret_cast<uintptr_t>(ye) | reinterpret_cast<uintptr_t>(sh) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u);
    if (use_sw && aligned16) {
        if (d4 >= (D >> 2)) return;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, swv = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float wk = sw[k];
            const float4 ev = reinterpret_cast<const float4*>(ye + (static_cast<size_t>(t) * top_k + k) * D)[d4];
            sx = fmaf(wk, ev.x, sx);
            sy = fmaf(wk, ev.y, sy);
            sz = fmaf(wk, ev.z, sz);
            swv = fmaf(wk, ev.w, swv);
        }
        const float4 shv = reinterpret_cast<const float4*>(sh + static_cast<size_t>(t) * D)[d4];
        const float g = s_sg;
        reinterpret_cast<float4*>(y + static_cast<size_t>(t) * D)[d4] =
            make_float4(fmaf(g, shv.x, sx), fmaf(g, shv.y, sy), fmaf(g, shv.z, sz), fmaf(g, shv.w, swv));
    } else {
        if (d4 >= D) return;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float wk = use_sw ? sw[k] : w[t * top_k + k];
            s = fmaf(wk, ye[(static_cast<size_t>(t) * top_k + k) * D + d4], s);
        }
        const size_t at = static_cast<size_t>(t) * D + d4;
        y[at] = fmaf(s_sg, sh[at], s);
    }
}
// grid (hc, N), block 256
__global__ void ple_gate_kernel(const float* __restrict__ key_n, const float* __restrict__ q_n, const float* __restrict__ value, int hc, int D, float* __restrict__ gv) {
    __shared__ float sh[32];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * hc + c) * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += key_n[base + d] * q_n[base + d];
    acc = block_sum(acc, sh);
    float gate = acc / sqrtf(static_cast<float>(D));
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gate);
    for (int d = threadIdx.x; d < D; d += blockDim.x) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
}

// grid (ceil(ch/256), N): element (t, ch)
__global__ void ple_conv_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist, int N, int ch, int K,
                                int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;   // position in this batch; < 0 reads the history (index H + src)
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf_(acc);
}
__global__ void ple_hist_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, int N, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = N + k - H;   // position in the concatenated [hist(H), batch(N)] sequence minus H
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
}  // namespace

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) { ple_gate_kernel<<<dim3(hc, N), 256, 0, s>>>(key_n, q_n, value, hc, D, gv); }
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_conv_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
    ple_hist_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, N, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) { hc_norm_kernel<<<dim3(N, hc), 256, 0, s>>>(h, w, hc, D, eps, hn); }
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    hc_down_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(t, total, 1.0f / static_cast<float>(hc));
}
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) { hc_mix_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(u, hn, hc, D, x); }
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) { const bool a16 = (hc <= 16) && ((D & 3) == 0) && (((reinterpret_cast<uintptr_t>(h) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u); const int n = a16 ? (D >> 2) : D; hc_inject_kernel<<<dim3((n + 255) / 256, N), 256, 0, s>>>(h, y, raw, hc, D); }
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) { hc_repeat_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(x, hc, D, h); }
void embed_fwht_hc_s8k(const uint8_t* embed_s8k, int D, const int* d_ids, int N, int hc, float* h_out, cudaStream_t s) {
    if (N <= 0 || (D & 255) != 0) return;
    k_bw_embed_fwht_hc_s8k<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(D >> 8)), 64, 0, s>>>(embed_s8k, D, d_ids, N, hc, h_out);
}
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    const int thr = ((E + 31) / 32) * 32;
    route_topk_kernel<<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
}
void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    const bool a16 = (top_k <= 16) && ((D & 3) == 0) && (((reinterpret_cast<uintptr_t>(ye) | reinterpret_cast<uintptr_t>(sh) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u);
    const int n = a16 ? (D >> 2) : D;
    moe_merge_kernel<<<dim3((n + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, top_k, D, y);
}

// moe_merge + hc_inject for one token: h[c*D + d] += y[d] * 2 * sigmoid(raw[c] / hc) with y = sum_k w_k ye_k + sigmoid(sg) * sh (the same float operations as the two kernels)
namespace {
__global__ void moe_merge_inject_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, const float* __restrict__ raw, int top_k, int D, int hc,
                                        float* __restrict__ h) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += w[k] * ye[static_cast<size_t>(k) * D + d];
    const float yv = s + sigmoidf_(sg[0]) * sh[d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[c] / static_cast<float>(hc));
        h[static_cast<size_t>(c) * D + d] += yv * wgt;
    }
}
__global__ void moe_merge_inject_n_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg,
                                          const float* __restrict__ raw, int top_k, int D, int hc, float* __restrict__ h) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D) return;
    const float* wt = w + static_cast<size_t>(t) * top_k;
    const float* yet = ye + static_cast<size_t>(t) * top_k * D;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += wt[k] * yet[static_cast<size_t>(k) * D + d];
    const float yv = s + sigmoidf_(sg[t]) * sh[static_cast<size_t>(t) * D + d];
    const float* rawt = raw + static_cast<size_t>(t) * hc;
    float* ht = h + static_cast<size_t>(t) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(rawt[c] / static_cast<float>(hc));
        ht[static_cast<size_t>(c) * D + d] += yv * wgt;
    }
}
}  // namespace
void moe_merge_inject(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int top_k, int D, int hc, float* h, cudaStream_t s) {
    moe_merge_inject_kernel<<<(D + 255) / 256, 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
}
void moe_merge_inject_n(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s) {
    if (N <= 1) { moe_merge_inject(ye, w, sh, sg, raw, top_k, D, hc, h, s); return; }
    moe_merge_inject_n_kernel<<<dim3((D + 255) / 256, static_cast<unsigned>(N)), 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
}

// ---- multi-block argmax
namespace {
constexpr int kArgSlots = 4096, kArgNb = 64, kArgThr = 256;
__device__ float g_arg_v[kArgSlots * kArgNb];
__device__ int g_arg_i[kArgSlots * kArgNb];
__device__ unsigned g_arg_ctr[kArgSlots];

__device__ __forceinline__ void arg_better(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// grid (nb, N), block 256: block b scans [b * per_block, +per_block) of its row (thread-strided: the first index of a thread's equal maxima wins), the last block to finish merges the nb partials
__global__ void __launch_bounds__(kArgThr) k_argmax_par(const float* __restrict__ logits, int V, int per_block, int* __restrict__ out, int slot) {
    const int row = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const int sl = slot + row;
    const float* r = logits + static_cast<size_t>(row) * V;
    const int lo = b * per_block, hi = min(V, lo + per_block);
    float bv = -3.402823466e+38f;
    int bi = 0;
    for (int i = lo + threadIdx.x; i < hi; i += kArgThr)
        if (r[i] > bv) { bv = r[i]; bi = i; }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        arg_better(bv, bi, ov, oi);
    }
    __shared__ float sv[kArgThr / 32];
    __shared__ int si[kArgThr / 32];
    __shared__ bool last;
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = sv[0];
        int i = si[0];
        for (int w = 1; w < kArgThr / 32; ++w) arg_better(v, i, sv[w], si[w]);
        g_arg_v[sl * kArgNb + b] = v;
        g_arg_i[sl * kArgNb + b] = i;
        __threadfence();
        last = atomicAdd(&g_arg_ctr[sl], 1u) == static_cast<unsigned>(nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {   // warp 0 merges the nb (<= 64) partials: lane l takes l and l + 32
        float v = -3.402823466e+38f;
        int i = 0;
        for (int k = threadIdx.x; k < nb; k += 32) arg_better(v, i, ((volatile const float*)g_arg_v)[sl * kArgNb + k], ((volatile const int*)g_arg_i)[sl * kArgNb + k]);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, i, o);
            arg_better(v, i, ov, oi);
        }
        if (threadIdx.x == 0) {
            out[row] = i;
            g_arg_ctr[sl] = 0;
        }
    }
}
}  // namespace

void argmax_rows_par(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    const int nb = min(kArgNb, max(1, (V + 4095) / 4096));
    const int per_block = (V + nb - 1) / nb;
    k_argmax_par<<<dim3(nb, N), kArgThr, 0, s>>>(logits, V, per_block, out, slot);
}

void argmax_rows_q4(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    static const bool par = [] { const char* e = std::getenv("STRATA_Q4_D_ARGMAX"); return !(e && e[0] == '0'); }();
    if (par) argmax_rows_par(logits, N, V, out, slot, s);
    else strata::ling32::gpu::argmax_rows(logits, N, V, out, s);
}

}  // namespace strata::q4lite::gpu
