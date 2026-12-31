// gpu: attention and KV kernels (store, scores/softmax/out, decode split+combine, pack, f32->f16, fa_batched)
#pragma once
#include "strata/kernels/kv_fp8.hpp"

namespace strata::nemotron {
namespace {

// ---------------------------------------------------------------- kernels
__global__ void k_kv_store(const float* k, const float* v, __half* kc, __half* vc, int kv_dim) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < kv_dim) {
        kc[i] = __float2half(k[i]);
        vc[i] = __float2half(v[i]);
    }
}

// batched: n tokens of kv_dim each -> one launch per layer instead of n
__global__ void k_kv_store_b(const float* k, const float* v, __half* kc, __half* vc, int kv_dim, int n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n * (size_t)kv_dim;
    if (idx >= total) return;
    kc[idx] = __float2half(k[idx]);
    vc[idx] = __float2half(v[idx]);
}

// E4M3 KV store (STRATA_NEMO_KV_MIX): each kv head's HD values get scale = fp16(amax / 448) and
// code = kv_fp8_from_f32(x / scale); the scale is rounded to fp16 first so the decode multiplies by it exactly.
__device__ __forceinline__ void kv8_quant(const float* k, const float* v, uint8_t* kc, uint8_t* vc, __half* ksc,
                                          __half* vsc, int idx, int d, int kvh, size_t sc_off, float* sh_k, float* sh_v,
                                          int nthreads) {
    sh_k[d] = fabsf(k[idx]);
    sh_v[d] = fabsf(v[idx]);
    __syncthreads();
    for (int off = nthreads >> 1; off > 0; off >>= 1) {
        if (d < off) {
            sh_k[d] = fmaxf(sh_k[d], sh_k[d + off]);
            sh_v[d] = fmaxf(sh_v[d], sh_v[d + off]);
        }
        __syncthreads();
    }
    const float ks = sh_k[0] > 0.0f ? sh_k[0] / strata::kernels::kKvFp8Max : 1.0f;
    const float vs = sh_v[0] > 0.0f ? sh_v[0] / strata::kernels::kKvFp8Max : 1.0f;
    const __half ksh = __float2half(ks);
    const __half vsh = __float2half(vs);
    const float ksf = __half2float(ksh);
    const float vsf = __half2float(vsh);
    kc[idx] = ksf > 0.0f ? strata::kernels::kv_fp8_from_f32(k[idx] / ksf) : 0;
    vc[idx] = vsf > 0.0f ? strata::kernels::kv_fp8_from_f32(v[idx] / vsf) : 0;
    if (d == 0) {
        ksc[sc_off + kvh] = ksh;
        vsc[sc_off + kvh] = vsh;
    }
}

// one token: grid = (kv heads), block = HD (128)
__global__ void k_kv_store8(const float* k, const float* v, uint8_t* kc, uint8_t* vc, __half* ksc, __half* vsc,
                            int HD) {
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float sh_k[128], sh_v[128];
    kv8_quant(k, v, kc, vc, ksc, vsc, kvh * HD + d, d, kvh, 0, sh_k, sh_v, 128);
}

// batched: grid = (tokens, kv heads), block = HD (128); the scales are indexed [token][kv head]
__global__ void k_kv_store8_b(const float* k, const float* v, uint8_t* kc, uint8_t* vc, __half* ksc, __half* vsc,
                              int kv_dim, int HD) {
    const int i = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    __shared__ float sh_k[128], sh_v[128];
    kv8_quant(k, v, kc, vc, ksc, vsc, i * kv_dim + kvh * HD + d, d, kvh, (size_t)i * gridDim.y, sh_k, sh_v, 128);
}

__global__ void k_attn_scores(const float* q, const __half* kc, float* scores, int n_head, int kvh, int klen,
                              int n_pos, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= n_pos) return;
    const int kv = h / (n_head / kvh);
    const float* qh = q + h * klen;
    const __half* kt = kc + ((size_t)t * kvh + kv) * klen;
    float s = 0.0f;
    for (int d = 0; d < klen; ++d) s += qh[d] * __half2float(kt[d]);
    scores[(size_t)h * n_pos + t] = s * scale;
}

__global__ void k_attn_softmax(float* scores, int n_pos, int n_head) {
    const int h = blockIdx.x;
    float* s = scores + (size_t)h * n_pos;
    __shared__ float red[256];
    const int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int t = tid; t < n_pos; t += blockDim.x) mx = fmaxf(mx, s[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int t = tid; t < n_pos; t += blockDim.x) {
        const float e = __expf(s[t] - m);
        s[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();
    for (int t = tid; t < n_pos; t += blockDim.x) s[t] *= inv;
}

__global__ void k_attn_out(const float* scores, const __half* vc, float* out, int n_head, int kvh, int vlen, int n_pos) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= vlen) return;
    const int kv = h / (n_head / kvh);
    const float* p = scores + (size_t)h * n_pos;
    const size_t stride = (size_t)kvh * vlen;
    const __half* v = vc + (size_t)kv * vlen + d;
    float acc = 0.0f;
    for (int t = 0; t < n_pos; ++t) acc += p[t] * __half2float(v[(size_t)t * stride]);
    out[h * vlen + d] = acc;
}

// ---- decode attention, split over the KV prefix
// The old per-token path read K/V with a stride of kv_dim halfs between neighbouring threads (no coalescing: the
// 200k prefix cost ~150 ms of a ~170 ms decode step). Here the prefix is split across blocks: a block (512
// threads = 16 warps) owns one kv head, warp g is query head g and its 32 lanes cover the 128 head_dim as 4
// contiguous values each, so a warp reads a full 256-byte K/V row coalesced. Online softmax per head; the
// partial (m, l, acc) are combined in a second kernel.
__global__ void k_decode_attn_split(const float* __restrict__ q, const __half* __restrict__ kc,
                                    const __half* __restrict__ vc, int kv_dim, int n_pos, int split, float scale,
                                    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l) {
    const int s = blockIdx.x, hkv = blockIdx.y;
    const int g = threadIdx.x >> 4, l = threadIdx.x & 15;   // 16 heads: a 16-lane sub-warp owns one head, 8 dims each
    const int h = hkv * 16 + g;
    const int d0 = l * 8;
    const float* qh = q + h * 128 + d0;
    float qv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = qh[k];
    const int per = (n_pos + split - 1) / split;
    const int p0 = s * per;
    const int p1 = p0 + per < n_pos ? p0 + per : n_pos;
    float m = -INFINITY, lsum = 0.0f, ac[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) ac[k] = 0.0f;
    const int base = hkv * 128 + d0;
    int p = p0;
    // 4 positions per iteration (ILP 4 on the 4-step shuffle tree); 8 dims per lane = one 128-bit load per row
    for (; p + 3 < p1; p += 4) {
        float dv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 ku = *reinterpret_cast<const uint4*>(kc + (size_t)(p + j) * kv_dim + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&ku);
            float acc_ = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(h2[i]);
                acc_ += qv[2 * i] * f.x + qv[2 * i + 1] * f.y;
            }
            dv[j] = acc_;
        }
#pragma unroll
        for (int st_ = 8; st_ > 0; st_ >>= 1) {
            dv[0] += __shfl_xor_sync(0xffffffffu, dv[0], st_);
            dv[1] += __shfl_xor_sync(0xffffffffu, dv[1], st_);
            dv[2] += __shfl_xor_sync(0xffffffffu, dv[2], st_);
            dv[3] += __shfl_xor_sync(0xffffffffu, dv[3], st_);
        }
        dv[0] *= scale; dv[1] *= scale; dv[2] *= scale; dv[3] *= scale;
        const float mn = fmaxf(m, fmaxf(fmaxf(dv[0], dv[1]), fmaxf(dv[2], dv[3])));
        const float alpha = m == -INFINITY ? 0.0f : __expf(m - mn);
        const float e0 = __expf(dv[0] - mn), e1 = __expf(dv[1] - mn), e2 = __expf(dv[2] - mn), e3 = __expf(dv[3] - mn);
        lsum = lsum * alpha + (e0 + e1) + (e2 + e3);
        const float ev[4] = {e0, e1, e2, e3};
#pragma unroll
        for (int k = 0; k < 8; ++k) ac[k] *= alpha;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 vu = *reinterpret_cast<const uint4*>(vc + (size_t)(p + j) * kv_dim + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&vu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(h2[i]);
                ac[2 * i] += ev[j] * f.x;
                ac[2 * i + 1] += ev[j] * f.y;
            }
        }
        m = mn;
    }
    for (; p < p1; ++p) {
        const uint4 ku = *reinterpret_cast<const uint4*>(kc + (size_t)p * kv_dim + base);
        const __half2* h2 = reinterpret_cast<const __half2*>(&ku);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            dot += qv[2 * i] * f.x + qv[2 * i + 1] * f.y;
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float sc = dot * scale;
        const float mn = fmaxf(m, sc);
        const float alpha = m == -INFINITY ? 0.0f : __expf(m - mn);
        const float pv = __expf(sc - mn);
        lsum = lsum * alpha + pv;
        const uint4 vu = *reinterpret_cast<const uint4*>(vc + (size_t)p * kv_dim + base);
        const __half2* vh = reinterpret_cast<const __half2*>(&vu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(vh[i]);
            ac[2 * i] = ac[2 * i] * alpha + pv * f.x;
            ac[2 * i + 1] = ac[2 * i + 1] * alpha + pv * f.y;
        }
        m = mn;
    }
    const size_t idx = (size_t)(s * (int)gridDim.y + hkv) * 16 + (size_t)g;
    float* pa = part_acc + idx * 128 + d0;
#pragma unroll
    for (int k = 0; k < 8; ++k) pa[k] = ac[k];
    if (l == 0) {
        part_m[idx] = m;
        part_l[idx] = lsum;
    }
}

__global__ void k_decode_attn_combine(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                      const float* __restrict__ part_l, int split, int kvh, float* __restrict__ out) {
    const int hkv = blockIdx.x;
    const int dim = threadIdx.x;   // 0..127
    for (int g = 0; g < 16; ++g) {
        const int h = hkv * 16 + g;
        float mx = -INFINITY;
        for (int s = 0; s < split; ++s) mx = fmaxf(mx, part_m[(size_t)(s * kvh + hkv) * 16 + g]);
        float l = 0.0f, acc = 0.0f;
        for (int s = 0; s < split; ++s) {
            const size_t idx = (size_t)(s * kvh + hkv) * 16 + g;
            const float w = __expf(part_m[idx] - mx);
            l += part_l[idx] * w;
            acc += w * part_acc[idx * 128 + dim];
        }
        out[h * 128 + dim] = acc / l;
    }
}

// Pack the visible prefix of K/V for the flash-attention kernel: it wants [kv head][position][head dim],
// while the context keeps them by position ([position][kv head][head dim]).
__global__ void k_pack_kv(const __half* src, __half* dst, int kv_dim, int HKV, int HD, int P) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int d = idx % HD;
    const int j = (idx / HD) % P;
    const int kvh = idx / (HD * P);
    if (kvh >= HKV) return;
    // the visible prefix starts at position 0, so the source is read from the first position
    dst[idx] = src[(size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)HD + (size_t)d];
}

// STRATA_NEMO_KV_MIX: the same pack from the E4M3 cache, decoding with the per (position, kv head) fp16 scale
__global__ void k_pack_kv8(const uint8_t* src, const __half* sc, __half* dst, int kv_dim, int HKV, int HD, int P) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int d = idx % HD;
    const int j = (idx / HD) % P;
    const int kvh = idx / (HD * P);
    if (kvh >= HKV) return;
    const uint8_t q = src[(size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)HD + (size_t)d];
    dst[idx] = __float2half(strata::kernels::kv_fp8_to_f32(q) * __half2float(sc[(size_t)j * (size_t)HKV + kvh]));
}

__global__ void k_f32_to_f16(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half(src[i]);
}

// Flash-attention for the batched prefill (FP32): a block keeps 16 query tokens, every thread owns one key and
// walks the visible prefix, so the K/V pages are read once per 16 queries instead of once per query.
#define FA_TT 16
#define FA_KB 128
#define FA_HD 128
#define FA_VD 128
__global__ void k_fa_batched(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                             float* __restrict__ out, int T, int P, int p0, int H, int HD, int VD, int kv_dim, int kvh,
                             float scale) {
    const int h = blockIdx.x;
    const int i0 = blockIdx.y * FA_TT;
    const int tid = threadIdx.x;
    __shared__ float sq[FA_TT][FA_HD];
    __shared__ float sp[FA_TT][FA_KB];
    __shared__ float so[FA_TT][FA_VD];
    __shared__ float sm[FA_TT], sl[FA_TT];

    for (int idx = tid; idx < FA_TT * FA_HD; idx += blockDim.x) {
        const int t = idx / FA_HD, c = idx % FA_HD;
        const int i = i0 + t;
        sq[t][c] = (i < T) ? q[((size_t)i * H + h) * HD + c] : 0.0f;
    }
    if (tid < FA_TT) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    __syncthreads();

    for (int j0 = 0; j0 < P; j0 += FA_KB) {
        const int j = j0 + tid;
        float acc[FA_TT];
#pragma unroll
        for (int t = 0; t < FA_TT; ++t) acc[t] = 0.0f;
        if (j < P) {
            const __half* krow = kc + (size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)HD;
            for (int c = 0; c < HD; ++c) {
                const float kv = __half2float(krow[c]);
#pragma unroll
                for (int t = 0; t < FA_TT; ++t) acc[t] += sq[t][c] * kv;
            }
        }
#pragma unroll
        for (int t = 0; t < FA_TT; ++t) {
            const int i = i0 + t;
            const bool vis = (i < T) && (j <= p0 + i);
            sp[t][tid] = (j < P && vis) ? acc[t] * scale : -INFINITY;
        }
        __syncthreads();

        for (int t = tid; t < FA_TT; t += blockDim.x) {
            float m = -INFINITY;
            for (int c = 0; c < FA_KB; ++c) {
                const int j = j0 + c;
                if (j < P && sp[t][c] > m) m = sp[t][c];
            }
            float sum = 0.0f;
            const float m_new = fmaxf(sm[t], m);
            if (m_new > -INFINITY) {
                const float corr = (sm[t] > -INFINITY) ? __expf(sm[t] - m_new) : 0.0f;
                for (int c = 0; c < FA_KB; ++c) {
                    const int j = j0 + c;
                    if (j < P) {
                        const float p = __expf(sp[t][c] - m_new);
                        sp[t][c] = p;
                        sum += p;
                    }
                }
                sl[t] = sl[t] * corr + sum;
            }
            sm[t] = m_new;
        }
        __syncthreads();

        if (j < P) {
            const __half* vrow = vc + (size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)VD;
            for (int c = 0; c < VD; ++c) {
                const float vv = __half2float(vrow[c]);
#pragma unroll
                for (int t = 0; t < FA_TT; ++t) so[t][c] += sp[t][tid] * vv;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < FA_TT * FA_VD; idx += blockDim.x) {
        const int t = idx / FA_VD, c = idx % FA_VD;
        const int i = i0 + t;
        if (i < T) out[((size_t)i * H + h) * VD + c] = (sl[t] > 0.0f) ? so[t][c] / sl[t] : 0.0f;
    }
}


}  // namespace
}  // namespace strata::nemotron
