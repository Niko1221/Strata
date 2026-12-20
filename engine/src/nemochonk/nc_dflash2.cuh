#pragma once
// engine/src/nemochonk/nc_dflash2.cuh - DFlash2 block-diffusion drafter for NemoChonk (CUDA)
// Implements exact DFlash2DraftModel (5L BF16, 4-tap group-16 dynamic causal conv,
// sliding-window ring KV cache for 5 block_readout taps, target lm_head scoring).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>

#include "../image/vae/safetensors_lite.hpp"

namespace strata::nemochonk {

// ---- CUDA Kernels for DFlash2 ----

// Exact block_readout tap matching nc_wide_read_rmsnorm (prebaked ? p : sigmoid(p), no RMSNorm).
// Writes n_cap tokens starting at tok_start into taps_out[(t * 5 + tap_idx) * H + i].
__global__ void k_df2_capture_taps(const float* __restrict__ streams,
                                   const float* __restrict__ read_param,
                                   __nv_bfloat16* __restrict__ taps_out,
                                   int tok_start, int n_cap, int tap_idx, int H, int R, bool prebaked) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_cap || i >= H) return;
    __shared__ float sf[8];
    if (threadIdx.x < R) {
        float p = read_param[threadIdx.x];
        sf[threadIdx.x] = prebaked ? p : (1.0f / (1.0f + expf(-p)));
    }
    __syncthreads();
    const float* st = streams + ((size_t)(tok_start + t) * R) * H;
    float mix = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) mix = fmaf(st[(size_t)r * H + i], sf[r], mix);
    }
    taps_out[((size_t)t * 5 + tap_idx) * H + i] = __float2bfloat16(mix);
}

__global__ void k_df2_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ y,
                                   int T, int H, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + (size_t)t * H;
    __nv_bfloat16* yr = y + (size_t)t * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        yr[i] = __float2bfloat16(v);
    }
}

// 4-tap group-16 dynamic causal pre-conv:
// base shape [2, 4, H], dyn shape [T, 2, 4, groups] where groups = H / 16 (192).
__global__ void k_df2_conv4_pre(const __nv_bfloat16* __restrict__ z,
                                const __nv_bfloat16* __restrict__ dyn,
                                const __nv_bfloat16* __restrict__ base,
                                __nv_bfloat16* __restrict__ out,
                                int T, int H, int group_size) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int groups = H / group_size;
    const int dyn_stride = 2 * 4 * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride; // phase 0: offset 0
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        int g = c / group_size;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (t >= k) {
                float bw = __bfloat162float(base[(size_t)k * H + c]);
                float dw = __bfloat162float(dr[(size_t)k * groups + g]);
                float zv = __bfloat162float(z[(size_t)(t - k) * H + c]);
                acc = fmaf(bw + dw, zv, acc);
            }
        }
        out[(size_t)t * H + c] = __float2bfloat16(acc);
    }
}

// 4-tap group-16 dynamic causal post-conv + residual add:
// base[1, k, c] + dyn[t, 1, k, g]
__global__ void k_df2_conv4_post_add(const __nv_bfloat16* __restrict__ z,
                                     const __nv_bfloat16* __restrict__ dyn,
                                     const __nv_bfloat16* __restrict__ base,
                                     __nv_bfloat16* __restrict__ x,
                                     int T, int H, int group_size) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int groups = H / group_size;
    const int dyn_stride = 2 * 4 * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride + 4 * groups; // phase 1
    const __nv_bfloat16* b1 = base + (size_t)4 * H;                     // phase 1
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        int g = c / group_size;
        float acc = __bfloat162float(x[(size_t)t * H + c]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (t >= k) {
                float bw = __bfloat162float(b1[(size_t)k * H + c]);
                float dw = __bfloat162float(dr[(size_t)k * groups + g]);
                float zv = __bfloat162float(z[(size_t)(t - k) * H + c]);
                acc = fmaf(bw + dw, zv, acc);
            }
        }
        x[(size_t)t * H + c] = __float2bfloat16(acc);
    }
}

// RMSNorm per head + optional RoPE for Q/K (in-place). `pos` is a device pair [anchor_pos, kv_len]: the
// drafter forward reads its changing inputs from device memory so that it can be replayed as a CUDA graph.
__global__ void k_df2_qk_norm_rope(__nv_bfloat16* __restrict__ q,
                                   __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ q_norm,
                                   const __nv_bfloat16* __restrict__ k_norm,
                                   int T, int n_heads, int n_kv_heads, int head_dim,
                                   const int* __restrict__ pos, float theta, float eps, bool apply_rope) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    bool is_q = (h < n_heads);
    int head_idx = is_q ? h : (h - n_heads);
    if (!is_q && head_idx >= n_kv_heads) return;

    __nv_bfloat16* vec = is_q
        ? (q + ((size_t)t * n_heads + head_idx) * head_dim)
        : (k + ((size_t)t * n_kv_heads + head_idx) * head_dim);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    int i = threadIdx.x; // head_dim == 128
    float v = __bfloat162float(vec[i]);
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    v = v * smem[0] * __bfloat162float(nw[i]);

    if (apply_rope) {
        int half = head_dim >> 1;
        int pair = (i < half) ? i : (i - half);
        float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)head_dim);
        float ang = (float)(pos[0] + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        __shared__ float tmp[128];
        tmp[i] = v;
        __syncthreads();
        if (i < half) {
            v = tmp[i] * c - tmp[i + half] * s;
        } else {
            v = tmp[i - half] * s + tmp[i] * c;
        }
    }
    vec[i] = __float2bfloat16(v);
}

// K RMSNorm + optional RoPE + write K and V into ring KV cache at (pos0 + t) % window
__global__ void k_df2_kv_ingest_write(const __nv_bfloat16* __restrict__ k_in,
                                      const __nv_bfloat16* __restrict__ v_in,
                                      const __nv_bfloat16* __restrict__ k_norm,
                                      __nv_bfloat16* __restrict__ k_ring,
                                      __nv_bfloat16* __restrict__ v_ring,
                                      int n, int n_kv_heads, int head_dim,
                                      int pos0, int window, float theta, float eps, bool apply_rope) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x; // 0..127
    if (t >= n || h >= n_kv_heads) return;

    const __nv_bfloat16* kv = k_in + ((size_t)t * n_kv_heads + h) * head_dim;
    float v = __bfloat162float(kv[i]);
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    v = v * smem[0] * __bfloat162float(k_norm[i]);

    if (apply_rope) {
        int half = head_dim >> 1;
        int pair = (i < half) ? i : (i - half);
        float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)head_dim);
        float ang = (float)(pos0 + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        __shared__ float tmp[128];
        tmp[i] = v;
        __syncthreads();
        if (i < half) {
            v = tmp[i] * c - tmp[i + half] * s;
        } else {
            v = tmp[i - half] * s + tmp[i] * c;
        }
    }
    int slot = (pos0 + t) % window;
    size_t dst_off = ((size_t)slot * n_kv_heads + h) * head_dim + i;
    k_ring[dst_off] = __float2bfloat16(v);
    v_ring[dst_off] = v_in[((size_t)t * n_kv_heads + h) * head_dim + i];
}

// Online-softmax non-causal attention over [k_ring[ctx_start..ctx_end-1], k_blk[0..T-1]], part 1 of 2.
// ctx_end = min(pos[1], pos[0]) and ctx_start = ctx_end - window come from the device pair `pos`, and the
// context is always cut into n_split ranges (blockIdx.z; empty ranges exit at once), so the launch has a fixed
// shape and the forward can be replayed as a CUDA graph.
// Grid: (T, n_heads, n_split), Block: 128 threads = 4 warps; a lane holds 4 of the head_dim elements and the
// dot product is a warp shuffle (no barrier per key). Warp w takes the keys ks + w, ks + w + 4, ... and the block
// keys j == w (mod 4); the 4 warps merge once through shared memory and the range writes (m, l, acc).
__global__ void k_df2_ring_attn_part(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ k_ring,
                                     const __nv_bfloat16* __restrict__ v_ring,
                                     const __nv_bfloat16* __restrict__ k_blk,
                                     const __nv_bfloat16* __restrict__ v_blk,
                                     float* __restrict__ part_m, float* __restrict__ part_l,
                                     float* __restrict__ part_acc,
                                     int T, const int* __restrict__ pos, int window,
                                     int n_split, int n_heads, int n_kv_heads, int head_dim) {
    const int t = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = rsqrtf((float)head_dim);
    const int ctx_end = min(pos[1], pos[0]);
    const int ctx_start = max(0, ctx_end - window);

    const uint2 qu = *reinterpret_cast<const uint2*>(q + ((size_t)t * n_heads + h) * head_dim + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));

    const int nctx = ctx_end - ctx_start;
    const int per = (nctx + n_split - 1) / n_split;
    const int ks = ctx_start + s * per;
    const int ke = min(ctx_end, ks + per);
    const size_t kv_off = (size_t)kv_h * head_dim;
    float m_max = -1e30f, l_sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint2 ku = *reinterpret_cast<const uint2*>(kp + lane * 4);
        const uint2 vu = *reinterpret_cast<const uint2*>(vp + lane * 4);
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
        float prod = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        const float sc = prod * scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(sc - m_new);
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        l_sum = l_sum * alpha + beta;
        a0 = a0 * alpha + beta * v01.x;
        a1 = a1 * alpha + beta * v01.y;
        a2 = a2 * alpha + beta * v23.x;
        a3 = a3 * alpha + beta * v23.y;
        m_max = m_new;
    };

    for (int p = ks + warp; p < ke; p += 4) {
        const size_t off = (size_t)(p % window) * n_kv_heads * head_dim + kv_off;
        attend(k_ring + off, v_ring + off);
    }
    for (int j = warp; j < T; j += 4) {
        const size_t off = ((size_t)j * n_kv_heads + kv_h) * head_dim;
        attend(k_blk + off, v_blk + off);
    }

    __shared__ float sm[4], sl[4], sa[4][128];
    if (lane == 0) { sm[warp] = m_max; sl[warp] = l_sum; }
    sa[warp][lane * 4 + 0] = a0;
    sa[warp][lane * 4 + 1] = a1;
    sa[warp][lane * 4 + 2] = a2;
    sa[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const int i = threadIdx.x;   // 0..head_dim-1
    float gm = sm[0], gl = 0.0f, ga = 0.0f;
    for (int w = 1; w < 4; ++w) gm = fmaxf(gm, sm[w]);
    for (int w = 0; w < 4; ++w) {
        const float wgt = expf(sm[w] - gm);
        gl += sl[w] * wgt;
        ga += sa[w][i] * wgt;
    }
    const size_t base = ((size_t)s * T + t) * n_heads + h;
    part_m[base] = gm;
    part_l[base] = gl;
    part_acc[base * head_dim + i] = ga;
}

// Part 2 of 2: merge the n_split ranges of one (row, head) and normalize.
// Grid: (T, n_heads), Block: head_dim threads.
__global__ void k_df2_ring_attn_merge(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                      const float* __restrict__ part_acc,
                                      __nv_bfloat16* __restrict__ out,
                                      int T, int n_split, int n_heads, int head_dim) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float m = -1e30f, l = 0.0f, a = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const size_t base = ((size_t)s * T + t) * n_heads + h;
        const float ms = part_m[base], ls = part_l[base];
        const float mn = fmaxf(m, ms);
        const float alpha = expf(m - mn), beta = expf(ms - mn);
        a = a * alpha + beta * part_acc[base * head_dim + i];
        l = l * alpha + beta * ls;
        m = mn;
    }
    out[((size_t)t * n_heads + h) * head_dim + i] = __float2bfloat16(l > 0.0f ? (a / l) : 0.0f);
}

// Single-pass top-32 candidates + exact tail (m_all, l_all) per logit row for CandidateSelector.
// Grid: req_depth blocks, Block: 1024 threads (32 warps).
__global__ void __launch_bounds__(1024) k_df2_top32_tail(const float* __restrict__ logits, int V,
                                                         int32_t* __restrict__ cand_ids,
                                                         float* __restrict__ cand_vals,
                                                         float* __restrict__ tail_ml) {
    const int r = blockIdx.x;
    const float* row = logits + (size_t)r * V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Single coalesced pass over V: online softmax + per-thread top-4
    float m = -1e30f, s = 0.0f;
    float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int i = tid; i < V; i += 1024) {
        float v = row[i];
        if (v > m) {
            s = s * expf(m - v) + 1.0f;
            m = v;
        } else {
            s += expf(v - m);
        }
        if (v > b3) {
            if (v > b0)      { b3 = b2; i3 = i2; b2 = b1; i2 = i1; b1 = b0; i1 = i0; b0 = v; i0 = i; }
            else if (v > b1) { b3 = b2; i3 = i2; b2 = b1; i2 = i1; b1 = v; i1 = i; }
            else if (v > b2) { b3 = b2; i3 = i2; b2 = v; i2 = i; }
            else             { b3 = v;  i3 = i; }
        }
    }

    // Reduce online softmax across warp then block
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffff, m, off);
        float os = __shfl_down_sync(0xffffffff, s, off);
        float nm = fmaxf(m, om);
        s = s * expf(m - nm) + os * expf(om - nm);
        m = nm;
    }
    __shared__ float sm_m[32];
    __shared__ float sm_s[32];
    if (lane == 0) { sm_m[warp] = m; sm_s[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        float vm = sm_m[lane];
        float vs = sm_s[lane];
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffff, vm, off);
            float os = __shfl_down_sync(0xffffffff, vs, off);
            float nm = fmaxf(vm, om);
            vs = vs * expf(vm - nm) + os * expf(om - nm);
            vm = nm;
        }
        if (lane == 0) {
            tail_ml[2 * r + 0] = vm;
            tail_ml[2 * r + 1] = vs;
        }
    }

    // 2. Gather per-thread top-1 into shared memory [1024] -> warp 0 picks top-32.
    //    (Using b0..b3: each thread stores its top-4? Just top-1 per thread is 1024 slots;
    //     to avoid collisions, each warp puts its top-8 into sh_v[256].)
    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    // Simple warp-local top-8 selection over the 32 lanes' top-4 (in registers)
    for (int k = 0; k < 8; ++k) {
        float tv = b0;
        int32_t ti = i0;
        float wv = tv;
        int32_t wi = ti;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            sh_v[warp * 8 + k] = wv;
            sh_i[warp * 8 + k] = wi;
        }
        if (ti == wi) {
            b0 = b1; i0 = i1;
            b1 = b2; i1 = i2;
            b2 = b3; i2 = i3;
            b3 = -1e30f; i3 = -1;
        }
    }
    __syncthreads();

    // 3. Warp 0 selects final top-32 from the 256 warp-top-8 candidates (8 per lane)
    if (warp == 0) {
        float lv[8];
        int32_t li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lv[j] = sh_v[lane + 32 * j];
            li[j] = sh_i[lane + 32 * j];
        }
        for (int k = 0; k < 32; ++k) {
            float mv = lv[0];
            int32_t mi = li[0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (lv[j] > mv) { mv = lv[j]; mi = li[j]; }
            }
            float wv = mv;
            int32_t wi = mi;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                cand_ids[r * 32 + k] = wi;
                cand_vals[r * 32 + k] = wv;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (li[j] == wi) { lv[j] = -1e30f; li[j] = -1; }
            }
        }
    }
}

// Bilinear CandidateSelector: 1 CTA of 1024 threads (32 warps = 32 candidates) walks d = 0..n_drafts-1.
// score(c) = raw(c) + sum_k pred[prev][k] * g[d][k] * succ[c][k].
__global__ void __launch_bounds__(1024) k_df2_bilinear_select(
    int anchor_id, int n_drafts, int nv, int rank,
    const int32_t* __restrict__ cand_ids,   // [n_drafts, 32]
    const float* __restrict__ cand_vals,    // [n_drafts, 32]
    const float* __restrict__ tail_ml,      // [n_drafts, 2] (gm, sumexp_all)
    const __nv_bfloat16* __restrict__ g,    // [n_drafts, 256]
    const __nv_bfloat16* __restrict__ pred, // [V, 256]
    const __nv_bfloat16* __restrict__ succ, // [V, 256]
    int32_t* __restrict__ ids_out,          // [n_drafts]
    float* __restrict__ prob_out) {         // [n_drafts]
    __shared__ __align__(16) float pg[256];
    __shared__ float sc_sh[32];
    __shared__ int32_t prev_s;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    for (int d = 0; d < n_drafts; ++d) {
        const int32_t prev = (d == 0) ? anchor_id : prev_s;
        if (tid < rank) {
            float pv = (prev >= 0 && prev < nv) ? __bfloat162float(pred[(size_t)prev * rank + tid]) : 0.0f;
            float gv = __bfloat162float(g[(size_t)d * rank + tid]);
            pg[tid] = pv * gv;
        }
        __syncthreads();

        const int32_t id = cand_ids[d * 32 + warp];
        float dot = 0.0f;
        if (id >= 0 && id < nv) {
            const uint4 sv = *(reinterpret_cast<const uint4*>(succ + (size_t)id * rank) + lane);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(pg[lane * 8 + j], __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h[j])), dot);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        }
        if (lane == 0) sc_sh[warp] = cand_vals[d * 32 + warp] + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = sc_sh[lane];
            int32_t bi = cand_ids[d * 32 + lane];
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                ids_out[d] = bi;
                // Approximate probability of winner using raw tail sumexp
                float gm = tail_ml[2 * d + 0];
                float tot = tail_ml[2 * d + 1];
                float raw_win = cand_vals[d * 32 + 0];
                for (int k = 0; k < 32; ++k) {
                    if (cand_ids[d * 32 + k] == bi) { raw_win = cand_vals[d * 32 + k]; break; }
                }
                prob_out[d] = (tot > 0.0f) ? (expf(raw_win - gm) / tot) : 0.5f;
                prev_s = bi;
            }
        }
        __syncthreads();
    }
}

// Tree-DFlash2 draft from the CandidateSelector outputs (the port of TensorFold nc_df2_tree_walk).
// Draft slot s (0-based, row s+1 of the block) carries the 32 top candidates of the block row; they are the same
// for every branch because the block is drafted with mask tokens. Scored for a predecessor token `prev`:
//     score(c) = raw(c) + (pred[prev] * g[s]) . succ[c],  p(c) = softmax over the 32 scores.
// The walk starts at the root (the anchor token), keeps the root_branch best children of the root and
// deep_branch best children of every node it adds, and always expands the frontier entry with the highest
// cumulative probability, up to max_nodes nodes (a child never has a higher cumulative probability than its
// parent, so the added order is parent-closed).
// One block of 256 threads. Output rows 1..n are the nodes in the order they were added (a parent always
// precedes its children); row 0 is the root.
__global__ void __launch_bounds__(256) k_df2_tree_walk(
    int anchor_id, int n_slots, int nv, int rank,
    const int32_t* __restrict__ cand_ids,   // [n_slots, 32]
    const float* __restrict__ cand_vals,    // [n_slots, 32]
    const __nv_bfloat16* __restrict__ g,    // [n_slots, rank]
    const __nv_bfloat16* __restrict__ pred, // [V, rank]
    const __nv_bfloat16* __restrict__ succ, // [V, rank]
    int root_branch, int deep_branch, int max_nodes, float min_prob,
    int32_t* __restrict__ out_tok,          // [16]
    int32_t* __restrict__ out_parent,       // [16] row of the parent (-1 for the root)
    float* __restrict__ out_cum,            // [16] cumulative probability of the path to the node
    int32_t* __restrict__ out_n) {          // number of draft nodes
    constexpr int FMAX = 64;   // 8 root children + 4 per added node: at most 8 + 14 * 4 = 64
    __shared__ float pg[256];
    __shared__ float sc[32];
    __shared__ float f_p[FMAX];
    __shared__ int32_t f_par[FMAX], f_tok[FMAX], f_slot[FMAX];
    __shared__ int f_n, n_nodes, go;
    __shared__ int32_t cur_par, cur_tok, cur_slot;
    __shared__ float cur_cum;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        out_tok[0] = anchor_id;
        out_parent[0] = -1;
        out_cum[0] = 1.0f;
        f_n = 0;
        n_nodes = 0;
    }
    __syncthreads();

    // Push the `branch` best children of (row `par`, token `prev`) scored against draft slot `slot`.
    auto expand = [&](int par, int32_t prev, int slot, int branch, float base_cum) {
        if (tid < rank) {
            const float pv = (prev >= 0 && prev < nv) ? __bfloat162float(pred[(size_t)prev * rank + tid]) : 0.0f;
            pg[tid] = pv * __bfloat162float(g[(size_t)slot * rank + tid]);
        }
        __syncthreads();
        for (int c = warp; c < 32; c += 8) {
            const int32_t id = cand_ids[slot * 32 + c];
            float dot = 0.0f;
            if (id >= 0 && id < nv) {
                const uint4 sv = *(reinterpret_cast<const uint4*>(succ + (size_t)id * rank) + lane);
                const uint16_t* h = reinterpret_cast<const uint16_t*>(&sv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(pg[lane * 8 + j], __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h[j])), dot);
                }
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                dot += cand_vals[slot * 32 + c];
            } else {
                dot = -1e30f;
            }
            if (lane == 0) sc[c] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float m = sc[0];
            for (int c = 1; c < 32; ++c) m = fmaxf(m, sc[c]);
            float sum = 0.0f;
            for (int c = 0; c < 32; ++c) sum += (sc[c] > -1e29f) ? expf(sc[c] - m) : 0.0f;
            if (sum <= 0.0f) sum = 1.0f;
            for (int k = 0; k < branch; ++k) {
                int best = -1;
                for (int c = 0; c < 32; ++c) {
                    if (sc[c] > -1e29f && (best < 0 || sc[c] > sc[best])) best = c;
                }
                if (best < 0 || f_n >= FMAX) break;
                const float p = expf(sc[best] - m) / sum;
                sc[best] = -1e30f;
                if (p < min_prob) break;   // the rest is lower still
                f_p[f_n] = base_cum * p;
                f_par[f_n] = par;
                f_tok[f_n] = cand_ids[slot * 32 + best];
                f_slot[f_n] = slot;
                ++f_n;
            }
        }
        __syncthreads();
    };

    expand(0, anchor_id, 0, root_branch, 1.0f);
    while (true) {
        if (tid == 0) {
            go = 0;
            if (n_nodes < max_nodes && f_n > 0) {
                int best = 0;
                for (int i = 1; i < f_n; ++i) {
                    if (f_p[i] > f_p[best]) best = i;
                }
                ++n_nodes;
                out_tok[n_nodes] = f_tok[best];
                out_parent[n_nodes] = f_par[best];
                out_cum[n_nodes] = f_p[best];
                cur_par = n_nodes;
                cur_tok = f_tok[best];
                cur_cum = f_p[best];
                cur_slot = f_slot[best] + 1;
                f_p[best] = f_p[f_n - 1];
                f_par[best] = f_par[f_n - 1];
                f_tok[best] = f_tok[f_n - 1];
                f_slot[best] = f_slot[f_n - 1];
                --f_n;
                if (cur_slot < n_slots && n_nodes < max_nodes) go = 1;
            }
            if (n_nodes >= max_nodes || f_n == 0) go = -1;
        }
        __syncthreads();
        if (go < 0) break;
        if (go == 1) {
            expand(cur_par, cur_tok, cur_slot, deep_branch, cur_cum);
        } else {
            __syncthreads();
        }
    }
    if (tid == 0) out_n[0] = n_nodes;
}

// Tree verify step: for each of the T verify rows (row 0 = root, parent -1) the mask of itself plus its
// ancestors, and the cache positions of those rows (the rows were appended at pos_start + row; -1 = none).
// One block of 32 threads.
__global__ void k_df2_tree_masks(const int32_t* __restrict__ parent, int T, int pos_start,
                                 uint32_t* __restrict__ anc_mask, int32_t* __restrict__ inbatch) {
    const int t = threadIdx.x;
    if (t >= T || T > 16) return;
    uint32_t m = 0u;
    int r = t;
    for (int guard = 0; r >= 0 && guard < 32; ++guard) {
        m |= 1u << r;
        r = parent[r];
    }
    anc_mask[t] = m;
    for (int j = 0; j < T; ++j) {
        inbatch[t * T + j] = ((m >> j) & 1u) ? (pos_start + j) : -1;
    }
}

// Copy `n` rows of a tree verify step, the row path[i] to row i, in order.
__global__ void k_df2_gather_rows(const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ path,
                                  __nv_bfloat16* __restrict__ dst, int n, int row_elems) {
    const int i = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n * row_elems) return;
    const int r = i / row_elems;
    dst[i] = src[(size_t)path[r] * row_elems + (i - r * row_elems)];
}

// After a tree verify, move the DSA K/V and indexer-K rows of the accepted path to the positions they have
// after the commit: the row path[i] goes to position pos_start + i. One block per row, 256 threads.
__global__ void k_df2_kv_path_compact(uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                      uint8_t* __restrict__ idx_k_cache,
                                      const int32_t* __restrict__ path, int pos_start,
                                      int kv_row_bytes, int idx_row_bytes) {
    const int i = blockIdx.x;
    const int src = pos_start + path[i];
    const int dst = pos_start + i;
    if (src == dst) return;
    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (size_t)src * kv_row_bytes);
    uint4* kd = reinterpret_cast<uint4*>(k_cache + (size_t)dst * kv_row_bytes);
    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (size_t)src * kv_row_bytes);
    uint4* vd = reinterpret_cast<uint4*>(v_cache + (size_t)dst * kv_row_bytes);
    for (int e = threadIdx.x; e < kv_row_bytes / 16; e += blockDim.x) {
        kd[e] = ks[e];
        vd[e] = vs[e];
    }
    const uint4* is = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)src * idx_row_bytes);
    uint4* id = reinterpret_cast<uint4*>(idx_k_cache + (size_t)dst * idx_row_bytes);
    for (int e = threadIdx.x; e < idx_row_bytes / 16; e += blockDim.x) id[e] = is[e];
}

// Probability of the argmax token of each logits row: 1 / sum(exp(x - max)). One block per row.
__global__ void k_df2_row_top_prob(const float* __restrict__ logits, int V, float* __restrict__ out) {
    const float* row = logits + (size_t)blockIdx.x * V;
    __shared__ float sm[32];
    float m = -1e30f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, row[i]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, off));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (threadIdx.x == 0) sm[0] = v;
    }
    __syncthreads();
    const float gm = sm[0];
    __syncthreads();
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf(row[i] - gm);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += sm[w];
        out[blockIdx.x] = 1.0f / t;
    }
}

__global__ void k_df2_swiglu(const __nv_bfloat16* __restrict__ g,
                             const __nv_bfloat16* __restrict__ u,
                             __nv_bfloat16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __bfloat162float(g[i]);
    float uv = __bfloat162float(u[i]);
    float s = gv / (1.0f + expf(-gv));
    out[i] = __float2bfloat16(s * uv);
}

// Optional Q8_0-style drafter weights (group 64, fp32 scale): halves drafter VRAM. Only the drafter's
// acceptance can change; target verification stays exact.
__global__ void k_df2_quant_q8_g64(const __nv_bfloat16* __restrict__ w, int8_t* __restrict__ q,
                                   float* __restrict__ s, size_t n_groups) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const __nv_bfloat16* src = w + g * 64;
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    const float sc = amax / 127.0f;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    s[g] = sc;
    for (int i = 0; i < 64; ++i) {
        int v = __float2int_rn(__bfloat162float(src[i]) * inv);
        q[g * 64 + i] = (int8_t)max(-127, min(127, v));
    }
}

__global__ void k_df2_dequant_q8_g64(const int8_t* __restrict__ q, const float* __restrict__ s,
                                     __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16((float)q[i] * s[i >> 6]);
}

// Direct Q8 (g64, fp32 scale) GEMM for N_tok == 16 (DFlash2 draft_body):
// Y[n, m] = sum_k W_q[m, k] * s[m, k/64] * X[n, k]
// Reads int8 weights once with 128-bit coalesced loads; zero d_wscratch traffic.
// Grid: (M_out + 3) / 4, Block: 128 (4 warps, 1 warp per output row m).
__global__ void __launch_bounds__(128) k_df2_gemm_q8_g64_n16(
    const int8_t* __restrict__ Wq, const float* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int M_out, int K_in) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= M_out) return;

    const int n_groups = K_in >> 6;
    const int8_t* wrow = Wq + (size_t)m * K_in;
    const float* srow = Ws + (size_t)m * n_groups;

    float acc[16];
    #pragma unroll
    for (int n = 0; n < 16; ++n) acc[n] = 0.0f;

    for (int k0 = 0; k0 < K_in; k0 += 512) {
        const int k = k0 + (lane << 4);
        const int4 wv4 = *reinterpret_cast<const int4*>(wrow + k);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv4);
        const float sc = srow[k >> 6];

        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j] * sc;

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint4 xv4_0 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k);
            const uint4 xv4_1 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv4_0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv4_1);
            float dot = acc[n];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(x0[j]);
                dot = fmaf(wf[2 * j],     f0.x, dot);
                dot = fmaf(wf[2 * j + 1], f0.y, dot);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f1 = __bfloat1622float2(x1[j]);
                dot = fmaf(wf[8 + 2 * j],     f1.x, dot);
                dot = fmaf(wf[8 + 2 * j + 1], f1.y, dot);
            }
            acc[n] = dot;
        }
    }

    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        float v = acc[n];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) Y[(size_t)n * M_out + m] = __float2bfloat16(v);
    }
}

struct NcDFlash2 {
    bool loaded = false;
    bool q8 = false;
    struct QInfo { float* scale; size_t n; };
    std::unordered_map<const void*, QInfo> qmap; // key: int8 weight pointer stored in the bf16* weight fields
    __nv_bfloat16* d_wscratch = nullptr;
    int dev_id = 0;
    cublasHandle_t cublas = nullptr;

    int H = 3072;
    int I = 12288;
    int n_layers = 5;
    int n_heads = 24;
    int n_kv_heads = 8;
    int head_dim = 128;
    int q_dim = 3072;
    int kv_dim = 1024;
    int block_size = 16;
    int conv_group_size = 16;
    int conv_dyn_dim = 1536; // 2 * 4 * (3072 / 16)
    int mask_token_id = 999;
    int sliding_window = 4096;
    int global_window = 16384;   // span of the full_attention layer (TensorFold NemoChonk DFlash2 config)
    int max_ingest_chunk = 512;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int target_layers[5] = {0, 10, 19, 29, 39};
    int no_rope_layer = 4;

    struct Layer {
        __nv_bfloat16* wq = nullptr;
        __nv_bfloat16* wk = nullptr;
        __nv_bfloat16* wv = nullptr;
        __nv_bfloat16* wo = nullptr;
        __nv_bfloat16* wg = nullptr;
        __nv_bfloat16* wu = nullptr;
        __nv_bfloat16* wd = nullptr;
        __nv_bfloat16* attn_norm = nullptr;
        __nv_bfloat16* post_norm = nullptr;
        __nv_bfloat16* q_norm = nullptr;
        __nv_bfloat16* k_norm = nullptr;
        __nv_bfloat16* conv_a_proj = nullptr; // [1536, 3072]
        __nv_bfloat16* conv_a_base = nullptr; // [2, 4, 3072]
        __nv_bfloat16* conv_f_proj = nullptr; // [1536, 3072]
        __nv_bfloat16* conv_f_base = nullptr; // [2, 4, 3072]
        __nv_bfloat16* k_ring = nullptr;      // [window, kv_dim]
        __nv_bfloat16* v_ring = nullptr;      // [window, kv_dim]
        int window = 4096;                    // context span of this layer (sliding_window, or global_window)
    };

    __nv_bfloat16* fc_weight = nullptr;
    __nv_bfloat16* hidden_norm = nullptr;
    __nv_bfloat16* norm = nullptr;
    // CandidateSelector (optional, 257.5 MiB BF16)
    bool has_selector = false;
    int selector_rank = 256;
    __nv_bfloat16* sel_hproj = nullptr; // [256, H]
    __nv_bfloat16* sel_pred = nullptr;  // [V, 256]
    __nv_bfloat16* sel_succ = nullptr;  // [V, 256]
    __nv_bfloat16* d_sel_g = nullptr;   // [16, 256]
    int32_t* d_cand_ids = nullptr;      // [16, 32]
    float* d_cand_vals = nullptr;       // [16, 32]
    float* d_tail_ml = nullptr;         // [16, 2]
    std::vector<Layer> layers;

    // Runtime buffers
    __nv_bfloat16* d_taps_chunk = nullptr; // [max_ingest_chunk, 5 * H]
    __nv_bfloat16* d_ctx_tmp = nullptr;    // [max_ingest_chunk, H]
    __nv_bfloat16* d_ctx = nullptr;        // [max_ingest_chunk, H]
    __nv_bfloat16* d_k_ing = nullptr;      // [max_ingest_chunk, kv_dim]
    __nv_bfloat16* d_v_ing = nullptr;      // [max_ingest_chunk, kv_dim]

    __nv_bfloat16* d_x = nullptr;          // [16, H]
    __nv_bfloat16* d_xn = nullptr;         // [16, H]
    __nv_bfloat16* d_dyn = nullptr;        // [16, 1536]
    __nv_bfloat16* d_c = nullptr;          // [16, H]
    __nv_bfloat16* d_q = nullptr;          // [16, q_dim]
    __nv_bfloat16* d_k = nullptr;          // [16, kv_dim]
    __nv_bfloat16* d_v = nullptr;          // [16, kv_dim]
    __nv_bfloat16* d_attn = nullptr;       // [16, q_dim]
    __nv_bfloat16* d_proj = nullptr;       // [16, H]
    __nv_bfloat16* d_mg = nullptr;         // [16, I]
    __nv_bfloat16* d_mu = nullptr;         // [16, I]
    __nv_bfloat16* d_h_out = nullptr;      // [16, H]
    float* d_prob = nullptr;               // [16] top-token probability per draft slot
    // Split attention: per-range (m, l, acc) of the ring attention, merged by k_df2_ring_attn_merge
    static const int max_split = 16;
    float* d_part_m = nullptr;             // [16, 16, n_heads]
    float* d_part_l = nullptr;             // [16, 16, n_heads]
    float* d_part_acc = nullptr;           // [16, 16, n_heads, head_dim]
    // [anchor_pos, kv_len] of the current draft, read on device by the RoPE and attention kernels
    int* d_params = nullptr;
    int* h_params = nullptr;               // pinned, 2 ints
    // Tree-DFlash2 (STRATA_NC_DF2_TREE=1, needs the CandidateSelector)
    bool tree = false;
    int tree_root_branch = 8;              // children kept at the root (TensorFold RunCtx default)
    int tree_deep_branch = 4;              // children kept per added node
    float tree_min_prob = 0.01f;           // a child below this selector probability is not added
    int32_t* d_tree_tok = nullptr;         // [16] tree walk: node token per row (row 0 = root)
    int32_t* d_tree_parent = nullptr;      // [16] tree walk: parent row per row, and the verify step's parent array
    float* d_tree_cum = nullptr;           // [16] cumulative probability of the path to each node
    int32_t* d_tree_n = nullptr;           // [1] number of draft nodes
    int32_t* d_tree_path = nullptr;        // [16] accepted path of a verify step
    uint32_t* d_tree_anc = nullptr;        // [16] ancestor mask of each verify row
    int32_t* d_tree_inb = nullptr;         // [16][16] in-batch key positions of each verify row
    __nv_bfloat16* d_taps_gather = nullptr; // [16, 5 * H] taps of the accepted path

    size_t wscratch_elems = 0;
    int kv_len = 0; // number of valid context positions ingested [0..kv_len-1]

    std::vector<void*> allocs;
    size_t vram_bytes = 0;

    ~NcDFlash2() { free_all(); }

    void free_all() {
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        for (void* p : allocs) {
            if (p) cudaFree(p);
        }
        allocs.clear();
        layers.clear();
        fc_weight = hidden_norm = norm = nullptr;
        sel_hproj = sel_pred = sel_succ = d_sel_g = nullptr;
        d_cand_ids = nullptr; d_cand_vals = d_tail_ml = nullptr;
        has_selector = false;
        d_taps_chunk = d_ctx_tmp = d_ctx = d_k_ing = d_v_ing = nullptr;
        d_x = d_xn = d_dyn = d_c = d_q = d_k = d_v = d_attn = d_proj = d_mg = d_mu = d_h_out = nullptr;
        d_prob = nullptr;
        d_part_m = d_part_l = d_part_acc = nullptr;
        if (h_params) { cudaFreeHost(h_params); h_params = nullptr; }
        d_params = nullptr;
        d_tree_tok = d_tree_parent = d_tree_n = d_tree_path = nullptr;
        d_tree_cum = nullptr;
        d_tree_anc = nullptr;
        d_tree_inb = nullptr;
        d_taps_gather = nullptr;
        tree = false;
        kv_len = 0;
        vram_bytes = 0;
        qmap.clear();
        d_wscratch = nullptr;
        loaded = false;
    }

    void reset() { kv_len = 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        T* ptr = nullptr;
        const size_t bytes = count * sizeof(T);
        cudaError_t ce = cudaMalloc(&ptr, bytes);
        if (ce != cudaSuccess) {
            err = std::string("NcDFlash2 cudaMalloc failed: ") + cudaGetErrorString(ce);
            return nullptr;
        }
        allocs.push_back(ptr);
        vram_bytes += bytes;
        return ptr;
    }

    bool load_tensor_bf16(const std::string& path, const strata::image::StFile& st, const char* name,
                          __nv_bfloat16*& dst, size_t expected_elems, std::string& err, bool allow_q8 = true) {
        auto it = st.tensors.find(name);
        if (it == st.tensors.end()) {
            err = std::string("NcDFlash2: missing tensor ") + name;
            return false;
        }
        const auto& info = it->second;
        size_t n = 1;
        for (int64_t d : info.shape) n *= static_cast<size_t>(d);
        if (expected_elems > 0 && n != expected_elems) {
            err = std::string("NcDFlash2: shape mismatch for ") + name;
            return false;
        }
        std::vector<unsigned char> host_buf;
        std::string rerr = strata::image::st_read_tensor(path, st, info, host_buf);
        if (!rerr.empty()) { err = rerr; return false; }
        if (allow_q8 && q8 && n >= (size_t)1 << 20 && (n % 64) == 0) {
            __nv_bfloat16* tmp = nullptr;
            if (cudaMalloc(&tmp, n * 2) != cudaSuccess) { err = "NcDFlash2: q8 temp alloc failed"; return false; }
            cudaMemcpy(tmp, host_buf.data(), n * 2, cudaMemcpyHostToDevice);
            int8_t* qp = dev_alloc<int8_t>(n, err);
            float* sp = qp ? dev_alloc<float>(n / 64, err) : nullptr;
            if (!qp || !sp) { cudaFree(tmp); return false; }
            const size_t ng = n / 64;
            k_df2_quant_q8_g64<<<(unsigned)((ng + 255) / 256), 256>>>(tmp, qp, sp, ng);
            cudaDeviceSynchronize();
            cudaFree(tmp);
            qmap[qp] = {sp, n};
            dst = reinterpret_cast<__nv_bfloat16*>(qp);
            if (n > wscratch_elems) wscratch_elems = n;
            return true;
        }
        dst = dev_alloc<__nv_bfloat16>(n, err);
        if (!dst) return false;
        cudaError_t ce = cudaMemcpy(dst, host_buf.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string("NcDFlash2 cudaMemcpy failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // max_chunk: largest prefill chunk the engine will run; every token of a chunk is captured and ingested,
    // so the ingest staging buffers must hold the full chunk (not just the default 512).
    bool load(const std::string& dir, int gpu_dev_id, std::string& err, int max_chunk = 0) {
        free_all();
        dev_id = gpu_dev_id;
        max_ingest_chunk = std::max(512, max_chunk);
        cudaSetDevice(dev_id);
        cublasCreate(&cublas);
        {
            const char* e = std::getenv("STRATA_NC_DF2_Q8");
            q8 = e && std::atoi(e) != 0;
        }
        qmap.clear();
        wscratch_elems = 0;

        const std::string st_path = dir + "/model.safetensors";
        strata::image::StFile st;
        std::string oerr = strata::image::st_read_header(st_path, st);
        if (!oerr.empty()) { err = oerr; return false; }

        if (!load_tensor_bf16(st_path, st, "fc.weight", fc_weight, (size_t)H * (5 * H), err)) return false;
        if (!load_tensor_bf16(st_path, st, "hidden_norm.weight", hidden_norm, (size_t)H, err)) return false;
        if (!load_tensor_bf16(st_path, st, "norm.weight", norm, (size_t)H, err)) return false;

        layers.resize((size_t)n_layers);
        // The full_attention layer (no_rope_layer) attends over global_window taps, the others over sliding_window
        // (TensorFold dflash2_config.zig: global[4] = true, span 16384). STRATA_NC_DF2_GLOBAL=0 keeps 4096 everywhere.
        {
            const char* ge = std::getenv("STRATA_NC_DF2_GLOBAL");
            for (int l = 0; l < n_layers; ++l) {
                layers[(size_t)l].window = (l == no_rope_layer && !(ge && std::atoi(ge) == 0)) ? global_window : sliding_window;
            }
        }
        for (int l = 0; l < n_layers; ++l) {
            auto& L = layers[(size_t)l];
            char buf[128];
            auto ld = [&](const char* suffix, __nv_bfloat16*& ptr, size_t n) -> bool {
                std::snprintf(buf, sizeof(buf), "layers.%d.%s", l, suffix);
                return load_tensor_bf16(st_path, st, buf, ptr, n, err);
            };
            if (!ld("self_attn.q_proj.weight", L.wq, (size_t)q_dim * H)) return false;
            if (!ld("self_attn.k_proj.weight", L.wk, (size_t)kv_dim * H)) return false;
            if (!ld("self_attn.v_proj.weight", L.wv, (size_t)kv_dim * H)) return false;
            if (!ld("self_attn.o_proj.weight", L.wo, (size_t)H * q_dim)) return false;
            if (!ld("mlp.gate_proj.weight", L.wg, (size_t)I * H)) return false;
            if (!ld("mlp.up_proj.weight", L.wu, (size_t)I * H)) return false;
            if (!ld("mlp.down_proj.weight", L.wd, (size_t)H * I)) return false;
            if (!ld("input_layernorm.weight", L.attn_norm, (size_t)H)) return false;
            if (!ld("post_attention_layernorm.weight", L.post_norm, (size_t)H)) return false;
            if (!ld("self_attn.q_norm.weight", L.q_norm, (size_t)head_dim)) return false;
            if (!ld("self_attn.k_norm.weight", L.k_norm, (size_t)head_dim)) return false;
            if (!ld("attention_conv.kernel_projection.weight", L.conv_a_proj, (size_t)conv_dyn_dim * H)) return false;
            if (!ld("attention_conv.base_kernel", L.conv_a_base, (size_t)2 * 4 * H)) return false;
            if (!ld("mlp_conv.kernel_projection.weight", L.conv_f_proj, (size_t)conv_dyn_dim * H)) return false;
            if (!ld("mlp_conv.base_kernel", L.conv_f_base, (size_t)2 * 4 * H)) return false;
            if (!(L.k_ring = dev_alloc<__nv_bfloat16>((size_t)L.window * kv_dim, err))) return false;
            if (!(L.v_ring = dev_alloc<__nv_bfloat16>((size_t)L.window * kv_dim, err))) return false;
        }

        if (q8 && wscratch_elems > 0) {
            d_wscratch = dev_alloc<__nv_bfloat16>(wscratch_elems, err);
            if (!d_wscratch) return false;
        }
        d_taps_chunk = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * 5 * H, err);
        d_ctx_tmp    = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * H, err);
        d_ctx        = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * H, err);
        d_k_ing      = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * kv_dim, err);
        d_v_ing      = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * kv_dim, err);

        d_x     = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_xn    = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_dyn   = dev_alloc<__nv_bfloat16>((size_t)block_size * conv_dyn_dim, err);
        d_c     = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_q     = dev_alloc<__nv_bfloat16>((size_t)block_size * q_dim, err);
        d_k     = dev_alloc<__nv_bfloat16>((size_t)block_size * kv_dim, err);
        d_v     = dev_alloc<__nv_bfloat16>((size_t)block_size * kv_dim, err);
        d_attn  = dev_alloc<__nv_bfloat16>((size_t)block_size * q_dim, err);
        d_proj  = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_mg    = dev_alloc<__nv_bfloat16>((size_t)block_size * I, err);
        d_mu    = dev_alloc<__nv_bfloat16>((size_t)block_size * I, err);
        d_h_out = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_prob = dev_alloc<float>(16, err);
        d_part_m   = dev_alloc<float>((size_t)max_split * 16 * n_heads, err);
        d_part_l   = dev_alloc<float>((size_t)max_split * 16 * n_heads, err);
        d_part_acc = dev_alloc<float>((size_t)max_split * 16 * n_heads * head_dim, err);
        d_params = dev_alloc<int>(2, err);
        if (!d_params || cudaHostAlloc(&h_params, 2 * sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
            err = "NcDFlash2: position parameter buffer alloc failed"; return false;
        }
        if (!d_taps_chunk || !d_ctx_tmp || !d_ctx || !d_k_ing || !d_v_ing ||
            !d_x || !d_xn || !d_dyn || !d_c || !d_q || !d_k || !d_v ||
            !d_attn || !d_proj || !d_mg || !d_mu || !d_h_out || !d_prob ||
            !d_part_m || !d_part_l || !d_part_acc) return false;

        // Optional CandidateSelector (loaded if present in model.safetensors and STRATA_NC_DF2_SEL != 0)
        const char* se = std::getenv("STRATA_NC_DF2_SEL");
        if ((!se || std::atoi(se) != 0) && st.tensors.count("candidate_selector.hidden_projection.weight")) {
            std::string serr;
            // The selector codebooks are read directly as BF16 by k_df2_bilinear_select (never through gemm_bf16 /
            // qmap), so they must stay BF16 when STRATA_NC_DF2_Q8=1.
            if (load_tensor_bf16(st_path, st, "candidate_selector.hidden_projection.weight", sel_hproj, (size_t)selector_rank * H, serr) &&
                load_tensor_bf16(st_path, st, "candidate_selector.predecessor_codebook", sel_pred, 0, serr, false) &&
                load_tensor_bf16(st_path, st, "candidate_selector.successor_codebook", sel_succ, 0, serr, false) &&
                (d_sel_g = dev_alloc<__nv_bfloat16>((size_t)16 * selector_rank, serr)) &&
                (d_cand_ids = dev_alloc<int32_t>(16 * 32, serr)) &&
                (d_cand_vals = dev_alloc<float>(16 * 32, serr)) &&
                (d_tail_ml = dev_alloc<float>(16 * 2, serr))) {
                has_selector = true;
            }
        }
        if (has_selector) {
            // Tree-DFlash2 is opt-in; the buffers are small and only allocated when it is on.
            const char* te = std::getenv("STRATA_NC_DF2_TREE");
            if (te && std::atoi(te) != 0) {
                std::string terr;
                tree = (d_tree_tok = dev_alloc<int32_t>(16, terr)) != nullptr &&
                       (d_tree_parent = dev_alloc<int32_t>(16, terr)) != nullptr &&
                       (d_tree_cum = dev_alloc<float>(16, terr)) != nullptr &&
                       (d_tree_n = dev_alloc<int32_t>(1, terr)) != nullptr &&
                       (d_tree_path = dev_alloc<int32_t>(16, terr)) != nullptr &&
                       (d_tree_anc = dev_alloc<uint32_t>(16, terr)) != nullptr &&
                       (d_tree_inb = dev_alloc<int32_t>(16 * 16, terr)) != nullptr &&
                       (d_taps_gather = dev_alloc<__nv_bfloat16>((size_t)16 * 5 * H, terr)) != nullptr;
                if (!tree) { err = "NcDFlash2: tree buffers: " + terr; return false; }
            }
        }

        loaded = true;
        std::fprintf(stderr, "[nc] Loaded DFlash2 drafter from %s (%.2f GiB VRAM, %d layers, block_size=%d, win=%d)\n",
                     dir.c_str(), (double)vram_bytes / (1024.0 * 1024.0 * 1024.0), n_layers, block_size, sliding_window);
        if (tree) std::fprintf(stderr, "[nc] DFlash2: Tree-DFlash2 on (STRATA_NC_DF2_TREE)\n");
        return true;
    }

    void gemm_bf16(const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                   int M_out, int N_tok, int K_in, cudaStream_t stream) {
        cublasSetStream(cublas, stream);
        if (q8) {
            auto it = qmap.find((const void*)W);
            if (it != qmap.end()) {
                if (N_tok == 16 && (K_in & 511) == 0 && M_out > 0) {
                    k_df2_gemm_q8_g64_n16<<<(M_out + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const int8_t*>(W), it->second.scale, X, Y, M_out, K_in);
                    return;
                }
                const size_t n = it->second.n;
                k_df2_dequant_q8_g64<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<const int8_t*>(W), it->second.scale, d_wscratch, n);
                W = d_wscratch;
            }
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     M_out, N_tok, K_in,
                     &alpha,
                     W, CUDA_R_16BF, K_in,
                     X, CUDA_R_16BF, K_in,
                     &beta,
                     Y, CUDA_R_16BF, M_out,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // Ingest n_cap captured taps (positions pos0 .. pos0 + n_cap - 1) into the 5-layer KV rings.
    // `taps` replaces d_taps_chunk (the gathered rows of an accepted tree path).
    void ingest(int n_cap, int pos0, cudaStream_t stream, const __nv_bfloat16* taps = nullptr) {
        if (n_cap <= 0) return;
        if (!taps) taps = d_taps_chunk;
        gemm_bf16(fc_weight, taps, d_ctx_tmp, H, n_cap, 5 * H, stream);
        k_df2_rmsnorm_bf16<<<n_cap, 256, 0, stream>>>(d_ctx_tmp, hidden_norm, d_ctx, n_cap, H, rms_eps);
        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[(size_t)l];
            gemm_bf16(L.wk, d_ctx, d_k_ing, kv_dim, n_cap, H, stream);
            gemm_bf16(L.wv, d_ctx, d_v_ing, kv_dim, n_cap, H, stream);
            bool rope = (l != no_rope_layer);
            k_df2_kv_ingest_write<<<dim3(n_cap, n_kv_heads), head_dim, 0, stream>>>(
                d_k_ing, d_v_ing, L.k_norm, L.k_ring, L.v_ring,
                n_cap, n_kv_heads, head_dim, pos0, L.window, rope_theta, rms_eps, rope);
        }
        kv_len = pos0 + n_cap;
    }

    // Publish [anchor_pos, kv_len] for the next draft (before draft_body; outside a graph capture).
    void set_pos(int anchor_pos, cudaStream_t stream) {
        h_params[0] = anchor_pos;
        h_params[1] = kv_len;
        cudaMemcpyAsync(d_params, h_params, 2 * sizeof(int), cudaMemcpyHostToDevice, stream);
    }

    // Run 5-layer DFlash2 forward on d_x[0..block_size-1] (already filled with [embed(anchor), embed(mask)...]).
    // Output hidden states written to d_h_out[0..block_size-1] (ready for target lm_head).
    // Every launch has a fixed shape and the position comes from d_params, so the whole body can be captured
    // and replayed as one CUDA graph (Impl::run_segment) after a set_pos().
    void draft_body(cudaStream_t stream) {
        const int T = block_size;

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[(size_t)l];
            // Attention sublayer with 4-tap dynamic causal conv
            k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, L.attn_norm, d_xn, T, H, rms_eps);
            gemm_bf16(L.conv_a_proj, d_xn, d_dyn, conv_dyn_dim, T, H, stream);
            k_df2_conv4_pre<<<T, 256, 0, stream>>>(d_xn, d_dyn, L.conv_a_base, d_c, T, H, conv_group_size);

            gemm_bf16(L.wq, d_c, d_q, q_dim, T, H, stream);
            gemm_bf16(L.wk, d_c, d_k, kv_dim, T, H, stream);
            gemm_bf16(L.wv, d_c, d_v, kv_dim, T, H, stream);

            bool rope = (l != no_rope_layer);
            k_df2_qk_norm_rope<<<dim3(T, n_heads + n_kv_heads), head_dim, 0, stream>>>(
                d_q, d_k, L.q_norm, L.k_norm, T, n_heads, n_kv_heads, head_dim, d_params, rope_theta, rms_eps, rope);

            k_df2_ring_attn_part<<<dim3(T, n_heads, max_split), 128, 0, stream>>>(
                d_q, L.k_ring, L.v_ring, d_k, d_v, d_part_m, d_part_l, d_part_acc,
                T, d_params, L.window, max_split, n_heads, n_kv_heads, head_dim);
            k_df2_ring_attn_merge<<<dim3(T, n_heads), head_dim, 0, stream>>>(
                d_part_m, d_part_l, d_part_acc, d_attn, T, max_split, n_heads, head_dim);

            gemm_bf16(L.wo, d_attn, d_proj, H, T, q_dim, stream);
            k_df2_conv4_post_add<<<T, 256, 0, stream>>>(d_proj, d_dyn, L.conv_a_base, d_x, T, H, conv_group_size);

            // MLP sublayer with 4-tap dynamic causal conv
            k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, L.post_norm, d_xn, T, H, rms_eps);
            gemm_bf16(L.conv_f_proj, d_xn, d_dyn, conv_dyn_dim, T, H, stream);
            k_df2_conv4_pre<<<T, 256, 0, stream>>>(d_xn, d_dyn, L.conv_f_base, d_c, T, H, conv_group_size);

            gemm_bf16(L.wg, d_c, d_mg, I, T, H, stream);
            gemm_bf16(L.wu, d_c, d_mu, I, T, H, stream);
            k_df2_swiglu<<<(T * I + 255) / 256, 256, 0, stream>>>(d_mg, d_mu, d_mg, T * I);
            gemm_bf16(L.wd, d_mg, d_proj, H, T, I, stream);
            k_df2_conv4_post_add<<<T, 256, 0, stream>>>(d_proj, d_dyn, L.conv_f_base, d_x, T, H, conv_group_size);
        }

        // Final norm -> d_h_out[0..T-1]
        k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, norm, d_h_out, T, H, rms_eps);
    }
};

} // namespace strata::nemochonk
