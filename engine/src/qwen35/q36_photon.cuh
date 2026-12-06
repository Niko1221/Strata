// q36_photon.cuh - PHOTON-style Modern Hopfield Hierarchical KV-Cache CUDA kernels for strata-q36.
// 100% CUDA-Graph compatible, GQA-shared (G_q=8 query heads share every KV load), supports fp32/fp16/int8 KV.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace q36_photon {

constexpr int kBlkSize = 64;     // tokens per PHOTON leaf block
constexpr int kAtoms = 2;        // Modern Hopfield weighted atoms per block
constexpr int kHD = 256;         // Qwen3.6 full-attention head_dim
constexpr int kGq = 8;           // Qwen3.6 H=16, HKV=2 -> G_q=8
constexpr int kSplits = 96;      // Split-K partitions (96*2=192 blocks saturates RTX PRO 6000 188 SMs!)

struct PhotonRowSel {
    const int32_t* cell = nullptr;
    const int32_t* slot = nullptr;
    const void* const* kc = nullptr;
    const void* const* vc = nullptr;
    const float* const* ksc = nullptr;
    const float* const* vsc = nullptr;
    __half* const* ak = nullptr;
    __half* const* av = nullptr;
    float* const* alw = nullptr;
    void* const* ck = nullptr;
    void* const* cv = nullptr;
    float* const* cks = nullptr;
    float* const* cvs = nullptr;
    int32_t* const* ctag = nullptr;
};

__device__ __forceinline__ float p_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float p_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// KV_MODE: 0 = fp32, 1 = fp16, 2 = int8
template <int KV_MODE>
__device__ __forceinline__ float load_kv_val(const void* base, const float* sc,
                                             int kvh, int ctx, int p, int d) {
    const size_t idx = ((size_t) kvh * ctx + p) * kHD + d;
    if constexpr (KV_MODE == 0) {
        return ((const float*) base)[idx];
    } else if constexpr (KV_MODE == 1) {
        return __half2float(((const __half*) base)[idx]);
    } else {
        return (float) ((const int8_t*) base)[idx] * sc[(size_t) kvh * ctx + p];
    }
}

// Kernel 1: Update m=2 Modern Hopfield atoms whenever a 64-token block finishes filling ((pos & 63) == 63).
// Grid: dim3(T, HKV), Block: 256 (1 thread per head_dim).
template <int KV_MODE>
__global__ void k_photon_update_atoms(
    const void* kc, const void* vc, const float* ksc, const float* vsc,
    __half* ak, __half* av, float* alw, int32_t* ctag, int cache_slots,
    const int32_t* pos0, int ctx, int max_blks, PhotonRowSel rs) {
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;   // 0..255 (dim d)
    const int w = tid >> 5;        // 0..7
    const int lane = tid & 31;     // 0..31

    const int pos = rs.cell ? rs.cell[t] : (*pos0 + t);
    if (pos < 0 || (pos & 63) != 63) return;

    const int blk = pos >> 6;
    if (blk >= max_blks) return;
    const int p_base = blk * 64;

    if (rs.kc) {
        const int s = rs.slot[t];
        kc = rs.kc[s]; vc = rs.vc[s];
        ksc = rs.ksc ? rs.ksc[s] : nullptr;
        vsc = rs.vsc ? rs.vsc[s] : nullptr;
        ak = rs.ak[s]; av = rs.av[s]; alw = rs.alw[s];
        ctag = rs.ctag ? rs.ctag[s] : nullptr;
    }
    if (ctag && cache_slots > 0 && tid == 0) {
        ctag[(size_t) kvh * cache_slots + (blk & (cache_slots - 1))] = -1;
    }

    __shared__ float s0[kHD], s1[kHD], a0[64], a1[64];

    // Seed 0 = mean(k[0..31]), Seed 1 = mean(k[32..63])
    float sum0 = 0.f, sum1 = 0.f;
    for (int n = 0; n < 32; ++n) sum0 += load_kv_val<KV_MODE>(kc, ksc, kvh, ctx, p_base + n, tid);
    for (int n = 32; n < 64; ++n) sum1 += load_kv_val<KV_MODE>(kc, ksc, kvh, ctx, p_base + n, tid);
    s0[tid] = sum0 * (1.0f / 32.0f);
    s1[tid] = sum1 * (1.0f / 32.0f);
    __syncthreads();

    constexpr float hscale = 0.0625f;   // 1 / sqrt(256)

    // 2 Modern Hopfield update iterations
    for (int iter = 0; iter < 2; ++iter) {
        // Each warp handles 8 tokens n = w*8 + r
        for (int r = 0; r < 8; ++r) {
            const int n = w * 8 + r;
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                const float kv = load_kv_val<KV_MODE>(kc, ksc, kvh, ctx, p_base + n, d);
                d0 += kv * s0[d];
                d1 += kv * s1[d];
            }
            d0 = p_warp_sum(d0) * hscale;
            d1 = p_warp_sum(d1) * hscale;
            if (lane == 0) { a0[n] = d0; a1[n] = d1; }
        }
        __syncthreads();

        // Warp 0: softmax over a0[0..63]; Warp 1: softmax over a1[0..63]
        if (w == 0) {
            float x0 = a0[lane], x1 = a0[lane + 32];
            float mx = p_warp_max(fmaxf(x0, x1));
            float e0 = expf(x0 - mx), e1 = expf(x1 - mx);
            float inv = 1.0f / p_warp_sum(e0 + e1);
            a0[lane] = e0 * inv;
            a0[lane + 32] = e1 * inv;
        } else if (w == 1) {
            float x0 = a1[lane], x1 = a1[lane + 32];
            float mx = p_warp_max(fmaxf(x0, x1));
            float e0 = expf(x0 - mx), e1 = expf(x1 - mx);
            float inv = 1.0f / p_warp_sum(e0 + e1);
            a1[lane] = e0 * inv;
            a1[lane + 32] = e1 * inv;
        }
        __syncthreads();

        float ns0 = 0.f, ns1 = 0.f;
        for (int n = 0; n < 64; ++n) {
            const float kv = load_kv_val<KV_MODE>(kc, ksc, kvh, ctx, p_base + n, tid);
            ns0 += a0[n] * kv;
            ns1 += a1[n] * kv;
        }
        s0[tid] = ns0;
        s1[tid] = ns1;
        __syncthreads();
    }

    // Value atoms using final iter's attention weights a0, a1
    float v0 = 0.f, v1 = 0.f;
    for (int n = 0; n < 64; ++n) {
        const float vv = load_kv_val<KV_MODE>(vc, vsc, kvh, ctx, p_base + n, tid);
        v0 += a0[n] * vv;
        v1 += a1[n] * vv;
    }

    const size_t abase = (((size_t) kvh * max_blks + blk) * 2) * kHD;
    ak[abase + tid] = __float2half(s0[tid]);
    ak[abase + kHD + tid] = __float2half(s1[tid]);
    av[abase + tid] = __float2half(v0);
    av[abase + kHD + tid] = __float2half(v1);

    // Soft assignment masses (2-class softmax = sigmoid(sim0 - sim1))
    for (int r = 0; r < 8; ++r) {
        const int n = w * 8 + r;
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + m * 32;
            const float kv = load_kv_val<KV_MODE>(kc, ksc, kvh, ctx, p_base + n, d);
            d0 += kv * s0[d];
            d1 += kv * s1[d];
        }
        d0 = p_warp_sum(d0) * hscale;
        d1 = p_warp_sum(d1) * hscale;
        if (lane == 0) a0[n] = 1.0f / (1.0f + expf(d1 - d0));
    }
    __syncthreads();
    if (w == 0) {
        float m0 = p_warp_sum(a0[lane] + a0[lane + 32]);
        if (lane == 0) {
            const size_t wbase = ((size_t) kvh * max_blks + blk) * 2;
            alw[wbase] = logf(fmaxf(m0, 1e-3f));
            alw[wbase + 1] = logf(fmaxf(64.0f - m0, 1e-3f));
        }
    }
}


// Kernel 2a: Score all middle blocks [1, n_blks - 2) across all G_q=8 query heads sharing each atom_k load.
// Grid: dim3(n_tiles, nt * HKV), Block: 256 (8 warps).
__global__ void k_photon_route_scores(
    const float* q, const __half* ak, const float* alw,
    const int32_t* pos0, int t0, int H, int HKV, int max_blks,
    float scale, int n_tiles, float* scores, PhotonRowSel rs) {
    const int tile = blockIdx.x;
    const int row_kv = blockIdx.y;
    const int t = t0 + row_kv / HKV;
    const int kvh = row_kv % HKV;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    const int npos = (rs.cell ? rs.cell[t] : (*pos0 + t)) + 1;
    const int n_blks = (npos + 63) >> 6;
    const int mid_end = n_blks - 2;
    if (mid_end <= 1) return;

    if (rs.ak) {
        const int s = rs.slot[t];
        ak = rs.ak[s];
        alw = rs.alw[s];
    }

    // Load G_q=8 query heads into shared memory [8][256] (8 KB)
    __shared__ float qs[kGq][kHD];
    const int G = H / HKV;
    const float* q_base = q + ((size_t) t * H + kvh * G) * kHD;
#pragma unroll
    for (int g = 0; g < kGq; ++g) {
        qs[g][tid] = (g < G) ? (q_base[(size_t) g * kHD + tid] * scale) : 0.f;
    }
    __syncthreads();

    const int blks_per_tile = (mid_end + n_tiles - 1) / n_tiles;
    const int b_start = tile * blks_per_tile;
    const int b_end = min(b_start + blks_per_tile, mid_end);
    float* sc_out = scores + (size_t) row_kv * max_blks;

    for (int blk = b_start + w; blk < b_end; blk += 8) {
        if (blk < 1) continue;
        float best = -1.0e9f;
        const size_t abase = (((size_t) kvh * max_blks + blk) * 2) * kHD;
        const size_t wbase = ((size_t) kvh * max_blks + blk) * 2;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const __half* akp = ak + abase + (size_t) m * kHD;
            float kv_r[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) kv_r[i] = __half2float(akp[lane + i * 32]);
            const float lw = alw[wbase + m];
#pragma unroll
            for (int g = 0; g < kGq; ++g) {
                if (g < G) {
                    float dot = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dot += qs[g][lane + i * 32] * kv_r[i];
                    dot = p_warp_sum(dot) + lw;
                    best = fmaxf(best, dot);
                }
            }
        }
        if (lane == 0) sc_out[blk] = best;
    }
}

// Kernel 2b: O(N) 256-bin histogram top-k block selector + opened_mask writer (zero sort, 100% CUDA-Graph safe).
// Grid: dim3(nt * HKV), Block: 256.
__global__ void k_photon_select_topk(
    const float* scores, const int32_t* pos0, int t0, int HKV,
    int max_blks, int max_open, float open_ratio,
    int32_t* open_blks, uint8_t* opened_mask, PhotonRowSel rs) {
    const int row_kv = blockIdx.x;
    const int t = t0 + row_kv / HKV;
    const int tid = threadIdx.x;

    const int npos = (rs.cell ? rs.cell[t] : (*pos0 + t)) + 1;
    const int n_blks = (npos + 63) >> 6;
    const int n_mid = n_blks - 3;

    uint8_t* mask_out = opened_mask + (size_t) row_kv * max_blks;
    for (int b = tid; b < n_blks; b += 256) mask_out[b] = 0;
    if (n_mid <= 0 || open_ratio <= 0.0f) return;

    int k_req = (int) (n_mid * open_ratio);
    if (k_req < 4) k_req = 4;
    if (k_req > n_mid) k_req = n_mid;
    if (k_req > max_open) k_req = max_open;

    const float* sc = scores + (size_t) row_kv * max_blks;
    int32_t* ob_out = open_blks + (size_t) row_kv * max_open;

    __shared__ float s_min_sh[8], s_max_sh[8];
    __shared__ int hist[256];
    __shared__ int b_cut, cnt;
    __shared__ float inv_span, lo_val;

    // Pass 1: min/max of sc[1 .. n_mid]
    float lmin = 1.0e30f, lmax = -1.0e30f;
    for (int b = 1 + tid; b <= n_mid; b += 256) {
        float v = sc[b];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    const int w = tid >> 5, lane = tid & 31;
    // warp min/max
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0) { s_min_sh[w] = lmin; s_max_sh[w] = lmax; }
    hist[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        float mn = s_min_sh[0], mx = s_max_sh[0];
        for (int i = 1; i < 8; ++i) { mn = fminf(mn, s_min_sh[i]); mx = fmaxf(mx, s_max_sh[i]); }
        lo_val = mn;
        inv_span = (mx - mn > 1.0e-6f) ? (255.0f / (mx - mn)) : 0.0f;
        cnt = 0;
    }
    __syncthreads();

    // Pass 2: 256-bin histogram
    const float lo = lo_val, ispan = inv_span;
    for (int b = 1 + tid; b <= n_mid; b += 256) {
        int bin = (ispan > 0.0f) ? (int) ((sc[b] - lo) * ispan) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&hist[bin], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, cut = 0;
        for (int i = 255; i >= 0; --i) {
            acc += hist[i];
            if (acc >= k_req) { cut = i; break; }
        }
        b_cut = cut;
    }
    __syncthreads();

    // Pass 3a: strictly above b_cut
    const int cut = b_cut;
    for (int b = 1 + tid; b <= n_mid; b += 256) {
        int bin = (ispan > 0.0f) ? (int) ((sc[b] - lo) * ispan) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin > cut) {
            int idx = atomicAdd(&cnt, 1);
            if (idx < k_req) {
                ob_out[idx] = b;
                mask_out[b] = 1;
            }
        }
    }
    __syncthreads();

    // Pass 3b: tie-break on b_cut
    for (int b = 1 + tid; b <= n_mid; b += 256) {
        int bin = (ispan > 0.0f) ? (int) ((sc[b] - lo) * ispan) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut) {
            int idx = atomicAdd(&cnt, 1);
            if (idx < k_req) {
                ob_out[idx] = b;
                mask_out[b] = 1;
            }
        }
    }
}


// Kernel 2c: Populate direct-mapped VRAM hot-leaf cache on miss (race-free atomicCAS, 100% CUDA-Graph safe).
// Grid: dim3(max_fetch, nt * HKV) where max_fetch = 2 + max_open, Block: 256.
template <int KV_MODE>
__global__ void k_photon_cache_fetch(
    const void* kc, const void* vc, const float* ksc, const float* vsc,
    void* ck, void* cv, float* cks, float* cvs, int32_t* ctag, int cache_slots,
    const int32_t* pos0, int t0, int HKV, int ctx, int max_open, float open_ratio,
    const int32_t* open_blks, PhotonRowSel rs) {
    if (cache_slots <= 0) return;
    const int fidx = blockIdx.x;
    const int row_kv = blockIdx.y;
    const int t = t0 + row_kv / HKV;
    const int kvh = row_kv % HKV;
    const int tid = threadIdx.x;

    const int npos = (rs.cell ? rs.cell[t] : (*pos0 + t)) + 1;
    const int n_blks = (npos + 63) >> 6;
    if (n_blks <= 1) return;   // only partial block 0 exists; never cache mutable partial block

    int blk = -1;
    if (n_blks <= 3) {
        if (fidx < n_blks - 1) blk = fidx;   // immutable full blocks [0 .. n_blks-2]
        else return;
    } else {
        const int n_mid = n_blks - 3;
        int k_req = 0;
        if (open_ratio > 0.0f && n_mid > 0) {
            k_req = (int) (n_mid * open_ratio);
            if (k_req < 4) k_req = 4;
            if (k_req > n_mid) k_req = n_mid;
            if (k_req > max_open) k_req = max_open;
        }
        if (fidx == 0) blk = 0;
        else if (fidx == 1) blk = n_blks - 2;
        else if (fidx < 2 + k_req) blk = open_blks[(size_t) row_kv * max_open + (fidx - 2)];
        else return;
    }
    if (blk < 0 || blk >= n_blks - 1) return;

    if (rs.kc) {
        const int s = rs.slot[t];
        kc = rs.kc[s]; vc = rs.vc[s];
        ksc = rs.ksc ? rs.ksc[s] : nullptr;
        vsc = rs.vsc ? rs.vsc[s] : nullptr;
        ck = rs.ck[s]; cv = rs.cv[s];
        cks = rs.cks ? rs.cks[s] : nullptr;
        cvs = rs.cvs ? rs.cvs[s] : nullptr;
        ctag = rs.ctag[s];
    }

    const int slot = blk & (cache_slots - 1);
    int32_t* tag_ptr = ctag + (size_t) kvh * cache_slots + slot;
    __shared__ int do_fill;
    if (tid == 0) {
        int cur = *tag_ptr;
        if (cur == blk || cur == -2) {
            do_fill = 0;
        } else {
            do_fill = (atomicCAS(tag_ptr, cur, -2) == cur) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!do_fill) return;

    const int c_ctx = cache_slots * 64;
    const size_t src_row0 = (size_t) kvh * ctx + (size_t) blk * 64;
    const size_t dst_row0 = (size_t) kvh * c_ctx + (size_t) slot * 64;
    for (int n = 0; n < 64; ++n) {
        const size_t si = (src_row0 + n) * kHD + tid;
        const size_t di = (dst_row0 + n) * kHD + tid;
        if constexpr (KV_MODE == 0) {
            ((float*) ck)[di] = ((const float*) kc)[si];
            ((float*) cv)[di] = ((const float*) vc)[si];
        } else if constexpr (KV_MODE == 1) {
            ((__half*) ck)[di] = ((const __half*) kc)[si];
            ((__half*) cv)[di] = ((const __half*) vc)[si];
        } else {
            ((int8_t*) ck)[di] = ((const int8_t*) kc)[si];
            ((int8_t*) cv)[di] = ((const int8_t*) vc)[si];
        }
    }
    if constexpr (KV_MODE == 2) {
        if (tid < 64) {
            cks[dst_row0 + tid] = ksc[src_row0 + tid];
            cvs[dst_row0 + tid] = vsc[src_row0 + tid];
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) *tag_ptr = blk;
}

// Kernel 3a: GQA-shared Split-K PHOTON-Hopfield decode attention (all 8 query heads share 1 KV load!).
// Grid: dim3(kSplits, nt * HKV), Block: 256 (warp g = query head g in 0..7, lane = 8 dims of HD=256).
template <int KV_MODE>
__global__ void k_photon_attn_part(
    const float* q, const void* kc, const void* vc, const float* ksc, const float* vsc,
    const void* ck, const void* cv, const float* cks, const float* cvs, const int32_t* ctag, int cache_slots,
    const __half* ak, const __half* av, const float* alw,
    const int32_t* pos0, int t0, int H, int HKV, int ctx, int max_blks, int max_open,
    float scale, float open_ratio,
    const int32_t* open_blks, const uint8_t* opened_mask,
    float* pacc, float* pm, float* pl, PhotonRowSel rs) {
    const int s_idx = blockIdx.x;
    const int row_kv = blockIdx.y;
    const int t = t0 + row_kv / HKV;
    const int kvh = row_kv % HKV;
    const int tid = threadIdx.x;
    const int g = tid >> 5;       // 0..7 (query head inside GQA group)
    const int lane = tid & 31;    // 0..31
    const int G = H / HKV;

    const int npos = (rs.cell ? rs.cell[t] : (*pos0 + t)) + 1;
    const int n_blks = (npos + 63) >> 6;
    const int last_valid = npos - (n_blks - 1) * 64;

    if (rs.kc) {
        const int s = rs.slot[t];
        kc = rs.kc[s]; vc = rs.vc[s];
        ksc = rs.ksc ? rs.ksc[s] : nullptr;
        vsc = rs.vsc ? rs.vsc[s] : nullptr;
        ck = rs.ck ? rs.ck[s] : nullptr;
        cv = rs.cv ? rs.cv[s] : nullptr;
        cks = rs.cks ? rs.cks[s] : nullptr;
        cvs = rs.cvs ? rs.cvs[s] : nullptr;
        ctag = rs.ctag ? rs.ctag[s] : nullptr;
        ak = rs.ak[s]; av = rs.av[s]; alw = rs.alw[s];
    }

    // Load warp g's query head into registers (8 floats per lane)
    float q_reg[8];
    float acc_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int h_global = kvh * G + g;
    if (g < G) {
        const float* qp = q + ((size_t) t * H + h_global) * kHD;
#pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = qp[lane + i * 32] * scale;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = 0.f;
    }

    float m_i = -INFINITY;
    float l_i = 0.f;

    const bool is_dense = (open_ratio >= 0.999f);
    const bool has_open = (!is_dense && open_ratio > 0.0f);
    int n_raw_fixed = 0, n_mid = 0, k_req = 0, n_atom_tiles = 0;
    if (is_dense || n_blks <= 3) {
        n_raw_fixed = n_blks;
    } else {
        n_raw_fixed = 3;
        n_mid = n_blks - 3;
        if (has_open) {
            k_req = (int) (n_mid * open_ratio);
            if (k_req < 4) k_req = 4;
            if (k_req > n_mid) k_req = n_mid;
            if (k_req > max_open) k_req = max_open;
        }
        n_atom_tiles = (n_mid + 31) >> 5;   // 32 middle blocks (64 atoms) per tile
    }

    const int total_tiles = n_raw_fixed + k_req + n_atom_tiles;
    const int tiles_per_split = (total_tiles + kSplits - 1) / kSplits;
    const int t_start = s_idx * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, total_tiles);

    const int32_t* ob_row = open_blks + (size_t) row_kv * max_open;
    const uint8_t* om_row = opened_mask + (size_t) row_kv * max_blks;

    // 8-token collaborative staging in shared memory (16 KB total -> 2x fewer barriers + high SM occupancy!)
    __shared__ float k_sm[8][kHD];
    __shared__ float v_sm[8][kHD];
    __shared__ float b_sm[8];
    __shared__ int v_ok[8];

    for (int tile = t_start; tile < t_end; ++tile) {
        if (tile < n_raw_fixed + k_req) {
            // Raw 64-token leaf block (either sink/recent or top-k opened)
            int blk = 0;
            int n_tok = 64;
            if (tile < n_raw_fixed) {
                if (is_dense || n_blks <= 3) blk = tile;
                else blk = (tile == 0) ? 0 : ((tile == 1) ? (n_blks - 2) : (n_blks - 1));
                if (blk == n_blks - 1) n_tok = last_valid;
            } else {
                blk = ob_row[tile - n_raw_fixed];
            }
            const bool is_partial = (blk == n_blks - 1);
            const int c_slot = blk & (cache_slots - 1);
            const bool c_hit = (!is_partial && cache_slots > 0 && ctag && ctag[(size_t) kvh * cache_slots + c_slot] == blk);
            const void* k_src = c_hit ? ck : kc;
            const void* v_src = c_hit ? cv : vc;
            const float* ks_src = c_hit ? cks : ksc;
            const float* vs_src = c_hit ? cvs : vsc;
            const int src_ctx = c_hit ? (cache_slots * 64) : ctx;
            const int p_base = c_hit ? (c_slot * 64) : (blk * 64);
            for (int off = 0; off < n_tok; off += 8) {
                const int cnt = min(8, n_tok - off);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < cnt) {
                        const int p = p_base + off + r;
                        k_sm[r][tid] = load_kv_val<KV_MODE>(k_src, ks_src, kvh, src_ctx, p, tid);
                        v_sm[r][tid] = load_kv_val<KV_MODE>(v_src, vs_src, kvh, src_ctx, p, tid);
                    }
                }
                __syncthreads();
                if (g < G) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < cnt) {
                            float dot = 0.f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) dot += q_reg[i] * k_sm[r][lane + i * 32];
                            const float sc = p_warp_sum(dot);
                            const float m_new = fmaxf(m_i, sc);
                            const float alpha = (l_i > 0.f) ? __expf(m_i - m_new) : 0.f;
                            const float p = __expf(sc - m_new);
                            l_i = l_i * alpha + p;
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc_reg[i] = acc_reg[i] * alpha + p * v_sm[r][lane + i * 32];
                            m_i = m_new;
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Compressed Hopfield atom tile: 32 middle blocks x 2 atoms = 64 atoms
            const int a_tile = tile - (n_raw_fixed + k_req);
            const int mid_base = a_tile * 32;
            const int mid_cnt = min(32, n_mid - mid_base);
            for (int b_off = 0; b_off < mid_cnt; b_off += 4) {
                // 4 blocks x 2 atoms = 8 atoms staged together
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int bo = b_off + (r >> 1);
                    const int sub = r & 1;
                    const int blk = 1 + mid_base + bo;
                    const bool ok = (bo < mid_cnt) && (!has_open || om_row[blk] == 0);
                    if (tid == 0) v_ok[r] = ok ? 1 : 0;
                    if (ok) {
                        const size_t abase = (((size_t) kvh * max_blks + blk) * 2 + sub) * kHD;
                        k_sm[r][tid] = __half2float(ak[abase + tid]);
                        v_sm[r][tid] = __half2float(av[abase + tid]);
                        if (tid == 0) b_sm[r] = alw[((size_t) kvh * max_blks + blk) * 2 + sub];
                    }
                }
                __syncthreads();
                if (g < G) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (v_ok[r]) {
                            float dot = 0.f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) dot += q_reg[i] * k_sm[r][lane + i * 32];
                            const float sc = p_warp_sum(dot) + b_sm[r];
                            const float m_new = fmaxf(m_i, sc);
                            const float alpha = (l_i > 0.f) ? __expf(m_i - m_new) : 0.f;
                            const float p = __expf(sc - m_new);
                            l_i = l_i * alpha + p;
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc_reg[i] = acc_reg[i] * alpha + p * v_sm[r][lane + i * 32];
                            m_i = m_new;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (g < G) {
        const int row_h = (t - t0) * H + h_global;
        const size_t o = (size_t) row_h * kSplits + s_idx;
#pragma unroll
        for (int i = 0; i < 8; ++i) pacc[o * kHD + lane + i * 32] = acc_reg[i];
        if (lane == 0) {
            pm[o] = m_i;
            pl[o] = l_i;
        }
    }
}

// Kernel 3b: Merge kSplits partials and apply sigmoid(gate).
// Grid: nt * H, Block: 256 (1 thread per head_dim).
__global__ void k_photon_attn_merge(
    const float* pacc, const float* pm, const float* pl, const float* gate,
    int t0, int H, float* out) {
    const int row = blockIdx.x;
    const int t = t0 + row / H;
    const int h = row % H;
    const int d = threadIdx.x;

    float M = -INFINITY;
    for (int c = 0; c < kSplits; ++c) {
        const size_t o = (size_t) row * kSplits + c;
        if (pl[o] > 0.f) M = fmaxf(M, pm[o]);
    }
    float num = 0.f, den = 0.f;
    for (int c = 0; c < kSplits; ++c) {
        const size_t o = (size_t) row * kSplits + c;
        if (pl[o] > 0.f) {
            const float w = expf(pm[o] - M);
            num += w * pacc[o * kHD + d];
            den += w * pl[o];
        }
    }
    const size_t gi = ((size_t) t * H + h) * kHD + d;
    const float sg = 1.0f / (1.0f + expf(-gate[gi]));
    out[gi] = (den > 0.f ? (num / den) : 0.f) * sg;
}

}  // namespace q36_photon
