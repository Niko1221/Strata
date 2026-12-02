// src/ling32/ling32_mla_exp_hip.cu - EXPANDED-form MLA attention for prefill chunks on AMD (HIP, WMMA 16x16x16 f16; gfx11 and gfx12).
//
// The same function as the CUDA kernel of L32-CUDA (ling32_mla_exp.cu, branch f-ling32-mla), written from its design note for the AMD WMMA fragments:
//   * per chunk and MLA layer the latent cache rows of the whole key range are projected, slab by slab, into per-head keys K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide);
//     the 64 rope values of a key (k_pe) are shared by the heads; scores are 192 deep (128 + 64), values 128 wide: 2 x (192 + 128) flops per (query, key, head) instead of 2 x (576 + 512);
//   * every product of two fp32 numbers is the three-term fp16 split (x = hi + lo / 2048, hi = fp16(x), lo = fp16((x - hi) 2048): a b = hi hi + (hi lo + lo hi) / 2048, fp32 accumulate),
//     the BF16 projection weights are converted once to fp16 x 256 (exact), so a projection term has two products (c_hi W, c_lo W / 2048);
//   * softmax, scale, running sums, the rescale and the accumulation across tiles and slabs are fp32.
// AMD differences: a WMMA fragment is a 16-row tile of one operand with k contiguous per lane (ling32_dev.cuh: wmma_load), the accumulator element i of a lane is row wmma_row_of(i, lane) and
// column lane % 16 (gfx12: 8 (lane / 16) + i, gfx11: 2 i + lane / 16).  So scores S = Q K^T put the 16 keys of an n-tile in the 16 lanes of a half-wave and a softmax row reduction is a xor-shuffle
// over 16 lanes; P goes through a small per-wave LDS tile into the A fragment of P V; V is stored TRANSPOSED ([head][v][key]) by the projection, so its B fragment is 16 contiguous keys of one v.
// Q is split once per chunk into fp16 hi / lo planes in the workspace (the fragments are re-read per tile; the registers of gfx11 do not hold 24 of them).
//
// Workspace (mla_exph_workspace_bytes): K hi / lo [H][S][192] fp16, Vt hi / lo [H][128][S] fp16, Q hi / lo [Nmax][H][192] fp16, O [Nmax][H][128] f32, ML [Nmax][H][2] f32.
#include "ling32_kernels.hpp"

#if defined(STRATA_USE_HIP)

#include "ling32_dev.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

using namespace dev;

constexpr int kNope = 128, kRope = 64, kQK = 192, kVD = 128, kR = 512;
constexpr int kBK = 32;                    // keys per attention tile
constexpr int kKS = kQK + 8, kVS = kBK + 8, kPSs = kBK + 8;   // LDS row strides (halves): K rows, Vt rows, P rows
constexpr int kPBM = 64, kPS = 72;         // projection: keys per block, LDS row stride (halves)
constexpr int kWarps = 4;                  // attention: waves per block (16 query rows each)
constexpr float kInv2048 = 1.0f / 2048.0f;

__device__ __forceinline__ void split1(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn((x - __half2float(hi)) * 2048.0f);
}

__device__ __forceinline__ wacc_t wzero() {
    wacc_t z;
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = 0.0f;
    return z;
}

// ---------------------------------------------------------------------------------------------------------------- weights: BF16 -> fp16 x 256
__global__ void mla_exph_cvt_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float(static_cast<uint32_t>(in[i]) << 16) * 256.0f;
    const __half h = __float2half_rn(f);
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}

// ---------------------------------------------------------------------------------------------------------------- split the queries once per chunk
// q [N][H][192] fp32 -> Qhi / Qlo [N][H][192] fp16.  grid N * H, 192 threads.
__global__ void mla_exph_qsplit_kernel(const float* __restrict__ q, __half* __restrict__ Qhi, __half* __restrict__ Qlo) {
    const size_t o = static_cast<size_t>(blockIdx.x) * kQK + threadIdx.x;
    __half hi, lo;
    split1(q[o], hi, lo);
    Qhi[o] = hi;
    Qlo[o] = lo;
}

// ---------------------------------------------------------------------------------------------------------------- projection of a slab of keys
// grid (S / 64, H), 256 threads (8 waves).  C[n][key] = sum_k W[n][k] c[key][k]: A = the fp16 weights (M = n, 256 rows of the head: wk_b rows 0..127, then wv_b rows), B = the latent rows (N = keys), so the
// accumulator element i of a lane is output row n = ..., key = lane % 16 (a store of a half-wave covers 16 consecutive keys: the transposed V is written coalesced).  Each wave owns 32 weight rows.
__global__ void __launch_bounds__(256) mla_exph_proj_kernel(const void* __restrict__ cache_v, int lat_stride, int cfmt, const uint16_t* __restrict__ wk16, const uint16_t* __restrict__ wv16,
                                                            __half* __restrict__ Khi, __half* __restrict__ Klo, __half* __restrict__ Vthi, __half* __restrict__ Vtlo, int S, int k0, int nvalid) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ah = reinterpret_cast<__half*>(smem_raw);   // [64][72] hi plane of the latent rows
    __half* Al = Ah + kPBM * kPS;                       // lo plane
    __half* Ws = Al + kPBM * kPS;                       // [256][72]
    const int h = blockIdx.y, kb = blockIdx.x * kPBM;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    wacc_t accA[2][4], accX[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) { accA[m][n] = wzero(); accX[m][n] = wzero(); }
    for (int kc = 0; kc < kR / 64; ++kc) {
        __syncthreads();
        if (cfmt == 3) {   // the f16x2 cache already holds the hi / lo planes of the rows: row = [hi[W] | lo[W]] halves, W = lat_stride / 2 = 576
            const __half* cache = static_cast<const __half*>(cache_v);
            for (int u = tid; u < kPBM * 16; u += 256) {   // 64 keys x 64 values (4 per thread, 8 bytes per plane)
                const int key = u >> 4, c4 = u & 15;
                uint2 hv = make_uint2(0u, 0u), lv = make_uint2(0u, 0u);
                if (kb + key < nvalid) {
                    const __half* row = cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kc * 64 + c4 * 4;
                    hv = *reinterpret_cast<const uint2*>(row);
                    lv = *reinterpret_cast<const uint2*>(row + lat_stride / 2);
                }
                *reinterpret_cast<uint2*>(Ah + key * kPS + c4 * 4) = hv;
                *reinterpret_cast<uint2*>(Al + key * kPS + c4 * 4) = lv;
            }
        } else {
            const float* cache = static_cast<const float*>(cache_v);
            for (int u = tid; u < kPBM * 16; u += 256) {   // 64 keys x 64 floats
                const int key = u >> 4, c4 = u & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (kb + key < nvalid) v = *reinterpret_cast<const float4*>(cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kc * 64 + c4 * 4);
                __half hi[4], lo[4];
                split1(v.x, hi[0], lo[0]);
                split1(v.y, hi[1], lo[1]);
                split1(v.z, hi[2], lo[2]);
                split1(v.w, hi[3], lo[3]);
#pragma unroll
                for (int e = 0; e < 4; ++e) { Ah[key * kPS + c4 * 4 + e] = hi[e]; Al[key * kPS + c4 * 4 + e] = lo[e]; }
            }
        }
        for (int u = tid; u < 256 * 8; u += 256) {     // 256 weight rows x 64 halves
            const int n = u >> 3, c8 = u & 7;
            const uint16_t* src = (n < kNope ? wk16 + (static_cast<size_t>(h) * kNope + n) * kR : wv16 + (static_cast<size_t>(h) * kVD + (n - kNope)) * kR) + kc * 64 + c8 * 8;
            *reinterpret_cast<uint4*>(Ws + n * kPS + c8 * 8) = *reinterpret_cast<const uint4*>(src);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wfrag_t wf[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) wf[mt] = wmma_load(Ws + (32 * w + 16 * mt + (lane & 15)) * kPS + 16 * ks, lane);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const wfrag_t bh = wmma_load(Ah + (16 * nt + (lane & 15)) * kPS + 16 * ks, lane);
                const wfrag_t bl = wmma_load(Al + (16 * nt + (lane & 15)) * kPS + 16 * ks, lane);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    accA[mt][nt] = wmma_f16(wf[mt], bh, accA[mt][nt]);
                    accX[mt][nt] = wmma_f16(wf[mt], bl, accX[mt][nt]);
                }
            }
        }
    }
    constexpr float kUnscale = 1.0f / 256.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = 32 * w + 16 * mt + wmma_row_of(i, lane), key = kb + 16 * nt + (lane & 15);
                const float v = (accA[mt][nt][i] + accX[mt][nt][i] * kInv2048) * kUnscale;
                __half hi, lo;
                split1(v, hi, lo);
                if (n < kNope) {
                    const size_t o = (static_cast<size_t>(h) * S + key) * kQK + n;
                    Khi[o] = hi;
                    Klo[o] = lo;
                } else {
                    const size_t o = (static_cast<size_t>(h) * kVD + (n - kNope)) * S + key;
                    Vthi[o] = hi;
                    Vtlo[o] = lo;
                }
            }
}

// the rope part of the keys: k_pe (shared by all heads) split into the planes at columns 128..191; keys beyond nvalid are zero.  grid (S / 32, H), 256 threads
__global__ void mla_exph_rope_kernel(const void* __restrict__ cache_v, int lat_stride, int cfmt, __half* __restrict__ Khi, __half* __restrict__ Klo, int S, int k0, int nvalid) {
    const int h = blockIdx.y, key = blockIdx.x * 32 + (threadIdx.x >> 3), jp = threadIdx.x & 7;
    const size_t o = (static_cast<size_t>(h) * S + key) * kQK + kNope + jp * 8;
    if (cfmt == 3) {   // planes straight from the cache: k_pe values are at columns kR .. kR + 63 of each plane
        uint4 hv = make_uint4(0u, 0u, 0u, 0u), lv = hv;
        if (key < nvalid) {
            const __half* row = static_cast<const __half*>(cache_v) + static_cast<size_t>(k0 + key) * lat_stride + kR + jp * 8;
            hv = *reinterpret_cast<const uint4*>(row);
            lv = *reinterpret_cast<const uint4*>(row + lat_stride / 2);
        }
        *reinterpret_cast<uint4*>(Khi + o) = hv;
        *reinterpret_cast<uint4*>(Klo + o) = lv;
        return;
    }
    const float* cache = static_cast<const float*>(cache_v);
    float x[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = 0.0f;
    if (key < nvalid) {
        const float* src = cache + static_cast<size_t>(k0 + key) * lat_stride + kR + jp * 8;
        const float4 a = *reinterpret_cast<const float4*>(src), b = *reinterpret_cast<const float4*>(src + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        __half hi, lo;
        split1(x[e], hi, lo);
        Khi[o + e] = hi;
        Klo[o + e] = lo;
    }
}

// ---------------------------------------------------------------------------------------------------------------- attention over one slab
// grid (ceil(N / 64), H), 128 threads.  A wave owns 16 query rows (tokens) of one head.  S = Q K^T: A = Q (hi / lo fragments re-read from the planes), B = the key tile in LDS (a key = one fragment
// column, the 192 dims contiguous); three WMMA per product.  The accumulator element i of a lane is the query row wmma_row_of(i, lane) (keys: column lane % 16 of 2 n-tiles), so the softmax state
// is 8 values per lane (index i), reduced over the 16 lanes of a half-wave.  P (fp32) goes as hi / lo planes through a small per-wave LDS tile into the A fragments of O += P V; V is read as the B
// fragment from the transposed tile (v = column, 16 keys contiguous).  The state (O, m, l) of the rows lives in global memory between slabs.
constexpr size_t kAttnSmem = (2 * kBK * kKS + 2 * kVD * kVS + kWarps * 2 * 16 * kPSs) * sizeof(__half);

__global__ void __launch_bounds__(32 * kWarps) mla_exph_attn_kernel(const __half* __restrict__ Qhi, const __half* __restrict__ Qlo, const __half* __restrict__ Khi, const __half* __restrict__ Klo,
                                                                    const __half* __restrict__ Vthi, const __half* __restrict__ Vtlo, float* __restrict__ Oacc, float* __restrict__ ML, int N, int H,
                                                                    int pos0, int k0, int S, int nk_valid, int first, float scale) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ksh = reinterpret_cast<__half*>(smem_raw);   // hi [32][200]
    __half* Klsh = Ksh + kBK * kKS;                      // lo
    __half* Vsh = Klsh + kBK * kKS;                      // hi [128][40] (v rows, 32 keys + pad)
    __half* Vlsh = Vsh + kVD * kVS;                      // lo
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    __half* Ph = Vlsh + kVD * kVS + w * 2 * 16 * kPSs;   // this wave: P hi [16][40], lo
    __half* Pl = Ph + 16 * kPSs;
    const int h = blockIdx.y, row0 = blockIdx.x * 16 * kWarps;
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * kWarps - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);   // slab keys that any row of the block can see
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const float neg_inf = -__builtin_huge_valf();
    const int wrow0 = row0 + w * 16;
    int trow[8];   // the query token of accumulator element i
#pragma unroll
    for (int i = 0; i < 8; ++i) trow[i] = wrow0 + wmma_row_of(i, lane);
    const int tq = min(wrow0 + (lane & 15), N - 1);   // the token of the A fragment row (clamped: rows >= N are never stored)

    wacc_t acc[8];
    float m_i[8], l_i[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = wzero();
#pragma unroll
    for (int i = 0; i < 8; ++i) { m_i[i] = neg_inf; l_i[i] = 0.0f; }
    if (!first) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (trow[i] >= N) continue;
            const size_t r = static_cast<size_t>(trow[i]) * H + h;
            m_i[i] = ML[r * 2];
            l_i[i] = ML[r * 2 + 1];
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[d][i] = Oacc[r * kVD + 16 * d + (lane & 15)];
        }
    }
    const __half* qhp = Qhi + (static_cast<size_t>(tq) * H + h) * kQK;
    const __half* qlp = Qlo + (static_cast<size_t>(tq) * H + h) * kQK;

    for (int j = 0; j < ntiles; ++j) {
        __syncthreads();   // the previous tile is consumed
        {   // K tile: 32 rows x 24 chunks of 8 halves, hi and lo
            const size_t kbase = (static_cast<size_t>(h) * S + kBK * j) * kQK;
            for (int u = tid; u < kBK * 24; u += 32 * kWarps) {
                const int r = u / 24, c = u - r * 24;
                *reinterpret_cast<uint4*>(Ksh + r * kKS + c * 8) = *reinterpret_cast<const uint4*>(Khi + kbase + static_cast<size_t>(r) * kQK + c * 8);
                *reinterpret_cast<uint4*>(Klsh + r * kKS + c * 8) = *reinterpret_cast<const uint4*>(Klo + kbase + static_cast<size_t>(r) * kQK + c * 8);
            }
            // Vt tile: 128 v rows x 4 chunks of 8 keys
            for (int u = tid; u < kVD * 4; u += 32 * kWarps) {
                const int v = u >> 2, c = u & 3;
                const size_t o = (static_cast<size_t>(h) * kVD + v) * S + kBK * j + c * 8;
                *reinterpret_cast<uint4*>(Vsh + v * kVS + c * 8) = *reinterpret_cast<const uint4*>(Vthi + o);
                *reinterpret_cast<uint4*>(Vlsh + v * kVS + c * 8) = *reinterpret_cast<const uint4*>(Vtlo + o);
            }
        }
        __syncthreads();

        // ---- scores of the wave's 16 rows against 32 keys (two n-tiles)
        wacc_t c1[2] = {wzero(), wzero()}, cx[2] = {wzero(), wzero()};
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            const wfrag_t qh = wmma_load(qhp + 16 * ks, lane), ql = wmma_load(qlp + 16 * ks, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const wfrag_t kh = wmma_load(Ksh + (16 * nt + (lane & 15)) * kKS + 16 * ks, lane);
                const wfrag_t kl = wmma_load(Klsh + (16 * nt + (lane & 15)) * kKS + 16 * ks, lane);
                c1[nt] = wmma_f16(qh, kh, c1[nt]);
                cx[nt] = wmma_f16(qh, kl, cx[nt]);
                cx[nt] = wmma_f16(ql, kh, cx[nt]);
            }
        }

        // ---- online softmax: element i = query row trow[i], keys 16 nt + lane % 16
        float corr[8];
        float p[2][8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qpos = pos0 + trow[i];
            float s[2];
            float mx = neg_inf;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key_local = kBK * j + 16 * nt + (lane & 15);
                const bool vis = key_local < nk_valid && k0 + key_local <= qpos && trow[i] < N;
                s[nt] = vis ? (c1[nt][i] + cx[nt][i] * kInv2048) * scale : neg_inf;
                mx = fmaxf(mx, s[nt]);
            }
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 16));
            const float mn = fmaxf(m_i[i], mx);
            const float cr = (mn == neg_inf) ? 1.0f : ((m_i[i] == neg_inf) ? 0.0f : expf(m_i[i] - mn));
            float ps = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                p[nt][i] = (mn == neg_inf || s[nt] == neg_inf) ? 0.0f : expf(s[nt] - mn);
                ps += p[nt][i];
            }
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o, 16);
            l_i[i] = l_i[i] * cr + ps;
            m_i[i] = mn;
            corr[i] = cr;
        }
#pragma unroll
        for (int d = 0; d < 8; ++d)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[d][i] *= corr[i];

        // ---- P (hi / lo) to the wave's LDS tile: row = query row of the element, column = key
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                __half hi, lo;
                split1(p[nt][i], hi, lo);
                const int r = wmma_row_of(i, lane), c = 16 * nt + (lane & 15);
                Ph[r * kPSs + c] = hi;
                Pl[r * kPSs + c] = lo;
            }
        __syncthreads();   // (the wave's own tile; a block barrier is the simple, correct LDS fence)

        // ---- O += P V : A = P (16 rows x 16 keys), B = Vt (column v, 16 keys contiguous); three WMMA per product, the cross terms in their own accumulator (scaled 1/2048 per tile)
        wfrag_t ph[2], pl[2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            ph[kk] = wmma_load(Ph + (lane & 15) * kPSs + 16 * kk, lane);
            pl[kk] = wmma_load(Pl + (lane & 15) * kPSs + 16 * kk, lane);
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            wacc_t tmp = wzero();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const wfrag_t vh = wmma_load(Vsh + (16 * d + (lane & 15)) * kVS + 16 * kk, lane);
                const wfrag_t vl = wmma_load(Vlsh + (16 * d + (lane & 15)) * kVS + 16 * kk, lane);
                acc[d] = wmma_f16(ph[kk], vh, acc[d]);
                tmp = wmma_f16(ph[kk], vl, tmp);
                tmp = wmma_f16(pl[kk], vh, tmp);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[d][i] += tmp[i] * kInv2048;
        }
    }

    // ---- state out
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (trow[i] >= N) continue;
        const size_t r = static_cast<size_t>(trow[i]) * H + h;
#pragma unroll
        for (int d = 0; d < 8; ++d) Oacc[r * kVD + 16 * d + (lane & 15)] = acc[d][i];
        if ((lane & 15) == 0) { ML[r * 2] = m_i[i]; ML[r * 2 + 1] = l_i[i]; }
    }
}

// out[t][h][v] = O / l * sigmoid(gate[t][h]).  grid (N, H), 128 threads
__global__ void mla_exph_final_kernel(const float* __restrict__ Oacc, const float* __restrict__ ML, const float* __restrict__ gate, float* __restrict__ out, int H) {
    const size_t th = static_cast<size_t>(blockIdx.x) * H + blockIdx.y;
    const float l = ML[th * 2 + 1];
    const float mult = l > 0.0f ? 1.0f / l : 0.0f;
    const float gv = 1.0f / (1.0f + expf(-gate[th]));
    out[th * kVD + threadIdx.x] = Oacc[th * kVD + threadIdx.x] * mult * gv;
}

}  // namespace

bool mla_exph_ok(int nope, int rope, int vhead, int kv_lora) { return nope == kNope && rope == kRope && vhead == kVD && kv_lora == kR; }

size_t mla_exph_workspace_bytes(int nmax, int H, int slab) {
    const size_t kv = static_cast<size_t>(H) * slab * (2 * kQK + 2 * kVD) * sizeof(__half);
    const size_t qp = static_cast<size_t>(nmax) * H * 2 * kQK * sizeof(__half);
    const size_t st = static_cast<size_t>(nmax) * H * (kVD + 2) * sizeof(float);
    return kv + qp + st + 256;
}

void mla_exph_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) {
    mla_exph_cvt_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(bf16_in, fp16_out, n);
    check_cuda(cudaGetLastError(), "mla_exph_cvt_kernel launch");
}

// q [N][H][192] (nope then rope), cache fp32 [kv][lat_stride] (c 512 then k_pe 64), out [N][H][128] (already times sigmoid(gate)).  pos0 = cache position of token 0; the keys are 0 .. pos0 + N - 1.
void mla_exph_prefill(const float* q, const void* cache, int lat_stride, int cfmt, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                      size_t ws_bytes, int slab, cudaStream_t s) {
    if (slab <= 0 || (slab % kPBM) != 0 || (slab % kBK) != 0) { std::fprintf(stderr, "ling32: expanded MLA slab must be a multiple of 64\n"); std::abort(); }
    char* p = static_cast<char*>(ws);
    const size_t kpl = static_cast<size_t>(H) * slab * kQK, vpl = static_cast<size_t>(H) * slab * kVD, qpl = static_cast<size_t>(N) * H * kQK;
    __half* Khi = reinterpret_cast<__half*>(p);
    __half* Klo = Khi + kpl;
    __half* Vthi = Klo + kpl;
    __half* Vtlo = Vthi + vpl;
    __half* Qhi = Vtlo + vpl;
    __half* Qlo = Qhi + qpl;
    float* Oacc = reinterpret_cast<float*>(Qlo + qpl);
    float* ML = Oacc + static_cast<size_t>(N) * H * kVD;
    if (static_cast<size_t>(reinterpret_cast<char*>(ML + static_cast<size_t>(N) * H * 2) - p) > ws_bytes) { std::fprintf(stderr, "ling32: expanded MLA workspace too small\n"); std::abort(); }
    const size_t proj_smem = (2 * kPBM * kPS + 256 * kPS) * sizeof(__half);
    set_dyn_smem(mla_exph_proj_kernel, proj_smem, 0, "mla_exph_proj_kernel");
    set_dyn_smem(mla_exph_attn_kernel, kAttnSmem, 0, "mla_exph_attn_kernel");
    mla_exph_qsplit_kernel<<<static_cast<unsigned>(static_cast<size_t>(N) * H), kQK, 0, s>>>(q, Qhi, Qlo);
    const int total = pos0 + N;
    for (int k0 = 0; k0 < total; k0 += slab) {
        const int nvalid = std::min(slab, total - k0);
        mla_exph_proj_kernel<<<dim3(slab / kPBM, H), 256, proj_smem, s>>>(cache, lat_stride, cfmt, wk16, wv16, Khi, Klo, Vthi, Vtlo, slab, k0, nvalid);
        mla_exph_rope_kernel<<<dim3(slab / 32, H), 256, 0, s>>>(cache, lat_stride, cfmt, Khi, Klo, slab, k0, nvalid);
        mla_exph_attn_kernel<<<dim3((N + 16 * kWarps - 1) / (16 * kWarps), H), 32 * kWarps, kAttnSmem, s>>>(Qhi, Qlo, Khi, Klo, Vthi, Vtlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        check_cuda(cudaGetLastError(), "mla_exph slab launch");
    }
    mla_exph_final_kernel<<<dim3(N, H), kVD, 0, s>>>(Oacc, ML, gate, out, H);
    check_cuda(cudaGetLastError(), "mla_exph_final_kernel launch");
}

}  // namespace strata::ling32::gpu

#endif  // STRATA_USE_HIP
