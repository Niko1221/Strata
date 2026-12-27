// ncx_oldtc_experts.cuh - grouped routed-expert prefill on FP16 tensor cores (wmma 16x16x16, FP32 accumulate) for Volta sm_70 and Turing sm_75
// (sp-pp-old lane). Included by ncx_kernels.cu after ncx_expert_grouped.inc; it only uses that file's sb_decode8, and has its own
// work-item builder. Sits beside the TF32 kernels of sm_80+ (which need cvt.tf32 / m16n8k8 tf32 and so cannot run here).
//
// Work items hold up to MTH pairs of one expert; kernels are persistent over flattened (work item, weight-row tile) tasks so each launch uses
// exactly the resident block count instead of thousands of empty blocks per staging group. NW warps share a 64-row weight tile and split the
// M pair tiles between pairs of warps, keeping occupancy up at MTH 64/128 without increasing shared memory.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <mma.h>

template <int MTH>
__global__ void k_group_pairs_h(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
                                int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
                                int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + MTH - 1) / MTH;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * MTH < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * MTH;
            wl_c[g] = min(MTH, c - k * MTH);
        }
    }
}


// Dual-list builder: experts with <=96 routed pairs keep the 96-pair kernel (one work item);
// heavier experts get 192-pair work items so their weights are decoded once for up to 192 pairs.
// ng_out[0] = number of low work items, ng_out[1] = number of heavy work items.
__global__ void k_group_pairs_h_dual(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
                                     int* __restrict__ order, int* __restrict__ lo_e, int* __restrict__ lo_s, int* __restrict__ lo_c,
                                     int* __restrict__ hi_e, int* __restrict__ hi_s, int* __restrict__ hi_c,
                                     int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, gl = 0, gh = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            s += c;
            if (c <= 0) continue;
            if (c <= 96) {
                lo_e[gl] = e; lo_s[gl] = start[e]; lo_c[gl] = c; ++gl;
            } else {
                for (int k = 0; k * 192 < c; ++k) {
                    const int g = gh++;
                    hi_e[g] = e;
                    hi_s[g] = start[e] + k * 192;
                    hi_c[g] = min(192, c - k * 192);
                }
            }
        }
        ng_out[0] = gl;
        ng_out[1] = gh;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

namespace oldtc {
constexpr int LDT = 128 + 8;          // smem row stride (halves) of a K tile (16 B multiple, rows start 32 B apart in the fragments)
constexpr int BROWS = 64;             // default weight rows per block

template <int MTH, int BROWS_T = BROWS>
struct Cfg {
    static constexpr int MT = MTH / 16;
    static constexpr int SMEM_A = MTH * LDT * 2;
    static constexpr int SMEM_B = BROWS_T * LDT * 2;
    static constexpr int SMEM_TOTAL = SMEM_A + SMEM_B;
};

// 8 values -> 8 halves (one 16-byte smem store)
__device__ __forceinline__ void store8_h(__half* dst, const float (&w)[8]) {
    __half2 h0 = __floats2half2_rn(w[0], w[1]), h1 = __floats2half2_rn(w[2], w[3]), h2 = __floats2half2_rn(w[4], w[5]), h3 = __floats2half2_rn(w[6], w[7]);
    uint4 u;
    u.x = *reinterpret_cast<uint32_t*>(&h0);
    u.y = *reinterpret_cast<uint32_t*>(&h1);
    u.z = *reinterpret_cast<uint32_t*>(&h2);
    u.w = *reinterpret_cast<uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(dst) = u;
}

// Codec-specialized load/decode for the hot routed-expert path: CODE is compile-time so no
// per-call codec branches remain in the unrolled kt loop.
template <int CODE>
__device__ __forceinline__ void sb_load1_c(const uint8_t* __restrict__ base, int rows, int K, int row, int sbi, int lane, SbRaw& r) {
    if constexpr (CODE == DC_E8P) {
        const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * 70;
        r.eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
        r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
    } else if constexpr (CODE == DC_S3) {
        const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * 102;
        r.eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
        r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
        r.b = (uint32_t)sb[70 + lane];
    } else if constexpr (CODE == DC_MX) {
        const uint8_t* p0 = base + (size_t)row * (K >> 1) + (size_t)sbi * 128;
        const uint8_t* sc = base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8;
        r.a = *reinterpret_cast<const uint32_t*>(p0 + lane * 4);
        r.eff = ue8m0_f((int)sc[lane >> 2]);
    }
}
template <int CODE>
__device__ __forceinline__ void sb_load2_c(SbRaw& r, const uint8_t* __restrict__ e8p) {
    if constexpr (CODE == DC_E8P) {
        const uint2 tv = *reinterpret_cast<const uint2*>(e8p + (r.a & 255u) * 8);
        r.b = tv.x; r.c = tv.y;
    }
}
template <int CODE>
__device__ __forceinline__ void sb_decode8_c(const SbRaw& r, float (&w)[8]) {
    if constexpr (CODE == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t mw[2] = {r.b, r.c};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mag = (float)((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
            const uint32_t sign = (sg & (1u << k)) << (31 - k);
            w[k] = __uint_as_float(__float_as_uint(mag) | sign) * r.eff;
        }
    } else if constexpr (CODE == DC_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (r.a >> (8 * j)) & 0xFFu;
            w[2 * j] = e2m1_val(byte & 15) * r.eff;
            w[2 * j + 1] = e2m1_val(byte >> 4) * r.eff;
        }
    } else {  // DC_S3
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
            w[k] = ((float)q - 3.5f) * r.eff;
        }
    }
}

// Fast E8P oldtc path: e8p points at the extended table (see e8p_build_aug).
struct SbFast {
    float eff;
    uint32_t a;
    uint4 h;
};
__device__ __forceinline__ void sb_load1_e8p_fast(const uint8_t* __restrict__ base, int rows, int K, int row, int sbi,
                                                   int lane, SbFast& r) {
    (void)rows;
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * 70;
    r.eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
    r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
}
__device__ __forceinline__ void sb_load2_e8p_fast(SbFast& r, const uint8_t* __restrict__ e8p) {
    r.h = *reinterpret_cast<const uint4*>(e8p + 2048 + (r.a & 255u) * 16);
}
__device__ __forceinline__ void sb_decode_store_e8p_fast(const SbFast& r, const uint8_t* __restrict__ e8p, __half* dst) {
    const uint4 sg = *reinterpret_cast<const uint4*>(e8p + 6144 + (r.a >> 8) * 16);
    const __half2 eff2 = __float2half2_rn(r.eff);
    uint32_t m0 = r.h.x ^ sg.x, m1 = r.h.y ^ sg.y, m2 = r.h.z ^ sg.z, m3 = r.h.w ^ sg.w;
    __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&m0), eff2);
    __half2 v1 = __hmul2(*reinterpret_cast<__half2*>(&m1), eff2);
    __half2 v2 = __hmul2(*reinterpret_cast<__half2*>(&m2), eff2);
    __half2 v3 = __hmul2(*reinterpret_cast<__half2*>(&m3), eff2);
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&v0);
    out.y = *reinterpret_cast<uint32_t*>(&v1);
    out.z = *reinterpret_cast<uint32_t*>(&v2);
    out.w = *reinterpret_cast<uint32_t*>(&v3);
    *reinterpret_cast<uint4*>(dst) = out;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
using namespace nvcuda;
// one k16 step of the block tile: this warp owns weight rows wg*16..+15 and WMT pair tiles starting at mt0
template <int WMT>
__device__ __forceinline__ void mma_tile(const __half* sA, const __half* sB, int wg, int mt0, int cnt,
                                         wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[WMT]) {
    if (mt0 * 16 >= cnt) return;  // this warp's whole pair range is inactive: skip duplicate B loads
    #pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fb, sB + (size_t)(wg * 16) * LDT + ks, LDT);
        #pragma unroll
        for (int mt = 0; mt < WMT; ++mt) {
            if ((mt0 + mt) * 16 < cnt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, sA + (size_t)((mt0 + mt) * 16) * LDT + ks, LDT);
                wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
            }
        }
    }
}

template <int CODE, int MTH, int BROWS_T, int NW, int WMT, bool FASTD>
__device__ __forceinline__ void run_w1_loop(const ExpDesc& d, const int* __restrict__ s_tok, const __half* __restrict__ zhsel,
                                            const uint8_t* __restrict__ e8p, int rowblk, int cnt, int warp, int lane, int uu, int rb,
                                            int wg, int mt0, __half* sA, __half* sB,
                                            wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[WMT]) {
    constexpr int ROWS = 4096, COLS = 768;
    constexpr int RPER = BROWS_T / (NW * 2);
    constexpr bool F = FASTD && CODE == DC_E8P;
    SbRaw rr[RPER];
    SbFast fr[RPER];
    #pragma unroll
    for (int i = 0; i < RPER; ++i) {
        if constexpr (F) sb_load1_e8p_fast(d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, fr[i]);
        else sb_load1_c<CODE>(d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, rr[i]);
    }
    #pragma unroll 2
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < RPER; ++i) {
            if constexpr (F) sb_load2_e8p_fast(fr[i], e8p);
            else sb_load2_c<CODE>(rr[i], e8p);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < RPER; ++i) {
            if constexpr (F) sb_decode_store_e8p_fast(fr[i], e8p, sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8);
            else {
                float w[8];
                sb_decode8_c<CODE>(rr[i], w);
                store8_h(sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8, w);
            }
        }
        #pragma unroll
        for (int j = 0; j < MTH / NW; ++j) {
            const int q = warp + NW * j;
            uint2 u = make_uint2(0u, 0u);
            if (q < cnt) {
                const int tok = s_tok[q];
                u = *reinterpret_cast<const uint2*>(zhsel + (size_t)tok * COLS + kt * 128 + lane * 4);
            }
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < RPER; ++i) {
                if constexpr (F) sb_load1_e8p_fast(d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, fr[i]);
                else sb_load1_c<CODE>(d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, rr[i]);
            }
        }
        __syncthreads();
        mma_tile<WMT>(sA, sB, wg, mt0, cnt, acc);
    }
}

template <int CODE, int MTH, int BROWS_T, int NW, int WMT, bool FASTD>
__device__ __forceinline__ void run_w2_loop(const ExpDesc& d, const int* __restrict__ s_ord, const __half* __restrict__ abufh,
                                            const uint8_t* __restrict__ e8p, int rowblk, int cnt, int warp, int lane, int uu, int rb,
                                            int wg, int mt0, __half* sA, __half* sB,
                                            wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[WMT]) {
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int RPER = BROWS_T / (NW * 2);
    const uint8_t* base = d.base + d.w2off;
    constexpr bool F = FASTD && CODE == DC_E8P;
    SbRaw rr[RPER];
    SbFast fr[RPER];
    #pragma unroll
    for (int i = 0; i < RPER; ++i) {
        if constexpr (F) sb_load1_e8p_fast(base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, fr[i]);
        else sb_load1_c<CODE>(base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, rr[i]);
    }
    #pragma unroll 2
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < RPER; ++i) {
            if constexpr (F) sb_load2_e8p_fast(fr[i], e8p);
            else sb_load2_c<CODE>(rr[i], e8p);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < RPER; ++i) {
            if constexpr (F) sb_decode_store_e8p_fast(fr[i], e8p, sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8);
            else {
                float w[8];
                sb_decode8_c<CODE>(rr[i], w);
                store8_h(sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8, w);
            }
        }
        #pragma unroll
        for (int j = 0; j < MTH / NW; ++j) {
            const int q = warp + NW * j;
            uint2 u = make_uint2(0u, 0u);
            if (q < cnt) u = *reinterpret_cast<const uint2*>(abufh + (size_t)s_ord[q] * COLS + kt * 128 + lane * 4);
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < RPER; ++i) {
                if constexpr (F) sb_load1_e8p_fast(base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, fr[i]);
                else sb_load1_c<CODE>(base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, rr[i]);
            }
        }
        __syncthreads();
        mma_tile<WMT>(sA, sB, wg, mt0, cnt, acc);
    }
}

// accumulators -> smem (reusing the dynamic shared buffer) -> out[p][row]; this warp's fragments live at warp * WMT * 256
template <int WMT>
__device__ __forceinline__ void write_out(float* sC, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[WMT], int warp, int wg, int mt0,
                                          int cnt, const int* __restrict__ order, int s0, float* __restrict__ out, int ncols, int rowbase) {
    const int lane = threadIdx.x & 31;
    float* mine = sC + warp * (WMT * 256);
    #pragma unroll
    for (int mt = 0; mt < WMT; ++mt) {
        if ((mt0 + mt) * 16 < cnt) wmma::store_matrix_sync(mine + mt * 256, acc[mt], 16, wmma::mem_row_major);
    }
    __syncwarp();
    #pragma unroll
    for (int mt = 0; mt < WMT; ++mt) {
        if ((mt0 + mt) * 16 >= cnt) continue;
        const int m = (mt0 + mt) * 16 + (lane >> 1);
        if (m < cnt) {
            const float4* src = reinterpret_cast<const float4*>(mine + mt * 256 + (lane >> 1) * 16 + (lane & 1) * 8);
            float4* dst = reinterpret_cast<float4*>(out + (size_t)order[s0 + m] * ncols + rowbase + wg * 16 + (lane & 1) * 8);
            dst[0] = src[0];
            dst[1] = src[1];
        }
    }
}
// half-output variant: same smem layout, packs 8 FP32 accumulators into one 16-byte half store
template <int WMT>
__device__ __forceinline__ void write_out_half(float* sC, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[WMT], int warp, int wg, int mt0,
                                               int cnt, const int* __restrict__ order, int s0, __half* __restrict__ out, int ncols, int rowbase) {
    const int lane = threadIdx.x & 31;
    float* mine = sC + warp * (WMT * 256);
    #pragma unroll
    for (int mt = 0; mt < WMT; ++mt)
        if ((mt0 + mt) * 16 < cnt) wmma::store_matrix_sync(mine + mt * 256, acc[mt], 16, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int mt = 0; mt < WMT; ++mt) {
        if ((mt0 + mt) * 16 >= cnt) continue;
        const int m = (mt0 + mt) * 16 + (lane >> 1);
        if (m < cnt) {
            const float4* src = reinterpret_cast<const float4*>(mine + mt * 256 + (lane >> 1) * 16 + (lane & 1) * 8);
            float4 a = src[0], b = src[1];
            __half2 h0 = __floats2half2_rn(a.x, a.y), h1 = __floats2half2_rn(a.z, a.w);
            __half2 h2 = __floats2half2_rn(b.x, b.y), h3 = __floats2half2_rn(b.z, b.w);
            uint4 u;
            u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
            u.z = *reinterpret_cast<uint32_t*>(&h2); u.w = *reinterpret_cast<uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(out + (size_t)order[s0 + m] * ncols + rowbase + wg * 16 + (lane & 1) * 8) = u;
        }
    }
}
#endif
}  // namespace oldtc

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p); persistent flattened task grid, NW*32 threads
template <int MTH, int BROWS_T, int NW, int MINB = 2, bool FASTD = false>
__global__ void __launch_bounds__(NW * 32, MINB) k_expert_w1_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const __nv_bfloat16* __restrict__ zb, const __half* __restrict__ zhl,
                                                          const __half* __restrict__ zhraw,
                                                          const uint8_t* __restrict__ e8p, int K10,
                                                          float* __restrict__ h, __half* __restrict__ hh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc;
    using C = Cfg<MTH, BROWS_T>;
    constexpr int BROWS = BROWS_T;
    constexpr int ROWS = 4096, COLS = 768;
    constexpr int NX = ROWS / BROWS;
    constexpr int NG = BROWS / 16;
    constexpr int SPLIT = NW / NG;
    constexpr int WMT = (MTH / 16) / SPLIT;
    constexpr int RPER = BROWS / (NW * 2);
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int s_tok[MTH];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + C::SMEM_A);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wg = warp / SPLIT;
    const int sub = warp - wg * SPLIT;
    const int mt0 = sub * WMT;
    const int uu = tid & 15, rb = tid >> 4;
    const int ngv = *ng;
    const int ntasks = ngv * NX;
    for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
        const int it = task / NX, xb = task - it * NX;
        const int rowblk = xb * BROWS;
        const ExpDesc d = tab[wl_e[it]];
        if (d.base == nullptr) continue;
        const int cnt = wl_c[it], s0 = wl_s[it];
        for (int q = tid; q < MTH; q += NW * 32) s_tok[q] = (q < cnt) ? (order[s0 + q] / K10) : 0;
        __syncthreads();
        const __half* zhsel = (d.flags & 1) ? zhl : zhraw;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WMT];
        #pragma unroll
        for (int mt = 0; mt < WMT; ++mt) wmma::fill_fragment(acc[mt], 0.f);
        bool fast = false;
        if (zhsel) {
            if (d.c1 == DC_E8P) {
                run_w1_loop<DC_E8P, MTH, BROWS_T, NW, WMT, FASTD>(d, s_tok, zhsel, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc);
                fast = true;
            }
            else if (d.c1 == DC_S3) { run_w1_loop<DC_S3, MTH, BROWS_T, NW, WMT, false>(d, s_tok, zhsel, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc); fast = true; }
            else if (d.c1 == DC_MX) { run_w1_loop<DC_MX, MTH, BROWS_T, NW, WMT, false>(d, s_tok, zhsel, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc); fast = true; }
        }
        if (!fast) {
            SbRaw rr[RPER];
            #pragma unroll
            for (int i = 0; i < RPER; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, rr[i]);
            #pragma unroll 1
            for (int kt = 0; kt < COLS / 128; ++kt) {
                #pragma unroll
                for (int i = 0; i < RPER; ++i) sb_load2(d.c1, rr[i], e8p);
                __syncthreads();
                #pragma unroll
                for (int i = 0; i < RPER; ++i) {
                    float w[8];
                    sb_decode8(d.c1, rr[i], w);
                    store8_h(sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8, w);
                }
                #pragma unroll
                for (int j = 0; j < MTH / NW; ++j) {
                    const int q = warp + NW * j;
                    uint2 u = make_uint2(0u, 0u);
                    if (q < cnt) {
                        if (zhsel) {
                            u = *reinterpret_cast<const uint2*>(zhsel + (size_t)s_tok[q] * COLS + kt * 128 + lane * 4);
                        } else {
                            float v[4] = {0.f, 0.f, 0.f, 0.f};
                            const __nv_bfloat16* zr = zb + (size_t)s_tok[q] * COLS + kt * 128 + lane * 4;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                            if (d.flags & 1) warp_fwht128(v, lane);
                            __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
                            u.x = *reinterpret_cast<uint32_t*>(&h0);
                            u.y = *reinterpret_cast<uint32_t*>(&h1);
                        }
                    }
                    *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
                }
                if (kt + 1 < COLS / 128) {
                    const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
                    #pragma unroll
                    for (int i = 0; i < RPER; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, rr[i]);
                }
                __syncthreads();
                mma_tile<WMT>(sA, sB, wg, mt0, cnt, acc);
            }
        }
        __syncthreads();
        if (hh) write_out_half<WMT>(reinterpret_cast<float*>(smem_raw), acc, warp, wg, mt0, cnt, order, s0, hh, ROWS, rowblk);
        else write_out<WMT>(reinterpret_cast<float*>(smem_raw), acc, warp, wg, mt0, cnt, order, s0, h, ROWS, rowblk);
    }
#endif
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p); abuf is the pre-activated FP32 w1 output.
template <int MTH, int BROWS_T, int NW, int MINB = 2, bool FASTD = false>
__global__ void __launch_bounds__(NW * 32, MINB) k_expert_w2_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                          const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                          const float* __restrict__ abuf, const __half* __restrict__ abufh,
                                                          const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc;
    using C = Cfg<MTH, BROWS_T>;
    constexpr int BROWS = BROWS_T;
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int NX = ROWS / BROWS;
    constexpr int NG = BROWS / 16;
    constexpr int SPLIT = NW / NG;
    constexpr int WMT = (MTH / 16) / SPLIT;
    constexpr int RPER = BROWS / (NW * 2);
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int s_ord[MTH];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + C::SMEM_A);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wg = warp / SPLIT;
    const int sub = warp - wg * SPLIT;
    const int mt0 = sub * WMT;
    const int uu = tid & 15, rb = tid >> 4;
    const int ngv = *ng;
    const int ntasks = ngv * NX;
    for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
        const int it = task / NX, xb = task - it * NX;
        const int rowblk = xb * BROWS;
        const ExpDesc d = tab[wl_e[it]];
        if (d.base == nullptr) continue;
        const uint8_t* base = d.base + d.w2off;
        const int cnt = wl_c[it], s0 = wl_s[it];
        for (int q = tid; q < MTH; q += NW * 32) s_ord[q] = (q < cnt) ? order[s0 + q] : 0;
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WMT];
        #pragma unroll
        for (int mt = 0; mt < WMT; ++mt) wmma::fill_fragment(acc[mt], 0.f);
        bool fast = false;
        if (abufh) {
            if (d.c2 == DC_E8P) {
                run_w2_loop<DC_E8P, MTH, BROWS_T, NW, WMT, FASTD>(d, s_ord, abufh, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc);
                fast = true;
            }
            else if (d.c2 == DC_S3) { run_w2_loop<DC_S3, MTH, BROWS_T, NW, WMT, false>(d, s_ord, abufh, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc); fast = true; }
            else if (d.c2 == DC_MX) { run_w2_loop<DC_MX, MTH, BROWS_T, NW, WMT, false>(d, s_ord, abufh, e8p, rowblk, cnt, warp, lane, uu, rb, wg, mt0, sA, sB, acc); fast = true; }
        }
        if (!fast) {
            SbRaw rr[RPER];
            #pragma unroll
            for (int i = 0; i < RPER; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + (NW * 2) * i, 0, uu, rr[i]);
            #pragma unroll 1
            for (int kt = 0; kt < COLS / 128; ++kt) {
                #pragma unroll
                for (int i = 0; i < RPER; ++i) sb_load2(d.c2, rr[i], e8p);
                __syncthreads();
                #pragma unroll
                for (int i = 0; i < RPER; ++i) {
                    float w[8];
                    sb_decode8(d.c2, rr[i], w);
                    store8_h(sB + (size_t)(rb + (NW * 2) * i) * LDT + uu * 8, w);
                }
                #pragma unroll
                for (int j = 0; j < MTH / NW; ++j) {
                    const int q = warp + NW * j;
                    uint2 u = make_uint2(0u, 0u);
                    if (q < cnt) {
                        if (abufh) {
                            u = *reinterpret_cast<const uint2*>(abufh + (size_t)s_ord[q] * COLS + kt * 128 + lane * 4);
                        } else {
                            const float4 hv = *reinterpret_cast<const float4*>(abuf + (size_t)s_ord[q] * COLS + kt * 128 + lane * 4);
                            __half2 h0 = __floats2half2_rn(hv.x, hv.y), h1 = __floats2half2_rn(hv.z, hv.w);
                            u.x = *reinterpret_cast<uint32_t*>(&h0);
                            u.y = *reinterpret_cast<uint32_t*>(&h1);
                        }
                    }
                    *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
                }
                if (kt + 1 < COLS / 128) {
                    const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
                    #pragma unroll
                    for (int i = 0; i < RPER; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + (NW * 2) * i, sbi, uo, rr[i]);
                }
                __syncthreads();
                mma_tile<WMT>(sA, sB, wg, mt0, cnt, acc);
            }
        }
        __syncthreads();
        write_out<WMT>(reinterpret_cast<float*>(smem_raw), acc, warp, wg, mt0, cnt, order, s0, y, ROWS, rowblk);
    }
#endif
}

// One block per (token, expert) pair, 8 warps: each warp does 4 of the 32 128-wide chunks of clamped relu^2 + H transform.
__global__ void k_expert_act_pair_h(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                    const float* __restrict__ h, float clamp_scale, float* __restrict__ a, int p_off = 0) {
    const int idx = (int)blockIdx.x + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool fw = (d.flags & 2) != 0;
    for (int ch = warp; ch < 32; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (fw) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(a + (size_t)p * 4096 + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Half-IO variant of k_expert_act_pair_h: reads the half W1 buffer and writes the half W2 input buffer directly.
__global__ void k_expert_act_pair_h_half(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                         const __half* __restrict__ h, float clamp_scale, __half* __restrict__ a, int p_off = 0) {
    const int idx = (int)blockIdx.x + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool fw = (d.flags & 2) != 0;
    for (int ch = warp; ch < 32; ch += 8) {
        const uint2 u = *reinterpret_cast<const uint2*>(h + (size_t)p * 4096 + ch * 128 + lane * 4);
        __half2 x0 = *reinterpret_cast<const __half2*>(&u.x), x1 = *reinterpret_cast<const __half2*>(&u.y);
        float2 f0 = __half22float2(x0), f1 = __half22float2(x1);
        float v[4] = {act_relu2(f0.x, clamp_scale), act_relu2(f0.y, clamp_scale), act_relu2(f1.x, clamp_scale), act_relu2(f1.y, clamp_scale)};
        if (fw) warp_fwht128(v, lane);
        __half2 o0 = __floats2half2_rn(v[0], v[1]), o1 = __floats2half2_rn(v[2], v[3]);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(a + (size_t)p * 4096 + ch * 128 + lane * 4) = o;
    }
}

struct GroupedScratchH {
    int* order = nullptr;
    int* wl = nullptr;  // wl_e | wl_s | wl_c, each cap2 ints
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};
static int g_grouped_h_on = 0;

template <int MTH, int NW, int BROWS_T = 64, int MINB = 2>
static bool launch_expert_pairs_grouped_h_impl(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                                               const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st) {
    // np == -1 is a startup prewarm probe: run only the per-device kernel attribute/occupancy
    // setup below so the first live prefill does not pay its lazy cuModule/attribute cost.
    if (np != -1 && (g_cur_T < NCX_GROUPED_MIN_T || np < 1 || np > (1 << 20) || g_expert_mode != 0 || sc.h == nullptr)) return false;
    using C = oldtc::Cfg<MTH, BROWS_T>;
    static GroupedScratchH scratch[16][2];
    static bool attrs[16] = {};
    static int nblocks[16] = {};
    static bool attrs_hi[16] = {};
    static int nblocks_hi[16] = {};
    static const bool dual = std::getenv("NCX_OLDTC_DUAL") && std::atoi(std::getenv("NCX_OLDTC_DUAL")) != 0;
    const bool fastd = (std::getenv("NCX_OLDTC_HDEC") && std::atoi(std::getenv("NCX_OLDTC_HDEC")) != 0) && np <= 512;  // decode-like np; prefill np=T*10
    if (np != -1 && std::getenv("NCX_FASTD_DBG")) {
        static int lastT = -1, lastNp = -1;
        if (g_cur_T != lastT || np != lastNp) { std::fprintf(stderr, "[fastd] T=%d np=%d fast=%d\n", g_cur_T, np, (int)fastd); lastT = g_cur_T; lastNp = np; }
    }
    const int dev = grouped_device();
    const int dev_sm = grouped_device_sm(dev);
    const bool peer_oldtc = g_grouped_on && !g_grouped_h_on && dev_sm >= 70 && dev_sm < 80;
    if (np != -1 && !(g_grouped_h_on || peer_oldtc)) return false;
    if (dev_sm < 70) return false;
    auto& g_gsh = scratch[dev][sc.scratch_id & 1];
    bool& g_grouped_h_attr = attrs[dev];
    if (!g_grouped_h_attr) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, k_expert_w1_h<MTH, BROWS_T, NW, MINB, false>) != cudaSuccess || attr.ptxVersion < 70) return false;
        if (cudaFuncGetAttributes(&attr, k_expert_w1_h<MTH, BROWS_T, NW, MINB, true>) != cudaSuccess || attr.ptxVersion < 70) return false;
    }
    const int need2 = 512 + (np + MTH - 1) / MTH;
    if (np > g_gsh.cap || need2 > g_gsh.cap2) {
        if (g_gsh.order) { cudaFree(g_gsh.order); cudaFree(g_gsh.wl); cudaFree(g_gsh.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + MTH - 1) / MTH;
        if (cudaMalloc(&g_gsh.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&g_gsh.wl, (size_t)cap2 * 24) != cudaSuccess ||
            cudaMalloc(&g_gsh.ng, 8) != cudaSuccess) {
            (void)cudaGetLastError();
            g_gsh = GroupedScratchH{};
            return false;
        }
        g_gsh.cap = cap;
        g_gsh.cap2 = cap2;
    }
    if (!g_grouped_h_attr) {
        cudaFuncSetAttribute(k_expert_w1_h<MTH, BROWS_T, NW, MINB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w1_h<MTH, BROWS_T, NW, MINB, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h<MTH, BROWS_T, NW, MINB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h<MTH, BROWS_T, NW, MINB, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM_TOTAL);
        int sm = 0, occ = 0;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_expert_w1_h<MTH, BROWS_T, NW, MINB, false>, NW * 32, C::SMEM_TOTAL);
        if (occ < 1) occ = 1;
        nblocks[dev] = std::max(1, sm * occ);
        g_grouped_h_attr = true;
        if (peer_oldtc || std::getenv("NCX_OLDTC_PRINT")) {
            std::fprintf(stderr, "[ncx] grouped prefill experts active on GPU%d (FP16 wmma, sm_%d, MTH=%d, warps=%d, brows=%d, blocks=%d, occ=%d, smem=%d)\n",
                         dev, dev_sm, MTH, NW, BROWS_T, nblocks[dev], occ, (int)C::SMEM_TOTAL); (void)MINB;
        }
    }
    if (dual && !attrs_hi[dev]) {
        using H = oldtc::Cfg<192, 64>;
        cudaFuncSetAttribute(k_expert_w1_h<192, 64, 16, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)H::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w1_h<192, 64, 16, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)H::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h<192, 64, 16, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)H::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h<192, 64, 16, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)H::SMEM_TOTAL);
        int smh = 0, occh = 0;
        cudaDeviceGetAttribute(&smh, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occh, k_expert_w1_h<192, 64, 16, 1, false>, 512, H::SMEM_TOTAL);
        if (occh < 1) occh = 1;
        nblocks_hi[dev] = std::max(1, smh * occh);
        attrs_hi[dev] = true;
        if (peer_oldtc || std::getenv("NCX_OLDTC_PRINT"))
            std::fprintf(stderr, "[ncx] grouped prefill heavy experts active on GPU%d (MTH=192, warps=16, blocks=%d, occ=%d, smem=%d)\n",
                         dev, nblocks_hi[dev], occh, (int)H::SMEM_TOTAL);
    }
    if (np == -1) return true;
    const int* wl_e = g_gsh.wl;
    const int* wl_s = g_gsh.wl + g_gsh.cap2;
    const int* wl_c = g_gsh.wl + 2 * g_gsh.cap2;
    int* hi_e = g_gsh.wl + 3 * g_gsh.cap2;
    int* hi_s = g_gsh.wl + 4 * g_gsh.cap2;
    int* hi_c = g_gsh.wl + 5 * g_gsh.cap2;
    if (g_probe) g_probe("x_prep");
    if (dual && MTH == 96) {
        k_group_pairs_h_dual<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, g_gsh.order, g_gsh.wl, g_gsh.wl + g_gsh.cap2,
                                                 g_gsh.wl + 2 * g_gsh.cap2, hi_e, hi_s, hi_c, g_gsh.ng);
    } else {
        k_group_pairs_h<MTH><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, g_gsh.order, g_gsh.wl, g_gsh.wl + g_gsh.cap2,
                                                 g_gsh.wl + 2 * g_gsh.cap2, g_gsh.ng);
    }
    const int nblk = nblocks[dev];
    const bool hio = (sc.zhl != nullptr && sc.zhraw != nullptr && sc.hh != nullptr && sc.ah != nullptr);
    if (dual && MTH == 96) {
        using H = oldtc::Cfg<192, 64>;
        if (fastd) k_expert_w1_h<96, 64, 8, 2, true><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
        else k_expert_w1_h<96, 64, 8, 2, false><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
        if (fastd) k_expert_w1_h<192, 64, 16, 1, true><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
        else k_expert_w1_h<192, 64, 16, 1, false><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
    } else {
        if (fastd) k_expert_w1_h<MTH, BROWS_T, NW, MINB, true><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
        else k_expert_w1_h<MTH, BROWS_T, NW, MINB, false><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, sc.zhl, sc.zhraw, e8p, K10, sc.h, hio ? sc.hh : nullptr);
    }
    if (g_probe) g_probe("x_w1");
    float* abuf = sc.a ? sc.a : sc.h;
    if (hio) {
        for (int p0 = 0; p0 < np; p0 += 65535)
            k_expert_act_pair_h_half<<<(int)std::min(65535, np - p0), 256, 0, st>>>(tab, d_ids, d_pairs, sc.hh, clamp_scale, sc.ah, p0);
        if (dual && MTH == 96) {
            using H = oldtc::Cfg<192, 64>;
            if (fastd) k_expert_w2_h<96, 64, 8, 2, true><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, sc.ah, e8p, sc.y);
            else k_expert_w2_h<96, 64, 8, 2, false><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, sc.ah, e8p, sc.y);
            if (fastd) k_expert_w2_h<192, 64, 16, 1, true><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, abuf, sc.ah, e8p, sc.y);
            else k_expert_w2_h<192, 64, 16, 1, false><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, abuf, sc.ah, e8p, sc.y);
        } else {
            if (fastd) k_expert_w2_h<MTH, BROWS_T, NW, MINB, true><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, sc.ah, e8p, sc.y);
            else k_expert_w2_h<MTH, BROWS_T, NW, MINB, false><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, sc.ah, e8p, sc.y);
        }
    } else {
        for (int p0 = 0; p0 < np; p0 += 65535)
            k_expert_act_pair_h<<<(int)std::min(65535, np - p0), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, abuf, p0);
        if (dual && MTH == 96) {
            using H = oldtc::Cfg<192, 64>;
            if (fastd) k_expert_w2_h<96, 64, 8, 2, true><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, nullptr, e8p, sc.y);
            else k_expert_w2_h<96, 64, 8, 2, false><<<nblk, 256, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, nullptr, e8p, sc.y);
            if (fastd) k_expert_w2_h<192, 64, 16, 1, true><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, abuf, nullptr, e8p, sc.y);
            else k_expert_w2_h<192, 64, 16, 1, false><<<nblocks_hi[dev], 512, H::SMEM_TOTAL, st>>>(tab, g_gsh.order, hi_e, hi_s, hi_c, g_gsh.ng + 1, abuf, nullptr, e8p, sc.y);
        } else {
            if (fastd) k_expert_w2_h<MTH, BROWS_T, NW, MINB, true><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, nullptr, e8p, sc.y);
            else k_expert_w2_h<MTH, BROWS_T, NW, MINB, false><<<nblk, NW * 32, C::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, abuf, nullptr, e8p, sc.y);
        }
    }
    if (g_probe) g_probe("x_w2");
    return true;
}

static bool launch_expert_pairs_grouped_h(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                          ExpertScratch& sc, cudaStream_t st) {
    static const int mth = std::getenv("NCX_OLDTC_MTH") ? std::atoi(std::getenv("NCX_OLDTC_MTH")) : 64;
    static const int brows = std::getenv("NCX_OLDTC_BROWS") ? std::atoi(std::getenv("NCX_OLDTC_BROWS")) : 64;
    if (mth <= 32) return launch_expert_pairs_grouped_h_impl<32, 4>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    if (mth <= 64 && brows <= 32) return launch_expert_pairs_grouped_h_impl<64, 8, 32, 3>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    if (mth <= 64) return launch_expert_pairs_grouped_h_impl<64, 8>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    if (mth <= 96 && brows >= 128) return launch_expert_pairs_grouped_h_impl<96, 8, 128, 1>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    if (mth <= 96) return launch_expert_pairs_grouped_h_impl<96, 8>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    if (mth <= 128) return launch_expert_pairs_grouped_h_impl<128, 8, 32, 1>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
    return launch_expert_pairs_grouped_h_impl<192, 16, 64, 1>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st);
}
