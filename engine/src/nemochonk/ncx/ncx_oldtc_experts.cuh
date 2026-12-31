// ncx_oldtc_experts.cuh - grouped routed-expert prefill on FP16 tensor cores (wmma 16x16x16, FP32 accumulate) for Volta sm_70 and Turing sm_75
// (sp-pp-old lane). Included by ncx_kernels.cu after ncx_expert_grouped.inc; it only uses that file's sb_decode8 and k_expert_act, and has its own
// work-item builder. Sits beside the TF32 kernels of sm_80+ (which need cvt.tf32 / m16n8k8 tf32 and so cannot run here).
//
// Why: on sm_70/75 the prefill of a 1024-row chunk ran the per-pair dp4a kernels (ncx_sm86_experts.cuh): every (token, expert) pair re-reads and
// re-decodes the 6.3 M weights of its expert, ~20x redundant at 10 pairs per token over 512 experts. Here
//   k_group_pairs_h  counting-sorts the pairs by expert into work items of up to NCX_MTH (32) pairs of one expert;
//   k_expert_w1_h    block = 4 warps, 64 weight rows x 32 pairs, K tiles of 128: the tile of weights is decoded once (MXFP4 / E8P / S3K -> value * scale
//                    -> FP16) into shared memory, the 32 activation rows (latent z, FWHT128 when the expert is rotated) go to shared memory as FP16,
//                    each warp runs 2 (pairs) x 1 (16 weight rows) wmma tiles per k16 step;
//   k_expert_act     (existing) clamped relu^2 and the optional H-transform of the w1 output (FP32 buffer);
//   k_expert_w2_h    the same for w2 (768 rows, K = 4096, activation tile read from the FP32 buffer and rounded to FP16).
// FP16 operands (11 significant bits, the same as the TF32 path of sm_80+) with FP32 accumulation: not bit-identical to the dp4a kernels, checked by the
// prefill-path golden. The choice depends only on the token rows of the call (g_cur_T >= 32), like the TF32 path (plain vs drafted prefill identical).
// Selected by the arch table (grouped_f16: Turing, Volta); NCX_GROUPED_F16=0/1 overrides.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <mma.h>

#define NCX_MTH 32  // pairs per work item (two 16-row wmma tiles)

__global__ void k_group_pairs_h(const int* __restrict__ ids, const int* __restrict__ pl, int np, int* __restrict__ order, int* __restrict__ wl_e,
                                int* __restrict__ wl_s, int* __restrict__ wl_c, int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) atomicAdd(&cnt[ids[pl ? pl[i] : i]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + NCX_MTH - 1) / NCX_MTH;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * NCX_MTH < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * NCX_MTH;
            wl_c[g] = min(NCX_MTH, c - k * NCX_MTH);
        }
    }
}

namespace oldtc {
constexpr int LDT = 128 + 8;          // smem row stride (halves) of a K tile (16 B multiple, rows start 32 B apart in the fragments)
constexpr int BROWS = 64;             // weight rows per block
constexpr int SMEM_A = NCX_MTH * LDT * 2;
constexpr int SMEM_B = BROWS * LDT * 2;
constexpr int SMEM_TOTAL = SMEM_A + SMEM_B;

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

// Keep the kernel symbols for sm_61-only links, but compile WMMA only where it exists.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
using namespace nvcuda;
// one k16 step of the block tile: warp `wn` owns weight rows 16*wn .. +15 and both 16-pair tiles
__device__ __forceinline__ void mma_tile(const __half* sA, const __half* sB, int wn, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[2]) {
    #pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fb, sB + (size_t)(wn * 16) * LDT + ks, LDT);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sA + (size_t)(mt * 16) * LDT + ks, LDT);
            wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
        }
    }
}

// accumulators -> smem (reusing the B tile) -> out[p][row]; `ncols` = row length of out
__device__ __forceinline__ void write_out(float* sC, wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[2], int wn, int cnt, const int* __restrict__ order, int s0,
                                          float* __restrict__ out, int ncols, int rowbase) {
    const int lane = threadIdx.x & 31;
    float* mine = sC + wn * (2 * 256);
    wmma::store_matrix_sync(mine, acc[0], 16, wmma::mem_row_major);
    wmma::store_matrix_sync(mine + 256, acc[1], 16, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int m = mt * 16 + (lane >> 1);  // pair row of this half-warp pair
        if (m < cnt) {
            const float4* src = reinterpret_cast<const float4*>(mine + mt * 256 + (lane >> 1) * 16 + (lane & 1) * 8);
            float4* dst = reinterpret_cast<float4*>(out + (size_t)order[s0 + m] * ncols + rowbase + wn * 16 + (lane & 1) * 8);
            dst[0] = src[0];
            dst[1] = src[1];
        }
    }
}
#endif
}  // namespace oldtc

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p); grid (4096 / 64, work items), 128 threads, dynamic smem oldtc::SMEM_TOTAL
__global__ void __launch_bounds__(128) k_expert_w1_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                     const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                     const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc;
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;  // expert not resident (pool mode): another launch computes this group
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int uu = tid & 15, rb = tid >> 4;  // unit within the half superblock, first of 8 rows (rb + 8 i)
    const int rowblk = blockIdx.x * BROWS;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    SbRaw rr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + 8 * i, 0, uu, rr[i]);
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c1, rr[i], e8p);
        __syncthreads();  // the previous tile's MMAs are done with sA / sB
        // weights of this tile -> sB
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w[8];
            sb_decode8(d.c1, rr[i], w);
            store8_h(sB + (size_t)(rb + 8 * i) * LDT + uu * 8, w);
        }
        // activations of this tile: warp w takes pairs w, w+4, ... (8 pairs each), lane owns 4 of the 128 latent values
        #pragma unroll
        for (int j = 0; j < NCX_MTH / 4; ++j) {
            const int q = warp + 4 * j;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + kt * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
            uint2 u;
            u.x = *reinterpret_cast<uint32_t*>(&h0);
            u.y = *reinterpret_cast<uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        // next tile's raw words are requested before the MMAs
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb_load1(d.c1, d.base, ROWS, COLS, rowblk + rb + 8 * i, sbi, uo, rr[i]);
        }
        __syncthreads();
        mma_tile(sA, sB, warp, acc);
    }
    __syncthreads();
    write_out(reinterpret_cast<float*>(sB), acc, warp, cnt, order, s0, h, ROWS, rowblk);
#endif
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act (FP32); grid (768 / 64, work items), 128 threads
__global__ void __launch_bounds__(128) k_expert_w2_h(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                     const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                     const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc;
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    const uint8_t* base = d.base + d.w2off;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int uu = tid & 15, rb = tid >> 4;
    const int rowblk = blockIdx.x * BROWS;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    SbRaw rr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + 8 * i, 0, uu, rr[i]);
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 128; ++kt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sb_load2(d.c2, rr[i], e8p);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w[8];
            sb_decode8(d.c2, rr[i], w);
            store8_h(sB + (size_t)(rb + 8 * i) * LDT + uu * 8, w);
        }
        // activations: warp w takes pairs w, w+4, ...; lane reads 4 consecutive floats of the 128-wide tile
        #pragma unroll
        for (int j = 0; j < NCX_MTH / 4; ++j) {
            const int q = warp + 4 * j;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 128 + lane * 4);
            __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<uint32_t*>(&h0);
            u.y = *reinterpret_cast<uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sA + (size_t)q * LDT + lane * 4) = u;
        }
        if (kt + 1 < COLS / 128) {
            const int sbi = (kt + 1) >> 1, uo = ((kt + 1) & 1) * 16 + uu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb_load1(d.c2, base, ROWS, COLS, rowblk + rb + 8 * i, sbi, uo, rr[i]);
        }
        __syncthreads();
        mma_tile(sA, sB, warp, acc);
    }
    __syncthreads();
    write_out(reinterpret_cast<float*>(sB), acc, warp, cnt, order, s0, y, ROWS, rowblk);
#endif
}

// ---- sm_70: 128 weight rows x 64 pairs per block, K tiles of 64, persistent over the work items of the experts this table holds ----
// The w1 epilogue applies the clamped relu^2 (+ FWHT128 when the w2 matrix is rotated) and writes the FP16 activation that w2 reads,
// so k_expert_act and the FP32 h / a round trip disappear. Same FP16 operands, same k16 order and FP32 accumulation as the kernels above:
// bit-identical outputs.
#define NCX_MTH2 64

__global__ void k_group_pairs_h2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np, int* __restrict__ order, int* __restrict__ wl_e,
                                 int* __restrict__ wl_s, int* __restrict__ wl_c, int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    __shared__ unsigned char on[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) {
        cnt[e] = 0;
        fill[e] = 0;
        on[e] = tab[e].base != nullptr;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[i];
        if (on[e]) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + NCX_MTH2 - 1) / NCX_MTH2;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[i];
        if (on[e]) order[start[e] + atomicAdd(&fill[e], 1)] = i;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * NCX_MTH2 < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * NCX_MTH2;
            wl_c[g] = min(NCX_MTH2, c - k * NCX_MTH2);
        }
    }
}

// latent rows -> FP16, plain and FWHT128-rotated (one warp per 128 values)
__global__ void k_z_to_h2(const __nv_bfloat16* __restrict__ zb, int ntok, __half* __restrict__ zp, __half* __restrict__ zf) {
    const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (w >= ntok * 6) return;
    const size_t off = (size_t)(w / 6) * 768 + (size_t)(w % 6) * 128 + (size_t)lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zb[off + i]);
    __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<__half2*>(zp + off) = h0;
    *reinterpret_cast<__half2*>(zp + off + 2) = h1;
    warp_fwht128(v, lane);
    h0 = __floats2half2_rn(v[0], v[1]);
    h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<__half2*>(zf + off) = h0;
    *reinterpret_cast<__half2*>(zf + off + 2) = h1;
}

namespace oldtc2 {
// E2M1 byte -> two FP16 bit patterns holding value * 2^-14 (low nibble in the low half); exact for every nibble
__device__ __forceinline__ uint32_t mx_pair_h(uint32_t b) {
    return ((b << 12) & 0x8000u) | ((b << 9) & 0x0E00u) | ((b << 24) & 0x80000000u) | ((b << 21) & 0x0E000000u);
}
// 8 MXFP4 values times their power-of-two scale, rounded once to FP16 (the rounding of float decode + __floats2half2_rn); false when the scale is outside FP16
__device__ __forceinline__ bool store_mx_h(__half* dst, uint32_t a, float eff) {
    const float effh = eff * 16384.0f;
    if (!(effh <= 32768.0f && (effh == 0.0f || effh >= 5.9604644775390625e-08f))) return false;
    const __half2 e2 = __float2half2_rn(effh);
    uint32_t p[4] = {mx_pair_h(a & 0xFFu), mx_pair_h((a >> 8) & 0xFFu), mx_pair_h((a >> 16) & 0xFFu), mx_pair_h(a >> 24)};
    uint4 u;
    uint32_t* uo = reinterpret_cast<uint32_t*>(&u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&p[j]), e2);
        uo[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
    *reinterpret_cast<uint4*>(dst) = u;
    return true;
}
constexpr int KT = 64;
constexpr int LDT = KT + 8;
constexpr int BROWS = 128;
constexpr int MP = NCX_MTH2;
constexpr int LDC = BROWS + 4;
constexpr int SMEM_A = MP * LDT * 2;
constexpr int SMEM_B = BROWS * LDT * 2;
constexpr int SMEM_C = 32 * LDC * 4;
constexpr int SMEM_TOTAL = (SMEM_A + SMEM_B) > SMEM_C ? (SMEM_A + SMEM_B) : SMEM_C;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
using namespace nvcuda;
using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// one block computes out[pair][rowblk .. rowblk+127] = W[rows] . x[pair] for the <= 64 pairs of a work item; returns the accumulators
template <int ROWS, int COLS, typename LoadA>
__device__ __forceinline__ void item_mma(int code, const uint8_t* base, const uint8_t* __restrict__ e8p, int rowblk, int cnt, __half* sA, __half* sB,
                                         LoadA load_a, Acc (&acc)[4]) {
    const int tid = threadIdx.x, warp = tid >> 5;
    const int u = tid & 7, rb = tid >> 3;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.f);
    SbRaw rr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sb_load1(code, base, ROWS, COLS, rowblk + rb + 32 * i, 0, u, rr[i]);
    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sb_load2(code, rr[i], e8p);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half* dst = sB + (size_t)(rb + 32 * i) * LDT + u * 8;
            if (code == DC_MX && store_mx_h(dst, rr[i].a, rr[i].eff)) continue;
            float w[8];
            sb_decode8(code, rr[i], w);
            oldtc::store8_h(dst, w);
        }
        load_a(kt);
        if (kt + 1 < COLS / KT) {
            const int sbi = (kt + 1) >> 2, uo = ((kt + 1) & 3) * 8 + u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) sb_load1(code, base, ROWS, COLS, rowblk + rb + 32 * i, sbi, uo, rr[i]);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < KT; ks += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, sB + (size_t)(warp * 16) * LDT + ks, LDT);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 < cnt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, sA + (size_t)(mt * 16) * LDT + ks, LDT);
                    wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
                }
            }
        }
    }
    __syncthreads();
}

// 64 pairs x KT halves of activations -> sA (rows >= cnt zeroed); src(q) = first half of pair q's row at column 0
__device__ __forceinline__ void load_a_tile(__half* sA, const __half* const* rows, int cnt, int k0) {
    for (int j = threadIdx.x; j < MP * (KT / 8); j += blockDim.x) {
        const int q = j / (KT / 8), c = j % (KT / 8);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q < cnt) v = *reinterpret_cast<const uint4*>(rows[q] + k0 + c * 8);
        *reinterpret_cast<uint4*>(sA + (size_t)q * LDT + c * 8) = v;
    }
}
#endif
}  // namespace oldtc2

__global__ void __launch_bounds__(256, 3) k_expert_w1_h2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const __half* __restrict__ zp, const __half* __restrict__ zf, const uint8_t* __restrict__ e8p,
                                                         int K10, float clamp_scale, __half* __restrict__ a16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc2;
    constexpr int ROWS = 4096, COLS = 768;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    float* sC = reinterpret_cast<float*>(smem_raw);
    __shared__ const __half* rows[MP];
    __shared__ int pid[MP];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rowblk = blockIdx.x * BROWS;
    const int n_items = *ng;
    for (int it = blockIdx.y; it < n_items; it += gridDim.y) {
        const ExpDesc d = tab[wl_e[it]];
        if (d.base == nullptr) continue;
        const int cnt = wl_c[it], s0 = wl_s[it];
        const __half* zsrc = (d.flags & 1) ? zf : zp;
        if (threadIdx.x < MP) {
            const int p = threadIdx.x < cnt ? order[s0 + threadIdx.x] : 0;
            pid[threadIdx.x] = p;
            rows[threadIdx.x] = zsrc + (size_t)(p / K10) * COLS;
        }
        Acc acc[4];
        item_mma<ROWS, COLS>(d.c1, d.base, e8p, rowblk, cnt, sA, sB, [&](int kt) { load_a_tile(sA, rows, cnt, kt * KT); }, acc);
        const bool fw = (d.flags & 2) != 0;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            if (hh * 32 < cnt) {
                #pragma unroll
                for (int m2 = 0; m2 < 2; ++m2) {
                    if ((hh * 2 + m2) * 16 < cnt) wmma::store_matrix_sync(sC + (size_t)(m2 * 16) * LDC + warp * 16, acc[hh * 2 + m2], LDC, wmma::mem_row_major);
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ql = warp + 8 * j, q = hh * 32 + ql;
                    if (q < cnt) {
                        const float4 hv = *reinterpret_cast<const float4*>(sC + (size_t)ql * LDC + lane * 4);
                        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
                        if (fw) warp_fwht128(v, lane);
                        const __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
                        uint2 o;
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(a16 + (size_t)pid[q] * ROWS + rowblk + lane * 4) = o;
                    }
                }
                __syncthreads();
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 3) k_expert_w2_h2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                         const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                         const __half* __restrict__ a16, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    using namespace oldtc2;
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = reinterpret_cast<__half*>(smem_raw + SMEM_A);
    float* sC = reinterpret_cast<float*>(smem_raw);
    __shared__ const __half* rows[MP];
    __shared__ int pid[MP];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rowblk = blockIdx.x * BROWS;
    const int n_items = *ng;
    for (int it = blockIdx.y; it < n_items; it += gridDim.y) {
        const ExpDesc d = tab[wl_e[it]];
        if (d.base == nullptr) continue;
        const int cnt = wl_c[it], s0 = wl_s[it];
        if (threadIdx.x < MP) {
            const int p = threadIdx.x < cnt ? order[s0 + threadIdx.x] : 0;
            pid[threadIdx.x] = p;
            rows[threadIdx.x] = a16 + (size_t)p * COLS;
        }
        Acc acc[4];
        item_mma<ROWS, COLS>(d.c2, d.base + d.w2off, e8p, rowblk, cnt, sA, sB, [&](int kt) { load_a_tile(sA, rows, cnt, kt * KT); }, acc);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            if (hh * 32 < cnt) {
                #pragma unroll
                for (int m2 = 0; m2 < 2; ++m2) {
                    if ((hh * 2 + m2) * 16 < cnt) wmma::store_matrix_sync(sC + (size_t)(m2 * 16) * LDC + warp * 16, acc[hh * 2 + m2], LDC, wmma::mem_row_major);
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ql = warp + 8 * j, q = hh * 32 + ql;
                    if (q < cnt) {
                        *reinterpret_cast<float4*>(y + (size_t)pid[q] * ROWS + rowblk + lane * 4) =
                            *reinterpret_cast<const float4*>(sC + (size_t)ql * LDC + lane * 4);
                    }
                }
                __syncthreads();
            }
        }
    }
#endif
}

struct GroupedScratchH {
    int* order = nullptr;
    int* wl = nullptr;  // wl_e | wl_s | wl_c, each cap2 ints
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};
static int g_grouped_h_on = 0;  // arch table grouped_f16 / NCX_GROUPED_F16

// true when the FP16 grouped path ran (same preconditions as launch_expert_pairs_grouped)
static bool launch_expert_pairs_grouped_h(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                          ExpertScratch& sc, cudaStream_t st) {
    if (g_cur_T < NCX_GROUPED_MIN_T || np < 1 || np > (1 << 20) || g_expert_mode != 0 || sc.a == nullptr) return false;
    static GroupedScratchH scratch[16];
    static bool attrs[16] = {};
    const int dev = grouped_device();
    const int dev_sm = grouped_device_sm(dev);
    const bool peer_oldtc = g_grouped_on && !g_grouped_h_on && dev_sm >= 70 && dev_sm < 80;
    if (!(g_grouped_h_on || peer_oldtc)) return false;
    if (dev_sm < 70) return false;
    auto& g_gsh = scratch[dev];
    bool& g_grouped_h_attr = attrs[dev];
    if (!g_grouped_h_attr) {
        // NCX_GROUPED_F16 can override the arch table. Reject the no-op kernels even if Pascal PTX was JIT-compiled on a newer GPU.
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, k_expert_w1_h) != cudaSuccess || attr.ptxVersion < 70) return false;
    }
    const int need2 = 512 + (np + NCX_MTH - 1) / NCX_MTH;
    if (np > g_gsh.cap || need2 > g_gsh.cap2) {
        if (g_gsh.order) { cudaFree(g_gsh.order); cudaFree(g_gsh.wl); cudaFree(g_gsh.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + NCX_MTH - 1) / NCX_MTH;
        if (cudaMalloc(&g_gsh.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&g_gsh.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&g_gsh.ng, 4) != cudaSuccess) {
            (void)cudaGetLastError();
            g_gsh = GroupedScratchH{};
            return false;
        }
        g_gsh.cap = cap;
        g_gsh.cap2 = cap2;
    }
    if (!g_grouped_h_attr) {
        cudaFuncSetAttribute(k_expert_w1_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)oldtc::SMEM_TOTAL);
        cudaFuncSetAttribute(k_expert_w2_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)oldtc::SMEM_TOTAL);
        g_grouped_h_attr = true;
    }
    if (peer_oldtc) {
        static bool said_peer[16] = {};
        if (!said_peer[dev]) {
            said_peer[dev] = true;
            std::fprintf(stderr, "[ncx] grouped prefill experts active on GPU%d (FP16 wmma, sm_%d)\n", dev, dev_sm);
        }
    }
    const int* wl_e = g_gsh.wl;
    const int* wl_s = g_gsh.wl + g_gsh.cap2;
    const int* wl_c = g_gsh.wl + 2 * g_gsh.cap2;
    static const bool v2_env = !std::getenv("NCX_OLDTC2") || std::atoi(std::getenv("NCX_OLDTC2")) != 0;
    if (v2_env && dev_sm == 70 && d_pairs == nullptr && sc.h != nullptr && np % K10 == 0) {
        static int sms[16] = {};
        if (!sms[dev]) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            if (sms[dev] < 1) sms[dev] = 80;
        }
        const int ntok = np / K10;
        __half* a16 = reinterpret_cast<__half*>(sc.h);
        __half* zp16 = a16 + (size_t)np * 4096;
        __half* zf16 = zp16 + (size_t)ntok * 768;
        const int need = 512 + (np + NCX_MTH2 - 1) / NCX_MTH2;
        const int target = 6 * 3 * sms[dev];
        const int gy1 = std::max(1, std::min(need, target / (4096 / oldtc2::BROWS)));
        const int gy2 = std::max(1, std::min(need, target / (768 / oldtc2::BROWS)));
        if (g_probe) g_probe("x_prep");
        k_z_to_h2<<<(unsigned)((ntok * 6 * 32 + 255) / 256), 256, 0, st>>>(sc.z, ntok, zp16, zf16);
        k_group_pairs_h2<<<1, 1024, 0, st>>>(tab, d_ids, np, g_gsh.order, g_gsh.wl, g_gsh.wl + g_gsh.cap2, g_gsh.wl + 2 * g_gsh.cap2, g_gsh.ng);
        k_expert_w1_h2<<<dim3(4096 / oldtc2::BROWS, gy1), 256, oldtc2::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, zp16, zf16, e8p, K10,
                                                                                         clamp_scale, a16);
        if (g_probe) g_probe("x_w1");
        k_expert_w2_h2<<<dim3(768 / oldtc2::BROWS, gy2), 256, oldtc2::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, a16, e8p, sc.y);
        if (g_probe) g_probe("x_w2");
        return true;
    }
    if (g_probe) g_probe("x_prep");
    k_group_pairs_h<<<1, 1024, 0, st>>>(d_ids, d_pairs, np, g_gsh.order, g_gsh.wl, g_gsh.wl + g_gsh.cap2, g_gsh.wl + 2 * g_gsh.cap2, g_gsh.ng);
    k_expert_w1_h<<<dim3(4096 / oldtc::BROWS, need2), 128, oldtc::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.z, e8p, K10, sc.h);
    if (g_probe) g_probe("x_w1");
    for (int p0 = 0; p0 < np; p0 += 65535) {
        const int chunk = std::min(65535, np - p0);
        k_expert_act<<<dim3(4096 / 128, chunk), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a, 0, p0);
    }
    k_expert_w2_h<<<dim3(768 / oldtc::BROWS, need2), 128, oldtc::SMEM_TOTAL, st>>>(tab, g_gsh.order, wl_e, wl_s, wl_c, g_gsh.ng, sc.a, e8p, sc.y);
    if (g_probe) g_probe("x_w2");
    return true;
}
