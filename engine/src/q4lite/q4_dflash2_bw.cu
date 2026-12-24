// src/q4lite/q4_dflash2_bw.cu - Native Blackwell sm_120 DFlash2 drafter for strata-q4-lite.
//
// Clean-room Strata-MIT implementation reusing Strata's sm_120 DFlash2 kernels (strata/kernels/dflash2.hpp)
// and Ultra.strata's resident embed_tokens + q4_vhead_bw bit-plane S8_K head (0 MiB extra draft head VRAM!).
#include "q4_dflash2_bw.hpp"
#include "q4_bw.hpp"
#include "q4_r9700_draft.hpp"
#include "q4_spec_sample_gpu.cuh"
#include "q4_tree_optin.hpp"
#include "ling32_kernels.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/kernels/dflash2.hpp"

#if !defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace strata::q4lite {
namespace {
// R9700 gfx1201 helpers for native Wave32 FP16 WMMA & Q4_G64 batched draft head
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_Q4_DF2_WMMA12 1
typedef _Float16 df2_g12_h8 __attribute__((ext_vector_type(8)));
typedef float    df2_g12_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_g12_f8 df2_g12_wmma(df2_g12_h8 a, df2_g12_h8 b, df2_g12_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ df2_g12_h8 df2_g12_ld8(const _Float16* p) {
    return *reinterpret_cast<const df2_g12_h8*>(p);
}
#endif

__device__ __forceinline__ float df2_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ int df2_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

// GPU-quantize indexed rows of S8_K target lm_head -> Q4_G64 [rows, K/8] + sc [rows, K/64] (< 1 ms for 49K rows)
__global__ void __launch_bounds__(128) k_df2_s8f_to_q4g64_idx(
    const uint8_t* __restrict__ W, const int32_t* __restrict__ id_map,
    int rows, int K, uint32_t* __restrict__ q4_out, float* __restrict__ sc_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 4 + warp;
    const int nsb = K >> 8;
    const size_t total_sb = static_cast<size_t>(rows) * nsb;
    if (sb_idx >= total_sb) return;
    const size_t out_row = sb_idx / nsb;
    const int sb = static_cast<int>(sb_idx % nsb);
    const size_t src_row = id_map ? static_cast<size_t>(id_map[out_row]) : out_row;
    const uint8_t* sbp = W + (src_row * nsb + sb) * 262;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    const float eff = Dh * df2_div255(sbp[2 + g]);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    uint32_t w0, w1;
    if (a & 2) {
        const uint32_t t0 = wp[0], t1 = wp[1], t2 = wp[2];
        w0 = __funnelshift_r(t0, t1, 16);
        w1 = __funnelshift_r(t1, t2, 16);
    } else {
        w0 = wp[0];
        w1 = wp[1];
    }
    int v[8], am = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = static_cast<int>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
        v[j + 4] = static_cast<int>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu));
        am = max(am, max(abs(v[j]), abs(v[j + 4])));
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0 ? 7.0f / static_cast<float>(am) : 0.0f;
    uint32_t pack = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qa = max(-7, min(7, __float2int_rn(static_cast<float>(v[j]) * inv)));
        const int qb = max(-7, min(7, __float2int_rn(static_cast<float>(v[j + 4]) * inv)));
        pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
    }
    q4_out[out_row * (K >> 3) + sb * 32 + lane] = pack;
    if ((lane & 7) == 0) sc_out[out_row * (K >> 6) + sb * 4 + g] = eff * (static_cast<float>(am) / 7.0f);
}

// Batched N<=8 Wave32 Q4_G64 x Q8_1 v_dot4 GEMM: reads 51 MiB shortlist weights ONCE for all 7 DFlash2 draft rows!
// Grid: ((rows + 3) / 4), Block: 128 (4 warps = 4 output rows per block, WPR = 1).
__global__ void __launch_bounds__(128) k_df2_shortlist_q4_q8(
    const uint32_t* __restrict__ q4, const float* __restrict__ sc,
    int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g = lane >> 3, sub = lane & 7;
    const uint32_t* qr = q4 + static_cast<size_t>(row) * (K >> 3);
    const float* er = sc + static_cast<size_t>(row) * ngr;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint32_t w = qr[sb * 32 + lane];
        const int wlo = static_cast<int>(w & 0x0F0F0F0Fu);
        const int whi = static_cast<int>((w >> 4) & 0x0F0F0F0Fu);
        const float eff = er[sb * 4 + g];
        const int blk = sb * 4 + g;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= N) break;
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + blk];
            const int xlo = *reinterpret_cast<const int*>(xb.qs + sub * 8);
            const int xhi = *reinterpret_cast<const int*>(xb.qs + sub * 8 + 4);
            int d = df2_dp4a(wlo, xlo, 0);
            d = df2_dp4a(whi, xhi, d);
            acc[t] = fmaf(eff, fmaf(xb.d, static_cast<float>(d), -xb.s), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= N) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}
}  // namespace
}  // namespace strata::q4lite
namespace strata::q4lite {
namespace {

namespace K = strata::kernels;
namespace L = strata::ling32::gpu;

constexpr int kHd = 128;

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t df2_f2bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Causal-aware BF16 m16n8k16 Tensor Core GQA attention for Qwen4-35B-A3B DFlash2 (NH=16, NKV=2, GQA=8, HD=128).
// Grid: (n_kv=2, n_chunks=17, gqa_groups=2), Block: 128 (4 warps).
// Each CTA handles 32 query rows = 8 block tokens x 4 query heads (q_sub = blockIdx.z * 4 + (qi & 3)).
__global__ void __launch_bounds__(128)
k_q4_df2_attn_part_gqa(const float* __restrict__ q,
                       const float* __restrict__ kring,
                       const float* __restrict__ vring,
                       const float* __restrict__ kblk,
                       const float* __restrict__ vblk,
                       const int32_t* __restrict__ anchor_pos,
                       int ring_slots, int window, int n_head, int n_kv, bool causal,
                       float* __restrict__ part,
                       const int64_t* __restrict__ tag,
                       const int32_t* __restrict__ epoch_ptr) {
    const int kvh   = blockIdx.x;
    const int chunk = blockIdx.y;
    const int qgrp  = blockIdx.z;
    const int tid   = threadIdx.x;
    const int gqa   = n_head / n_kv;
    const int s     = *anchor_pos;
    const int lo    = (s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nctx  = s - lo;
    const int nkeys = nctx + 8;
    const int k_begin = chunk * K::kDf2Chunk;
    const int64_t ep = tag ? ((int64_t) (*epoch_ptr) << 32) : 0;
    float* const pbase = part + ((((size_t) chunk * n_kv + kvh) * (gqa / 4) + qgrp) * 32) * 130;

    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int AS16 = 136;
    constexpr int VS16 = 40;
    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[kHd * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;
    const float scale = rsqrtf((float) kHd);

    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int qi = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = qi >> 2, h = kvh * gqa + qgrp * 4 + (qi & 3);
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_head + h) * kHd + d4 * 4);
        const uint32_t p0 = df2_f2bf16x2(v.x * scale, v.y * scale);
        const uint32_t p1 = df2_f2bf16x2(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[qi * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + K::kDf2Chunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * n_kv + kvh) * kHd + d4 * 4);
            reg[u] = v;
        }
    };
    auto put_k = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const uint32_t p0 = df2_f2bf16x2(reg[u].x, reg[u].y);
            const uint32_t p1 = df2_f2bf16x2(reg[u].z, reg[u].w);
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = make_uint2(p0, p1);
        }
    };
    auto put_vt = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const int d0 = d4 * 4;
            const __nv_bfloat16 b0 = __float2bfloat16_rn(reg[u].x);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(reg[u].y);
            const __nv_bfloat16 b2 = __float2bfloat16_rn(reg[u].z);
            const __nv_bfloat16 b3 = __float2bfloat16_rn(reg[u].w);
            uint16_t u0, u1, u2, u3;
            memcpy(&u0, &b0, 2); memcpy(&u1, &b1, 2); memcpy(&u2, &b2, 2); memcpy(&u3, &b3, 2);
            kv_s.VT[(d0 + 0) * VS16 + t] = u0;
            kv_s.VT[(d0 + 1) * VS16 + t] = u1;
            kv_s.VT[(d0 + 2) * VS16 + t] = u2;
            kv_s.VT[(d0 + 3) * VS16 + t] = u3;
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (!tag || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok && causal) ok = (k - nctx) <= row;
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f, pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = df2_f2bf16x2(pf[0], pf[1]);
            pdst[1] = df2_f2bf16x2(pf[2], pf[3]);
            pdst[2] = df2_f2bf16x2(pf[4], pf[5]);
            pdst[3] = df2_f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g], cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16, d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#elif defined(STRATA_Q4_DF2_WMMA12)
    // Native RDNA4 gfx1201 Wave32 FP16 WMMA GQA attention (4 waves = 128 threads, 32 queries x 32 keys/iter)
    constexpr int AS_H = 136;
    constexpr int VS_H = 40;
    constexpr int PS_H = 40;
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[kHd * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wq = wave >> 1, wk = wave & 1;
    const int q_tile = wq * 16;
    const int k_tile = wk * 16;
    const int d_base = wk * 64;
    const float scale = rsqrtf(static_cast<float>(kHd));

    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int qi = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = qi >> 2, h = kvh * gqa + qgrp * 4 + (qi & 3);
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_head + h) * kHd + d4 * 4);
        _Float16 h4[4] = {(_Float16)(v.x * scale), (_Float16)(v.y * scale), (_Float16)(v.z * scale), (_Float16)(v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[qi * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    df2_g12_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + K::kDf2Chunk, nkeys);
    auto fetch_f4 = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const int k = k0 + t;
            if (k < nctx) {
                reg[u] = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4);
            } else if (k < nkeys) {
                reg[u] = *reinterpret_cast<const float4*>(blk + ((size_t)(k - nctx) * n_kv + kvh) * kHd + d4 * 4);
            } else {
                reg[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };

    float4 kreg[8], vreg[8];
    fetch_f4(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            _Float16 h4[4] = {(_Float16)kreg[u].x, (_Float16)kreg[u].y, (_Float16)kreg[u].z, (_Float16)kreg[u].w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (!tag || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t)(lo + k)) ? 1 : 0);
        }
        fetch_f4(k0, vreg, vring, vblk);
        __syncthreads();

        // S = Q[16x128] * K^T[128x16] via gfx12 WMMA (A row=l16, B col=l16, C col=l16 & rows=8*hi+0..7)
        df2_g12_f8 sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const df2_g12_h8 a = df2_g12_ld8(&Qs[(q_tile + l16) * AS_H + d + 8 * hi]);
            const df2_g12_h8 b = df2_g12_ld8(&KV.Ks[(k_tile + l16) * AS_H + d + 8 * hi]);
            sc = df2_g12_wmma(a, b, sc);
        }
        const int kt = k_tile + l16;
        const int k_abs = k0 + kt;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            const int row = qi >> 2;
            bool ok = (k_abs < nkeys);
            if (ok && k_abs < nctx) ok = (lo + k_abs) > (s + row - window) && kvalid[kt];
            else if (ok && causal) ok = (k_abs - nctx) <= row;
            Sc[qi * 33 + kt] = ok ? sc[v] : -INFINITY;
        }
        __syncthreads();

        // Online softmax over 32 keys for 32 queries (4 threads/query, 8 keys/thread)
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16)p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage V^T[d][t] into KV.Vt and prefetch next K tile
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d0 = (idx & 31) * 4;
            KV.Vt[(d0 + 0) * VS_H + t] = (_Float16)vreg[u].x;
            KV.Vt[(d0 + 1) * VS_H + t] = (_Float16)vreg[u].y;
            KV.Vt[(d0 + 2) * VS_H + t] = (_Float16)vreg[u].z;
            KV.Vt[(d0 + 3) * VS_H + t] = (_Float16)vreg[u].w;
        }
        if (k0 + 32 < k_end) fetch_f4(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        // Rescale O[4] for rows (q_tile + 8*hi + 0..7)
        float cr[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) cr[v] = corr_s[q_tile + 8 * hi + v];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) O[dt][v] *= cr[v];
        }

        // O += P[16x32] * V[32x64] via 2x4 gfx12 WMMA tiles
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const df2_g12_h8 pa = df2_g12_ld8(&Ps[(q_tile + l16) * PS_H + t + 8 * hi]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const df2_g12_h8 vb = df2_g12_ld8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + t + 8 * hi]);
                O[dt] = df2_g12_wmma(pa, vb, O[dt]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d_col = d_base + dt * 16 + l16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            pbase[(size_t)(q_tile + 8 * hi + v) * 130 + 2 + d_col] = O[dt][v];
        }
    }
#else
    // Pre-sm_80 clean FP32 fallback (1 thread per (qi, d_slice))
    __shared__ float s_dot[32][4];
    const float scale = rsqrtf((float) kHd);
    const int k_end = min(k_begin + K::kDf2Chunk, nkeys);
    for (int qi = 0; qi < 32; ++qi) {
        const int row = qi >> 2, h = kvh * gqa + qgrp * 4 + (qi & 3);
        const float qv = q[((size_t) row * n_head + h) * kHd + tid] * scale;
        float m = -INFINITY, l = 0.0f, o = 0.0f;
        for (int k = k_begin; k < k_end; ++k) {
            bool ok = true;
            if (k < nctx) ok = (lo + k) > (s + row - window) && (!tag || tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)));
            else if (causal) ok = (k - nctx) <= row;
            if (!ok) continue;
            const float kv = (k < nctx) ? kring[((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + tid]
                                        : kblk[((size_t) (k - nctx) * n_kv + kvh) * kHd + tid];
            const float vv = (k < nctx) ? vring[((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + tid]
                                        : vblk[((size_t) (k - nctx) * n_kv + kvh) * kHd + tid];
            float prod = qv * kv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
            if ((tid & 31) == 0) s_dot[qi][tid >> 5] = prod;
            __syncthreads();
            const float sc = s_dot[qi][0] + s_dot[qi][1] + s_dot[qi][2] + s_dot[qi][3];
            const float mn = fmaxf(m, sc);
            const float corr = (m == -INFINITY) ? 0.0f : __expf(m - mn);
            const float p = __expf(sc - mn);
            o = o * corr + p * vv;
            l = l * corr + p;
            m = mn;
            __syncthreads();
        }
        if (tid == 0) { pbase[qi * 130] = m; pbase[qi * 130 + 1] = l; }
        pbase[qi * 130 + 2 + tid] = o;
    }
#endif
}

// Merge partial chunks [0..n_chunks) and write planar Q8 activations (xq [8, n_head*128], xd [8, n_head*4]).
// Grid: (8, n_head), Block: 128 (4 warps = 4 blocks of 32 dims).
__global__ void __launch_bounds__(128)
k_q4_df2_attn_merge_quant(const float* __restrict__ part,
                          int n_chunks, int n_head, int n_kv,
                          int8_t* __restrict__ xq,
                          float* __restrict__ xd) {
    const int row = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int rem = h - kvh * gqa;
    const int qgrp = rem >> 2;
    const int qi   = (row << 2) | (rem & 3);
    const size_t chunk_stride = (size_t) n_kv * (gqa / 4) * 32 * 130;
    const size_t off_in_chunk = (((size_t) kvh * (gqa / 4) + qgrp) * 32 + qi) * 130;

    float m = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) {
        m = fmaxf(m, part[(size_t) c * chunk_stride + off_in_chunk]);
    }
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* p = part + (size_t) c * chunk_stride + off_in_chunk;
        const float mc = p[0];
        if (mc == -INFINITY) continue;
        const float w = __expf(mc - m);
        l += p[1] * w;
        acc += p[2 + d] * w;
    }
    const float val = (l > 0.0f) ? (acc / l) : 0.0f;

    // Planar Q8 quantization per 32-element block (matches df2_quant_rows)
    const int blk = h * 4 + (d >> 5);
    const int lane = d & 31;
    const int Kdim = n_head * kHd;
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qv = max(-127, min(127, __float2int_rn(val * inv)));
    xq[(size_t) row * Kdim + blk * 32 + lane] = static_cast<int8_t>(qv);
    if (lane == 0) xd[(size_t) row * (Kdim >> 5) + blk] = sc;
}

// O(1) epoch bump on device (invalidates all stale ring tags without zeroing the ring).
__global__ void k_q4_df2_bump_epoch(int32_t* __restrict__ epoch) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        (*epoch) += 1;
    }
}

// Guarded KV ring write for variable *keep_dev inside a fixed-grid CUDA Graph.
// Identical arithmetic to strata::kernels::df2_kv_ring, skipping rows r >= *keep_dev.
// Grid: (max_keep, nkv), Block: 128.
__global__ void __launch_bounds__(128)
k_q4_df2_kv_ring_keep(const float* __restrict__ kin,
                      const float* __restrict__ vin,
                      const float* __restrict__ gk,
                      const int32_t* __restrict__ pos,
                      const float* __restrict__ table,
                      float* __restrict__ kring,
                      float* __restrict__ vring,
                      int slots, int heads, float eps,
                      int64_t* __restrict__ tag,
                      const int32_t* __restrict__ epoch_ptr,
                      const int32_t* __restrict__ keep_dev) {
    const int r = blockIdx.x;
    if (keep_dev && r >= *keep_dev) return;
    const int p = pos[r];
    if (p < 0) return;
    const int h = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float red[4];
    __shared__ float y[kHd];

    const float x = kin[((size_t) r * heads + h) * kHd + d];
    float ss = x * x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float) kHd) + eps) * gk[d];
    y[d] = v;
    __syncthreads();

    const int i = d & 63;
    const float c  = table[(r * 2 + 0) * 64 + i];
    const float sn = table[(r * 2 + 1) * 64 + i];
    const int slot = p % slots;
    const size_t at = ((size_t) h * slots + slot) * kHd + d;
    kring[at] = (d < 64) ? (v * c - y[d + 64] * sn) : (v * c + y[d - 64] * sn);
    vring[at] = vin[((size_t) r * heads + h) * kHd + d];
    if (tag && h == 0 && d == 0) {
        tag[slot] = ((int64_t) (*epoch_ptr) << 32) | (int64_t) p;
    }
}

// Prepare all device metadata for a graph-capturable round (context positions + Block 1 + Block 2 positions/anchor).
__global__ void k_q4_df2_round_meta(const int32_t* __restrict__ d_pos0,
                                    const int32_t* __restrict__ d_keep,
                                    const int32_t* __restrict__ d_next_anchor,
                                    int max_keep, int mask_token, int ndraft,
                                    int32_t* __restrict__ ctx_pos,
                                    int32_t* __restrict__ blk1_pos,
                                    int32_t* __restrict__ blk2_pos,
                                    int32_t* __restrict__ anchor1_pos,
                                    int32_t* __restrict__ anchor2_pos,
                                    int32_t* __restrict__ anchor1_tok,
                                    int32_t* __restrict__ blk1_toks) {
    const int tid = threadIdx.x;
    const int pos0 = *d_pos0;
    const int keep = max(1, min(*d_keep, max_keep));
    const int s1   = pos0 + keep;
    const int s2   = s1 + ndraft;
    const int atok = *d_next_anchor;
    if (tid < max_keep) {
        ctx_pos[tid] = (tid < keep) ? (pos0 + tid) : (pos0 + keep - 1);
    }
    if (tid < 8) {
        blk1_pos[tid]  = s1 + tid;
        blk2_pos[tid]  = s2 + tid;
        blk1_toks[tid] = (tid == 0) ? atok : mask_token;
    }
    if (tid == 0) {
        *anchor1_pos = s1;
        *anchor2_pos = s2;
        *anchor1_tok = atok;
    }
}

// Prepare initial draft metadata (after prefill).
__global__ void k_q4_df2_init_meta(int anchor_tok, int pos_anchor, int mask_token, int ndraft,
                                   int32_t* __restrict__ blk1_pos,
                                   int32_t* __restrict__ blk2_pos,
                                   int32_t* __restrict__ anchor1_pos,
                                   int32_t* __restrict__ anchor2_pos,
                                   int32_t* __restrict__ anchor1_tok,
                                   int32_t* __restrict__ blk1_toks) {
    const int tid = threadIdx.x;
    if (tid < 8) {
        blk1_pos[tid]  = pos_anchor + tid;
        blk2_pos[tid]  = pos_anchor + ndraft + tid;
        blk1_toks[tid] = (tid == 0) ? anchor_tok : mask_token;
    }
    if (tid == 0) {
        *anchor1_pos = pos_anchor;
        *anchor2_pos = pos_anchor + ndraft;
        *anchor1_tok = anchor_tok;
    }
}

// Populate Block 2's anchor + mask tokens from Block 1's last predicted token d_b1_tok[ndraft - 1],
// and set *chain_active = 1 iff cumulative probability prod(d_b1_prob[0..ndraft-1]) >= chain_thresh.
__global__ void k_q4_df2_blk2_toks(const int32_t* __restrict__ d_b1_tok,
                                   const float* __restrict__ d_b1_prob,
                                   int ndraft, int mask_token, float chain_thresh,
                                   int32_t* __restrict__ anchor2_tok,
                                   int32_t* __restrict__ blk2_toks,
                                   int32_t* __restrict__ chain_active) {
    const int tid = threadIdx.x;
    const int a2 = d_b1_tok[ndraft - 1];
    if (tid < 8) blk2_toks[tid] = (tid == 0) ? a2 : mask_token;
    if (tid == 0) {
        *anchor2_tok = a2;
        if (chain_active) {
            float cp = 1.0f;
            for (int i = 0; i < ndraft; ++i) cp *= d_b1_prob[i];
            *chain_active = (cp >= chain_thresh) ? 1 : 0;
        }
    }
}

// Pack {keep, next_anchor, accepted_toks[16], next_tokens[16], next_parent[16], next_n, suf_len, suf_ctx} into 53 contiguous ints for 1 D2H copy.
__global__ void k_q4_df2_pack_rb(const int32_t* __restrict__ d_keep,
                                 const int32_t* __restrict__ d_next_anchor,
                                 const int32_t* __restrict__ d_accepted,
                                 const int32_t* __restrict__ d_next_toks,
                                 const int32_t* __restrict__ d_next_par,
                                 const int32_t* __restrict__ d_next_n,
                                 const int32_t* __restrict__ d_suf_len,
                                 const int32_t* __restrict__ d_suf_ctx,
                                 int32_t* __restrict__ d_rb) {
    const int i = threadIdx.x;
    if (i == 0) d_rb[0] = *d_keep;
    else if (i == 1) d_rb[1] = *d_next_anchor;
    else if (i >= 2 && i < 18) d_rb[i] = d_accepted[i - 2];
    else if (i >= 18 && i < 34) d_rb[i] = d_next_toks[i - 18];
    else if (i >= 34 && i < 50) d_rb[i] = d_next_par[i - 34];
    else if (i == 50) d_rb[50] = d_next_n ? *d_next_n : 16;
    else if (i == 51) d_rb[51] = d_suf_len ? *d_suf_len : 0;
    else if (i == 52) d_rb[52] = d_suf_ctx ? *d_suf_ctx : 0;
}

// Extract 2nd runner-up token at draft step 0 (distinct from primary out_tok[0] and runner-up alt_tok[0]).
__global__ void k_q4_df2_extract_alt2(const int32_t* __restrict__ toptok0,
                                      const int32_t* __restrict__ out_tok0,
                                      const int32_t* __restrict__ alt_tok0,
                                      int32_t* __restrict__ out_alt2_0) {
    if (threadIdx.x != 0) return;
    const int p0 = *out_tok0;
    const int a0 = *alt_tok0;
    int pick = -1;
    for (int j = 0; j < 16; ++j) {
        const int t = toptok0[j];
        if (t >= 0 && t != p0 && t != a0) { pick = t; break; }
    }
    *out_alt2_0 = pick;
}

// Self-contained Q4_0 / BF16 bilinear candidate selector with runner-up fork extraction (primary out_tok/out_prob
// are bitwise identical to strata::kernels::df2_select, while alt_tok/alt_prob feed hybrid confidence-fork trees).
__device__ __forceinline__ float q4_df2_q4row_at(const uint8_t* row, int idx) {
    const uint8_t* b = row + (idx >> 5) * 18;
    uint16_t dh;
#if defined(__HIPCC__) && defined(_WIN32)  // the Windows HIP clang refuses std::memcpy in device code
    __builtin_memcpy(&dh, b, 2);
#else
    std::memcpy(&dh, b, 2);
#endif
    const float d = __half2float(__ushort_as_half(dh));
    const int k = idx & 31;
    const uint8_t byte = b[2 + (k & 15)];
    const int q = (k < 16) ? (byte & 0x0f) : (byte >> 4);
    return static_cast<float>(q - 8) * d;
}

__device__ __forceinline__ float q4_df2_bf16f(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float q4_df2_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <bool Q4>
__global__ void k_q4_df2_select_forks(const float* __restrict__ hp, const float* __restrict__ unary,
                                      const int32_t* __restrict__ tok, const uint16_t* __restrict__ pred_cb,
                                      const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                      const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok,
                                      float* __restrict__ out_prob, int32_t* __restrict__ alt_tok,
                                      float* __restrict__ alt_prob) {
    __shared__ float vp[256];
    __shared__ float sc[K::kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (Q4) vp[tid] = q4_df2_q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = q4_df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * K::kDf2TopK + j];
            float acc = 0.0f;
            if (Q4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4_df2_q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = q4_df2_warp_sum(acc);
            if (lane == 0) sc[j] = unary[i * K::kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0, aj = 1;
            float bv = sc[0], av = -INFINITY;
            for (int j = 1; j < K::kDf2TopK; ++j) {
                if (sc[j] > bv) { av = bv; aj = bj; bv = sc[j]; bj = j; }
                else if (sc[j] > av) { av = sc[j]; aj = j; }
            }
            float z = 0.0f;
            for (int j = 0; j < K::kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * K::kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            if (alt_tok) alt_tok[i] = tok[i * K::kDf2TopK + aj];
            if (alt_prob) alt_prob[i] = (av > -INFINITY) ? (__expf(av - bv) / z) : 0.0f;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

// Fallback selector when a pack omits candidate_selector (direct top-1 / top-2 + softmax over top-16).
__global__ void k_q4_df2_greedy_from_topk(const float* __restrict__ topval,
                                          const int32_t* __restrict__ toptok,
                                          int ndraft,
                                          int32_t* __restrict__ out_tok,
                                          float* __restrict__ out_prob,
                                          int32_t* __restrict__ alt_tok,
                                          float* __restrict__ alt_prob) {
    const int r = threadIdx.x;
    if (r >= ndraft) return;
    const float* v = topval + r * 16;
    const int32_t* t = toptok + r * 16;
    const float mx = v[0];
    float z = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) z += expf(v[j] - mx);
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    out_tok[r]  = t[0];
    out_prob[r] = expf(v[0] - mx) * inv_z;
    if (alt_tok)  alt_tok[r]  = t[1];
    if (alt_prob) alt_prob[r] = expf(v[1] - mx) * inv_z;
}

}  // namespace

const Q4Dflash2::Tensor* Q4Dflash2::find_opt(const std::string& name) const {
    for (const Tensor& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const Q4Dflash2::Tensor& Q4Dflash2::find(const std::string& name) const {
    const Tensor* t = find_opt(name);
    if (!t) throw std::runtime_error("q4_dflash2: missing tensor " + name);
    return *t;
}

const float* Q4Dflash2::f32(const std::string& name) const {
    return reinterpret_cast<const float*>(blob_ + find(name).off);
}

void Q4Dflash2::gemm(std::initializer_list<const char*> names,
                     std::initializer_list<float*> outs,
                     int ncols, cudaStream_t s,
                     const void* xq, const float* xd) const {
    K::Df2Mat mats[3];
    int n = 0;
    int n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = K::Df2Mat{blob_ + t.off, *o++, static_cast<int>(t.rows), t.dtype == "q4_0"};
        if (n == 0) n_in = static_cast<int>(t.cols);
        ++n;
    }
    K::df2_gemm(mats, n, xq, xd, n_in, ncols, s);
}

void Q4Dflash2::set_tap_style(const std::string& style) {
    if (style == "output" || style == "0") tap_block_input_ = false;
    else if (style == "block-input" || style == "block_input" || style == "block" || style == "1") tap_block_input_ = true;
}

bool Q4Dflash2::load(const std::string& pack_path, int device, std::string& err) {
    destroy();
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "q4_dflash2: cudaGetDevice failed";
            return false;
        }
    }
#if defined(STRATA_USE_HIP)
    if (!r9700_df2_on(device)) {
        err = "DFlash2 for .strata models on HIP requires STRATA_R9700_Q4=1 on Radeon AI PRO R9700 (gfx1201)";
        return false;
    }
#else
    if (!bw::env_flag_set("STRATA_BW_Q4_DF2", true)) {
        err = "q4_dflash2: disabled by STRATA_BW_Q4_DF2=0";
        return false;
    }
#endif
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "q4_dflash2: cudaGetDeviceProperties failed";
        return false;
    }
#if !defined(STRATA_USE_HIP)
    if (dp.major < 7 || (dp.major == 7 && dp.minor < 5)) {
        err = "q4_dflash2: requires NVIDIA sm_75 or newer (Turing / RTX 20 series or newer); device is sm_" +
              std::to_string(dp.major) + std::to_string(dp.minor);
        return false;
    }
#endif
    device_ = device;
    if (cudaSetDevice(device_) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "q4_dflash2: cudaSetDevice failed";
        return false;
    }
#if !defined(STRATA_USE_HIP)
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, k_q4_df2_attn_part_gqa) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "q4_dflash2: this strata-q4-lite binary has no compiled CUDA image for sm_" +
              std::to_string(dp.major) + std::to_string(dp.minor);
        return false;
    }
#endif

    std::FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) { err = "q4_dflash2: cannot open " + pack_path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) { err = "q4_dflash2: fseek failed on " + pack_path; return false; }
    const long long fsz = _ftelli64(f);
    if (fsz < 16 || _fseeki64(f, 0, SEEK_SET) != 0) { err = "q4_dflash2: " + pack_path + " is not a DF2P v1 pack"; return false; }
#else
    if (fseeko(f, 0, SEEK_END) != 0) { err = "q4_dflash2: fseek failed on " + pack_path; return false; }
    const long long fsz = static_cast<long long>(ftello(f));
    if (fsz < 16 || fseeko(f, 0, SEEK_SET) != 0) { err = "q4_dflash2: " + pack_path + " is not a DF2P v1 pack"; return false; }
#endif
    const uint64_t file_size = static_cast<uint64_t>(fsz);

    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        err = "q4_dflash2: " + pack_path + " is not a DF2P v1 pack";
        return false;
    }
    constexpr uint32_t kMaxIndexBytes = 4u << 20;   // 4 MiB max index (81 tensors is ~8 KiB)
    if (hdr[2] == 0 || hdr[2] > kMaxIndexBytes || 12ULL + static_cast<uint64_t>(hdr[2]) >= file_size) {
        err = "q4_dflash2: invalid or truncated DF2P index length in " + pack_path;
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        err = "q4_dflash2: truncated pack index";
        return false;
    }
    const long long data_off = 12LL + static_cast<long long>(hdr[2]);
    const uint64_t udata_off = static_cast<uint64_t>(data_off);
    const uint64_t payload_avail = file_size - udata_off;
    uint64_t total = 0;
    tensors_.clear();
    taps_.clear();
    N_ = 2048; L_ = 5; NH_ = 16; NKV_ = 2; HD_ = 128; I_ = 6144;
    window_ = 2048; group_ = 16; rank_ = 256; mask_token_ = 0; vocab_ = 0;
    theta_ = 10000.0f; eps_ = 1e-6f;
    q4_ = false;
    int block_sz = kRows, conv_kernel = 2, top_k = K::kDf2TopK;
    tap_block_input_ = true;   // Qwen4-35B-A3B DFlash2 packs use block-input taps (layer_of(r) = r + 1)
    causal_attn_ = strata::core::dflash2_causal_attention("", "q4_lite");   // Qwen4-35B-A3B-Dflash2 uses causal 5-layer GQA attention
    std::unordered_set<std::string> seen_names;

    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1 = 0, v2 = 0, v3 = 0, v4 = 0;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden")          N_ = std::atoi(c);
            else if (key == "layers")     L_ = std::atoi(c);
            else if (key == "heads")      NH_ = std::atoi(c);
            else if (key == "kv_heads")   NKV_ = std::atoi(c);
            else if (key == "head_dim")   HD_ = std::atoi(c);
            else if (key == "inter")      I_ = std::atoi(c);
            else if (key == "window")     window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = static_cast<float>(std::atof(c));
            else if (key == "eps")        eps_ = static_cast<float>(std::atof(c));
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "conv_kernel") conv_kernel = std::atoi(c);
            else if (key == "block")      block_sz = std::atoi(c);
            else if (key == "top_k")      top_k = std::atoi(c);
            else if (key == "rank")       rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab")      vocab_ = std::atoll(c);
            else if (key == "tap_style")  tap_block_input_ = (std::strcmp(c, "block-input") == 0 || std::strcmp(c, "block_input") == 0 || std::strcmp(c, "block") == 0);
            else if (key == "attention_mode" || key == "causal") {
                causal_attn_ = (std::strcmp(c, "causal") == 0 || std::strcmp(c, "1") == 0 || std::strcmp(c, "true") == 0);
            }
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) {
                    taps_.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 <= 0 || v1 > INT_MAX || v2 <= 0 || v2 > INT_MAX || v3 < 0 || (v3 & 15LL) != 0 || v4 <= 0) {
                err = std::string("q4_dflash2: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            const uint64_t urows = static_cast<uint64_t>(v1);
            const uint64_t ucols = static_cast<uint64_t>(v2);
            const uint64_t uoff = static_cast<uint64_t>(v3);
            const uint64_t ubytes = static_cast<uint64_t>(v4);
            if (urows > (1ULL << 32) / ucols) {
                err = std::string("q4_dflash2: tensor size overflow for ") + a;
                return false;
            }
            const std::string dt = b;
            uint64_t want_bytes = 0;
            if (dt == "q8_0") {
                if ((ucols & 31ULL) != 0) { err = std::string("q4_dflash2: q8_0 cols not a multiple of 32 for ") + a; return false; }
                want_bytes = urows * (ucols / 32ULL) * 34ULL;
            } else if (dt == "q4_0") {
                if ((ucols & 31ULL) != 0) { err = std::string("q4_dflash2: q4_0 cols not a multiple of 32 for ") + a; return false; }
                want_bytes = urows * (ucols / 32ULL) * 18ULL;
            } else if (dt == "bf16") {
                want_bytes = urows * ucols * 2ULL;
            } else if (dt == "f32") {
                want_bytes = urows * ucols * 4ULL;
            } else {
                err = std::string("q4_dflash2: unsupported tensor dtype '") + dt + "' for " + a;
                return false;
            }
            if (ubytes != want_bytes) {
                err = std::string("q4_dflash2: byte length mismatch for ") + a;
                return false;
            }
            if (uoff > payload_avail || ubytes > payload_avail - uoff) {
                err = std::string("q4_dflash2: tensor lies past end of file for ") + a;
                return false;
            }
            if (!seen_names.insert(a).second) {
                err = std::string("q4_dflash2: duplicate tensor ") + a;
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = dt;
            t.rows = v1; t.cols = v2;
            t.off = uoff;
            t.bytes = ubytes;
            tensors_.push_back(std::move(t));
            total = std::max(total, uoff + ubytes);
        }
    }

    if (taps_.empty()) taps_ = {19, 23, 27, 31, 35};
    {
        std::vector<int> st = taps_;
        std::sort(st.begin(), st.end());
        if (st.size() > 16 || st.front() < 0 || std::adjacent_find(st.begin(), st.end()) != st.end()) {
            err = "q4_dflash2: invalid target tap layers in pack";
            return false;
        }
    }
    if (tensors_.empty() || total == 0 || N_ != 2048 || NH_ != 16 || NKV_ != 2 || HD_ != 128 ||
        L_ <= 0 || L_ > 8 || I_ < 512 || (I_ % 512) != 0 || group_ <= 0 || (N_ % group_) != 0 ||
        (dyn_stride() % 16) != 0 || window_ < 1 || window_ + 16 > kRing ||
        block_sz != kRows || conv_kernel != 2 || top_k != K::kDf2TopK ||
        mask_token_ < 0 || vocab_ < 0 || vocab_ > INT_MAX) {
        err = "q4_dflash2: pack geometry mismatch (expected Qwen4-35B-A3B 16/2/128/2048, L<=8)";
        return false;
    }

    // Verify non-overlapping tensor ranges inside blob_ before GPU allocation/tiling
    {
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(tensors_.size());
        for (const Tensor& t : tensors_) spans.emplace_back(t.off, t.off + t.bytes);
        std::sort(spans.begin(), spans.end());
        for (size_t k = 1; k < spans.size(); ++k) {
            if (spans[k].first < spans[k - 1].second) {
                err = "q4_dflash2: overlapping tensor offsets in pack";
                return false;
            }
        }
    }

    // Validate all required matrices and vectors before allocating GPU memory
    auto check_mat = [&](const std::string& name, int64_t r, int64_t c) -> bool {
        const Tensor* t = find_opt(name);
        if (!t || (t->dtype != "q4_0" && t->dtype != "q8_0") || t->rows != r || t->cols != c) {
            err = "q4_dflash2: missing or misshapen matrix " + name;
            return false;
        }
        return true;
    };
    auto check_vec = [&](const std::string& name, int64_t n_elem) -> bool {
        const Tensor* t = find_opt(name);
        if (!t || t->dtype != "f32" || t->rows * t->cols != n_elem) {
            err = "q4_dflash2: missing or misshapen vector " + name;
            return false;
        }
        return true;
    };
    if (!check_mat("fc.weight", N_, static_cast<int64_t>(taps_.size()) * N_) ||
        !check_vec("hidden_norm.weight", N_) ||
        !check_vec("norm.weight", N_)) {
        return false;
    }
    const int64_t ds = dyn_stride();
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!check_mat(p + "attention_conv.kernel_projection.weight", ds, N_) ||
            !check_mat(p + "mlp_conv.kernel_projection.weight", ds, N_) ||
            !check_mat(p + "self_attn.q_proj.weight", static_cast<int64_t>(NH_) * HD_, N_) ||
            !check_mat(p + "self_attn.k_proj.weight", static_cast<int64_t>(NKV_) * HD_, N_) ||
            !check_mat(p + "self_attn.v_proj.weight", static_cast<int64_t>(NKV_) * HD_, N_) ||
            !check_mat(p + "self_attn.o_proj.weight", N_, static_cast<int64_t>(NH_) * HD_) ||
            !check_mat(p + "mlp.gate_proj.weight", I_, N_) ||
            !check_mat(p + "mlp.up_proj.weight", I_, N_) ||
            !check_mat(p + "mlp.down_proj.weight", N_, I_) ||
            !check_vec(p + "input_layernorm.weight", N_) ||
            !check_vec(p + "post_attention_layernorm.weight", N_) ||
            !check_vec(p + "self_attn.q_norm.weight", HD_) ||
            !check_vec(p + "self_attn.k_norm.weight", HD_) ||
            !check_vec(p + "attention_conv.base_kernel", 4LL * N_) ||
            !check_vec(p + "mlp_conv.base_kernel", 4LL * N_)) {
            return false;
        }
    }
    const Tensor* hp_chk = find_opt("candidate_selector.hidden_projection.weight");
    const Tensor* pc_chk = find_opt("candidate_selector.predecessor_codebook");
    const Tensor* sc_chk = find_opt("candidate_selector.successor_codebook");
    if (hp_chk || pc_chk || sc_chk) {
        if (!hp_chk || !pc_chk || !sc_chk || rank_ != 256 ||
            !check_mat("candidate_selector.hidden_projection.weight", rank_, N_) ||
            pc_chk->dtype != sc_chk->dtype || (pc_chk->dtype != "bf16" && pc_chk->dtype != "q4_0") ||
            pc_chk->cols != rank_ || sc_chk->cols != rank_ || pc_chk->rows != sc_chk->rows ||
            (vocab_ > 0 && pc_chk->rows != vocab_)) {
            err = "q4_dflash2: invalid candidate_selector tensors in pack";
            return false;
        }
        if (vocab_ == 0) vocab_ = pc_chk->rows;
    }

    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) {
        err = "q4_dflash2: failed to allocate pack blob (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;

    uint64_t max_bytes = 0, max_tile_bytes = 0;
    for (const Tensor& t : tensors_) {
        max_bytes = std::max(max_bytes, t.bytes);
        if (t.dtype == "q8_0" || (t.dtype == "q4_0" && t.name.find("_codebook") == std::string::npos)) {
            max_tile_bytes = std::max(max_tile_bytes, t.bytes);
        }
    }
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (max_tile_bytes > 0 && cudaMalloc((void**) &tmp, max_tile_bytes) != cudaSuccess) {
        err = "q4_dflash2: upload staging cudaMalloc failed";
        destroy();
        return false;
    }
    struct TmpFree { uint8_t* p; ~TmpFree() { if (p) cudaFree(p); } } tmp_free{tmp};

    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + static_cast<long long>(t.off), SEEK_SET);
#else
        fseeko(f, static_cast<off_t>(data_off + static_cast<long long>(t.off)), SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) {
            err = "q4_dflash2: pack truncated while reading " + t.name;
            destroy();
            return false;
        }
        if (t.dtype == "q8_0") {
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2: H2D failed on " + t.name; destroy(); return false;
            }
            K::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols),
                           static_cast<int>(t.cols), t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "q4_dflash2: q8_tile failed on " + t.name; destroy(); return false;
            }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2: H2D failed on " + t.name; destroy(); return false;
            }
        } else if (t.dtype == "q4_0") {
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2: H2D failed on " + t.name; destroy(); return false;
            }
            K::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols) / 2,
                           static_cast<int>(t.cols), t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "q4_dflash2: q4_tile failed on " + t.name; destroy(); return false;
            }
            q4_ = true;
        } else {
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2: H2D failed on " + t.name; destroy(); return false;
            }
        }
    }

    const Tensor* hp = find_opt("candidate_selector.hidden_projection.weight");
    const Tensor* pc = find_opt("candidate_selector.predecessor_codebook");
    const Tensor* sc = find_opt("candidate_selector.successor_codebook");
    has_selector_ = (hp != nullptr && pc != nullptr && sc != nullptr);
    cb_q4_ = has_selector_ && (pc->dtype == "q4_0");
    // Respect optional env overrides (default: bidirectional within 8-token draft block, block-input taps l = r + 1)
    if (const char* am = std::getenv("STRATA_DF2_ATTN"); am && am[0]) {
        if (std::strcmp(am, "noncausal") == 0 || std::strcmp(am, "0") == 0) causal_attn_ = false;
        else if (std::strcmp(am, "causal") == 0 || std::strcmp(am, "1") == 0) causal_attn_ = true;
    }
    if (const char* ts = std::getenv("STRATA_DF2_TAP_STYLE"); ts && ts[0]) {
        if (std::strcmp(ts, "output") == 0 || std::strcmp(ts, "0") == 0) tap_block_input_ = false;
        else if (std::strcmp(ts, "block-input") == 0 || std::strcmp(ts, "block_input") == 0 || std::strcmp(ts, "1") == 0) tap_block_input_ = true;
    }
    return true;
}

std::vector<int> Q4Dflash2::capture_layers(int n_model_layers) const {
    const int nl = (n_model_layers > 0) ? n_model_layers : (target_ ? target_->cfg.n_layers : 40);
    std::vector<int> out;
    out.reserve(taps_.size());
    for (int r : taps_) {
        if (r < 0 || r >= nl - 1) continue;
        const int l = tap_block_input_ ? (r + 1) : r;
        if (l >= 0 && l < nl) out.push_back(l);
    }
    return out;
}

bool Q4Dflash2::init(const GpuModel& target, cudaStream_t stream, std::string& err) {
    if (!blob_) { err = "q4_dflash2: load() must be called before init()"; return false; }
    if (target.cfg.D != N_) {
        err = "q4_dflash2: target hidden dim mismatch (" + std::to_string(target.cfg.D) + " vs " + std::to_string(N_) + ")";
        return false;
    }
    if (vocab_ > 0 && target.cfg.V != vocab_) {
        err = "q4_dflash2: target vocab mismatch (" + std::to_string(target.cfg.V) + " vs " + std::to_string(vocab_) + ")";
        return false;
    }
    if (mask_token_ < 0 || mask_token_ >= target.cfg.V) {
        err = "q4_dflash2: mask_token out of range for target vocab";
        return false;
    }
    if (capture_layers(target.cfg.n_layers).size() != taps_.size()) {
        err = "q4_dflash2: tap layers out of range for target model layers (" + std::to_string(target.cfg.n_layers) + ")";
        return false;
    }
    if (cudaSetDevice(device_) != cudaSuccess) { (void)cudaGetLastError(); err = "q4_dflash2: cudaSetDevice failed"; return false; }

    d_embed_ = target.embed.p;
    if (!d_embed_ && target.h_embed) {
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, const_cast<uint8_t*>(target.h_embed), 0) == cudaSuccess && mapped != nullptr) {
            d_embed_ = static_cast<const uint8_t*>(mapped);
        } else {
            (void)cudaGetLastError();
        }
    }
    if (!d_embed_) {
        err = "q4_dflash2: embed_tokens is not accessible on device";
        return false;
    }

    target_ = &target;
    vocab_ = target.cfg.V;
    int cc_maj = 0;
    if (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device_) != cudaSuccess) {
        (void)cudaGetLastError();
        cc_maj = 0;
    }
    const bool force_exact_head = bw::env_flag_set("STRATA_BW_Q4_DF2_EXACT_HEAD", false);
#if defined(STRATA_USE_HIP)
    // HIP uses the R9700 Q4_G64 frequency-shortlist draft head (k_df2_shortlist_q4_q8); CUDA vhead_bp is unsupported on HIP.
    use_vhead_bp_ = false;
    (void)force_exact_head;
    chain_on_ = r9700_df2_chain_on(device_);
    chain_thresh_ = r9700_draft_env_sub_float("STRATA_R9700_Q4_DF2_CHAIN_THRESH", 0.45f);
#else
    use_vhead_bp_ = target.vhead_bp.valid() && !force_exact_head && (cc_maj >= 8);
    chain_on_ = bw::df2_chain_on(device_);
    chain_thresh_ = 0.45f;
    if (const char* ct = std::getenv("STRATA_BW_Q4_DF2_CHAIN_THRESH"); ct && ct[0]) {
        chain_thresh_ = static_cast<float>(std::atof(ct));
    }
#endif
    ndraft_ = kDrafts;

    auto alloc = [&](auto** p, size_t n) -> bool {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };

    const size_t tap_w = taps_.size() * static_cast<size_t>(N_);
    const size_t max_blk_w = static_cast<size_t>(std::max({N_, I_, NH_ * HD_}));
    const size_t ds = static_cast<size_t>(dyn_stride());

    bool ok = true;
    for (int l = 0; l < L_ && ok; ++l) {
        ok = alloc(&kring_[l], static_cast<size_t>(NKV_) * kRing * HD_) &&
             alloc(&vring_[l], static_cast<size_t>(NKV_) * kRing * HD_);
    }
    ok = ok &&
         alloc(&tag_, kRing) &&
         alloc(&d_epoch_, 1) &&
         alloc(&rope_inv_, 64) &&
         alloc(&d_ctx_pos_, kCtxBatch) &&
         alloc(&d_blk1_pos_, 8) &&
         alloc(&d_blk2_pos_, 8) &&
         alloc(&d_blk1_toks_, 8) &&
         alloc(&d_blk2_toks_, 8) &&
         alloc(&d_anchor1_pos_, 1) &&
         alloc(&d_anchor2_pos_, 1) &&
         alloc(&d_anchor1_tok_, 1) &&
         alloc(&d_anchor2_tok_, 1) &&
         alloc(&rt_ctx_, static_cast<size_t>(kCtxBatch) * 128) &&
         alloc(&rt_blk_, 8 * 128) &&
         alloc(&xqc_, static_cast<size_t>(kCtxBatch) * std::max(tap_w, static_cast<size_t>(N_)) + 4096) &&
         alloc(&xdc_, static_cast<size_t>(kCtxBatch) * (std::max(tap_w, static_cast<size_t>(N_)) / 32) + 64) &&
         alloc(&fcy_, static_cast<size_t>(kCtxBatch) * N_) &&
         alloc(&kc_, static_cast<size_t>(kCtxBatch) * NKV_ * HD_) &&
         alloc(&vc_, static_cast<size_t>(kCtxBatch) * NKV_ * HD_) &&
         alloc(&xqp_, 8 * max_blk_w + 4096) &&
         alloc(&xdp_, 8 * (max_blk_w / 32) + 64) &&
         alloc(&h_, 8 * N_) &&
         alloc(&h_rot_, 8 * N_) &&
         alloc(&xn_, 8 * N_) &&
         alloc(&dyn_, 8 * ds) &&
         alloc(&q_, 8 * NH_ * HD_) &&
         alloc(&qn_, 8 * NH_ * HD_) &&
         alloc(&k_, 8 * NKV_ * HD_) &&
         alloc(&v_, 8 * NKV_ * HD_) &&
         alloc(&kblk_, 8 * NKV_ * HD_) &&
         alloc(&o_, 8 * N_) &&
         alloc(&gate_, 8 * I_) &&
         alloc(&up_, 8 * I_) &&
         alloc(&mlp_, 8 * N_) &&
         alloc(&part_, static_cast<size_t>(K::kDf2MaxChunks) * 8 * NH_ * 130) &&
         alloc(&fn_, 8 * N_) &&
         alloc(&fn_rot_, 8 * N_) &&
         alloc(&hsel_, 8 * rank_) &&
         alloc(&topval_, 8 * 16) &&
         alloc(&toptok_, 8 * 16) &&
         alloc(&d_b1_tok_, 8) &&
         alloc(&d_b1_prob_, 8) &&
         alloc(&d_b1_alt_, 8) &&
         alloc(&d_b1_alt_prob_, 8) &&
         alloc(&d_b1_alt2_0_, 1) &&
         alloc(&d_b2_tok_, 8) &&
         alloc(&d_b2_prob_, 8) &&
         alloc(&d_b2_alt_, 8) &&
         alloc(&d_b2_alt_prob_, 8) &&
         alloc(&d_chain_active_, 1);

    if (ok && use_vhead_bp_) {
        if (!gpu::bw_vhead_scratch_alloc(vhead_sc_, kDrafts, static_cast<int>(vocab_), err)) ok = false;
        else vram_ += vhead_sc_.arena_bytes;
    } else if (ok) {
        // R9700 HIP fast batched N=7 Q4_G64 BPE+special shortlist head (~51 MiB, ~0.10 ms for all 7 positions!)
        int eff_head_v = static_cast<int>(vocab_);
        size_t free_vram = 0, total_vram = 0;
        const bool vram_room = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) && (free_vram > (192ULL << 20));
        if (vram_room && r9700_df2_on(device_) && target.head.p && target.head.code == 8 && (target.head.cols & 255) == 0) {
            const int req_v = r9700_df2_vocab(device_);
            const int base_v = (req_v > 0 && req_v < static_cast<int>(vocab_)) ? req_v : static_cast<int>(vocab_);
            std::vector<int32_t> id_vec;
            if (base_v < static_cast<int>(vocab_) && vocab_ == 248320) {
                id_vec.reserve(static_cast<size_t>(base_v) + 320);
                for (int id = 0; id < base_v; ++id) id_vec.push_back(id);
                for (int id = 151640; id < 151680; ++id) if (id >= base_v) id_vec.push_back(id);
                for (int id = 248040; id < 248320; ++id) if (id >= base_v) id_vec.push_back(id);
            }
            const int rows = !id_vec.empty() ? static_cast<int>(id_vec.size()) : base_v;
            const int K = target.head.cols;
            const size_t nq = static_cast<size_t>(rows) * static_cast<size_t>(K >> 3);
            const size_t ns = static_cast<size_t>(rows) * static_cast<size_t>(K >> 6);
            bool sl_ok = alloc(&sl_q4_, nq) && alloc(&sl_sc_, ns) &&
                         alloc(&sl_xq_, static_cast<size_t>(kDrafts) * static_cast<size_t>(K >> 6));
            if (sl_ok && !id_vec.empty()) {
                sl_ok = alloc(&sl_id_map_, id_vec.size()) &&
                        cudaMemcpyAsync(sl_id_map_, id_vec.data(), id_vec.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess;
            }
            if (sl_ok) {
                const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(K >> 8);
                k_df2_s8f_to_q4g64_idx<<<static_cast<unsigned>((total_sb + 3) / 4), 128, 0, stream>>>(
                    target.head.p, sl_id_map_, rows, K, sl_q4_, sl_sc_);
                sl_rows_ = rows;
                eff_head_v = rows;
                std::fprintf(stderr, "q4lite: R9700 DFlash2 Q4_G64 batched draft head: %d rows (%.1f MiB, %s)\n",
                             rows, (nq * 4.0 + ns * 4.0) / 1048576.0, sl_id_map_ ? "BPE+specials" : "full");
            }
        }
        ok = alloc(&logits_, static_cast<size_t>(kDrafts) * static_cast<size_t>(eff_head_v)) &&
             alloc(&topscratch_, static_cast<size_t>(kDrafts) * K::kDf2TopBlocks * 16 * 2);
    }

    if (!ok) {
        err = "q4_dflash2: scratch cudaMalloc failed";
        destroy();
        return false;
    }

    cudaMemsetAsync(tag_, 0xff, static_cast<size_t>(kRing) * sizeof(int64_t), stream);
    const int32_t ep0 = 1;
    cudaMemcpyAsync(d_epoch_, &ep0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    K::df2_rope_inv(theta_, rope_inv_, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "q4_dflash2: init stream sync failed";
        destroy();
        return false;
    }
    ready_ = true;
    return true;
}

void Q4Dflash2::destroy() {
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (device_ >= 0) cudaSetDevice(device_);
    gpu::bw_vhead_scratch_free(vhead_sc_);
    fr(sl_q4_); fr(sl_sc_); fr(sl_id_map_); fr(sl_xq_);
    sl_rows_ = 0;
    fr(logits_); fr(topscratch_);
    fr(topval_); fr(toptok_);
    fr(d_b1_tok_); fr(d_b1_prob_); fr(d_b1_alt_); fr(d_b1_alt_prob_); fr(d_b1_alt2_0_);
    fr(d_b2_tok_); fr(d_b2_prob_); fr(d_b2_alt_); fr(d_b2_alt_prob_); fr(d_chain_active_);
    fr(hsel_); fr(fn_rot_); fr(fn_); fr(part_); fr(mlp_); fr(up_); fr(gate_); fr(o_);
    fr(kblk_); fr(v_); fr(k_); fr(qn_); fr(q_); fr(dyn_); fr(xn_); fr(h_rot_); fr(h_);
    fr(xdp_); fr(xqp_);
    fr(vc_); fr(kc_); fr(fcy_); fr(xdc_); fr(xqc_);
    fr(rt_blk_); fr(rt_ctx_);
    fr(d_anchor2_tok_); fr(d_anchor1_tok_); fr(d_anchor2_pos_); fr(d_anchor1_pos_);
    fr(d_blk2_toks_); fr(d_blk1_toks_); fr(d_blk2_pos_); fr(d_blk1_pos_); fr(d_ctx_pos_);
    fr(rope_inv_); fr(d_epoch_); fr(tag_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(blob_);
    tensors_.clear();
    taps_.clear();
    target_ = nullptr;
    d_embed_ = nullptr;
    vram_ = 0;
    ready_ = false;
    device_ = -1;
}

void Q4Dflash2::reset(cudaStream_t stream) {
    if (!ready_) return;
    k_q4_df2_bump_epoch<<<1, 1, 0, stream>>>(d_epoch_);
}

bool Q4Dflash2::ingest_taps(const float* d_taps, int n, int pos0, cudaStream_t stream, std::string& err) {
    if (!ready_) { err = "q4_dflash2: not initialized"; return false; }
    if (n <= 0) return true;
    try {
        const int tap_w = static_cast<int>(taps_.size()) * N_;
        for (int off = 0; off < n; off += kCtxBatch) {
            const int nb = std::min(kCtxBatch, n - off);
            K::df2_iota_pos(d_ctx_pos_, pos0 + off, nb, stream);
            K::df2_rope_table_inv(d_ctx_pos_, nb, rope_inv_, rt_ctx_, stream);
            K::df2_quant_rows(d_taps + static_cast<size_t>(off) * tap_w, tap_w, nb, xqc_, xdc_, stream);
            gemm({"fc.weight"}, {fcy_}, nb, stream, xqc_, xdc_);
            K::df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, nb, N_, eps_, xqc_, xdc_, stream);
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const std::string kp = p + "self_attn.k_proj.weight";
                const std::string vp = p + "self_attn.v_proj.weight";
                gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, nb, stream, xqc_, xdc_);
                K::df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), d_ctx_pos_, rt_ctx_,
                               kring_[l], vring_[l], kRing, nb, NKV_, eps_, stream, tag_, d_epoch_);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("q4_dflash2::ingest_taps: ") + e.what();
        return false;
    }
    return true;
}

bool Q4Dflash2::run_block_dev(const int32_t* d_blk_pos,
                              const int32_t* d_blk_toks,
                              const int32_t* d_anchor_pos,
                              const int32_t* d_anchor_tok,
                              int32_t* out_tok,
                              float* out_prob,
                              int32_t* alt_tok,
                              float* alt_prob,
                              int32_t* alt2_0,
                              cudaStream_t s,
                              std::string& err) {
    try {
        const int B = kRows;
        K::df2_rope_table_inv(d_blk_pos, B, rope_inv_, rt_blk_, s);

        // Reuse target .strata's S8_K embed_tokens (GPU-resident or UVA-mapped host-pinned, FWHT-128 domain -> true domain)
        L::embed_s8k(d_embed_, N_, d_blk_toks, B, h_rot_, s);
        L::fwht128(h_rot_, h_, B, N_, s);

        K::df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, s);
        const int ds = dyn_stride();
        const int ds_half = ds / 2;

        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight";
            const std::string mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp  = p + "self_attn.q_proj.weight";
            const std::string kp  = p + "self_attn.k_proj.weight";
            const std::string vp  = p + "self_attn.v_proj.weight";
            const std::string op  = p + "self_attn.o_proj.weight";
            const std::string gp  = p + "mlp.gate_proj.weight";
            const std::string up  = p + "mlp.up_proj.weight";
            const std::string dp  = p + "mlp.down_proj.weight";

            gemm({akp.c_str()}, {dyn_}, B, s, xqp_, xdp_);
            K::df2_conv_quant(xn_, dyn_, ds, base_a, B, N_, group_, xqp_, xdp_, s);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, s, xqp_, xdp_);
            K::df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, s);
            const int n_chunks = (window_ + 8 + K::kDf2Chunk - 1) / K::kDf2Chunk;
            k_q4_df2_attn_part_gqa<<<dim3(NKV_, n_chunks, (NH_ / NKV_) / 4), 128, 0, s>>>(
                qn_, kring_[l], vring_[l], kblk_, v_, d_anchor_pos, kRing, window_,
                NH_, NKV_, causal_attn_, part_, tag_, d_epoch_);
            k_q4_df2_attn_merge_quant<<<dim3(B, NH_), 128, 0, s>>>(
                part_, n_chunks, NH_, NKV_, reinterpret_cast<int8_t*>(xqp_), xdp_);
            gemm({op.c_str()}, {o_}, B, s, xqp_, xdp_);
            K::df2_conv_rms_quant(o_, dyn_ + ds_half, ds, base_a + 2 * N_, h_,
                                  f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, s);

            gemm({mkp.c_str()}, {dyn_}, B, s, xqp_, xdp_);
            K::df2_conv_quant(xn_, dyn_, ds, base_m, B, N_, group_, xqp_, xdp_, s);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, s, xqp_, xdp_);
            K::df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, s);
            gemm({dp.c_str()}, {mlp_}, B, s, xqp_, xdp_);

            const std::string next_gamma = (l + 1 < L_)
                ? ("layers." + std::to_string(l + 1) + ".input_layernorm.weight")
                : std::string("norm.weight");
            K::df2_conv_rms_quant(mlp_, dyn_ + ds_half, ds, base_m + 2 * N_, h_,
                                  f32(next_gamma), (l + 1 < L_) ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, s);
        }

        // Draft head on rows 1..ndraft_ (true domain -> FWHT-128 domain for Ultra.strata's lm_head!)
        L::fwht128(fn_ + N_, fn_rot_, ndraft_, N_, s);
        if (use_vhead_bp_) {
            gpu::bw_vhead_draft_topk16(target_->vhead_bp, vhead_sc_, fn_rot_, ndraft_, topval_, toptok_, s);
        } else if (sl_q4_ && sl_rows_ > 0 && sl_xq_) {
            L::quant_q8(fn_rot_, sl_xq_, ndraft_, N_, false, s);
            k_df2_shortlist_q4_q8<<<static_cast<unsigned>((sl_rows_ + 3) / 4), 128, 0, s>>>(
                sl_q4_, sl_sc_, sl_rows_, N_, sl_xq_, ndraft_, logits_);
            K::df2_topk(logits_, sl_rows_, sl_id_map_, ndraft_, topscratch_, topval_, toptok_, s);
        } else {
            // Fallback full head projection + df2_topk
            if (!gpu::bw_verify_dense(target_->head.p, target_->head.code, target_->head.rows, target_->head.cols,
                                      target_->head.qp, target_->head.ep, fn_rot_, ndraft_, logits_, static_cast<int>(vocab_), device_, s)) {
                if (!target_->head.p && target_->head.qp && target_->head.ep) {
                    gpu::gemv_s8_split(target_->head.qp, target_->head.ep, target_->head.rows, target_->head.cols,
                                       fn_rot_, ndraft_, logits_, static_cast<int>(vocab_), s);
                } else {
                    L::gemv_sk(target_->head.p, target_->head.code, target_->head.rows, target_->head.cols,
                               fn_rot_, false, ndraft_, logits_, static_cast<int>(vocab_), false, s);
                }
            }
            K::df2_topk(logits_, static_cast<int>(vocab_), nullptr, ndraft_, topscratch_, topval_, toptok_, s);
        }

        // Candidate selector (or top-1/top-2 fallback)
        if (has_selector_) {
            K::df2_quant_rows(fn_ + N_, N_, ndraft_, xqp_, xdp_, s);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, s, xqp_, xdp_);
            const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off);
            const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off);
            if (rank_ != 256) { err = "q4_dflash2: selector rank must be 256"; return false; }
            if (cb_q4_) {
                k_q4_df2_select_forks<true><<<1, 256, 0, s>>>(hsel_, topval_, toptok_, pred_cb, succ_cb, rank_, ndraft_,
                                                              d_anchor_tok, out_tok, out_prob, alt_tok, alt_prob);
            } else {
                k_q4_df2_select_forks<false><<<1, 256, 0, s>>>(hsel_, topval_, toptok_, pred_cb, succ_cb, rank_, ndraft_,
                                                               d_anchor_tok, out_tok, out_prob, alt_tok, alt_prob);
            }
        } else {
            k_q4_df2_greedy_from_topk<<<1, 32, 0, s>>>(topval_, toptok_, ndraft_, out_tok, out_prob, alt_tok, alt_prob);
        }

        if (alt2_0) {
            k_q4_df2_extract_alt2<<<1, 1, 0, s>>>(toptok_, out_tok, alt_tok, alt2_0);
        }
    } catch (const std::exception& e) {
        err = std::string("q4_dflash2::run_block_dev: ") + e.what();
        return false;
    }
    return true;
}

bool Q4Dflash2::draft_initial(int anchor_tok, int pos_anchor, cudaStream_t stream, std::string& err) {
    if (!ready_) { err = "q4_dflash2: not initialized"; return false; }
    k_q4_df2_init_meta<<<1, 32, 0, stream>>>(anchor_tok, pos_anchor, mask_token_, ndraft_,
                                             d_blk1_pos_, d_blk2_pos_, d_anchor1_pos_, d_anchor2_pos_,
                                             d_anchor1_tok_, d_blk1_toks_);
    if (!run_block_dev(d_blk1_pos_, d_blk1_toks_, d_anchor1_pos_, d_anchor1_tok_,
                       d_b1_tok_, d_b1_prob_, d_b1_alt_, d_b1_alt_prob_, d_b1_alt2_0_, stream, err)) {
        return false;
    }
    if (chain_on_) {
        k_q4_df2_blk2_toks<<<1, 32, 0, stream>>>(d_b1_tok_, d_b1_prob_, ndraft_, mask_token_, chain_thresh_,
                                                 d_anchor2_tok_, d_blk2_toks_, d_chain_active_);
        if (!run_block_dev(d_blk2_pos_, d_blk2_toks_, d_anchor2_pos_, d_anchor2_tok_,
                           d_b2_tok_, d_b2_prob_, d_b2_alt_, d_b2_alt_prob_, nullptr, stream, err)) {
            return false;
        }
    }
    return true;
}

bool Q4Dflash2::record_round_dev(const float* d_taps_win,
                                 const int32_t* d_keep,
                                 const int32_t* d_pos0,
                                 const int32_t* d_next_anchor,
                                 int max_keep,
                                 cudaStream_t stream,
                                 std::string& err) {
    if (!ready_) { err = "q4_dflash2: not initialized"; return false; }
    if (max_keep < 1 || max_keep > 16) { err = "q4_dflash2: max_keep out of range"; return false; }
    try {
        // 1. Compute all device metadata for context update + Block 1 + Block 2
        k_q4_df2_round_meta<<<1, 32, 0, stream>>>(
            d_pos0, d_keep, d_next_anchor, max_keep, mask_token_, ndraft_,
            d_ctx_pos_, d_blk1_pos_, d_blk2_pos_, d_anchor1_pos_, d_anchor2_pos_,
            d_anchor1_tok_, d_blk1_toks_);

        // 2. Context update on max_keep rows (guarded KV ring write skips r >= *d_keep!)
        const int tap_w = static_cast<int>(taps_.size()) * N_;
        K::df2_rope_table_inv(d_ctx_pos_, max_keep, rope_inv_, rt_ctx_, stream);
        K::df2_quant_rows(d_taps_win, tap_w, max_keep, xqc_, xdc_, stream);
        gemm({"fc.weight"}, {fcy_}, max_keep, stream, xqc_, xdc_);
        K::df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, max_keep, N_, eps_, xqc_, xdc_, stream);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight";
            const std::string vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, max_keep, stream, xqc_, xdc_);
            k_q4_df2_kv_ring_keep<<<dim3(max_keep, NKV_), kHd, 0, stream>>>(
                kc_, vc_, f32(p + "self_attn.k_norm.weight"), d_ctx_pos_, rt_ctx_,
                kring_[l], vring_[l], kRing, NKV_, eps_, tag_, d_epoch_, d_keep);
        }

        // 3. Block 1 draft at pos0 + keep
        if (!run_block_dev(d_blk1_pos_, d_blk1_toks_, d_anchor1_pos_, d_anchor1_tok_,
                           d_b1_tok_, d_b1_prob_, d_b1_alt_, d_b1_alt_prob_, d_b1_alt2_0_, stream, err)) {
            return false;
        }

        // 4. Optional Block 2 chained draft at pos0 + keep + 7
        if (chain_on_) {
            k_q4_df2_blk2_toks<<<1, 32, 0, stream>>>(d_b1_tok_, d_b1_prob_, ndraft_, mask_token_, chain_thresh_,
                                                     d_anchor2_tok_, d_blk2_toks_, d_chain_active_);
            if (!run_block_dev(d_blk2_pos_, d_blk2_toks_, d_anchor2_pos_, d_anchor2_tok_,
                               d_b2_tok_, d_b2_prob_, d_b2_alt_, d_b2_alt_prob_, nullptr, stream, err)) {
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("q4_dflash2::record_round_dev: ") + e.what();
        return false;
    }
    return true;
}

std::string Q4Dflash2::report() const {
    const std::vector<int> cap = capture_layers();
    std::ostringstream oss;
    oss << "DFlash2 drafter on (q4lite): L=" << L_ << " H=" << NH_ << "/" << NKV_ << "/" << HD_
        << " D=" << N_ << " fmt=" << (q4_ ? "Q4_0" : "Q8_0")
        << (cb_q4_ ? " (selector codebooks: Q4_0 rows)" : "")
        << " attn=" << (causal_attn_ ? "causal" : "noncausal")
        << " head=" << (use_vhead_bp_ ? "vhead_bp(0MiB)" : (sl_q4_ ? ("q4_shortlist(" + std::to_string(sl_rows_) + ")") : "full_s8k"))
        << " chain=" << (chain_on_ ? "on" : "off")
        << " vram=" << (vram_ >> 20) << "MiB taps=[";
    for (size_t i = 0; i < taps_.size(); ++i) {
        if (i) oss << ",";
        oss << taps_[i];
    }
    oss << "] " << (tap_block_input_ ? "block_in" : "out") << "=[";
    for (size_t i = 0; i < cap.size(); ++i) {
        if (i) oss << ",";
        oss << cap[i];
    }
    oss << "]";
    return oss.str();
}

// ---- Q4Dflash2Runner

bool Q4Dflash2Runner::init(Q4Engine& eng, Q4Dflash2& df2, std::string& err) {
    destroy();
    eng_owner_ = &eng;
    if (!eng.enable_taps(df2.capture_layers(), err)) { eng_owner_ = nullptr; return false; }
    if (!tree_.alloc()) { err = "q4_dflash2_runner: tree_.alloc failed"; destroy(); return false; }
    if (!suffix_.init(std::max(eng.opt.max_ctx, 32768), eng.stream())) { err = "q4_dflash2_runner: suffix_.init failed"; destroy(); return false; }
    if (cudaMalloc(&d_rb_, 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_rb_, 64 * sizeof(int32_t)) != cudaSuccess) {
        err = "q4_dflash2_runner: readback alloc failed";
        destroy();
        return false;
    }
    ready_ = true;
    return true;
}

void Q4Dflash2Runner::destroy() {
    if (eng_owner_) {
        eng_owner_->invalidate_tree_graphs();
        eng_owner_ = nullptr;
    }
    tree_.destroy();
    suffix_.destroy();
    if (d_rb_) { cudaFree(d_rb_); d_rb_ = nullptr; }
    if (h_rb_) { cudaFreeHost(h_rb_); h_rb_ = nullptr; }
    ready_ = false;
}

bool Q4Dflash2Runner::prefill(Q4Engine& eng, Q4Dflash2& df2, const int* prompt, int n_prompt, int& first_tok, double& prefill_ms, std::string& err) {
    if (!ready_) { err = "q4_dflash2_runner: not initialized"; return false; }
    if (n_prompt <= 0) { err = "q4_dflash2_runner: empty prompt"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    eng.reset();
    cudaStream_t st = eng.stream();
    df2.reset(st);
    suffix_.reset(st);

    const int chunk = std::max(1, eng.opt.max_tokens);
    int tok = 0;
    for (int off = 0; off < n_prompt; off += chunk) {
        const int nb = std::min(chunk, n_prompt - off);
        const bool last = (off + nb == n_prompt);
        if (off + nb < n_prompt) {
            eng.hint_next(prompt + off + nb, std::min(chunk, n_prompt - (off + nb)));
        }
        const int pos0 = eng.pos();
        if (!eng.forward(prompt + off, nb, last ? 1 : 0, nullptr, err, last ? &tok : nullptr)) return false;
        if (!df2.ingest_taps(eng.taps_dev(), nb, pos0, st, err)) return false;
        suffix_.ingest_host(prompt + off, nb, st);
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) { err = "q4_dflash2_runner: prefill sync failed"; return false; }
    first_tok = tok;
    prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Dflash2Runner::decode_greedy(Q4Engine& eng, Q4Dflash2& df2, int first_tok, int max_new,
                                    const std::vector<int>& stops, int tree_n, float draft_conf,
                                    std::vector<int>& out, Stats& stats, std::string& err,
                                    const std::function<bool(int)>& on_token,
                                    const std::function<bool()>& should_stop,
                                    bool* out_need_plain,
                                    int cli_tree_n) {
    if (out_need_plain) *out_need_plain = false;
    if (!ready_) { err = "q4_dflash2_runner: not initialized"; return false; }
    stats = Stats{};
    out.clear();
    if (max_new <= 0) return true;

    const int N_max = std::max(2, std::min(16, tree_n));
    const bool streaming = static_cast<bool>(on_token) || static_cast<bool>(should_stop);
    const bool use_cond = !streaming && !eng.has_ple() && bw::cond_loop_on(eng.opt.device);
    const bool adaptive = !use_cond && (N_max > 8) &&
                          (bw::adapt_tree_on(eng.opt.device) || r9700_adapt_n_on(eng.opt.device) ||
                           (mtp_tree_optin_on(eng.opt.device, cli_tree_n) && mtp_tree_adapt_on()));
    cudaStream_t st = eng.stream();
    auto is_stop = [&](int tok) -> bool {
        for (int s : stops) if (tok == s) return true;
        return false;
    };

    const auto t0 = std::chrono::steady_clock::now();
    out.push_back(first_tok);
    stats.tokens = 1;
    if (is_stop(first_tok) || max_new <= 1) {
        stats.ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Ingest first_tok into 8-way GPU suffix index (propose up to 63 tokens for Wide-32/64!).
    const int32_t ft32 = first_tok;
    suffix_.ingest_host_dyn(&ft32, 1, st);
    suffix_.propose_dev_dyn(gpu::BwGpuSuffixIndex::kMaxDraft, st);

    auto make_post_commit = [&](int cur_N) {
        return [&, cur_N](cudaStream_t s, std::string& perr) -> bool {
            suffix_.ingest_dev_keep(tree_.d_accepted_toks, tree_.d_keep, cur_N, s);
            suffix_.propose_dev_dyn(gpu::BwGpuSuffixIndex::kMaxDraft, s);
            if (!df2.record_round_dev(eng.taps_win_dev(), tree_.d_keep, eng.spec_dev().p0, tree_.d_next_anchor, cur_N, s, perr)) {
                return false;
            }
            gpu::bw_tree16_build_df2_dev(
                tree_, N_max, tree_.d_next_anchor,
                df2.d_b1_tok(), df2.d_b1_prob(), df2.d_b1_alt(), df2.d_b1_alt_prob(), df2.d_b1_alt2_0(),
                df2.chain_enabled() ? df2.d_b2_tok() : nullptr,
                df2.chain_enabled() ? df2.d_chain_active() : nullptr,
                suffix_.d_out_toks, suffix_.d_out_len, s, adaptive, draft_conf, suffix_.d_out_ctx_len);
            if (!use_cond) {
                k_q4_df2_pack_rb<<<1, 64, 0, s>>>(tree_.d_keep, tree_.d_next_anchor, tree_.d_accepted_toks,
                                                  tree_.d_tokens, tree_.d_parent, tree_.d_next_n,
                                                  suffix_.d_out_len, suffix_.d_out_ctx_len, d_rb_);
            }
            return true;
        };
    };

    if (use_cond) {
        if (!df2.draft_initial(first_tok, eng.pos(), st, err)) return false;
        gpu::bw_tree16_build_df2_dev(
            tree_, N_max, df2.d_anchor1_tok(),
            df2.d_b1_tok(), df2.d_b1_prob(), df2.d_b1_alt(), df2.d_b1_alt_prob(), df2.d_b1_alt2_0(),
            df2.chain_enabled() ? df2.d_b2_tok() : nullptr,
            df2.chain_enabled() ? df2.d_chain_active() : nullptr,
            suffix_.d_out_toks, suffix_.d_out_len, st, adaptive, draft_conf, suffix_.d_out_ctx_len);
        stats.used_cond_loop = true;
        auto post_commit = make_post_commit(N_max);
        while (static_cast<int>(out.size()) < max_new && eng.pos() + N_max <= eng.opt.max_ctx) {
            const int rem = max_new - static_cast<int>(out.size());
            std::vector<int> chunk_out;
            Q4Engine::CondLoopResult cres{};
            if (!eng.spec_run_cond_loop(tree_, N_max, rem, 16, stops.data(), static_cast<int>(stops.size()),
                                        post_commit, chunk_out, cres, err)) {
                return false;
            }
            stats.rounds += cres.n_rounds;
            for (int t : chunk_out) out.push_back(t);
            if (cres.hit_eos || cres.n_rounds == 0) break;
        }
        stats.tokens = static_cast<int>(out.size());
        stats.ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Hybrid Adaptive Tree8/Tree16 (DFlash2) + Wide-32/64 Linear Suffix Fast Path (100% greedy bit-exact!).
    const int wide_cap = eng.wide_window_max();
    int32_t suf_len = 0, suf_ctx = 0;
    int32_t h_suf[64] = {};
    bool h_suf_valid = false;
    bool tree_ready = false;
    int32_t h_ids[16] = {};
    int32_t h_par[16] = {};
    int cur_N = N_max;

    if (wide_cap >= 32) {
        cudaMemcpyAsync(&suf_len, suffix_.d_out_len, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(&suf_ctx, suffix_.d_out_ctx_len, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) { err = "q4_dflash2_runner: init suffix D2H failed"; return false; }
    }

    int prev_anchor = first_tok;
    while (static_cast<int>(out.size()) < max_new) {
        if (should_stop && should_stop()) break;
        const int rem = max_new - static_cast<int>(out.size());
        const bool use_wide = (wide_cap >= 32) && (suf_ctx >= 4) && (suf_len >= 20) &&
                              (rem >= 16) && (eng.pos() + 32 <= eng.opt.max_ctx);
        if (use_wide) {
            const int wide_N = (wide_cap >= 64 && suf_len >= 40 && rem >= 32 && eng.pos() + 64 <= eng.opt.max_ctx) ? 64 : 32;
            if (!h_suf_valid) {
                if (cudaMemcpyAsync(h_suf, suffix_.d_out_toks, static_cast<size_t>(wide_N - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    err = "q4_dflash2_runner: wide suffix toks D2H failed";
                    return false;
                }
            }
            int32_t wide_ids[64];
            wide_ids[0] = prev_anchor;
            for (int i = 1; i < wide_N; ++i) {
                wide_ids[i] = (i - 1 < suf_len) ? h_suf[i - 1] : prev_anchor;
            }
            const int pos0 = eng.pos();
            if (!eng.spec_launch(wide_ids, wide_N, err, false)) return false;
            int32_t h_keep = 1;
            int32_t h_am[64] = {};
            cudaError_t ce = cudaMemcpyAsync(&h_keep, eng.spec_dev().keep, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_am, eng.spec_dev().am, static_cast<size_t>(wide_N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
            if (ce != cudaSuccess) {
                err = std::string("q4_dflash2_runner: wide round D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
            const int keep = std::max(1, std::min(wide_N, static_cast<int>(h_keep)));
            eng.spec_finish(keep);

            ++stats.rounds;
            if (keep > stats.max_accept) stats.max_accept = keep;
            bool stopped = false;
            for (int i = 0; i < keep && static_cast<int>(out.size()) < max_new; ++i) {
                out.push_back(h_am[i]);
                if (on_token && !on_token(h_am[i])) { stopped = true; break; }
                if (is_stop(h_am[i])) { stopped = true; break; }
            }
            prev_anchor = h_am[keep - 1];
            // Keep DFlash2 KV ring 100% up-to-date so fallback to DFlash2 or multi-turn RESUME is lossless!
            if (!df2.ingest_taps(eng.taps_dev(), keep, pos0, st, err)) return false;
            suffix_.ingest_host_dyn(h_am, keep, st);
            if (stopped || static_cast<int>(out.size()) >= max_new) break;
            if (should_stop && should_stop()) break;

            suffix_.propose_dev_dyn(gpu::BwGpuSuffixIndex::kMaxDraft, st);
            if (cudaMemcpyAsync(&suf_len, suffix_.d_out_len, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(&suf_ctx, suffix_.d_out_ctx_len, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(h_suf, suffix_.d_out_toks, static_cast<size_t>(gpu::BwGpuSuffixIndex::kMaxDraft) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "q4_dflash2_runner: wide re-propose D2H failed";
                return false;
            }
            h_suf_valid = true;
            tree_ready = false;
            continue;
        }

        if (!tree_ready) {
            if (!df2.draft_initial(prev_anchor, eng.pos(), st, err)) return false;
            gpu::bw_tree16_build_df2_dev(
                tree_, N_max, df2.d_anchor1_tok(),
                df2.d_b1_tok(), df2.d_b1_prob(), df2.d_b1_alt(), df2.d_b1_alt_prob(), df2.d_b1_alt2_0(),
                df2.chain_enabled() ? df2.d_b2_tok() : nullptr,
                df2.chain_enabled() ? df2.d_chain_active() : nullptr,
                suffix_.d_out_toks, suffix_.d_out_len, st, adaptive, draft_conf, suffix_.d_out_ctx_len);
            int32_t h_cur_n = N_max;
            cudaMemcpyAsync(h_ids, tree_.d_tokens, static_cast<size_t>(N_max) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_par, tree_.d_parent, static_cast<size_t>(N_max) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (tree_.d_next_n) cudaMemcpyAsync(&h_cur_n, tree_.d_next_n, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) { err = "q4_dflash2_runner: init tree D2H failed"; return false; }
            cur_N = std::max(2, std::min(N_max, static_cast<int>(h_cur_n)));
            tree_ready = true;
        }
        if (eng.pos() + cur_N > eng.opt.max_ctx) {
            if (out_need_plain) *out_need_plain = true;
            break;
        }

        auto post_commit = make_post_commit(cur_N);
        if (!eng.spec_launch_tree(tree_, cur_N, h_ids, h_par, post_commit, err, 0)) return false;
        if (cudaMemcpyAsync(h_rb_, d_rb_, 53 * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            err = "q4_dflash2_runner: round D2H failed";
            return false;
        }
        const int keep     = std::max(1, std::min(cur_N, static_cast<int>(h_rb_[0])));
        const int next_anc = h_rb_[1];
        const int32_t* acc = h_rb_ + 2;
        int32_t fed[16];
        fed[0] = prev_anchor;
        for (int i = 1; i < keep; ++i) fed[i] = acc[i - 1];
        eng.spec_tree_finish(keep, fed);

        ++stats.rounds;
        if (keep > stats.max_accept) stats.max_accept = keep;
        bool stopped = false;
        for (int i = 0; i < keep && static_cast<int>(out.size()) < max_new; ++i) {
            out.push_back(acc[i]);
            if (on_token && !on_token(acc[i])) { stopped = true; break; }
            if (is_stop(acc[i])) { stopped = true; break; }
        }
        if (stopped) break;
        if (should_stop && should_stop()) break;
        prev_anchor = next_anc;
        cur_N = std::max(2, std::min(N_max, static_cast<int>(h_rb_[50])));
        suf_len = h_rb_[51];
        suf_ctx = h_rb_[52];
        h_suf_valid = false;
        std::memcpy(h_ids, h_rb_ + 18, static_cast<size_t>(cur_N) * sizeof(int32_t));
        std::memcpy(h_par, h_rb_ + 34, static_cast<size_t>(cur_N) * sizeof(int32_t));
    }
    stats.tokens = static_cast<int>(out.size());
    stats.ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Dflash2Runner::decode_sampled(Q4Engine& eng, Q4Dflash2& df2, std::vector<int>& seq, int& made, int limit,
                                     const SpecSampling& sp, std::mt19937_64& rng, int tree_n, float draft_conf,
                                     const std::function<bool(int)>& on_token,
                                     const std::function<bool()>& should_stop,
                                     Stats& stats, bool& out_need_plain, std::string& err,
                                     int cli_tree_n) {
    out_need_plain = false;
    stats = Stats{};
    if (!ready_) { err = "q4_dflash2_runner: not initialized"; return false; }
    if (made >= limit || seq.empty()) return true;

    const int V = eng.vocab();
    const bool use_tree_sample = mtp_tree_optin_on(eng.opt.device, cli_tree_n) && eng.window_ok(std::min({16, tree_n, eng.opt.logits_rows}));
    const int N_max = std::max(2, std::min({use_tree_sample ? 16 : 8, tree_n, eng.opt.logits_rows}));
    if (!eng.window_ok(N_max)) { out_need_plain = true; return true; }

    const auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = eng.stream();
    const int32_t ft32 = seq.back();
    suffix_.ingest_host_dyn(&ft32, 1, st);

    if (use_tree_sample) {
        // Lossless multi-child DFlash2 + Runner-Up Forks + GPU SuffixIndex tree sampling (N <= 16).
        const bool adaptive = (N_max > 8) && mtp_tree_adapt_on();
        suffix_.propose_dev_dyn(gpu::BwGpuSuffixIndex::kMaxDraft, st);
        std::vector<float> win_lg(static_cast<size_t>(N_max) * static_cast<size_t>(V));
        std::vector<float> copy;
        std::vector<int> scratch, hist;
        int32_t h_ids[16] = {}, h_par[16] = {};
        int32_t h_slots[16] = {}, h_acc[16] = {};
        int cur_N = N_max;
        bool tree_ready = false;

        while (made < limit) {
            if (should_stop && should_stop()) break;
            if (eng.pos() + 2 > eng.opt.max_ctx || limit - made < 2) {
                out_need_plain = true;
                break;
            }
            const int room = std::min({N_max, limit - made, eng.opt.max_ctx - eng.pos()});
            if (!tree_ready || cur_N > room) {
                const int build_max = std::min(N_max, room);
                if (!df2.draft_initial(seq.back(), eng.pos(), st, err)) return false;
                gpu::bw_tree16_build_df2_dev(
                    tree_, build_max, df2.d_anchor1_tok(),
                    df2.d_b1_tok(), df2.d_b1_prob(), df2.d_b1_alt(), df2.d_b1_alt_prob(), df2.d_b1_alt2_0(),
                    df2.chain_enabled() ? df2.d_b2_tok() : nullptr,
                    df2.chain_enabled() ? df2.d_chain_active() : nullptr,
                    suffix_.d_out_toks, suffix_.d_out_len, st, adaptive, draft_conf, suffix_.d_out_ctx_len);
                int32_t h_cur_n = build_max;
                cudaMemcpyAsync(h_ids, tree_.d_tokens, static_cast<size_t>(build_max) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_par, tree_.d_parent, static_cast<size_t>(build_max) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                if (tree_.d_next_n) cudaMemcpyAsync(&h_cur_n, tree_.d_next_n, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) { err = "q4_dflash2_runner: sampled tree init D2H failed"; return false; }
                cur_N = std::max(2, std::min(build_max, static_cast<int>(h_cur_n)));
                while (cur_N > 2 && !eng.window_ok(cur_N)) --cur_N;
                tree_ready = true;
            }
            if (!eng.spec_launch_tree(tree_, cur_N, eng.has_ple() ? h_ids : nullptr, eng.has_ple() ? h_par : nullptr, nullptr, err, 1, true)) {
                return false;
            }
            if (!eng.spec_logits(win_lg.data(), cur_N, err)) return false;
            int keep = 1;
            spec_accept_tree_sampled_host(win_lg.data(), cur_N, V, h_ids, h_par, sp, seq, rng,
                                          copy, scratch, hist, keep, h_slots, h_acc);
            keep = std::max(1, std::min(cur_N, keep));
            const int next_build_max = std::min(N_max, std::max(2, std::min(limit - made - keep, eng.opt.max_ctx - eng.pos() - keep)));
            auto post_commit = [&](cudaStream_t cs, std::string& perr) -> bool {
                suffix_.ingest_dev_keep(tree_.d_accepted_toks, tree_.d_keep, cur_N, cs);
                suffix_.propose_dev_dyn(gpu::BwGpuSuffixIndex::kMaxDraft, cs);
                if (!df2.record_round_dev(eng.taps_win_dev(), tree_.d_keep, eng.spec_dev().p0, tree_.d_next_anchor, cur_N, cs, perr)) {
                    return false;
                }
                gpu::bw_tree16_build_df2_dev(
                    tree_, N_max, tree_.d_next_anchor,
                    df2.d_b1_tok(), df2.d_b1_prob(), df2.d_b1_alt(), df2.d_b1_alt_prob(), df2.d_b1_alt2_0(),
                    df2.chain_enabled() ? df2.d_b2_tok() : nullptr,
                    df2.chain_enabled() ? df2.d_chain_active() : nullptr,
                    suffix_.d_out_toks, suffix_.d_out_len, cs, adaptive, draft_conf, suffix_.d_out_ctx_len);
                k_q4_df2_pack_rb<<<1, 64, 0, cs>>>(tree_.d_keep, tree_.d_next_anchor, tree_.d_accepted_toks,
                                                   tree_.d_tokens, tree_.d_parent, tree_.d_next_n,
                                                   suffix_.d_out_len, suffix_.d_out_ctx_len, d_rb_);
                return true;
            };
            if (!eng.spec_commit_tree(tree_, cur_N, keep, h_slots, h_acc, post_commit, err, 1)) return false;
            if (cudaMemcpyAsync(h_rb_, d_rb_, 53 * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "q4_dflash2_runner: sampled tree round D2H failed";
                return false;
            }
            int32_t fed[16];
            q4_tree_fed_tokens(seq.back(), h_acc, keep, fed);
            eng.spec_tree_finish(keep, fed);

            ++stats.rounds;
            stats.tokens += keep;
            if (keep > stats.max_accept) stats.max_accept = keep;
            bool stopped = false;
            for (int j = 0; j < keep; ++j) {
                seq.push_back(h_acc[j]);
                ++made;
                if (on_token && !on_token(h_acc[j])) { stopped = true; break; }
                if (made >= limit) { stopped = true; break; }
            }
            if (stopped) break;
            cur_N = std::max(2, std::min(N_max, static_cast<int>(h_rb_[50])));
            if (cur_N <= next_build_max) {
                std::memcpy(h_ids, h_rb_ + 18, static_cast<size_t>(cur_N) * sizeof(int32_t));
                std::memcpy(h_par, h_rb_ + 34, static_cast<size_t>(cur_N) * sizeof(int32_t));
                tree_ready = true;
            } else {
                tree_ready = false;
            }
        }
        stats.ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    static const bool gpu_sample_on = strata::core::q4_arch_flag("STRATA_Q4_SPEC_GPU");
    const bool use_gpu_sample = gpu_sample_on && N_max <= gpu::SpecGpuSamplerWs::kMaxN;
    std::vector<float> win_lg, copy;
    if (!use_gpu_sample) win_lg.resize(static_cast<size_t>(N_max) * static_cast<size_t>(V));
    std::vector<int> scratch, hist;
    std::vector<gpu::SpecPenEntry> pen_host;
    gpu::SpecGpuSamplerWs gpu_ws;
    struct WsGuard { gpu::SpecGpuSamplerWs& w; ~WsGuard() { w.release(); } } ws_guard{gpu_ws};
    int32_t h_tok[8] = {};
    float h_prob[8] = {};
    int win[16] = {};

    while (made < limit) {
        if (should_stop && should_stop()) break;
        if (eng.pos() + 2 > eng.opt.max_ctx || limit - made < 2) {
            out_need_plain = true;
            break;
        }
        const int room = std::min({N_max, limit - made, eng.opt.max_ctx - eng.pos()});
        if (!df2.draft_initial(seq.back(), eng.pos(), st, err)) return false;
        const int max_nd = std::max(1, std::min(df2.ndraft(), room - 1));
        if (cudaMemcpyAsync(h_tok, df2.d_b1_tok(), static_cast<size_t>(max_nd) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_prob, df2.d_b1_prob(), static_cast<size_t>(max_nd) * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            err = "q4_dflash2_runner: sampled draft D2H failed";
            return false;
        }
        int nd = max_nd;
        if (draft_conf > 0.0f) {
            float cum = 1.0f;
            int keep_d = 0;
            while (keep_d < max_nd && cum * h_prob[keep_d] >= draft_conf) {
                cum *= h_prob[keep_d++];
            }
            nd = std::max(1, keep_d);
        }
        while (nd > 1 && !eng.window_ok(nd + 1)) --nd;
        if (!eng.window_ok(nd + 1)) { out_need_plain = true; break; }

        const int N = nd + 1;
        win[0] = seq.back();
        for (int j = 0; j < nd; ++j) win[1 + j] = h_tok[j];

        const int pos0 = eng.pos();
        int keep = 1, next_tok = -1;
        if (use_gpu_sample) {
            double u_rand[32] = {};
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            for (int j = 0; j < nd; ++j) u_rand[j] = udist(rng);
            for (int j = 0; j <= nd; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = udist(rng);
            if (!eng.spec_launch(win, N, err, true)) return false;
            if (!gpu::spec_sample_window_gpu(gpu_ws, eng.logits_dev(), V, N, win,
                                             sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                                             sp.has_penalty(), sp.pen_repeat, sp.pen_freq, sp.pen_present, sp.pen_last_n, sp.pen_from,
                                             seq, scratch, pen_host, u_rand, eng.keep_dev(), eng.argmax_dev(), st)) {
                err = "q4_dflash2_runner: spec_sample_window_gpu failed";
                return false;
            }
            if (!eng.spec_commit_dev(err)) return false;
            int32_t h_keep_am[17] = {};
            if (cudaMemcpyAsync(&h_keep_am[0], eng.keep_dev(), sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(&h_keep_am[1], eng.argmax_dev(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "q4_dflash2_runner: spec_sample D2H failed";
                return false;
            }
            keep = h_keep_am[0];
            if (keep < 1 || keep > N) { err = "q4_dflash2_runner: bad accepted count " + std::to_string(keep); return false; }
            next_tok = h_keep_am[keep];
        } else {
            if (!eng.spec_launch(win, N, err, true)) return false;
            if (!eng.spec_logits(win_lg.data(), N, err)) return false;
            spec_accept_sampled_host(win_lg.data(), N, V, win, sp, seq, rng, copy, scratch, hist, keep, next_tok);
            if (!eng.spec_commit_keep(keep, next_tok, err)) return false;
        }
        eng.spec_finish(keep);
        if (!df2.ingest_taps(eng.taps_dev(), keep, pos0, st, err)) return false;

        int32_t emitted[16] = {};
        for (int j = 1; j <= keep; ++j) emitted[j - 1] = (j < keep) ? win[j] : next_tok;
        suffix_.ingest_host_dyn(emitted, keep, st);

        ++stats.rounds;
        stats.tokens += keep;
        if (keep > stats.max_accept) stats.max_accept = keep;
        bool stopped = false;
        for (int j = 0; j < keep; ++j) {
            const int t = emitted[j];
            seq.push_back(t);
            ++made;
            if (on_token && !on_token(t)) { stopped = true; break; }
            if (made >= limit) { stopped = true; break; }
        }
        if (stopped) break;
    }
    stats.ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite

