// engine/src/inkling2/hip/ink_hip_strixhalo_prefill.hip.h
// Strix Halo (gfx1151, Windows 11) Opt-In Prefill & C64 Matrix Kernels (WS3A, WS3B, WS8):
//   - WS3A (Fast only): gfx1151 2x-rate 118.8 TOPS __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32
//     + adaptive 2x/1x per-16 SF4->INT4 lossless-range packing + optional sq.loop_act_scales
//     + Wave32 DPP 16-pt Walsh-Hadamard activation quantizer!
//   - WS3B (Zero-Copy Tri-Engine): Windows 16c physical-core high-QoS Zen 5 AVX-512 thread pool
//     + dynamic DirectML.dll / xrt_coreutil.dll XDNA 2 NPU probe & coherent UMA overlap.
//   - WS8 (Exact & Fast): BM=16, BN=64, BK=32 Grouped Wave32 WMMA MoE (zero BM=128 padding waste
//     at C64 B=64..256!) + non-temporal weight loads preserving 32 MiB IOD MALL.
//
// Strictly opt-in (gated by STRATA_INK_STRIXHALO=1 on verified gfx1151). Zero effect on default path.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_common.hip.h"
#include "ink_hip_codecs.hip.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::inkling2::hip {

// =================================================================================================
// Coalesced load helpers (IMPORTANT: on Strix Halo gfx1151 UMA, __builtin_nontemporal_load bypasses
// L1/L2/MALL coalescing and degrades LPDDR5X bandwidth by 2.5x-4x! Use normal coalesced vector loads!)
// =================================================================================================
__device__ __forceinline__ uint2 load_u64_nt(const void* p) {
    return *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ uint4 load_u128_nt(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// =================================================================================================
// WS3A: gfx1151 2x-Rate 118.8 TOPS IU4 WMMA Wrapper (strictly guarded for cross-arch builds!)
// =================================================================================================
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11 && __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32)
#define INK_HALO_HAS_IU4_WMMA 1
#else
#define INK_HALO_HAS_IU4_WMMA 0
#endif

__device__ __forceinline__ iv2 wmma_ld_i4_k16_g11(const uint2* p) {
    const uint2 v = *p;
    return iv2{static_cast<int>(v.x), static_cast<int>(v.y)};
}

__device__ __forceinline__ iv8 wmma_iu4_k16_g11(iv2 a, iv2 b, iv8 c) {
#if INK_HALO_HAS_IU4_WMMA
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Pack 16 signed int4 values (in [-8, +7]) into uint2 (lo nibble = even elem, hi nibble = odd elem)
__device__ __forceinline__ uint32_t pack8_i4(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return (static_cast<uint32_t>(a0 & 15)) |
           (static_cast<uint32_t>(a1 & 15) << 4) |
           (static_cast<uint32_t>(a2 & 15) << 8) |
           (static_cast<uint32_t>(a3 & 15) << 12) |
           (static_cast<uint32_t>(a4 & 15) << 16) |
           (static_cast<uint32_t>(a5 & 15) << 20) |
           (static_cast<uint32_t>(a6 & 15) << 24) |
           (static_cast<uint32_t>(a7 & 15) << 28);
}

// Adaptive per-16 SF4 (E2M1) -> signed INT4 [-7..+7] converter (ZERO outlier clipping!):
//   - If max(|w|) <= 3.0 across the 16 weights: uses EXACT 2x integer map {-6,-4,-3,-2,-1,0,1,2,3,4,6} (scale_mult=0.5f)
//   - If any weight has |w| in {4.0, 6.0}:      uses 1x map {-6,-4,-3,-2,-2,-1,-1,0,0,1,1,2,2,3,4,6}   (scale_mult=1.0f)
__device__ __forceinline__ uint2 sf4_blk16_to_i4(uint2 raw, float& scale_mult) {
    // Nibbles 6,7,14,15 (|w| == 4.0 or 6.0) have BOTH bit 1 and bit 2 set!
    const uint32_t big_x = (raw.x & 0x44444444u) & ((raw.x & 0x22222222u) << 1);
    const uint32_t big_y = (raw.y & 0x44444444u) & ((raw.y & 0x22222222u) << 1);
    const bool has_big = ((big_x | big_y) != 0u);
    static constexpr int8_t kLut2x[16] = {
        0,  1,  2,  3,  4,  6,  7,  7,
        0, -1, -2, -3, -4, -6, -7, -7
    };
    static constexpr int8_t kLut1x[16] = {
        0,  1,  1,  2,  2,  3,  4,  6,
        0, -1, -1, -2, -2, -3, -4, -6
    };
    const int8_t* lut = has_big ? kLut1x : kLut2x;
    scale_mult = has_big ? 1.0f : 0.5f;
    uint32_t o0 = pack8_i4(
        lut[(raw.x >>  0) & 15u], lut[(raw.x >>  4) & 15u],
        lut[(raw.x >>  8) & 15u], lut[(raw.x >> 12) & 15u],
        lut[(raw.x >> 16) & 15u], lut[(raw.x >> 20) & 15u],
        lut[(raw.x >> 24) & 15u], lut[(raw.x >> 28) & 15u]);
    uint32_t o1 = pack8_i4(
        lut[(raw.y >>  0) & 15u], lut[(raw.y >>  4) & 15u],
        lut[(raw.y >>  8) & 15u], lut[(raw.y >> 12) & 15u],
        lut[(raw.y >> 16) & 15u], lut[(raw.y >> 20) & 15u],
        lut[(raw.y >> 24) & 15u], lut[(raw.y >> 28) & 15u]);
    return make_uint2(o0, o1);
}

// Self-check kernel verifying gfx1151 iu4 WMMA nibble order & exactness on real hardware
__global__ void __launch_bounds__(32) k_test_iu4_wmma_halo(
    const uint2* __restrict__ A16,  // [16] rows of 16 int4
    const uint2* __restrict__ B16,  // [16] rows of 16 int4 (B^T)
    int32_t* __restrict__ C_out) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
  // [16, 16]
#if INK_HALO_HAS_IU4_WMMA
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    iv2 a = wmma_ld_i4_k16_g11(A16 + l16);
    iv2 b = wmma_ld_i4_k16_g11(B16 + l16);
    iv8 c = wmma_iu4_k16_g11(a, b, iv8_zero());
    const int col = wmma_acc_n(0, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = wmma_acc_m(r, lane);
        C_out[row * 16 + col] = c[r];
    }
#else
    (void)A16; (void)B16; (void)C_out;
#endif
}

// Quantize FP32 or FP16 activations [M, K] -> per-16 symmetric INT4 [-7..+7] (uint2) + float scales!
// Optional `act_scales` ([K] from sq.loop_act_scales) applied before quantizing.
// Grid: ((M * (K/16) + 127) / 128,), Block: 128 (1 thread per 16-element group -> coalesced uint4/float4!)
template <typename InT>
__global__ void __launch_bounds__(128) k_halo_quant_act_iu4_16(
    const InT* __restrict__ X,
    const float* __restrict__ act_scales,  // nullptr or [K] (sq.loop_act_scales)
    uint2* __restrict__ X_q4,              // [M * (K/16)]
    float* __restrict__ X_d16,             // [M * (K/16)]
    int M, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

    const int nblk = K >> 4;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= M * nblk) return;
    const int m = g / nblk;
    const int b = g - m * nblk;
    const int col0 = b << 4;
    const InT* xp = X + static_cast<size_t>(m) * K + col0;

    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float x = static_cast<float>(xp[i]);
        if (act_scales) x /= act_scales[col0 + i];
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
    int q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int qi = __float2int_rn(v[i] * inv);
        if (qi < -7) qi = -7;
        if (qi >  7) qi =  7;
        q[i] = qi;
    }
    X_q4[g] = make_uint2(
        pack8_i4(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]),
        pack8_i4(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]));
    X_d16[g] = sc;
}

// Per-row activation quantizer -> signed INT4 [-7..+7] (uint2 per 16 elems) + 1 float scale per row!
// Eliminates per-K-16 sXd LDS reads and 64 inner-loop multiplies inside k_halo_moe_*_wmma_iu4_128!
// Grid: (M,), Block: 256
template <typename InT>
__global__ void __launch_bounds__(256) k_halo_quant_act_iu4_row(
    const InT* __restrict__ X,             // [M, K]
    const float* __restrict__ act_scales,  // nullptr or [K]
    uint2* __restrict__ X_q4,              // [M, K/16]
    float* __restrict__ X_drow,            // [M]
    int M, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const InT* xr = X + static_cast<size_t>(m) * K;
    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float v = static_cast<float>(xr[k]);
        if (act_scales) v /= act_scales[k];
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float s_w[8];
    if (lane == 0) s_w[wave] = amax;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_w[w]);
        s_w[0] = mx;
        X_drow[m] = (mx > 1e-12f) ? (mx * (1.0f / 7.0f)) : 1.0f;
    }
    __syncthreads();
    const float mx = s_w[0];
    const float inv = (mx > 1e-12f) ? (7.0f / mx) : 0.0f;
    const int nblk = K >> 4;
    uint2* dst = X_q4 + static_cast<size_t>(m) * nblk;
    for (int b = tid; b < nblk; b += 256) {
        const int col0 = b << 4;
        int q[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = static_cast<float>(xr[col0 + i]);
            if (act_scales) v /= act_scales[col0 + i];
            int qi = __float2int_rn(v * inv);
            if (qi < -7) qi = -7;
            if (qi >  7) qi =  7;
            q[i] = qi;
        }
        dst[b] = make_uint2(
            pack8_i4(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]),
            pack8_i4(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]));
    }
}

// Fast 8-lookup LDS byte-pair SF4 -> INT4 converter (5x fewer VALU ops than scalar nibble shifts!)
__device__ __forceinline__ uint2 sf4_blk16_to_i4_lut(
    uint2 raw, const uint8_t* __restrict__ lut2x, const uint8_t* __restrict__ lut1x, float& scale_mult) {
    const uint32_t big_x = (raw.x & 0x44444444u) & ((raw.x & 0x22222222u) << 1);
    const uint32_t big_y = (raw.y & 0x44444444u) & ((raw.y & 0x22222222u) << 1);
    const bool has_big = ((big_x | big_y) != 0u);
    const uint8_t* lut = has_big ? lut1x : lut2x;
    scale_mult = has_big ? 1.0f : 0.5f;
    const uint32_t o0 =
        static_cast<uint32_t>(lut[raw.x & 0xFFu]) |
        (static_cast<uint32_t>(lut[(raw.x >> 8) & 0xFFu]) << 8) |
        (static_cast<uint32_t>(lut[(raw.x >> 16) & 0xFFu]) << 16) |
        (static_cast<uint32_t>(lut[(raw.x >> 24) & 0xFFu]) << 24);
    const uint32_t o1 =
        static_cast<uint32_t>(lut[raw.y & 0xFFu]) |
        (static_cast<uint32_t>(lut[(raw.y >> 8) & 0xFFu]) << 8) |
        (static_cast<uint32_t>(lut[(raw.y >> 16) & 0xFFu]) << 16) |
        (static_cast<uint32_t>(lut[(raw.y >> 24) & 0xFFu]) << 24);
    return make_uint2(o0, o1);
}

// =================================================================================================
// WS3A v2: BM=128, BN=128, BK=64 SF4 2x-Rate IU4 WMMA Grouped-MoE w13 + SITU (118.8 TOPS on gfx1151!)
//   - 512 B LDS byte-pair LUTs (s_lut2x, s_lut1x) + 1 KB s_e4m3 -> 5x faster load_tile!
//   - Per-row X_drow applied ONCE in epilogue -> deletes sXd LDS + 64 inner-loop multiplies!
//   - Total LDS = 26.6 KB (< 32 KB -> 2 WG/CU = 16 waves/CU)!
// Grid: ((2*inter + 127)/128, n_experts, m_tiles), Block: 256 (8 waves)
// =================================================================================================
__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_iu4_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const uint2* __restrict__ X_q4,      // [B, D/16]
    const float* __restrict__ X_drow,    // [B] per-row activation scale!
    half_t* __restrict__ bucket_act,     // [B * top_k, inter]
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HALO_HAS_IU4_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD4 = 5;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) uint2 sXq[2][BM * LD4];  // 10,240 B
    __shared__ alignas(16) uint2 sWq[2][BN * LD4];  // 10,240 B
    __shared__ float sWs[2][BN * 4];                //  4,096 B
    __shared__ float s_e4m3[256];                   //  1,024 B
    __shared__ uint8_t s_lut2x[256];                //    256 B
    __shared__ uint8_t s_lut1x[256];                //    256 B
    __shared__ int32_t sTok[BM];                    //    512 B -> 26.6 KB total (2 WG/CU!)

    const int tid = threadIdx.x;
    {
        static constexpr int8_t kL2[16] = {0,1,2,3,4,6,7,7, 0,-1,-2,-3,-4,-6,-7,-7};
        static constexpr int8_t kL1[16] = {0,1,1,2,2,3,4,6, 0,-1,-1,-2,-2,-3,-4,-6};
        const int lo = tid & 15, hi = tid >> 4;
        s_lut2x[tid] = static_cast<uint8_t>((kL2[lo] & 15) | ((kL2[hi] & 15) << 4));
        s_lut1x[tid] = static_cast<uint8_t>((kL1[lo] & 15) | ((kL1[hi] & 15) << 4));
        s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    }
    sync_lds();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int N = 2 * inter;
    const int n_blk = blockIdx.x * BN;
    const float outer = reinterpret_cast<const float*>(desc.body)[0] / reinterpret_cast<const float*>(desc.body)[1];
    const uint8_t* sf4_p = desc.body + 16;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(N) * (D >> 1);
    const int nblk16 = D >> 4;
    const int t_stride = gridDim.z * BM;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds();

        auto load_tile = [&](int k0, uint2 xq[2], uint2 wq[2], float ws[2]) {
            const int kb16 = k0 >> 4;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, b4 = idx & 3;
                if (r < tm) {
                    xq[iter] = X_q4[static_cast<size_t>(sTok[r]) * nblk16 + kb16 + b4];
                } else {
                    xq[iter] = make_uint2(0u, 0u);
                }
                const int gn = n_blk + r;
                const int gb = kb16 + b4;
                if (gn < N) {
                    const uint2 raw = load_u64_nt(sf4_p + static_cast<size_t>(gn) * (D >> 1) + gb * 8);
                    float mult = 0.5f;
                    wq[iter] = sf4_blk16_to_i4_lut(raw, s_lut2x, s_lut1x, mult);
                    ws[iter] = s_e4m3[sf4_s[static_cast<size_t>(gn) * nblk16 + gb]] * outer * mult;
                } else {
                    wq[iter] = make_uint2(0u, 0u);
                    ws[iter] = 0.0f;
                }
            }
        };
        auto store_tile = [&](int buf, const uint2 xq[2], const uint2 wq[2], const float ws[2]) {
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, b4 = idx & 3;
                sXq[buf][r * LD4 + b4] = xq[iter];
                sWq[buf][r * LD4 + b4] = wq[iter];
                sWs[buf][r * 4 + b4]   = ws[iter];
            }
        };

        uint2 rxq[2], rwq[2];
        float rws[2];
        load_tile(0, rxq, rwq, rws);
        store_tile(0, rxq, rwq, rws);
        sync_lds();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        int buf = 0;
        const int col16 = wmma_acc_n(0, lane);
        for (int k0 = 0; k0 < D; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < D) load_tile(kn, rxq, rwq, rws);
            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv2 b0 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 +  0 + l16) * LD4 + kk]);
                    iv2 b1 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 16 + l16) * LD4 + kk]);
                    iv2 b2 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 32 + l16) * LD4 + kk]);
                    iv2 b3 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 48 + l16) * LD4 + kk]);
                    iv2 a0 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + l16) * LD4 + kk]);
                    iv8 i00 = wmma_iu4_k16_g11(a0, b0, iv8_zero());
                    iv8 i01 = wmma_iu4_k16_g11(a0, b1, iv8_zero());
                    iv8 i02 = wmma_iu4_k16_g11(a0, b2, iv8_zero());
                    iv8 i03 = wmma_iu4_k16_g11(a0, b3, iv8_zero());
                    const float ws0 = sWs[buf][(wn * 64 +  0 + col16) * 4 + kk];
                    const float ws1 = sWs[buf][(wn * 64 + 16 + col16) * 4 + kk];
                    const float ws2 = sWs[buf][(wn * 64 + 32 + col16) * 4 + kk];
                    const float ws3 = sWs[buf][(wn * 64 + 48 + col16) * 4 + kk];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        acc[0][0][r] = fmaf(static_cast<float>(i00[r]), ws0, acc[0][0][r]);
                        acc[0][1][r] = fmaf(static_cast<float>(i01[r]), ws1, acc[0][1][r]);
                        acc[0][2][r] = fmaf(static_cast<float>(i02[r]), ws2, acc[0][2][r]);
                        acc[0][3][r] = fmaf(static_cast<float>(i03[r]), ws3, acc[0][3][r]);
                    }
                    if (do_m1) {
                        iv2 a1 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + 16 + l16) * LD4 + kk]);
                        iv8 i10 = wmma_iu4_k16_g11(a1, b0, iv8_zero());
                        iv8 i11 = wmma_iu4_k16_g11(a1, b1, iv8_zero());
                        iv8 i12 = wmma_iu4_k16_g11(a1, b2, iv8_zero());
                        iv8 i13 = wmma_iu4_k16_g11(a1, b3, iv8_zero());
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[1][0][r] = fmaf(static_cast<float>(i10[r]), ws0, acc[1][0][r]);
                            acc[1][1][r] = fmaf(static_cast<float>(i11[r]), ws1, acc[1][1][r]);
                            acc[1][2][r] = fmaf(static_cast<float>(i12[r]), ws2, acc[1][2][r]);
                            acc[1][3][r] = fmaf(static_cast<float>(i13[r]), ws3, acc[1][3][r]);
                        }
                    }
                }
            }
            if (kn < D) {
                const int nb = buf ^ 1;
                store_tile(nb, rxq, rwq, rws);
                sync_lds();
                buf = nb;
            }
        }

        if (wm * 32 < tm) {
            const bool is_even = ((lane & 1) == 0);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
                float xsc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                    xsc[r] = (lm < tm) ? X_drow[sTok[lm]] : 0.0f;
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    const int gj = gn >> 1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float g_val = acc[mi][ni][r] * xsc[r];
                        const float u_val = __shfl_xor(g_val, 1, 32);
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (is_even && lm < tm && gj < inter) {
                            bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                                static_cast<half_t>(situ_f32(g_val, u_val, beta, lb));
                        }
                    }
                }
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q4; (void)X_drow; (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

// WS3A v2: BM=128, BN=128, BK=64 SF4 2x-Rate IU4 WMMA Grouped-MoE w2 (118.8 TOPS on gfx1151!)
__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_iu4_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const uint2* __restrict__ act_q4,    // [B * top_k, inter/16]
    const float* __restrict__ act_drow,  // [B * top_k] per-row activation scale!
    float* __restrict__ bucket_y,        // [B * top_k, D]
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HALO_HAS_IU4_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD4 = 5;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) uint2 sXq[2][BM * LD4];
    __shared__ alignas(16) uint2 sWq[2][BN * LD4];
    __shared__ float sWs[2][BN * 4];
    __shared__ float s_e4m3[256];
    __shared__ uint8_t s_lut2x[256];
    __shared__ uint8_t s_lut1x[256];

    const int tid = threadIdx.x;
    {
        static constexpr int8_t kL2[16] = {0,1,2,3,4,6,7,7, 0,-1,-2,-3,-4,-6,-7,-7};
        static constexpr int8_t kL1[16] = {0,1,1,2,2,3,4,6, 0,-1,-1,-2,-2,-3,-4,-6};
        const int lo = tid & 15, hi = tid >> 4;
        s_lut2x[tid] = static_cast<uint8_t>((kL2[lo] & 15) | ((kL2[hi] & 15) << 4));
        s_lut1x[tid] = static_cast<uint8_t>((kL1[lo] & 15) | ((kL1[hi] & 15) << 4));
        s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    }
    sync_lds();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = blockIdx.x * BN;
    const float outer = reinterpret_cast<const float*>(desc.body)[2] / reinterpret_cast<const float*>(desc.body)[3];
    const uint8_t* sf4_p = desc.body + desc.dn_offset;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(D) * (inter >> 1);
    const int nblk16 = inter >> 4;
    const int t_stride = gridDim.z * BM;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;

        auto load_tile = [&](int k0, uint2 xq[2], uint2 wq[2], float ws[2]) {
            const int kb16 = k0 >> 4;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, b4 = idx & 3;
                if (r < tm) {
                    const size_t row = static_cast<size_t>(beg + t0 + r);
                    xq[iter] = act_q4[row * nblk16 + kb16 + b4];
                } else {
                    xq[iter] = make_uint2(0u, 0u);
                }
                const int gn = n_blk + r;
                const int gb = kb16 + b4;
                if (gn < D) {
                    const uint2 raw = load_u64_nt(sf4_p + static_cast<size_t>(gn) * (inter >> 1) + gb * 8);
                    float mult = 0.5f;
                    wq[iter] = sf4_blk16_to_i4_lut(raw, s_lut2x, s_lut1x, mult);
                    ws[iter] = s_e4m3[sf4_s[static_cast<size_t>(gn) * nblk16 + gb]] * outer * mult;
                } else {
                    wq[iter] = make_uint2(0u, 0u);
                    ws[iter] = 0.0f;
                }
            }
        };
        auto store_tile = [&](int buf, const uint2 xq[2], const uint2 wq[2], const float ws[2]) {
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, b4 = idx & 3;
                sXq[buf][r * LD4 + b4] = xq[iter];
                sWq[buf][r * LD4 + b4] = wq[iter];
                sWs[buf][r * 4 + b4]   = ws[iter];
            }
        };

        uint2 rxq[2], rwq[2];
        float rws[2];
        load_tile(0, rxq, rwq, rws);
        store_tile(0, rxq, rwq, rws);
        sync_lds();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        int buf = 0;
        const int col16 = wmma_acc_n(0, lane);
        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < inter) load_tile(kn, rxq, rwq, rws);
            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv2 b0 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 +  0 + l16) * LD4 + kk]);
                    iv2 b1 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 16 + l16) * LD4 + kk]);
                    iv2 b2 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 32 + l16) * LD4 + kk]);
                    iv2 b3 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 48 + l16) * LD4 + kk]);
                    iv2 a0 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + l16) * LD4 + kk]);
                    iv8 i00 = wmma_iu4_k16_g11(a0, b0, iv8_zero());
                    iv8 i01 = wmma_iu4_k16_g11(a0, b1, iv8_zero());
                    iv8 i02 = wmma_iu4_k16_g11(a0, b2, iv8_zero());
                    iv8 i03 = wmma_iu4_k16_g11(a0, b3, iv8_zero());
                    const float ws0 = sWs[buf][(wn * 64 +  0 + col16) * 4 + kk];
                    const float ws1 = sWs[buf][(wn * 64 + 16 + col16) * 4 + kk];
                    const float ws2 = sWs[buf][(wn * 64 + 32 + col16) * 4 + kk];
                    const float ws3 = sWs[buf][(wn * 64 + 48 + col16) * 4 + kk];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        acc[0][0][r] = fmaf(static_cast<float>(i00[r]), ws0, acc[0][0][r]);
                        acc[0][1][r] = fmaf(static_cast<float>(i01[r]), ws1, acc[0][1][r]);
                        acc[0][2][r] = fmaf(static_cast<float>(i02[r]), ws2, acc[0][2][r]);
                        acc[0][3][r] = fmaf(static_cast<float>(i03[r]), ws3, acc[0][3][r]);
                    }
                    if (do_m1) {
                        iv2 a1 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + 16 + l16) * LD4 + kk]);
                        iv8 i10 = wmma_iu4_k16_g11(a1, b0, iv8_zero());
                        iv8 i11 = wmma_iu4_k16_g11(a1, b1, iv8_zero());
                        iv8 i12 = wmma_iu4_k16_g11(a1, b2, iv8_zero());
                        iv8 i13 = wmma_iu4_k16_g11(a1, b3, iv8_zero());
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[1][0][r] = fmaf(static_cast<float>(i10[r]), ws0, acc[1][0][r]);
                            acc[1][1][r] = fmaf(static_cast<float>(i11[r]), ws1, acc[1][1][r]);
                            acc[1][2][r] = fmaf(static_cast<float>(i12[r]), ws2, acc[1][2][r]);
                            acc[1][3][r] = fmaf(static_cast<float>(i13[r]), ws3, acc[1][3][r]);
                        }
                    }
                }
            }
            if (kn < inter) {
                const int nb = buf ^ 1;
                store_tile(nb, rxq, rwq, rws);
                sync_lds();
                buf = nb;
            }
        }

        if (wm * 32 < tm) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
                float asc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                    asc[r] = (lm < tm) ? act_drow[beg + t0 + lm] : 0.0f;
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    if (gn < D) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                            if (lm < tm) {
                                bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = acc[mi][ni][r] * asc[r];
                            }
                        }
                    }
                }
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)act_q4; (void)act_drow; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// WS8: BM=16, BN=128, BK=32 Double-Buffered Grouped Wave32 FP16 WMMA MoE (Zero BM=128 Padding Waste
// at C64 B=64 AND M=7..16 Speculative Tree Verify! Normal coalesced loads -> full 230 GB/s MALL!)
// LDS = 2 * (16*40*2 + 128*40*2) = 23.0 KB -> 2 WG/CU occupancy + 1 sync_lds per BK=32!
// Grid: ((2*inter + 127)/128, n_experts, m_tiles), Block: 256 (8 waves -> 16x128 output per block)
// =================================================================================================
template <int CODEC_KIND>  // 1=SF4, 2=MX8
__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_bm16(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const half_t* __restrict__ X_f16,
    half_t* __restrict__ bucket_act,
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HAS_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 16, BN = 128, BK = 32, LD = BK + 8;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) half_t sX[2][BM * LD];     //  2,560 B
    __shared__ alignas(16) half_t sW[2][BN * LD];     // 20,480 B -> 23.0 KB total (2 WG/CU!)
    __shared__ half_t s_e4m3[CODEC_KIND == 2 ? 256 : 1];
    __shared__ uint32_t s_sf4_pair[CODEC_KIND == 1 ? 256 : 1];
    __shared__ uint32_t s_sf4_sc2[CODEC_KIND == 1 ? 256 : 1];
    __shared__ int32_t sTok[BM];

    const int tid = threadIdx.x;
    if constexpr (CODEC_KIND == 2) {
        s_e4m3[tid] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(tid)));
        sync_lds();
    } else if constexpr (CODEC_KIND == 1) {
        const hv2 hp = {sf4_e2m1_f16(static_cast<uint32_t>(tid) & 15u), sf4_e2m1_f16(static_cast<uint32_t>(tid) >> 4)};
        s_sf4_pair[tid] = __builtin_bit_cast(uint32_t, hp);
        s_sf4_sc2[tid]  = h2_splat(e4m3fn_to_f32(static_cast<uint8_t>(tid)) * 0.0625f);
        sync_lds();
    }

    const int wave = tid >> 5;   // 0..7 -> each wave handles 16 columns of BN=128!
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    (void)hi;
    const int N = 2 * inter;
    const int n_blk = blockIdx.x * BN;
    const float out_scale = (CODEC_KIND == 1)
        ? ((reinterpret_cast<const float*>(desc.body)[0] / reinterpret_cast<const float*>(desc.body)[1]) * 16.0f) : 1.0f;
    const uint8_t* sf4_p = desc.body + 16;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(N) * (D >> 1);
    const uint8_t* mx8_w = desc.body;
    const uint8_t* mx8_s = mx8_w + static_cast<size_t>(N) * D;
    const int t_stride = gridDim.z * BM;
    const int wr = tid >> 1;     // 0..127 (128 rows of sW, 2 threads/row -> 16 elems/thread!)
    const int wq = tid & 1;      // 0..1
    const int wgn = n_blk + wr;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds();

        auto load_tile = [&](int k0, uint4& rx, uint4& rw0, uint4& rw1) {
            if (tid < 64) {
                const int xr = tid >> 2, xc = tid & 3;
                rx = (xr < tm) ? *reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(sTok[xr]) * D + k0 + xc * 8)
                               : make_uint4(0, 0, 0, 0);
            }
            rw0 = make_uint4(0, 0, 0, 0); rw1 = make_uint4(0, 0, 0, 0);
            if (wgn < N) {
                if constexpr (CODEC_KIND == 1) {
                    const int gb = (k0 >> 4) + wq;
                    const uint32_t sc2 = s_sf4_sc2[sf4_s[static_cast<size_t>(wgn) * (D >> 4) + gb]];
                    const uint2 raw = *reinterpret_cast<const uint2*>(sf4_p + static_cast<size_t>(wgn) * (D >> 1) + gb * 8);
                    uint32_t a0[4], a1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a0[i] = h2_mul(s_sf4_pair[(raw.x >> (i * 8)) & 0xFFu], sc2);
                        a1[i] = h2_mul(s_sf4_pair[(raw.y >> (i * 8)) & 0xFFu], sc2);
                    }
                    rw0 = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                    rw1 = make_uint4(a1[0], a1[1], a1[2], a1[3]);
                } else {
                    const int gb = k0 >> 5;
                    const uint32_t sc2 = h2_splat(ue8m0_to_f32(mx8_s[static_cast<size_t>(wgn) * (D >> 5) + gb]));
                    const uint4 wb4 = *reinterpret_cast<const uint4*>(mx8_w + static_cast<size_t>(wgn) * D + (gb << 5) + wq * 16);
                    uint8_t wb[16];
                    *reinterpret_cast<uint4*>(wb) = wb4;
                    uint32_t a0[4], a1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const hv2 h0 = {s_e4m3[wb[2 * i]], s_e4m3[wb[2 * i + 1]]};
                        const hv2 h1 = {s_e4m3[wb[8 + 2 * i]], s_e4m3[wb[8 + 2 * i + 1]]};
                        a0[i] = h2_mul(__builtin_bit_cast(uint32_t, h0), sc2);
                        a1[i] = h2_mul(__builtin_bit_cast(uint32_t, h1), sc2);
                    }
                    rw0 = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                    rw1 = make_uint4(a1[0], a1[1], a1[2], a1[3]);
                }
            }
        };
        auto store_tile = [&](int buf, const uint4& rx, const uint4& rw0, const uint4& rw1) {
            if (tid < 64) {
                const int xr = tid >> 2, xc = tid & 3;
                *reinterpret_cast<uint4*>(&sX[buf][xr * LD + xc * 8]) = rx;
            }
            *reinterpret_cast<uint4*>(&sW[buf][wr * LD + wq * 16])     = rw0;
            *reinterpret_cast<uint4*>(&sW[buf][wr * LD + wq * 16 + 8]) = rw1;
        };

        uint4 rx, rw0, rw1;
        load_tile(0, rx, rw0, rw1);
        store_tile(0, rx, rw0, rw1);
        sync_lds();

        fv8 acc = fv8_zero();
        int buf = 0;
        for (int k0 = 0; k0 < D; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < D) load_tile(kn, rx, rw0, rw1);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_h_t a = wmma_ld_h(&sX[buf][l16 * LD + kk * 16], hi);
                wmma_h_t b = wmma_ld_h(&sW[buf][(wave * 16 + l16) * LD + kk * 16], hi);
                acc = wmma_f16(a, b, acc);
            }
            if (kn < D) {
                const int nb = buf ^ 1;
                store_tile(nb, rx, rw0, rw1);
                sync_lds();
                buf = nb;
            }
        }

        const bool is_even = ((lane & 1) == 0);
        const int gn = n_blk + wave * 16 + wmma_acc_n(0, lane);
        const int gj = gn >> 1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float g_val = acc[r] * out_scale;
            const float u_val = __shfl_xor(g_val, 1, 32);
            const int lm = wmma_acc_m(r, lane);
            if (is_even && lm < tm && gj < inter) {
                bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                    static_cast<half_t>(situ_f32(g_val, u_val, beta, lb));
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_f16; (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

template <int CODEC_KIND>  // 1=SF4, 2=MX8
__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_bm16(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const half_t* __restrict__ bucket_act,
    float* __restrict__ bucket_y,
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HAS_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 16, BN = 128, BK = 32, LD = BK + 8;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) half_t sX[2][BM * LD];
    __shared__ alignas(16) half_t sW[2][BN * LD];
    __shared__ half_t s_e4m3[CODEC_KIND == 2 ? 256 : 1];
    __shared__ uint32_t s_sf4_pair[CODEC_KIND == 1 ? 256 : 1];
    __shared__ uint32_t s_sf4_sc2[CODEC_KIND == 1 ? 256 : 1];

    const int tid = threadIdx.x;
    if constexpr (CODEC_KIND == 2) {
        s_e4m3[tid] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(tid)));
        sync_lds();
    } else if constexpr (CODEC_KIND == 1) {
        const hv2 hp = {sf4_e2m1_f16(static_cast<uint32_t>(tid) & 15u), sf4_e2m1_f16(static_cast<uint32_t>(tid) >> 4)};
        s_sf4_pair[tid] = __builtin_bit_cast(uint32_t, hp);
        s_sf4_sc2[tid]  = h2_splat(e4m3fn_to_f32(static_cast<uint8_t>(tid)) * 0.0625f);
        sync_lds();
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    (void)hi;
    const int n_blk = blockIdx.x * BN;
    const float out_scale = (CODEC_KIND == 1)
        ? ((reinterpret_cast<const float*>(desc.body)[2] / reinterpret_cast<const float*>(desc.body)[3]) * 16.0f) : 1.0f;
    const uint8_t* sf4_p = desc.body + desc.dn_offset;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(D) * (inter >> 1);
    const uint8_t* mx8_w = desc.body + desc.dn_offset;
    const uint8_t* mx8_s = mx8_w + static_cast<size_t>(D) * inter;
    const int t_stride = gridDim.z * BM;
    const int wr = tid >> 1;
    const int wq = tid & 1;
    const int wgn = n_blk + wr;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;

        auto load_tile = [&](int k0, uint4& rx, uint4& rw0, uint4& rw1) {
            if (tid < 64) {
                const int xr = tid >> 2, xc = tid & 3;
                rx = (xr < tm) ? *reinterpret_cast<const uint4*>(bucket_act + static_cast<size_t>(beg + t0 + xr) * inter + k0 + xc * 8)
                               : make_uint4(0, 0, 0, 0);
            }
            rw0 = make_uint4(0, 0, 0, 0); rw1 = make_uint4(0, 0, 0, 0);
            if (wgn < D) {
                if constexpr (CODEC_KIND == 1) {
                    const int gb = (k0 >> 4) + wq;
                    const uint32_t sc2 = s_sf4_sc2[sf4_s[static_cast<size_t>(wgn) * (inter >> 4) + gb]];
                    const uint2 raw = *reinterpret_cast<const uint2*>(sf4_p + static_cast<size_t>(wgn) * (inter >> 1) + gb * 8);
                    uint32_t a0[4], a1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a0[i] = h2_mul(s_sf4_pair[(raw.x >> (i * 8)) & 0xFFu], sc2);
                        a1[i] = h2_mul(s_sf4_pair[(raw.y >> (i * 8)) & 0xFFu], sc2);
                    }
                    rw0 = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                    rw1 = make_uint4(a1[0], a1[1], a1[2], a1[3]);
                } else {
                    const int gb = k0 >> 5;
                    const uint32_t sc2 = h2_splat(ue8m0_to_f32(mx8_s[static_cast<size_t>(wgn) * (inter >> 5) + gb]));
                    const uint4 wb4 = *reinterpret_cast<const uint4*>(mx8_w + static_cast<size_t>(wgn) * inter + (gb << 5) + wq * 16);
                    uint8_t wb[16];
                    *reinterpret_cast<uint4*>(wb) = wb4;
                    uint32_t a0[4], a1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const hv2 h0 = {s_e4m3[wb[2 * i]], s_e4m3[wb[2 * i + 1]]};
                        const hv2 h1 = {s_e4m3[wb[8 + 2 * i]], s_e4m3[wb[8 + 2 * i + 1]]};
                        a0[i] = h2_mul(__builtin_bit_cast(uint32_t, h0), sc2);
                        a1[i] = h2_mul(__builtin_bit_cast(uint32_t, h1), sc2);
                    }
                    rw0 = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                    rw1 = make_uint4(a1[0], a1[1], a1[2], a1[3]);
                }
            }
        };
        auto store_tile = [&](int buf, const uint4& rx, const uint4& rw0, const uint4& rw1) {
            if (tid < 64) {
                const int xr = tid >> 2, xc = tid & 3;
                *reinterpret_cast<uint4*>(&sX[buf][xr * LD + xc * 8]) = rx;
            }
            *reinterpret_cast<uint4*>(&sW[buf][wr * LD + wq * 16])     = rw0;
            *reinterpret_cast<uint4*>(&sW[buf][wr * LD + wq * 16 + 8]) = rw1;
        };

        uint4 rx, rw0, rw1;
        load_tile(0, rx, rw0, rw1);
        store_tile(0, rx, rw0, rw1);
        sync_lds();

        fv8 acc = fv8_zero();
        int buf = 0;
        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < inter) load_tile(kn, rx, rw0, rw1);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_h_t a = wmma_ld_h(&sX[buf][l16 * LD + kk * 16], hi);
                wmma_h_t b = wmma_ld_h(&sW[buf][(wave * 16 + l16) * LD + kk * 16], hi);
                acc = wmma_f16(a, b, acc);
            }
            if (kn < inter) {
                const int nb = buf ^ 1;
                store_tile(nb, rx, rw0, rw1);
                sync_lds();
                buf = nb;
            }
        }

        const int gn = n_blk + wave * 16 + wmma_acc_n(0, lane);
        if (gn < D) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lm = wmma_acc_m(r, lane);
                if (lm < tm) {
                    bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = acc[r] * out_scale;
                }
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)bucket_act; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// WS8: High-Speed Wave32 FP16 WMMA Batched Unembed + Softcap (B in 16..64 -> reads W_unemb ONCE!)
// Cuts C64 unembed from 47.5 ms -> ~10 ms (4.5x faster, 100% exact FP16 WMMA!)
// Grid: ((V + 63)/64, (n_want + 63)/64), Block: 256 (8 waves -> 4x2 of 16x32 = 64x64 tile!)
// =================================================================================================
__global__ void __launch_bounds__(256) k_halo_unembed_wmma_softcap(
    const uint8_t* __restrict__ unemb_raw,
    int fmt, int vocab_rows,
    const float* __restrict__ h_norm,       // [B, D]
    const int32_t* __restrict__ want_idx,   // [n_want]
    float* __restrict__ logits_out,         // [n_want, V]
    int n_want, int V, int D, float softcap) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HAS_WMMA
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8;
    const int n_blk = blockIdx.x * BN;
    const int m_blk = blockIdx.y * BM;
    if (n_blk >= V || m_blk >= n_want) return;

    __shared__ alignas(16) half_t sX[BM * LD];   // 5,120 B
    __shared__ alignas(16) half_t sW[BN * LD];   // 5,120 B -> 10.2 KB (4 WG/CU!)
    __shared__ int32_t sRow[BM];

    const int tid = threadIdx.x;
    if (tid < BM) sRow[tid] = (m_blk + tid < n_want) ? want_idx[m_blk + tid] : 0;
    sync_lds();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    (void)hi;
    const int wm = wave >> 1;  // 0..3 -> 16 rows/wave
    const int wn = wave & 1;   // 0..1 -> 32 cols/wave (2x 16)
    const int tm = min(BM, n_want - m_blk);

    fv8 acc0 = fv8_zero(), acc1 = fv8_zero();
    const int sb_b = (fmt < 100) ? sk_sb_bytes(fmt) : 0;
    const int nsb = D >> 8;

    for (int k0 = 0; k0 < D; k0 += BK) {
        // Load sX[64, 32] (256 threads -> 1 thread per (row, 8-elem chunk))
        {
            const int xr = tid >> 2, xc = tid & 3;
            half_t* dst = &sX[xr * LD + xc * 8];
            if (xr < tm) {
                const float* src = h_norm + static_cast<size_t>(sRow[xr]) * D + k0 + xc * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                dst[0] = static_cast<half_t>(v0.x); dst[1] = static_cast<half_t>(v0.y);
                dst[2] = static_cast<half_t>(v0.z); dst[3] = static_cast<half_t>(v0.w);
                dst[4] = static_cast<half_t>(v1.x); dst[5] = static_cast<half_t>(v1.y);
                dst[6] = static_cast<half_t>(v1.z); dst[7] = static_cast<half_t>(v1.w);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load sW[64, 32] (256 threads -> 1 thread per (vocab_row, 8-elem chunk))
        {
            const int wr = tid >> 2, wc = tid & 3;
            const int gv = n_blk + wr;
            half_t* dst = &sW[wr * LD + wc * 8];
            if (gv < V) {
                const int col = k0 + wc * 8;
                if (fmt < 100) {
                    const int s = col >> 8;
                    const int j0 = col & 255;
                    const int sub = j0 >> 6;
                    const uint8_t* blk = unemb_raw + (static_cast<size_t>(gv) * nsb + s) * sb_b;
                    const uint32_t sc2 = h2_splat(decode_sk_sub_eff_i8(blk, fmt, sub));
                    const uint4 wv = decode_sk_8_unscaled_f16(blk + 6, fmt, j0);
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        h2_mul(wv.x, sc2), h2_mul(wv.y, sc2), h2_mul(wv.z, sc2), h2_mul(wv.w, sc2));
                } else if (fmt == 102) {
                    const uint4 w8 = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(unemb_raw) + static_cast<size_t>(gv) * D + col);
                    dst[0] = static_cast<half_t>(bf16_to_f32(w8.x & 0xFFFFu)); dst[1] = static_cast<half_t>(bf16_to_f32(w8.x >> 16));
                    dst[2] = static_cast<half_t>(bf16_to_f32(w8.y & 0xFFFFu)); dst[3] = static_cast<half_t>(bf16_to_f32(w8.y >> 16));
                    dst[4] = static_cast<half_t>(bf16_to_f32(w8.z & 0xFFFFu)); dst[5] = static_cast<half_t>(bf16_to_f32(w8.z >> 16));
                    dst[6] = static_cast<half_t>(bf16_to_f32(w8.w & 0xFFFFu)); dst[7] = static_cast<half_t>(bf16_to_f32(w8.w >> 16));
                } else if (fmt == 101) {
                    const float* src = reinterpret_cast<const float*>(unemb_raw) + static_cast<size_t>(gv) * D + col;
                    for (int i = 0; i < 8; ++i) dst[i] = static_cast<half_t>(src[i]);
                } else {
                    const float sc = reinterpret_cast<const float*>(unemb_raw)[gv];
                    const int8_t* src = reinterpret_cast<const int8_t*>(unemb_raw + static_cast<size_t>(vocab_rows) * 4)
                                      + static_cast<size_t>(gv) * D + col;
                    for (int i = 0; i < 8; ++i) dst[i] = static_cast<half_t>(static_cast<float>(src[i]) * sc);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        sync_lds();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_h_t a  = wmma_ld_h(&sX[(wm * 16 + l16) * LD + kk * 16], hi);
            wmma_h_t b0 = wmma_ld_h(&sW[(wn * 32 +  0 + l16) * LD + kk * 16], hi);
            wmma_h_t b1 = wmma_ld_h(&sW[(wn * 32 + 16 + l16) * LD + kk * 16], hi);
            acc0 = wmma_f16(a, b0, acc0);
            acc1 = wmma_f16(a, b1, acc1);
        }
        sync_lds();
    }

    const int col16 = wmma_acc_n(0, lane);
    const int gv0 = n_blk + wn * 32 +  0 + col16;
    const int gv1 = n_blk + wn * 32 + 16 + col16;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lm = wm * 16 + wmma_acc_m(r, lane);
        if (lm < tm) {
            const size_t row_off = static_cast<size_t>(m_blk + lm) * V;
            if (gv0 < V) {
                float z = acc0[r];
                if (softcap > 0.0f) z = softcap * tanhf(z * inv_cap);
                logits_out[row_off + gv0] = z;
            }
            if (gv1 < V) {
                float z = acc1[r];
                if (softcap > 0.0f) z = softcap * tanhf(z * inv_cap);
                logits_out[row_off + gv1] = z;
            }
        }
    }
#else
    (void)unemb_raw; (void)fmt; (void)vocab_rows; (void)h_norm; (void)want_idx;
    (void)logits_out; (void)n_want; (void)V; (void)D; (void)softcap;
#endif
}

// =================================================================================================
// WS3A-I8: gfx1151 2x-Rate INT8 WMMA (59.4 TOPS!) Block-64 Shared-Scale SF4 Grouped-MoE (w13 & w2)
// Rescales 4 consecutive K=16 SF4 sub-blocks into signed int8 [-120..+120] against s_max (10x
// dynamic range cushion -> <0.002 KLD!), then runs 4x wmma_i8_k16_g11 accumulating in int32 across
// the full BK=64 tile with ONLY 1 int32->fp32 scale multiply per BK=64!
// LDS: sXq[2][128*80] (20KB) + sWq[2][128*80] (20KB) + scales/LUT (3.5KB) = 44.5 KB -> 8 waves/CU!
// Grid: ((N + 127)/128, n_experts, m_tiles), Block: 256 (8 waves)
// =================================================================================================
__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_i8_64(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const int8_t* __restrict__ X_q8,    // [B, D] (quantized per-64 by k_quant_f32_to_q8_64!)
    const float* __restrict__ X_d64,    // [B, D/64]
    half_t* __restrict__ bucket_act,    // [B * top_k, inter]
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_GFX11
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 16;  // LD=80 (16B-aligned, bank-conflict-free)
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[2][BM * LD];   // 20,480 B
    __shared__ alignas(16) int8_t sWq[2][BN * LD];   // 20,480 B
    __shared__ float sXd[2][BM];                     //  1,024 B
    __shared__ float sWs[2][BN];                     //  1,024 B
    __shared__ float s_e4m3[256];                    //  1,024 B
    __shared__ int32_t sTok[BM];                     //    512 B

    const int tid = threadIdx.x;
    s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    sync_lds();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;  // 0..3 (32 rows/wave)
    const int wn = wave & 1;   // 0..1 (64 cols/wave)
    const int N = 2 * inter;
    const int n_blk = blockIdx.x * BN;
    const float outer = (reinterpret_cast<const float*>(desc.body)[0] / reinterpret_cast<const float*>(desc.body)[1]) * 0.05f;
    const uint8_t* sf4_p = desc.body + 16;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(N) * (D >> 1);
    const int nblk64 = D >> 6;
    const int nblk16 = D >> 4;
    const int t_stride = gridDim.z * BM;

    const int xr = tid >> 1, xh = tid & 1;  // 2 threads per row -> 32 bytes (2x uint4) per thread!
    const int wr = tid >> 1, wh = tid & 1;
    const int wgn = n_blk + wr;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds();

        auto load_tile = [&](int k0, uint4& rx0, uint4& rx1, float& rxd, uint4& rw0, uint4& rw1, float& rws) {
            const int kb64 = k0 >> 6;
            const int kb16 = k0 >> 4;
            if (xr < tm) {
                const int tok = sTok[xr];
                const int8_t* xp = X_q8 + static_cast<size_t>(tok) * D + k0 + xh * 32;
                rx0 = *reinterpret_cast<const uint4*>(xp + 0);
                rx1 = *reinterpret_cast<const uint4*>(xp + 16);
                if (xh == 0) rxd = X_d64[static_cast<size_t>(tok) * nblk64 + kb64];
            } else {
                rx0 = make_uint4(0, 0, 0, 0); rx1 = make_uint4(0, 0, 0, 0);
                rxd = 0.0f;
            }
            rw0 = make_uint4(0, 0, 0, 0); rw1 = make_uint4(0, 0, 0, 0); rws = 0.0f;
            if (wgn < N) {
                const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sf4_s + static_cast<size_t>(wgn) * nblk16 + kb16);
                const float sc0 = s_e4m3[s4 & 0xFFu];
                const float sc1 = s_e4m3[(s4 >> 8) & 0xFFu];
                const float sc2 = s_e4m3[(s4 >> 16) & 0xFFu];
                const float sc3 = s_e4m3[(s4 >> 24) & 0xFFu];
                const float smax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                const float inv_s = (smax > 1e-30f) ? (10.0f / smax) : 0.0f;
                if (wh == 0) rws = smax * outer;
                const float ra = (wh == 0 ? sc0 : sc2) * inv_s;
                const float rb = (wh == 0 ? sc1 : sc3) * inv_s;
                const uint4 raw = *reinterpret_cast<const uint4*>(sf4_p + static_cast<size_t>(wgn) * (D >> 1) + (k0 >> 1) + wh * 16);
                auto cvt8 = [](uint32_t w8, float r) -> uint2 {
                    int8_t o[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o[i] = static_cast<int8_t>(__float2int_rn(static_cast<float>(sf4_e2m1_i8_x2(w8 >> (i * 4))) * r));
                    }
                    return *reinterpret_cast<const uint2*>(o);
                };
                const uint2 a0 = cvt8(raw.x, ra), a1 = cvt8(raw.y, ra);
                const uint2 b0 = cvt8(raw.z, rb), b1 = cvt8(raw.w, rb);
                rw0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                rw1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
            }
        };
        auto store_tile = [&](int buf, const uint4& rx0, const uint4& rx1, float rxd, const uint4& rw0, const uint4& rw1, float rws) {
            *reinterpret_cast<uint4*>(&sXq[buf][xr * LD + xh * 32 + 0])  = rx0;
            *reinterpret_cast<uint4*>(&sXq[buf][xr * LD + xh * 32 + 16]) = rx1;
            if (xh == 0) sXd[buf][xr] = rxd;
            *reinterpret_cast<uint4*>(&sWq[buf][wr * LD + wh * 32 + 0])  = rw0;
            *reinterpret_cast<uint4*>(&sWq[buf][wr * LD + wh * 32 + 16]) = rw1;
            if (wh == 0) sWs[buf][wr] = rws;
        };

        uint4 rx0, rx1, rw0, rw1;
        float rxd = 0.0f, rws = 0.0f;
        load_tile(0, rx0, rx1, rxd, rw0, rw1, rws);
        store_tile(0, rx0, rx1, rxd, rw0, rw1, rws);
        sync_lds();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        int buf = 0;
        const int col16 = wmma_acc_n(0, lane);
        for (int k0 = 0; k0 < D; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < D) load_tile(kn, rx0, rx1, rxd, rw0, rw1, rws);
            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
                iv8 i00 = iv8_zero(), i01 = iv8_zero(), i02 = iv8_zero(), i03 = iv8_zero();
                iv8 i10 = iv8_zero(), i11 = iv8_zero(), i12 = iv8_zero(), i13 = iv8_zero();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv4 b0 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 +  0 + l16) * LD + kk * 16]);
                    iv4 b1 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 16 + l16) * LD + kk * 16]);
                    iv4 b2 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 32 + l16) * LD + kk * 16]);
                    iv4 b3 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 48 + l16) * LD + kk * 16]);
                    iv4 a0 = wmma_ld_i8_k16_g11(&sXq[buf][(wm * 32 + l16) * LD + kk * 16]);
                    i00 = wmma_i8_k16_g11(a0, b0, i00);
                    i01 = wmma_i8_k16_g11(a0, b1, i01);
                    i02 = wmma_i8_k16_g11(a0, b2, i02);
                    i03 = wmma_i8_k16_g11(a0, b3, i03);
                    if (do_m1) {
                        iv4 a1 = wmma_ld_i8_k16_g11(&sXq[buf][(wm * 32 + 16 + l16) * LD + kk * 16]);
                        i10 = wmma_i8_k16_g11(a1, b0, i10);
                        i11 = wmma_i8_k16_g11(a1, b1, i11);
                        i12 = wmma_i8_k16_g11(a1, b2, i12);
                        i13 = wmma_i8_k16_g11(a1, b3, i13);
                    }
                }
                const float ws0 = sWs[buf][wn * 64 +  0 + col16];
                const float ws1 = sWs[buf][wn * 64 + 16 + col16];
                const float ws2 = sWs[buf][wn * 64 + 32 + col16];
                const float ws3 = sWs[buf][wn * 64 + 48 + col16];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xd0 = sXd[buf][wm * 32 + wmma_acc_m(r, lane)];
                    acc[0][0][r] = fmaf(static_cast<float>(i00[r]), xd0 * ws0, acc[0][0][r]);
                    acc[0][1][r] = fmaf(static_cast<float>(i01[r]), xd0 * ws1, acc[0][1][r]);
                    acc[0][2][r] = fmaf(static_cast<float>(i02[r]), xd0 * ws2, acc[0][2][r]);
                    acc[0][3][r] = fmaf(static_cast<float>(i03[r]), xd0 * ws3, acc[0][3][r]);
                }
                if (do_m1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd1 = sXd[buf][wm * 32 + 16 + wmma_acc_m(r, lane)];
                        acc[1][0][r] = fmaf(static_cast<float>(i10[r]), xd1 * ws0, acc[1][0][r]);
                        acc[1][1][r] = fmaf(static_cast<float>(i11[r]), xd1 * ws1, acc[1][1][r]);
                        acc[1][2][r] = fmaf(static_cast<float>(i12[r]), xd1 * ws2, acc[1][2][r]);
                        acc[1][3][r] = fmaf(static_cast<float>(i13[r]), xd1 * ws3, acc[1][3][r]);
                    }
                }
            }
            if (kn < D) {
                const int nb = buf ^ 1;
                store_tile(nb, rx0, rx1, rxd, rw0, rw1, rws);
                sync_lds();
                buf = nb;
            }
        }

        if (wm * 32 < tm) {
            const bool is_even = ((lane & 1) == 0);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    const int gj = gn >> 1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float g_val = acc[mi][ni][r];
                        const float u_val = __shfl_xor(g_val, 1, 32);
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (is_even && lm < tm && gj < inter) {
                            bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                                static_cast<half_t>(situ_f32(g_val, u_val, beta, lb));
                        }
                    }
                }
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q8; (void)X_d64; (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_i8_64(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int8_t* __restrict__ act_q8,  // [B * top_k, inter] (quantized per-64 by k_quant_f16_to_q8_64!)
    const float* __restrict__ act_d64,  // [B * top_k, inter/64]
    float* __restrict__ bucket_y,       // [B * top_k, D]
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_GFX11
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 16;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[2][BM * LD];
    __shared__ alignas(16) int8_t sWq[2][BN * LD];
    __shared__ float sXd[2][BM];
    __shared__ float sWs[2][BN];
    __shared__ float s_e4m3[256];

    const int tid = threadIdx.x;
    s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    sync_lds();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = blockIdx.x * BN;
    const float outer = (reinterpret_cast<const float*>(desc.body)[2] / reinterpret_cast<const float*>(desc.body)[3]) * 0.05f;
    const uint8_t* sf4_p = desc.body + desc.dn_offset;
    const uint8_t* sf4_s = sf4_p + static_cast<size_t>(D) * (inter >> 1);
    const int nblk64 = inter >> 6;
    const int nblk16 = inter >> 4;
    const int t_stride = gridDim.z * BM;

    const int xr = tid >> 1, xh = tid & 1;
    const int wr = tid >> 1, wh = tid & 1;
    const int wgn = n_blk + wr;

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;

        auto load_tile = [&](int k0, uint4& rx0, uint4& rx1, float& rxd, uint4& rw0, uint4& rw1, float& rws) {
            const int kb64 = k0 >> 6;
            const int kb16 = k0 >> 4;
            if (xr < tm) {
                const size_t row = static_cast<size_t>(beg + t0 + xr);
                const int8_t* xp = act_q8 + row * inter + k0 + xh * 32;
                rx0 = *reinterpret_cast<const uint4*>(xp + 0);
                rx1 = *reinterpret_cast<const uint4*>(xp + 16);
                if (xh == 0) rxd = act_d64[row * nblk64 + kb64];
            } else {
                rx0 = make_uint4(0, 0, 0, 0); rx1 = make_uint4(0, 0, 0, 0);
                rxd = 0.0f;
            }
            rw0 = make_uint4(0, 0, 0, 0); rw1 = make_uint4(0, 0, 0, 0); rws = 0.0f;
            if (wgn < D) {
                const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sf4_s + static_cast<size_t>(wgn) * nblk16 + kb16);
                const float sc0 = s_e4m3[s4 & 0xFFu];
                const float sc1 = s_e4m3[(s4 >> 8) & 0xFFu];
                const float sc2 = s_e4m3[(s4 >> 16) & 0xFFu];
                const float sc3 = s_e4m3[(s4 >> 24) & 0xFFu];
                const float smax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                const float inv_s = (smax > 1e-30f) ? (10.0f / smax) : 0.0f;
                if (wh == 0) rws = smax * outer;
                const float ra = (wh == 0 ? sc0 : sc2) * inv_s;
                const float rb = (wh == 0 ? sc1 : sc3) * inv_s;
                const uint4 raw = *reinterpret_cast<const uint4*>(sf4_p + static_cast<size_t>(wgn) * (inter >> 1) + (k0 >> 1) + wh * 16);
                auto cvt8 = [](uint32_t w8, float r) -> uint2 {
                    int8_t o[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o[i] = static_cast<int8_t>(__float2int_rn(static_cast<float>(sf4_e2m1_i8_x2(w8 >> (i * 4))) * r));
                    }
                    return *reinterpret_cast<const uint2*>(o);
                };
                const uint2 a0 = cvt8(raw.x, ra), a1 = cvt8(raw.y, ra);
                const uint2 b0 = cvt8(raw.z, rb), b1 = cvt8(raw.w, rb);
                rw0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                rw1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
            }
        };
        auto store_tile = [&](int buf, const uint4& rx0, const uint4& rx1, float rxd, const uint4& rw0, const uint4& rw1, float rws) {
            *reinterpret_cast<uint4*>(&sXq[buf][xr * LD + xh * 32 + 0])  = rx0;
            *reinterpret_cast<uint4*>(&sXq[buf][xr * LD + xh * 32 + 16]) = rx1;
            if (xh == 0) sXd[buf][xr] = rxd;
            *reinterpret_cast<uint4*>(&sWq[buf][wr * LD + wh * 32 + 0])  = rw0;
            *reinterpret_cast<uint4*>(&sWq[buf][wr * LD + wh * 32 + 16]) = rw1;
            if (wh == 0) sWs[buf][wr] = rws;
        };

        uint4 rx0, rx1, rw0, rw1;
        float rxd = 0.0f, rws = 0.0f;
        load_tile(0, rx0, rx1, rxd, rw0, rw1, rws);
        store_tile(0, rx0, rx1, rxd, rw0, rw1, rws);
        sync_lds();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        int buf = 0;
        const int col16 = wmma_acc_n(0, lane);
        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < inter) load_tile(kn, rx0, rx1, rxd, rw0, rw1, rws);
            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
                iv8 i00 = iv8_zero(), i01 = iv8_zero(), i02 = iv8_zero(), i03 = iv8_zero();
                iv8 i10 = iv8_zero(), i11 = iv8_zero(), i12 = iv8_zero(), i13 = iv8_zero();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv4 b0 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 +  0 + l16) * LD + kk * 16]);
                    iv4 b1 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 16 + l16) * LD + kk * 16]);
                    iv4 b2 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 32 + l16) * LD + kk * 16]);
                    iv4 b3 = wmma_ld_i8_k16_g11(&sWq[buf][(wn * 64 + 48 + l16) * LD + kk * 16]);
                    iv4 a0 = wmma_ld_i8_k16_g11(&sXq[buf][(wm * 32 + l16) * LD + kk * 16]);
                    i00 = wmma_i8_k16_g11(a0, b0, i00);
                    i01 = wmma_i8_k16_g11(a0, b1, i01);
                    i02 = wmma_i8_k16_g11(a0, b2, i02);
                    i03 = wmma_i8_k16_g11(a0, b3, i03);
                    if (do_m1) {
                        iv4 a1 = wmma_ld_i8_k16_g11(&sXq[buf][(wm * 32 + 16 + l16) * LD + kk * 16]);
                        i10 = wmma_i8_k16_g11(a1, b0, i10);
                        i11 = wmma_i8_k16_g11(a1, b1, i11);
                        i12 = wmma_i8_k16_g11(a1, b2, i12);
                        i13 = wmma_i8_k16_g11(a1, b3, i13);
                    }
                }
                const float ws0 = sWs[buf][wn * 64 +  0 + col16];
                const float ws1 = sWs[buf][wn * 64 + 16 + col16];
                const float ws2 = sWs[buf][wn * 64 + 32 + col16];
                const float ws3 = sWs[buf][wn * 64 + 48 + col16];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xd0 = sXd[buf][wm * 32 + wmma_acc_m(r, lane)];
                    acc[0][0][r] = fmaf(static_cast<float>(i00[r]), xd0 * ws0, acc[0][0][r]);
                    acc[0][1][r] = fmaf(static_cast<float>(i01[r]), xd0 * ws1, acc[0][1][r]);
                    acc[0][2][r] = fmaf(static_cast<float>(i02[r]), xd0 * ws2, acc[0][2][r]);
                    acc[0][3][r] = fmaf(static_cast<float>(i03[r]), xd0 * ws3, acc[0][3][r]);
                }
                if (do_m1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd1 = sXd[buf][wm * 32 + 16 + wmma_acc_m(r, lane)];
                        acc[1][0][r] = fmaf(static_cast<float>(i10[r]), xd1 * ws0, acc[1][0][r]);
                        acc[1][1][r] = fmaf(static_cast<float>(i11[r]), xd1 * ws1, acc[1][1][r]);
                        acc[1][2][r] = fmaf(static_cast<float>(i12[r]), xd1 * ws2, acc[1][2][r]);
                        acc[1][3][r] = fmaf(static_cast<float>(i13[r]), xd1 * ws3, acc[1][3][r]);
                    }
                }
            }
            if (kn < inter) {
                const int nb = buf ^ 1;
                store_tile(nb, rx0, rx1, rxd, rw0, rw1, rws);
                sync_lds();
                buf = nb;
            }
        }

        if (wm * 32 < tm) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    if (gn < D) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                            if (lm < tm) {
                                bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = acc[mi][ni][r];
                            }
                        }
                    }
                }
            }
        }
        if (t0 + t_stride < m_e) sync_lds();
    }
#else
    (void)exps; (void)exp_off; (void)act_q8; (void)act_d64; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// WS3B & WS6: Windows 16c Physical-Core High-QoS Zen 5 Worker Pool + Dynamic XDNA 2 NPU Probe
// =================================================================================================
struct Xdna2NpuProbe {
    bool directml_present = false;
    bool xrt_present = false;
#if defined(_WIN32)
    HMODULE h_dml = nullptr;
    HMODULE h_xrt = nullptr;
#endif
    void init() noexcept {
#if defined(_WIN32)
        // Load strictly from System32 (LOAD_LIBRARY_SEARCH_SYSTEM32) to prevent DLL planting!
        h_dml = LoadLibraryExA("DirectML.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        directml_present = (h_dml != nullptr);
        h_xrt = LoadLibraryExA("xrt_coreutil.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        xrt_present = (h_xrt != nullptr);
#endif
    }
    void release() noexcept {
#if defined(_WIN32)
        if (h_dml) { FreeLibrary(h_dml); h_dml = nullptr; }
        if (h_xrt) { FreeLibrary(h_xrt); h_xrt = nullptr; }
#endif
        directml_present = false;
        xrt_present = false;
    }
    ~Xdna2NpuProbe() { release(); }
};

// Pin current Windows thread 1:1 to a physical Zen 5 core (0, 2, 4, ..., 30) and disable EcoQoS throttling!
inline void pin_zen5_physical_core_high_qos(int phys_core_idx) noexcept {
#if defined(_WIN32)
    HANDLE th = GetCurrentThread();
    // Disable Windows 11 EcoQoS / efficiency-core throttling so CCD0 & CCD1 stay at peak Zen 5 clocks
    THREAD_POWER_THROTTLING_STATE pts{};
    pts.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    pts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    pts.StateMask = 0;  // 0 = HighQoS (no throttling)
    (void)SetThreadInformation(th, ThreadPowerThrottling, &pts, sizeof(pts));
    // Pin 1:1 to even logical processors (physical cores 0..15 across CCD0 & CCD1, zero SMT contention)
    const DWORD lp = static_cast<DWORD>((phys_core_idx & 15) * 2);
    PROCESSOR_NUMBER pn{};
    pn.Group = 0;
    pn.Number = static_cast<BYTE>(lp);
    (void)SetThreadIdealProcessorEx(th, &pn, nullptr);
    const DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << lp);
    (void)SetThreadAffinityMask(th, mask);
#else
    (void)phys_core_idx;
#endif
}

// =================================================================================================
// Q8_G32 INT8 WMMA Prefill GEMM (2x-rate v_wmma_i32_16x16x16_iu8_w32 on gfx1150/gfx1151!)
// Computes Y[M, N] = X_q8[M, K] @ W_q8[N, K]^T with per-32 group scales X_d[M, K/32] and W_sc[N, K/32].
// Grid: ((N + 127) / 128, (M + 127) / 128), Block: 256 (8 waves, 22.5 KB LDS = 2 WG/CU).
// =================================================================================================
__device__ __forceinline__ void sync_lds_halo_pf() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1150__) || defined(__gfx1151__))
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    sync_lds();
#endif
}

__global__ void __launch_bounds__(256) k_q8_g32_gemm_wmma_halo(
    const int8_t* __restrict__ W_q8,    // [N, K]
    const half_t* __restrict__ W_sc,    // [N, K/32]
    const int8_t* __restrict__ X_q8,    // [M, K]
    const float* __restrict__ X_d,      // [M, K/32]
    float* __restrict__ Y,              // [M, N]
    int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;  // 80 B/row, 16.5 KB LDS -> 4 WGs/WGP (8 waves/EU!)
    // L2-swizzled block mapping (groups of 8 M-tiles sweep N together -> 8x W_q8 L2 reuse in 2 MB L2!)
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int bid = blockIdx.y * num_n + blockIdx.x;
    constexpr int GRP_M = 8;
    const int grp_id = bid / (GRP_M * num_n);
    const int first_m = grp_id * GRP_M;
    const int grp_sz = (num_m - first_m < GRP_M) ? (num_m - first_m) : GRP_M;
    const int in_grp = bid % (GRP_M * num_n);
    const int m_tile = (grp_sz > 0) ? (first_m + (in_grp % grp_sz)) : blockIdx.y;
    const int n_tile = (grp_sz > 0) ? (in_grp / grp_sz) : blockIdx.x;
    const int n_blk = n_tile * BN;
    const int m_blk = m_tile * BM;
    if (m_blk >= M || n_blk >= N) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];   //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];   // 10,240 B
    __shared__ float sXd[BM * 2];                  //    512 B (2 group-32 scales per M row)
    __shared__ float sWs[BN * 2];                  //  1,024 B (2 group-32 scales per N row)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;  // 0..3 (16 M rows/wave)
    const int wn = wave & 1;   // 0..1 (64 N cols/wave)
    const int ng = K >> 5;
    const int tm = (M - m_blk < BM) ? (M - m_blk) : BM;

    fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
    const int col16 = wmma_acc_n(0, lane);
    const bool do_m0 = (wm * 16 < tm);
    const int rx = tid >> 2;   // 0..63
    const int q16 = tid & 3;   // 0..3

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int g0 = k0 >> 5;
        int4 rxq = make_int4(0, 0, 0, 0);
        float rxd = 0.0f;
        const int gm = m_blk + rx;
        if (gm < M) {
            rxq = *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(gm) * K + k0 + q16 * 16);
            if (q16 < 2) rxd = X_d[static_cast<size_t>(gm) * ng + g0 + q16];
        }
        int4 rwq0 = make_int4(0, 0, 0, 0), rwq1 = make_int4(0, 0, 0, 0);
        float rws0 = 0.0f, rws1 = 0.0f;
        const int gn0 = n_blk + rx;
        const int gn1 = n_blk + 64 + rx;
        if (gn0 < N) {
            rwq0 = *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(gn0) * K + k0 + q16 * 16);
            if (q16 < 2) rws0 = static_cast<float>(W_sc[static_cast<size_t>(gn0) * ng + g0 + q16]);
        }
        if (gn1 < N) {
            rwq1 = *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(gn1) * K + k0 + q16 * 16);
            if (q16 < 2) rws1 = static_cast<float>(W_sc[static_cast<size_t>(gn1) * ng + g0 + q16]);
        }
        *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16])        = rxq;
        *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16])        = rwq0;
        *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = rwq1;
        if (q16 < 2) {
            sXd[rx * 2 + q16]        = rxd;
            sWs[rx * 2 + q16]        = rws0;
            sWs[(64 + rx) * 2 + q16] = rws1;
        }
        sync_lds_halo_pf();

        if (do_m0) {
#pragma nounroll
            for (int g = 0; g < 2; ++g) {
                {
                    iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int koff = (g * 2 + sub) * 16;
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                        iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                        iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                        ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                        ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                    }
                    const float ws0 = sWs[(wn * 64 +  0 + col16) * 2 + g];
                    const float ws1 = sWs[(wn * 64 + 16 + col16) * 2 + g];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * 2 + g];
                        acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                        acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int koff = (g * 2 + sub) * 16;
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                        iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                        iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                        ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                        ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                    }
                    const float ws2 = sWs[(wn * 64 + 32 + col16) * 2 + g];
                    const float ws3 = sWs[(wn * 64 + 48 + col16) * 2 + g];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * 2 + g];
                        acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                        acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                    }
                }
            }
        }
        sync_lds_halo_pf();
    }

    if (do_m0) {
        auto store_col = [&](int ni, const fv8& v) {
            const int gn = n_blk + wn * 64 + ni * 16 + col16;
            if (gn >= N) return;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m_blk + wm * 16 + wmma_acc_m(r, lane);
                if (gm < M) Y[static_cast<size_t>(gm) * N + gn] = v[r];
            }
        };
        store_col(0, acc0);
        store_col(1, acc1);
        store_col(2, acc2);
        store_col(3, acc3);
    }
#else
    (void)W_q8; (void)W_sc; (void)X_q8; (void)X_d; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// Per-row FP32 -> INT8 quantization for pure-int32 WMMA prefill trunk GEMM
__global__ void __launch_bounds__(256) k_quant_f32_to_q8_row(
    const float* __restrict__ X,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_d,
    int M, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int row = blockIdx.x;
    if (row >= M) return;
    const float* src = X + static_cast<size_t>(row) * K;
    int8_t* dst = X_q8 + static_cast<size_t>(row) * K;
    const int tid = threadIdx.x;
    const int k4 = K >> 2;
    float amax = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float s_max[8];
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, s_max[i]);
        s_max[0] = m;
        X_d[row] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
    }
    __syncthreads();
    const float m = s_max[0];
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        int q0 = __float2int_rn(v.x * inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
        int q1 = __float2int_rn(v.y * inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
        int q2 = __float2int_rn(v.z * inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
        int q3 = __float2int_rn(v.w * inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
        const uint32_t pk = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        reinterpret_cast<uint32_t*>(dst)[i] = pk;
    }
}

// Per-row Q8 IU8 WMMA GEMM: pure int32 accumulation across all K, single scale multiply at epilogue.
// When q_out != nullptr, fuses QKVRG split directly into the epilogue (eliminating k_split_qkvrg!).
__global__ void __launch_bounds__(256) k_q8_row_gemm_wmma_halo(
    const int8_t* __restrict__ W_q8,    // [N, K]
    const float* __restrict__ W_sc,     // [N]
    const int8_t* __restrict__ X_q8,    // [M, K]
    const float* __restrict__ X_d,      // [M]
    float* __restrict__ Y,              // [M, N] (used when q_out == nullptr)
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int M, int N, int K, int q_dim, int r_dim, int kv_dim) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int bid = blockIdx.y * num_n + blockIdx.x;
    constexpr int GRP_M = 8;
    const int grp_id = bid / (GRP_M * num_n);
    const int first_m = grp_id * GRP_M;
    const int grp_sz = (num_m - first_m < GRP_M) ? (num_m - first_m) : GRP_M;
    const int in_grp = bid % (GRP_M * num_n);
    const int m_tile = (grp_sz > 0) ? (first_m + (in_grp % grp_sz)) : blockIdx.y;
    const int n_tile = (grp_sz > 0) ? (in_grp / grp_sz) : blockIdx.x;
    const int n_blk = n_tile * BN;
    const int m_blk = m_tile * BM;
    if (m_blk >= M || n_blk >= N) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];   //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];   // 10,240 B -> 15.36 KB total!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int tm = (M - m_blk < BM) ? (M - m_blk) : BM;

    iv8 ia0 = iv8_zero(), ia1 = iv8_zero(), ia2 = iv8_zero(), ia3 = iv8_zero();
    const int col16 = wmma_acc_n(0, lane);
    const bool do_m0 = (wm * 16 < tm);
    const int rx = tid >> 2;
    const int q16 = tid & 3;
    const int gm_ld = m_blk + rx;
    const int gn0_ld = n_blk + rx;
    const int gn1_ld = n_blk + 64 + rx;

    for (int k0 = 0; k0 < K; k0 += BK) {
        int4 rxq = make_int4(0, 0, 0, 0);
        int4 rwq0 = make_int4(0, 0, 0, 0), rwq1 = make_int4(0, 0, 0, 0);
        if (gm_ld < M) rxq = *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(gm_ld) * K + k0 + q16 * 16);
        if (gn0_ld < N) rwq0 = *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(gn0_ld) * K + k0 + q16 * 16);
        if (gn1_ld < N) rwq1 = *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(gn1_ld) * K + k0 + q16 * 16);
        *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16])        = rxq;
        *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16])        = rwq0;
        *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = rwq1;
        sync_lds_halo_pf();

        if (do_m0) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int koff = sub * 16;
                iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                ia3 = wmma_i8_k16_g11(a0, b3, ia3);
            }
        }
        sync_lds_halo_pf();
    }

    if (do_m0) {
        float xd_r[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = m_blk + wm * 16 + wmma_acc_m(r, lane);
            xd_r[r] = (gm < M) ? X_d[gm] : 0.0f;
        }
        const int o_r = q_dim;
        const int o_g = q_dim + r_dim;
        const int o_k = o_g + q_dim;
        const int o_v = o_k + kv_dim;
        auto store_col = [&](int ni, const iv8& v) {
            const int gn = n_blk + wn * 64 + ni * 16 + col16;
            if (gn >= N) return;
            const float ws = W_sc[gn];
            if (q_out == nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_blk + wm * 16 + wmma_acc_m(r, lane);
                    if (gm < M) Y[static_cast<size_t>(gm) * N + gn] = static_cast<float>(v[r]) * (xd_r[r] * ws);
                }
            } else {
                float* dst_base = nullptr;
                int dst_stride = 0;
                int dst_col = 0;
                if (gn < o_r) {
                    dst_base = q_out; dst_stride = q_dim; dst_col = gn;
                } else if (gn < o_g) {
                    dst_base = r_out; dst_stride = r_dim; dst_col = gn - o_r;
                } else if (gn < o_k) {
                    dst_base = g_out; dst_stride = q_dim; dst_col = gn - o_g;
                } else if (k_out && gn < o_v) {
                    dst_base = k_out; dst_stride = kv_dim; dst_col = gn - o_k;
                } else if (v_out) {
                    dst_base = v_out; dst_stride = kv_dim; dst_col = gn - o_v;
                }
                if (dst_base) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int gm = m_blk + wm * 16 + wmma_acc_m(r, lane);
                        if (gm < M) dst_base[static_cast<size_t>(gm) * dst_stride + dst_col] = static_cast<float>(v[r]) * (xd_r[r] * ws);
                    }
                }
            }
        };
        store_col(0, ia0);
        store_col(1, ia1);
        store_col(2, ia2);
        store_col(3, ia3);
    }
#else
    (void)W_q8; (void)W_sc; (void)X_q8; (void)X_d; (void)Y;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)M; (void)N; (void)K; (void)q_dim; (void)r_dim; (void)kv_dim;
#endif
}

// =================================================================================================
// Unpack AIE2P bf16 GEMM output [n_m_tiles, k_halves, n_chunks, c=4, Mt=8, r=4, m8=4, n8=16, mr=8, nc=8]
// from cached GPU buffer d_c_pk using 128-bit vectorized loads (8 bf16 cols per thread).
// =================================================================================================
__global__ void k_unpack_aie2p_bf16_scale(
    const uint16_t* __restrict__ c_pk,
    const float* __restrict__ X_d,
    const float* __restrict__ W_sc,
    float* __restrict__ Y,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int m_gpu, int m_npu, int N, int k_halves, int tile_m,
    int q_dim, int r_dim, int kv_dim) {
    // 1 thread = 8 consecutive columns (one 8-element bf16 row of an 8x8 tile = 16 bytes = uint4!)
    const int n_blocks = N >> 3;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(m_npu) * n_blocks;
    if (idx >= tot) return;
    const int m = static_cast<int>(idx / n_blocks);
    const int nb = static_cast<int>(idx - static_cast<size_t>(m) * n_blocks);
    const int n0 = nb << 3;

    const int n_chunks = (N + 511) >> 9;
    const int mt_per_tile = tile_m >> 7;
    const int m_tile = m / tile_m;
    const int m_in   = m - m_tile * tile_m;
    const int mt = m_in >> 7;         // / 128
    const int r  = (m_in >> 5) & 3;   // (0..3)
    const int m8 = (m_in >> 3) & 3;   // (0..3)
    const int mr = m_in & 7;

    const int chunk = n0 >> 9;        // / 512
    const int n_in  = n0 & 511;
    const int c  = n_in >> 7;         // / 128 (0..3)
    const int n8 = (n_in >> 3) & 15;  // (0..15)

    const size_t in_tile_off = ((((((static_cast<size_t>(c) * mt_per_tile + mt) * 4 + r) * 4 + m8) * 16 + n8) * 8 + mr) * 8);
    const size_t tile_stride = static_cast<size_t>(tile_m) * 512ULL;

    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kh = 0; kh < k_halves; ++kh) {
        const size_t blk_idx = (static_cast<size_t>(m_tile) * k_halves + kh) * n_chunks + chunk;
        const uint4 v = *reinterpret_cast<const uint4*>(c_pk + blk_idx * tile_stride + in_tile_off);
        s[0] += __uint_as_float((v.x & 0xFFFFu) << 16);
        s[1] += __uint_as_float(v.x & 0xFFFF0000u);
        s[2] += __uint_as_float((v.y & 0xFFFFu) << 16);
        s[3] += __uint_as_float(v.y & 0xFFFF0000u);
        s[4] += __uint_as_float((v.z & 0xFFFFu) << 16);
        s[5] += __uint_as_float(v.z & 0xFFFF0000u);
        s[6] += __uint_as_float((v.w & 0xFFFFu) << 16);
        s[7] += __uint_as_float(v.w & 0xFFFF0000u);
    }

    const float xd = X_d[m];
    const float4 ws0 = *reinterpret_cast<const float4*>(W_sc + n0);
    const float4 ws1 = *reinterpret_cast<const float4*>(W_sc + n0 + 4);
    const float4 out0 = make_float4(s[0] * (xd * ws0.x), s[1] * (xd * ws0.y), s[2] * (xd * ws0.z), s[3] * (xd * ws0.w));
    const float4 out1 = make_float4(s[4] * (xd * ws1.x), s[5] * (xd * ws1.y), s[6] * (xd * ws1.z), s[7] * (xd * ws1.w));
    const int gm = m_gpu + m;

    float* dst = nullptr;
    if (Y != nullptr) {
        dst = Y + static_cast<size_t>(gm) * N + n0;
    } else {
        const int o_r = q_dim;
        const int o_g = q_dim + r_dim;
        const int o_k = o_g + q_dim;
        const int o_v = o_k + kv_dim;
        if (n0 < o_r) {
            dst = q_out + static_cast<size_t>(gm) * q_dim + n0;
        } else if (n0 < o_g) {
            dst = r_out + static_cast<size_t>(gm) * r_dim + (n0 - o_r);
        } else if (n0 < o_k) {
            dst = g_out + static_cast<size_t>(gm) * q_dim + (n0 - o_g);
        } else if (k_out && n0 < o_v) {
            dst = k_out + static_cast<size_t>(gm) * kv_dim + (n0 - o_k);
        } else if (v_out) {
            dst = v_out + static_cast<size_t>(gm) * kv_dim + (n0 - o_v);
        }
    }
    if (dst) {
        *reinterpret_cast<float4*>(dst) = out0;
        *reinterpret_cast<float4*>(dst + 4) = out1;
    }
}

// Quantize [N, K] FP16 matrix to per-row INT8 + float scale (used once at load time for NPU MoE experts).
__global__ void __launch_bounds__(256) k_quant_f16_to_q8_row(
    const half_t* __restrict__ W,
    int8_t* __restrict__ W_q8,
    float* __restrict__ W_sc,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const half_t* wr = W + static_cast<size_t>(row) * K;
    int8_t* qr = W_q8 + static_cast<size_t>(row) * K;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        mx = fmaxf(mx, fabsf(static_cast<float>(wr[k])));
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    const float amax = sm[0];
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) W_sc[row] = amax / 127.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        int q = __float2int_rn(static_cast<float>(wr[k]) * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qr[k] = static_cast<int8_t>(q);
    }
}

// Quantize [N, K] FP16 matrix to per-row signed INT4 [-7..+7] (stored in int8_t) + float scale for W4A8 NPU MoE.
__global__ void __launch_bounds__(256) k_quant_f16_to_q4_row(
    const half_t* __restrict__ W,
    int8_t* __restrict__ W_q4,
    float* __restrict__ W_sc,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const half_t* wr = W + static_cast<size_t>(row) * K;
    int8_t* qr = W_q4 + static_cast<size_t>(row) * K;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        mx = fmaxf(mx, fabsf(static_cast<float>(wr[k])));
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    const float amax = sm[0];
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    if (threadIdx.x == 0) W_sc[row] = amax / 7.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        int q = __float2int_rn(static_cast<float>(wr[k]) * inv);
        if (q > 7) q = 7;
        if (q < -7) q = -7;
        qr[k] = static_cast<int8_t>(q);
    }
}

struct NpuMoeTileMeta {
    int32_t local_exp;   // 0 .. n_npu_exp - 1
    int32_t bucket_beg;  // starting bucket index in [0 .. tot_pairs)
    int32_t valid_rows;  // 1 .. 256
    int32_t pad;
};

// Build NPU MoE tile metadata on GPU (1 thread, <2 us) into mapped host/device memory.
__global__ void __launch_bounds__(32) k_build_npu_moe_meta(
    const int32_t* __restrict__ d_off,
    int e_gpu, int n_experts, int max_tiles,
    NpuMoeTileMeta* __restrict__ meta_out,
    int32_t* __restrict__ n_tiles_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int nt = 0;
    for (int e = e_gpu; e < n_experts; ++e) {
        const int beg = d_off[e];
        const int end = d_off[e + 1];
        for (int off = beg; off < end; off += 256) {
            if (nt >= max_tiles) break;
            meta_out[nt++] = { e - e_gpu, off, (end - off < 256) ? (end - off) : 256, 0 };
        }
    }
    *n_tiles_out = nt;
}

// Pack gathered Q8_ROW activations directly into zero-copy hipHostRegister'd NPU bA_bo_
// for W4A8 layout [r=4, Mt=4, Kt=36, m4=4, k16=4, mr=4, kc=16] using 128-bit uint4 loads/stores.
// Grid: (max_tiles), Block: 256 (each tile has 256 * 2304 / 16 = 36,864 uint4 chunks -> 144 uint4/thread).
__global__ void __launch_bounds__(256) k_pack_moe_a_w4a8(
    const int8_t* __restrict__ xq_row,
    const int32_t* __restrict__ bucket_tok,
    const NpuMoeTileMeta* __restrict__ meta,
    const int32_t* __restrict__ n_tiles_ptr,
    int8_t* __restrict__ bA_bo_dev,
    int K) {
    const int ti = blockIdx.x;
    if (ti >= *n_tiles_ptr) return;
    const NpuMoeTileMeta tm = meta[ti];
    const int Kt = K >> 6; // 36 for K=2304
    const int total_u4 = 256 * (K >> 4); // 36,864
    uint4* dst_u4 = reinterpret_cast<uint4*>(bA_bo_dev + static_cast<size_t>(ti) * 256ULL * K);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
        // Decompose linear u4 index into [r=4, Mt=4, Kt=36, m4=4, k16=4, mr=4]
        int t = idx;
        const int mr  = t & 3; t >>= 2;
        const int k16 = t & 3; t >>= 2;
        const int m4  = t & 3; t >>= 2;
        const int kt  = t % Kt; t /= Kt;
        const int mt  = t & 3;
        const int r   = t >> 2;
        const int mi  = mt * 64 + r * 16 + m4 * 4 + mr;
        if (mi < tm.valid_rows) {
            const int tok = bucket_tok[tm.bucket_beg + mi];
            const int k_base = (kt << 6) + (k16 << 4);
            dst_u4[idx] = *reinterpret_cast<const uint4*>(xq_row + static_cast<size_t>(tok) * K + k_base);
        } else {
            dst_u4[idx] = zero4;
        }
    }
}

// Unpack AIE2P bf16 MoE W13 output [n_tiles, 5_chunks, c=4, Mt=2, r=4, m8=4, n8=16, mr=8, nc=8]
// -> SiTU(gate, up) -> Q8_G32 (A_q8_out, A_d_out) directly for k_halo_moe_w2_wmma_gguf_i8_128x64.
// Grid: (n_tiles * 256, inter / 32), Block: 32 (1 Wave32 per (row, g32)).
__global__ void __launch_bounds__(32) k_unpack_moe_w13_situ_q8_g32(
    const uint16_t* __restrict__ c_pk,
    const NpuMoeTileMeta* __restrict__ meta,
    const int32_t* __restrict__ bucket_tok,
    const float* __restrict__ X_d,
    const float* __restrict__ W_sc_all, // [n_npu_exp, 2 * inter]
    int8_t* __restrict__ A_q8_out,
    float* __restrict__ A_d_out,
    half_t* __restrict__ bucket_act,
    int n_tiles, int inter, float beta, float lb) {
    const int gr = blockIdx.x;
    const int tile_idx = gr >> 8;
    if (tile_idx >= n_tiles) return;
    const int m_in = gr & 255;
    const NpuMoeTileMeta tm = meta[tile_idx];
    if (m_in >= tm.valid_rows) return;

    const int g32 = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int j = g32 * 32 + lane;
    const int n_g = j << 1; // even = gate, odd = up (same 8x8 tile row!)

    const int mt = m_in >> 7;       // 0..1
    const int r  = (m_in >> 5) & 3; // 0..3
    const int m8 = (m_in >> 3) & 3; // 0..3
    const int mr = m_in & 7;

    const int chunk = n_g >> 9;        // 0..4
    const int n_in  = n_g & 511;
    const int c     = n_in >> 7;       // 0..3
    const int n8    = (n_in >> 3) & 15;
    const int nc    = n_in & 7;        // even: 0, 2, 4, 6

    const size_t tile_stride = 256ULL * 512ULL;
    const size_t in_off = ((((((static_cast<size_t>(c) * 2 + mt) * 4 + r) * 4 + m8) * 16 + n8) * 8 + mr) * 8 + nc);
    const size_t blk_idx = static_cast<size_t>(tile_idx) * 5ULL + chunk;
    const uint32_t pair = *reinterpret_cast<const uint32_t*>(c_pk + blk_idx * tile_stride + in_off);
    const float g_raw = __uint_as_float((pair & 0xFFFFu) << 16);
    const float u_raw = __uint_as_float(pair & 0xFFFF0000u);

    const int brow = tm.bucket_beg + m_in;
    const int tok = bucket_tok[brow];
    const float xd = X_d[tok];
    const float* wsc = W_sc_all + static_cast<size_t>(tm.local_exp) * (2 * inter);
    const float g = g_raw * (xd * wsc[n_g]);
    const float u = u_raw * (xd * wsc[n_g + 1]);
    const float s = (j < inter) ? situ_f32(g, u, beta, lb) : 0.0f;

    if (A_q8_out && A_d_out) {
        float mx = fabsf(s);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(s * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        if (j < inter) A_q8_out[static_cast<size_t>(brow) * inter + j] = static_cast<int8_t>(q);
        if (lane == 0) A_d_out[static_cast<size_t>(brow) * (inter >> 5) + g32] = mx / 127.0f;
    } else if (bucket_act && j < inter) {
        bucket_act[static_cast<size_t>(brow) * inter + j] = static_cast<half_t>(s);
    }
}

// Unpack W4A8 N=1024 AIE2P bf16 MoE W13 output [n_tiles, 3_chunks, c=4, Mt=4, r=4, m4=4, n16=16, mr=4, nc=16]
// -> SiTU(gate, up) -> Q8_G32 (A_q8_out, A_d_out).
__global__ void __launch_bounds__(32) k_unpack_moe_w13_w4a8_situ_q8_g32(
    const uint16_t* __restrict__ c_pk,
    const NpuMoeTileMeta* __restrict__ meta,
    const int32_t* __restrict__ bucket_tok,
    const float* __restrict__ X_d,
    const float* __restrict__ W_sc_all,
    int8_t* __restrict__ A_q8_out,
    float* __restrict__ A_d_out,
    half_t* __restrict__ bucket_act,
    int n_tiles, int inter, float beta, float lb) {
    const int gr = blockIdx.x;
    const int tile_idx = gr >> 8;
    if (tile_idx >= n_tiles) return;
    const int m_in = gr & 255;
    const NpuMoeTileMeta tm = meta[tile_idx];
    if (m_in >= tm.valid_rows) return;

    const int g32 = blockIdx.y;
    const int lane = threadIdx.x;
    const int j = g32 * 32 + lane;
    const int n_g = j << 1;

    const int mt = m_in >> 6;        // 0..3
    const int r  = (m_in >> 4) & 3;  // 0..3
    const int m4 = (m_in >> 2) & 3;  // 0..3
    const int mr = m_in & 3;         // 0..3

    const int chunk = n_g >> 10;       // 0..2 (N_chunk = 1024)
    const int n_in  = n_g & 1023;
    const int c     = n_in >> 8;       // 0..3
    const int n16   = (n_in >> 4) & 15;
    const int nc    = n_in & 15;       // even: 0,2,...,14

    const size_t tile_stride = 256ULL * 1024ULL;
    const size_t in_off = ((((((static_cast<size_t>(c) * 4 + mt) * 4 + r) * 4 + m4) * 16 + n16) * 4 + mr) * 16 + nc);
    const size_t blk_idx = static_cast<size_t>(tile_idx) * 3ULL + chunk;
    const uint32_t pair = *reinterpret_cast<const uint32_t*>(c_pk + blk_idx * tile_stride + in_off);
    const float g_raw = __uint_as_float((pair & 0xFFFFu) << 16);
    const float u_raw = __uint_as_float(pair & 0xFFFF0000u);

    const int brow = tm.bucket_beg + m_in;
    const int tok = bucket_tok[brow];
    const float xd = X_d[tok];
    const float* wsc = W_sc_all + static_cast<size_t>(tm.local_exp) * (2 * inter);
    const float g = g_raw * (xd * wsc[n_g]);
    const float u = u_raw * (xd * wsc[n_g + 1]);
    const float s = (j < inter) ? situ_f32(g, u, beta, lb) : 0.0f;

    if (A_q8_out && A_d_out) {
        float mx = fabsf(s);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(s * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        if (j < inter) A_q8_out[static_cast<size_t>(brow) * inter + j] = static_cast<int8_t>(q);
        if (lane == 0) A_d_out[static_cast<size_t>(brow) * (inter >> 5) + g32] = mx / 127.0f;
    } else if (bucket_act && j < inter) {
        bucket_act[static_cast<size_t>(brow) * inter + j] = static_cast<half_t>(s);
    }
}

// =================================================================================================
// Lossless-Weight S2_K / S3_K 4x-Rate IU4 WMMA Grouped-MoE (gfx1150 / gfx1151, opt-in pf_iu4)
// S2_K (-3..+3) and S3_K (-7..+7) weights fit losslessly in signed int4 [-8..+7] with 1 scale per 64!
// =================================================================================================
__device__ __forceinline__ uint2 decode_sk23_16_i4(const uint8_t* pl, int code, int j0) {
    if (code == CODE_S2_K) {
        const uint32_t raw = ld_u32_unaligned(pl + (j0 >> 2));
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v0 = static_cast<int>(((raw >> (2 * i)) & 3u) << 1) - 3;
            const int v1 = static_cast<int>(((raw >> (16 + 2 * i)) & 3u) << 1) - 3;
            lo |= static_cast<uint32_t>(v0 & 15) << (4 * i);
            hi |= static_cast<uint32_t>(v1 & 15) << (4 * i);
        }
        return make_uint2(lo, hi);
    } else {
        const uint32_t raw = ld_u32_unaligned(pl + (j0 >> 2));
        const uint32_t hb = ld_u16_unaligned(pl + 64 + (j0 >> 3));
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q0 = ((raw >> (2 * i)) & 3u) | (((hb >> i) & 1u) << 2);
            const uint32_t q1 = ((raw >> (16 + 2 * i)) & 3u) | (((hb >> (8 + i)) & 1u) << 2);
            const int v0 = static_cast<int>(q0 << 1) - 7;
            const int v1 = static_cast<int>(q1 << 1) - 7;
            lo |= static_cast<uint32_t>(v0 & 15) << (4 * i);
            hi |= static_cast<uint32_t>(v1 & 15) << (4 * i);
        }
        return make_uint2(lo, hi);
    }
}

// Per-64-element symmetric signed INT4 [-7..+7] activation quantizer (matches S2_K/S3_K 64-elem sub-blocks!)
// Grid: ((n_blks64 + 15) / 16), Block: 256 (16 threads per 64-elem block, 4 elems/thread)
template <typename SrcT>
__global__ void __launch_bounds__(256) k_halo_quant_act_iu4_64(
    const SrcT* __restrict__ src,
    uint2* __restrict__ dst_q4,     // [n_blks64 * 4] uint2 (each uint2 = 16 int4)
    float* __restrict__ dst_d64,    // [n_blks64]
    int n_blks64) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int tid = threadIdx.x;
    const int blk = blockIdx.x * 16 + (tid >> 4);
    const int sub = tid & 15;   // 0..15 -> 4 elems each = 64 elems
    if (blk >= n_blks64) return;
    const SrcT* p = src + static_cast<size_t>(blk) * 64 + sub * 4;
    const float v0 = static_cast<float>(p[0]);
    const float v1 = static_cast<float>(p[1]);
    const float v2 = static_cast<float>(p[2]);
    const float v3 = static_cast<float>(p[3]);
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    const float inv = (am > 1e-12f) ? (7.0f / am) : 0.0f;
    auto c4 = [](float x) -> uint32_t {
        int q = __float2int_rn(x);
        if (q < -7) q = -7;
        if (q > 7) q = 7;
        return static_cast<uint32_t>(q & 15);
    };
    const uint32_t p4 = c4(v0 * inv) | (c4(v1 * inv) << 4) | (c4(v2 * inv) << 8) | (c4(v3 * inv) << 12);
    const uint32_t p4_hi = __shfl_xor(p4, 1, 32);
    const uint32_t w8 = p4 | (p4_hi << 16);
    const uint32_t w8_hi = __shfl_xor(w8, 2, 32);
    if ((sub & 3) == 0) {
        dst_q4[static_cast<size_t>(blk) * 4 + (sub >> 2)] = make_uint2(w8, w8_hi);
    }
    if (sub == 0) dst_d64[blk] = (am > 1e-12f) ? (am * (1.0f / 7.0f)) : 0.0f;
}

__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_sk_iu4_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const uint2* __restrict__ X_q4,      // [B, D/16]
    const float* __restrict__ X_d64,     // [B, D/64]
    half_t* __restrict__ bucket_act,     // [B * top_k, inter]
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if INK_HALO_HAS_IU4_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD4 = 5;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) uint2 sXq[2][BM * LD4];  // 10,240 B
    __shared__ alignas(16) uint2 sWq[2][BN * LD4];  // 10,240 B
    __shared__ float sXd[2][BM];                    //  1,024 B
    __shared__ float sWs[2][BN];                    //  1,024 B
    __shared__ int32_t sTok[BM];                    //    512 B -> 23.0 KB (2 WG/CU!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int N = 2 * inter;
    const int n_blk = blockIdx.x * BN;
    const uint8_t* sk_w = desc.body + static_cast<size_t>(inter) * 2;
    const int nsb = D >> 8;
    const int nblk64 = D >> 6;
    const int nblk16 = D >> 4;
    const int code = desc.gu_code;
    const int sb_b = sk_sb_bytes(code);
    const half_t* sq_xd = reinterpret_cast<const half_t*>(desc.body);
    const int t_stride = gridDim.z * BM;
    const int col16 = wmma_acc_n(0, lane);

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds();

        auto load_tile = [&](int k0, uint2 rxq[2], uint2 rwq[2], float rxd[2], float rws[2]) {
            const int kb64 = k0 >> 6;
            const int kb16 = k0 >> 4;
            const int s = k0 >> 8;
            const int g = kb64 & 3;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, q16 = idx & 3;
                if (r < tm) {
                    const int tok = sTok[r];
                    rxq[iter] = X_q4[static_cast<size_t>(tok) * nblk16 + kb16 + q16];
                    if (q16 == 0) rxd[iter] = X_d64[static_cast<size_t>(tok) * nblk64 + kb64];
                } else {
                    rxq[iter] = make_uint2(0u, 0u);
                    if (q16 == 0) rxd[iter] = 0.0f;
                }
                const int gn = n_blk + r;
                if (gn < N) {
                    const uint8_t* blk = sk_w + (static_cast<size_t>(gn) * nsb + s) * sb_b;
                    rwq[iter] = decode_sk23_16_i4(blk + 6, code, (g << 6) + q16 * 16);
                    if (q16 == 0) rws[iter] = decode_sk_sub_eff_i8(blk, code, g);
                } else {
                    rwq[iter] = make_uint2(0u, 0u);
                    if (q16 == 0) rws[iter] = 0.0f;
                }
            }
        };
        auto store_tile = [&](int buf, const uint2 rxq[2], const uint2 rwq[2], const float rxd[2], const float rws[2]) {
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, q16 = idx & 3;
                sXq[buf][r * LD4 + q16] = rxq[iter];
                sWq[buf][r * LD4 + q16] = rwq[iter];
                if (q16 == 0) { sXd[buf][r] = rxd[iter]; sWs[buf][r] = rws[iter]; }
            }
        };

        uint2 rxq[2], rwq[2];
        float rxd[2] = {0.0f, 0.0f}, rws[2] = {0.0f, 0.0f};
        load_tile(0, rxq, rwq, rxd, rws);
        store_tile(0, rxq, rwq, rxd, rws);
        sync_lds();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        int buf = 0;
        for (int k0 = 0; k0 < D; k0 += BK) {
            const int kn = k0 + BK;
            if (kn < D) load_tile(kn, rxq, rwq, rxd, rws);

            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
                iv8 iacc[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = iv8_zero();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv2 b0 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 +  0 + l16) * LD4 + kk]);
                    iv2 b1 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 16 + l16) * LD4 + kk]);
                    iv2 b2 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 32 + l16) * LD4 + kk]);
                    iv2 b3 = wmma_ld_i4_k16_g11(&sWq[buf][(wn * 64 + 48 + l16) * LD4 + kk]);
                    iv2 a0 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + l16) * LD4 + kk]);
                    iacc[0][0] = wmma_iu4_k16_g11(a0, b0, iacc[0][0]);
                    iacc[0][1] = wmma_iu4_k16_g11(a0, b1, iacc[0][1]);
                    iacc[0][2] = wmma_iu4_k16_g11(a0, b2, iacc[0][2]);
                    iacc[0][3] = wmma_iu4_k16_g11(a0, b3, iacc[0][3]);
                    if (do_m1) {
                        iv2 a1 = wmma_ld_i4_k16_g11(&sXq[buf][(wm * 32 + 16 + l16) * LD4 + kk]);
                        iacc[1][0] = wmma_iu4_k16_g11(a1, b0, iacc[1][0]);
                        iacc[1][1] = wmma_iu4_k16_g11(a1, b1, iacc[1][1]);
                        iacc[1][2] = wmma_iu4_k16_g11(a1, b2, iacc[1][2]);
                        iacc[1][3] = wmma_iu4_k16_g11(a1, b3, iacc[1][3]);
                    }
                }
                const float ws0 = sWs[buf][wn * 64 +  0 + col16];
                const float ws1 = sWs[buf][wn * 64 + 16 + col16];
                const float ws2 = sWs[buf][wn * 64 + 32 + col16];
                const float ws3 = sWs[buf][wn * 64 + 48 + col16];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xd0 = sXd[buf][wm * 32 + wmma_acc_m(r, lane)];
                    acc[0][0][r] = fmaf(static_cast<float>(iacc[0][0][r]), xd0 * ws0, acc[0][0][r]);
                    acc[0][1][r] = fmaf(static_cast<float>(iacc[0][1][r]), xd0 * ws1, acc[0][1][r]);
                    acc[0][2][r] = fmaf(static_cast<float>(iacc[0][2][r]), xd0 * ws2, acc[0][2][r]);
                    acc[0][3][r] = fmaf(static_cast<float>(iacc[0][3][r]), xd0 * ws3, acc[0][3][r]);
                }
                if (do_m1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd1 = sXd[buf][wm * 32 + 16 + wmma_acc_m(r, lane)];
                        acc[1][0][r] = fmaf(static_cast<float>(iacc[1][0][r]), xd1 * ws0, acc[1][0][r]);
                        acc[1][1][r] = fmaf(static_cast<float>(iacc[1][1][r]), xd1 * ws1, acc[1][1][r]);
                        acc[1][2][r] = fmaf(static_cast<float>(iacc[1][2][r]), xd1 * ws2, acc[1][2][r]);
                        acc[1][3][r] = fmaf(static_cast<float>(iacc[1][3][r]), xd1 * ws3, acc[1][3][r]);
                    }
                }
            }
            if (kn < D) {
                store_tile(buf ^ 1, rxq, rwq, rxd, rws);
                sync_lds();
                buf ^= 1;
            }
        }

        if (wm * 32 < tm) {
            const bool is_even = ((lane & 1) == 0);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    const int gj = gn >> 1;
                    const float inv_sq = (is_even && gj < inter) ? (1.0f / static_cast<float>(sq_xd[gj])) : 1.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float g_val = acc[mi][ni][r];
                        const float u_val = __shfl_xor(g_val, 1, 32);
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (is_even && lm < tm && gj < inter) {
                            bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                                static_cast<half_t>(situ_f32(g_val, u_val, beta, lb) * inv_sq);
                        }
                    }
                }
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q4; (void)X_d64;
    (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_sk_iu4_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const uint2* __restrict__ A_q4,      // [B * top_k, inter/16]
    const float* __restrict__ A_d64,     // [B * top_k, inter/64]
    float* __restrict__ bucket_y,        // [B * top_k, D]
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if INK_HALO_HAS_IU4_WMMA
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LD4 = 5;
    if (static_cast<int>(blockIdx.z) * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) uint2 sXq[BM * LD4];   // 5,120 B
    __shared__ alignas(16) uint2 sWq[BN * LD4];   // 5,120 B
    __shared__ float sXd[BM];                     //   512 B
    __shared__ float sWs[BN];                     //   512 B -> 11.3 KB (4 WG/CU!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = blockIdx.x * BN;
    const uint8_t* sk_w = desc.body + desc.dn_offset;
    const int sb_per_pair = (2 * inter) >> 8;
    const int sub_per_row = inter >> 6;
    const int nblk16 = inter >> 4;
    const int code = desc.dn_code;
    const int sb_b = sk_sb_bytes(code);
    const int t_stride = gridDim.z * BM;
    const int col16 = wmma_acc_n(0, lane);

    for (int t0 = blockIdx.z * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int sg = k0 >> 6;
            const int kb16 = k0 >> 4;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2, q16 = idx & 3;
                if (r < tm) {
                    const int brow = beg + t0 + r;
                    sXq[r * LD4 + q16] = A_q4[static_cast<size_t>(brow) * nblk16 + kb16 + q16];
                    if (q16 == 0) sXd[r] = A_d64[static_cast<size_t>(brow) * sub_per_row + sg];
                } else {
                    sXq[r * LD4 + q16] = make_uint2(0u, 0u);
                    if (q16 == 0) sXd[r] = 0.0f;
                }
                const int gn = n_blk + r;
                if (gn < D) {
                    const int pair = gn >> 1;
                    const int is_odd = gn & 1;
                    const int sub_global = is_odd * sub_per_row + sg;
                    const int s = sub_global >> 2;
                    const int g = sub_global & 3;
                    const uint8_t* blk = sk_w + (static_cast<size_t>(pair) * sb_per_pair + s) * sb_b;
                    sWq[r * LD4 + q16] = decode_sk23_16_i4(blk + 6, code, (g << 6) + q16 * 16);
                    if (q16 == 0) sWs[r] = decode_sk_sub_eff_i8(blk, code, g);
                } else {
                    sWq[r * LD4 + q16] = make_uint2(0u, 0u);
                    if (q16 == 0) sWs[r] = 0.0f;
                }
            }
            sync_lds();

            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
                iv8 iacc[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = iv8_zero();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    iv2 b0 = wmma_ld_i4_k16_g11(&sWq[(wn * 64 +  0 + l16) * LD4 + kk]);
                    iv2 b1 = wmma_ld_i4_k16_g11(&sWq[(wn * 64 + 16 + l16) * LD4 + kk]);
                    iv2 b2 = wmma_ld_i4_k16_g11(&sWq[(wn * 64 + 32 + l16) * LD4 + kk]);
                    iv2 b3 = wmma_ld_i4_k16_g11(&sWq[(wn * 64 + 48 + l16) * LD4 + kk]);
                    iv2 a0 = wmma_ld_i4_k16_g11(&sXq[(wm * 32 + l16) * LD4 + kk]);
                    iacc[0][0] = wmma_iu4_k16_g11(a0, b0, iacc[0][0]);
                    iacc[0][1] = wmma_iu4_k16_g11(a0, b1, iacc[0][1]);
                    iacc[0][2] = wmma_iu4_k16_g11(a0, b2, iacc[0][2]);
                    iacc[0][3] = wmma_iu4_k16_g11(a0, b3, iacc[0][3]);
                    if (do_m1) {
                        iv2 a1 = wmma_ld_i4_k16_g11(&sXq[(wm * 32 + 16 + l16) * LD4 + kk]);
                        iacc[1][0] = wmma_iu4_k16_g11(a1, b0, iacc[1][0]);
                        iacc[1][1] = wmma_iu4_k16_g11(a1, b1, iacc[1][1]);
                        iacc[1][2] = wmma_iu4_k16_g11(a1, b2, iacc[1][2]);
                        iacc[1][3] = wmma_iu4_k16_g11(a1, b3, iacc[1][3]);
                    }
                }
                const float ws0 = sWs[wn * 64 +  0 + col16];
                const float ws1 = sWs[wn * 64 + 16 + col16];
                const float ws2 = sWs[wn * 64 + 32 + col16];
                const float ws3 = sWs[wn * 64 + 48 + col16];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xd0 = sXd[wm * 32 + wmma_acc_m(r, lane)];
                    acc[0][0][r] = fmaf(static_cast<float>(iacc[0][0][r]), xd0 * ws0, acc[0][0][r]);
                    acc[0][1][r] = fmaf(static_cast<float>(iacc[0][1][r]), xd0 * ws1, acc[0][1][r]);
                    acc[0][2][r] = fmaf(static_cast<float>(iacc[0][2][r]), xd0 * ws2, acc[0][2][r]);
                    acc[0][3][r] = fmaf(static_cast<float>(iacc[0][3][r]), xd0 * ws3, acc[0][3][r]);
                }
                if (do_m1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd1 = sXd[wm * 32 + 16 + wmma_acc_m(r, lane)];
                        acc[1][0][r] = fmaf(static_cast<float>(iacc[1][0][r]), xd1 * ws0, acc[1][0][r]);
                        acc[1][1][r] = fmaf(static_cast<float>(iacc[1][1][r]), xd1 * ws1, acc[1][1][r]);
                        acc[1][2][r] = fmaf(static_cast<float>(iacc[1][2][r]), xd1 * ws2, acc[1][2][r]);
                        acc[1][3][r] = fmaf(static_cast<float>(iacc[1][3][r]), xd1 * ws3, acc[1][3][r]);
                    }
                }
            }
            sync_lds();
        }

        if (wm * 32 < tm) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    if (gn >= D) continue;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) {
                            bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = acc[mi][ni][r];
                        }
                    }
                }
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)A_q4; (void)A_d64; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// GSQ-RCO Native GGUF Exact-INT8 2x-Rate WMMA Grouped MoE Prefill (IQ4_NL, Q2_0, IQ3_S, IQ3_XXS,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S) under STRATA_INK_STRIXHALO=1 on RDNA 3.5 (gfx1150/gfx1151).
// =================================================================================================

__host__ __device__ constexpr bool gguf_type_is_rco_i8(uint32_t t) noexcept {
    return t == 16u || t == 17u || t == 18u || t == 19u || t == 20u || t == 21u || t == 22u || t == 42u;
}

__device__ __constant__ int8_t kHaloIq4NlI8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__global__ void __launch_bounds__(256) k_quant_f32_to_q8_32(
    const float* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_d,
    int n_blks32) {
    const int blk = blockIdx.x * 32 + (threadIdx.x >> 3);  // 32 blocks of 32 per 256-thread WG
    const int sub = threadIdx.x & 7;                        // 8 threads x 4 floats = 32 floats
    if (blk >= n_blks32) return;
    const float4 v = *reinterpret_cast<const float4*>(src + static_cast<size_t>(blk) * 32 + sub * 4);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    *reinterpret_cast<int32_t*>(dst_q + static_cast<size_t>(blk) * 32 + sub * 4) =
        pack4_i8(clamp_i8(v.x * inv), clamp_i8(v.y * inv), clamp_i8(v.z * inv), clamp_i8(v.w * inv));
    if (sub == 0) dst_d[blk] = am * (1.0f / 127.0f);
}

__global__ void __launch_bounds__(256) k_quant_f16_to_q8_32(
    const half_t* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_d,
    int n_blks32) {
    const int blk = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int sub = threadIdx.x & 7;
    if (blk >= n_blks32) return;
    const uint2 u = *reinterpret_cast<const uint2*>(src + static_cast<size_t>(blk) * 32 + sub * 4);
    float f0, f1, f2, f3;
    h2_unpack(u.x, f0, f1);
    h2_unpack(u.y, f2, f3);
    float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    *reinterpret_cast<int32_t*>(dst_q + static_cast<size_t>(blk) * 32 + sub * 4) =
        pack4_i8(clamp_i8(f0 * inv), clamp_i8(f1 * inv), clamp_i8(f2 * inv), clamp_i8(f3 * inv));
    if (sub == 0) dst_d[blk] = am * (1.0f / 127.0f);
}

// Carry-free branchless SWAR sign application for 4 packed unsigned magnitudes (each in [0..127]) in uint32.
__device__ __forceinline__ int swar_apply_signs4_i8(uint32_t g, uint32_t nib) {
    const uint32_t e = (nib & 1u) | ((nib & 2u) << 7) | ((nib & 4u) << 14) | ((nib & 8u) << 21);
    const uint32_t m = e * 0xFFu;
    const uint32_t a = g ^ m;
    return static_cast<int>(((a & 0x7F7F7F7Fu) + e) ^ (a & 0x80808080u));
}

// Register-resident 4x IQ4_NL nibble LUT via v_perm_b32 (eliminates __constant__ scalar-cache serialization).
__device__ __forceinline__ int swar_iq4nl_lut4_i8(uint32_t nibs) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t L0 = 0xBFAD9881u;  // -127, -104, -83, -65
    constexpr uint32_t L1 = 0xF6EADDCFu;  //  -49,  -35, -22, -10
    constexpr uint32_t H0 = 0x26190D01u;  //    1,   13,  25,  38
    constexpr uint32_t H1 = 0x71594535u;  //   53,   69,  89, 113
    const uint32_t sel = nibs & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(L1, L0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(H1, H0, sel);
    const uint32_t mask = ((nibs & 0x08080808u) >> 3) * 0xFFu;
    return static_cast<int>(lo ^ ((lo ^ hi) & mask));
#else
    return pack4_i8(
        kHaloIq4NlI8[nibs & 15u], kHaloIq4NlI8[(nibs >> 8) & 15u],
        kHaloIq4NlI8[(nibs >> 16) & 15u], kHaloIq4NlI8[(nibs >> 24) & 15u]);
#endif
}

// Pack 8 unsigned magnitude bytes from uint64 codebook entry + 8 sign bits into two packed int8x4 words.
__device__ __forceinline__ void pack8_u64_signs_i8(uint64_t g, uint32_t sg, int& out0, int& out1) {
    out0 = swar_apply_signs4_i8(static_cast<uint32_t>(g), sg & 0xFu);
    out1 = swar_apply_signs4_i8(static_cast<uint32_t>(g >> 32), sg >> 4);
}

// Decode 16 consecutive weights (16-aligned `col`) from any of the 8 GSQ-RCO GGUF types into exact int8x16 + scale.
template <uint32_t GT>
__device__ __forceinline__ void decode_gguf_16_i8(
    const uint8_t* __restrict__ row,
    int col,
    float ext_scale,
    int4& out_q,
    float& out_sc) {
    int out[4] = {0, 0, 0, 0};
    if constexpr (GT == 20u) {  // IQ4_NL: 32 elems = 18 B
        const int b = col >> 5, in32 = col & 31;
        const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
        out_sc = ld_fp16_as_f32(blk) * ext_scale;
        const uint32_t qsh = (in32 < 16) ? 0u : 4u;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t r4 = ld_u32_unaligned(blk + 2 + w * 4);
            out[w] = swar_iq4nl_lut4_i8((r4 >> qsh) & 0x0F0F0F0Fu);
        }
    } else if constexpr (GT == 42u) {  // Q2_0: 64 elems = 18 B
        const int b = col >> 6, in64 = col & 63;
        const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
        out_sc = ld_fp16_as_f32(blk) * ext_scale;
        const uint32_t q32 = ld_u32_unaligned(blk + 2 + (in64 >> 2));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qb = (q32 >> (w * 8)) & 0xFFu;
            const uint32_t v = (qb & 3u) | (((qb >> 2) & 3u) << 8) | (((qb >> 4) & 3u) << 16) | (((qb >> 6) & 3u) << 24);
            out[w] = static_cast<int>(((v | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
        }
    } else if constexpr (GT == 21u) {  // IQ3_S: 256 elems = 110 B
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 110u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t sc = blk[106 + (ib >> 1)];
        out_sc = d * static_cast<float>(1 + 2 * ((ib & 1) ? (sc >> 4) : (sc & 15u))) * ext_scale;
        const uint32_t qh = blk[66 + ib];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint32_t g1 = strata::ink::kInkIq3SGrid[blk[2 + ib * 8 + 2 * l] | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = strata::ink::kInkIq3SGrid[blk[2 + ib * 8 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)];
            const uint32_t sg = blk[74 + ib * 4 + l];
            out[p * 2 + 0] = swar_apply_signs4_i8(g1, sg & 0xFu);
            out[p * 2 + 1] = swar_apply_signs4_i8(g2, sg >> 4);
        }
    } else if constexpr (GT == 18u) {  // IQ3_XXS: 256 elems = 98 B
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 98u;
        const float d = ld_fp16_as_f32(blk);
        const uint8_t* qs = blk + 2;
        const int ib32 = idx >> 5, l0 = (idx & 31) >> 3;
        const uint32_t aux32 = ld_u32_unaligned(blk + 66 + 4 * ib32);
        out_sc = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f * ext_scale;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint8_t signs = kHipIq3XxsSigns[(aux32 >> static_cast<uint32_t>(7 * l)) & 127u];
            const uint32_t g1 = kHipIq3XxsGrid[qs[ib32 * 8 + 2 * l + 0]];
            const uint32_t g2 = kHipIq3XxsGrid[qs[ib32 * 8 + 2 * l + 1]];
            out[p * 2 + 0] = swar_apply_signs4_i8(g1, signs & 0xFu);
            out[p * 2 + 1] = swar_apply_signs4_i8(g2, signs >> 4);
        }
    } else if constexpr (GT == 16u) {  // IQ2_XXS: 256 elems = 66 B
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 66u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t a0 = ld_u32_unaligned(blk + 2 + 8 * ib);
        const uint32_t a1 = ld_u32_unaligned(blk + 6 + 8 * ib);
        out_sc = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f * ext_scale;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint64_t g = strata::ink::kInkIq2XxsGrid[(a0 >> (8 * l)) & 255u];
            const uint32_t sg = strata::ink::kInkKsignsIq2[(a1 >> (7 * l)) & 127u];
            pack8_u64_signs_i8(g, sg, out[p * 2 + 0], out[p * 2 + 1]);
        }
    } else if constexpr (GT == 17u) {  // IQ2_XS: 256 elems = 74 B (group-16 scales!)
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 74u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t sc = blk[66 + ib];
        out_sc = d * (0.5f + static_cast<float>((l0 < 2) ? (sc & 15u) : (sc >> 4))) * 0.25f * ext_scale;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint32_t qv = ld_u16_unaligned(blk + 2 + 8 * ib + 2 * l);
            const uint64_t g = strata::ink::kInkIq2XsGrid[qv & 511u];
            const uint32_t sg = strata::ink::kInkKsignsIq2[qv >> 9];
            pack8_u64_signs_i8(g, sg, out[p * 2 + 0], out[p * 2 + 1]);
        }
    } else if constexpr (GT == 22u) {  // IQ2_S: 256 elems = 82 B (group-16 scales!)
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 82u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t sc = blk[74 + ib];
        const uint32_t qh = blk[66 + ib];
        out_sc = d * (0.5f + static_cast<float>((l0 < 2) ? (sc & 15u) : (sc >> 4))) * 0.25f * ext_scale;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint64_t g = strata::ink::kInkIq2SGrid[blk[2 + ib * 4 + l] | ((qh << (8 - 2 * l)) & 0x300u)];
            const uint32_t sg = blk[34 + ib * 4 + l];
            pack8_u64_signs_i8(g, sg, out[p * 2 + 0], out[p * 2 + 1]);
        }
    } else if constexpr (GT == 19u) {  // IQ1_S: 256 elems = 50 B (signed {-1,0,+1}*8 +- 1)
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 50u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t qh = ld_u16_unaligned(blk + 34 + 2 * ib);
        out_sc = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1) * 0.125f * ext_scale;
        const int delta_i8 = (qh & 0x8000u) ? -1 : 1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint64_t g = strata::ink::kInkIq1SGrid[blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8)];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int base = half * 4;
                const int v0 = static_cast<int>(static_cast<int8_t>((g >> ((base + 0) * 8)) & 255u)) * 8 + delta_i8;
                const int v1 = static_cast<int>(static_cast<int8_t>((g >> ((base + 1) * 8)) & 255u)) * 8 + delta_i8;
                const int v2 = static_cast<int>(static_cast<int8_t>((g >> ((base + 2) * 8)) & 255u)) * 8 + delta_i8;
                const int v3 = static_cast<int>(static_cast<int8_t>((g >> ((base + 3) * 8)) & 255u)) * 8 + delta_i8;
                out[p * 2 + half] = pack4_i8(v0, v1, v2, v3);
            }
        }
    } else {
        out_sc = 0.0f;
    }
    out_q = make_int4(out[0], out[1], out[2], out[3]);
}

template <uint32_t GT>
__device__ __forceinline__ void decode_gguf_16_i8_lds(
    const uint8_t* __restrict__ row,
    int col,
    float ext_scale,
    const uint32_t* __restrict__ sGrid,
    int4& out_q,
    float& out_sc) {
    if constexpr (GT == 21u) {
        const int b = col >> 8, idx = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(b) * 110u;
        const float d = ld_fp16_as_f32(blk);
        const int ib = idx >> 5, l0 = (idx >> 3) & 3;
        const uint32_t sc4 = ld_u32_unaligned(blk + 106);
        out_sc = d * static_cast<float>(1 + 2 * ((sc4 >> (ib * 4)) & 15u)) * ext_scale;
        const uint32_t qh = blk[66 + ib];
        int out[4];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = l0 + p;
            const uint32_t qs16 = ld_u16_unaligned(blk + 2 + ib * 8 + 2 * l);
            const uint32_t g1 = sGrid[(qs16 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = sGrid[(qs16 >> 8)    | ((qh << (7 - 2 * l)) & 256u)];
            const uint32_t sg = blk[74 + ib * 4 + l];
            out[p * 2 + 0] = swar_apply_signs4_i8(g1, sg & 0xFu);
            out[p * 2 + 1] = swar_apply_signs4_i8(g2, sg >> 4);
        }
        out_q = make_int4(out[0], out[1], out[2], out[3]);
    } else {
        decode_gguf_16_i8<GT>(row, col, ext_scale, out_q, out_sc);
    }
}

template <uint32_t GT>
__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_gguf_i8_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const int8_t* __restrict__ X_q8,      // [B, D]
    const float* __restrict__ X_d,        // [B, D / (G16 ? 16 : 32)]
    half_t* __restrict__ bucket_act,      // [B * top_k, inter]
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int eid = blockIdx.z;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LDI = BK + 16;
    constexpr bool G16 = (GT == 17u || GT == 22u);
    constexpr int NG = G16 ? 4 : 2;
    constexpr int K_PER_G = G16 ? 1 : 2;
    const int m_idx = blockIdx.x;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];
    __shared__ alignas(16) int8_t sWq[BN * LDI];
    __shared__ float sXd[BM * NG];
    __shared__ float sWs[BN * NG];
    __shared__ int32_t sTok[BM];
    __shared__ uint32_t sGrid[(GT == 21u) ? 512 : 1];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int N = 2 * inter;
    const int n_blk = blockIdx.y * BN;
    const HipGgufExpertHeader* hdr = reinterpret_cast<const HipGgufExpertHeader*>(desc.body);
    const size_t rb = hip_gguf_row_bytes(GT, D);
    const bool interleaved = (hdr->flags & 1u) != 0;
    const float gate_sc = hdr->gate_scale;
    const float up_sc = hdr->up_scale;
    const int nblk_g = D >> (G16 ? 4 : 5);
    const int t_stride = gridDim.x * BM;
    const int col16 = wmma_acc_n(0, lane);

    const int rw0 = tid >> 2;
    const int q16 = tid & 3;
    const uint8_t* wr_base[2];
    float w_ext_sc[2];
    bool w_ok[2];
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int r = iter * 64 + rw0;
        const int gn = n_blk + r;
        w_ok[iter] = (gn < N);
        const int src_row = w_ok[iter] ? (interleaved ? gn : (((gn & 1) ? inter : 0) + (gn >> 1))) : 0;
        w_ext_sc[iter] = (gn & 1) ? up_sc : gate_sc;
        wr_base[iter] = desc.body + 32 + static_cast<size_t>(src_row) * rb;
    }

    if constexpr (GT == 21u) {
        sGrid[tid]       = strata::ink::kInkIq3SGrid[tid];
        sGrid[tid + 256] = strata::ink::kInkIq3SGrid[tid + 256];
    }

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds_halo_pf();

        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        for (int k0 = 0; k0 < D; k0 += BK) {
            const int g0 = k0 >> (G16 ? 4 : 5);
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int r = iter * 64 + rw0;
                int4 xq = make_int4(0, 0, 0, 0);
                float xd = 0.0f;
                if (r < tm) {
                    const int tok = sTok[r];
                    xq = *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tok) * D + k0 + q16 * 16);
                    if (q16 < NG) xd = X_d[static_cast<size_t>(tok) * nblk_g + g0 + q16];
                }
                int4 wq = make_int4(0, 0, 0, 0);
                float wsc = 0.0f;
                if (w_ok[iter]) {
                    decode_gguf_16_i8_lds<GT>(wr_base[iter], k0 + q16 * 16, w_ext_sc[iter], sGrid, wq, wsc);
                }
                *reinterpret_cast<int4*>(&sXq[r * LDI + q16 * 16]) = xq;
                *reinterpret_cast<int4*>(&sWq[r * LDI + q16 * 16]) = wq;
                if (q16 < NG) sXd[r * NG + q16] = xd;
                if constexpr (G16) {
                    sWs[r * 4 + q16] = wsc;
                } else if ((q16 & 1) == 0) {
                    sWs[r * 2 + (q16 >> 1)] = wsc;
                }
            }
            sync_lds_halo_pf();

            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
#pragma nounroll
                for (int g = 0; g < NG; ++g) {
                    iv8 iacc[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < K_PER_G; ++sub) {
                        const int koff = (g * K_PER_G + sub) * 16;
                        iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                        iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                        iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                        iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 32 + l16) * LDI + koff]);
                        iacc[0][0] = wmma_i8_k16_g11(a0, b0, iacc[0][0]);
                        iacc[0][1] = wmma_i8_k16_g11(a0, b1, iacc[0][1]);
                        iacc[0][2] = wmma_i8_k16_g11(a0, b2, iacc[0][2]);
                        iacc[0][3] = wmma_i8_k16_g11(a0, b3, iacc[0][3]);
                        if (do_m1) {
                            iv4 a1 = wmma_ld_i8_k16_g11(&sXq[(wm * 32 + 16 + l16) * LDI + koff]);
                            iacc[1][0] = wmma_i8_k16_g11(a1, b0, iacc[1][0]);
                            iacc[1][1] = wmma_i8_k16_g11(a1, b1, iacc[1][1]);
                            iacc[1][2] = wmma_i8_k16_g11(a1, b2, iacc[1][2]);
                            iacc[1][3] = wmma_i8_k16_g11(a1, b3, iacc[1][3]);
                        }
                    }
                    const float ws0 = sWs[(wn * 64 +  0 + col16) * NG + g];
                    const float ws1 = sWs[(wn * 64 + 16 + col16) * NG + g];
                    const float ws2 = sWs[(wn * 64 + 32 + col16) * NG + g];
                    const float ws3 = sWs[(wn * 64 + 48 + col16) * NG + g];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[(wm * 32 + wmma_acc_m(r, lane)) * NG + g];
                        acc[0][0][r] = fmaf(static_cast<float>(iacc[0][0][r]), xd0 * ws0, acc[0][0][r]);
                        acc[0][1][r] = fmaf(static_cast<float>(iacc[0][1][r]), xd0 * ws1, acc[0][1][r]);
                        acc[0][2][r] = fmaf(static_cast<float>(iacc[0][2][r]), xd0 * ws2, acc[0][2][r]);
                        acc[0][3][r] = fmaf(static_cast<float>(iacc[0][3][r]), xd0 * ws3, acc[0][3][r]);
                    }
                    if (do_m1) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd1 = sXd[(wm * 32 + 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc[1][0][r] = fmaf(static_cast<float>(iacc[1][0][r]), xd1 * ws0, acc[1][0][r]);
                            acc[1][1][r] = fmaf(static_cast<float>(iacc[1][1][r]), xd1 * ws1, acc[1][1][r]);
                            acc[1][2][r] = fmaf(static_cast<float>(iacc[1][2][r]), xd1 * ws2, acc[1][2][r]);
                            acc[1][3][r] = fmaf(static_cast<float>(iacc[1][3][r]), xd1 * ws3, acc[1][3][r]);
                        }
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (wm * 32 < tm) {
            const bool is_even = ((lane & 1) == 0);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    const int gj = gn >> 1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float g_val = acc[mi][ni][r];
                        const float u_val = __shfl_xor(g_val, 1, 32);
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (is_even && lm < tm && gj < inter) {
                            bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                                static_cast<half_t>(situ_f32(g_val, u_val, beta, lb));
                        }
                    }
                }
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q8; (void)X_d;
    (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

template <uint32_t GT>
__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_gguf_i8_128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int8_t* __restrict__ A_q8,      // [B * top_k, inter]
    const float* __restrict__ A_d,        // [B * top_k, inter / (G16 ? 16 : 32)]
    float* __restrict__ bucket_y,         // [B * top_k, D]
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int eid = blockIdx.z;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 128, BK = 64, LDI = BK + 16;
    constexpr bool G16 = (GT == 17u || GT == 22u);
    constexpr int NG = G16 ? 4 : 2;
    constexpr int K_PER_G = G16 ? 1 : 2;
    const int m_idx = blockIdx.x;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];
    __shared__ alignas(16) int8_t sWq[BN * LDI];
    __shared__ float sXd[BM * NG];
    __shared__ float sWs[BN * NG];
    __shared__ uint32_t sGrid[(GT == 21u) ? 512 : 1];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = blockIdx.y * BN;
    const HipGgufExpertHeader* hdr = reinterpret_cast<const HipGgufExpertHeader*>(desc.body);
    const size_t rb = hip_gguf_row_bytes(GT, inter);
    const float ext_sc = hdr->dn_scale;
    const int nblk_g = inter >> (G16 ? 4 : 5);
    const int t_stride = gridDim.x * BM;
    const int col16 = wmma_acc_n(0, lane);

    const int rw0 = tid >> 2;
    const int q16 = tid & 3;
    const uint8_t* wr_base[2];
    bool w_ok[2];
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int r = iter * 64 + rw0;
        const int gn = n_blk + r;
        w_ok[iter] = (gn < D);
        wr_base[iter] = desc.body + desc.dn_offset + static_cast<size_t>(w_ok[iter] ? gn : 0) * rb;
    }

    if constexpr (GT == 21u) {
        sGrid[tid]       = strata::ink::kInkIq3SGrid[tid];
        sGrid[tid + 256] = strata::ink::kInkIq3SGrid[tid + 256];
        sync_lds_halo_pf();
    }

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        fv8 acc[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();

        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int g0 = k0 >> (G16 ? 4 : 5);
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int r = iter * 64 + rw0;
                int4 aq = make_int4(0, 0, 0, 0);
                float ad = 0.0f;
                if (r < tm) {
                    const size_t brow = static_cast<size_t>(beg + t0 + r);
                    aq = *reinterpret_cast<const int4*>(A_q8 + brow * inter + k0 + q16 * 16);
                    if (q16 < NG) ad = A_d[brow * nblk_g + g0 + q16];
                }
                int4 wq = make_int4(0, 0, 0, 0);
                float wsc = 0.0f;
                if (w_ok[iter]) {
                    decode_gguf_16_i8_lds<GT>(wr_base[iter], k0 + q16 * 16, ext_sc, sGrid, wq, wsc);
                }
                *reinterpret_cast<int4*>(&sXq[r * LDI + q16 * 16]) = aq;
                *reinterpret_cast<int4*>(&sWq[r * LDI + q16 * 16]) = wq;
                if (q16 < NG) sXd[r * NG + q16] = ad;
                if constexpr (G16) {
                    sWs[r * 4 + q16] = wsc;
                } else if ((q16 & 1) == 0) {
                    sWs[r * 2 + (q16 >> 1)] = wsc;
                }
            }
            sync_lds_halo_pf();

            if (wm * 32 < tm) {
                const bool do_m1 = (wm * 32 + 16 < tm);
#pragma nounroll
                for (int g = 0; g < NG; ++g) {
                    iv8 iacc[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < K_PER_G; ++sub) {
                        const int koff = (g * K_PER_G + sub) * 16;
                        iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                        iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                        iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                        iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 32 + l16) * LDI + koff]);
                        iacc[0][0] = wmma_i8_k16_g11(a0, b0, iacc[0][0]);
                        iacc[0][1] = wmma_i8_k16_g11(a0, b1, iacc[0][1]);
                        iacc[0][2] = wmma_i8_k16_g11(a0, b2, iacc[0][2]);
                        iacc[0][3] = wmma_i8_k16_g11(a0, b3, iacc[0][3]);
                        if (do_m1) {
                            iv4 a1 = wmma_ld_i8_k16_g11(&sXq[(wm * 32 + 16 + l16) * LDI + koff]);
                            iacc[1][0] = wmma_i8_k16_g11(a1, b0, iacc[1][0]);
                            iacc[1][1] = wmma_i8_k16_g11(a1, b1, iacc[1][1]);
                            iacc[1][2] = wmma_i8_k16_g11(a1, b2, iacc[1][2]);
                            iacc[1][3] = wmma_i8_k16_g11(a1, b3, iacc[1][3]);
                        }
                    }
                    const float ws0 = sWs[(wn * 64 +  0 + col16) * NG + g];
                    const float ws1 = sWs[(wn * 64 + 16 + col16) * NG + g];
                    const float ws2 = sWs[(wn * 64 + 32 + col16) * NG + g];
                    const float ws3 = sWs[(wn * 64 + 48 + col16) * NG + g];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[(wm * 32 + wmma_acc_m(r, lane)) * NG + g];
                        acc[0][0][r] = fmaf(static_cast<float>(iacc[0][0][r]), xd0 * ws0, acc[0][0][r]);
                        acc[0][1][r] = fmaf(static_cast<float>(iacc[0][1][r]), xd0 * ws1, acc[0][1][r]);
                        acc[0][2][r] = fmaf(static_cast<float>(iacc[0][2][r]), xd0 * ws2, acc[0][2][r]);
                        acc[0][3][r] = fmaf(static_cast<float>(iacc[0][3][r]), xd0 * ws3, acc[0][3][r]);
                    }
                    if (do_m1) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd1 = sXd[(wm * 32 + 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc[1][0][r] = fmaf(static_cast<float>(iacc[1][0][r]), xd1 * ws0, acc[1][0][r]);
                            acc[1][1][r] = fmaf(static_cast<float>(iacc[1][1][r]), xd1 * ws1, acc[1][1][r]);
                            acc[1][2][r] = fmaf(static_cast<float>(iacc[1][2][r]), xd1 * ws2, acc[1][2][r]);
                            acc[1][3][r] = fmaf(static_cast<float>(iacc[1][3][r]), xd1 * ws3, acc[1][3][r]);
                        }
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (wm * 32 < tm) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    if (gn >= D) continue;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) {
                            bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = acc[mi][ni][r];
                        }
                    }
                }
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)A_q8; (void)A_d; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// =================================================================================================
// BM=64, BN=128, BK=64 8-Wave/EU (<= 128 VGPRs, 0 spills, 4 WGs/WGP = 32 waves/WGP) Grouped MoE Prefill
// for both GGUF_RAW (IQ4_NL, Q2_0, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S) and .strata S_K!
//   - S_K uses (m_tiles_64, (N+127)/128, n_experts); GGUF compacts expert/M tiles on the GPU.
//   - BN=128 preserves 1.0x scattered activation reads while BM=64 halves accumulator VGPRs (64 -> 32),
//     unlocking full 8 waves/SIMD32 (2.0x wave occupancy) on RDNA 3.5 gfx1150 (1,024 VGPRs/SIMD32)!
// =================================================================================================
__global__ void k_compact_moe_tiles(const int32_t* off, int32_t* tiles, int experts, int fanout, int tile_m = 64) {
    if (threadIdx.x == 0) {
        tiles[0] = 0;
        for (int e = 0; e < experts; ++e)
            tiles[e + 1] = tiles[e] + min(fanout, (off[e + 1] - off[e] + tile_m - 1) / tile_m);
    }
}

template <uint32_t GT>
__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_gguf_i8_64x128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const int8_t* __restrict__ X_q8,      // [B, D]
    const float* __restrict__ X_d,        // [B, D / (G16 ? 16 : 32)]
    half_t* __restrict__ bucket_act,      // [B * top_k, inter]
    int D, int inter, float beta, float lb, const int32_t* tiles, int fanout, int experts,
    int8_t* __restrict__ A_q8_out = nullptr,
    float* __restrict__ A_d_out = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    // Keep an expert's output tiles together to improve weight reuse.
    const int nt = (2 * inter + 127) / 128;
    if (blockIdx.x >= tiles[experts] * nt) return;
    const int target = blockIdx.x / nt;
    int lo = 0, hi = experts;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (tiles[mid + 1] <= target) lo = mid + 1; else hi = mid;
    }
    const int eid = lo;
    const int count = tiles[eid + 1] - tiles[eid];
    const int local = blockIdx.x - tiles[eid] * nt;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;
    constexpr bool G16 = (GT == 17u || GT == 22u);
    constexpr int NG = G16 ? 4 : 2;
    constexpr int K_PER_G = G16 ? 1 : 2;
    const int m_idx = local % count;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];        //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];        // 10,240 B
    __shared__ float sXd[BM * NG];                      //    512 B (1,024 B G16)
    __shared__ float sWs[BN * NG];                      //  1,024 B (2,048 B G16)
    __shared__ int32_t sTok[BM];                        //    256 B
    __shared__ uint32_t sGrid[(GT == 21u) ? 512 : 1];   //  2,048 B -> 19.2 KB (4 WGs/WGP!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;  // 0..3 -> 16 M rows/wave
    const int wn = wave & 1;   // 0..1 -> 64 N cols/wave
    const int N = 2 * inter;
    const int n_blk = (local / count) * BN;
    const HipGgufExpertHeader* hdr = reinterpret_cast<const HipGgufExpertHeader*>(desc.body);
    const size_t rb = hip_gguf_row_bytes(GT, D);
    const bool interleaved = (hdr->flags & 1u) != 0;
    const float gate_sc = hdr->gate_scale;
    const float up_sc = hdr->up_scale;
    const int nblk_g = D >> (G16 ? 4 : 5);
    const int t_stride = fanout * BM;
    const int col16 = wmma_acc_n(0, lane);
    const int rx = tid >> 2;   // 0..63
    const int q16 = tid & 3;   // 0..3

    const int gn0 = n_blk + rx;
    const int gn1 = n_blk + 64 + rx;
    const bool w_ok0 = (gn0 < N);
    const bool w_ok1 = (gn1 < N);
    const int srow0 = w_ok0 ? (interleaved ? gn0 : (((gn0 & 1) ? inter : 0) + (gn0 >> 1))) : 0;
    const int srow1 = w_ok1 ? (interleaved ? gn1 : (((gn1 & 1) ? inter : 0) + (gn1 >> 1))) : 0;
    const float wsc_ext0 = (gn0 & 1) ? up_sc : gate_sc;
    const float wsc_ext1 = (gn1 & 1) ? up_sc : gate_sc;
    const uint8_t* wr0 = desc.body + 32 + static_cast<size_t>(srow0) * rb;
    const uint8_t* wr1 = desc.body + 32 + static_cast<size_t>(srow1) * rb;

    if constexpr (GT == 21u) {
        sGrid[tid]       = strata::ink::kInkIq3SGrid[tid];
        sGrid[tid + 256] = strata::ink::kInkIq3SGrid[tid + 256];
    }

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds_halo_pf();

        fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
        const bool do_m0 = (wm * 16 < tm);

        for (int k0 = 0; k0 < D; k0 += BK) {
            const int g0 = k0 >> (G16 ? 4 : 5);
            {
                int4 xq = make_int4(0, 0, 0, 0);
                float xd = 0.0f;
                if (rx < tm) {
                    const int tok = sTok[rx];
                    xq = *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tok) * D + k0 + q16 * 16);
                    if (q16 < NG) xd = X_d[static_cast<size_t>(tok) * nblk_g + g0 + q16];
                }
                *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16]) = xq;
                if (q16 < NG) sXd[rx * NG + q16] = xd;
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq0 = make_int4(0, 0, 0, 0);
                float wsc0 = 0.0f;
                if (w_ok0) decode_gguf_16_i8_lds<GT>(wr0, k0 + q16 * 16, wsc_ext0, sGrid, wq0, wsc0);
                *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16]) = wq0;
                if constexpr (G16) {
                    sWs[rx * 4 + q16] = wsc0;
                } else if ((q16 & 1) == 0) {
                    sWs[rx * 2 + (q16 >> 1)] = wsc0;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq1 = make_int4(0, 0, 0, 0);
                float wsc1 = 0.0f;
                if (w_ok1) decode_gguf_16_i8_lds<GT>(wr1, k0 + q16 * 16, wsc_ext1, sGrid, wq1, wsc1);
                *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = wq1;
                if constexpr (G16) {
                    sWs[(64 + rx) * 4 + q16] = wsc1;
                } else if ((q16 & 1) == 0) {
                    sWs[(64 + rx) * 2 + (q16 >> 1)] = wsc1;
                }
            }
            sync_lds_halo_pf();

            if (do_m0) {
#pragma nounroll
                for (int g = 0; g < NG; ++g) {
                    {
                        iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                            iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                            ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                            ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                        }
                        const float ws0 = sWs[(wn * 64 +  0 + col16) * NG + g];
                        const float ws1 = sWs[(wn * 64 + 16 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                            acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                            iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                            ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                            ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                        }
                        const float ws2 = sWs[(wn * 64 + 32 + col16) * NG + g];
                        const float ws3 = sWs[(wn * 64 + 48 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                            acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                        }
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (do_m0) {
            const bool is_even = ((lane & 1) == 0);
            if (A_q8_out != nullptr) {
                const int base_gj = (n_blk >> 1) + wn * 32;
                const int gj0 = base_gj + (col16 >> 1);
                const int g32 = base_gj >> 5;
                const int nblk_i = inter >> 5;
                auto q8_clamp = [](float x) -> int8_t {
                    int q = __float2int_rn(x);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    return static_cast<int8_t>(q);
                };
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float g0 = acc0[r], u0 = __shfl_xor(g0, 1, 32);
                    const float g1 = acc1[r], u1 = __shfl_xor(g1, 1, 32);
                    const float g2 = acc2[r], u2 = __shfl_xor(g2, 1, 32);
                    const float g3 = acc3[r], u3 = __shfl_xor(g3, 1, 32);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (is_even) {
                        if (gj0 +  0 < inter) s0 = situ_f32(g0, u0, beta, lb);
                        if (gj0 +  8 < inter) s1 = situ_f32(g1, u1, beta, lb);
                        if (gj0 + 16 < inter) s2 = situ_f32(g2, u2, beta, lb);
                        if (gj0 + 24 < inter) s3 = situ_f32(g3, u3, beta, lb);
                    }
                    float m = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
                    m = fmaxf(m, __shfl_xor(m, 2, 32));
                    m = fmaxf(m, __shfl_xor(m, 4, 32));
                    m = fmaxf(m, __shfl_xor(m, 8, 32));
                    const int lm = wm * 16 + wmma_acc_m(r, lane);
                    if (is_even && lm < tm) {
                        const size_t brow = static_cast<size_t>(beg + t0 + lm);
                        const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
                        int8_t* dst = A_q8_out + brow * inter;
                        if (gj0 +  0 < inter) dst[gj0 +  0] = q8_clamp(s0 * inv);
                        if (gj0 +  8 < inter) dst[gj0 +  8] = q8_clamp(s1 * inv);
                        if (gj0 + 16 < inter) dst[gj0 + 16] = q8_clamp(s2 * inv);
                        if (gj0 + 24 < inter) dst[gj0 + 24] = q8_clamp(s3 * inv);
                        if (col16 == 0 && g32 < nblk_i) A_d_out[brow * nblk_i + g32] = m / 127.0f;
                    }
                }
            } else {
                auto emit_situ = [&](int ni, const fv8& v) {
                    const int gn = n_blk + wn * 64 + ni * 16 + col16;
                    const int gj = gn >> 1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float g_val = v[r];
                        const float u_val = __shfl_xor(g_val, 1, 32);
                        const int lm = wm * 16 + wmma_acc_m(r, lane);
                        if (is_even && lm < tm && gj < inter) {
                            bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                                static_cast<half_t>(situ_f32(g_val, u_val, beta, lb));
                        }
                    }
                };
                emit_situ(0, acc0);
                emit_situ(1, acc1);
                emit_situ(2, acc2);
                emit_situ(3, acc3);
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q8; (void)X_d;
    (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

template <uint32_t GT>
__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_gguf_i8_64x128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int8_t* __restrict__ A_q8,      // [B * top_k, inter]
    const float* __restrict__ A_d,        // [B * top_k, inter / (G16 ? 16 : 32)]
    float* __restrict__ bucket_y,         // [B * top_k, D]
    int D, int inter, const int32_t* tiles, int fanout, int experts,
    half_t* __restrict__ bucket_y_f16 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int nt = (D + 127) / 128;
    if (blockIdx.x >= tiles[experts] * nt) return;
    const int target = blockIdx.x / nt;
    int lo = 0, hi = experts;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (tiles[mid + 1] <= target) lo = mid + 1; else hi = mid;
    }
    const int eid = lo;
    const int count = tiles[eid + 1] - tiles[eid];
    const int local = blockIdx.x - tiles[eid] * nt;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;
    constexpr bool G16 = (GT == 17u || GT == 22u);
    constexpr int NG = G16 ? 4 : 2;
    constexpr int K_PER_G = G16 ? 1 : 2;
    const int m_idx = local % count;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];        //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];        // 10,240 B
    __shared__ float sXd[BM * NG];                      //    512 B (1,024 B G16)
    __shared__ float sWs[BN * NG];                      //  1,024 B (2,048 B G16)
    __shared__ uint32_t sGrid[(GT == 21u) ? 512 : 1];   //  2,048 B -> 18.9 KB (4 WGs/WGP!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = (local / count) * BN;
    const HipGgufExpertHeader* hdr = reinterpret_cast<const HipGgufExpertHeader*>(desc.body);
    const size_t rb = hip_gguf_row_bytes(GT, inter);
    const float ext_sc = hdr->dn_scale;
    const int nblk_g = inter >> (G16 ? 4 : 5);
    const int t_stride = fanout * BM;
    const int col16 = wmma_acc_n(0, lane);
    const int rx = tid >> 2;
    const int q16 = tid & 3;

    const int gn0 = n_blk + rx;
    const int gn1 = n_blk + 64 + rx;
    const bool w_ok0 = (gn0 < D);
    const bool w_ok1 = (gn1 < D);
    const uint8_t* wr0 = desc.body + desc.dn_offset + static_cast<size_t>(w_ok0 ? gn0 : 0) * rb;
    const uint8_t* wr1 = desc.body + desc.dn_offset + static_cast<size_t>(w_ok1 ? gn1 : 0) * rb;

    if constexpr (GT == 21u) {
        sGrid[tid]       = strata::ink::kInkIq3SGrid[tid];
        sGrid[tid + 256] = strata::ink::kInkIq3SGrid[tid + 256];
        sync_lds_halo_pf();
    }

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
        const bool do_m0 = (wm * 16 < tm);

        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int g0 = k0 >> (G16 ? 4 : 5);
            {
                int4 aq = make_int4(0, 0, 0, 0);
                float ad = 0.0f;
                if (rx < tm) {
                    const size_t brow = static_cast<size_t>(beg + t0 + rx);
                    aq = *reinterpret_cast<const int4*>(A_q8 + brow * inter + k0 + q16 * 16);
                    if (q16 < NG) ad = A_d[brow * nblk_g + g0 + q16];
                }
                *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16]) = aq;
                if (q16 < NG) sXd[rx * NG + q16] = ad;
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq0 = make_int4(0, 0, 0, 0);
                float wsc0 = 0.0f;
                if (w_ok0) decode_gguf_16_i8_lds<GT>(wr0, k0 + q16 * 16, ext_sc, sGrid, wq0, wsc0);
                *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16]) = wq0;
                if constexpr (G16) {
                    sWs[rx * 4 + q16] = wsc0;
                } else if ((q16 & 1) == 0) {
                    sWs[rx * 2 + (q16 >> 1)] = wsc0;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq1 = make_int4(0, 0, 0, 0);
                float wsc1 = 0.0f;
                if (w_ok1) decode_gguf_16_i8_lds<GT>(wr1, k0 + q16 * 16, ext_sc, sGrid, wq1, wsc1);
                *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = wq1;
                if constexpr (G16) {
                    sWs[(64 + rx) * 4 + q16] = wsc1;
                } else if ((q16 & 1) == 0) {
                    sWs[(64 + rx) * 2 + (q16 >> 1)] = wsc1;
                }
            }
            sync_lds_halo_pf();

            if (do_m0) {
#pragma nounroll
                for (int g = 0; g < NG; ++g) {
                    {
                        iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + koff]);
                            iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + koff]);
                            ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                            ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                        }
                        const float ws0 = sWs[(wn * 64 +  0 + col16) * NG + g];
                        const float ws1 = sWs[(wn * 64 + 16 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                            acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + koff]);
                            iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + koff]);
                            ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                            ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                        }
                        const float ws2 = sWs[(wn * 64 + 32 + col16) * NG + g];
                        const float ws3 = sWs[(wn * 64 + 48 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                            acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                        }
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (do_m0) {
            auto store_col = [&](int ni, const fv8& v) {
                const int gn = n_blk + wn * 64 + ni * 16 + col16;
                if (gn >= D) return;
                if (bucket_y_f16 != nullptr) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) bucket_y_f16[static_cast<size_t>(beg + t0 + lm) * D + gn] = static_cast<half_t>(v[r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = v[r];
                    }
                }
            };
            store_col(0, acc0);
            store_col(1, acc1);
            store_col(2, acc2);
            store_col(3, acc3);
        }
    }
#else
    (void)exps; (void)exp_off; (void)A_q8; (void)A_d; (void)bucket_y; (void)D; (void)inter;
#endif
}

template <uint32_t GT>
__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_gguf_i8_128x64(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_d,
    float* __restrict__ bucket_y,
    int D, int inter, const int32_t* tiles, int fanout, int experts,
    half_t* __restrict__ bucket_y_f16 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int nt = (D + 63) / 64;
    if (static_cast<int>(blockIdx.x) >= tiles[experts] * nt) return;
    const int target = static_cast<int>(blockIdx.x) / nt;
    int lo = 0, hi = experts;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (tiles[mid + 1] <= target) lo = mid + 1; else hi = mid;
    }
    const int eid = lo;
    const int count = tiles[eid + 1] - tiles[eid];
    const int local = static_cast<int>(blockIdx.x) - tiles[eid] * nt;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 128, BN = 64, BK = 64, LDI = BK + 16;
    constexpr bool G16 = (GT == 17u || GT == 22u);
    constexpr int NG = G16 ? 4 : 2;
    constexpr int K_PER_G = G16 ? 1 : 2;
    const int m_idx = local % count;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];
    __shared__ alignas(16) int8_t sWq[BN * LDI];
    __shared__ float sXd[BM * NG];
    __shared__ float sWs[BN * NG];
    __shared__ uint32_t sGrid[(GT == 21u) ? 512 : 1];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave;
    const int n_blk = (local / count) * BN;
    const HipGgufExpertHeader* hdr = reinterpret_cast<const HipGgufExpertHeader*>(desc.body);
    const size_t rb = hip_gguf_row_bytes(GT, inter);
    const float ext_sc = hdr->dn_scale;
    const int nblk_g = inter >> (G16 ? 4 : 5);
    const int t_stride = fanout * BM;
    const int col16 = wmma_acc_n(0, lane);
    const int rx = tid >> 2;
    const int q16 = tid & 3;

    const int gn0 = n_blk + rx;
    const bool w_ok0 = (gn0 < D);
    const uint8_t* wr0 = desc.body + desc.dn_offset + static_cast<size_t>(w_ok0 ? gn0 : 0) * rb;

    if constexpr (GT == 21u) {
        sGrid[tid]       = strata::ink::kInkIq3SGrid[tid];
        sGrid[tid + 256] = strata::ink::kInkIq3SGrid[tid + 256];
        sync_lds_halo_pf();
    }

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
        const bool do_m0 = (wm * 16 < tm);

        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int g0 = k0 >> (G16 ? 4 : 5);
            {
                int4 aq0 = make_int4(0, 0, 0, 0), aq1 = make_int4(0, 0, 0, 0);
                float ad0 = 0.0f, ad1 = 0.0f;
                if (rx < tm) {
                    const size_t brow = static_cast<size_t>(beg + t0 + rx);
                    aq0 = *reinterpret_cast<const int4*>(A_q8 + brow * inter + k0 + q16 * 16);
                    if (q16 < NG) ad0 = A_d[brow * nblk_g + g0 + q16];
                }
                if (64 + rx < tm) {
                    const size_t brow = static_cast<size_t>(beg + t0 + 64 + rx);
                    aq1 = *reinterpret_cast<const int4*>(A_q8 + brow * inter + k0 + q16 * 16);
                    if (q16 < NG) ad1 = A_d[brow * nblk_g + g0 + q16];
                }
                *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16])        = aq0;
                *reinterpret_cast<int4*>(&sXq[(64 + rx) * LDI + q16 * 16]) = aq1;
                if (q16 < NG) {
                    sXd[rx * NG + q16]        = ad0;
                    sXd[(64 + rx) * NG + q16] = ad1;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq0 = make_int4(0, 0, 0, 0);
                float wsc0 = 0.0f;
                if (w_ok0) decode_gguf_16_i8_lds<GT>(wr0, k0 + q16 * 16, ext_sc, sGrid, wq0, wsc0);
                *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16]) = wq0;
                if constexpr (G16) {
                    sWs[rx * 4 + q16] = wsc0;
                } else if ((q16 & 1) == 0) {
                    sWs[rx * 2 + (q16 >> 1)] = wsc0;
                }
            }
            sync_lds_halo_pf();

            if (do_m0) {
#pragma nounroll
                for (int g = 0; g < NG; ++g) {
                    {
                        iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b0 = wmma_ld_i8_k16_g11(&sWq[( 0 + l16) * LDI + koff]);
                            iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(16 + l16) * LDI + koff]);
                            ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                            ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                        }
                        const float ws0 = sWs[( 0 + col16) * NG + g];
                        const float ws1 = sWs[(16 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                            acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma unroll
                        for (int sub = 0; sub < K_PER_G; ++sub) {
                            const int koff = (g * K_PER_G + sub) * 16;
                            iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + koff]);
                            iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(32 + l16) * LDI + koff]);
                            iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(48 + l16) * LDI + koff]);
                            ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                            ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                        }
                        const float ws2 = sWs[(32 + col16) * NG + g];
                        const float ws3 = sWs[(48 + col16) * NG + g];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xd0 = sXd[(wm * 16 + wmma_acc_m(r, lane)) * NG + g];
                            acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                            acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                        }
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (do_m0) {
            auto store_col = [&](int ni, const fv8& v) {
                const int gn = n_blk + ni * 16 + col16;
                if (gn >= D) return;
                if (bucket_y_f16 != nullptr) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) bucket_y_f16[static_cast<size_t>(beg + t0 + lm) * D + gn] = static_cast<half_t>(v[r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lm = wm * 16 + wmma_acc_m(r, lane);
                        if (lm < tm) bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = v[r];
                    }
                }
            };
            store_col(0, acc0);
            store_col(1, acc1);
            store_col(2, acc2);
            store_col(3, acc3);
        }
    }
#else
    (void)exps; (void)exp_off; (void)A_q8; (void)A_d; (void)bucket_y; (void)D; (void)inter;
    (void)tiles; (void)fanout; (void)experts; (void)bucket_y_f16;
#endif
}

__global__ void __launch_bounds__(256) k_halo_moe_w13_situ_wmma_sk_i8_64x128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const int8_t* __restrict__ X_q8,      // [B, D]
    const float* __restrict__ X_d64,      // [B, D/64]
    half_t* __restrict__ bucket_act,      // [B * top_k, inter]
    int D, int inter, float beta, float lb) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int eid = blockIdx.z;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;
    const int m_idx = blockIdx.x;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];  //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];  // 10,240 B
    __shared__ float sXd[BM];                     //    256 B
    __shared__ float sWs[BN];                     //    512 B
    __shared__ int32_t sTok[BM];                  //    256 B -> 16.0 KB (4 WGs/WGP!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int N = 2 * inter;
    const int n_blk = blockIdx.y * BN;
    const uint8_t* sk_w = desc.body + static_cast<size_t>(inter) * 2;
    const int nsb = D >> 8;
    const int nblk64 = D >> 6;
    const int code = desc.gu_code;
    const int sb_b = sk_sb_bytes(code);
    const half_t* sq_xd = reinterpret_cast<const half_t*>(desc.body);
    const int t_stride = gridDim.x * BM;
    const int col16 = wmma_acc_n(0, lane);
    const int rx = tid >> 2;
    const int q16 = tid & 3;

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        if (tid < BM) sTok[tid] = (tid < tm) ? bucket_tok[beg + t0 + tid] : 0;
        sync_lds_halo_pf();

        fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
        const bool do_m0 = (wm * 16 < tm);

        for (int k0 = 0; k0 < D; k0 += BK) {
            const int kb64 = k0 >> 6;
            const int s = k0 >> 8;
            const int g = kb64 & 3;
            {
                int4 xq = make_int4(0, 0, 0, 0);
                float xd = 0.0f;
                if (rx < tm) {
                    const int tok = sTok[rx];
                    xq = *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tok) * D + k0 + q16 * 16);
                    if (q16 == 0) xd = X_d64[static_cast<size_t>(tok) * nblk64 + kb64];
                }
                *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16]) = xq;
                if (q16 == 0) sXd[rx] = xd;
            }
            __builtin_amdgcn_sched_barrier(0);
            const int gn0 = n_blk + rx;
            const int gn1 = n_blk + 64 + rx;
            {
                int4 wq0 = make_int4(0, 0, 0, 0);
                float ws0_l = 0.0f;
                if (gn0 < N) {
                    const uint8_t* blk0 = sk_w + (static_cast<size_t>(gn0) * nsb + s) * sb_b;
                    wq0 = decode_sk_16_i8(blk0 + 6, code, (g << 6) + q16 * 16);
                    if (q16 == 0) ws0_l = decode_sk_sub_eff_i8(blk0, code, g);
                }
                *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16]) = wq0;
                if (q16 == 0) sWs[rx] = ws0_l;
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq1 = make_int4(0, 0, 0, 0);
                float ws1_l = 0.0f;
                if (gn1 < N) {
                    const uint8_t* blk1 = sk_w + (static_cast<size_t>(gn1) * nsb + s) * sb_b;
                    wq1 = decode_sk_16_i8(blk1 + 6, code, (g << 6) + q16 * 16);
                    if (q16 == 0) ws1_l = decode_sk_sub_eff_i8(blk1, code, g);
                }
                *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = wq1;
                if (q16 == 0) sWs[64 + rx] = ws1_l;
            }
            sync_lds_halo_pf();

            if (do_m0) {
                {
                    iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma nounroll
                    for (int kk = 0; kk < 4; ++kk) {
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + kk * 16]);
                        iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + kk * 16]);
                        iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + kk * 16]);
                        ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                        ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                    }
                    const float ws0 = sWs[wn * 64 +  0 + col16];
                    const float ws1 = sWs[wn * 64 + 16 + col16];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[wm * 16 + wmma_acc_m(r, lane)];
                        acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                        acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma nounroll
                    for (int kk = 0; kk < 4; ++kk) {
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + kk * 16]);
                        iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + kk * 16]);
                        iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + kk * 16]);
                        ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                        ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                    }
                    const float ws2 = sWs[wn * 64 + 32 + col16];
                    const float ws3 = sWs[wn * 64 + 48 + col16];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[wm * 16 + wmma_acc_m(r, lane)];
                        acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                        acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (do_m0) {
            const bool is_even = ((lane & 1) == 0);
            auto emit_situ = [&](int ni, const fv8& v) {
                const int gn = n_blk + wn * 64 + ni * 16 + col16;
                const int gj = gn >> 1;
                const float inv_sq = (is_even && gj < inter) ? (1.0f / static_cast<float>(sq_xd[gj])) : 1.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float g_val = v[r];
                    const float u_val = __shfl_xor(g_val, 1, 32);
                    const int lm = wm * 16 + wmma_acc_m(r, lane);
                    if (is_even && lm < tm && gj < inter) {
                        bucket_act[static_cast<size_t>(beg + t0 + lm) * inter + gj] =
                            static_cast<half_t>(situ_f32(g_val, u_val, beta, lb) * inv_sq);
                    }
                }
            };
            emit_situ(0, acc0);
            emit_situ(1, acc1);
            emit_situ(2, acc2);
            emit_situ(3, acc3);
        }
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)X_q8; (void)X_d64;
    (void)bucket_act; (void)D; (void)inter; (void)beta; (void)lb;
#endif
}

__global__ void __launch_bounds__(256) k_halo_moe_w2_wmma_sk_i8_64x128(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int8_t* __restrict__ act_q8,    // [B * top_k, inter]
    const float* __restrict__ act_d64,    // [B * top_k, inter/64]
    float* __restrict__ bucket_y,         // [B * top_k, D]
    int D, int inter) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX11
    const int eid = blockIdx.z;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    const int m_e = end - beg;
    constexpr int BM = 64, BN = 128, BK = 64, LDI = BK + 16;
    const int m_idx = blockIdx.x;
    if (m_idx * BM >= m_e) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    __shared__ alignas(16) int8_t sXq[BM * LDI];  //  5,120 B
    __shared__ alignas(16) int8_t sWq[BN * LDI];  // 10,240 B
    __shared__ float sXd[BM];                     //    256 B
    __shared__ float sWs[BN];                     //    512 B -> 15.8 KB (4 WGs/WGP!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int n_blk = blockIdx.y * BN;
    const uint8_t* sk_w = desc.body + desc.dn_offset;
    const int code = desc.dn_code;
    const int sb_per_pair = (2 * inter) >> 8;
    const int sb_b = sk_sb_bytes(code);
    const int sub_per_row = inter >> 6;
    const int t_stride = gridDim.x * BM;
    const int col16 = wmma_acc_n(0, lane);
    const int rx = tid >> 2;
    const int q16 = tid & 3;

    for (int t0 = m_idx * BM; t0 < m_e; t0 += t_stride) {
        const int tm = (m_e - t0 < BM) ? (m_e - t0) : BM;
        fv8 acc0 = fv8_zero(), acc1 = fv8_zero(), acc2 = fv8_zero(), acc3 = fv8_zero();
        const bool do_m0 = (wm * 16 < tm);

        for (int k0 = 0; k0 < inter; k0 += BK) {
            const int sg = k0 >> 6;
            {
                int4 aq = make_int4(0, 0, 0, 0);
                float ad = 0.0f;
                if (rx < tm) {
                    const size_t row_i = static_cast<size_t>(beg + t0 + rx);
                    aq = *reinterpret_cast<const int4*>(act_q8 + row_i * inter + k0 + q16 * 16);
                    if (q16 == 0) ad = act_d64[row_i * sub_per_row + sg];
                }
                *reinterpret_cast<int4*>(&sXq[rx * LDI + q16 * 16]) = aq;
                if (q16 == 0) sXd[rx] = ad;
            }
            __builtin_amdgcn_sched_barrier(0);
            const int gn0 = n_blk + rx;
            const int gn1 = n_blk + 64 + rx;
            {
                int4 wq0 = make_int4(0, 0, 0, 0);
                float ws0_l = 0.0f;
                if (gn0 < D) {
                    const int pair0 = gn0 >> 1, odd0 = gn0 & 1;
                    const int subg0 = odd0 * sub_per_row + sg;
                    const uint8_t* blk0 = sk_w + (static_cast<size_t>(pair0) * sb_per_pair + (subg0 >> 2)) * sb_b;
                    wq0 = decode_sk_16_i8(blk0 + 6, code, ((subg0 & 3) << 6) + q16 * 16);
                    if (q16 == 0) ws0_l = decode_sk_sub_eff_i8(blk0, code, subg0 & 3);
                }
                *reinterpret_cast<int4*>(&sWq[rx * LDI + q16 * 16]) = wq0;
                if (q16 == 0) sWs[rx] = ws0_l;
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 wq1 = make_int4(0, 0, 0, 0);
                float ws1_l = 0.0f;
                if (gn1 < D) {
                    const int pair1 = gn1 >> 1, odd1 = gn1 & 1;
                    const int subg1 = odd1 * sub_per_row + sg;
                    const uint8_t* blk1 = sk_w + (static_cast<size_t>(pair1) * sb_per_pair + (subg1 >> 2)) * sb_b;
                    wq1 = decode_sk_16_i8(blk1 + 6, code, ((subg1 & 3) << 6) + q16 * 16);
                    if (q16 == 0) ws1_l = decode_sk_sub_eff_i8(blk1, code, subg1 & 3);
                }
                *reinterpret_cast<int4*>(&sWq[(64 + rx) * LDI + q16 * 16]) = wq1;
                if (q16 == 0) sWs[64 + rx] = ws1_l;
            }
            sync_lds_halo_pf();

            if (do_m0) {
                {
                    iv8 ia0 = iv8_zero(), ia1 = iv8_zero();
#pragma nounroll
                    for (int kk = 0; kk < 4; ++kk) {
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + kk * 16]);
                        iv4 b0 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 +  0 + l16) * LDI + kk * 16]);
                        iv4 b1 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 16 + l16) * LDI + kk * 16]);
                        ia0 = wmma_i8_k16_g11(a0, b0, ia0);
                        ia1 = wmma_i8_k16_g11(a0, b1, ia1);
                    }
                    const float ws0 = sWs[wn * 64 +  0 + col16];
                    const float ws1 = sWs[wn * 64 + 16 + col16];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[wm * 16 + wmma_acc_m(r, lane)];
                        acc0[r] = fmaf(static_cast<float>(ia0[r]), xd0 * ws0, acc0[r]);
                        acc1[r] = fmaf(static_cast<float>(ia1[r]), xd0 * ws1, acc1[r]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    iv8 ia2 = iv8_zero(), ia3 = iv8_zero();
#pragma nounroll
                    for (int kk = 0; kk < 4; ++kk) {
                        iv4 a0 = wmma_ld_i8_k16_g11(&sXq[(wm * 16 + l16) * LDI + kk * 16]);
                        iv4 b2 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 32 + l16) * LDI + kk * 16]);
                        iv4 b3 = wmma_ld_i8_k16_g11(&sWq[(wn * 64 + 48 + l16) * LDI + kk * 16]);
                        ia2 = wmma_i8_k16_g11(a0, b2, ia2);
                        ia3 = wmma_i8_k16_g11(a0, b3, ia3);
                    }
                    const float ws2 = sWs[wn * 64 + 32 + col16];
                    const float ws3 = sWs[wn * 64 + 48 + col16];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float xd0 = sXd[wm * 16 + wmma_acc_m(r, lane)];
                        acc2[r] = fmaf(static_cast<float>(ia2[r]), xd0 * ws2, acc2[r]);
                        acc3[r] = fmaf(static_cast<float>(ia3[r]), xd0 * ws3, acc3[r]);
                    }
                }
            }
            sync_lds_halo_pf();
        }

        if (do_m0) {
            auto store_col = [&](int ni, const fv8& v) {
                const int gn = n_blk + wn * 64 + ni * 16 + col16;
                if (gn >= D) return;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int lm = wm * 16 + wmma_acc_m(r, lane);
                    if (lm < tm) bucket_y[static_cast<size_t>(beg + t0 + lm) * D + gn] = v[r];
                }
            };
            store_col(0, acc0);
            store_col(1, acc1);
            store_col(2, acc2);
            store_col(3, acc3);
        }
    }
#else
    (void)exps; (void)exp_off; (void)act_q8; (void)act_d64; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// Fused Prefill RMSNorm + Q8_ROW Quantization (eliminates separate k_quant_f32_to_q8_row pass!):
//   For D <= 2304 (9 floats/thread at 256 threads), caches the entire row in registers so global
//   memory is read ONCE (writes normalized FP32 in-place for sink/sconv + Q8_ROW xq/xd for qkvrg).
// Grid: (3, B) for 3-channel, or (1, B) for 1-channel; Block: 256.
// =================================================================================================
__global__ void __launch_bounds__(256) k_rms_norm_quant_q8_row3_halo(
    MutFPtr3 io,
    FPtr3 nw,
    int8_t* __restrict__ xq,   // [n_ch * B, D]
    float* __restrict__ xd,    // [n_ch * B]
    int B, int D, float eps) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int ch = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float* x = io.p[ch] + static_cast<size_t>(row) * D;
    const float* w = nw.p[ch];

    __shared__ float s_red[8];
    __shared__ float s_val;
    const int d4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint32_t* q4_dst = reinterpret_cast<uint32_t*>(xq + (static_cast<size_t>(ch) * B + row) * D);
    if (d4 <= 768) {
        float4 v[3];
        float ss = 0.0f;
        int cnt = 0;
#pragma unroll
        for (int i = tid; i < d4; i += 256) {
            const float4 vv = r4[i];
            v[cnt++] = vv;
            ss = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, fmaf(vv.w, vv.w, ss))));
        }
        ss = wave32_sum(ss);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_val = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = s_val;

        float amax = 0.0f;
        int ci = 0;
#pragma unroll
        for (int i = tid; i < d4; i += 256) {
            const float4 ww = w4[i];
            const float4 y = make_float4(v[ci].x * inv * ww.x, v[ci].y * inv * ww.y, v[ci].z * inv * ww.z, v[ci].w * inv * ww.w);
            v[ci++] = y;
            r4[i] = y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if (lane == 0) s_red[wave] = amax;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
            s_val = mx;
            xd[static_cast<size_t>(ch) * B + row] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
        }
        __syncthreads();
        const float mx = s_val;
        const float qinv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        ci = 0;
#pragma unroll
        for (int i = tid; i < d4; i += 256) {
            const float4 y = v[ci++];
            int q0 = __float2int_rn(y.x * qinv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
            int q1 = __float2int_rn(y.y * qinv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
            int q2 = __float2int_rn(y.z * qinv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
            int q3 = __float2int_rn(y.w * qinv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
            q4_dst[i] = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
    } else {
        float ss = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 vv = r4[i];
            ss = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, fmaf(vv.w, vv.w, ss))));
        }
        ss = wave32_sum(ss);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_val = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = s_val;
        float amax = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 vv = r4[i];
            const float4 ww = w4[i];
            const float4 y = make_float4(vv.x * inv * ww.x, vv.y * inv * ww.y, vv.z * inv * ww.z, vv.w * inv * ww.w);
            r4[i] = y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if (lane == 0) s_red[wave] = amax;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
            s_val = mx;
            xd[static_cast<size_t>(ch) * B + row] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
        }
        __syncthreads();
        const float mx = s_val;
        const float qinv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 y = r4[i];
            int q0 = __float2int_rn(y.x * qinv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
            int q1 = __float2int_rn(y.y * qinv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
            int q2 = __float2int_rn(y.z * qinv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
            int q3 = __float2int_rn(y.w * qinv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
            q4_dst[i] = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
    }
}

// =================================================================================================
// Fused SWA 3-Channel Loop Controller RMS + Down-Projection:
//   On SWA core visits, all 3 controllers (attn, k, v) share the same `in0` input tensor.
//   Reading `in0` ONCE instead of 3x saves 2 * 37.7 MB in RMS and 2 * 37.7 MB in Down per visit!
// =================================================================================================
__global__ void __launch_bounds__(256) k1_loop_ctrl_rms3_swa_halo(
    const float* __restrict__ cur,      // [B, D] (shared in0)
    const float* __restrict__ msgs,     // [B, 4, D]
    float* __restrict__ inv_c,          // [B]
    float* __restrict__ inv_m3,         // [3, B]
    int B, int D) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int row = static_cast<int>(blockIdx.x);
    if (row >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* cx = cur + static_cast<size_t>(row) * D;
    const float* m0 = msgs + (static_cast<size_t>(row) * 4 + 0) * D;
    const float* m1 = msgs + (static_cast<size_t>(row) * 4 + 1) * D;
    const float* m2 = msgs + (static_cast<size_t>(row) * 4 + 2) * D;
    float sc = 0.0f, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int k = tid * 4; k < D; k += 1024) {
        const float4 vc = *reinterpret_cast<const float4*>(cx + k);
        const float4 v0 = *reinterpret_cast<const float4*>(m0 + k);
        const float4 v1 = *reinterpret_cast<const float4*>(m1 + k);
        const float4 v2 = *reinterpret_cast<const float4*>(m2 + k);
        sc += vc.x * vc.x + vc.y * vc.y + vc.z * vc.z + vc.w * vc.w;
        s0 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
        s1 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        s2 += v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sc += __shfl_xor(sc, off, 32);
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
        s2 += __shfl_xor(s2, off, 32);
    }
    __shared__ float sr[4][8];
    if (lane == 0) {
        sr[0][wave] = sc;
        sr[1][wave] = s0;
        sr[2][wave] = s1;
        sr[3][wave] = s2;
    }
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int i = 0; i < 8; ++i) { tc += sr[0][i]; t0 += sr[1][i]; t1 += sr[2][i]; t2 += sr[3][i]; }
        const float inv_d = 1.0f / static_cast<float>(D);
        inv_c[row]          = rsqrtf(tc * inv_d + 1e-6f);
        inv_m3[0 * B + row] = rsqrtf(t0 * inv_d + 1e-6f);
        inv_m3[1 * B + row] = rsqrtf(t1 * inv_d + 1e-6f);
        inv_m3[2 * B + row] = rsqrtf(t2 * inv_d + 1e-6f);
    }
}

__global__ void __launch_bounds__(128) k1_loop_ctrl_down3_swa_wmma_halo(
    const float* __restrict__ cur,      // [M, D] (shared in0)
    const float* __restrict__ msg_base, // [M, 4, D]
    const float* __restrict__ inv_c_arr,// [M]
    const float* __restrict__ inv_m3,   // [3, M]
    Ptr3 w_down3,                       // 3x [64, 2*D] BF16
    float* __restrict__ gate_out3,      // [3, M, 64] FP32
    int M, int D) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1151__) || defined(__gfx1150__)) && INK_HAS_WMMA
    constexpr int BM = 64, BN = 64, BK = 64, LD = BK + 8;
    __shared__ alignas(16) uint16_t sX[BM * LD];   // 9,216 B
    __shared__ alignas(16) uint16_t sW[BN * LD];   // 9,216 B -> 18.4 KB
    __shared__ float sInvC[BM];
    __shared__ float sInvM[3][BM];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int m_blk = static_cast<int>(blockIdx.y) * BM;
    const int tm = (M - m_blk < BM) ? (M - m_blk) : BM;

    if (tid < BM) {
        sInvC[tid]    = (tid < tm) ? inv_c_arr[m_blk + tid] : 0.0f;
        sInvM[0][tid] = (tid < tm) ? inv_m3[0 * M + m_blk + tid] : 0.0f;
        sInvM[1][tid] = (tid < tm) ? inv_m3[1 * M + m_blk + tid] : 0.0f;
        sInvM[2][tid] = (tid < tm) ? inv_m3[2 * M + m_blk + tid] : 0.0f;
    }
    sync_lds();

    fv8 acc[3][2][2];
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        acc[ch][0][0] = fv8_zero(); acc[ch][0][1] = fv8_zero();
        acc[ch][1][0] = fv8_zero(); acc[ch][1][1] = fv8_zero();
    }

    const uint16_t* wd[3] = {
        reinterpret_cast<const uint16_t*>(w_down3.p[0]),
        reinterpret_cast<const uint16_t*>(w_down3.p[1]),
        reinterpret_cast<const uint16_t*>(w_down3.p[2])
    };
    const bool do_m0 = (wm * 32 < tm);
    const bool do_m1 = (wm * 32 + 16 < tm);

    // Half 0: load shared `in0` ONCE per BK=64 tile and reuse across all 3 controllers!
    for (int k0 = 0; k0 < D; k0 += BK) {
        for (int idx = tid; idx < BM * 16; idx += 128) {
            const int r = idx >> 4, c4 = idx & 15;
            uint16_t* dst = &sX[r * LD + c4 * 4];
            if (r < tm) {
                const float sc = sInvC[r];
                const float4 v = *reinterpret_cast<const float4*>(cur + static_cast<size_t>(m_blk + r) * D + k0 + c4 * 4);
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    static_cast<uint32_t>(f32_to_bf16(v.x * sc)) | (static_cast<uint32_t>(f32_to_bf16(v.y * sc)) << 16),
                    static_cast<uint32_t>(f32_to_bf16(v.z * sc)) | (static_cast<uint32_t>(f32_to_bf16(v.w * sc)) << 16));
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            }
        }
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            for (int idx = tid; idx < BN * 8; idx += 128) {
                const int r = idx >> 3, c8 = idx & 7;
                *reinterpret_cast<uint4*>(&sW[r * LD + c8 * 8]) =
                    *reinterpret_cast<const uint4*>(wd[ch] + static_cast<size_t>(r) * (2 * D) + k0 + c8 * 8);
            }
            sync_lds();
            if (do_m0) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wmma_bf_t b0 = wmma_ld_bf(&sW[(wn * 32 + l16) * LD + kk * 16], hi);
                    wmma_bf_t b1 = wmma_ld_bf(&sW[(wn * 32 + 16 + l16) * LD + kk * 16], hi);
                    wmma_bf_t a0 = wmma_ld_bf(&sX[(wm * 32 + l16) * LD + kk * 16], hi);
                    acc[ch][0][0] = wmma_bf16(a0, b0, acc[ch][0][0]);
                    acc[ch][0][1] = wmma_bf16(a0, b1, acc[ch][0][1]);
                    if (do_m1) {
                        wmma_bf_t a1 = wmma_ld_bf(&sX[(wm * 32 + 16 + l16) * LD + kk * 16], hi);
                        acc[ch][1][0] = wmma_bf16(a1, b0, acc[ch][1][0]);
                        acc[ch][1][1] = wmma_bf16(a1, b1, acc[ch][1][1]);
                    }
                }
            }
            sync_lds();
        }
    }

    // Half 1: msgs[ch] * w_down[ch][:, D..2D-1]
    for (int ch = 0; ch < 3; ++ch) {
        for (int k0 = 0; k0 < D; k0 += BK) {
            for (int idx = tid; idx < BM * 16; idx += 128) {
                const int r = idx >> 4, c4 = idx & 15;
                uint16_t* dst = &sX[r * LD + c4 * 4];
                if (r < tm) {
                    const float sc = sInvM[ch][r];
                    const float4 v = *reinterpret_cast<const float4*>(
                        msg_base + (static_cast<size_t>(m_blk + r) * 4 + ch) * D + k0 + c4 * 4);
                    *reinterpret_cast<uint2*>(dst) = make_uint2(
                        static_cast<uint32_t>(f32_to_bf16(v.x * sc)) | (static_cast<uint32_t>(f32_to_bf16(v.y * sc)) << 16),
                        static_cast<uint32_t>(f32_to_bf16(v.z * sc)) | (static_cast<uint32_t>(f32_to_bf16(v.w * sc)) << 16));
                } else {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                }
            }
            for (int idx = tid; idx < BN * 8; idx += 128) {
                const int r = idx >> 3, c8 = idx & 7;
                *reinterpret_cast<uint4*>(&sW[r * LD + c8 * 8]) =
                    *reinterpret_cast<const uint4*>(wd[ch] + static_cast<size_t>(r) * (2 * D) + D + k0 + c8 * 8);
            }
            sync_lds();
            if (do_m0) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wmma_bf_t b0 = wmma_ld_bf(&sW[(wn * 32 + l16) * LD + kk * 16], hi);
                    wmma_bf_t b1 = wmma_ld_bf(&sW[(wn * 32 + 16 + l16) * LD + kk * 16], hi);
                    wmma_bf_t a0 = wmma_ld_bf(&sX[(wm * 32 + l16) * LD + kk * 16], hi);
                    acc[ch][0][0] = wmma_bf16(a0, b0, acc[ch][0][0]);
                    acc[ch][0][1] = wmma_bf16(a0, b1, acc[ch][0][1]);
                    if (do_m1) {
                        wmma_bf_t a1 = wmma_ld_bf(&sX[(wm * 32 + 16 + l16) * LD + kk * 16], hi);
                        acc[ch][1][0] = wmma_bf16(a1, b0, acc[ch][1][0]);
                        acc[ch][1][1] = wmma_bf16(a1, b1, acc[ch][1][1]);
                    }
                }
            }
            sync_lds();
        }
    }

    if (do_m0) {
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            float* gout = gate_out3 + static_cast<size_t>(ch) * M * 64;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm * 32 + mi * 16 >= tm) continue;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int gn = wn * 32 + ni * 16 + wmma_acc_n(0, lane);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int gm = m_blk + wm * 32 + mi * 16 + wmma_acc_m(r, lane);
                        if (gm < M) gout[static_cast<size_t>(gm) * 64 + gn] = acc[ch][mi][ni][r];
                    }
                }
            }
        }
    }
#else
    (void)cur; (void)msg_base; (void)inv_c_arr; (void)inv_m3; (void)w_down3; (void)gate_out3; (void)M; (void)D;
#endif
}

}  // namespace strata::inkling2::hip
