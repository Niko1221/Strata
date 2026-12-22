// src/kernels/cuda/q4s_expert.cu - Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation)
// GPU kernels for CUDA (sm_60..sm_121) and HIP wave32 (gfx1030..gfx1201, gfx1151).
//
// Design invariants:
//   1. 0-ULP bit-identical to strata::q4lite::cpu::expert_forward across all 8 S_K codes (1..8),
//      with S_xd present (trunk layers) and absent (MTP.strata, sxd_off < 0) on the decode/verify
//      and scalar-tiled prefill paths.
//   2. Zero register spills and zero local-memory arrays (STACK == 0, LOCAL == 0 under
//      tools/check_cuda_spills.py on all CUDA architectures): no runtime-indexed local arrays,
//      no __noinline__ device calls, no restrictive minBlocksPerMultiprocessor caps.
//   3. 100% CUDA-Graph and HIP-Graph capturable for q4s_fwht128 and q4s_expert_grouped
//      (zero host sync, zero allocation during launch; q4s_init() called ahead of capture).
//   4. Fast Tensor-Core prefill on CUDA sm_70+ (FP16 hi+lo exact-integer MMA for codes {1,3,4,5,6,7,8},
//      automatic 0-ULP scalar tile-grouped fallback for code 2 S2_K, small batches < 32, sm_60, HIP without WMMA,
//      or STRATA_Q4S_EXACT=1).  HIP gfx11 / gfx12: the same tile on wave32 WMMA (q4s_expert_hip_wmma.inc;
//      STRATA_Q4S_WMMA=0 keeps the scalar tile).

#include "strata/kernels/q4s_expert.hpp"
#include "strata/core/q4s_header.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include "../../q4lite/q4_codec.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include <mma.h>
#else
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

using strata::core::Q4sBlobHeader;
using strata::core::kQ4sFlagHasSxd;
using strata::core::kQ4sHeaderBytes;
using strata::q4lite::build_e8p_codebook;
using strata::q4lite::code_signed;
using strata::q4lite::kNorm128;
using strata::q4lite::q4_silu;
using strata::q4lite::sb_bytes;
using strata::q4lite::sk_half;

constexpr unsigned kFullMask = 0xFFFFFFFFu;
constexpr int kMaxDevices = 64;

// -----------------------------------------------------------------------------
// Low-level device arithmetic helpers (scalar registers only, zero local arrays)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t ld16_u(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded for all u in [0, 255], matching q4_moe.cu and q4_moe_cpu.cpp.
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; avoids quarter-rate I2F stalls on GeForce sm_86/89/120.
__device__ __forceinline__ float i2f_fast(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

// One warp = one 128-element FWHT block (4 consecutive elements per lane).
// Scalar references only (zero local array). 0-ULP identical to strata::q4lite::cpu::fwht128.
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
        const float p1 = __shfl_xor_sync(kFullMask, v1, mask);
        const float p2 = __shfl_xor_sync(kFullMask, v2, mask);
        const float p3 = __shfl_xor_sync(kFullMask, v3, mask);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kNorm128;
    v1 *= kNorm128;
    v2 *= kNorm128;
    v3 *= kNorm128;
}

// Load shared codebook table for code 1 (S1.5 trits) or code 7 (E8P magnitudes).
__device__ __forceinline__ void ensure_tab_dyn(int code, int& tab_kind, uint32_t* s_tab,
                                               const uint32_t* e8p, const uint32_t* trit,
                                               int tid, int nthreads) {
    const int want = (code == 1) ? 1 : (code == 7) ? 7 : 0;
    if (want != 0 && tab_kind != want) {
        __syncthreads();
        const uint32_t* src = (want == 7) ? e8p : trit;
        for (int i = tid; i < 512; i += nthreads) {
            s_tab[i] = src[i];
        }
        __syncthreads();
        tab_kind = want;
    }
}

template <int C>
__device__ __forceinline__ void fill_tab_static(uint32_t* s_tab, const uint32_t* e8p,
                                                const uint32_t* trit, int tid, int nthreads) {
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nthreads) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        for (int i = tid; i < 512; i += nthreads) s_tab[i] = trit[i];
        __syncthreads();
    }
}

// Unpack 8 consecutive weights (8*lane .. 8*lane+7) of a 256-weight superblock into two 4-byte words (w0, w1).
// Signed int8 for codes 1, 7, 8; unsigned raw bits for codes 2..6.
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab,
                                        uint32_t& w0, uint32_t& w1) {
    const uint8_t* pl = blk + 6;
    if constexpr (C == 7) {
        const uint32_t v = ld16_u(pl + 2 * lane);
        const uint32_t idx = v & 0xFFu;
        const uint32_t sg = v >> 8;
        const uint32_t m0 = tab[idx * 2];
        const uint32_t m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const int p = 8 * lane;
        const int k0 = p / 5;
        const int o = p - 5 * k0;
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 8) {
        const int idx0 = lane * 8;
        w0 = static_cast<uint32_t>(pl[idx0]) | (static_cast<uint32_t>(pl[idx0 + 1]) << 8) |
             (static_cast<uint32_t>(pl[idx0 + 2]) << 16) | (static_cast<uint32_t>(pl[idx0 + 3]) << 24);
        w1 = static_cast<uint32_t>(pl[idx0 + 4]) | (static_cast<uint32_t>(pl[idx0 + 5]) << 8) |
             (static_cast<uint32_t>(pl[idx0 + 6]) << 16) | (static_cast<uint32_t>(pl[idx0 + 7]) << 24);
    } else if constexpr (C == 2 || C == 3) {
        const int nb2 = lane * 2;
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (C == 3) {
            const uint32_t hb = pl[64 + lane];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w0 = a;
        w1 = b;
    } else {
        // C == 4, 5, 6
        const int nb = lane * 4;
        const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
        uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (C == 5) {
            const uint32_t hb = pl[128 + lane];
            a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (C == 6) {
            const uint32_t h0 = pl[128 + lane * 2], h1 = pl[128 + lane * 2 + 1];
            a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
        w0 = a;
        w1 = b;
    }
}

}  // namespace

template <int C>
__device__ __forceinline__ void unpack8_public(const uint8_t* blk, int lane, const uint32_t* tab,
                                               uint32_t& w0, uint32_t& w1) {
    unpack8<C>(blk, lane, tab, w0, w1);
}

namespace {

// Runtime-code unpack8 -> (w0, w1, is_signed, half_offset) so decode/scalar kernels stay tiny in I-cache & registers.
__device__ __forceinline__ void unpack8_dyn(int code, const uint8_t* blk, int lane, const uint32_t* tab,
                                            uint32_t& w0, uint32_t& w1) {
    switch (code) {
    case 1: unpack8<1>(blk, lane, tab, w0, w1); break;
    case 2: unpack8<2>(blk, lane, tab, w0, w1); break;
    case 3: unpack8<3>(blk, lane, tab, w0, w1); break;
    case 4: unpack8<4>(blk, lane, tab, w0, w1); break;
    case 5: unpack8<5>(blk, lane, tab, w0, w1); break;
    case 6: unpack8<6>(blk, lane, tab, w0, w1); break;
    case 7: unpack8<7>(blk, lane, tab, w0, w1); break;
    case 8: unpack8<8>(blk, lane, tab, w0, w1); break;
    default: w0 = 0; w1 = 0; break;
    }
}

__device__ __forceinline__ void decode_q8_f32(uint32_t w0, uint32_t w1, bool is_signed, float half,
                                              float& q0, float& q1, float& q2, float& q3,
                                              float& q4, float& q5, float& q6, float& q7) {
    const uint32_t p0 = is_signed ? (w0 ^ 0x80808080u) : w0;
    const uint32_t p1 = is_signed ? (w1 ^ 0x80808080u) : w1;
    const float bias = is_signed ? 8388736.0f : 8388608.0f;
    if (is_signed) {
        q0 = __uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias;
        q1 = __uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias;
        q2 = __uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias;
        q3 = __uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias;
        q4 = __uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias;
        q5 = __uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias;
        q6 = __uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias;
        q7 = __uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias;
    } else {
        q0 = (__uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias) - half;
        q1 = (__uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias) - half;
        q2 = (__uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias) - half;
        q3 = (__uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias) - half;
        q4 = (__uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias) - half;
        q5 = (__uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias) - half;
        q6 = (__uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias) - half;
        q7 = (__uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias) - half;
    }
}

__device__ __forceinline__ float dot8_fma(float q0, float q1, float q2, float q3,
                                          float q4, float q5, float q6, float q7,
                                          const float* xptr) {
    const float4* xp = reinterpret_cast<const float4*>(xptr);
    const float4 xa = xp[0];
    const float4 xb = xp[1];
    float s = 0.0f;
    s = fmaf(q0, xa.x, s);
    s = fmaf(q1, xa.y, s);
    s = fmaf(q2, xa.z, s);
    s = fmaf(q3, xa.w, s);
    s = fmaf(q4, xb.x, s);
    s = fmaf(q5, xb.y, s);
    s = fmaf(q6, xb.z, s);
    s = fmaf(q7, xb.w, s);
    return s;
}

// -----------------------------------------------------------------------------
// Kernel 1: FWHT-128 rotation (M rows x K floats, K % 128 == 0)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_q4s_fwht128(const float* x, float* y, int n128) {
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                    (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n128) return;
    const size_t off = static_cast<size_t>(blk) * 128 + static_cast<size_t>(lane) * 4;
    const float4 f = *reinterpret_cast<const float4*>(x + off);
    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
    fwht128_warp(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(y + off) = make_float4(v0, v1, v2, v3);
}

// -----------------------------------------------------------------------------
// Kernel 2 & 3: Decode / Verify Grouped Q4S (GU, Act, DN)
// 100% CUDA/HIP Graph capturable, 0-ULP bit-identical, 0 stack / 0 local arrays.
// -----------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 6)
k_q4s_grouped_gemv(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups_dev,
                   int cap_groups,
                   const int32_t* __restrict__ ent_dst,
                   const int32_t* __restrict__ ent_tok,
                   const float* __restrict__ act_in,
                   float* __restrict__ out,
                   int rows,
                   int K,
                   const uint32_t* __restrict__ e8p,
                   const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int g_sub = lane >> 3;
    const int idx0 = lane * 8;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int safe_row = (row < rows) ? row : (rows - 1);
        const uint8_t* rowp = wbase + static_cast<size_t>(safe_row) * static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const bool is_sgn = code_signed(code);
        const float half = sk_half(code);

        for (int e0 = s0; e0 < s1; e0 += 4) {
            const int cnt = min(4, s1 - e0);
            const int o0 = (DN ? (e0 + 0) : ent_tok[e0 + 0]) * K;
            const int o1 = (cnt > 1) ? ((DN ? (e0 + 1) : ent_tok[e0 + 1]) * K) : o0;
            const int o2 = (cnt > 2) ? ((DN ? (e0 + 2) : ent_tok[e0 + 2]) * K) : o0;
            const int o3 = (cnt > 3) ? ((DN ? (e0 + 3) : ent_tok[e0 + 3]) * K) : o0;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (row < rows) {
#pragma unroll 1
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blk = rowp + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk))));
                    const float eff = D * div255(blk[2 + g_sub]);
                    uint32_t w0, w1;
                    unpack8_dyn(code, blk, lane, s_tab, w0, w1);
                    float q0, q1, q2, q3, q4, q5, q6, q7;
                    decode_q8_f32(w0, w1, is_sgn, half, q0, q1, q2, q3, q4, q5, q6, q7);
                    const int xoff = sb * 256 + idx0;
                    a0 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o0 + xoff)), a0);
                    if (cnt > 1) a1 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o1 + xoff)), a1);
                    if (cnt > 2) a2 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o2 + xoff)), a2);
                    if (cnt > 3) a3 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o3 + xoff)), a3);
                }
            }
            a0 = warp_sum(a0);
            if (cnt > 1) a1 = warp_sum(a1);
            if (cnt > 2) a2 = warp_sum(a2);
            if (cnt > 3) a3 = warp_sum(a3);

            if (lane == 0 && row < rows) {
                if constexpr (DN) {
                    const size_t d0 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 0] : (e0 + 0));
                    out[d0 * static_cast<size_t>(rows) + row] = a0;
                    if (cnt > 1) {
                        const size_t d1 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 1] : (e0 + 1));
                        out[d1 * static_cast<size_t>(rows) + row] = a1;
                    }
                    if (cnt > 2) {
                        const size_t d2 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 2] : (e0 + 2));
                        out[d2 * static_cast<size_t>(rows) + row] = a2;
                    }
                    if (cnt > 3) {
                        const size_t d3 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 3] : (e0 + 3));
                        out[d3 * static_cast<size_t>(rows) + row] = a3;
                    }
                } else {
                    out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + row] = a0;
                    if (cnt > 1) out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + row] = a1;
                    if (cnt > 2) out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + row] = a2;
                    if (cnt > 3) out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + row] = a3;
                }
            }
        }
    }
}

// Stage 2 for decode / verify: per group g, for e in [grp_start[g], grp_start[g+1]),
// computes a = FWHT128( (silu(gate) * up) / S_xd ) (dividing by 1 when !has_sxd).
__global__ void __launch_bounds__(256)
k_q4s_grouped_act(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups_dev,
                  int cap_groups,
                  const float* __restrict__ gu_scratch,
                  float* __restrict__ act_scratch,
                  int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            float* a_row = act_scratch + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                *reinterpret_cast<float4*>(a_row + idx) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// -----------------------------------------------------------------------------
// Cleanroom zero-I2F dp4a (0x4B400000) Q4S Decode / Verify Kernels (CUDA sm_61+)
// 2 rows/warp (8 rows/CTA), cooperative SMEM int8 activation staging, fused
// SwiGLU + FWHT-128 + int8 quantization in Stage 2. 100% Graph-capturable, 0 spills.
// -----------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_grouped_dp4a(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups_dev,
                   int cap_groups,
                   const int32_t* __restrict__ ent_dst,
                   const int32_t* __restrict__ ent_tok,
                   const void* __restrict__ act_in,
                   size_t dn_xs_byte_off,
                   float* __restrict__ out,
                   int rows,
                   int K,
                   const uint32_t* __restrict__ e8p,
                   const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) grp_ptr; (void) grp_start; (void) n_groups_dev; (void) cap_groups;
    (void) ent_dst; (void) ent_tok; (void) act_in; (void) dn_xs_byte_off;
    (void) out; (void) rows; (void) K; (void) e8p; (void) trit;
    __trap();
#else
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) uint32_t s_xq[4][512];   // up to 4 entries x 2048 int8
    __shared__ __align__(16) float s_xs[4][32];       // up to 4 entries x 32 64-elem group scales
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    const int r1 = r0 + 1;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int nw_row = K >> 2;
    const int g_sub = lane >> 3;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int sr0 = (r0 < rows) ? r0 : (rows - 1);
        const int sr1 = (r1 < rows) ? r1 : (rows - 1);
        const size_t row_stride = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const uint8_t* rowp0 = wbase + static_cast<size_t>(sr0) * row_stride;
        const uint8_t* rowp1 = wbase + static_cast<size_t>(sr1) * row_stride;
        const bool is_sgn = code_signed(code);
        const uint32_t kC = is_sgn ? 0u : (((1u << code) - 1u) * 0x01010101u);
        const float hscale = is_sgn ? 1.0f : 0.5f;

        for (int e0 = s0; e0 < s1; e0 += 4) {
            const int cnt = min(4, s1 - e0);
            if constexpr (!DN) {
                const float* xr = reinterpret_cast<const float*>(act_in);
                const int total_g = cnt * ngr;
                for (int idx = warp; idx < total_g; idx += 4) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    const int tok = ent_tok[e0 + j];
                    const float2 v = *reinterpret_cast<const float2*>(
                        xr + static_cast<size_t>(tok) * static_cast<size_t>(K) + gi * 64 + lane * 2);
                    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                    const uint32_t lo16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t hi16 = __shfl_xor_sync(kFullMask, lo16, 1);
                    if ((lane & 1) == 0) s_xq[j][gi * 16 + (lane >> 1)] = lo16 | (hi16 << 16);
                    if (lane == 0) s_xs[j][gi] = sc;
                }
            } else {
                const uint32_t* xq_all = reinterpret_cast<const uint32_t*>(act_in);
                const float* xs_all = reinterpret_cast<const float*>(
                    reinterpret_cast<const uint8_t*>(act_in) + dn_xs_byte_off);
                const int total_w = cnt * nw_row;
                for (int idx = tid; idx < total_w; idx += 128) {
                    const int j = idx / nw_row;
                    const int wi = idx - j * nw_row;
                    s_xq[j][wi] = xq_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(nw_row) + wi];
                }
                const int total_g = cnt * ngr;
                for (int idx = tid; idx < total_g; idx += 128) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    s_xs[j][gi] = xs_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(ngr) + gi];
                }
            }
            __syncthreads();

            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            if (r0 < rows) {
#pragma unroll 1
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const float D0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0))));
                    const float D1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1))));
                    const float eff0 = D0 * div255(blk0[2 + g_sub]) * hscale;
                    const float eff1 = D1 * div255(blk1[2 + g_sub]) * hscale;
                    uint32_t w0a, w1a, w0b, w1b;
                    unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                    unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                    if (!is_sgn) {
                        w0a = swar_sub4(w0a << 1, kC);
                        w1a = swar_sub4(w1a << 1, kC);
                        w0b = swar_sub4(w0b << 1, kC);
                        w1b = swar_sub4(w1b << 1, kC);
                    }
                    const int gi = sb * 4 + g_sub;
                    const int wi = sb * 64 + lane * 2;
                    {
                        const int x0 = static_cast<int>(s_xq[0][wi]);
                        const int x1 = static_cast<int>(s_xq[0][wi + 1]);
                        const float xs = s_xs[0][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a00 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a00);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a10 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a10);
                    }
                    if (cnt > 1) {
                        const int x0 = static_cast<int>(s_xq[1][wi]);
                        const int x1 = static_cast<int>(s_xq[1][wi + 1]);
                        const float xs = s_xs[1][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a01 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a01);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a11 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a11);
                    }
                    if (cnt > 2) {
                        const int x0 = static_cast<int>(s_xq[2][wi]);
                        const int x1 = static_cast<int>(s_xq[2][wi + 1]);
                        const float xs = s_xs[2][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a02 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a02);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a12 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a12);
                    }
                    if (cnt > 3) {
                        const int x0 = static_cast<int>(s_xq[3][wi]);
                        const int x1 = static_cast<int>(s_xq[3][wi + 1]);
                        const float xs = s_xs[3][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a03 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a03);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a13 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a13);
                    }
                }
            }
            a00 = warp_sum(a00); a10 = warp_sum(a10);
            if (cnt > 1) { a01 = warp_sum(a01); a11 = warp_sum(a11); }
            if (cnt > 2) { a02 = warp_sum(a02); a12 = warp_sum(a12); }
            if (cnt > 3) { a03 = warp_sum(a03); a13 = warp_sum(a13); }

            if (lane == 0 && r0 < rows) {
                const bool has_r1 = (r1 < rows);
                if constexpr (DN) {
                    const size_t d0 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 0] : (e0 + 0)) * static_cast<size_t>(rows);
                    out[d0 + r0] = a00; if (has_r1) out[d0 + r1] = a10;
                    if (cnt > 1) {
                        const size_t d1 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 1] : (e0 + 1)) * static_cast<size_t>(rows);
                        out[d1 + r0] = a01; if (has_r1) out[d1 + r1] = a11;
                    }
                    if (cnt > 2) {
                        const size_t d2 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 2] : (e0 + 2)) * static_cast<size_t>(rows);
                        out[d2 + r0] = a02; if (has_r1) out[d2 + r1] = a12;
                    }
                    if (cnt > 3) {
                        const size_t d3 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 3] : (e0 + 3)) * static_cast<size_t>(rows);
                        out[d3 + r0] = a03; if (has_r1) out[d3 + r1] = a13;
                    }
                } else {
                    out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + r0] = a00;
                    if (has_r1) out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + r1] = a10;
                    if (cnt > 1) {
                        out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + r0] = a01;
                        if (has_r1) out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + r1] = a11;
                    }
                    if (cnt > 2) {
                        out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + r0] = a02;
                        if (has_r1) out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + r1] = a12;
                    }
                    if (cnt > 3) {
                        out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + r0] = a03;
                        if (has_r1) out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + r1] = a13;
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

// Fused Stage 2 for dp4a decode: SwiGLU / S_xd -> FWHT-128 -> in-register 64-elem int8 quantization into act_scratch.
__global__ void __launch_bounds__(256)
k_q4s_grouped_act_dp4a(const unsigned long long* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups_dev,
                       int cap_groups,
                       const float* __restrict__ gu_scratch,
                       void* __restrict__ act_scratch,
                       size_t dn_xs_byte_off,
                       int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ngr = n_ff >> 6;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    uint8_t* xq_base = reinterpret_cast<uint8_t*>(act_scratch);
    float* xs_base = reinterpret_cast<float*>(xq_base + dn_xs_byte_off);

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            uint8_t* xq_row = xq_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            float* xs_row = xs_base + static_cast<size_t>(e) * static_cast<size_t>(ngr);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                // 16 consecutive lanes x 4 floats = 64 floats = 1 quantization group (half-warp reduce).
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv)))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv)))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv)))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv)))));
                *reinterpret_cast<uint32_t*>(xq_row + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if ((lane & 15) == 0) xs_row[b * 2 + (lane >> 4)] = sc;
            }
        }
    }
}
#endif  // !STRATA_USE_HIP && !__HIPCC__

// -----------------------------------------------------------------------------
// Prefill kernels: tile builder, parallel Stage 2, 0-ULP scalar tiled fallback,
// and CUDA sm_70+ exact-integer FP16 Tensor-Core kernels.
// -----------------------------------------------------------------------------

constexpr int kScalarTileN = 16;
constexpr int kTcM = 64;
constexpr int kTcN = 32;
constexpr int kTcLd = 72;
constexpr int kTcCl = kTcM + 4;

// Small copy kernel for mapped host -> device group table upload (zero copy-engine stall, zero stack frame).
__global__ void __launch_bounds__(128)
k_q4s_copy_u32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int nw) {
    for (int i = static_cast<int>(threadIdx.x); i < nw; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

// Build tile lists for prefill on device (1 block of 256 threads).
// If by_code == false: builds a single unified tile list (tile_n = 16) in slot 0.
// If by_code == true: builds per-code compacted tile lists for c in 1..8 (tile_n = 32 for TC codes {1,3..8},
// tile_n = 16 for code 2 S2_K) at offsets c * tile_stride, with counts in code_ntiles[c].
// Also populates ent_grp[e] = g when ent_grp != nullptr.
__global__ void __launch_bounds__(256)
k_q4s_build_tiles(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  int n_groups,
                  int n_entries,
                  int is_dn,
                  int by_code,
                  int tile_stride,
                  int32_t* __restrict__ tile_g,
                  int32_t* __restrict__ tile_j,
                  int32_t* __restrict__ code_ntiles,
                  int32_t* __restrict__ ent_grp,
                  int tc_tile_n = kTcN) {
    __shared__ int32_t s_off[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) s_off[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        if (!by_code) {
            int nt = 0;
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                const int s0 = grp_start[g];
                const int s1 = grp_start[g + 1];
                if (!blob || s1 <= s0) continue;
                const int cnt = s1 - s0;
                const int ntg = (cnt + kScalarTileN - 1) / kScalarTileN;
                for (int j = 0; j < ntg; ++j) {
                    if (nt < tile_stride) {
                        tile_g[nt] = g;
                        tile_j[nt] = j;
                    }
                    ++nt;
                }
            }
            code_ntiles[0] = min(nt, tile_stride);
        } else {
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                const int s0 = grp_start[g];
                const int s1 = grp_start[g + 1];
                if (!blob || s1 <= s0) continue;
                const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                const int c = (is_dn ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code)) & 15;
                if (c < 1 || c > 8) continue;
                const int tn = (by_code == 3) ? 192 : ((by_code == 1 && c == 2) ? kScalarTileN : tc_tile_n);
                const int cnt = s1 - s0;
                const int ntg = (cnt + tn - 1) / tn;
                const int base = c * tile_stride;
                int pos = s_off[c];
                for (int j = 0; j < ntg; ++j) {
                    if (pos < tile_stride) {
                        tile_g[base + pos] = g;
                        tile_j[base + pos] = j;
                        ++pos;
                    }
                }
                s_off[c] = pos;
            }
            for (int c = 0; c < 9; ++c) code_ntiles[c] = s_off[c];
        }
    }

    if (ent_grp != nullptr) {
        for (int g = 0; g < n_groups; ++g) {
            const int s0 = grp_start[g];
            const int s1 = grp_start[g + 1];
            for (int e = s0 + tid; e < s1; e += 256) {
                if (e >= 0 && e < n_entries) ent_grp[e] = g;
            }
        }
    }
}

// Parallel Stage 2 for prefill: 1 block per entry e in [0, n_entries).
__global__ void __launch_bounds__(256)
k_q4s_prefill_act(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ ent_grp,
                  int n_entries,
                  const float* __restrict__ gu_scratch,
                  float* __restrict__ act_scratch,
                  int n_ff) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_entries) return;
    const int g = ent_grp[e];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
    const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
    float* a_row = act_scratch + static_cast<size_t>(e) * static_cast<size_t>(n_ff);

    for (int b = warp; b < n128; b += nwarps) {
        const int idx = b * 128 + lane * 4;
        float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
        float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
        float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
        float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
        if (sxd != nullptr) {
            v0 /= __half2float(sxd[idx + 0]);
            v1 /= __half2float(sxd[idx + 1]);
            v2 /= __half2float(sxd[idx + 2]);
            v3 /= __half2float(sxd[idx + 3]);
        }
        fwht128_warp(v0, v1, v2, v3, lane);
        *reinterpret_cast<float4*>(a_row + idx) = make_float4(v0, v1, v2, v3);
    }
}

// 0-ULP scalar tile-grouped kernel (weights read once per tile of up to 16 entries).
// Shared-memory accumulators s_acc[4][16][33] (8.25 KiB, zero bank conflicts) -> ZERO local arrays, ~40 regs.
template <bool DN>
__global__ void __launch_bounds__(128)
k_q4s_scalar_tile(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const float* __restrict__ act_in,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ float s_acc[4][kScalarTileN][33];
    __shared__ int32_t s_idx[kScalarTileN];
    __shared__ int32_t s_dst[kScalarTileN];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;

    const int s0 = grp_start[g];
    const int s1 = grp_start[g + 1];
    const int first = s0 + jt * kScalarTileN;
    const int cnt = min(kScalarTileN, s1 - first);
    if (cnt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
    const int sbb = sb_bytes(code);
    if (sbb == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    if (tid < cnt) {
        const int e = first + tid;
        s_idx[tid] = DN ? e : ent_tok[e];
        s_dst[tid] = DN ? (ent_dst ? ent_dst[e] : e) : e;
    }
    if (code == 7) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = e8p[i];
    } else if (code == 1) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = trit[i];
    }
    for (int t = 0; t < cnt; ++t) {
        s_acc[warp][t][lane] = 0.0f;
    }
    __syncthreads();

    if (row < rows) {
        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int nsb = K >> 8;
        const int g_sub = lane >> 3;
        const int idx0 = lane * 8;
        const uint8_t* rowp = wbase + static_cast<size_t>(row) * static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const bool is_sgn = code_signed(code);
        const float half = sk_half(code);

#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk))));
            const float eff = D * div255(blk[2 + g_sub]);
            uint32_t w0, w1;
            unpack8_dyn(code, blk, lane, s_tab, w0, w1);
            float q0, q1, q2, q3, q4, q5, q6, q7;
            decode_q8_f32(w0, w1, is_sgn, half, q0, q1, q2, q3, q4, q5, q6, q7);
            const int xoff = sb * 256 + idx0;
            for (int t = 0; t < cnt; ++t) {
                const float* xptr = act_in + static_cast<size_t>(s_idx[t]) * static_cast<size_t>(K) + xoff;
                const float s = dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, xptr);
                s_acc[warp][t][lane] = fmaf(eff, s, s_acc[warp][t][lane]);
            }
        }
        for (int t = 0; t < cnt; ++t) {
            const float v = warp_sum(s_acc[warp][t][lane]);
            if (lane == 0) {
                out[static_cast<size_t>(s_dst[t]) * static_cast<size_t>(rows) + row] = v;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// CUDA sm_70+ Exact-Integer FP16 Tensor-Core Prefill Kernels (hi + lo split)
// -----------------------------------------------------------------------------
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gsrc);
#else
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(gsrc));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// 8 weights (w0, w1) -> 8 exact integers as fp16 in one 16-byte uint4 (no local arrays).
template <int C>
__device__ __forceinline__ uint4 decode8_int_h(uint32_t w0, uint32_t w1) {
    constexpr uint32_t k1024 = 0x64006400u;
    constexpr uint32_t k1152 = 0x64806480u;
    if constexpr (code_signed(C)) {
        const uint32_t x0 = w0 ^ 0x80808080u;
        const uint32_t x1 = w1 ^ 0x80808080u;
        const uint32_t lo0 = __byte_perm(x0, 0x64646464u, 0x5140);
        const uint32_t hi0 = __byte_perm(x0, 0x64646464u, 0x5342);
        const uint32_t lo1 = __byte_perm(x1, 0x64646464u, 0x5140);
        const uint32_t hi1 = __byte_perm(x1, 0x64646464u, 0x5342);
        const __half2 r0 = __hsub2(*reinterpret_cast<const __half2*>(&lo0), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r1 = __hsub2(*reinterpret_cast<const __half2*>(&hi0), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r2 = __hsub2(*reinterpret_cast<const __half2*>(&lo1), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r3 = __hsub2(*reinterpret_cast<const __half2*>(&hi1), *reinterpret_cast<const __half2*>(&k1152));
        return make_uint4(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1),
                          *reinterpret_cast<const uint32_t*>(&r2), *reinterpret_cast<const uint32_t*>(&r3));
    } else {
        constexpr float kNegC = (C == 2) ? -3.0f : (C == 3) ? -7.0f : (C == 4) ? -15.0f : (C == 5) ? -31.0f : -63.0f;
        const __half2 two = __floats2half2_rn(2.0f, 2.0f);
        const __half2 negc = __floats2half2_rn(kNegC, kNegC);
        const uint32_t lo0 = __byte_perm(w0, 0x64646464u, 0x5140);
        const uint32_t hi0 = __byte_perm(w0, 0x64646464u, 0x5342);
        const uint32_t lo1 = __byte_perm(w1, 0x64646464u, 0x5140);
        const uint32_t hi1 = __byte_perm(w1, 0x64646464u, 0x5342);
        const __half2 u0 = __hsub2(*reinterpret_cast<const __half2*>(&lo0), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u1 = __hsub2(*reinterpret_cast<const __half2*>(&hi0), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u2 = __hsub2(*reinterpret_cast<const __half2*>(&lo1), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u3 = __hsub2(*reinterpret_cast<const __half2*>(&hi1), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 r0 = __hfma2(u0, two, negc);
        const __half2 r1 = __hfma2(u1, two, negc);
        const __half2 r2 = __hfma2(u2, two, negc);
        const __half2 r3 = __hfma2(u3, two, negc);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1),
                          *reinterpret_cast<const uint32_t*>(&r2), *reinterpret_cast<const uint32_t*>(&r3));
    }
}

template <int C>
struct TcStage {
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNw = (kB + 6) / 4;
    static constexpr int kBytes = ((kTcM * kNw * 4) + 127) / 128 * 128;
};

constexpr int kVoltaCwLd = 20;
constexpr size_t kVoltaCwBytes = 4 * 16 * kVoltaCwLd * sizeof(float);

template <int C>
constexpr size_t tc_smem_bytes(size_t volta_extra) {
    return 2 * static_cast<size_t>(TcStage<C>::kBytes) +
           static_cast<size_t>(kTcM) * kTcLd * 2 +
           2 * static_cast<size_t>(kTcN) * kTcLd * 2 +
           ((C == 1 || C == 7) ? 2048 : 0) +
           static_cast<size_t>(kTcN) * 4 +
           volta_extra;
}

template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows,
                                               int nsb, int sb, int tid) {
    constexpr int NW = TcStage<C>::kNw;
    constexpr int B = TcStage<C>::kB;
    for (int i = tid; i < kTcM * NW; i += 128) {
        const int r = i / NW;
        const int w = i - r * NW;
        const int gr = (row0 + r < rows) ? (row0 + r) : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(
            wbase + static_cast<size_t>(gr) * static_cast<size_t>(nsb) * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3u) + B) {
            cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * static_cast<uint64_t>(w)));
        }
    }
}

template <int C>
__device__ __forceinline__ const uint8_t* tc_stage_row(const uint8_t* stage, const uint8_t* wbase,
                                                       int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(
        wbase + static_cast<size_t>(row) * static_cast<size_t>(nsb) * TcStage<C>::kB +
        static_cast<size_t>(sb) * TcStage<C>::kB);
    return stage + r * TcStage<C>::kNw * 4 + (ua & 3u);
}

// Pre-split float activations into per-64 power-of-two scaled (xh, xl) FP16 pairs + inverse scale xs.
__global__ void __launch_bounds__(256)
k_q4s_split_act(const float* __restrict__ x, size_t n_groups,
                __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    e = min(max(e, -100), 100);
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);

    const float vx = v.x * sc;
    const float vy = v.y * sc;
    const __half h0 = __float2half_rn(vx);
    const __half h1 = __float2half_rn(vy);
    const __half l0 = __float2half_rn(vx - __half2float(h0));
    const __half l1 = __float2half_rn(vy - __half2float(h1));
    const __half2 hh = __halves2half2(h0, h1);
    const __half2 ll = __halves2half2(l0, l1);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&ll);
    if (lane == 0) isc_out[gi] = isc;
}

// Per-code Tensor-Core grouped kernel (kTcM = 64 rows x kTcN = 32 entries per CTA).
// ZERO local C arrays (all scalars) -> guaranteed STACK == 0 and LOCAL == 0 on all sm_70..sm_121.
template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_tc(const unsigned long long* __restrict__ grp_ptr,
         const int32_t* __restrict__ grp_start,
         const int32_t* __restrict__ tile_g,
         const int32_t* __restrict__ tile_j,
         const int32_t* __restrict__ ntiles_ptr,
         const int32_t* __restrict__ ent_dst,
         const int32_t* __restrict__ ent_tok,
         const __half* __restrict__ xh,
         const __half* __restrict__ xl,
         const float* __restrict__ xs,
         float* __restrict__ out,
         int rows,
         int K,
         const uint32_t* __restrict__ e8p,
         const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;

    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    constexpr int SB = TcStage<C>::kBytes;
    uint8_t* stg0 = smem;
    uint8_t* stg1 = smem + SB;
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + kTcN * kTcLd;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xl + kTcN * kTcLd);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int half_col = (tid & 1) * 32;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int rA = warp * 16 + gq;
    const int rB = rA + 8;
    const bool okA = (row0 + rA < rows);
    const bool okB = (row0 + rB < rows);

    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;  // 0..15
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (xr0 + 16 < nt) ? (DN ? (first + xr0 + 16) : ent_tok[first + xr0 + 16]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    // 4 x 4 = 16 scalar float accumulators (no local C array)
    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
    float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
    float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    uint4 rl0 = make_uint4(0, 0, 0, 0), rl1 = make_uint4(0, 0, 0, 0);
    float rs = 1.0f;

    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            const size_t o = static_cast<size_t>(xrow0) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh0 = *reinterpret_cast<const uint4*>(xh + o);
            rl0 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (xrow1 >= 0) {
            const size_t o = static_cast<size_t>(xrow1) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh1 = *reinterpret_cast<const uint4*>(xh + o);
            rl1 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 1.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xh + xr0 * kTcLd + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xl + xr0 * kTcLd + xc8) = rl0;
        *reinterpret_cast<uint4*>(Xh + (xr0 + 16) * kTcLd + xc8) = rh1;
        *reinterpret_cast<uint4*>(Xl + (xr0 + 16) * kTcLd + xc8) = rl1;
        if (tid < kTcN) Sx[tid] = rs;
    };

    tc_stage_issue<C>(stg0, wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) {
            uint8_t* nxt = ((sb & 1) == 0) ? stg1 : stg0;
            tc_stage_issue<C>(nxt, wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* cur = ((sb & 1) == 0) ? stg0 : stg1;
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, okA ? (row0 + rA) : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, okB ? (row0 + rB) : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkA))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkB))));

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);

            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_col);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = decode8_int_h<C>(w0, w1);
            }
            __syncthreads();

            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
            float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
            // Volta (sm_70): WMMA 16x16x16 fp16 -> fp32 with two scalar fragments
            using namespace nvcuda;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
            wmma::fill_fragment(acc0, 0.0f);
            wmma::fill_fragment(acc1, 0.0f);
            const __half* Wrow0 = Ws + warp * 16 * kTcLd;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, Wrow0 + k16 * 16, kTcLd);
                {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, Xh + k16 * 16, kTcLd);
                    wmma::mma_sync(acc0, fa, fb, acc0);
                    wmma::load_matrix_sync(fb, Xl + k16 * 16, kTcLd);
                    wmma::mma_sync(acc0, fa, fb, acc0);
                }
                if (16 < nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, Xh + 16 * kTcLd + k16 * 16, kTcLd);
                    wmma::mma_sync(acc1, fa, fb, acc1);
                    wmma::load_matrix_sync(fb, Xl + 16 * kTcLd + k16 * 16, kTcLd);
                    wmma::mma_sync(acc1, fa, fb, acc1);
                }
            }
            float* Cw = Sx + kTcN + warp * 16 * kVoltaCwLd;
            __syncwarp();
            wmma::store_matrix_sync(Cw, acc0, kVoltaCwLd, wmma::mem_row_major);
            __syncwarp();
            c00 = Cw[gq * kVoltaCwLd + 2 * tq];
            c01 = Cw[gq * kVoltaCwLd + 2 * tq + 1];
            c02 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq];
            c03 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq + 1];
            c10 = Cw[gq * kVoltaCwLd + 8 + 2 * tq];
            c11 = Cw[gq * kVoltaCwLd + 8 + 2 * tq + 1];
            c12 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq];
            c13 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq + 1];
            if (16 < nt) {
                __syncwarp();
                wmma::store_matrix_sync(Cw, acc1, kVoltaCwLd, wmma::mem_row_major);
                __syncwarp();
                c20 = Cw[gq * kVoltaCwLd + 2 * tq];
                c21 = Cw[gq * kVoltaCwLd + 2 * tq + 1];
                c22 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq];
                c23 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq + 1];
                c30 = Cw[gq * kVoltaCwLd + 8 + 2 * tq];
                c31 = Cw[gq * kVoltaCwLd + 8 + 2 * tq + 1];
                c32 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq];
                c33 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq + 1];
            }
            __syncwarp();
#else
            // sm_75 (m16n8k8 x 2) and sm_80+ (m16n8k16)
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3,
                        Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
                {
                    uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    const int off0 = (((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh0, bh1, bh2, bh3, Xh + off0);
                    ldsm_x4(bl0, bl1, bl2, bl3, Xl + off0);
                    mma16816(c00, c01, c02, c03, a0, a1, a2, a3, bh0, bh1);
                    mma16816(c10, c11, c12, c13, a0, a1, a2, a3, bh2, bh3);
                    mma16816(c00, c01, c02, c03, a0, a1, a2, a3, bl0, bl1);
                    mma16816(c10, c11, c12, c13, a0, a1, a2, a3, bl2, bl3);
                }
                if (16 < nt) {
                    uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    const int off1 = (16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh0, bh1, bh2, bh3, Xh + off1);
                    ldsm_x4(bl0, bl1, bl2, bl3, Xl + off1);
                    mma16816(c20, c21, c22, c23, a0, a1, a2, a3, bh0, bh1);
                    mma16816(c30, c31, c32, c33, a0, a1, a2, a3, bh2, bh3);
                    mma16816(c20, c21, c22, c23, a0, a1, a2, a3, bl0, bl1);
                    mma16816(c30, c31, c32, c33, a0, a1, a2, a3, bl2, bl3);
                }
            }
#endif
            const float effA = okA ? (DhA * div255(blkA[2 + g]) * kHalfScale) : 0.0f;
            const float effB = okB ? (DhB * div255(blkB[2 + g]) * kHalfScale) : 0.0f;
            {
                const float s0 = Sx[0 + 2 * tq], s1 = Sx[0 + 2 * tq + 1];
                t00 += (effA * s0) * c00; t01 += (effA * s1) * c01;
                t02 += (effB * s0) * c02; t03 += (effB * s1) * c03;
            }
            {
                const float s0 = Sx[8 + 2 * tq], s1 = Sx[8 + 2 * tq + 1];
                t10 += (effA * s0) * c10; t11 += (effA * s1) * c11;
                t12 += (effB * s0) * c12; t13 += (effB * s1) * c13;
            }
            if (16 < nt) {
                const float s0 = Sx[16 + 2 * tq], s1 = Sx[16 + 2 * tq + 1];
                t20 += (effA * s0) * c20; t21 += (effA * s1) * c21;
                t22 += (effB * s0) * c22; t23 += (effB * s1) * c23;
                const float s2 = Sx[24 + 2 * tq], s3 = Sx[24 + 2 * tq + 1];
                t30 += (effA * s2) * c30; t31 += (effA * s3) * c31;
                t32 += (effB * s2) * c32; t33 += (effB * s3) * c33;
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    Cb[(0 + 2 * tq) * kTcCl + rA] = t00;
    Cb[(0 + 2 * tq + 1) * kTcCl + rA] = t01;
    Cb[(0 + 2 * tq) * kTcCl + rB] = t02;
    Cb[(0 + 2 * tq + 1) * kTcCl + rB] = t03;
    Cb[(8 + 2 * tq) * kTcCl + rA] = t10;
    Cb[(8 + 2 * tq + 1) * kTcCl + rA] = t11;
    Cb[(8 + 2 * tq) * kTcCl + rB] = t12;
    Cb[(8 + 2 * tq + 1) * kTcCl + rB] = t13;
    Cb[(16 + 2 * tq) * kTcCl + rA] = t20;
    Cb[(16 + 2 * tq + 1) * kTcCl + rA] = t21;
    Cb[(16 + 2 * tq) * kTcCl + rB] = t22;
    Cb[(16 + 2 * tq + 1) * kTcCl + rB] = t23;
    Cb[(24 + 2 * tq) * kTcCl + rA] = t30;
    Cb[(24 + 2 * tq + 1) * kTcCl + rA] = t31;
    Cb[(24 + 2 * tq) * kTcCl + rB] = t32;
    Cb[(24 + 2 * tq + 1) * kTcCl + rB] = t33;
    __syncthreads();

    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int c = i / kTcM;
        const int r = i - c * kTcM;
        if (c < nt && row0 + r < rows) {
            const int e = first + c;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
            out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
        }
    }
#endif
}

#ifdef STRATA_RTX30_CUDA
// -----------------------------------------------------------------------------
// CUDA sm_80+ Ampere INT8 Tensor-Core Prefill Kernels (STRATA_RTX30_Q4=1 fast)
// Runs mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (284 TOPS on RTX 3090 vs
// 35.5 TFLOPS for 2xFP16 hi+lo!), halving SMEM footprint and boosting occupancy.
// -----------------------------------------------------------------------------
constexpr int kTcI8Ld = 80;  // 64 int8 values + 16B bank-conflict padding (16B aligned)

__device__ __forceinline__ void mma16832_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// 8 weights (w0, w1) -> 8 exact signed int8 integers in uint2 (for unsigned codes C=3..6, maps q -> 2*q - (2^C - 1)).
template <int C>
__device__ __forceinline__ uint2 decode8_int_s8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t kC = ((1u << C) - 1u) * 0x01010101u;
        return make_uint2(swar_sub4(w0 << 1, kC), swar_sub4(w1 << 1, kC));
    }
}

template <int C>
constexpr size_t tc_i8_smem_bytes() {
    const size_t main_b = 2 * static_cast<size_t>(TcStage<C>::kBytes) +
                          static_cast<size_t>(kTcM) * kTcI8Ld +
                          static_cast<size_t>(kTcN) * kTcI8Ld +
                          ((C == 1 || C == 7) ? 2048 : 0) +
                          static_cast<size_t>(kTcN) * 4;
    const size_t ep_b = static_cast<size_t>(kTcN) * kTcCl * sizeof(float);
    return main_b > ep_b ? main_b : ep_b;
}

// Quantize float activations per 64-element group -> symmetric int8 + per-group float scale.
__global__ void __launch_bounds__(256)
k_q4s_quant_act_i8(const float* __restrict__ x, size_t n_groups,
                   int8_t* __restrict__ xq, float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    const uint16_t pk = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                        (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
    *reinterpret_cast<uint16_t*>(xq + gi * 64 + lane * 2) = pk;
    if (lane == 0) sc_out[gi] = sc;
}

template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_tc_i8(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start,
            const int32_t* __restrict__ tile_g,
            const int32_t* __restrict__ tile_j,
            const int32_t* __restrict__ ntiles,
            const int32_t* __restrict__ ent_dst,
            const int32_t* __restrict__ ent_tok,
            const int8_t* __restrict__ xq,
            const float* __restrict__ xs,
            float* __restrict__ out,
            int rows, int K,
            const uint32_t* __restrict__ e8p,
            const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out; (void) rows; (void) K;
    (void) e8p; (void) trit;
    __trap();
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int gidx = tile_g[ti];
    const int jt = tile_j[ti];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[gidx]));
    if (!blob) return;
    const int g0 = grp_start[gidx];
    const int g1 = grp_start[gidx + 1];
    const int first = g0 + jt * kTcN;
    const int nt = min(kTcN, g1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    constexpr int SB = TcStage<C>::kBytes;
    uint8_t* stg0 = smem;
    uint8_t* stg1 = smem + SB;
    int8_t* Ws = reinterpret_cast<int8_t*>(smem + 2 * SB);
    int8_t* Xs = Ws + kTcM * kTcI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xs + kTcN * kTcI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int half_col = (tid & 1) * 32;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int rA = warp * 16 + gq;
    const int rB = rA + 8;
    const bool okA = (row0 + rA < rows);
    const bool okB = (row0 + rB < rows);

    // 128 threads load 32 tokens x 64 bytes = 2048 bytes -> 1 uint4 (16B) per thread!
    const int xc16 = (tid & 3) * 16;
    const int xr = tid >> 2;  // 0..31
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
    float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
    float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

    uint4 rx = make_uint4(0, 0, 0, 0);
    float rs = 0.0f;

    auto fetch_x = [&](int gi) {
        if (xrow >= 0) {
            const size_t o = static_cast<size_t>(xrow) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc16;
            rx = *reinterpret_cast<const uint4*>(xq + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xs + xr * kTcI8Ld + xc16) = rx;
        if (tid < kTcN) Sx[tid] = rs;
    };

    tc_stage_issue<C>(stg0, wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) {
            uint8_t* nxt = ((sb & 1) == 0) ? stg1 : stg0;
            tc_stage_issue<C>(nxt, wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* cur = ((sb & 1) == 0) ? stg0 : stg1;
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, okA ? (row0 + rA) : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, okB ? (row0 + rB) : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkA))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkB))));

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);

            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kTcI8Ld + half_col);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = decode8_int_s8<C>(w0, w1);
            }
            __syncthreads();

            int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
            int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
            int32_t d20 = 0, d21 = 0, d22 = 0, d23 = 0;
            int32_t d30 = 0, d31 = 0, d32 = 0, d33 = 0;

#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3,
                        Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + (lane >> 4) * 16);
                {
                    uint32_t b0, b1, b2, b3;
                    const int off0 = (((lane >> 4) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + ((lane >> 3) & 1) * 16;
                    ldsm_x4(b0, b1, b2, b3, Xs + off0);
                    mma16832_s8(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                    mma16832_s8(d10, d11, d12, d13, a0, a1, a2, a3, b2, b3);
                }
                if (16 < nt) {
                    uint32_t b0, b1, b2, b3;
                    const int off1 = (16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + ((lane >> 3) & 1) * 16;
                    ldsm_x4(b0, b1, b2, b3, Xs + off1);
                    mma16832_s8(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
                    mma16832_s8(d30, d31, d32, d33, a0, a1, a2, a3, b2, b3);
                }
            }

            const float effA = okA ? (DhA * div255(blkA[2 + g]) * kHalfScale) : 0.0f;
            const float effB = okB ? (DhB * div255(blkB[2 + g]) * kHalfScale) : 0.0f;
            {
                const float s0 = Sx[0 + 2 * tq], s1 = Sx[0 + 2 * tq + 1];
                t00 = fmaf(effA * s0, i2f_fast(d00), t00);
                t01 = fmaf(effA * s1, i2f_fast(d01), t01);
                t02 = fmaf(effB * s0, i2f_fast(d02), t02);
                t03 = fmaf(effB * s1, i2f_fast(d03), t03);
            }
            {
                const float s0 = Sx[8 + 2 * tq], s1 = Sx[8 + 2 * tq + 1];
                t10 = fmaf(effA * s0, i2f_fast(d10), t10);
                t11 = fmaf(effA * s1, i2f_fast(d11), t11);
                t12 = fmaf(effB * s0, i2f_fast(d12), t12);
                t13 = fmaf(effB * s1, i2f_fast(d13), t13);
            }
            if (16 < nt) {
                const float s0 = Sx[16 + 2 * tq], s1 = Sx[16 + 2 * tq + 1];
                t20 = fmaf(effA * s0, i2f_fast(d20), t20);
                t21 = fmaf(effA * s1, i2f_fast(d21), t21);
                t22 = fmaf(effB * s0, i2f_fast(d22), t22);
                t23 = fmaf(effB * s1, i2f_fast(d23), t23);
                const float s2 = Sx[24 + 2 * tq], s3 = Sx[24 + 2 * tq + 1];
                t30 = fmaf(effA * s2, i2f_fast(d30), t30);
                t31 = fmaf(effA * s3, i2f_fast(d31), t31);
                t32 = fmaf(effB * s2, i2f_fast(d32), t32);
                t33 = fmaf(effB * s3, i2f_fast(d33), t33);
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    Cb[(0 + 2 * tq) * kTcCl + rA] = t00;
    Cb[(0 + 2 * tq + 1) * kTcCl + rA] = t01;
    Cb[(0 + 2 * tq) * kTcCl + rB] = t02;
    Cb[(0 + 2 * tq + 1) * kTcCl + rB] = t03;
    Cb[(8 + 2 * tq) * kTcCl + rA] = t10;
    Cb[(8 + 2 * tq + 1) * kTcCl + rA] = t11;
    Cb[(8 + 2 * tq) * kTcCl + rB] = t12;
    Cb[(8 + 2 * tq + 1) * kTcCl + rB] = t13;
    Cb[(16 + 2 * tq) * kTcCl + rA] = t20;
    Cb[(16 + 2 * tq + 1) * kTcCl + rA] = t21;
    Cb[(16 + 2 * tq) * kTcCl + rB] = t22;
    Cb[(16 + 2 * tq + 1) * kTcCl + rB] = t23;
    Cb[(24 + 2 * tq) * kTcCl + rA] = t30;
    Cb[(24 + 2 * tq + 1) * kTcCl + rA] = t31;
    Cb[(24 + 2 * tq) * kTcCl + rB] = t32;
    Cb[(24 + 2 * tq + 1) * kTcCl + rB] = t33;
    __syncthreads();

    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int c = i / kTcM;
        const int r = i - c * kTcM;
        if (c < nt && row0 + r < rows) {
            const int e = first + c;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
            out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
        }
    }
#endif
}

#endif  // STRATA_RTX30_CUDA
}  // namespace
#include "strata_hmma_grouped_experts.cuh"
namespace {
#else  // STRATA_USE_HIP || __HIPCC__: the gfx11 / gfx12 WMMA prompt tile
#include "q4s_expert_hip_wmma.inc"
#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

// -----------------------------------------------------------------------------
// Host-side per-device lookup tables and prefill workspace
// -----------------------------------------------------------------------------

struct Q4sDevTables {
    std::atomic<const uint32_t*> e8p{nullptr};
    std::atomic<const uint32_t*> trit{nullptr};
    std::atomic<int> cc{0};          // major * 10 + minor
    std::atomic<int> max_smem{0};    // opt-in max dynamic SMEM bytes
};

std::mutex g_init_mu;
Q4sDevTables g_dev[kMaxDevices];

bool q4s_force_exact_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_EXACT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void get_tables_for_current(int& dev_out, const uint32_t*& e8p_out, const uint32_t*& trit_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int slot = dev & (kMaxDevices - 1);
    const uint32_t* e = g_dev[slot].e8p.load(std::memory_order_acquire);
    const uint32_t* t = g_dev[slot].trit.load(std::memory_order_acquire);
    if (!e || !t) {
        q4s_init(dev);
        e = g_dev[slot].e8p.load(std::memory_order_acquire);
        t = g_dev[slot].trit.load(std::memory_order_acquire);
    }
    dev_out = dev;
    e8p_out = e;
    trit_out = t;
}

// Per-device prefill workspace (allocated lazily on first q4s_prefill_grouped call, never during graph capture).
struct Q4sPrefillWork {
    static constexpr int kRingSlots = 64;
    std::mutex mu;

    // Tile tables
    int32_t* tile_g = nullptr;
    int32_t* tile_j = nullptr;
    int32_t* code_ntiles = nullptr;  // 9 ints
    int32_t* ent_grp = nullptr;
    int tile_stride_cap = 0;
    int ent_grp_cap = 0;

    // Host-table upload ring (mapped pinned host -> device copy via kernel, zero copy-engine stall)
    uint32_t* d_rec = nullptr;
    size_t d_rec_words = 0;
    uint32_t* h_ring[kRingSlots] = {};
    uint32_t* m_ring[kRingSlots] = {};
    cudaEvent_t ev_ring[kRingSlots] = {};
    bool ev_live[kRingSlots] = {};
    size_t ring_words = 0;
    int ring_pos = 0;
    bool ring_mapped_ok = true;

    // (CUDA and HIP: the HIP WMMA tile uses the same split buffers)
    // Pre-split activation buffers for Tensor-Core GU (layer-wide) and DN (per-batch)
    __half* xh_gu = nullptr;
    __half* xl_gu = nullptr;
    float* xs_gu = nullptr;
    size_t gu_cap = 0;

    __half* xh_dn = nullptr;
    __half* xl_dn = nullptr;
    float* xs_dn = nullptr;
    size_t dn_cap = 0;

    // Cached cudaFuncSetAttribute max dynamic SMEM set per (code 1..8, dn 0..1)
    std::atomic<int> smem_set[9][2]{};
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    std::atomic<int> smem_hmma_set[9][2]{};
#endif
#if defined(STRATA_RTX30_CUDA) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // INT8 TC / Wave32 INT8 WMMA prefill activation buffers (4x smaller than xh+xl)
    int8_t* xq_gu = nullptr;
    float* xqs_gu = nullptr;
    size_t gu_i8_cap = 0;

    int8_t* xq_dn = nullptr;
    float* xqs_dn = nullptr;
    size_t dn_i8_cap = 0;

    std::atomic<int> smem_i8_set[9][2]{};
#endif

    bool ensure_tiles(int need_stride, int need_entries) {
        if (need_stride > tile_stride_cap) {
            cudaFree(tile_g);
            cudaFree(tile_j);
            tile_g = tile_j = nullptr;
            tile_stride_cap = 0;
            const int cap = std::max(need_stride, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&tile_g), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&tile_j), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != cudaSuccess) {
                cudaFree(tile_g); cudaFree(tile_j);
                tile_g = tile_j = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            tile_stride_cap = cap;
        }
        if (!code_ntiles) {
            if (cudaMalloc(reinterpret_cast<void**>(&code_ntiles), sizeof(int32_t) * 16) != cudaSuccess) {
                code_ntiles = nullptr;
                (void) cudaGetLastError();
                return false;
            }
        }
        if (need_entries > ent_grp_cap) {
            cudaFree(ent_grp);
            ent_grp = nullptr;
            ent_grp_cap = 0;
            const int cap = std::max(need_entries, 1024);
            if (cudaMalloc(reinterpret_cast<void**>(&ent_grp), sizeof(int32_t) * static_cast<size_t>(cap)) != cudaSuccess) {
                ent_grp = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            ent_grp_cap = cap;
        }
        return true;
    }

    bool ensure_rec(size_t need_words) {
        if (need_words > d_rec_words) {
            cudaFree(d_rec);
            d_rec = nullptr;
            d_rec_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            if (cudaMalloc(reinterpret_cast<void**>(&d_rec), cap * sizeof(uint32_t)) != cudaSuccess) {
                d_rec = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            d_rec_words = cap;
        }
        if (ring_mapped_ok && need_words > ring_words) {
            for (int i = 0; i < kRingSlots; ++i) {
                if (ev_ring[i] && ev_live[i]) cudaEventSynchronize(ev_ring[i]);
                ev_live[i] = false;
                if (h_ring[i]) cudaFreeHost(h_ring[i]);
                h_ring[i] = m_ring[i] = nullptr;
            }
            ring_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            bool ok = true;
            for (int i = 0; i < kRingSlots; ++i) {
                if (!ev_ring[i]) {
                    if (cudaEventCreateWithFlags(&ev_ring[i], cudaEventDisableTiming) != cudaSuccess) {
                        ok = false; break;
                    }
                }
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_ring[i]), cap * sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_ring[i]), h_ring[i], 0) != cudaSuccess) {
                    ok = false; break;
                }
            }
            if (!ok) {
                for (int i = 0; i < kRingSlots; ++i) {
                    if (h_ring[i]) cudaFreeHost(h_ring[i]);
                    h_ring[i] = m_ring[i] = nullptr;
                }
                (void) cudaGetLastError();
                ring_mapped_ok = false;
            } else {
                ring_words = cap;
            }
        }
        return true;
    }

    bool ensure_split_gu(size_t elems) {
        if (elems <= gu_cap && xh_gu && xl_gu && xs_gu) return true;
        cudaFree(xh_gu); cudaFree(xl_gu); cudaFree(xs_gu);
        xh_gu = xl_gu = nullptr; xs_gu = nullptr; gu_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xh_gu), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xl_gu), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xs_gu), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xh_gu); cudaFree(xl_gu); cudaFree(xs_gu);
            xh_gu = xl_gu = nullptr; xs_gu = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        gu_cap = elems;
        return true;
    }

    bool ensure_split_dn(size_t elems) {
        if (elems <= dn_cap && xh_dn && xl_dn && xs_dn) return true;
        cudaFree(xh_dn); cudaFree(xl_dn); cudaFree(xs_dn);
        xh_dn = xl_dn = nullptr; xs_dn = nullptr; dn_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xh_dn), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xl_dn), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xs_dn), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xh_dn); cudaFree(xl_dn); cudaFree(xs_dn);
            xh_dn = xl_dn = nullptr; xs_dn = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        dn_cap = elems;
        return true;
    }
#if defined(STRATA_RTX30_CUDA) || defined(STRATA_USE_HIP) || defined(__HIPCC__)

    bool ensure_i8_gu(size_t elems) {
        if (elems <= gu_i8_cap && xq_gu && xqs_gu) return true;
        cudaFree(xq_gu); cudaFree(xqs_gu);
        xq_gu = nullptr; xqs_gu = nullptr; gu_i8_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xq_gu), elems * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xqs_gu), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xq_gu); cudaFree(xqs_gu);
            xq_gu = nullptr; xqs_gu = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        gu_i8_cap = elems;
        return true;
    }

    bool ensure_i8_dn(size_t elems) {
        if (elems <= dn_i8_cap && xq_dn && xqs_dn) return true;
        cudaFree(xq_dn); cudaFree(xqs_dn);
        xq_dn = nullptr; xqs_dn = nullptr; dn_i8_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xq_dn), elems * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xqs_dn), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xq_dn); cudaFree(xqs_dn);
            xq_dn = nullptr; xqs_dn = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        dn_i8_cap = elems;
        return true;
    }
#endif
};

Q4sPrefillWork g_pf_work[kMaxDevices];

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#ifdef STRATA_RTX30_CUDA
inline bool q4s_prefill_i8_tc_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q4S_I8_TC");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    return cc >= 80;
}

inline bool q4s_dp4a_decode_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q4S_DP4A");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    if (cc < 61) return false;  // sm_60 (GP100) has no hardware __dp4a
    return env >= 0 ? (env != 0) : true;
}

template <int C, bool DN>
void launch_tc_i8_code(Q4sPrefillWork& w,
                       const unsigned long long* grp_ptr, const int32_t* grp_start,
                       int tile_stride, int max_tiles_tc,
                       const int32_t* ent_dst, const int32_t* ent_tok,
                       const int8_t* xq, const float* xs,
                       float* out, int rows, int K,
                       const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t smem = tc_i8_smem_bytes<C>();
    auto kern = k_q4s_tc_i8<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_i8_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_i8_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_i8_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    kern<<<grid, 128, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
}
#endif  // STRATA_RTX30_CUDA
inline bool q4s_hmma_4p8c_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HMMA_GROUPED");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    const int max_sm = g_dev[slot].max_smem.load(std::memory_order_acquire);
    if (max_sm < static_cast<int>(hmma_grouped::smem_bytes<7>())) return false;
    if (env > 0) return cc >= 70;
    return cc == 70 || cc == 75;
}

template <int C, bool DN>
void launch_hmma_4p8c_code(Q4sPrefillWork& w,
                           const unsigned long long* grp_ptr, const int32_t* grp_start,
                           int tile_stride, int max_tiles_hmma,
                           const int32_t* ent_dst, const int32_t* ent_tok,
                           const float* x_f32, float* out, int rows, int K,
                           const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t smem = hmma_grouped::smem_bytes<C>();
    auto kern = hmma_grouped::k_q4s_hmma_4p8c<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_hmma_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_hmma_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_hmma_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + hmma_grouped::kBN - 1) / hmma_grouped::kBN, max_tiles_hmma);
    kern<<<grid, hmma_grouped::kNT, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, x_f32, out, rows, K, e8p, trit);
}

template <int C, bool DN>
void launch_tc_code(Q4sPrefillWork& w, int cc,
                    const unsigned long long* grp_ptr, const int32_t* grp_start,
                    int tile_stride, int max_tiles_tc,
                    const int32_t* ent_dst, const int32_t* ent_tok,
                    const __half* xh, const __half* xl, const float* xs,
                    float* out, int rows, int K,
                    const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t volta_extra = (cc == 70) ? kVoltaCwBytes : 0;
    const size_t smem = tc_smem_bytes<C>(volta_extra);
    auto kern = k_q4s_tc<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    kern<<<grid, 128, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, xh, xl, xs, out, rows, K, e8p, trit);
}
#endif

}  // namespace

// -----------------------------------------------------------------------------
// Public API implementations
// -----------------------------------------------------------------------------

bool q4s_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int dev = (device >= 0) ? device : cur;
    const int slot = dev & (kMaxDevices - 1);
    if (g_dev[slot].e8p.load(std::memory_order_acquire) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_acquire) != nullptr) {
        return true;
    }

    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_dev[slot].e8p.load(std::memory_order_relaxed) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_relaxed) != nullptr) {
        return true;
    }

    if (dev != cur && cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    uint8_t e8p_host[2048];
    build_e8p_codebook(e8p_host);

    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>(((x % 3) - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>(((x % 3) - 1) & 0xFF);
    }

    uint32_t* d_e8p = nullptr;
    uint32_t* d_trit = nullptr;
    bool ok = (cudaMalloc(reinterpret_cast<void**>(&d_e8p), 2048) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_trit), 2048) == cudaSuccess) &&
              (cudaMemcpy(d_e8p, e8p_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess) &&
              (cudaMemcpy(d_trit, trit_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess);

    if (ok) {
        int maj = 0, mnr = 0, max_sm = 49152;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && optin > max_sm) {
            max_sm = optin;
        } else {
            (void) cudaGetLastError();
            int base_sm = 0;
            if (cudaDeviceGetAttribute(&base_sm, cudaDevAttrMaxSharedMemoryPerBlock, dev) == cudaSuccess && base_sm > max_sm) {
                max_sm = base_sm;
            }
        }
#endif
        g_dev[slot].cc.store(maj * 10 + mnr, std::memory_order_relaxed);
        g_dev[slot].max_smem.store(max_sm, std::memory_order_relaxed);
        g_dev[slot].e8p.store(d_e8p, std::memory_order_release);
        g_dev[slot].trit.store(d_trit, std::memory_order_release);
    } else {
        cudaFree(d_e8p);
        cudaFree(d_trit);
        (void) cudaGetLastError();
    }

    if (dev != cur) cudaSetDevice(cur);
    return ok;
}

bool q4s_prefill_tc_available(int device) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // HIP: the gfx11 / gfx12 WMMA tile (q4s_expert_hip_wmma.inc); STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile
    if (q4s_force_exact_env() || q4s_hw_env_off()) return false;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!q4s_init(dev)) return false;
    return q4s_hw_arch_ok(dev);
#else
    if (q4s_force_exact_env()) return false;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!q4s_init(dev)) return false;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    const int max_sm = g_dev[slot].max_smem.load(std::memory_order_acquire);
    // sm_70+ with at least 56 KiB dynamic SMEM (covers all codes 1..8 including S8_K = 52.8 KiB;
    // Volta sm_70 has 96 KiB, Turing sm_75 has 64 KiB, Ampere+ has >= 100 KiB).
    return cc >= 70 && max_sm >= static_cast<int>(tc_smem_bytes<8>(cc == 70 ? kVoltaCwBytes : 0));
#endif
}

size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept {
    const size_t gu = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    const size_t act = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    return gu + act;
}

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    const int n128 = M * (K / 128);
    k_q4s_fwht128<<<(n128 + 3) / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n128);
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);
    (void) dev;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int gy = static_cast<int>((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    const int cap_g = static_cast<int>(cap_groups);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_RTX30_CUDA)
    if (q4s_dp4a_decode_enabled(dev) && n_embd <= 2048 && n_ff <= 2048 &&
        (n_embd & 255) == 0 && (n_ff & 127) == 0) {
        const size_t dn_xs_off = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff)) + 255u) & ~size_t(255);
        // Stage 1: gu = W_gu . xr_f32 (zero-I2F dp4a, 2 rows/warp)
        {
            const dim3 grid((2 * n_ff + 7) / 8, gy);
            k_q4s_grouped_dp4a<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                xr_f32, 0, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
        // Stage 2: fused SwiGLU / S_xd -> FWHT-128 -> int8 + scale into act_scratch
        {
            const int nwarps = std::min(8, std::max(1, n_ff / 128));
            k_q4s_grouped_act_dp4a<<<gy, nwarps * 32, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, dn_xs_off, n_ff);
        }
        // Stage 3: out[ent_dst[e]] = W_dn . a_q8[e] (zero-I2F dp4a, 2 rows/warp)
        {
            const dim3 grid((n_embd + 7) / 8, gy);
            k_q4s_grouped_dp4a<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                act_scratch, dn_xs_off, out_f32, n_embd, n_ff, e8p, trit);
        }
        return;
    }
#endif

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // RDNA4 (gfx12) dedicated HIP-Graph-capturable TB=8 LDS sdot4 decode/verify path (strictly isolated from gfx11/gfx103x).
    if (!q4s_force_exact_env() && q4s_r97_sdot4_env_enabled() && q4s_hw_arch_mode(dev) == 3 &&
        n_embd <= 2048 && n_ff <= 2048 && (n_embd & 255) == 0 && (n_ff & 127) == 0) {
        const size_t dn_xs_off = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff)) + 255u) & ~size_t(255);
        {
            const dim3 grid((2 * n_ff + 7) / 8, gy);
            k_q4s_grouped_sdot4_r97<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                xr_f32, 0, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
        {
            const int nwarps = std::min(8, std::max(1, n_ff / 128));
            k_q4s_grouped_act_i8_r97<<<gy, nwarps * 32, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, dn_xs_off, n_ff);
        }
        {
            const dim3 grid((n_embd + 7) / 8, gy);
            k_q4s_grouped_sdot4_r97<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                act_scratch, dn_xs_off, out_f32, n_embd, n_ff, e8p, trit);
        }
        return;
    }
#endif

    // Stage 1: gu = W_gu . xr_f32
    {
        const dim3 grid((2 * n_ff + 3) / 4, gy);
        k_q4s_grouped_gemv<false><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    }

    // Stage 2: a = FWHT128( (silu(gate) * up) / S_xd )
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_grouped_act<<<gy, nwarps * 32, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, n_ff);
    }

    // Stage 3: out[ent_dst[e]] = W_dn . a[e]
    {
        const dim3 grid((n_embd + 3) / 4, gy);
        k_q4s_grouped_gemv<true><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    }
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, void* scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    const size_t gu_bytes = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    float* gu_scratch = static_cast<float*>(scratch);
    float* act_scratch = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + gu_bytes);
    q4s_expert_grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, cap_entries,
                       xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream, grid_groups);
}

void q4s_prefill_prep_x(const float* xr_f32, int n_tok, int n_embd, void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (n_tok <= 0 || n_embd <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (!q4s_prefill_tc_available(dev)) return;
    const int hw_mode = q4s_hw_arch_mode(dev);
    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    std::lock_guard<std::mutex> lk(w.mu);
    const size_t elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (((hw_mode == 1 || hw_mode == 3) && q4s_hw_i8_enabled()) || (hw_mode == 2 && q4s_rdna2_sdot4_enabled())) {
        if (!w.ensure_i8_gu(elems)) return;
        k_q4s_hw_quant_i8<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xq_gu, w.xqs_gu);
        return;
    }
    if (!w.ensure_split_gu(elems)) return;
    if (hw_mode == 2) {
        k_q4s_rdna2_act_f16<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xh_gu, w.xs_gu);
    } else {
        k_q4s_hw_split_act<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xh_gu, w.xl_gu, w.xs_gu);
    }
#else
    if (n_tok <= 0 || n_embd <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (!q4s_prefill_tc_available(dev)) return;
    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    std::lock_guard<std::mutex> lk(w.mu);
    const size_t elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
#ifdef STRATA_RTX30_CUDA
#else  // not STRATA_RTX30_CUDA: the base text
    if (!w.ensure_split_gu(elems)) return;
#endif  // STRATA_RTX30_CUDA
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
#ifdef STRATA_RTX30_CUDA
    if (q4s_prefill_i8_tc_enabled(dev)) {
        if (!w.ensure_i8_gu(elems)) return;
        k_q4s_quant_act_i8<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xq_gu, w.xqs_gu);
        return;
    }
    if (!w.ensure_split_gu(elems)) return;
#endif  // STRATA_RTX30_CUDA
    k_q4s_split_act<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        xr_f32, n_groups, w.xh_gu, w.xl_gu, w.xs_gu);
#endif
}

void q4s_prefill_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_dst, const int32_t* ent_tok,
                         int n_groups, int n_entries, int n_tok,
                         const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                         int n_embd, int n_ff, void* stream,
                         uint32_t gu_code_mask, uint32_t dn_code_mask,
                         bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    const int slot = dev & (kMaxDevices - 1);
    Q4sPrefillWork& w = g_pf_work[slot];
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    const int max_tiles_s = n_entries / kScalarTileN + n_groups + 1;
    std::lock_guard<std::mutex> lk(w.mu);
    if (!w.ensure_tiles(max_tiles_s, n_entries)) {
        // Ultra-low-VRAM emergency fallback: use decode grouped kernel (zero extra workspace)
        q4s_expert_grouped(grp_ptr, grp_start, nullptr, ent_dst, ent_tok,
                           n_groups, n_entries, xr_f32, gu_scratch, act_scratch, out_f32,
                           n_embd, n_ff, stream, n_groups);
        return;
    }

    const uint32_t kAllCodesMask = 0x1FEu;  // bits 1..8
    const uint32_t gm = (gu_code_mask & kAllCodesMask) ? (gu_code_mask & kAllCodesMask) : kAllCodesMask;
    const uint32_t dm = (dn_code_mask & kAllCodesMask) ? (dn_code_mask & kAllCodesMask) : kAllCodesMask;

    bool use_tc = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    bool use_hmma_4p8c = false;
#endif
#ifdef STRATA_RTX30_CUDA
    bool use_i8_tc = false;
#endif  // STRATA_RTX30_CUDA
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    if (!force_exact && !q4s_force_exact_env() && n_entries >= 64 && q4s_hmma_4p8c_enabled(dev) &&
        (n_embd % hmma_grouped::kKS == 0) && (n_ff % hmma_grouped::kKS == 0)) {
        use_tc = true;
        use_hmma_4p8c = true;
    } else if (!force_exact && !q4s_force_exact_env() && n_entries >= 32 && q4s_prefill_tc_available(dev)) {
        const size_t gu_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
#ifdef STRATA_RTX30_CUDA
        if (cc >= 80 && q4s_prefill_i8_tc_enabled(dev) && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            use_i8_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_quant_act_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
#else  // not STRATA_RTX30_CUDA: the base text
        if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
#endif  // STRATA_RTX30_CUDA
            use_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xh_gu, w.xl_gu, w.xs_gu);
            }
        }
    }
#else
    // HIP: gfx12 (RDNA4, mode 3) dedicated 128x64 INT8 WMMA; gfx11 (RDNA3/3.5, mode 1) 64x64/64x32 INT8 WMMA;
    //      gfx1030/1031/1032 (RDNA2, mode 2) INT8 sdot4 (or fdot2 if STRATA_Q4S_RDNA2_SDOT4=0).
    int hip_hw_mode = 0;
    bool hip_use_i8 = false;
    bool hip_use_r2_sdot4 = false;
    if (!force_exact && n_entries >= 32 && q4s_prefill_tc_available(dev)) {
        hip_hw_mode = q4s_hw_arch_mode(dev);
        const size_t gu_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
        if ((hip_hw_mode == 1 || hip_hw_mode == 3) && q4s_hw_i8_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_i8 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (hip_hw_mode == 2 && q4s_rdna2_sdot4_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_r2_sdot4 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
            use_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                if (hip_hw_mode == 2) {
                    k_q4s_rdna2_act_f16<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                        xr_f32, ng, w.xh_gu, w.xs_gu);
                } else {
                    k_q4s_hw_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                        xr_f32, ng, w.xh_gu, w.xl_gu, w.xs_gu);
                }
            }
        }
    }
#ifdef STRATA_RTX30_CUDA
    (void) use_i8_tc;
#endif  // STRATA_RTX30_CUDA
#endif

    // ---------------- Stage 1: Gate/Up ----------------
    if (!use_tc) {
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/0,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
        const dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
        k_q4s_scalar_tile<false><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    } else {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (use_hmma_4p8c) {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/3,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
            const int max_tiles_hmma = n_entries / hmma_grouped::kMCap + n_groups + 1;
            if (gm & (1u << 1)) launch_hmma_4p8c_code<1, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 2)) launch_hmma_4p8c_code<2, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 3)) launch_hmma_4p8c_code<3, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 4)) launch_hmma_4p8c_code<4, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 5)) launch_hmma_4p8c_code<5, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 6)) launch_hmma_4p8c_code<6, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 7)) launch_hmma_4p8c_code<7, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 8)) launch_hmma_4p8c_code<8, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
        } else {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/2,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
            const int max_tiles_tc = n_entries / kTcN + n_groups + 1;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                if (gm & (1u << 1)) launch_tc_i8_code<1, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 2)) launch_tc_i8_code<2, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 3)) launch_tc_i8_code<3, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 4)) launch_tc_i8_code<4, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 5)) launch_tc_i8_code<5, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 6)) launch_tc_i8_code<6, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 7)) launch_tc_i8_code<7, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 8)) launch_tc_i8_code<8, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            } else {
                if (gm & (1u << 1)) launch_tc_code<1, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 2)) launch_tc_code<2, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 3)) launch_tc_code<3, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 4)) launch_tc_code<4, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 5)) launch_tc_code<5, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 6)) launch_tc_code<6, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 7)) launch_tc_code<7, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 8)) launch_tc_code<8, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            if (gm & (1u << 1)) launch_tc_code<1, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 2)) launch_tc_code<2, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 3)) launch_tc_code<3, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 4)) launch_tc_code<4, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 5)) launch_tc_code<5, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 6)) launch_tc_code<6, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 7)) launch_tc_code<7, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 8)) launch_tc_code<8, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
#endif  // STRATA_RTX30_CUDA
        }
#else
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_r97_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_R97_GU(1) Q4S_HWI8_R97_GU(3) Q4S_HWI8_R97_GU(4) Q4S_HWI8_R97_GU(5) Q4S_HWI8_R97_GU(6) Q4S_HWI8_R97_GU(7) Q4S_HWI8_R97_GU(8)
#undef Q4S_HWI8_R97_GU
        } else if (hip_use_i8) {
#define Q4S_HWI8_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_GU(1) Q4S_HWI8_GU(3) Q4S_HWI8_GU(4) Q4S_HWI8_GU(5) Q4S_HWI8_GU(6) Q4S_HWI8_GU(7) Q4S_HWI8_GU(8)
#undef Q4S_HWI8_GU
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_sdot4_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2I8_GU(1) Q4S_R2I8_GU(3) Q4S_R2I8_GU(4) Q4S_R2I8_GU(5) Q4S_R2I8_GU(6) Q4S_R2I8_GU(7) Q4S_R2I8_GU(8)
#undef Q4S_R2I8_GU
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_fdot2_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2_GU(1) Q4S_R2_GU(3) Q4S_R2_GU(4) Q4S_R2_GU(5) Q4S_R2_GU(6) Q4S_R2_GU(7) Q4S_R2_GU(8)
#undef Q4S_R2_GU
        } else {
#define Q4S_HW_GU(CC) \
            if (gm & (1u << CC)) launch_hw_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HW_GU(1) Q4S_HW_GU(3) Q4S_HW_GU(4) Q4S_HW_GU(5) Q4S_HW_GU(6) Q4S_HW_GU(7) Q4S_HW_GU(8)
#undef Q4S_HW_GU
        }
        if (gm & (1u << 2)) {
            const dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
            k_q4s_scalar_tile<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
#endif
    }

    // ---------------- Stage 2: SwiGLU / S_xd + FWHT-128 (+ fused INT8 quant on HIP when code 2 absent) ----------------
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    const bool hip_fused_act_i8 = use_tc && (hip_use_i8 || hip_use_r2_sdot4) && ((dm & (1u << 2)) == 0);
    if (hip_fused_act_i8) {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_prefill_act_i8<<<n_entries, nwarps * 32, 0, s>>>(
            grp_ptr, w.ent_grp, n_entries, gu_scratch, w.xq_dn, w.xqs_dn, n_ff);
    } else
#endif
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_prefill_act<<<n_entries, nwarps * 32, 0, s>>>(
            grp_ptr, w.ent_grp, n_entries, gu_scratch, act_scratch, n_ff);
    }

    // ---------------- Stage 3: Down ----------------
    if (!use_tc) {
        const dim3 grid((n_embd + 3) / 4, max_tiles_s);
        k_q4s_scalar_tile<true><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    } else {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (use_hmma_4p8c) {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/3,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr);
            const int max_tiles_hmma = n_entries / hmma_grouped::kMCap + n_groups + 1;
            if (dm & (1u << 1)) launch_hmma_4p8c_code<1, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 2)) launch_hmma_4p8c_code<2, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 3)) launch_hmma_4p8c_code<3, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 4)) launch_hmma_4p8c_code<4, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 5)) launch_hmma_4p8c_code<5, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 6)) launch_hmma_4p8c_code<6, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 7)) launch_hmma_4p8c_code<7, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 8)) launch_hmma_4p8c_code<8, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
        } else {
            const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
            const size_t ng = dn_elems / 64;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                k_q4s_quant_act_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xq_dn, w.xqs_dn);
            } else {
                k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
#endif  // STRATA_RTX30_CUDA
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/2,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr);
            const int max_tiles_tc = n_entries / kTcN + n_groups + 1;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                if (dm & (1u << 1)) launch_tc_i8_code<1, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 2)) launch_tc_i8_code<2, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 3)) launch_tc_i8_code<3, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 4)) launch_tc_i8_code<4, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 5)) launch_tc_i8_code<5, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 6)) launch_tc_i8_code<6, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 7)) launch_tc_i8_code<7, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 8)) launch_tc_i8_code<8, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            } else {
                if (dm & (1u << 1)) launch_tc_code<1, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 2)) launch_tc_code<2, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 3)) launch_tc_code<3, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 4)) launch_tc_code<4, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 5)) launch_tc_code<5, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 6)) launch_tc_code<6, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 7)) launch_tc_code<7, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 8)) launch_tc_code<8, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            if (dm & (1u << 1)) launch_tc_code<1, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 2)) launch_tc_code<2, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 3)) launch_tc_code<3, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 4)) launch_tc_code<4, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 5)) launch_tc_code<5, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 6)) launch_tc_code<6, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 7)) launch_tc_code<7, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 8)) launch_tc_code<8, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
#endif  // STRATA_RTX30_CUDA
        }
#else
        if (!hip_fused_act_i8) {
            const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
            const size_t ng = dn_elems / 64;
            if (hip_use_i8 || hip_use_r2_sdot4) {
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xq_dn, w.xqs_dn);
            } else if (hip_hw_mode == 2) {
                k_q4s_rdna2_act_f16<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xs_dn);
            } else {
                k_q4s_hw_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
            }
        }
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_r97_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_R97_DN(1) Q4S_HWI8_R97_DN(3) Q4S_HWI8_R97_DN(4) Q4S_HWI8_R97_DN(5) Q4S_HWI8_R97_DN(6) Q4S_HWI8_R97_DN(7) Q4S_HWI8_R97_DN(8)
#undef Q4S_HWI8_R97_DN
        } else if (hip_use_i8) {
#define Q4S_HWI8_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_DN(1) Q4S_HWI8_DN(3) Q4S_HWI8_DN(4) Q4S_HWI8_DN(5) Q4S_HWI8_DN(6) Q4S_HWI8_DN(7) Q4S_HWI8_DN(8)
#undef Q4S_HWI8_DN
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_sdot4_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2I8_DN(1) Q4S_R2I8_DN(3) Q4S_R2I8_DN(4) Q4S_R2I8_DN(5) Q4S_R2I8_DN(6) Q4S_R2I8_DN(7) Q4S_R2I8_DN(8)
#undef Q4S_R2I8_DN
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_fdot2_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2_DN(1) Q4S_R2_DN(3) Q4S_R2_DN(4) Q4S_R2_DN(5) Q4S_R2_DN(6) Q4S_R2_DN(7) Q4S_R2_DN(8)
#undef Q4S_R2_DN
        } else {
#define Q4S_HW_DN(CC) \
            if (dm & (1u << CC)) launch_hw_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HW_DN(1) Q4S_HW_DN(3) Q4S_HW_DN(4) Q4S_HW_DN(5) Q4S_HW_DN(6) Q4S_HW_DN(7) Q4S_HW_DN(8)
#undef Q4S_HW_DN
        }
        if (dm & (1u << 2)) {
            const dim3 grid((n_embd + 3) / 4, max_tiles_s);
            k_q4s_scalar_tile<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
        }
#endif
    }
}

void q4s_prefill_grouped_host(const uint64_t* host_grp_ptr, const int32_t* host_grp_start,
                              const int32_t* ent_dst, const int32_t* ent_tok,
                              int n_groups, int n_entries, int n_tok,
                              const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                              int n_embd, int n_ff, void* stream,
                              uint32_t gu_code_mask, uint32_t dn_code_mask,
                              bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // Pack [grp_ptr (n_groups * u64) | grp_start ((n_groups + 1) * i32)] into u32 words.
    const size_t ptr_words = static_cast<size_t>(n_groups) * 2;
    const size_t start_words = static_cast<size_t>(n_groups) + 1;
    const size_t total_words = ptr_words + start_words;

    unsigned long long* d_ptr = nullptr;
    int32_t* d_start = nullptr;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        if (!w.ensure_rec(total_words)) return;
        d_ptr = reinterpret_cast<unsigned long long*>(w.d_rec);
        d_start = reinterpret_cast<int32_t*>(w.d_rec + ptr_words);
        if (w.ring_mapped_ok) {
            const int ri = w.ring_pos;
            w.ring_pos = (w.ring_pos + 1) & (Q4sPrefillWork::kRingSlots - 1);
            if (w.ev_live[ri]) {
                cudaEventSynchronize(w.ev_ring[ri]);
                w.ev_live[ri] = false;
            }
            std::memcpy(w.h_ring[ri], host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t));
            std::memcpy(w.h_ring[ri] + ptr_words, host_grp_start, start_words * sizeof(int32_t));
            k_q4s_copy_u32<<<1, 128, 0, s>>>(w.d_rec, w.m_ring[ri], static_cast<int>(total_words));
            cudaEventRecord(w.ev_ring[ri], s);
            w.ev_live[ri] = true;
        } else {
            cudaMemcpyAsync(d_ptr, host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_start, host_grp_start, start_words * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        }
    }

    q4s_prefill_grouped(d_ptr, d_start, ent_dst, ent_tok, n_groups, n_entries, n_tok,
                        xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream,
                        gu_code_mask, dn_code_mask, prep_x, force_exact);
}

}  // namespace strata::kernels
