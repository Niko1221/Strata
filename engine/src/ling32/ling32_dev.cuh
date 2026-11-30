// src/ling32/ling32_dev.cuh - device helpers shared by the Ling-3.2-Air kernel files: the FWHT-128 warp butterfly, the Q8_1 block store,
// and the S_K superblock row dot (4 / 5 / 6 / 8-bit codecs, Q8 or float activations).
#pragma once
#include "ling32_kernels.hpp"
#include <cuda_fp16.h>
#include <cstdint>

namespace strata::ling32::gpu {
namespace dev {

constexpr float kNorm128 = 0.08838834764831845f;

// ------------------------------------------------------------------------------------------------ FWHT-128 + Q8_1
// One warp = one 128-element block, 4 consecutive elements per lane.  Stages step 1, 2 inside the lane, 4..64 across lanes
// (xor 1..16); element i of the pair at distance `step` gets (lower + upper) / (lower - upper) exactly as the CPU loop does.
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kNorm128;
}

// ------------------------------------------------------------------------------------------------ S_K GEMV
template <int CODE>
struct Sk {
    static constexpr int kBytes = CODE == 4 ? 134 : CODE == 5 ? 166 : CODE == 6 ? 198 : 262;
    static constexpr float kHalf = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : CODE == 6 ? 31.5f : 0.0f;
};

// 8 consecutive weights idx0..idx0+7 (idx0 % 8 == 0) of a superblock payload as two words of 4 q bytes (q unsigned for S4/5/6, int8 for S8)
template <int CODE>
__device__ __forceinline__ void load_w8(const uint8_t* pl, int idx0, uint32_t w[2]) {
    if (CODE == 8) {
        uint32_t a = pl[idx0] | (pl[idx0 + 1] << 8) | (pl[idx0 + 2] << 16) | (static_cast<uint32_t>(pl[idx0 + 3]) << 24);
        uint32_t b = pl[idx0 + 4] | (pl[idx0 + 5] << 8) | (pl[idx0 + 6] << 16) | (static_cast<uint32_t>(pl[idx0 + 7]) << 24);
        w[0] = a;
        w[1] = b;
        return;
    }
    const int nb = idx0 >> 1;
    const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
    uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
    uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
    if (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if (CODE == 6) {
        const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
        a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
        b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
    }
    w[0] = a;
    w[1] = b;
}

// A warp computes NT token dot products of one weight row.  Lane = (group g of 64 weights, 8 weights): a superblock per step.
template <int CODE, int NT, bool Q8>
__device__ __forceinline__ void row_dot(const uint8_t* rowp, int nsb, const void* act, int K, int N, int t0, int lane, float acc[NT]) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    const Q8Blk* aq = static_cast<const Q8Blk*>(act);
    const float* af = static_cast<const float*>(act);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * Sk<CODE>::kBytes;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
        uint32_t w[2];
        load_w8<CODE>(blk + 6, idx0, w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            if (Q8) {
                const Q8Blk& xb = aq[static_cast<size_t>(t0 + t) * (K >> 6) + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g), x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                int isum = __dp4a(static_cast<int>(w[0]), x0, 0);
                isum = __dp4a(static_cast<int>(w[1]), x1, isum);
                if (CODE == 8) acc[t] += eff * xb.d * static_cast<float>(isum);
                else acc[t] += eff * (xb.d * static_cast<float>(isum) - Sk<CODE>::kHalf * xb.s * 0.125f);
            } else {
                const float4* xp = reinterpret_cast<const float4*>(af + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb2 = xp[1];
                float s = 0.0f;
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb2.x, xb2.y, xb2.z, xb2.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t word = w[j >> 2];
                    const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                    const float q = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf;
                    s += q * xs[j];
                }
                acc[t] += eff * s;
            }
        }
    }
}


// Q8_1 of one 128-wide block held 4 values per lane (lane l: elements 4l..4l+3): writes the two 64-blocks dst[0], dst[1].
// d = amax / 127, q = rint(v * (1 / d)): the CPU quantize_q8_1_g64, step for step.
__device__ __forceinline__ void q8_store_warp(const float v[4], int lane, Q8Blk* dst2) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));  // 16 lanes = one 64-block
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q[4], qsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
        qsum += q[i];
    }
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    Q8Blk& dst = dst2[lane >> 4];
    const uint32_t packed = (static_cast<uint32_t>(q[0]) & 0xFFu) | ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) | ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(dst.qs + (lane & 15) * 4) = packed;
    if ((lane & 15) == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(qsum);
    }
}

}  // namespace dev
}  // namespace strata::ling32::gpu
