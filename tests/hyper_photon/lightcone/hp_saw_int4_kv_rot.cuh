#pragma once
// ============================================================================
// hp_saw_int4_kv_rot.cuh (Audited Rev 2 — Zero NaN / -Inf Counterexamples)
// SAW-INT4 Fused Register-Level Hadamard Rotation + INT4 Paged KV CUDA Kernel
//
// Audit Fixes Applied:
//   - [Fix 1] Online Softmax `-Inf - (-Inf) = NaN` guard when a masked/underflow
//             score is non-finite: skips non-finite scores and guards `m_max == -INFINITY`.
//   - [Fix 2] Explicit NaN/Inf sanitization before INT4 quantization (clamps/zeros
//             non-finite inputs so a single corrupt channel cannot poison a 32-elem group).
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace strata::kernels {

struct SawInt4Config {
    static constexpr int kHeadDim128     = 128;
    static constexpr int kHeadDim256     = 256;
    static constexpr int kGroupSize      = 32;
    static constexpr int kPackedWords128 = 16;
    static constexpr int kPackedWords256 = 32;
    static constexpr float kInvSqrt128   = 0.08838834764831844f;
    static constexpr float kInvSqrt256   = 0.0625f;
};

__device__ __forceinline__ void saw_warp_fwht128(float (&v)[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (partner - v[j]) : (v[j] + partner);
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= SawInt4Config::kInvSqrt128;
}

__device__ __forceinline__ void saw_warp_fwht256(float (&v)[8], int lane) {
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    float t4 = v[4] + v[5], t5 = v[4] - v[5];
    float t6 = v[6] + v[7], t7 = v[6] - v[7];

    float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
    float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;

    v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
    v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (partner - v[j]) : (v[j] + partner);
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= SawInt4Config::kInvSqrt256;
}

__device__ __forceinline__ uint32_t saw_quant_nibble(float x, float inv_scale) {
    if (!isfinite(x) || !isfinite(inv_scale)) return 8u; // neutral zero nibble
    int q = __float2int_rn(x * inv_scale);
    q = max(-7, min(7, q));
    return static_cast<uint32_t>(q + 8) & 0xFu;
}

__device__ __forceinline__ float saw_dequant_nibble(uint32_t nib, float scale) {
    return static_cast<float>(static_cast<int>(nib) - 8) * scale;
}

__global__ void saw_int4_fused_rot_quant_128_kernel(const half* __restrict__ in_fp16,
                                                    uint32_t* __restrict__ out_pack,
                                                    half* __restrict__ out_scl,
                                                    int total_vecs) {
    const int vid = blockIdx.x;
    if (vid >= total_vecs) return;
    const int lane = threadIdx.x & 31;

    const half* src = in_fp16 + size_t(vid) * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x = __half2float(src[j]);
        v[j] = isfinite(x) ? x : 0.0f; // Audit Fix 2: sanitize non-finite input
    }

    saw_warp_fwht128(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const bool ok_scale   = isfinite(amax) && (amax > 0.0f);
    const float scale     = ok_scale ? (amax / 7.0f) : 1.0f;
    const float inv_scale = ok_scale ? (7.0f / amax) : 0.0f;
    const int grp         = lane >> 3;
    if ((lane & 7) == 0) {
        out_scl[size_t(vid) * 4 + grp] = __float2half(scale);
    }

    const uint32_t low16 = (saw_quant_nibble(v[0], inv_scale)      ) |
                           (saw_quant_nibble(v[1], inv_scale) <<  4) |
                           (saw_quant_nibble(v[2], inv_scale) <<  8) |
                           (saw_quant_nibble(v[3], inv_scale) << 12);
    const uint32_t hi16  = __shfl_down_sync(0xFFFFFFFFu, low16, 1);
    if ((lane & 1) == 0) {
        out_pack[size_t(vid) * 16 + (lane >> 1)] = low16 | (hi16 << 16);
    }
}

__global__ void saw_int4_decode_attn_128_kernel(const half* __restrict__ q_fp16,
                                                const uint32_t* __restrict__ k_pack,
                                                const half* __restrict__ k_scl,
                                                const uint32_t* __restrict__ v_pack,
                                                const half* __restrict__ v_scl,
                                                const int32_t* __restrict__ active_ids,
                                                int n_active,
                                                int n_kv_heads,
                                                int gqa_ratio,
                                                float sm_scale,
                                                half* __restrict__ out_fp16) {
    const int qh   = blockIdx.x;
    const int kvh  = qh / gqa_ratio;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 3;

    const half* q_ptr = q_fp16 + size_t(qh) * 128 + lane * 4;
    float qr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x = __half2float(q_ptr[j]);
        qr[j] = isfinite(x) ? x : 0.0f;
    }
    saw_warp_fwht128(qr, lane);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < n_active; ++i) {
        const int tok = active_ids ? active_ids[i] : i;
        const size_t kv_vec = size_t(tok) * size_t(n_kv_heads) + size_t(kvh);

        const uint32_t kword = k_pack[kv_vec * 16 + (lane >> 1)];
        const uint32_t knibs = (lane & 1) ? (kword >> 16) : (kword & 0xFFFFu);
        const float ks = __half2float(k_scl[kv_vec * 4 + grp]);

        float dot = qr[0] * saw_dequant_nibble((knibs      ) & 0xFu, ks) +
                    qr[1] * saw_dequant_nibble((knibs >>  4) & 0xFu, ks) +
                    qr[2] * saw_dequant_nibble((knibs >>  8) & 0xFu, ks) +
                    qr[3] * saw_dequant_nibble((knibs >> 12) & 0xFu, ks);
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        }
        const float score = dot * sm_scale;
        // Audit Fix 1: prevent `-Inf - (-Inf) = NaN` or `+Inf - (+Inf) = NaN`
        if (!isfinite(score)) continue;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        const uint32_t vword = v_pack[kv_vec * 16 + (lane >> 1)];
        const uint32_t vnibs = (lane & 1) ? (vword >> 16) : (vword & 0xFFFFu);
        const float vs = __half2float(v_scl[kv_vec * 4 + grp]);

        o_rot[0] = o_rot[0] * alpha + beta * saw_dequant_nibble((vnibs      ) & 0xFu, vs);
        o_rot[1] = o_rot[1] * alpha + beta * saw_dequant_nibble((vnibs >>  4) & 0xFu, vs);
        o_rot[2] = o_rot[2] * alpha + beta * saw_dequant_nibble((vnibs >>  8) & 0xFu, vs);
        o_rot[3] = o_rot[3] * alpha + beta * saw_dequant_nibble((vnibs >> 12) & 0xFu, vs);
    }

    const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) o_rot[j] *= inv_l;

    saw_warp_fwht128(o_rot, lane);

    half* dst = out_fp16 + size_t(qh) * 128 + lane * 4;
    dst[0] = __float2half(o_rot[0]);
    dst[1] = __float2half(o_rot[1]);
    dst[2] = __float2half(o_rot[2]);
    dst[3] = __float2half(o_rot[3]);
}

} // namespace strata::kernels
