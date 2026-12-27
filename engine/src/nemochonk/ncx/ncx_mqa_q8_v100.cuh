// V100-friendly Q8_0 MQA prefill attention (sparse, whole-row, one CTA per token).
// Compared with k_mqa_attn_mqa16<Q8_0> this kernel:
//   * dequantizes each K/V Q8 row ONCE into shared FP32 (bank-conflict-free transposed
//     [row][chunk8][lane] layout) instead of re-unpacking it in all 16 head warps;
//   * computes QK for a tile of 8 keys before the online-softmax update, rescaling the
//     running accumulator once per tile instead of once per key (9 expf/tile vs 16).
// Output math is the same FP32 online softmax with the same 1/16 Q scale.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace ncx {
namespace q8v100 {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
}

__device__ __forceinline__ uint32_t f32x2_to_bf162(float a, float b) {
    uint16_t ra, rb;
    __nv_bfloat16 ba = f32_to_bf16(a), bb = f32_to_bf16(b);
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// Sparse_ Q8_0 KV, head_dim=256, n_heads=16, n_splits=1. One 512-thread CTA per token.
__global__ void __launch_bounds__(512, 2) k_mqa_attn_mqa16_q8_v100(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    const int n_hg = n_heads >> 4;  // 1 for Nano-95B (16h), 2 for 32-head variants
    const int t = blockIdx.x / n_hg;
    const int hg = blockIdx.x % n_hg;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // local Q head (0..15)
    const int lane = tid & 31;      // 8 dims per lane
    const int h = hg * 16 + wid;
    const int th = t * n_heads + h;

    constexpr int ROW_BYTES = 272;  // 8 * (2-byte half scale + 32 int8)
    const int32_t* sp_row = sparse_idx + (int64_t)t * topk;

    // Raw coalesced Q8 staging (LDG.128) then dequantized [key][chunk8][lane] FP32
    // (lane-contiguous -> conflict-free reads in the compute warps).
    __shared__ __align__(16) uint4 s_rk[8][18];
    __shared__ __align__(16) uint4 s_rv[8][18];
    __shared__ float s_k[8][8 * 32];
    __shared__ float s_v[8][8 * 32];

    const float scale = 1.0f / 16.0f;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * scale;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    // Loader mapping: 512 threads = 2 (K/V) x 8 keys x 32 lanes, one 8-dim chunk each.
    const int is_v = tid >> 8;
    const int ld_tk = (tid >> 5) & 7;
    const int ld_lane = tid & 31;
    const int blk = ld_lane >> 2;
    const int sub = (ld_lane & 3) << 3;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = 0; base < topk; base += 8) {
        const int cnt = min(8, topk - base);
        int kv_pos = -1;
        if (ld_tk < cnt) kv_pos = __ldg(sp_row + base + ld_tk);
        if (kv_pos >= 0 && ld_lane < 17) {
            const uint8_t* row = (is_v ? v_bytes : k_bytes) + (int64_t)kv_pos * ROW_BYTES;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row) + ld_lane);
            if (is_v) s_rv[ld_tk][ld_lane] = v;
            else s_rk[ld_tk][ld_lane] = v;
        }
        __syncthreads();
        if (kv_pos >= 0) {
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(is_v ? &s_rv[ld_tk][0] : &s_rk[ld_tk][0]);
            const uint8_t* bp = raw + blk * 34;
            const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + sub);
            float* dst = is_v ? &s_v[ld_tk][0] : &s_k[ld_tk][0];
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i * 32 + ld_lane] = d * static_cast<float>(qs[i]);
        }
        __syncthreads();

        float qk[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            qk[tk] = -3.402823466e+38f;
            if (tk < cnt) {
                const int pos = __ldg(sp_row + base + tk);
                if (pos >= 0) {
                    const float* kr = &s_k[tk][0];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], kr[i * 32 + lane], dot);
                    qk[tk] = warp_sum(dot);
                }
            }
        }
        float tmax = -3.402823466e+38f;
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) tmax = fmaxf(tmax, qk[tk]);
        const float new_max = fmaxf(m_max, tmax);
        const float alpha = (m_max <= -3.0e38f) ? 0.0f : __expf(m_max - new_max);
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
        a4 *= alpha; a5 *= alpha; a6 *= alpha; a7 *= alpha;
        l_sum *= alpha;
        m_max = new_max;

        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            if (tk >= cnt || qk[tk] <= -3.0e38f) continue;
            const float p = __expf(qk[tk] - new_max);
            l_sum += p;
            const float* vr = &s_v[tk][0];
            a0 = fmaf(p, vr[0 * 32 + lane], a0);
            a1 = fmaf(p, vr[1 * 32 + lane], a1);
            a2 = fmaf(p, vr[2 * 32 + lane], a2);
            a3 = fmaf(p, vr[3 * 32 + lane], a3);
            a4 = fmaf(p, vr[4 * 32 + lane], a4);
            a5 = fmaf(p, vr[5 * 32 + lane], a5);
            a6 = fmaf(p, vr[6 * 32 + lane], a6);
            a7 = fmaf(p, vr[7 * 32 + lane], a7);
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint4 ob;
    ob.x = f32x2_to_bf162(a0 * inv_l, a1 * inv_l);
    ob.y = f32x2_to_bf162(a2 * inv_l, a3 * inv_l);
    ob.z = f32x2_to_bf162(a4 * inv_l, a5 * inv_l);
    ob.w = f32x2_to_bf162(a6 * inv_l, a7 * inv_l);
    reinterpret_cast<uint4*>(out + (int64_t)th * 256)[lane] = ob;
}


}  // namespace q8v100
}  // namespace ncx
