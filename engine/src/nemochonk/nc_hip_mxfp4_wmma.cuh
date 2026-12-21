// engine/src/nemochonk/nc_hip_mxfp4_wmma.cuh - AMD gfx11 (RDNA3) Wave32 BF16 WMMA grouped prefill for MXFP4 experts.
//
// Local optimization for the HIP build of the native NemoChonk engine: replaces the scalar per-token grouped kernels
// (k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped, 8 token pairs per expert group) with BF16 x BF16 -> FP32 WMMA
// 16x16x16 tiles.  MXFP4 E2M1 values times a power-of-two E8M0 scale have at most 2 significant bits and are exact
// in BF16, and the activations are already BF16, so this path keeps the same operand precision as the scalar FP32
// FMA path (only the summation order changes; FP32 accumulate).
//
// gfx11 (gfx1100..1103, gfx1150/1151) Wave32 WMMA fragment layout (same as Strata-hip_unsloth_wmma.hpp):
//   * lane l (0..31): lane_lo = l & 15, lane_hi = l >> 4; lanes 16..31 duplicate lanes 0..15.
//   * A fragment: lane_lo = M row, 16 consecutive K elements.
//   * B fragment: lane_lo = N row, 16 consecutive K elements.
//   * C/D accumulator: lane holds column lane_lo; elements i=0..7 are rows 2*i + lane_hi.
#pragma once

// Included inside namespace strata::nemochonk (by nc_kernels.cu), after the BF16 / MXFP4 device helpers.
#if defined(STRATA_USE_HIP)

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                         defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define NC_HIP_MXFP4_WMMA_DEVICE 1
#else
#define NC_HIP_MXFP4_WMMA_DEVICE 0
#endif

#if NC_HIP_MXFP4_WMMA_DEVICE

using nc_hip_f32x8  = float  __attribute__((ext_vector_type(8)));
using nc_hip_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ uint16_t nc_hip_bf16_bits_rn(float x) {
    const uint32_t i = __float_as_uint(x);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16) | 64u);
    return static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}

__device__ __forceinline__ nc_hip_bf16x16 nc_hip_bf16x16_zero() {
    const uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    return __builtin_bit_cast(nc_hip_bf16x16, w);
}

__device__ __forceinline__ nc_hip_bf16x16 nc_hip_bf16x16_load16(const __nv_bfloat16* p) {
    uint4 a, b;
    __builtin_memcpy(&a, p, sizeof(a));
    __builtin_memcpy(&b, p + 8, sizeof(b));
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(nc_hip_bf16x16, w);
}

// 16 MXFP4 weights (8 packed bytes, k order) -> BF16 fragment.  d_e2m1_2x_reg returns 2*|E2M1| with sign and
// sc_half = 0.5*scale (E8M0 power of two), so the product is exactly E2M1*scale and exact in BF16.  For a normal
// E8M0 exponent (3..253) every nonzero product is normal FP32 and BF16-exact, so the low 16 FP32 bits are zero and
// the BF16 bits are just the top half of the float; extreme scales fall back to the generic exact RNE conversion.
__device__ __forceinline__ nc_hip_bf16x16 nc_hip_mxfp4_bfrag16_words(uint32_t p0, uint32_t p1, float sc_half, int e8m0) {
    const uint32_t p[2] = {p0, p1};
    const bool fast = (e8m0 >= 3 && e8m0 <= 253);
    uint32_t out[8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t word = p[h];
            const float w0 = d_e2m1_2x_reg(word >> (8 * j)) * sc_half;
            const float w1 = d_e2m1_2x_reg(word >> (8 * j + 4)) * sc_half;
            const uint16_t b0 = fast ? static_cast<uint16_t>(__float_as_uint(w0) >> 16) : nc_hip_bf16_bits_rn(w0);
            const uint16_t b1 = fast ? static_cast<uint16_t>(__float_as_uint(w1) >> 16) : nc_hip_bf16_bits_rn(w1);
            out[h * 4 + j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
    }
    return __builtin_bit_cast(nc_hip_bf16x16, out);
}

__device__ __forceinline__ nc_hip_bf16x16 nc_hip_mxfp4_bfrag16(const uint8_t* p8, float sc_half, int e8m0) {
    uint32_t p[2];
    __builtin_memcpy(&p[0], p8, 4);
    __builtin_memcpy(&p[1], p8 + 4, 4);
    return nc_hip_mxfp4_bfrag16_words(p[0], p[1], sc_half, e8m0);
}

__device__ __forceinline__ nc_hip_f32x8 nc_hip_wmma_bf16(nc_hip_bf16x16 a, nc_hip_bf16x16 b, nc_hip_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

#endif  // NC_HIP_MXFP4_WMMA_DEVICE

// W1 (gate/up + clamped ReLU^2): inter_out[tok, row] = relu2(sum_k latent[tok, k] * w1[row, k]).
// 8 waves per workgroup, 128 output rows.  Each workgroup handles up to four 16-token M tiles (<= 64 tokens, one
// whole group) and decodes each weight fragment once for all tiles.  Grid: (inter_dim/128, groups, 1).
__global__ void __launch_bounds__(256) k_hip_mxfp4_w1_tc_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if NC_HIP_MXFP4_WMMA_DEVICE
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int wrow = static_cast<int>(blockIdx.x) * 128 + wave * 16 + lane_lo;
    const bool wrow_ok = wrow < inter_dim;
    const int row_safe = wrow_ok ? wrow : 0;
    const int n_blocks = latent_dim >> 5;
    const int inter_stride = inter_dim + 32;  // 64-byte pad: power-of-two row stride makes 16 rows alias one L1 set
    const uint8_t* wrow_p = grp.w1_packed + static_cast<int64_t>(row_safe) * (latent_dim >> 1);
    const uint8_t* wrow_s = grp.w1_scale + static_cast<int64_t>(row_safe) * n_blocks;

    for (int t0 = static_cast<int>(blockIdx.z) * 64; t0 < cnt; t0 += static_cast<int>(gridDim.z) * 64) {
        int tc[4];
        bool has[4];
        const __nv_bfloat16* arow[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int tt = t0 + ti * 16;
            const int rem = cnt - tt;
            tc[ti] = (rem > 0) ? ((rem < 16) ? rem : 16) : 0;
            has[ti] = (ti == 0) || (tt < cnt);
            const int32_t tok = (has[ti] && lane_lo < tc[ti]) ? group_tok_ids[grp.tok_offset + tt + lane_lo] : -1;
            arow[ti] = (wrow_ok && tok >= 0) ? (latent_in + static_cast<int64_t>(tok) * latent_dim) : nullptr;
            if (ti == 0) has[0] = true;
        }

        nc_hip_f32x8 acc[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ti] = {0, 0, 0, 0, 0, 0, 0, 0};
        int blk = 0;
        // Two 32-K scale blocks per iteration: one 32-byte (full sector) packed-weight load per row (like W2).
        for (; blk + 1 < n_blocks; blk += 2) {
            uint4 q0 = {0, 0, 0, 0}, q1 = {0, 0, 0, 0};
            uint8_t e8a = 0, e8b = 0;
            if (wrow_ok) {
                q0 = *reinterpret_cast<const uint4*>(wrow_p + blk * 16);
                q1 = *reinterpret_cast<const uint4*>(wrow_p + blk * 16 + 16);
                e8a = wrow_s[blk];
                e8b = wrow_s[blk + 1];
            }
            const float sca = 0.5f * d_e8m0_to_f32(e8a);
            const float scb = 0.5f * d_e8m0_to_f32(e8b);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t qa0 = half ? q0.z : q0.x;
                const uint32_t qa1 = half ? q0.w : q0.y;
                const uint32_t qb0 = half ? q1.z : q1.x;
                const uint32_t qb1 = half ? q1.w : q1.y;
                const nc_hip_bf16x16 ba = wrow_ok ? nc_hip_mxfp4_bfrag16_words(qa0, qa1, sca, e8a) : nc_hip_bf16x16_zero();
                const nc_hip_bf16x16 bb = wrow_ok ? nc_hip_mxfp4_bfrag16_words(qb0, qb1, scb, e8b) : nc_hip_bf16x16_zero();
                const int ka = blk * 32 + half * 16;
                const int kb = ka + 32;
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (has[ti]) {
                        const nc_hip_bf16x16 aa = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + ka) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(aa, ba, acc[ti]);
                        const nc_hip_bf16x16 ab = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + kb) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(ab, bb, acc[ti]);
                    }
                }
            }
        }
        if (blk < n_blocks) {
            const uint8_t e8 = wrow_ok ? wrow_s[blk] : 0;
            const float sc_half = 0.5f * d_e8m0_to_f32(e8);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const nc_hip_bf16x16 b = wrow_ok
                    ? nc_hip_mxfp4_bfrag16(wrow_p + blk * 16 + half * 8, sc_half, e8)
                    : nc_hip_bf16x16_zero();
                const int koff = blk * 32 + half * 16;
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (has[ti]) {
                        const nc_hip_bf16x16 a = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + koff) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(a, b, acc[ti]);
                    }
                }
            }
        }
        if (wrow_ok) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                if (!has[ti]) continue;
                const int tt = t0 + ti * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = 2 * i + lane_hi;
                    if (m < tc[ti]) {
                        const float v = d_clamped_relu2(acc[ti][i], clamp_scale, inv_clamp);
                        inter_out[static_cast<int64_t>(grp.tok_offset + tt + m) * inter_stride + wrow] =
                            nc_f32_to_bf16_dev(v);
                    }
                }
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
    __builtin_trap();
#endif
}

// W2 (down projection + weighted accumulate): latent_accum[tok, row] += weight[tok] * sum_k inter[tok, k] * w2[row, k].
// Same 128-row, four 16-token tile layout as W1 (weight decode shared across up to 64 tokens).
__global__ void __launch_bounds__(256) k_hip_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    const int32_t* __restrict__ group_pair_ids,
    float* __restrict__ pair_out) {
#if NC_HIP_MXFP4_WMMA_DEVICE
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int wrow = static_cast<int>(blockIdx.x) * 128 + wave * 16 + lane_lo;
    const bool wrow_ok = wrow < latent_dim;
    const int row_safe = wrow_ok ? wrow : 0;
    const int n_blocks = inter_dim >> 5;
    const int inter_stride = inter_dim + 32;
    const uint8_t* wrow_p = grp.w2_packed + static_cast<int64_t>(row_safe) * (inter_dim >> 1);
    const uint8_t* wrow_s = grp.w2_scale + static_cast<int64_t>(row_safe) * n_blocks;

    for (int t0 = static_cast<int>(blockIdx.z) * 64; t0 < cnt; t0 += static_cast<int>(gridDim.z) * 64) {
        int tc[4];
        bool has[4];
        const __nv_bfloat16* arow[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int tt = t0 + ti * 16;
            const int rem = cnt - tt;
            tc[ti] = (rem > 0) ? ((rem < 16) ? rem : 16) : 0;
            has[ti] = (ti == 0) || (tt < cnt);
            const bool row_ok = has[ti] && lane_lo < tc[ti];
            const int32_t row = grp.tok_offset + tt + lane_lo;
            arow[ti] = (wrow_ok && row_ok) ? (inter_in + static_cast<int64_t>(row) * inter_stride) : nullptr;
            if (ti == 0) has[0] = true;
        }

        nc_hip_f32x8 acc[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ti] = {0, 0, 0, 0, 0, 0, 0, 0};
        int blk = 0;
        // Two 32-K scale blocks per iteration: one 32-byte (full sector) packed-weight load per row, instead of two
        // 16-byte halves that rely on L1 reuse across aliasing 2048-byte-strided rows.
        for (; blk + 1 < n_blocks; blk += 2) {
            uint4 q0 = {0, 0, 0, 0}, q1 = {0, 0, 0, 0};
            uint16_t e2 = 0;
            if (wrow_ok) {
                q0 = *reinterpret_cast<const uint4*>(wrow_p + blk * 16);
                q1 = *reinterpret_cast<const uint4*>(wrow_p + blk * 16 + 16);
                __builtin_memcpy(&e2, wrow_s + blk, 2);
            }
            const uint8_t e8a = static_cast<uint8_t>(e2 & 0xFFu);
            const uint8_t e8b = static_cast<uint8_t>(e2 >> 8);
            const float sca = 0.5f * d_e8m0_to_f32(e8a);
            const float scb = 0.5f * d_e8m0_to_f32(e8b);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t qa0 = half ? q0.z : q0.x;
                const uint32_t qa1 = half ? q0.w : q0.y;
                const uint32_t qb0 = half ? q1.z : q1.x;
                const uint32_t qb1 = half ? q1.w : q1.y;
                const nc_hip_bf16x16 ba = wrow_ok ? nc_hip_mxfp4_bfrag16_words(qa0, qa1, sca, e8a) : nc_hip_bf16x16_zero();
                const nc_hip_bf16x16 bb = wrow_ok ? nc_hip_mxfp4_bfrag16_words(qb0, qb1, scb, e8b) : nc_hip_bf16x16_zero();
                const int ka = blk * 32 + half * 16;
                const int kb = ka + 32;
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (has[ti]) {
                        const nc_hip_bf16x16 aa = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + ka) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(aa, ba, acc[ti]);
                        const nc_hip_bf16x16 ab = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + kb) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(ab, bb, acc[ti]);
                    }
                }
            }
        }
        if (blk < n_blocks) {
            const uint8_t e8 = wrow_ok ? wrow_s[blk] : 0;
            const float sc_half = 0.5f * d_e8m0_to_f32(e8);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const nc_hip_bf16x16 b = wrow_ok
                    ? nc_hip_mxfp4_bfrag16(wrow_p + blk * 16 + half * 8, sc_half, e8)
                    : nc_hip_bf16x16_zero();
                const int koff = blk * 32 + half * 16;
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (has[ti]) {
                        const nc_hip_bf16x16 a = arow[ti] ? nc_hip_bf16x16_load16(arow[ti] + koff) : nc_hip_bf16x16_zero();
                        acc[ti] = nc_hip_wmma_bf16(a, b, acc[ti]);
                    }
                }
            }
        }
        if (wrow_ok) {
            if (pair_out != nullptr) {
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (!has[ti]) continue;
                    const int tt = t0 + ti * 16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = 2 * i + lane_hi;
                        if (m < tc[ti]) {
                            const int32_t p = group_pair_ids[grp.tok_offset + tt + m];
                            pair_out[static_cast<int64_t>(p) * latent_dim + wrow] =
                                group_weights[grp.tok_offset + tt + m] * acc[ti][i];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (!has[ti]) continue;
                    const int tt = t0 + ti * 16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = 2 * i + lane_hi;
                        if (m < tc[ti]) {
                            const int32_t tok_m = group_tok_ids[grp.tok_offset + tt + m];
                            const float wt = group_weights[grp.tok_offset + tt + m];
                            atomicAdd(&latent_accum[static_cast<int64_t>(tok_m) * latent_dim + wrow], wt * acc[ti][i]);
                        }
                    }
                }
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
    (void)group_pair_ids; (void)pair_out;
    __builtin_trap();
#endif
}


// Final reduction of the atomic-free W2 path: latent_accum[t, :] = sum_{k=0}^{K-1} pair_out[(t*K + k), :].
__global__ void __launch_bounds__(256) k_hip_moe_pair_reduce(
    const float* __restrict__ pair_out, float* __restrict__ latent_accum,
    int T, int L4, int K) {
#if NC_HIP_MXFP4_WMMA_DEVICE
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * L4;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / L4);
    const int r4 = static_cast<int>(idx - static_cast<int64_t>(t) * L4);
    const float4* po = reinterpret_cast<const float4*>(pair_out);
    float4 s = {0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t base = static_cast<int64_t>(t) * K * L4 + r4;
    for (int k = 0; k < K; ++k) {
        const float4 v = po[base + static_cast<int64_t>(k) * L4];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    reinterpret_cast<float4*>(latent_accum)[static_cast<int64_t>(t) * L4 + r4] = s;
#else
    (void)pair_out; (void)latent_accum; (void)T; (void)L4; (void)K;
    __builtin_trap();
#endif
}

#endif  // STRATA_USE_HIP
