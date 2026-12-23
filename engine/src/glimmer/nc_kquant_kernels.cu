// engine/src/glimmer/nc_kquant_kernels.cu - Clean-room roofline CUDA DP4A K-quant/I-quant/NVFP4/Q2_0
// direct Q8_1 GEMV, fused heterogeneous SwiGLU FFN, tiled prefill dequant (BF16/FP16/FP8), and MoE kernels
// across sm_70..sm_121 with 0 register spills.
#include "nc_kernels.cuh"
#include "nc_iq_tables.hpp"
#include "glimmer_pdl.cuh"
#include "glimmer_tc16.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace strata::nemochonk {

namespace detail {

using Q81Block = strata::glimmer::tc16::Q81Block;
namespace pdl = strata::glimmer::pdl;

__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float kq_bf16_u16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int kq_warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float kq_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0, 18B Q2_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Fast exact int32 -> float conversion for |v| < 2^22 (single IADD + FADD on sm_120).
__device__ __forceinline__ float q81_i32_to_f32(int v) {
    return __uint_as_float(static_cast<uint32_t>(v + 0x4B400000)) - 12582912.0f;
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// Half the E8M0 scale of a GGUF MXFP4 block (2^(e-128)), for the doubled int8 code points.
__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    return e < 2 ? (e ? 0x1p-127f : 0.0f) : __uint_as_float((uint32_t)(e - 1) << 23);
}

// Exact UE4M3 FP8 scale * 0.5f for NVFP4 (paired with doubled E2M1 int8 codes).
__device__ __forceinline__ float nvfp4_ue4m3_half_dev(uint8_t x) {
    return strata::glimmer::tc16::nvfp4_ue4m3_half(x);
}

// Branchless unpack helpers (shared with tc16).
__device__ __forceinline__ uint32_t kq_unpack_q2_0_4(uint8_t b) {
    return strata::glimmer::tc16::unpack_q2_0_4(b);
}

__device__ __forceinline__ uint32_t kq_unpack_e2m1x2_4(uint32_t raw, bool hi) {
    return strata::glimmer::tc16::unpack_e2m1x2_4(raw, hi);
}

__device__ __forceinline__ uint32_t kq_unpack_iq4nl_4(uint32_t raw, bool hi) {
    return strata::glimmer::tc16::unpack_iq4nl_4(raw, hi);
}

__device__ __forceinline__ uint8_t kq_ksigns_iq2xs(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

__device__ __forceinline__ int iq_pack4_signed(uint32_t g, uint32_t signs4) {
    return static_cast<int>(strata::glimmer::tc16::apply_sign_nib4(g, signs4));
}

// ============================================================================
// 1. Activation Quantizers (Legacy act_img + Direct Q8_1 Block)
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

__device__ __forceinline__ float q81_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float q81_div_full(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ void kq_q81_epilogue_warp(float xi, int lane, Q81Block* y_blk) {
    float amax = fabsf(xi);
    float sum = xi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xFFFFFFFFu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(xi * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    y_blk->qs[lane] = q;
    if (lane == 0) {
        y_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// Single-launch F32 -> Q8_1 (36 B/block: half2(d, sum) + int8[32]) quantizer for arbitrary T.
__global__ void __launch_bounds__(256, 4)
k_glimmer_quantize_q8_1(const float* x, Q81Block* y, int64_t n_total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if ((i & ~31LL) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    const float xi = (i < n_total) ? pdl::ld_act(x + i) : 0.0f;
    kq_q81_epilogue_warp(xi, static_cast<int>(i & 31), y + (i >> 5));
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

template <bool Stream>
__device__ __forceinline__ uint4 kq_ld_w_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    if constexpr (Stream) {
        uint4 z;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
            : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
            : "l"(src));
        return z;
    }
#endif
    return __ldg(src);
}

// ============================================================================
// 2. Legacy act_img Warp Row-Dot Primitives (with Q2_0 & NVFP4 fixed/added!)
// ============================================================================

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qv[r] = kq_ld_w_u4<!Smem>(reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = GLIMMER_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = GLIMMER_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = GLIMMER_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g;
    const int hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qh[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 16 * hf));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 48 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), qa.x, 0);
                        i0 = GLIMMER_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), qa.y, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), qa.z, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), qa.w, i0);
                        int i1 = GLIMMER_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), qb.x, 0);
                        i1 = GLIMMER_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), qb.y, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), qb.z, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sc[r][k] = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 * k + sub);
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * q81_i32_to_f32(sc[r][0]) * da.x, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * q81_i32_to_f32(sc[r][1]) * da.y, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * q81_i32_to_f32(sc[r][2]) * da.z, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * q81_i32_to_f32(sc[r][3]) * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110 * sb;
                const uint32_t hmw = ld_u32_a2(p + 4 * up);
                const uint32_t qsw = ld_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                    const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(sc[r][0] * GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf(q81_i32_to_f32(sc[r][1] * GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf(q81_i32_to_f32(sc[r][2] * GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf(q81_i32_to_f32(sc[r][3] * GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hf = l >> 1;    // 0: elems 0..31, 1: elems 32..63
    const int sub = l & 1;    // 0: +0..15, 1: +16..31
    const int q_off = (hf << 5) + (sub << 4);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 6) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)(2 * b + hf) * 4u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dw[r] = ld_f16_f32(wr[r] + base);
            const uint32_t raw = ld_u32_a2(wr[r] + base + 2u + (size_t)(hf * 8 + sub * 4));
            w0[r] = kq_unpack_q2_0_4(static_cast<uint8_t>(raw & 0xFFu));
            w1[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 8) & 0xFFu));
            w2[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 16) & 0xFFu));
            w3[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 24) & 0xFFu));
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xj + a_off));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                    isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                    isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                    isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_nvfp4(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int s = lane & 3;   // 16-elem sub-block 0..3
    const int hf = s >> 1;    // 32-elem Q8_1 half 0..1
    const int q_off = s << 4;
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 36u;
        const size_t a_off = (size_t)(b << 6) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)(2 * b + hf) * 4u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dw[r] = nvfp4_ue4m3_half_dev(__ldg(wr[r] + base + s));
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(s * 8);
            const uint32_t q0 = ld_u32_a2(qp + 0);
            const uint32_t q1 = ld_u32_a2(qp + 4);
            w0[r] = kq_unpack_e2m1x2_4(q0, false);
            w1[r] = kq_unpack_e2m1x2_4(q1, false);
            w2[r] = kq_unpack_e2m1x2_4(q0, true);
            w3[r] = kq_unpack_e2m1x2_4(q1, true);
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xj + a_off));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                    isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                    isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                    isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 66u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t aux0 = ld_u32_a2(wr[r] + base + 2u + (size_t)ib32 * 8u);
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 6u + (size_t)ib32 * 8u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 74u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t q16 = ld_u16(wr[r] + base + 2u + (size_t)(ib32 * 4 + l) * 2u);
            const uint8_t scb = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
            db[r] = d * (0.5f + (float)sc4) * 0.25f;
            const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 98u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
            const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 66u + (size_t)ib32 * 4u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed(g0, signs & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n    = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf   = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 84u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R], sc4[R], m4[R];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]    = ld_f16_f32(wr[r] + base + 80u);
            dmin[r] = ld_f16_f32(wr[r] + base + 82u);
            const uint8_t scb = __ldg(wr[r] + base + (size_t)(2 * ib32 + hf));
            sc4[r] = (int)(scb & 0xFu);
            m4[r]  = (int)(scb >> 4);
            const uint8_t* qp = wr[r] + base + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
            const uint32_t ql = ld_u32_a2(qp + 0);
            const uint32_t qh = ld_u32_a2(qp + 4);
            w_lo[r] = static_cast<int>((ql >> shift) & 0x03030303u);
            w_hi[r] = static_cast<int>((qh >> shift) & 0x03030303u);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    const float term = d[r] * q81_i32_to_f32(sc4[r] * isum) - dmin[r] * q81_i32_to_f32(m4[r] * sa);
                    acc[r][j] = fmaf(da, term, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 82u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t q0 = __ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l));
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = iq::c_iq2s_grid[gidx];
            const uint8_t sbyte = __ldg(wr[r] + base + 34u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 74u + (size_t)ib32);
            db[r] = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            w_lo[r] = iq_pack4_signed((uint32_t)grid, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 110u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t i0 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
            const uint32_t i1 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = iq::c_iq3s_grid[i0];
            const uint32_t g1 = iq::c_iq3s_grid[i1];
            const uint8_t sbyte = __ldg(wr[r] + base + 74u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 106u + (size_t)(ib32 >> 1));
            const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
            db[r] = d * (1.0f + 2.0f * (float)sc4);
            w_lo[r] = iq_pack4_signed(g0, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = ((l >> 1) << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 0), hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 4), hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_mxfp4(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = ((l >> 1) << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 17u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = e8m0_half_dev(__ldg(wr[r] + base));
            const uint8_t* qp = wr[r] + base + 1u + (size_t)(sub8 * 8);
            const uint32_t r0 = (uint32_t)__ldg(qp + 0) | ((uint32_t)__ldg(qp + 1) << 8) |
                                ((uint32_t)__ldg(qp + 2) << 16) | ((uint32_t)__ldg(qp + 3) << 24);
            const uint32_t r1 = (uint32_t)__ldg(qp + 4) | ((uint32_t)__ldg(qp + 5) << 8) |
                                ((uint32_t)__ldg(qp + 6) << 16) | ((uint32_t)__ldg(qp + 7) << 24);
            w_lo[r] = static_cast<int>(kq_unpack_e2m1x2_4(r0, hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_e2m1x2_4(r1, hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + ((l >> 1) << 4) + (sub8 << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 136u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t sh = ld_u16(wr[r] + base + 2u);
            const uint8_t sl_b = __ldg(wr[r] + base + 4u + (size_t)(ib >> 1));
            const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            dl[r] = d * (float)(ls - 32);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(ib * 16 + sub8 * 8);
            w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 0), hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 4), hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dl[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 50u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t qhv = ld_u16(wr[r] + base + 34u + (size_t)(ib32 * 2));
            dl[r]    = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
            delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum) + delta[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 56u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t sc0 = ld_u16(wr[r] + base + 48u);
            const uint16_t sc1 = ld_u16(wr[r] + base + 50u);
            const uint16_t sc2 = ld_u16(wr[r] + base + 52u);
            const uint16_t sc3 = ld_u16(wr[r] + base + 54u);
            const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                  ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = __half2float(__ushort_as_half(scale_u16));
            const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
            const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
            dl[r] = d * (float)(2 * sc3b + 1);
            const uint8_t qhb = __ldg(wr[r] + base + 32u + (size_t)(2 * ib + hf));
            const uint8_t qsb = __ldg(wr[r] + base + (size_t)(4 * ib + l));
            const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
            delta[r] = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum) + delta[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            const uint32_t raw0 = ld_u32_a2(qp + 0);
            const uint32_t raw1 = ld_u32_a2(qp + 4);
            const uint32_t u0 = (hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu;
            const uint32_t u1 = (hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu;
            // Signed (u - 8) across 4 bytes: bit 3 == 0 -> sign extend 0xF0
            w_lo[r] = static_cast<int>((u0 & 0x07070707u) | (((~u0) & 0x08080808u) * 0x1Fu));
            w_hi[r] = static_cast<int>((u1 & 0x07070707u) | (((~u1) & 0x08080808u) * 0x1Fu));
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 20u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
            const uint32_t raw0 = ld_u32_a2(qp + 0);
            const uint32_t raw1 = ld_u32_a2(qp + 4);
            w_lo[r] = static_cast<int>((hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu);
            w_hi[r] = static_cast<int>((hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * q81_i32_to_f32(isum) + mn[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 22u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= ((q0 - 16) & 0xFF) << (8 * k);
                wh |= ((q1 - 16) & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 24u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 4u);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= q0 << (8 * k);
                wh |= q1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * q81_i32_to_f32(isum) + mn[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)           warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K)      warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K)      warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K)      warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_K)      warp_dot_q2k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XXS)   warp_dot_iq2xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XS)    warp_dot_iq2xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_S)     warp_dot_iq2s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_XXS)   warp_dot_iq3xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_S)     warp_dot_iq3s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_NL)    warp_dot_iq4nl<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::MXFP4_BLK) warp_dot_mxfp4<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_XS)    warp_dot_iq4xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_S)     warp_dot_iq1s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_M)     warp_dot_iq1m<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_0)      warp_dot_q4_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_1)      warp_dot_q4_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_0)      warp_dot_q5_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_1)      warp_dot_q5_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_0)      warp_dot_q2_0<NC, R, Smem>(wr, K >> 6, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::NVFP4)     warp_dot_nvfp4<NC, R, Smem>(wr, K >> 6, xb, cs, K, nc, lane, acc);
    else                                             warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)           return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K)      return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K)      return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K)      return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::Q2_K)      return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::IQ2_XXS)   return (size_t)(K >> 8) * 66u;
    else if constexpr (QT == NcQuantType::IQ2_XS)    return (size_t)(K >> 8) * 74u;
    else if constexpr (QT == NcQuantType::IQ2_S)     return (size_t)(K >> 8) * 82u;
    else if constexpr (QT == NcQuantType::IQ3_XXS)   return (size_t)(K >> 8) * 98u;
    else if constexpr (QT == NcQuantType::IQ3_S)     return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::IQ4_NL)    return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::MXFP4_BLK) return (size_t)(K >> 5) * 17u;
    else if constexpr (QT == NcQuantType::IQ4_XS)    return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::IQ1_S)     return (size_t)(K >> 8) * 50u;
    else if constexpr (QT == NcQuantType::IQ1_M)     return (size_t)(K >> 8) * 56u;
    else if constexpr (QT == NcQuantType::Q4_0)      return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::Q4_1)      return (size_t)(K >> 5) * 20u;
    else if constexpr (QT == NcQuantType::Q5_0)      return (size_t)(K >> 5) * 22u;
    else if constexpr (QT == NcQuantType::Q5_1)      return (size_t)(K >> 5) * 24u;
    else if constexpr (QT == NcQuantType::Q2_0)      return (size_t)(K >> 6) * 18u;
    else if constexpr (QT == NcQuantType::NVFP4)     return (size_t)(K >> 6) * 36u;
    else                                             return (size_t)(K >> 5) * 34u;
}

// ============================================================================
// 2B. Roofline Direct Q8_1 Warp Row-Dot Primitives (ALL 22 Quant Types!)
//     - Split 32-bit SMEM codebook staging for IQ1/IQ2/IQ3 (0 global LUT misses)
//     - 4-superblock/warp (sbl = lane >> 3, ib32 = lane & 7) zero-redundancy IQ & Q2_K/IQ4_XS
//     - 16-block/warp Q2_0 & Q8_0, aligned 32-bit ld.global.cs streaming weight loads
//     - Balanced K-split bijection (NW_K=8 for N<=512), WPB=8 for N>=8192
//     - Specialized per-QT mixed SwiGLU (zero megakernel!) + fused SwiGLU->Q8_1 epilogue
//     - Full Programmatic Dependent Launch (PDL, sm_90+) & 0 spills across sm_70..sm_121!
// ============================================================================

template <NcQuantType QT>
struct IqSmemLayout {
    uint32_t dummy[1];
};

// Only tiny (<= 2 KiB) IQ codebooks are SMEM-staged; larger codebooks (IQ1_M/IQ1_S 16 KiB,
// IQ2_S 8 KiB, IQ2_XS 4 KiB) use zero-SMEM L1/L2-cached __ldg for full-grid 6-8 CTAs/SM occupancy!
template <> struct IqSmemLayout<NcQuantType::IQ2_XXS> {
    alignas(16) uint32_t lo[256];
    alignas(16) uint32_t hi[256];
};
template <> struct IqSmemLayout<NcQuantType::IQ3_XXS> {
    alignas(16) uint32_t g[256];
};
template <> struct IqSmemLayout<NcQuantType::IQ3_S> {
    alignas(16) uint32_t g[512];
};

template <size_t N_U64>
__device__ __forceinline__ void iq_stage_u64_split(
    uint32_t (&lo)[N_U64], uint32_t (&hi)[N_U64],
    const uint64_t* src, int tid, int nthreads) {
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((N_U64 & 1u) == 0u)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        constexpr int n4 = static_cast<int>(N_U64 >> 1);
        for (int i = tid; i < n4; i += nthreads) {
            const uint4 v = __ldg(src4 + i);
            const int j = i << 1;
            lo[j + 0] = v.x;
            hi[j + 0] = v.y;
            lo[j + 1] = v.z;
            hi[j + 1] = v.w;
        }
    } else {
        const uint2* src2 = reinterpret_cast<const uint2*>(src);
        for (int i = tid; i < static_cast<int>(N_U64); i += nthreads) {
            const uint2 v = __ldg(src2 + i);
            lo[i] = v.x;
            hi[i] = v.y;
        }
    }
}

template <NcQuantType QT>
__device__ __forceinline__ void iq_stage_smem(IqSmemLayout<QT>& sm, int tid, int nthreads) {
    if constexpr (QT == NcQuantType::IQ2_XXS) {
        iq_stage_u64_split<256>(sm.lo, sm.hi, iq::c_iq2xxs_grid, tid, nthreads);
        __syncthreads();
    } else if constexpr (QT == NcQuantType::IQ3_XXS) {
        for (int i = tid; i < 256; i += nthreads) {
            sm.g[i] = __ldg(&iq::c_iq3xxs_grid[i]);
        }
        __syncthreads();
    } else if constexpr (QT == NcQuantType::IQ3_S) {
        for (int i = tid; i < 512; i += nthreads) {
            sm.g[i] = __ldg(&iq::c_iq3s_grid[i]);
        }
        __syncthreads();
    } else {
        (void)sm; (void)tid; (void)nthreads;
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144u * sb;
                const uint4 hdr = pdl::ld_cs_u4(p);
                qv[r] = pdl::ld_cs_u4(p + 16 + 32 * g + 16 * hf);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const int blk = 8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb0 = xq + (size_t)j * nb32 + blk;
                    const Q81Block* xb1 = xb0 + 1;
                    const half2 ds0 = pdl::ld_act(&xb0->ds);
                    const half2 ds1 = pdl::ld_act(&xb1->ds);
                    const int* qa = reinterpret_cast<const int*>(xb0->qs) + 4 * hf;
                    const int* qb = reinterpret_cast<const int*>(xb1->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int b0 = pdl::ld_act(qb + 0), b1 = pdl::ld_act(qb + 1), b2 = pdl::ld_act(qb + 2), b3 = pdl::ld_act(qb + 3);
                    const float d0 = __low2float(ds0), s0 = __high2float(ds0);
                    const float d1 = __low2float(ds1), s1 = __high2float(ds1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), a0, 0);
                        i0 = GLIMMER_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), a1, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), a2, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), a3, i0);
                        int i1 = GLIMMER_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), b0, 0);
                        i1 = GLIMMER_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), b1, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), b2, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), b3, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * d0, a);
                        a = fmaf(-mm0[r], s0, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * d1, a);
                        a = fmaf(-mm1[r], s1, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g, hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176u * sb;
                const uint4 hdr = pdl::ld_cs_u4(p);
                qh[r] = pdl::ld_cs_u4(p + 16 + 16 * hf);
                qv[r] = pdl::ld_cs_u4(p + 48 + 32 * g + 16 * hf);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const int blk = 8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb0 = xq + (size_t)j * nb32 + blk;
                    const Q81Block* xb1 = xb0 + 1;
                    const half2 ds0 = pdl::ld_act(&xb0->ds);
                    const half2 ds1 = pdl::ld_act(&xb1->ds);
                    const int* qa = reinterpret_cast<const int*>(xb0->qs) + 4 * hf;
                    const int* qb = reinterpret_cast<const int*>(xb1->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int b0 = pdl::ld_act(qb + 0), b1 = pdl::ld_act(qb + 1), b2 = pdl::ld_act(qb + 2), b3 = pdl::ld_act(qb + 3);
                    const float d0 = __low2float(ds0), s0 = __high2float(ds0);
                    const float d1 = __low2float(ds1), s1 = __high2float(ds1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), a0, 0);
                        i0 = GLIMMER_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), a1, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), a2, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), a3, i0);
                        int i1 = GLIMMER_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), b0, 0);
                        i1 = GLIMMER_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), b1, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), b2, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), b3, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * d0, a);
                        a = fmaf(-mm0[r], s0, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * d1, a);
                        a = fmaf(-mm1[r], s1, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int h = lane >> 4, u = lane & 15, n = u >> 3, up = u & 7, sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 2) {
        const int sb = sb0 + k_start * 2 + h;
        if (sb < nsb) {
            int qv[R][4];
            float ds[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210u * sb;
                const uint32_t qla = pdl::ld_cs_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = pdl::ld_cs_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = pdl::ld_cs_u32_a2(p + 128 + 32 * n + 4 * up);
                const float d = pdl::ld_cs_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ds[r][k] = d * static_cast<float>(static_cast<int8_t>(pdl::ld_cs_u8(p + 192 + 8 * n + 2 * k + sub)));
                }
            }
            const int blk = 8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float d0 = __low2float(pdl::ld_act(&xb[0].ds));
                    const float d1 = __low2float(pdl::ld_act(&xb[1].ds));
                    const float d2 = __low2float(pdl::ld_act(&xb[2].ds));
                    const float d3 = __low2float(pdl::ld_act(&xb[3].ds));
                    const int aq0 = pdl::ld_act(reinterpret_cast<const int*>(xb[0].qs) + up);
                    const int aq1 = pdl::ld_act(reinterpret_cast<const int*>(xb[1].qs) + up);
                    const int aq2 = pdl::ld_act(reinterpret_cast<const int*>(xb[2].qs) + up);
                    const int aq3 = pdl::ld_act(reinterpret_cast<const int*>(xb[3].qs) + up);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][0], aq0, 0)), ds[r][0] * d0, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][1], aq1, 0)), ds[r][1] * d1, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][2], aq2, 0)), ds[r][2] * d2, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][3], aq3, 0)), ds[r][3] * d3, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int h = lane >> 4, u = lane & 15, n = u >> 3, up = u & 7, sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 2) {
        const int sb = sb0 + k_start * 2 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110u * sb;
                const uint32_t hmw = pdl::ld_cs_u32_a2(p + 4 * up);
                const uint32_t qsw = pdl::ld_cs_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = pdl::ld_cs_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = pdl::ld_cs_u8(p + 96 + (t & 7));
                    const uint8_t sb_hi = pdl::ld_cs_u8(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const int blk = 8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float d0 = __low2float(pdl::ld_act(&xb[0].ds));
                    const float d1 = __low2float(pdl::ld_act(&xb[1].ds));
                    const float d2 = __low2float(pdl::ld_act(&xb[2].ds));
                    const float d3 = __low2float(pdl::ld_act(&xb[3].ds));
                    const int aq0 = pdl::ld_act(reinterpret_cast<const int*>(xb[0].qs) + up);
                    const int aq1 = pdl::ld_act(reinterpret_cast<const int*>(xb[1].qs) + up);
                    const int aq2 = pdl::ld_act(reinterpret_cast<const int*>(xb[2].qs) + up);
                    const int aq3 = pdl::ld_act(reinterpret_cast<const int*>(xb[3].qs) + up);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(sc[r][0] * GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * d0, a);
                        a = fmaf(q81_i32_to_f32(sc[r][1] * GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * d1, a);
                        a = fmaf(q81_i32_to_f32(sc[r][2] * GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * d2, a);
                        a = fmaf(q81_i32_to_f32(sc[r][3] * GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * d3, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// 4-superblock/warp Q2_K (84B, 4B-aligned): reads every byte of scales & qs ONCE with zero redundancy!
template <int NC, int R>
__device__ __forceinline__ void q81_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int n = (lane >> 2) & 1;
    const int q4 = lane & 3;
    const int grp0 = sbl << 3;
    const int ngrp = grp0 + (n << 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t qs_lo[R], qs_hi[R], sc_s[R][4];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)84u * (ok ? sb : 0);
            const uint32_t dm_src = (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 80u) : 0u;
            const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, dm_src, grp0);
            d[r]    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
            dmin[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
            const uint32_t sc_pair = ok ? static_cast<uint32_t>(pdl::ld_cs_u16(p + (size_t)ib32 * 2u)) : 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                sc_s[r][s] = __shfl_sync(0xFFFFFFFFu, sc_pair, ngrp + s);
            }
            qs_lo[r] = ok ? pdl::ld_cs_u32(p + 16u + (size_t)(32 * n + 4 * q4)) : 0u;
            qs_hi[r] = ok ? pdl::ld_cs_u32(p + 32u + (size_t)(32 * n + 4 * q4)) : 0u;
        }
        if (ok) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int blk = (sb << 3) + 4 * n + s;
                const uint32_t sh = static_cast<uint32_t>(2 * s);
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                        const float da = __low2float(pdl::ld_act(&xb->ds));
                        const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                        const int a_lo = pdl::ld_act(xq32 + q4);
                        const int a_hi = pdl::ld_act(xq32 + 4 + q4);
                        const int sa_lo = GLIMMER_DP4A(0x01010101, a_lo, 0);
                        const int sa_hi = GLIMMER_DP4A(0x01010101, a_hi, 0);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int i_lo = GLIMMER_DP4A(static_cast<int>((qs_lo[r] >> sh) & 0x03030303u), a_lo, 0);
                            const int i_hi = GLIMMER_DP4A(static_cast<int>((qs_hi[r] >> sh) & 0x03030303u), a_hi, 0);
                            const uint32_t scp = sc_s[r][s];
                            const int sc0 = static_cast<int>(scp & 0xFu);
                            const int m0  = static_cast<int>((scp >> 4) & 0xFu);
                            const int sc1 = static_cast<int>((scp >> 8) & 0xFu);
                            const int m1  = static_cast<int>((scp >> 12) & 0xFu);
                            const float term = d[r] * q81_i32_to_f32(sc0 * i_lo + sc1 * i_hi) -
                                               dmin[r] * q81_i32_to_f32(m0 * sa_lo + m1 * sa_hi);
                            acc[r][j] = fmaf(da, term, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    const int src_lane = bl << 1;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 16) {
        const int b = b0 + k_start * 16 + bl;
        const bool ok = (b < nb);
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)34u * (ok ? b : 0);
            float d_src = 0.0f;
            if (ok) {
                const uint8_t* q = p + 2 + 16 * hf;
                const uintptr_t mis = reinterpret_cast<uintptr_t>(q) & 2u;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(q - mis);
                const uint32_t u0 = pdl::ld_cs_u32(qp + 0);
                const uint32_t u1 = pdl::ld_cs_u32(qp + 1);
                const uint32_t u2 = pdl::ld_cs_u32(qp + 2);
                const uint32_t u3 = pdl::ld_cs_u32(qp + 3);
                const uint32_t u4 = mis ? ((hf == 0) ? pdl::ld_cs_u32(qp + 4)
                                                     : static_cast<uint32_t>(pdl::ld_cs_u16(q + 14)))
                                        : 0u;
                w0[r] = mis ? ((u0 >> 16) | (u1 << 16)) : u0;
                w1[r] = mis ? ((u1 >> 16) | (u2 << 16)) : u1;
                w2[r] = mis ? ((u2 >> 16) | (u3 << 16)) : u2;
                w3[r] = mis ? ((u3 >> 16) | (u4 << 16)) : u3;
                if (hf == 0) {
                    const uint16_t dh = mis ? static_cast<uint16_t>(u0) : pdl::ld_cs_u16(p);
                    d_src = __half2float(__ushort_as_half(dh));
                }
            }
            dw[r] = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
        }
        if (ok) {
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a0, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a1, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a2, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a3, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 16-block/warp Q2_0 (18B/64w): 2 lanes per block, zero redundant d loads, 1 fmaf/32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_q2_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    const int src_lane = bl << 1;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 16) {
        const int b = b0 + k_start * 16 + bl;
        const bool ok = (b < nb);
        uint32_t raw0[R], raw1[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)18u * (ok ? b : 0);
            const float d_src = (ok && hf == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            dw[r] = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
            if (ok) {
                raw0[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)hf * 8u);
                raw1[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)hf * 8u);
            }
        }
        if (ok) {
            const int blk = 2 * b + hf;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs);
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int a4 = pdl::ld_act(qa + 4), a5 = pdl::ld_act(qa + 5), a6 = pdl::ld_act(qa + 6), a7 = pdl::ld_act(qa + 7);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t r0 = raw0[r], r1 = raw1[r];
                        int isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r0 & 0xFFu)), a0, 0);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r0 >> 8) & 0xFFu)), a1, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r0 >> 16) & 0xFFu)), a2, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r0 >> 24)), a3, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r1 & 0xFFu)), a4, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r1 >> 8) & 0xFFu)), a5, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r1 >> 16) & 0xFFu)), a6, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r1 >> 24)), a7, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// Aligned 32-bit ld.global.cs NVFP4 (36B/64w, 4B-aligned) with register-only branchless PRMT E2M1 unpack.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_nvfp4(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int s = lane & 3;
    const int hf = s >> 1;
    const int sub = s & 1;
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 36u;
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                dw[r] = nvfp4_ue4m3_half_dev(pdl::ld_cs_u8(wr[r] + base + s));
                const uint8_t* qp = wr[r] + base + 4u + (size_t)(s * 8);
                const uint32_t q0 = pdl::ld_cs_u32(qp + 0);
                const uint32_t q1 = pdl::ld_cs_u32(qp + 4);
                w0[r] = kq_unpack_e2m1x2_4(q0, false);
                w1[r] = kq_unpack_e2m1x2_4(q1, false);
                w2[r] = kq_unpack_e2m1x2_4(q0, true);
                w3[r] = kq_unpack_e2m1x2_4(q1, true);
            }
            const int blk = 2 * b + hf;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * sub;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a0, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a1, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a2, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a3, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ2_XXS (66B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                               const Q81Block* xq, int nb32, int nc, int lane,
                                               int k_start, int k_step,
                                               const IqSmemLayout<NcQuantType::IQ2_XXS>& sm,
                                               float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t aux0[R], aux1[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)66u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                aux0[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                aux1[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a0 = aux0[r], a1 = aux1[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = (a0 >> (8 * l)) & 0xFFu;
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.lo[idx], sg & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.hi[idx], sg >> 4), a[2 * l + 1], isum);
                    }
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a0 = aux0[r], a1 = aux1[r];
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = (a0 >> (8 * l)) & 0xFFu;
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        const int w_lo = iq_pack4_signed(sm.lo[idx], sg & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.hi[idx], sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ2_XS (74B/256w): 1 lane = 32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step,
                                              const IqSmemLayout<NcQuantType::IQ2_XS>* sm,
                                              float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q01[R], q23[R];
        uint8_t scb[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)74u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q01[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q23[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                scb[r] = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum0 = 0, isum1 = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t q16 = ((l < 2) ? (q01[r] >> (16 * l)) : (q23[r] >> (16 * (l - 2)))) & 0xFFFFu;
                        const uint32_t idx = q16 & 511u;
                        const uint32_t sg = kq_ksigns_iq2xs(q16 >> 9);
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2xs_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sg & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sg >> 4);
                        if (l < 2) {
                            isum0 = GLIMMER_DP4A(w_lo, a[2 * l], isum0);
                            isum0 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum0);
                        } else {
                            isum1 = GLIMMER_DP4A(w_lo, a[2 * l], isum1);
                            isum1 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum1);
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    acc[r][0] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0), sc0, q81_i32_to_f32(isum1) * sc1), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum0[NC] = {}, isum1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t q16 = ((l < 2) ? (q01[r] >> (16 * l)) : (q23[r] >> (16 * (l - 2)))) & 0xFFFFu;
                        const uint32_t idx = q16 & 511u;
                        const uint32_t sg = kq_ksigns_iq2xs(q16 >> 9);
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2xs_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sg & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int a0 = pdl::ld_act(xq32 + 0);
                                const int a1 = pdl::ld_act(xq32 + 1);
                                if (l < 2) {
                                    isum0[j] = GLIMMER_DP4A(w_lo, a0, isum0[j]);
                                    isum0[j] = GLIMMER_DP4A(w_hi, a1, isum0[j]);
                                } else {
                                    isum1[j] = GLIMMER_DP4A(w_lo, a0, isum1[j]);
                                    isum1[j] = GLIMMER_DP4A(w_hi, a1, isum1[j]);
                                }
                            }
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0[j]), sc0, q81_i32_to_f32(isum1[j]) * sc1), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ2_S (82B/256w): every weight byte read ONCE.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ2_S>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R], s4[R];
        uint8_t qh[R], scb[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)82u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q4[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 4u);
                s4[r]  = pdl::ld_cs_u32_a2(p + 34u + (size_t)ib32 * 4u);
                qh[r]  = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
                scb[r] = pdl::ld_cs_u8(p + 74u + (size_t)ib32);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], sr = s4[r], qhr = qh[r];
                    int isum0 = 0, isum1 = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2s_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sb8 >> 4);
                        if (l < 2) {
                            isum0 = GLIMMER_DP4A(w_lo, a[2 * l], isum0);
                            isum0 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum0);
                        } else {
                            isum1 = GLIMMER_DP4A(w_lo, a[2 * l], isum1);
                            isum1 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum1);
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    acc[r][0] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0), sc0, q81_i32_to_f32(isum1) * sc1), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], sr = s4[r], qhr = qh[r];
                    int isum0[NC] = {}, isum1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2s_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sb8 >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int a0 = pdl::ld_act(xq32 + 0);
                                const int a1 = pdl::ld_act(xq32 + 1);
                                if (l < 2) {
                                    isum0[j] = GLIMMER_DP4A(w_lo, a0, isum0[j]);
                                    isum0[j] = GLIMMER_DP4A(w_hi, a1, isum0[j]);
                                } else {
                                    isum1[j] = GLIMMER_DP4A(w_lo, a0, isum1[j]);
                                    isum1[j] = GLIMMER_DP4A(w_hi, a1, isum1[j]);
                                }
                            }
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0[j]), sc0, q81_i32_to_f32(isum1[j]) * sc1), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ3_XXS (98B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                               const Q81Block* xq, int nb32, int nc, int lane,
                                               int k_start, int k_step,
                                               const IqSmemLayout<NcQuantType::IQ3_XXS>& sm,
                                               float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q03[R], q47[R], aux1[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)98u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q03[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q47[r]  = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                aux1[r] = pdl::ld_cs_u32_a2(p + 66u + (size_t)ib32 * 4u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a1 = aux1[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[qp & 0xFFu], sg & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[(qp >> 8) & 0xFFu], sg >> 4), a[2 * l + 1], isum);
                    }
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.5f;
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a1 = aux1[r];
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.5f;
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        const int w_lo = iq_pack4_signed(sm.g[qp & 0xFFu], sg & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.g[(qp >> 8) & 0xFFu], sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ3_S (110B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ3_S>& sm,
                                             float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q03[R], q47[R], s4[R];
        uint8_t qh[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)110u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q03[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q47[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                qh[r]  = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
                s4[r]  = pdl::ld_cs_u32_a2(p + 74u + (size_t)ib32 * 4u);
                const uint8_t scb = pdl::ld_cs_u8(p + 106u + (size_t)(ib32 >> 1));
                const uint32_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
                db[r] = dr * static_cast<float>(1u + 2u * sc4);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t sr = s4[r], qhr = qh[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t i0 = (qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8);
                        const uint32_t i1 = ((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[i0], sb8 & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[i1], sb8 >> 4), a[2 * l + 1], isum);
                    }
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t sr = s4[r], qhr = qh[r];
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t i0 = (qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8);
                        const uint32_t i1 = ((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const int w_lo = iq_pack4_signed(sm.g[i0], sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.g[i1], sb8 >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db[r] * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp aligned 32-bit ld.global.cs IQ4_XS (136B/256w): zero redundant scale or qs loads.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t qv[R][4];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)136u * (ok ? sb : 0);
            const uint32_t h0_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 0u) : 0u;
            const uint32_t sl_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 4u) : 0u;
            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, h0_src, grp0);
            const uint32_t sl = __shfl_sync(0xFFFFFFFFu, sl_src, grp0);
            if (ok) {
                const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
                const uint32_t sh = h0 >> 16;
                const int ls = static_cast<int>(((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
                dl[r] = d * static_cast<float>(ls - 32);
                const uint8_t* qp = p + 8u + (size_t)ib * 16u;
                qv[r][0] = pdl::ld_cs_u32(qp + 0u);
                qv[r][1] = pdl::ld_cs_u32(qp + 4u);
                qv[r][2] = pdl::ld_cs_u32(qp + 8u);
                qv[r][3] = pdl::ld_cs_u32(qp + 12u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    const int a0 = pdl::ld_act(xq32 + 0), a1 = pdl::ld_act(xq32 + 1), a2 = pdl::ld_act(xq32 + 2), a3 = pdl::ld_act(xq32 + 3);
                    const int a4 = pdl::ld_act(xq32 + 4), a5 = pdl::ld_act(xq32 + 5), a6 = pdl::ld_act(xq32 + 6), a7 = pdl::ld_act(xq32 + 7);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][0], false)), a0, 0);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][1], false)), a1, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][2], false)), a2, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][3], false)), a3, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][0], true)), a4, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][1], true)), a5, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][2], true)), a6, isum);
                        isum = GLIMMER_DP4A(static_cast<int>(kq_unpack_iq4nl_4(qv[r][3], true)), a7, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dl[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ1_S (50B/256w): only 2 weight loads/lane, 1 fmaf/32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ1_S>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R];
        uint16_t qhv[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)50u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q4[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 4u);
                qhv[r] = pdl::ld_cs_u16(p + 34u + (size_t)ib32 * 2u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                int sa = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    a[k] = pdl::ld_act(xq32 + k);
                    sa = GLIMMER_DP4A(0x01010101, a[k], sa);
                }
                const float sa_f = q81_i32_to_f32(sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], qh = qhv[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
                        const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                        isum = GLIMMER_DP4A(static_cast<int>(gv.x), a[2 * l], isum);
                        isum = GLIMMER_DP4A(static_cast<int>(gv.y), a[2 * l + 1], isum);
                    }
                    const float dl = d[r] * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                    acc[r][0] = fmaf(dl * da, fmaf(delta, sa_f, q81_i32_to_f32(isum)), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], qh = qhv[r];
                    const float dl = d[r] * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                    int isum[NC] = {}, sa[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
                        const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                        const int w_lo = static_cast<int>(gv.x);
                        const int w_hi = static_cast<int>(gv.y);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int alo = pdl::ld_act(xq32 + 0);
                                const int ahi = pdl::ld_act(xq32 + 1);
                                sa[j] = GLIMMER_DP4A(0x01010101, alo, sa[j]);
                                sa[j] = GLIMMER_DP4A(0x01010101, ahi, sa[j]);
                                isum[j] = GLIMMER_DP4A(w_lo, alo, isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, ahi, isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(dl * da, fmaf(delta, q81_i32_to_f32(sa[j]), q81_i32_to_f32(isum[j])), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ1_M (56B/256w, 4B-aligned): 2 aligned u32 scale loads/sb, 1 lane = 32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ1_M>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R];
        uint16_t qh2[R];
        float dl0[R], dl1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)56u * (ok ? sb : 0);
            const uint32_t s01_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 48u) : 0u;
            const uint32_t s23_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 52u) : 0u;
            const uint32_t s01 = __shfl_sync(0xFFFFFFFFu, s01_src, grp0);
            const uint32_t s23 = __shfl_sync(0xFFFFFFFFu, s23_src, grp0);
            if (ok) {
                const uint32_t sc0 = s01 & 0xFFFFu, sc1 = s01 >> 16;
                const uint32_t sc2 = s23 & 0xFFFFu, sc3 = s23 >> 16;
                const uint16_t scale_u16 = static_cast<uint16_t>(
                    (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                const float d = __half2float(__ushort_as_half(scale_u16));
                const uint32_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
                const uint32_t sc_ib = sc_pair >> (6 * (ib & 1));
                dl0[r] = d * static_cast<float>(2u * (sc_ib & 7u) + 1u);
                dl1[r] = d * static_cast<float>(2u * ((sc_ib >> 3) & 7u) + 1u);
                q4[r]  = pdl::ld_cs_u32(p + (size_t)ib * 4u);
                qh2[r] = pdl::ld_cs_u16(p + 32u + (size_t)ib * 2u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                const float sa0 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[1], GLIMMER_DP4A(0x01010101, a[0], 0)));
                const float sa1 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[3], GLIMMER_DP4A(0x01010101, a[2], 0)));
                const float sa2 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[5], GLIMMER_DP4A(0x01010101, a[4], 0)));
                const float sa3 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[7], GLIMMER_DP4A(0x01010101, a[6], 0)));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r];
                    const uint32_t qhb0 = qh2[r] & 0xFFu;
                    const uint32_t qhb1 = qh2[r] >> 8;
                    const uint32_t i0 = (qr & 0xFFu) | ((qhb0 << 8) & 0x700u);
                    const uint32_t i1 = ((qr >> 8) & 0xFFu) | ((qhb0 << 4) & 0x700u);
                    const uint32_t i2 = ((qr >> 16) & 0xFFu) | ((qhb1 << 8) & 0x700u);
                    const uint32_t i3 = (qr >> 24) | ((qhb1 << 4) & 0x700u);
                    const uint2 g0 = iq::c_iq1s_grid.load_u2(i0);
                    const uint2 g1 = iq::c_iq1s_grid.load_u2(i1);
                    const uint2 g2 = iq::c_iq1s_grid.load_u2(i2);
                    const uint2 g3 = iq::c_iq1s_grid.load_u2(i3);
                    int isum0 = GLIMMER_DP4A(static_cast<int>(g0.x), a[0], 0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g0.y), a[1], isum0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g1.x), a[2], isum0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g1.y), a[3], isum0);
                    int isum1 = GLIMMER_DP4A(static_cast<int>(g2.x), a[4], 0);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g2.y), a[5], isum1);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g3.x), a[6], isum1);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g3.y), a[7], isum1);
                    const float d0a = (qhb0 & 0x08u) ? -0.125f : 0.125f;
                    const float d0b = (qhb0 & 0x80u) ? -0.125f : 0.125f;
                    const float d1a = (qhb1 & 0x08u) ? -0.125f : 0.125f;
                    const float d1b = (qhb1 & 0x80u) ? -0.125f : 0.125f;
                    const float t0 = dl0[r] * (q81_i32_to_f32(isum0) + d0a * sa0 + d0b * sa1);
                    const float t1 = dl1[r] * (q81_i32_to_f32(isum1) + d1a * sa2 + d1b * sa3);
                    acc[r][0] = fmaf(da, t0 + t1, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r];
                    const uint32_t qhb0 = qh2[r] & 0xFFu;
                    const uint32_t qhb1 = qh2[r] >> 8;
                    const float d0a = (qhb0 & 0x08u) ? -0.125f : 0.125f;
                    const float d0b = (qhb0 & 0x80u) ? -0.125f : 0.125f;
                    const float d1a = (qhb1 & 0x08u) ? -0.125f : 0.125f;
                    const float d1b = (qhb1 & 0x80u) ? -0.125f : 0.125f;
                    const uint32_t idx4[4] = {
                        (qr & 0xFFu) | ((qhb0 << 8) & 0x700u),
                        ((qr >> 8) & 0xFFu) | ((qhb0 << 4) & 0x700u),
                        ((qr >> 16) & 0xFFu) | ((qhb1 << 8) & 0x700u),
                        (qr >> 24) | ((qhb1 << 4) & 0x700u)
                    };
                    const float del4[4] = { d0a, d0b, d1a, d1b };
                    float acc_t0[NC] = {}, acc_t1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint2 gv = iq::c_iq1s_grid.load_u2(idx4[l]);
                        const int w_lo = static_cast<int>(gv.x);
                        const int w_hi = static_cast<int>(gv.y);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int alo = pdl::ld_act(xq32 + 0);
                                const int ahi = pdl::ld_act(xq32 + 1);
                                const int sa = GLIMMER_DP4A(0x01010101, ahi, GLIMMER_DP4A(0x01010101, alo, 0));
                                const int isum = GLIMMER_DP4A(w_hi, ahi, GLIMMER_DP4A(w_lo, alo, 0));
                                const float v = fmaf(del4[l], q81_i32_to_f32(sa), q81_i32_to_f32(isum));
                                if (l < 2) acc_t0[j] += v;
                                else       acc_t1[j] += v;
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(da, fmaf(dl0[r], acc_t0[j], dl1[r] * acc_t1[j]), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off_u32 = ((l >> 1) << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 18u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
                w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(pdl::ld_cs_u32_a2(qp + 0), hi_nib));
                w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(pdl::ld_cs_u32_a2(qp + 4), hi_nib));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_mxfp4(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off_u32 = ((l >> 1) << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 17u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = e8m0_half_dev(pdl::ld_cs_u8(wr[r] + base));
                const uint8_t* qp = wr[r] + base + 1u + (size_t)(sub8 * 8);
                const uint32_t r0 = (uint32_t)pdl::ld_cs_u8(qp + 0) | ((uint32_t)pdl::ld_cs_u8(qp + 1) << 8) |
                                    ((uint32_t)pdl::ld_cs_u8(qp + 2) << 16) | ((uint32_t)pdl::ld_cs_u8(qp + 3) << 24);
                const uint32_t r1 = (uint32_t)pdl::ld_cs_u8(qp + 4) | ((uint32_t)pdl::ld_cs_u8(qp + 5) << 8) |
                                    ((uint32_t)pdl::ld_cs_u8(qp + 6) << 16) | ((uint32_t)pdl::ld_cs_u8(qp + 7) << 24);
                w_lo[r] = static_cast<int>(kq_unpack_e2m1x2_4(r0, hi_nib));
                w_hi[r] = static_cast<int>(kq_unpack_e2m1x2_4(r1, hi_nib));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 18u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
                const uint32_t raw0 = pdl::ld_cs_u32_a2(qp + 0), raw1 = pdl::ld_cs_u32_a2(qp + 4);
                const uint32_t u0 = (hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu;
                const uint32_t u1 = (hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu;
                w_lo[r] = static_cast<int>((u0 & 0x07070707u) | (((~u0) & 0x08080808u) * 0x1Fu));
                w_hi[r] = static_cast<int>((u1 & 0x07070707u) | (((~u1) & 0x08080808u) * 0x1Fu));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 20u;
            int w_lo[R], w_hi[R];
            float d[R], mn[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t dm = pdl::ld_cs_u32(wr[r] + base);
                d[r]  = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
                mn[r] = (l == 0) ? __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16))) : 0.0f;
                const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
                const uint32_t raw0 = pdl::ld_cs_u32(qp + 0), raw1 = pdl::ld_cs_u32(qp + 4);
                w_lo[r] = static_cast<int>((hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu);
                w_hi[r] = static_cast<int>((hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const half2 dsh = pdl::ld_act(&xb->ds);
                    const float da = __low2float(dsh), sa = __high2float(dsh);
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, fmaf(mn[r], sa, acc[r][j]));
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 22u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint32_t qh = pdl::ld_cs_u32_a2(wr[r] + base + 2u);
                const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
                int wl = 0, wh = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                    const uint8_t b0v = pdl::ld_cs_u8(qp + k), b1v = pdl::ld_cs_u8(qp + 4 + k);
                    const int q0 = hi_nib ? ((b0v >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0v & 15u) | (((qh >> j0) << 4) & 0x10u));
                    const int q1 = hi_nib ? ((b1v >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1v & 15u) | (((qh >> j1) << 4) & 0x10u));
                    wl |= ((q0 - 16) & 0xFF) << (8 * k);
                    wh |= ((q1 - 16) & 0xFF) << (8 * k);
                }
                w_lo[r] = wl; w_hi[r] = wh;
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 24u;
            int w_lo[R], w_hi[R];
            float d[R], mn[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t dm = pdl::ld_cs_u32(wr[r] + base);
                d[r]  = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
                mn[r] = (l == 0) ? __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16))) : 0.0f;
                const uint32_t qh = pdl::ld_cs_u32(wr[r] + base + 4u);
                const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
                int wl = 0, wh = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                    const uint8_t b0v = pdl::ld_cs_u8(qp + k), b1v = pdl::ld_cs_u8(qp + 4 + k);
                    const int q0 = hi_nib ? ((b0v >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0v & 15u) | (((qh >> j0) << 4) & 0x10u));
                    const int q1 = hi_nib ? ((b1v >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1v & 15u) | (((qh >> j1) << 4) & 0x10u));
                    wl |= q0 << (8 * k);
                    wh |= q1 << (8 * k);
                }
                w_lo[r] = wl; w_hi[r] = wh;
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const half2 dsh = pdl::ld_act(&xb->ds);
                    const float da = __low2float(dsh), sa = __high2float(dsh);
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, fmaf(mn[r], sa, acc[r][j]));
                    }
                }
            }
        }
    }
}

template <NcQuantType QT>
__host__ __device__ constexpr bool iq_has_large_smem_ct() {
    return (QT == NcQuantType::IQ1_M || QT == NcQuantType::IQ1_S ||
            QT == NcQuantType::IQ2_S || QT == NcQuantType::IQ2_XS);
}

template <NcQuantType QT, int NC, int R, bool USE_SMEM = !iq_has_large_smem_ct<QT>()>
__device__ __forceinline__ void q81_dot_dispatch(const uint8_t* const (&wr)[R], int K,
                                                 const Q81Block* xq, int nc, int lane,
                                                 int k_start, int k_step,
                                                 const IqSmemLayout<QT>& s_iq,
                                                 float (&acc)[R][NC]) {
    const int nb32 = K >> 5;
    if constexpr (QT == NcQuantType::Q4_K)           { (void)s_iq; q81_dot_q4k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q6_K)      { (void)s_iq; q81_dot_q6k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_K)      { (void)s_iq; q81_dot_q5k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q3_K)      { (void)s_iq; q81_dot_q3k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q2_K)      { (void)s_iq; q81_dot_q2k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ2_XXS)   { q81_dot_iq2xxs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ2_XS)    { q81_dot_iq2xs<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ2_S)     { q81_dot_iq2s<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ3_XXS)   { q81_dot_iq3xxs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ3_S)     { q81_dot_iq3s<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ4_NL)    { (void)s_iq; q81_dot_iq4nl<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::MXFP4_BLK) { (void)s_iq; q81_dot_mxfp4<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ4_XS)    { (void)s_iq; q81_dot_iq4xs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ1_S)     { q81_dot_iq1s<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ1_M)     { q81_dot_iq1m<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::Q4_0)      { (void)s_iq; q81_dot_q4_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q4_1)      { (void)s_iq; q81_dot_q4_1<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_0)      { (void)s_iq; q81_dot_q5_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_1)      { (void)s_iq; q81_dot_q5_1<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q2_0)      { (void)s_iq; q81_dot_q2_0<NC, R>(wr, K >> 6, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::NVFP4)     { (void)s_iq; q81_dot_nvfp4<NC, R>(wr, K >> 6, xq, nb32, nc, lane, k_start, k_step, acc); }
    else                                             { (void)s_iq; q81_dot_q8_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
}

// Zero-SMEM L1-cached K-split GEMV for small-N (N<=1024) large-codebook IQ types (IQ1_M/IQ1_S/IQ2_S/IQ2_XS):
// eliminates redundant codebook staging on wkv (N=512, 0.74 MB weights!) and enables maximum occupancy.
template <NcQuantType QT, int NC, int NW_K = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_glimmer_gemv_q8_1_ksplit_ldg(const uint8_t* __restrict__ W,
                               const Q81Block* X,
                               float* Y,
                               int T, int N, int K) {
    pdl::wait();
    pdl::trigger();

    const int row     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    if (row >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[1] = { W + (size_t)row * rb };

    float acc[1][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;

    const int nb32 = K >> 5;
    if constexpr (QT == NcQuantType::IQ2_XS)      { q81_dot_iq2xs<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ2_S)  { q81_dot_iq2s<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ1_S)  { q81_dot_iq1s<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ1_M)  { q81_dot_iq1m<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }

    __shared__ float s_part[NW_K][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[0][j]);
            if (lane == 0) s_part[warp_id][j] = s;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW_K; ++w) tot += s_part[w][lane];
        const int64_t idx = (int64_t)lane * N + row;
        if constexpr (SWIGLU_UP) {
            const float g = pdl::ld_act(Y + idx);
            Y[idx] = (g / (1.0f + expf(-g))) * tot;
        } else {
            Y[idx] = tot;
        }
    }
}

// Fused same-qtype, same-N dual-output GEMV (e.g. attn_q + attn_gate):
// reads X_q8_1 ONCE and dots W0[row] & W1[row] together (R=2 dual-row MLP) in 1 full-grid launch!
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_pair_homo_q8_1(const uint8_t* __restrict__ W0,
                              const uint8_t* __restrict__ W1,
                              const Q81Block* X,
                              float* Y0, float* Y1,
                              int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[2] = { W0 + (size_t)row * rb, W1 + (size_t)row * rb };
    float acc[2][NC];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 2>(wr, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float v0 = kq_warp_sum(acc[0][j]);
            const float v1 = kq_warp_sum(acc[1][j]);
            if (lane == 0) {
                const int64_t idx = (int64_t)j * N + row;
                Y0[idx] = v0;
                Y1[idx] = v1;
            }
        }
    }
}

// Fused same-qtype, different-N dual-output GEMV via blockIdx.x partitioning.
template <NcQuantType QT, int NC, int R, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_pair_split_q8_1(const uint8_t* __restrict__ W0,
                               const uint8_t* __restrict__ W1,
                               const Q81Block* X,
                               float* Y0, float* Y1,
                               int T, int N0, int N1, int g0, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int bid = static_cast<int>(blockIdx.x);
    const bool is_second = (bid >= g0);
    const int local_bid = is_second ? (bid - g0) : bid;
    const uint8_t* W = is_second ? W1 : W0;
    float* Y = is_second ? Y1 : Y0;
    const int N = is_second ? N1 : N0;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row0    = (local_bid * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, R>(wr, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) Y[(int64_t)j * N + row] = acc[r][j];
                }
            }
        }
    }
}

// Fused single-launch full-grid Q + KV + Gate GEMV when all 3 share the same qtype (N_q == N_g, N_kv <= 1024):
//   - tiles [0 .. gQG)        : dual-row (W_q[row], W_g[row]) sharing X_q8_1 once
//   - tiles [gQG .. gQG+N_kv) : W_kv[row] using contiguous WPB-warp K-split!
// Cuts 104 kernel launches/token across 52 layers (156 -> 52)!
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_triple_homo_q8_1(const uint8_t* __restrict__ W_q,
                                const uint8_t* __restrict__ W_kv,
                                const uint8_t* __restrict__ W_g,
                                const Q81Block* X,
                                float* Y_q, float* Y_kv, float* Y_g,
                                int T, int N_qg, int N_kv, int g_qg, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_part[WPB][NC];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const size_t rb   = kq_row_bytes_ct<QT>(K);
    const int tile    = static_cast<int>(blockIdx.x);

    if (tile < g_qg) {
        const int row = tile * WPB + warp_id;
        if (row >= N_qg) return;
        const uint8_t* wr[2] = { W_q + (size_t)row * rb, W_g + (size_t)row * rb };
        float acc[2][NC];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 2>(wr, K, X, T, lane, 0, 1, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float vq = kq_warp_sum(acc[0][j]);
                const float vg = kq_warp_sum(acc[1][j]);
                if (lane == 0) {
                    const int64_t idx = (int64_t)j * N_qg + row;
                    Y_q[idx] = vq;
                    Y_g[idx] = vg;
                }
            }
        }
    } else {
        const int row = tile - g_qg;
        if (row >= N_kv) return;
        const uint8_t* wr[1] = { W_kv + (size_t)row * rb };
        float acc[1][NC];
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 1>(wr, K, X, T, lane, warp_id, WPB, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float s = kq_warp_sum(acc[0][j]);
                if (lane == 0) s_part[warp_id][j] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < T) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_part[w][lane];
            Y_kv[(int64_t)lane * N_kv + row] = tot;
        }
    }
}

// Standard large/medium-N direct Q8_1 GEMV (SWIGLU_UP=false) and specialized mixed-QT SwiGLU up pass
// (SWIGLU_UP=true: reads gate g from Y, writes SiLU(g) * up back to Y). Zero megakernel, 0 spills!
template <NcQuantType QT, int NC, int R, int WPB = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_q8_1(const uint8_t* __restrict__ W,
                    const Q81Block* X,
                    float* Y,
                    int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, R>(wr, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) {
                        const int64_t idx = (int64_t)j * N + row;
                        if constexpr (SWIGLU_UP) {
                            const float g = pdl::ld_act(Y + idx);
                            Y[idx] = (g / (1.0f + expf(-g))) * acc[r][j];
                        } else {
                            Y[idx] = acc[r][j];
                        }
                    }
                }
            }
        }
    }
}

// Small-N multi-warp K-split direct Q8_1 GEMV: NW_K warps per CTA cooperate on 1 output row!
// NW_K=8 for N<=512 (4096 warps on N=512 wkv -> 100% RTX 5090 170-SM saturation!), NW_K=4 for N<=1024.
template <NcQuantType QT, int NC, int NW_K = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(NW_K * 32, 2)
k_glimmer_gemv_q8_1_ksplit(const uint8_t* __restrict__ W,
                           const Q81Block* X,
                           float* Y,
                           int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), NW_K * 32);
    pdl::wait();
    pdl::trigger();

    const int row     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    if (row >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[1] = { W + (size_t)row * rb };

    float acc[1][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 1>(wr, K, X, T, lane, warp_id, NW_K, s_iq, acc);

    __shared__ float s_part[NW_K][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[0][j]);
            if (lane == 0) s_part[warp_id][j] = s;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW_K; ++w) tot += s_part[w][lane];
        const int64_t idx = (int64_t)lane * N + row;
        if constexpr (SWIGLU_UP) {
            const float g = pdl::ld_act(Y + idx);
            Y[idx] = (g / (1.0f + expf(-g))) * tot;
        } else {
            Y[idx] = tot;
        }
    }
}

// Fused homogeneous FFN SwiGLU (qtype_gate == qtype_up): 1 warp reads X_q8_1 ONCE and dots
// both W_gate[row] and W_up[row] in parallel (R=2), then writes SiLU(g) * u directly to Y_act.
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_ffn_swiglu_homo(const uint8_t* __restrict__ W_gate,
                          const uint8_t* __restrict__ W_up,
                          const Q81Block* X,
                          float* Y_act,
                          int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[2] = { W_gate + (size_t)row * rb, W_up + (size_t)row * rb };

    float acc[2][NC];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 2>(wr, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float g = kq_warp_sum(acc[0][j]);
            const float u = kq_warp_sum(acc[1][j]);
            if (lane == 0) {
                Y_act[(int64_t)j * N + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

// Fused homogeneous FFN SwiGLU -> direct Q8_1 epilogue quantization (0 DRAM roundtrip of ffn_act!).
// 1 CTA (8 warps = 256 threads) owns 32 contiguous rows (= 1 Q81Block per token).
template <NcQuantType QT, int NC>
__global__ void __launch_bounds__(256, 2)
k_glimmer_ffn_swiglu_homo_q81(const uint8_t* __restrict__ W_gate,
                              const uint8_t* __restrict__ W_up,
                              const Q81Block* X,
                              Q81Block* Y_q8_1,
                              int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_act[NC][32];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), 256);
    pdl::wait();
    pdl::trigger();

    const int warp_id  = static_cast<int>(threadIdx.x >> 5);
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int cta_row0 = static_cast<int>(blockIdx.x) * 32;
    const size_t rb    = kq_row_bytes_ct<QT>(K);

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int local_r = warp_id * 4 + sub;
        const int row = cta_row0 + local_r;
        const uint8_t* wr[2] = { W_gate + (size_t)row * rb, W_up + (size_t)row * rb };
        float acc[2][NC];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 2>(wr, K, X, T, lane, 0, 1, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float g = kq_warp_sum(acc[0][j]);
                const float u = kq_warp_sum(acc[1][j]);
                if (lane == 0) {
                    s_act[j][local_r] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        Q81Block* y_blk = Y_q8_1 + static_cast<int64_t>(warp_id) * (N >> 5) + static_cast<int64_t>(blockIdx.x);
        kq_q81_epilogue_warp(s_act[warp_id][lane], lane, y_blk);
    }
}

// Specialized mixed-QT SwiGLU up pass -> direct Q8_1 epilogue quantization (0 DRAM roundtrip of ffn_act!).
// Reads gate output from Y_gate_f32 (L2 resident), dots W_up, applies SiLU(g)*u, quantizes 32 rows -> 1 Q81Block.
template <NcQuantType QT, int NC>
__global__ void __launch_bounds__(256, 2)
k_glimmer_ffn_swiglu_up_q81(const uint8_t* __restrict__ W_up,
                            const Q81Block* X,
                            const float* Y_gate_f32,
                            Q81Block* Y_q8_1,
                            int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_act[NC][32];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), 256);
    pdl::wait();
    pdl::trigger();

    const int warp_id  = static_cast<int>(threadIdx.x >> 5);
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int cta_row0 = static_cast<int>(blockIdx.x) * 32;
    const size_t rb    = kq_row_bytes_ct<QT>(K);

    if constexpr (NC == 1) {
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int lr0 = warp_id * 4 + sub * 2;
            const int row0 = cta_row0 + lr0;
            const uint8_t* wr[2] = { W_up + (size_t)row0 * rb, W_up + (size_t)(row0 + 1) * rb };
            float acc[2][1];
            acc[0][0] = 0.0f;
            acc[1][0] = 0.0f;
            q81_dot_dispatch<QT, 1, 2>(wr, K, X, 1, lane, 0, 1, s_iq, acc);
            const float u0 = kq_warp_sum(acc[0][0]);
            const float u1 = kq_warp_sum(acc[1][0]);
            if (lane == 0) {
                const float g0 = pdl::ld_act(Y_gate_f32 + row0);
                const float g1 = pdl::ld_act(Y_gate_f32 + row0 + 1);
                s_act[0][lr0]     = (g0 / (1.0f + expf(-g0))) * u0;
                s_act[0][lr0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
            }
        }
    } else {
        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int lr0 = warp_id * 4 + sub;
            const int row = cta_row0 + lr0;
            const uint8_t* wr[1] = { W_up + (size_t)row * rb };
            float acc[1][NC];
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;
            q81_dot_dispatch<QT, NC, 1>(wr, K, X, T, lane, 0, 1, s_iq, acc);
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const float u = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const float g = pdl::ld_act(Y_gate_f32 + (int64_t)j * N + row);
                        s_act[j][lr0] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        Q81Block* y_blk = Y_q8_1 + static_cast<int64_t>(warp_id) * (N >> 5) + static_cast<int64_t>(blockIdx.x);
        kq_q81_epilogue_warp(s_act[warp_id][lane], lane, y_blk);
    }
}

template <NcQuantType QT, bool SWIGLU_UP = false>
void launch_glimmer_gemv_q8_1_t(const uint8_t* W, const Q81Block* X, float* Y,
                                int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        if (N <= 512 && K >= 1024) {
            if constexpr (iq_has_large_smem_ct<QT>()) {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 3, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
                }
            } else {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 3, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
                }
            }
        } else if (N <= 1024 && K >= 1024) {
            if constexpr (iq_has_large_smem_ct<QT>()) {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
                }
            } else {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
                }
            }
        } else if (tc == 1) {
            if (N >= 8192) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 2, 8, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 15) / 16)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
            } else if (N > 1024) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 2, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 1, 2, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 1) / 2)), dim3(64), 0, stream, W, xt, yt, 1, N, K);
            }
        } else {
            if (N >= 8192) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 3, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 3, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
            }
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_homo_t(const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, float* Y,
                               int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        if (tc == 1) {
            if (N >= 8192) {
                pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 1, 8>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(256), 0, stream, Wg, Wu, xt, yt, 1, N, K);
            } else {
                pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 1, 4>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, Wg, Wu, xt, yt, 1, N, K);
            }
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 3, 4>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, Wg, Wu, xt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_homo_q81_t(const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, Q81Block* Y_q8_1,
                                   int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const unsigned blocks = static_cast<unsigned>(nb32_out);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        Q81Block* yt = Y_q8_1 + static_cast<size_t>(t0) * nb32_out;
        if (tc == 1) {
            pdl::launch(k_glimmer_ffn_swiglu_homo_q81<QT, 1>, dim3(blocks), dim3(256), 0, stream, Wg, Wu, xt, yt, 1, N, K);
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_homo_q81<QT, 3>, dim3(blocks), dim3(256), 0, stream, Wg, Wu, xt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_up_q81_t(const uint8_t* Wu, const Q81Block* X, const float* Y_gate_f32, Q81Block* Y_q8_1,
                                 int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const unsigned blocks = static_cast<unsigned>(nb32_out);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        const float* gt = Y_gate_f32 + static_cast<size_t>(t0) * N;
        Q81Block* yt = Y_q8_1 + static_cast<size_t>(t0) * nb32_out;
        if (tc == 1) {
            pdl::launch(k_glimmer_ffn_swiglu_up_q81<QT, 1>, dim3(blocks), dim3(256), 0, stream, Wu, xt, gt, yt, 1, N, K);
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_up_q81<QT, 3>, dim3(blocks), dim3(256), 0, stream, Wu, xt, gt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_gemv_pair_q8_1_t(const uint8_t* W0, const uint8_t* W1, const Q81Block* X,
                                     float* Y0, float* Y1, int T, int N0, int N1, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* y0t = Y0 + static_cast<size_t>(t0) * N0;
        float* y1t = Y1 + static_cast<size_t>(t0) * N1;
        if (N0 == N1) {
            const int N = N0;
            const unsigned g = static_cast<unsigned>((N + 3) / 4);
            if (tc == 1) {
                pdl::launch(k_glimmer_gemv_pair_homo_q8_1<QT, 1, 4>, dim3(g), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, 1, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_pair_homo_q8_1<QT, 3, 4>, dim3(g), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, tc, N, K);
            }
        } else {
            if (tc == 1) {
                const int g0 = (N0 + 7) / 8;
                const int g1 = (N1 + 7) / 8;
                pdl::launch(k_glimmer_gemv_pair_split_q8_1<QT, 1, 2, 4>, dim3(static_cast<unsigned>(g0 + g1)), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, 1, N0, N1, g0, K);
            } else {
                const int g0 = (N0 + 3) / 4;
                const int g1 = (N1 + 3) / 4;
                pdl::launch(k_glimmer_gemv_pair_split_q8_1<QT, 3, 1, 4>, dim3(static_cast<unsigned>(g0 + g1)), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, tc, N0, N1, g0, K);
            }
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_gemv_triple_q8_1_t(const uint8_t* Wq, const uint8_t* Wkv, const uint8_t* Wg,
                                       const Q81Block* X, float* Yq, float* Ykv, float* Yg,
                                       int T, int N_qg, int N_kv, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int g_qg = (N_qg + 3) / 4;
    const unsigned g = static_cast<unsigned>(g_qg + N_kv);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yqt = Yq + static_cast<size_t>(t0) * N_qg;
        float* ykt = Ykv + static_cast<size_t>(t0) * N_kv;
        float* ygt = Yg + static_cast<size_t>(t0) * N_qg;
        if (tc == 1) {
            pdl::launch(k_glimmer_gemv_triple_homo_q8_1<QT, 1, 4>, dim3(g), dim3(128), 0, stream, Wq, Wkv, Wg, xt, yqt, ykt, ygt, 1, N_qg, N_kv, g_qg, K);
        } else {
            pdl::launch(k_glimmer_gemv_triple_homo_q8_1<QT, 3, 4>, dim3(g), dim3(128), 0, stream, Wq, Wkv, Wg, xt, yqt, ykt, ygt, tc, N_qg, N_kv, g_qg, K);
        }
    }
}

// ============================================================================
// 3. Legacy Dense K-Quant GEMV Kernels (M=1..6, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f16_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const __half* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), w0.x, s); s = fmaf(kq_bf16_to_f32(ab[1]), w0.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), w1.x, s); s = fmaf(kq_bf16_to_f32(ab[3]), w1.y, s);
                s = fmaf(kq_bf16_to_f32(ab[4]), w2.x, s); s = fmaf(kq_bf16_to_f32(ab[5]), w2.y, s);
                s = fmaf(kq_bf16_to_f32(ab[6]), w3.x, s); s = fmaf(kq_bf16_to_f32(ab[7]), w3.y, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// 4. Fast Prefill & Tiled Dequant Kernels (ALL 24 Float & Quant Types!)
//    Supports BF16, FP16, F32, __nv_fp8_e4m3, and raw uint8_t (FP8 E4M3).
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v, float fp8_scale = 32.0f) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) {
        return kq_f32_to_bf16(v);
    } else if constexpr (std::is_same<DstT, float>::value) {
        return v;
    } else if constexpr (std::is_same<DstT, __nv_fp8_e4m3>::value) {
        return __nv_fp8_e4m3(v * fp8_scale);
    } else if constexpr (std::is_same<DstT, uint8_t>::value) {
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * fp8_scale, __NV_SATFINITE, __NV_E4M3));
    } else {
        return __float2half(v);
    }
}

__device__ __forceinline__ void kq_maybe_write_inv_scale(float* dst_scale_out, float fp8_scale) {
    if (dst_scale_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        *dst_scale_out = (fp8_scale > 0.0f) ? (1.0f / fp8_scale) : 1.0f;
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0), fp8_scale);
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0), fp8_scale);
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1), fp8_scale);
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2), fp8_scale);
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3), fp8_scale);
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q), fp8_scale);
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q, fp8_scale);
}

template <typename DstT>
__device__ __forceinline__ void kq_store4_signed(DstT* y, uint32_t g, uint8_t signs4, float scale, float fp8_scale) {
    if constexpr (std::is_same<DstT, __nv_fp8_e4m3>::value || std::is_same<DstT, uint8_t>::value) {
        uint32_t p = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            const uint8_t f8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scale * (float)v * fp8_scale, __NV_SATFINITE, __NV_E4M3));
            p |= (static_cast<uint32_t>(f8) << (8 * k));
        }
        *reinterpret_cast<uint32_t*>(y) = p;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            y[k] = cvt_f32_dst<DstT>(scale * (float)v, fp8_scale);
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2xs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 74;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint16_t q16 = ld_u16(p + 2u + (size_t)(ib32 * 4 + l) * 2u);
    const uint8_t scb = __ldg(p + 66u + ib32);
    const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
    const float scale = d * (0.5f + (float)sc4) * 0.25f;
    const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
    const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 82;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t q0 = __ldg(p + 2u + (size_t)(ib32 * 4 + l));
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
    const uint64_t grid = iq::c_iq2s_grid[gidx];
    const uint8_t sbyte = __ldg(p + 34u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 74u + (size_t)ib32);
    const float scale = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, sbyte & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                 float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 98;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
    const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
    const uint32_t aux1 = ld_u32_a2(p + 66u + (size_t)ib32 * 4u);
    const float scale = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
    const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, g1, (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t i0 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
    const uint32_t i1 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
    const uint32_t g0 = iq::c_iq3s_grid[i0];
    const uint32_t g1 = iq::c_iq3s_grid[i1];
    const uint8_t sbyte = __ldg(p + 74u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 106u + (size_t)(ib32 >> 1));
    const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
    const float scale = d * (1.0f + 2.0f * (float)sc4);
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, sbyte & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, g1, (sbyte >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q2_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t packed = __ldg(p + 2u + (size_t)(lane >> 1));
    const int sh = (lane & 1) * 4;
    const int q0 = (int)((packed >> sh) & 3u) - 1;
    const int q1 = (int)((packed >> (sh + 2)) & 3u) - 1;
    DstT* y = dst + b * 64 + lane * 2;
    y[0] = cvt_f32_dst<DstT>(d * (float)q0, fp8_scale);
    y[1] = cvt_f32_dst<DstT>(d * (float)q1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_nvfp4(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 36;
    const int s = lane >> 3;  // sub-block 0..3
    const int j = lane & 7;   // byte 0..7 within sub-block
    const float d = nvfp4_ue4m3_half_dev(__ldg(p + s));
    const uint8_t qb = __ldg(p + 4u + (size_t)(s * 8 + j));
    const int8_t v0 = iq::c_kvalues_mxfp4x2[qb & 0x0Fu];
    const int8_t v1 = iq::c_kvalues_mxfp4x2[qb >> 4];
    DstT* y = dst + b * 64 + s * 16;
    y[j]     = cvt_f32_dst<DstT>(d * (float)v0, fp8_scale);
    y[j + 8] = cvt_f32_dst<DstT>(d * (float)v1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q2k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 84;
    const int ib32 = lane >> 2, l = lane & 3;
    const int n = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p + 80u);
    const float dmin = ld_f16_f32(p + 82u);
    const uint8_t scb = __ldg(p + (size_t)(2 * ib32 + hf));
    const float dl = d * (float)(scb & 0xFu);
    const float ml = dmin * (float)(scb >> 4);
    const uint8_t* qp = p + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t q = (__ldg(qp + k) >> shift) & 3u;
        y[k] = cvt_f32_dst<DstT>(fmaf(dl, (float)q, -ml), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                 float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 66;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint32_t aux0 = ld_u32_a2(p + 2u + (size_t)ib32 * 8u);
    const uint32_t aux1 = ld_u32_a2(p + 6u + (size_t)ib32 * 8u);
    const float scale = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
    const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq4xs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 136;
    const int ib = lane >> 2, l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    const float d = ld_f16_f32(p);
    const uint16_t sh = ld_u16(p + 2u);
    const uint8_t sl_b = __ldg(p + 4u + (size_t)(ib >> 1));
    const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float scale = d * (float)(ls - 32);
    const uint8_t* qp = p + 8u + (size_t)(ib * 16 + sub8 * 8);
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t b = __ldg(qp + k);
        const int8_t v = iq::c_kvalues_iq4nl[hi_nib ? (b >> 4) : (b & 15u)];
        y[k] = cvt_f32_dst<DstT>(scale * (float)v, fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq1s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 50;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint16_t qhv = ld_u16(p + 34u + (size_t)(ib32 * 2));
    const float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
    const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t gidx = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
    const uint64_t gp = iq::c_iq1s_grid[gidx];
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t qv = (int8_t)((gp >> (8 * k)) & 0xFFu);
        y[k] = cvt_f32_dst<DstT>(dl * ((float)qv + delta), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq1m(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 56;
    const int ib = lane >> 2, l = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    const uint16_t sc0 = ld_u16(p + 48u);
    const uint16_t sc1 = ld_u16(p + 50u);
    const uint16_t sc2 = ld_u16(p + 52u);
    const uint16_t sc3 = ld_u16(p + 54u);
    const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                          ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = __half2float(__ushort_as_half(scale_u16));
    const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
    const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
    const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
    const float dl = d * (float)(2 * sc3b + 1);
    const uint8_t qhb = __ldg(p + 32u + (size_t)(2 * ib + hf));
    const uint8_t qsb = __ldg(p + (size_t)(4 * ib + l));
    const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    const uint64_t gp = iq::c_iq1s_grid[gidx];
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t qv = (int8_t)((gp >> (8 * k)) & 0xFFu);
        y[k] = cvt_f32_dst<DstT>(dl * ((float)qv + delta), fp8_scale);
    }
}

// 32-element block dequantizers (2 blocks per warp = 16 lanes/block, 2 outputs/lane).
template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t q = __ldg(p + 2 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)((int)(q & 15u) - 8), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)((int)(q >> 4)  - 8), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4_1(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 20;
    const float d = ld_f16_f32(p);
    const float m = ld_f16_f32(p + 2);
    const uint8_t q = __ldg(p + 4 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(fmaf(d, (float)(q & 15u), m), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(fmaf(d, (float)(q >> 4),  m), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 22;
    const float d = ld_f16_f32(p);
    const uint32_t qh = ld_u32_a2(p + 2);
    const uint8_t q = __ldg(p + 6 + j);
    const int x0 = (int)((q & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
    const int x1 = (int)((q >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)x0, fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)x1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5_1(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 24;
    const float d = ld_f16_f32(p);
    const float m = ld_f16_f32(p + 2);
    const uint32_t qh = ld_u32_a2(p + 4);
    const uint8_t q = __ldg(p + 8 + j);
    const int x0 = (int)((q & 15u) | (((qh >> j) << 4) & 0x10u));
    const int x1 = (int)((q >> 4)  | ((qh >> (j + 12)) & 0x10u));
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(fmaf(d, (float)x0, m), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(fmaf(d, (float)x1, m), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq4nl(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t q = __ldg(p + 2 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_iq4nl[q & 15u], fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_iq4nl[q >> 4],  fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_mxfp4(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 17;
    const float d = e8m0_half_dev(__ldg(p));
    const uint8_t q = __ldg(p + 1 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_mxfp4x2[q & 15u], fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_mxfp4x2[q >> 4],  fp8_scale);
}

// Float source -> DstT tile converters (F32 / F16 / BF16 raw u16).
template <int SRC_KIND, typename DstT>
__global__ void __launch_bounds__(256, 4)
k_dequant_float_src(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t n,
                    float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    if constexpr (SRC_KIND == 0) {
        v = __ldg(reinterpret_cast<const float*>(src) + i);
    } else if constexpr (SRC_KIND == 1) {
        v = __half2float(__ldg(reinterpret_cast<const __half*>(src) + i));
    } else {
        v = kq_bf16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(src) + i));
    }
    dst[i] = cvt_f32_dst<DstT>(v, fp8_scale);
}

// Pre-SM80 safe vectorized & scalar BF16 widening kernels (pure bit-shift FP32 conversions).
__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f16_vec(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t i = idx4 * 4;
    if (i + 3 < n) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(in + i));
        const float f0 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        const float f1 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        const float f2 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        const float f3 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        __half2 h01 = __floats2half2_rn(f0, f1);
        __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 packed;
        memcpy(&packed.x, &h01, 4);
        memcpy(&packed.y, &h23, 4);
        *reinterpret_cast<uint2*>(out + i) = packed;
    } else {
        for (int64_t k = i; k < n; ++k) {
            out[k] = __float2half(kq_bf16_u16_to_f32(__ldg(in + k)));
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f16_scalar(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_u16_to_f32(__ldg(in + i)));
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f32_vec(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t i = idx4 * 4;
    if (i + 3 < n) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(in + i));
        float4 v;
        v.x = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        v.y = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        v.z = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        v.w = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        *reinterpret_cast<float4*>(out + i) = v;
    } else {
        for (int64_t k = i; k < n; ++k) {
            out[k] = kq_bf16_u16_to_f32(__ldg(in + k));
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f32_scalar(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = kq_bf16_u16_to_f32(__ldg(in + i));
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

__global__ void k_kq_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
// ============================================================================
__device__ __forceinline__ void kq_store_q8_block_32(
    float y, int blk, int lane, uint8_t* __restrict__ act_img, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_img)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_img + K)[blk] = d;
        reinterpret_cast<float*>(act_img + K + dsz)[blk] = d * (float)sq;
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                        const uint8_t* const* __restrict__ w1_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        __nv_bfloat16* __restrict__ inter_out,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, L, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_batched_q8(const uint8_t* __restrict__ latent_act_img,
                           const uint8_t* const* __restrict__ w1_ptrs,
                           const int32_t* __restrict__ tok_idx,
                           uint8_t* __restrict__ inter_act_img,
                           int n_tasks, int L, int I,
                           size_t l_cs, size_t l_dsz,
                           size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    if (task >= n_tasks || blockIdx.x * 32 >= I) return;

    __shared__ float s_rel[32];

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * l_cs;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
    warp_dot_dispatch<QT, 1, 4>(wr, L, l_dsz, xc, l_cs, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            s_rel[warp_id * 4 + r] = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale)));
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        kq_store_q8_block_32(s_rel[lane], blockIdx.x, lane, inter_act_img + (size_t)task * i_cs, I, i_dsz);
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                        const uint8_t* const* __restrict__ w2_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        const float* __restrict__ weights,
                        float* __restrict__ latent_accum,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;

    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(I);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, I, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < L) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
        }
    }
}

__global__ void __launch_bounds__(128, 8)
k_gather_act_img(const uint8_t* __restrict__ src_img,
                 const int32_t* __restrict__ tok_ids,
                 uint8_t* __restrict__ dst_img,
                 int n_tasks, size_t col_bytes) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int tok = tok_ids[task];
    const size_t n16 = col_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped(const uint8_t* __restrict__ latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        const int32_t* __restrict__ group_tok_ids,
                        int n_groups,
                        __nv_bfloat16* __restrict__ inter_out,
                        uint8_t* __restrict__ inter_act_img,
                        int L, int I, size_t col_bytes, size_t dsz,
                        size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int g        = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;
    if (g >= n_groups || row_base >= I) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);

    __shared__ uint4 s_xb_u4[512];
    __shared__ float s_rel[8][32];
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const size_t tot_bytes = (size_t)nc * col_bytes;
        const bool use_smem = (tot_bytes <= 8192u) && ((col_bytes & 15u) == 0u);
        const uint8_t* xb_g = nullptr;
        if (use_smem) {
            if (group_tok_ids != nullptr) {
                const int row_u4 = (int)(col_bytes >> 4);
                const int n_u4 = nc * row_u4;
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    const int j = idx / row_u4;
                    const int u = idx - j * row_u4;
                    const int tok = __ldg(group_tok_ids + grp.tok_offset + off + j);
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * col_bytes);
                    s_xb_u4[idx] = __ldg(src_u4 + u);
                }
            } else {
                xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
                const int n_u4 = (int)(tot_bytes >> 4);
                const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    s_xb_u4[idx] = __ldg(src_u4 + idx);
                }
            }
            __syncthreads();
        } else {
            xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
        }

        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row_base + ri * 8 + warp_id;
            if (row < I) {
                const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                if (use_smem) {
                    warp_dot_dispatch<QT, 8, 1, true>(wr, L, dsz, s_xb, col_bytes, nc, lane, acc);
                } else {
                    warp_dot_dispatch<QT, 8, 1, false>(wr, L, dsz, xb_g, col_bytes, nc, lane, acc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        float s = kq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            __nv_bfloat16 ob = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
                            if (fuse_q8) {
                                s_rel[j][ri * 8 + warp_id] = kq_bf16_to_f32(ob);
                            } else {
                                inter_out[(int64_t)(grp.tok_offset + off + j) * I + row] = ob;
                            }
                        }
                    }
                }
            }
        }
        if (fuse_q8) {
            __syncthreads();
            if (warp_id < nc) {
                const int task = grp.tok_offset + off + warp_id;
                kq_store_q8_block_32(s_rel[warp_id][lane], blockIdx.x, lane,
                                     inter_act_img + (size_t)task * i_cs, I, i_dsz);
            }
            __syncthreads();
        } else if (use_smem) {
            __syncthreads();
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I, size_t col_bytes, size_t dsz) {
    const int g       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (g >= n_groups) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

    __shared__ uint4 s_tile_u4[640];
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < I; k0 += 1024) {
            const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
            const int q_u4 = k_tile >> 4;
            const int d_f  = k_tile >> 5;
            const size_t tile_dsz = 128u;
            const size_t tile_cs  = 1280u;

            const int tot_q_u4 = nc * q_u4;
            for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
                const int j = idx / q_u4;
                const int u = idx - j * q_u4;
                const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * col_bytes + k0);
                reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
            }
            const int tot_df = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
                const int j = idx / d_f;
                const int f = idx - j * d_f;
                const uint8_t* xc = xb_g + (size_t)j * col_bytes;
                const int blk_off = (k0 >> 5) + f;
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile + tile_dsz)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I + dsz) + blk_off);
            }
            __syncthreads();

            if (row < L) {
                const uint8_t* wr[1] = { row_base_ptr + kq_row_bytes_ct<QT>(k0) };
                warp_dot_dispatch<QT, 8, 1, true>(wr, k_tile, tile_dsz, s_tile, tile_cs, nc, lane, acc);
            }
            __syncthreads();
        }

        if (row < L) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < nc) {
                    float s = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off + j;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT, typename OutT>
void launch_kquant_gemv_t(const uint8_t* W, const uint8_t* act_img, OutT* C,
                          int M, int N, int K, cudaStream_t stream) {
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 1024) {
            const int blocks = (N + 7) / 8;
            k_kquant_gemv<QT, 1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        } else {
            const int blocks = (N + 1) / 2;
            k_kquant_gemv<QT, 1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        }
    } else if (M <= 4) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    }
}

template <typename DstT>
bool launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems,
                      cudaStream_t stream, float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    if (total_elems <= 0) return true;
    switch (qt) {
        case NcQuantType::F32:
            k_dequant_float_src<0, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::F16:
            k_dequant_float_src<1, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::BF16:
            k_dequant_float_src<2, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::Q8_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q8_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q4_0<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_1: {
            int64_t nb = total_elems / 32;
            k_dequant_q4_1<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q5_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q5_0<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q5_1: {
            int64_t nb = total_elems / 32;
            k_dequant_q5_1<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::IQ4_NL: {
            int64_t nb = total_elems / 32;
            k_dequant_iq4nl<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::MXFP4_BLK: {
            int64_t nb = total_elems / 32;
            k_dequant_mxfp4<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q2_0: {
            int64_t nb = total_elems / 64;
            k_dequant_q2_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::NVFP4: {
            int64_t nb = total_elems / 64;
            k_dequant_nvfp4<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q2_K:
        case NcQuantType::IQ2_XXS:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S:
        case NcQuantType::IQ4_XS:
        case NcQuantType::IQ1_S:
        case NcQuantType::IQ1_M: {
            int64_t nsb = total_elems / 256;
            int blocks = (int)((nsb + 3) / 4);
            if (qt == NcQuantType::Q4_K)         k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q6_K)    k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q5_K)    k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q3_K)    k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q2_K)    k_dequant_q2k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_XXS) k_dequant_iq2xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_XS)  k_dequant_iq2xs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_S)   k_dequant_iq2s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ3_XXS) k_dequant_iq3xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ3_S)   k_dequant_iq3s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ4_XS)  k_dequant_iq4xs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ1_S)   k_dequant_iq1s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else                                 k_dequant_iq1m<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        default:
            std::fprintf(stderr, "[nc] ERROR: launch_dequant_t unsupported NcQuantType=%d\n", static_cast<int>(qt));
            return false;
    }
}

bool nc_dequant_t_supports(NcQuantType qt) {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:
        case NcQuantType::Q4_0:
        case NcQuantType::Q4_1:
        case NcQuantType::Q5_0:
        case NcQuantType::Q5_1:
        case NcQuantType::Q8_0:
        case NcQuantType::IQ4_NL:
        case NcQuantType::MXFP4_BLK:
        case NcQuantType::NVFP4:
        case NcQuantType::Q2_0:
        case NcQuantType::Q4_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q2_K:
        case NcQuantType::IQ2_XXS:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S:
        case NcQuantType::IQ4_XS:
        case NcQuantType::IQ1_S:
        case NcQuantType::IQ1_M:
            return true;
        default:
            return false;
    }
}

template <typename OutT>
bool launch_kquant_gemv_any(NcQuantType qt, const uint8_t* W, const uint8_t* act_img, OutT* C,
                            int M, int N, int K, cudaStream_t stream) {
    switch (qt) {
        case NcQuantType::Q4_K:      launch_kquant_gemv_t<NcQuantType::Q4_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q6_K:      launch_kquant_gemv_t<NcQuantType::Q6_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_K:      launch_kquant_gemv_t<NcQuantType::Q5_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q3_K:      launch_kquant_gemv_t<NcQuantType::Q3_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q8_0:      launch_kquant_gemv_t<NcQuantType::Q8_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q2_K:      launch_kquant_gemv_t<NcQuantType::Q2_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_XXS:   launch_kquant_gemv_t<NcQuantType::IQ2_XXS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_XS:    launch_kquant_gemv_t<NcQuantType::IQ2_XS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ3_XXS:   launch_kquant_gemv_t<NcQuantType::IQ3_XXS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_S:     launch_kquant_gemv_t<NcQuantType::IQ2_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ3_S:     launch_kquant_gemv_t<NcQuantType::IQ3_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ4_NL:    launch_kquant_gemv_t<NcQuantType::IQ4_NL, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::MXFP4_BLK: launch_kquant_gemv_t<NcQuantType::MXFP4_BLK, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ4_XS:    launch_kquant_gemv_t<NcQuantType::IQ4_XS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ1_S:     launch_kquant_gemv_t<NcQuantType::IQ1_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ1_M:     launch_kquant_gemv_t<NcQuantType::IQ1_M, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q4_0:      launch_kquant_gemv_t<NcQuantType::Q4_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q4_1:      launch_kquant_gemv_t<NcQuantType::Q4_1, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_0:      launch_kquant_gemv_t<NcQuantType::Q5_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_1:      launch_kquant_gemv_t<NcQuantType::Q5_1, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q2_0:      launch_kquant_gemv_t<NcQuantType::Q2_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::NVFP4:     launch_kquant_gemv_t<NcQuantType::NVFP4, OutT>(W, act_img, C, M, N, K, stream); return true;
        default:
            std::fprintf(stderr, "[nc] ERROR: launch_kquant_gemv_any unsupported NcQuantType=%d\n", static_cast<int>(qt));
            return false;
    }
}

__global__ void k_kq_bf16_to_q8_1_blk(const __nv_bfloat16* __restrict__ x,
                                      Q81Block* __restrict__ out,
                                      int total_blks) {
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= total_blks) return;
    const float v = kq_bf16_to_f32(x[(size_t)b * 32 + lane]);
    float amax = fabsf(v);
    float sum = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = q81_finite_clamp(amax / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    out[b].qs[lane] = (int8_t)q;
    if (lane == 0) out[b].ds = __floats2half2_rn(d, q81_finite_clamp(sum));
}

}  // namespace detail
using namespace detail;
// ============================================================================

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_fp8(NcQuantType qt, const uint8_t* src, __nv_fp8_e4m3* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_fp8_e4m3>(qt, src, dst, total_elems, stream, 32.0f, nullptr);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<float>(qt, src, dst, total_elems, stream);
}

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
            : (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            float* c_f32 = a_f32 + (int64_t)M * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f16_to_f32");
            k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* c_f16 = a_f16 + (int64_t)M * K;
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "nc_kquant_linear f16");
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        float* c_f32 = a_f32 + (int64_t)M * K;
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
        return;
    }

    if (M > 6 && !nc_dequant_t_supports(W.qtype)) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        const size_t cs = nc_act_img_col_bytes(K);
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_kquant_gemv_any<__nv_bfloat16>(W.qtype, W.raw, img + (size_t)m * cs,
                                                  C + (int64_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        launch_kquant_gemv_any<__nv_bfloat16>(W.qtype, W.raw, img, C, M, N, K, stream);
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
                   : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N)));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f32");
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "nc_kquant_linear q_f16");
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
            : (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f16_to_f32");
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "nc_kquant_linear_f32 f16");
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }

    if (M > 6 && !nc_dequant_t_supports(W.qtype)) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        const size_t cs = nc_act_img_col_bytes(K);
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_kquant_gemv_any<float>(W.qtype, W.raw, img + (size_t)m * cs,
                                          C + (int64_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        launch_kquant_gemv_any<float>(W.qtype, W.raw, img, C, M, N, K, stream);
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    if (nc_device_sm_version(dev) >= 75 && M >= 7 && M <= 16 && (K & 255) == 0 && deq_scratch != nullptr) {
        int qid = -1;
        switch (W.qtype) {
            case NcQuantType::Q8_0:    qid = 8;  break;
            case NcQuantType::Q2_K:    qid = 10; break;
            case NcQuantType::Q3_K:    qid = 11; break;
            case NcQuantType::Q4_K:    qid = 12; break;
            case NcQuantType::Q5_K:    qid = 13; break;
            case NcQuantType::Q6_K:    qid = 14; break;
            case NcQuantType::IQ2_XXS: qid = 16; break;
            case NcQuantType::IQ2_XS:  qid = 17; break;
            case NcQuantType::IQ3_XXS: qid = 18; break;
            case NcQuantType::IQ1_S:   qid = 19; break;
            case NcQuantType::IQ3_S:   qid = 21; break;
            case NcQuantType::IQ2_S:   qid = 22; break;
            case NcQuantType::IQ4_XS:  qid = 23; break;
            case NcQuantType::IQ1_M:   qid = 29; break;
            case NcQuantType::NVFP4:   qid = 40; break;
            case NcQuantType::Q2_0:    qid = 42; break;
            default: qid = -1; break;
        }
        if (qid >= 0) {
            const int total_blks = M * (K >> 5);
            auto* q8_buf = reinterpret_cast<Q81Block*>(deq_scratch);
            k_kq_bf16_to_q8_1_blk<<<(total_blks + 3) / 4, 128, 0, stream>>>(A, q8_buf, total_blks);
            if (strata::glimmer::tc16::glimmer_tc16_dispatch(qid, W.raw, q8_buf, C, K, N, M, 0, stream)) {
                return;
            }
        }
    }
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
                   : ((size_t)N * (size_t)K + (size_t)M * (size_t)K));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear_f32 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "nc_kquant_linear_f32 q_f16");
    }
}

#define NC_DISPATCH_MOE_SWITCH(QT_, ...) \
    switch (QT_) { \
        case NcQuantType::Q4_K:      { constexpr NcQuantType kQT = NcQuantType::Q4_K;      __VA_ARGS__; } break; \
        case NcQuantType::Q6_K:      { constexpr NcQuantType kQT = NcQuantType::Q6_K;      __VA_ARGS__; } break; \
        case NcQuantType::Q5_K:      { constexpr NcQuantType kQT = NcQuantType::Q5_K;      __VA_ARGS__; } break; \
        case NcQuantType::Q3_K:      { constexpr NcQuantType kQT = NcQuantType::Q3_K;      __VA_ARGS__; } break; \
        case NcQuantType::Q8_0:      { constexpr NcQuantType kQT = NcQuantType::Q8_0;      __VA_ARGS__; } break; \
        case NcQuantType::IQ2_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ2_XXS;   __VA_ARGS__; } break; \
        case NcQuantType::IQ2_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ2_XS;    __VA_ARGS__; } break; \
        case NcQuantType::IQ3_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ3_XXS;   __VA_ARGS__; } break; \
        case NcQuantType::Q2_K:      { constexpr NcQuantType kQT = NcQuantType::Q2_K;      __VA_ARGS__; } break; \
        case NcQuantType::IQ2_S:     { constexpr NcQuantType kQT = NcQuantType::IQ2_S;     __VA_ARGS__; } break; \
        case NcQuantType::IQ3_S:     { constexpr NcQuantType kQT = NcQuantType::IQ3_S;     __VA_ARGS__; } break; \
        case NcQuantType::IQ4_NL:    { constexpr NcQuantType kQT = NcQuantType::IQ4_NL;    __VA_ARGS__; } break; \
        case NcQuantType::MXFP4_BLK: { constexpr NcQuantType kQT = NcQuantType::MXFP4_BLK; __VA_ARGS__; } break; \
        case NcQuantType::IQ4_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ4_XS;    __VA_ARGS__; } break; \
        case NcQuantType::IQ1_S:     { constexpr NcQuantType kQT = NcQuantType::IQ1_S;     __VA_ARGS__; } break; \
        case NcQuantType::IQ1_M:     { constexpr NcQuantType kQT = NcQuantType::IQ1_M;     __VA_ARGS__; } break; \
        case NcQuantType::Q4_0:      { constexpr NcQuantType kQT = NcQuantType::Q4_0;      __VA_ARGS__; } break; \
        case NcQuantType::Q4_1:      { constexpr NcQuantType kQT = NcQuantType::Q4_1;      __VA_ARGS__; } break; \
        case NcQuantType::Q5_0:      { constexpr NcQuantType kQT = NcQuantType::Q5_0;      __VA_ARGS__; } break; \
        case NcQuantType::Q5_1:      { constexpr NcQuantType kQT = NcQuantType::Q5_1;      __VA_ARGS__; } break; \
        case NcQuantType::Q2_0:      { constexpr NcQuantType kQT = NcQuantType::Q2_0;      __VA_ARGS__; } break; \
        case NcQuantType::NVFP4:     { constexpr NcQuantType kQT = NcQuantType::NVFP4;     __VA_ARGS__; } break; \
        default: std::fprintf(stderr, "[nc] ERROR: unsupported MoE NcQuantType=%d\n", static_cast<int>(QT_)); break; \
    }

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;

    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        if (latent_in != nullptr) {
            nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        }
        lat_img = latent_act_scratch;
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    if ((inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_tasks);
        NC_DISPATCH_MOE_SWITCH(w1_qt,
            k_kquant_moe_w1_batched_q8<kQT><<<g1, 256, 0, stream>>>(
                lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim,
                l_cs, l_dsz, i_cs, i_dsz, clamp_scale));
    } else {
        dim3 g1((inter_dim + 7) / 8, n_tasks);
        NC_DISPATCH_MOE_SWITCH(w1_qt,
            k_kquant_moe_w1_batched<kQT, 2><<<g1, 128, 0, stream>>>(
                lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim,
                l_cs, l_dsz, clamp_scale));
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_tasks);
    NC_DISPATCH_MOE_SWITCH(w2_qt,
        k_kquant_moe_w2_batched<kQT, 2><<<g2, 128, 0, stream>>>(
            inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim,
            i_cs, i_dsz));
}

namespace {

constexpr int KQTC_BM = 64, KQTC_BN = 64, KQTC_KT = 128, KQTC_LD = KQTC_KT + 16;

__host__ __device__ constexpr bool kq_tc_type(NcQuantType qt) {
    return qt == NcQuantType::MXFP4_BLK || qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS ||
           qt == NcQuantType::IQ3_XXS || qt == NcQuantType::IQ4_NL || qt == NcQuantType::IQ4_XS ||
           qt == NcQuantType::Q8_0;
}

__device__ __forceinline__ uint2 kqtc_sign_bytes(uint32_t s) {
    const uint32_t lo = ((( s       & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    const uint32_t hi = ((((s >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return make_uint2(lo, hi);
}
__device__ __forceinline__ uint32_t kqtc_apply_sign(uint32_t g, uint32_t m) { return __vsub4(g ^ m, m); }

__device__ __forceinline__ float kqtc_e8m0_half(uint8_t e) {
    return e < 2 ? (e ? 0x1p-127f : 0.0f) : __uint_as_float((uint32_t)(e - 1) << 23);
}

template <NcQuantType QT>
__device__ __forceinline__ void kqtc_decode32(const uint8_t* __restrict__ row, int blk, uint32_t (&out)[8],
                                              float& s_lo, float& s_hi) {
    if constexpr (QT == NcQuantType::MXFP4_BLK) {
        const uint8_t* p = row + (size_t)blk * 17u;
        s_lo = s_hi = kqtc_e8m0_half(p[0]);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)p[1 + 4 * w] | ((uint32_t)p[2 + 4 * w] << 8) |
                               ((uint32_t)p[3 + 4 * w] << 16) | ((uint32_t)p[4 + 4 * w] << 24);
            out[w]     = kq_unpack_e2m1x2_4(q, false);
            out[4 + w] = kq_unpack_e2m1x2_4(q, true);
        }
    } else if constexpr (QT == NcQuantType::IQ4_NL) {
        const uint8_t* p = row + (size_t)blk * 18u;
        s_lo = s_hi = ld_f16_f32(p);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)p[2 + 4 * w] | ((uint32_t)p[3 + 4 * w] << 8) |
                               ((uint32_t)p[4 + 4 * w] << 16) | ((uint32_t)p[5 + 4 * w] << 24);
            out[w]     = kq_unpack_iq4nl_4(q, false);
            out[4 + w] = kq_unpack_iq4nl_4(q, true);
        }
    } else if constexpr (QT == NcQuantType::IQ4_XS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 136u;
        const float d = ld_f16_f32(p);
        const uint16_t sh = ld_u16(p + 2);
        const int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        s_lo = s_hi = d * (float)(ls - 32);
        const uint8_t* qs = p + 8 + ib * 16;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)qs[4 * w] | ((uint32_t)qs[4 * w + 1] << 8) |
                               ((uint32_t)qs[4 * w + 2] << 16) | ((uint32_t)qs[4 * w + 3] << 24);
            out[w]     = kq_unpack_iq4nl_4(q, false);
            out[4 + w] = kq_unpack_iq4nl_4(q, true);
        }
    } else if constexpr (QT == NcQuantType::Q8_0) {
        const uint8_t* p = row + (size_t)blk * 34u;
        s_lo = s_hi = ld_f16_f32(p);
        #pragma unroll
        for (int w = 0; w < 8; ++w) out[w] = (uint32_t)ld_u16(p + 2 + 4 * w) | ((uint32_t)ld_u16(p + 4 + 4 * w) << 16);
    } else if constexpr (QT == NcQuantType::IQ2_XXS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 66u;
        const uint8_t* q = p + 2 + ib * 8;
        const uint32_t aux1 = (uint32_t)ld_u16(q + 4) | ((uint32_t)ld_u16(q + 6) << 16);
        s_lo = s_hi = ld_f16_f32(p) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq::c_iq2xxs_grid[q[l]];
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u]);
            out[2 * l]     = kqtc_apply_sign((uint32_t)g, m.x);
            out[2 * l + 1] = kqtc_apply_sign((uint32_t)(g >> 32), m.y);
        }
    } else if constexpr (QT == NcQuantType::IQ2_XS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 74u;
        const float d = ld_f16_f32(p) * 0.25f;
        const uint8_t sc = p[66 + ib];
        s_lo = d * (0.5f + (float)(sc & 15u));
        s_hi = d * (0.5f + (float)(sc >> 4));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = ld_u16(p + 2 + ib * 8 + 2 * l);
            const uint64_t g = iq::c_iq2xs_grid[q16 & 511u];
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[q16 >> 9]);
            out[2 * l]     = kqtc_apply_sign((uint32_t)g, m.x);
            out[2 * l + 1] = kqtc_apply_sign((uint32_t)(g >> 32), m.y);
        }
    } else {  // IQ3_XXS
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 98u;
        const uint8_t* q = p + 2 + ib * 8;
        const uint32_t aux1 = (uint32_t)ld_u16(p + 66 + ib * 4) | ((uint32_t)ld_u16(p + 68 + ib * 4) << 16);
        s_lo = s_hi = ld_f16_f32(p) * (0.5f + (float)(aux1 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u]);
            out[2 * l]     = kqtc_apply_sign(iq::c_iq3xxs_grid[q[2 * l]], m.x);
            out[2 * l + 1] = kqtc_apply_sign(iq::c_iq3xxs_grid[q[2 * l + 1]], m.y);
        }
    }
}

__device__ __forceinline__ void kqtc_mma_s8_m16n8k16(int32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    strata::glimmer::tc16::mma_s8_m16n8k16(c, a0, a1, b);
}

struct KqTcSmem {
    int8_t w[KQTC_BM][KQTC_LD];
    int8_t x[KQTC_BN][KQTC_LD];
    float  ws[KQTC_BM][KQTC_KT / 16];
    float  xd[KQTC_BN][KQTC_KT / 32];
};

template <NcQuantType QT, class TokCol>
__device__ __forceinline__ void kqtc_gemm_tile(KqTcSmem& sm, const uint8_t* __restrict__ wbase, size_t rb,
                                               int row0, int M, int K, size_t dsz, int nc, const TokCol& tok_col,
                                               float (&acc)[4][4]) {
    (void)dsz;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KQTC_KT) {
        const int kt = min(KQTC_KT, K - k0);
        __syncthreads();
        for (int u = tid; u < KQTC_BM * (kt >> 5); u += blockDim.x) {
            const int r = u / (kt >> 5), b = u - r * (kt >> 5);
            uint32_t v[8];
            float slo = 0.0f, shi = 0.0f;
            if (row0 + r < M) {
                kqtc_decode32<QT>(wbase + (size_t)(row0 + r) * rb, (k0 >> 5) + b, v, slo, shi);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) v[w] = 0u;
            }
            uint4* dst = reinterpret_cast<uint4*>(&sm.w[r][b * 32]);
            dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
            dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
            sm.ws[r][2 * b] = slo;
            sm.ws[r][2 * b + 1] = shi;
        }
        const int ch = kt >> 4;
        for (int u = tid; u < KQTC_BN * ch; u += blockDim.x) {
            const int j = u / ch, c = u - j * ch;
            const uint8_t* col = (j < nc) ? tok_col(j) : nullptr;
            reinterpret_cast<uint4*>(&sm.x[j][0])[c] =
                col ? __ldg(reinterpret_cast<const uint4*>(col + k0) + c) : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < KQTC_BN * (kt >> 5); u += blockDim.x) {
            const int j = u / (kt >> 5), b = u - j * (kt >> 5);
            const uint8_t* col = (j < nc) ? tok_col(j) : nullptr;
            sm.xd[j][b] = col ? __ldg(reinterpret_cast<const float*>(col + K) + (k0 >> 5) + b) : 0.0f;
        }
        __syncthreads();

        const int ra = wr * 16 + gid;
        #pragma unroll 2
        for (int k16 = 0; k16 < (kt >> 4); ++k16) {
            const int kk = k16 * 16 + tig * 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.w[ra][kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.w[ra + 8][kk]);
            const float w0 = sm.ws[ra][k16], w1 = sm.ws[ra + 8][k16];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tb = wc * 32 + nt * 8;
                const uint32_t bb = *reinterpret_cast<const uint32_t*>(&sm.x[tb + gid][kk]);
                int32_t c[4] = {0, 0, 0, 0};
                kqtc_mma_s8_m16n8k16(c, a0, a1, bb);
                const float x0 = sm.xd[tb + tig * 2][k16 >> 1], x1 = sm.xd[tb + tig * 2 + 1][k16 >> 1];
                acc[nt][0] = fmaf((float)c[0], w0 * x0, acc[nt][0]);
                acc[nt][1] = fmaf((float)c[1], w0 * x1, acc[nt][1]);
                acc[nt][2] = fmaf((float)c[2], w1 * x0, acc[nt][2]);
                acc[nt][3] = fmaf((float)c[3], w1 * x1, acc[nt][3]);
            }
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped_tc(const uint8_t* __restrict__ latent_img, const GpuExpertGroup* __restrict__ groups,
                           const int32_t* __restrict__ group_tok_ids, int n_groups,
                           __nv_bfloat16* __restrict__ inter_out, uint8_t* __restrict__ inter_act_img,
                           int L, int I, size_t col_bytes, size_t dsz, size_t i_cs, size_t i_dsz, float clamp_scale) {
    __shared__ __align__(16) KqTcSmem sm;
    const int g = blockIdx.y, row0 = blockIdx.x * KQTC_BM;
    if (g >= n_groups || row0 >= I) return;
    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    float (*s_out)[KQTC_BM + 1] = reinterpret_cast<float (*)[KQTC_BM + 1]>(&sm);
    static_assert(sizeof(KqTcSmem) >= sizeof(float) * KQTC_BN * (KQTC_BM + 1), "epilogue staging fits");

    for (int off = 0; off < grp.count; off += KQTC_BN) {
        const int nc = min(KQTC_BN, grp.count - off);
        auto tok_col = [&](int j) -> const uint8_t* {
            const int t = group_tok_ids ? __ldg(group_tok_ids + grp.tok_offset + off + j) : (grp.tok_offset + off + j);
            return latent_img + (size_t)t * col_bytes;
        };
        float acc[4][4];
        kqtc_gemm_tile<QT>(sm, grp.w1_packed, rb, row0, I, L, dsz, nc, tok_col, acc);
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int r = wr * 16 + gid, t = wc * 32 + nt * 8 + tig * 2;
            s_out[t][r]         = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][0], clamp_scale)));
            s_out[t + 1][r]     = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][1], clamp_scale)));
            s_out[t][r + 8]     = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][2], clamp_scale)));
            s_out[t + 1][r + 8] = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][3], clamp_scale)));
        }
        __syncthreads();
        if (fuse_q8) {
            for (int u = warp; u < nc * (KQTC_BM / 32); u += 8) {
                const int j = u >> 1, half = u & 1;
                if (row0 + half * 32 >= I) continue;
                kq_store_q8_block_32(s_out[j][half * 32 + lane], (row0 >> 5) + half, lane,
                                     inter_act_img + (size_t)(grp.tok_offset + off + j) * i_cs, I, i_dsz);
            }
        } else {
            for (int u = threadIdx.x; u < nc * KQTC_BM; u += blockDim.x) {
                const int j = u / KQTC_BM, r = u - j * KQTC_BM;
                if (row0 + r < I) inter_out[(int64_t)(grp.tok_offset + off + j) * I + row0 + r] = kq_f32_to_bf16(s_out[j][r]);
            }
        }
        __syncthreads();
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped_tc(const uint8_t* __restrict__ inter_act_img, const GpuExpertGroup* __restrict__ groups,
                           int n_groups, const int32_t* __restrict__ group_tok_ids,
                           const float* __restrict__ group_weights, float* __restrict__ latent_accum,
                           int L, int I, size_t col_bytes, size_t dsz) {
    __shared__ __align__(16) KqTcSmem sm;
    const int g = blockIdx.y, row0 = blockIdx.x * KQTC_BM;
    if (g >= n_groups || row0 >= L) return;
    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    for (int off = 0; off < grp.count; off += KQTC_BN) {
        const int nc = min(KQTC_BN, grp.count - off);
        auto tok_col = [&](int j) -> const uint8_t* {
            return inter_act_img + (size_t)(grp.tok_offset + off + j) * col_bytes;
        };
        float acc[4][4];
        kqtc_gemm_tile<QT>(sm, grp.w2_packed, rb, row0, L, I, dsz, nc, tok_col, acc);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row0 + wr * 16 + gid + ((i & 2) ? 8 : 0);
                const int j = wc * 32 + nt * 8 + tig * 2 + (i & 1);
                if (j < nc && r < L) {
                    const int task = grp.tok_offset + off + j;
                    atomicAdd(&latent_accum[(int64_t)__ldg(group_tok_ids + task) * L + r], __ldg(group_weights + task) * acc[nt][i]);
                }
            }
        }
    }
}

}  // namespace

bool nc_kquant_grouped_tc_supported(NcQuantType w1_qt, NcQuantType w2_qt, int latent_dim, int inter_dim) {
#if defined(STRATA_USE_HIP)
    (void)w1_qt; (void)w2_qt; (void)latent_dim; (void)inter_dim;
    return false;
#else
    return kq_tc_type(w1_qt) && kq_tc_type(w2_qt) && (latent_dim & 31) == 0 && (inter_dim & 31) == 0;
#endif
}

#define NC_KQTC_SWITCH(QT_, KERNEL, GRID, STREAM, ...) \
    switch (QT_) { \
        case NcQuantType::MXFP4_BLK: KERNEL<NcQuantType::MXFP4_BLK><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ2_XXS: KERNEL<NcQuantType::IQ2_XXS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ2_XS: KERNEL<NcQuantType::IQ2_XS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ3_XXS: KERNEL<NcQuantType::IQ3_XXS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ4_NL: KERNEL<NcQuantType::IQ4_NL><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ4_XS: KERNEL<NcQuantType::IQ4_XS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::Q8_0: KERNEL<NcQuantType::Q8_0><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        default: break; \
    }

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    use_tc = use_tc && nc_kquant_grouped_tc_supported(w1_qt, w2_qt, latent_dim, inter_dim);

    if (latent_in != nullptr) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const bool direct_gather = ((size_t)8 * l_cs <= 8192u) && ((l_cs & 15u) == 0u);
    const uint8_t* w1_lat_img = direct_gather ? latent_act_scratch : grouped_latent_scratch;
    const int32_t* w1_tok_ids = direct_gather ? d_group_tok_ids : nullptr;
    if (!direct_gather) {
        dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
        k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);
    }

    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    uint8_t* fused_i_q8 = ((inter_dim & 31) == 0) ? inter_act_scratch : nullptr;

    if (use_tc) {
        const dim3 t1((unsigned)((inter_dim + KQTC_BM - 1) / KQTC_BM), (unsigned)n_groups);
        NC_KQTC_SWITCH(w1_qt, k_kquant_moe_w1_grouped_tc, t1, stream, w1_lat_img, d_groups, w1_tok_ids, n_groups,
            inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale)
        if (!fused_i_q8) nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
        const dim3 t2((unsigned)((latent_dim + KQTC_BM - 1) / KQTC_BM), (unsigned)n_groups);
        NC_KQTC_SWITCH(w2_qt, k_kquant_moe_w2_grouped_tc, t2, stream, inter_act_scratch, d_groups, n_groups,
            d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz)
        return;
    }

    dim3 g1((inter_dim + 31) / 32, n_groups);
    NC_DISPATCH_MOE_SWITCH(w1_qt,
        k_kquant_moe_w1_grouped<kQT><<<g1, 256, 0, stream>>>(
            w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8,
            latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale));

    if (!fused_i_q8) {
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_groups);
    NC_DISPATCH_MOE_SWITCH(w2_qt,
        k_kquant_moe_w2_grouped<kQT><<<g2, 256, 0, stream>>>(
            inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim, i_cs, i_dsz));
}

#undef NC_DISPATCH_MOE_SWITCH

}  // namespace strata::nemochonk

// ============================================================================
// New Cleanroom Glimmer Public APIs (Direct Q8_1 GEMV, SwiGLU FFN, Tiled Prefill)
// ============================================================================
namespace strata::glimmer {

using strata::nemochonk::NcQuantType;
using strata::nemochonk::nc_qtype_from_gguf;
using strata::nemochonk::glimmer_qtype_row_bytes;

void glimmer_quantize_q8_1(const float* x_f32, void* x_q8_1, int K, int T, cudaStream_t stream) {
    if (!x_f32 || !x_q8_1 || K <= 0 || T <= 0) return;
    const int64_t n_total = static_cast<int64_t>(K) * static_cast<int64_t>(T);
    const int64_t n_blocks = (n_total + 255) / 256;
    if (n_total <= 0 || n_blocks <= 0 || n_blocks > static_cast<int64_t>(INT_MAX)) {
        throw std::overflow_error("glimmer_quantize_q8_1 activation count overflow");
    }
    const unsigned blocks = static_cast<unsigned>(n_blocks);
    strata::glimmer::pdl::launch(
        strata::nemochonk::detail::k_glimmer_quantize_q8_1,
        dim3(blocks), dim3(256), 0, stream,
        x_f32, static_cast<strata::glimmer::tc16::Q81Block*>(x_q8_1), n_total);
}

#define GLIMMER_Q81_DISPATCH(QT_, ...) \
    do { \
        switch (QT_) { \
            case NcQuantType::Q4_0:      { constexpr NcQuantType kQT = NcQuantType::Q4_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q4_1:      { constexpr NcQuantType kQT = NcQuantType::Q4_1;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_0:      { constexpr NcQuantType kQT = NcQuantType::Q5_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_1:      { constexpr NcQuantType kQT = NcQuantType::Q5_1;      __VA_ARGS__; break; } \
            case NcQuantType::Q8_0:      { constexpr NcQuantType kQT = NcQuantType::Q8_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q2_K:      { constexpr NcQuantType kQT = NcQuantType::Q2_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q3_K:      { constexpr NcQuantType kQT = NcQuantType::Q3_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q4_K:      { constexpr NcQuantType kQT = NcQuantType::Q4_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_K:      { constexpr NcQuantType kQT = NcQuantType::Q5_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q6_K:      { constexpr NcQuantType kQT = NcQuantType::Q6_K;      __VA_ARGS__; break; } \
            case NcQuantType::IQ2_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ2_XXS;   __VA_ARGS__; break; } \
            case NcQuantType::IQ2_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ2_XS;    __VA_ARGS__; break; } \
            case NcQuantType::IQ3_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ3_XXS;   __VA_ARGS__; break; } \
            case NcQuantType::IQ1_S:     { constexpr NcQuantType kQT = NcQuantType::IQ1_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ4_NL:    { constexpr NcQuantType kQT = NcQuantType::IQ4_NL;    __VA_ARGS__; break; } \
            case NcQuantType::IQ3_S:     { constexpr NcQuantType kQT = NcQuantType::IQ3_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ2_S:     { constexpr NcQuantType kQT = NcQuantType::IQ2_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ4_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ4_XS;    __VA_ARGS__; break; } \
            case NcQuantType::IQ1_M:     { constexpr NcQuantType kQT = NcQuantType::IQ1_M;     __VA_ARGS__; break; } \
            case NcQuantType::MXFP4_BLK: { constexpr NcQuantType kQT = NcQuantType::MXFP4_BLK; __VA_ARGS__; break; } \
            case NcQuantType::NVFP4:     { constexpr NcQuantType kQT = NcQuantType::NVFP4;     __VA_ARGS__; break; } \
            case NcQuantType::Q2_0:      { constexpr NcQuantType kQT = NcQuantType::Q2_0;      __VA_ARGS__; break; } \
            default: return false; \
        } \
    } while (0)

bool glimmer_gemv_q8_1(int qtype, const void* W, const void* X_q8_1, float* Y_f32,
                       int K, int N, int T, cudaStream_t stream) {
    if (!W || !X_q8_1 || !Y_f32 || K <= 0 || N <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: invalid args qtype=%d K=%d N=%d T=%d\n", qtype, K, N, T);
        return false;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    if (rb == 0 || qtype == 0 || qtype == 1 || qtype == 30) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: unsupported qtype=%d or unaligned K=%d\n", qtype, K);
        return false;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: unknown qtype=%d\n", qtype);
        return false;
    }
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const strata::glimmer::tc16::Q81Block*>(X_q8_1);
    GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(w, x, Y_f32, T, N, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_ffn_swiglu_q8_1(int qtype_gate, const void* W_gate,
                                  int qtype_up, const void* W_up,
                                  const void* X_q8_1, float* Y_act,
                                  int K, int N, int T, cudaStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !Y_act || K <= 0 || N <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][swiglu] ERROR: invalid args qg=%d qu=%d K=%d N=%d T=%d\n",
                     qtype_gate, qtype_up, K, N, T);
        return false;
    }
    const size_t rbg = glimmer_qtype_row_bytes(qtype_gate, K);
    const size_t rbu = glimmer_qtype_row_bytes(qtype_up, K);
    if (rbg == 0 || rbu == 0 || qtype_gate == 0 || qtype_gate == 1 || qtype_gate == 30 ||
        qtype_up == 0 || qtype_up == 1 || qtype_up == 30) {
        std::fprintf(stderr, "[glimmer][swiglu] ERROR: unsupported qtypes qg=%d qu=%d (K=%d)\n",
                     qtype_gate, qtype_up, K);
        return false;
    }
    NcQuantType qtg = NcQuantType::UNKNOWN, qtu = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg) ||
        !nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu)) {
        return false;
    }
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);
    const auto* x  = static_cast<const strata::glimmer::tc16::Q81Block*>(X_q8_1);

    // Homogeneous fast path: single launch reads X_q8_1 once with dual-row weight MLP.
    if (qtg == qtu) {
        GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_ffn_homo_t<kQT>(wg, wu, x, Y_act, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }

    // Specialized 2-launch mixed-QT GSQ-RCO path (zero megakernel, full occupancy & PDL overlap):
    // Pass 1 writes gate into Y_act (L2-resident), Pass 2 dots W_up and fuses SiLU(gate)*up in-place.
    GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(wg, x, Y_act, T, N, K, stream));
    GLIMMER_Q81_DISPATCH(qtu, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, true>(wu, x, Y_act, T, N, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_ffn_swiglu_to_q8_1(int qtype_gate, const void* W_gate,
                                     int qtype_up, const void* W_up,
                                     const void* X_q8_1, float* Y_f32_tmp,
                                     void* Y_q8_1_out,
                                     int K, int N, int T, cudaStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !Y_q8_1_out || K <= 0 || N <= 0 || T <= 0 || (N & 31) != 0) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: invalid args qg=%d qu=%d K=%d N=%d T=%d\n",
                     qtype_gate, qtype_up, K, N, T);
        return false;
    }
    const size_t rbg = glimmer_qtype_row_bytes(qtype_gate, K);
    const size_t rbu = glimmer_qtype_row_bytes(qtype_up, K);
    if (rbg == 0 || rbu == 0 || qtype_gate == 0 || qtype_gate == 1 || qtype_gate == 30 ||
        qtype_up == 0 || qtype_up == 1 || qtype_up == 30) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: unsupported qtypes qg=%d qu=%d (K=%d)\n",
                     qtype_gate, qtype_up, K);
        return false;
    }
    NcQuantType qtg = NcQuantType::UNKNOWN, qtu = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg) ||
        !nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu)) {
        return false;
    }
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);
    const auto* x  = static_cast<const strata::glimmer::tc16::Q81Block*>(X_q8_1);
    auto* yq = static_cast<strata::glimmer::tc16::Q81Block*>(Y_q8_1_out);

    if (qtg == qtu) {
        GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_ffn_homo_q81_t<kQT>(wg, wu, x, yq, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }
    if (!Y_f32_tmp) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: Y_f32_tmp required for mixed qg=%d qu=%d\n",
                     qtype_gate, qtype_up);
        return false;
    }
    GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(wg, x, Y_f32_tmp, T, N, K, stream));
    GLIMMER_Q81_DISPATCH(qtu, strata::nemochonk::detail::launch_glimmer_ffn_up_q81_t<kQT>(wu, x, Y_f32_tmp, yq, T, N, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_pair_q8_1(int qtype, const void* W0, const void* W1,
                            const void* X_q8_1, float* Y0_f32, float* Y1_f32,
                            int K, int N0, int N1, int T, cudaStream_t stream) {
    if (!W0 || !W1 || !X_q8_1 || !Y0_f32 || !Y1_f32 || K <= 0 || N0 <= 0 || N1 <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][pair] ERROR: invalid args qtype=%d K=%d N0=%d N1=%d T=%d\n",
                     qtype, K, N0, N1, T);
        return false;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    if (rb == 0 || qtype == 0 || qtype == 1 || qtype == 30) {
        std::fprintf(stderr, "[glimmer][pair] ERROR: unsupported qtype=%d or unaligned K=%d\n", qtype, K);
        return false;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        return false;
    }
    const auto* w0 = static_cast<const uint8_t*>(W0);
    const auto* w1 = static_cast<const uint8_t*>(W1);
    const auto* x  = static_cast<const strata::glimmer::tc16::Q81Block*>(X_q8_1);
    GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_pair_q8_1_t<kQT>(w0, w1, x, Y0_f32, Y1_f32, T, N0, N1, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_qkvg_q8_1(int qtype_q, const void* W_q, int N_q, float* Y_q,
                            int qtype_kv, const void* W_kv, int N_kv, float* Y_kv,
                            int qtype_g, const void* W_g, int N_g, float* Y_g,
                            const void* X_q8_1, int K, int T, cudaStream_t stream) {
    if (!W_q || !W_kv || !W_g || !Y_q || !Y_kv || !Y_g || !X_q8_1 ||
        K <= 0 || N_q <= 0 || N_kv <= 0 || N_g <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][qkvg] ERROR: invalid args K=%d Nq=%d Nkv=%d Ng=%d T=%d\n",
                     K, N_q, N_kv, N_g, T);
        return false;
    }
    if (qtype_q == qtype_g && qtype_q == qtype_kv && N_q == N_g && N_kv <= 1024 && K >= 1024) {
        const size_t rb = glimmer_qtype_row_bytes(qtype_q, K);
        NcQuantType qt = NcQuantType::UNKNOWN;
        if (rb != 0 && qtype_q != 0 && qtype_q != 1 && qtype_q != 30 &&
            nc_qtype_from_gguf(static_cast<uint32_t>(qtype_q), qt)) {
            const auto* wq  = static_cast<const uint8_t*>(W_q);
            const auto* wkv = static_cast<const uint8_t*>(W_kv);
            const auto* wg  = static_cast<const uint8_t*>(W_g);
            const auto* x   = static_cast<const strata::glimmer::tc16::Q81Block*>(X_q8_1);
            GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_triple_q8_1_t<kQT>(wq, wkv, wg, x, Y_q, Y_kv, Y_g, T, N_q, N_kv, K, stream));
            return cudaGetLastError() == cudaSuccess;
        }
        return false;
    }
    if (qtype_q == qtype_g) {
        return glimmer_gemv_pair_q8_1(qtype_q, W_q, W_g, X_q8_1, Y_q, Y_g, K, N_q, N_g, T, stream) &&
               glimmer_gemv_q8_1(qtype_kv, W_kv, X_q8_1, Y_kv, K, N_kv, T, stream);
    }
    return glimmer_gemv_q8_1(qtype_q, W_q, X_q8_1, Y_q, K, N_q, T, stream) &&
           glimmer_gemv_q8_1(qtype_kv, W_kv, X_q8_1, Y_kv, K, N_kv, T, stream) &&
           glimmer_gemv_q8_1(qtype_g, W_g, X_q8_1, Y_g, K, N_g, T, stream);
}

#undef GLIMMER_Q81_DISPATCH

bool glimmer_dequant_tile_bf16(int qtype, const void* W, __nv_bfloat16* dst,
                               int row0, int n_rows, int K, cudaStream_t stream) {
    if (!W || !dst || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_bf16] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_bf16] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

bool glimmer_dequant_tile_fp16(int qtype, const void* W, __half* dst,
                               int row0, int n_rows, int K, cudaStream_t stream) {
    if (!W || !dst || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_fp16] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_fp16] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

bool glimmer_dequant_tile_fp8_e4m3(int qtype, const void* W, uint8_t* dst_fp8,
                                   float* dst_scale_or_null, int row0, int n_rows,
                                   int K, float fixed_scale, cudaStream_t stream) {
    if (!W || !dst_fp8 || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_fp8] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_fp8] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const float scale = (fixed_scale > 0.0f) ? fixed_scale : 32.0f;
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<uint8_t>(qt, src, dst_fp8, total_elems, stream, scale, dst_scale_or_null);
}

void glimmer_widen_bf16_tile_f16(const uint16_t* src_bf16, __half* dst_f16,
                                 int64_t n, cudaStream_t stream) {
    if (!src_bf16 || !dst_f16 || n <= 0) return;
    if (((reinterpret_cast<uintptr_t>(src_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f16)  & 7u) == 0u)) {
        const int64_t n4 = (n + 3) / 4;
        const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f16_vec<<<blocks, 256, 0, stream>>>(src_bf16, dst_f16, n);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f16_scalar<<<blocks, 256, 0, stream>>>(src_bf16, dst_f16, n);
    }
}

void glimmer_widen_bf16_tile_f32(const uint16_t* src_bf16, float* dst_f32,
                                 int64_t n, cudaStream_t stream) {
    if (!src_bf16 || !dst_f32 || n <= 0) return;
    if (((reinterpret_cast<uintptr_t>(src_bf16) & 7u)  == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f32)  & 15u) == 0u)) {
        const int64_t n4 = (n + 3) / 4;
        const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f32_vec<<<blocks, 256, 0, stream>>>(src_bf16, dst_f32, n);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f32_scalar<<<blocks, 256, 0, stream>>>(src_bf16, dst_f32, n);
    }
}

}  // namespace strata::glimmer
