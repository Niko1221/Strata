#pragma once
// engine/src/glimmer/glimmer_nvfp4_fast.cuh
// Clean-room MIT Blackwell (sm_120a) Native NVFP4 (qtype 40) T=1..32 Tensor Core,
// Fused Q+K+V+Gate, and Fused FFN Gate+Up->SwiGLU->NVFP4 Kernels.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Reads prepacked NVFP4 weights (contiguous E2M1 [N, K/2] + 128x4 swizzled UE4M3 scales)
// directly via __ldg into PTX mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
// with ZERO cuBLASLt M=128 padding, ZERO weight SMEM, and ZERO extra VRAM.
// Activations use a 48-byte full-dynamic-range block (32B contiguous E2M1 + 4B UE4M3 + 4B float g_blk)
// so SwiGLU and RMSNorm activations never clip or need a 2-pass global amax kernel.

#include "glimmer_gb10_sm121.cuh"
#include "glimmer_nvfp4_prefill.cuh"
#include "glimmer_pdl.cuh"
#include "glimmer_tc16_wide.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#include <cuda_fp4.h>
#define GLIMMER_NVFP4_FAST_TOOLKIT 1
#else
#define GLIMMER_NVFP4_FAST_TOOLKIT 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::nvfp4fast {

inline constexpr int kStepK = 64;
inline constexpr int kActBlkBytes = 48; // 32B contiguous E2M1 + 4B UE4M3 + 4B float g_blk + 8B pad

inline bool available(int sm_major, int sm_minor) noexcept {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    // Strict per-architecture separation: sm_120 (BW_BIG/BW_SMALL) != sm_121 (DGX Spark GB10).
    if (sm_major == 12 && sm_minor == 0) return true;
    return gb10::allow_nvfp4_fast(sm_major, sm_minor);
#else
    (void)sm_major;
    (void)sm_minor;
    return false;
#endif
}

inline size_t act48_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0 || (max_K & 63) != 0) return 0u;
    const size_t t_pad = static_cast<size_t>((max_T + 31) & ~31);
    return t_pad * static_cast<size_t>(max_K >> 6) * static_cast<size_t>(kActBlkBytes);
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && GLIMMER_NVFP4_FAST_TOOLKIT
#define GLIMMER_NVFP4_FAST_DEV 1
#else
#define GLIMMER_NVFP4_FAST_DEV 0
#endif

using strata::glimmer::nvfp4lt::detail::sf_swizzle_off;
using strata::glimmer::nvfp4lt::detail::Q81BlockLt;
using strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4;

#if GLIMMER_NVFP4_FAST_DEV

using strata::glimmer::nvfp4lt::detail::ld_cs_u2_lt;
using strata::glimmer::nvfp4lt::detail::ld_cs_u32_lt;
using strata::glimmer::nvfp4lt::detail::nvfp4_ue4m3_half_lt;
using strata::glimmer::nvfp4lt::detail::unpack_e2m1x2_4_nib;
using strata::glimmer::nvfp4lt::detail::dp4a_s8_lt;

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint8_t encode_ue4m3_f(float x, float& decoded_scale) {
    if (!(x > 0.0f) || !isfinite(x)) {
        decoded_scale = 0.0f;
        return 0u;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = static_cast<float>(fp8);
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2_f(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}

// Quantize 64 floats (2 elements per lane: 2*lane, 2*lane+1) across 1 warp into a contiguous ActBlk48.
__device__ __forceinline__ void quant64_warp_to_act48(float r0, float r1, int lane, uint8_t* out) {
    const int sub = lane >> 3; // 0..3 (four 16-element sub-blocks)
    const int j   = lane & 7;  // 0..7 (8 contiguous pairs = 16 elements)
    const float v0 = isfinite(r0) ? r0 : 0.0f;
    const float v1 = isfinite(r1) ? r1 : 0.0f;

    float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));
    }
    float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
    am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

    const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
    float s_sub = 0.0f;
    const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
    const uint8_t d_code = encode_ue4m3_f(isfinite(ratio) ? ratio : 0.0f, s_sub);
    const float denom = g_blk * s_sub;
    const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    const float q0 = v0 * inv;
    const float q1 = v1 * inv;

    out[lane] = pack_e2m1x2_f(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
    if (j == 0) out[32 + sub] = d_code;
    if (lane == 0) *reinterpret_cast<float*>(out + 36) = g_blk;
}

// Stage one 64-K step of BN tokens from ActBlk48 into compact shared memory (BN <= 32 -> <= 1.28 KiB!).
template <int BN, int NTHREADS>
__device__ __forceinline__ void stage_act48_step(
    const uint8_t* __restrict__ act_tile, int st, int ns, int T_cur, int tid,
    uint32_t (&s_aqs)[BN][8], uint32_t (&s_asc)[BN], float (&s_agb)[BN]) {
    if (tid < BN * 2) {
        const int tk = tid >> 1;
        const int h  = tid & 1;
        if (tk < T_cur) {
            const uint8_t* ap = act_tile + (static_cast<size_t>(tk) * ns + st) * kActBlkBytes;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(ap) + h);
            s_aqs[tk][h * 4 + 0] = v.x;
            s_aqs[tk][h * 4 + 1] = v.y;
            s_aqs[tk][h * 4 + 2] = v.z;
            s_aqs[tk][h * 4 + 3] = v.w;
            if (h == 0) {
                const uint2 meta = __ldg(reinterpret_cast<const uint2*>(ap + 32));
                s_asc[tk] = meta.x;
                s_agb[tk] = __uint_as_float(meta.y);
            }
        } else {
            s_aqs[tk][h * 4 + 0] = 0u;
            s_aqs[tk][h * 4 + 1] = 0u;
            s_aqs[tk][h * 4 + 2] = 0u;
            s_aqs[tk][h * 4 + 3] = 0u;
            if (h == 0) {
                s_asc[tk] = 0u;
                s_agb[tk] = 0.0f;
            }
        }
    }
}

// One 64-K step of direct-__ldg prepacked NVFP4 x ActBlk48 MMA for a 16-row tile across NTILES*8 tokens.
template <int NTILES>
__device__ __forceinline__ void nvfp4_step_mma(
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ w_sf,
    size_t row_fp4_bytes, int kb16_pad, int row_base, int N, int st,
    const uint32_t (&s_aqs)[NTILES * 8][8],
    const uint32_t (&s_asc)[NTILES * 8],
    const float    (&s_agb)[NTILES * 8],
    float (&acc)[NTILES][4], int g, int tig, int tidx_a) {
    const int r0 = row_base + g;
    const int r1 = r0 + 8;
    const int r_sf = row_base + tidx_a;
    const size_t col0 = static_cast<size_t>(st) * 32u + static_cast<size_t>(tig) * 4u;

    uint32_t a[4];
    if (r0 < N) {
        const uint8_t* p0 = w_fp4 + static_cast<size_t>(r0) * row_fp4_bytes + col0;
        a[0] = __ldg(reinterpret_cast<const uint32_t*>(p0));
        a[2] = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16));
    } else {
        a[0] = 0u; a[2] = 0u;
    }
    if (r1 < N) {
        const uint8_t* p1 = w_fp4 + static_cast<size_t>(r1) * row_fp4_bytes + col0;
        a[1] = __ldg(reinterpret_cast<const uint32_t*>(p1));
        a[3] = __ldg(reinterpret_cast<const uint32_t*>(p1 + 16));
    } else {
        a[1] = 0u; a[3] = 0u;
    }
    const uint32_t sfa = (r_sf < N)
        ? __ldg(reinterpret_cast<const uint32_t*>(w_sf + sf_swizzle_off(r_sf, st * 4, kb16_pad)))
        : 0u;

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tb = nt * 8;
        const uint32_t b0 = s_aqs[tb + g][tig];
        const uint32_t b1 = s_aqs[tb + g][4 + tig];
        const uint32_t sfb = s_asc[tb + g];
        const float gb0 = s_agb[tb + 2 * tig];
        const float gb1 = s_agb[tb + 2 * tig + 1];
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_nvfp4_m16n8k64(d, a, b0, b1, sfa, sfb);
        acc[nt][0] = fmaf(d[0], gb0, acc[nt][0]);
        acc[nt][1] = fmaf(d[1], gb1, acc[nt][1]);
        acc[nt][2] = fmaf(d[2], gb0, acc[nt][2]);
        acc[nt][3] = fmaf(d[3], gb1, acc[nt][3]);
    }
}

#endif // GLIMMER_NVFP4_FAST_DEV

// 1. Direct FP32 [T, K] -> Contiguous ActBlk48 quantizer (1 warp per 64-element block, 8 warps/CTA).
__global__ void __launch_bounds__(256) k_quant_f32_to_act48(
    const float* __restrict__ x_f32, int64_t nblk, uint8_t* __restrict__ act_buf) {
#if GLIMMER_NVFP4_FAST_DEV
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
    for (int64_t w = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float* xb = x_f32 + w * kStepK;
        const float2 p = __ldg(reinterpret_cast<const float2*>(xb) + lane);
        quant64_warp_to_act48(p.x, p.y, lane, act_buf + w * kActBlkBytes);
    }
#else
    (void)x_f32; (void)nblk; (void)act_buf;
#endif
}

// 2. Direct-__ldg Native NVFP4 Single-Matrix TC Kernel for T = 4..32 (optional Split-K on blockIdx.y).
template <int NWARPS, int NTILES, bool SPLIT_K>
__global__ void __launch_bounds__(NWARPS * 32) k_nvfp4_tc_small_t(
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ w_sf, int kb16_pad, float nvfp4_scale,
    const uint8_t* __restrict__ act_buf, float* __restrict__ y_f32,
    int K, int N, int T, int num_splits) {
#if GLIMMER_NVFP4_FAST_DEV
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NWARPS * 32;
    const int t_base = static_cast<int>(SPLIT_K ? blockIdx.z : blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tidx_a = g + (tig & 1) * 8;
    const int row_base = (static_cast<int>(blockIdx.x) * NWARPS + warp) * 16;
    const bool tile_ok = (row_base < N);

    const int ns = K >> 6;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int s_per = SPLIT_K ? ((ns + num_splits - 1) / num_splits) : ns;
    const int st0 = SPLIT_K ? (sk * s_per) : 0;
    const int st1 = SPLIT_K ? min(ns, st0 + s_per) : ns;

    const uint8_t* const act_tile = act_buf + static_cast<size_t>(t_base) * static_cast<size_t>(ns) * kActBlkBytes;
    float* const y_tile = SPLIT_K
        ? (y_f32 + (static_cast<size_t>(sk) * T + t_base) * N)
        : (y_f32 + static_cast<size_t>(t_base) * N);

    if (SPLIT_K && st0 >= st1) {
        if (tile_ok) {
            const int r0 = row_base + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                if (r0 < N) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * N + r0] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * N + r0] = 0.0f;
                }
                if (r1 < N) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * N + r1] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * N + r1] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ uint32_t s_aqs[BN][8];
    __shared__ uint32_t s_asc[BN];
    __shared__ float    s_agb[BN];

    float acc[NTILES][4] = {};
    for (int st = st0; st < st1; ++st) {
        stage_act48_step<BN, NTHREADS>(act_tile, st, ns, T_cur, tid, s_aqs, s_asc, s_agb);
        __syncthreads();
        if (tile_ok) {
            nvfp4_step_mma<NTILES>(w_fp4, w_sf, row_fp4_bytes, kb16_pad, row_base, N, st,
                                   s_aqs, s_asc, s_agb, acc, g, tig, tidx_a);
        }
        __syncthreads();
    }
    if (!tile_ok) return;
    const int r0 = row_base + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < N) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * N + r0] = acc[nt][0] * nvfp4_scale;
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * N + r0] = acc[nt][1] * nvfp4_scale;
        }
        if (r1 < N) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * N + r1] = acc[nt][2] * nvfp4_scale;
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * N + r1] = acc[nt][3] * nvfp4_scale;
        }
    }
#else
    (void)w_fp4; (void)w_sf; (void)kb16_pad; (void)nvfp4_scale; (void)act_buf; (void)y_f32;
    (void)K; (void)N; (void)T; (void)num_splits;
#endif
}

// 3. Fused Q+K+V+Gate (up to 4 NVFP4 matrices) with Intra-CTA Split-K (NW_K=2) for T = 4..32.
template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_nvfp4_tc_multi_qkvg(
    const uint8_t* __restrict__ w0_fp4, const uint8_t* __restrict__ w0_sf, float s0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf, float s1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf, float s2, float* __restrict__ y2, int n2,
    const uint8_t* __restrict__ w3_fp4, const uint8_t* __restrict__ w3_sf, float s3, float* __restrict__ y3, int n3,
    int kb16_pad, const uint8_t* __restrict__ act_buf, int K, int T) {
#if GLIMMER_NVFP4_FAST_DEV
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tidx_a = g + (tig & 1) * 8;
    const int tm = warp % NTILE_M;
    const int kw = warp / NTILE_M;

    const int g_row_base = (static_cast<int>(blockIdx.x) * NTILE_M + tm) * 16;
    const uint8_t* wf = nullptr;
    const uint8_t* ws = nullptr;
    float* ym = nullptr;
    float sc = 1.0f;
    int lrow_base = 0, nm = 0;
    if (g_row_base < n0) {
        wf = w0_fp4; ws = w0_sf; ym = y0; sc = s0; lrow_base = g_row_base; nm = n0;
    } else if (g_row_base < n0 + n1) {
        wf = w1_fp4; ws = w1_sf; ym = y1; sc = s1; lrow_base = g_row_base - n0; nm = n1;
    } else if (g_row_base < n0 + n1 + n2) {
        wf = w2_fp4; ws = w2_sf; ym = y2; sc = s2; lrow_base = g_row_base - n0 - n1; nm = n2;
    } else if (g_row_base < n0 + n1 + n2 + n3) {
        wf = w3_fp4; ws = w3_sf; ym = y3; sc = s3; lrow_base = g_row_base - n0 - n1 - n2; nm = n3;
    }

    const int ns = K >> 6;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);
    const uint8_t* const act_tile = act_buf + static_cast<size_t>(t_base) * static_cast<size_t>(ns) * kActBlkBytes;

    __shared__ union {
        struct {
            uint32_t aqs[NW_K][BN][8];
            uint32_t asc[NW_K][BN];
            float    agb[NW_K][BN];
        } act;
        float red[NTILE_M][NW_K][BN][16];
    } u;

    float acc[NTILES][4] = {};
    for (int st_base = 0; st_base < ns; st_base += NW_K) {
#pragma unroll
        for (int k = 0; k < NW_K; ++k) {
            const int st = st_base + k;
            if (st < ns) {
                stage_act48_step<BN, NTHREADS>(act_tile, st, ns, T_cur, tid,
                                               u.act.aqs[k], u.act.asc[k], u.act.agb[k]);
            }
        }
        __syncthreads();
        const int st = st_base + kw;
        if (wf != nullptr && st < ns) {
            nvfp4_step_mma<NTILES>(wf, ws, row_fp4_bytes, kb16_pad, lrow_base, nm, st,
                                   u.act.aqs[kw], u.act.asc[kw], u.act.agb[kw], acc, g, tig, tidx_a);
        }
        __syncthreads();
    }

    if (wf != nullptr) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[tm][kw][t0][g]         = acc[nt][0];
            u.red[tm][kw][t0 + 1][g]     = acc[nt][1];
            u.red[tm][kw][t0][g + 8]     = acc[nt][2];
            u.red[tm][kw][t0 + 1][g + 8] = acc[nt][3];
        }
    }
    __syncthreads();

    if (wf != nullptr && kw == 0) {
        const int total = T_cur * 16;
        for (int idx = lane; idx < total; idx += 32) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int rr = lrow_base + lr;
            if (rr < nm) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
                ym[static_cast<size_t>(t_base + tk) * static_cast<size_t>(nm) + rr] = sum * sc;
            }
        }
    }
#else
    (void)w0_fp4; (void)w0_sf; (void)s0; (void)y0; (void)n0;
    (void)w1_fp4; (void)w1_sf; (void)s1; (void)y1; (void)n1;
    (void)w2_fp4; (void)w2_sf; (void)s2; (void)y2; (void)n2;
    (void)w3_fp4; (void)w3_sf; (void)s3; (void)y3; (void)n3;
    (void)kb16_pad; (void)act_buf; (void)K; (void)T;
#endif
}

// 4. Fused Native NVFP4 FFN Gate + Up -> SwiGLU -> Direct Contiguous ActBlk48 (T = 4..32).
// 1 CTA = 64 output channels (1 exact ActBlk48 per token!), 8 warps = 4 gate warps + 4 up warps.
// Eliminates FP32 gate/up DRAM roundtrip, standalone SwiGLU kernel, and standalone activation quantizer!
template <int NTILES>
__global__ void __launch_bounds__(256) k_nvfp4_tc_ffn_gu_act48(
    const uint8_t* __restrict__ g_fp4, const uint8_t* __restrict__ g_sf, float g_scale,
    const uint8_t* __restrict__ u_fp4, const uint8_t* __restrict__ u_sf, float u_scale,
    int kb16_pad, const uint8_t* __restrict__ act_in, uint8_t* __restrict__ act_out,
    int K, int N, int T) {
#if GLIMMER_NVFP4_FAST_DEV
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tidx_a = g + (tig & 1) * 8;
    const int is_u = warp >> 2;   // 0 = gate (warps 0..3), 1 = up (warps 4..7)
    const int q16  = warp & 3;    // 0..3 -> 16-row slice inside 64-channel CTA
    const int row_base = static_cast<int>(blockIdx.x) * 64 + q16 * 16;

    const int ns = K >> 6;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);
    const uint8_t* const act_tile = act_in + static_cast<size_t>(t_base) * static_cast<size_t>(ns) * kActBlkBytes;

    __shared__ union {
        struct {
            uint32_t aqs[BN][8];
            uint32_t asc[BN];
            float    agb[BN];
        } act;
        float gu[2][BN][64]; // BN<=16 -> 2*16*64*4 = 8 KiB; BN=32 -> 16 KiB
    } u;

    const uint8_t* const wf = is_u ? u_fp4 : g_fp4;
    const uint8_t* const ws = is_u ? u_sf : g_sf;
    const float sc = is_u ? u_scale : g_scale;

    float acc[NTILES][4] = {};
    for (int st = 0; st < ns; ++st) {
        stage_act48_step<BN, 256>(act_tile, st, ns, T_cur, tid, u.act.aqs, u.act.asc, u.act.agb);
        __syncthreads();
        nvfp4_step_mma<NTILES>(wf, ws, row_fp4_bytes, kb16_pad, row_base, N, st,
                               u.act.aqs, u.act.asc, u.act.agb, acc, g, tig, tidx_a);
        __syncthreads();
    }

    const int lr0 = q16 * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        u.gu[is_u][t0][lr0]     = acc[nt][0] * sc;
        u.gu[is_u][t0 + 1][lr0] = acc[nt][1] * sc;
        u.gu[is_u][t0][lr1]     = acc[nt][2] * sc;
        u.gu[is_u][t0 + 1][lr1] = acc[nt][3] * sc;
    }
    __syncthreads();

    const int out_ns = N >> 6;
    for (int tk = warp; tk < T_cur; tk += 8) {
        const int c0 = 2 * lane;
        const int c1 = c0 + 1;
        const float g0 = u.gu[0][tk][c0], u0 = u.gu[1][tk][c0];
        const float g1 = u.gu[0][tk][c1], u1 = u.gu[1][tk][c1];
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        uint8_t* dst = act_out + (static_cast<size_t>(t_base + tk) * static_cast<size_t>(out_ns) +
                                  static_cast<size_t>(blockIdx.x)) * kActBlkBytes;
        quant64_warp_to_act48(v0, v1, lane, dst);
    }
#else
    (void)g_fp4; (void)g_sf; (void)g_scale; (void)u_fp4; (void)u_sf; (void)u_scale;
    (void)kb16_pad; (void)act_in; (void)act_out; (void)K; (void)N; (void)T;
#endif
}

// 5. Fused Prepacked NVFP4 Q+K+V+Gate Q8_1 DP4A GEMV for T = 1..3 (1 launch instead of 4!).
template <int NC, int R, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_gemv_prepacked_nvfp4_multi_q8_1(
    const uint8_t* __restrict__ w0_fp4, const uint8_t* __restrict__ w0_sf, float s0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf, float s1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf, float s2, float* __restrict__ y2, int n2,
    const uint8_t* __restrict__ w3_fp4, const uint8_t* __restrict__ w3_sf, float s3, float* __restrict__ y3, int n3,
    int kb16_pad, const Q81BlockLt* __restrict__ xq, int K, int nc_actual) {
#if GLIMMER_NVFP4_FAST_DEV
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row0 = (static_cast<int>(blockIdx.x) * WARPS + warp) * R;
    const uint8_t* wf = nullptr;
    const uint8_t* ws = nullptr;
    float* ym = nullptr;
    float sc = 1.0f;
    int row0 = 0, N = 0;
    if (g_row0 < n0) {
        wf = w0_fp4; ws = w0_sf; ym = y0; sc = s0; row0 = g_row0; N = n0;
    } else if (g_row0 < n0 + n1) {
        wf = w1_fp4; ws = w1_sf; ym = y1; sc = s1; row0 = g_row0 - n0; N = n1;
    } else if (g_row0 < n0 + n1 + n2) {
        wf = w2_fp4; ws = w2_sf; ym = y2; sc = s2; row0 = g_row0 - n0 - n1; N = n2;
    } else if (g_row0 < n0 + n1 + n2 + n3) {
        wf = w3_fp4; ws = w3_sf; ym = y3; sc = s3; row0 = g_row0 - n0 - n1 - n2; N = n3;
    } else {
        return;
    }

    const int s = lane & 3;
    const int hf = s >> 1;
    const int sub = s & 1;
    const int bl = lane >> 2;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    }

#pragma unroll 2
    for (int b64 = bl; b64 < nb64; b64 += 8) {
        const size_t fp4_col = static_cast<size_t>(b64) * 32u + static_cast<size_t>(s) * 8u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = row0 + r;
            if (rr < N) {
                const uint2 p = ld_cs_u2_lt(wf + static_cast<size_t>(rr) * row_fp4_bytes + fp4_col);
                const uint32_t sc_u32 = ld_cs_u32_lt(ws + sf_swizzle_off(rr, b64 * 4, kb16_pad));
                dw[r] = nvfp4_ue4m3_half_lt(static_cast<uint8_t>((sc_u32 >> (8 * s)) & 0xFFu));
                const uint32_t e0 = p.x & 0x0F0F0F0Fu, o0 = (p.x >> 4) & 0x0F0F0F0Fu;
                w0[r] = unpack_e2m1x2_4_nib(__byte_perm(e0, o0, 0x5140u));
                w1[r] = unpack_e2m1x2_4_nib(__byte_perm(e0, o0, 0x7362u));
                const uint32_t e1 = p.y & 0x0F0F0F0Fu, o1 = (p.y >> 4) & 0x0F0F0F0Fu;
                w2[r] = unpack_e2m1x2_4_nib(__byte_perm(e1, o1, 0x5140u));
                w3[r] = unpack_e2m1x2_4_nib(__byte_perm(e1, o1, 0x7362u));
            } else {
                dw[r] = 0.0f;
                w0[r] = 0u; w1[r] = 0u; w2[r] = 0u; w3[r] = 0u;
            }
        }
        const int blk = 2 * b64 + hf;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_actual) {
                const Q81BlockLt* xb = xq + static_cast<size_t>(j) * static_cast<size_t>(nb32) + blk;
                const float da = __low2float(__ldg(&xb->ds));
                const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * sub;
                const int a0 = __ldg(qa + 0), a1 = __ldg(qa + 1), a2 = __ldg(qa + 2), a3 = __ldg(qa + 3);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = dp4a_s8_lt(static_cast<int>(w0[r]), a0, 0);
                    isum = dp4a_s8_lt(static_cast<int>(w1[r]), a1, isum);
                    isum = dp4a_s8_lt(static_cast<int>(w2[r]), a2, isum);
                    isum = dp4a_s8_lt(static_cast<int>(w3[r]), a3, isum);
                    acc[r][j] = fmaf(static_cast<float>(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = row0 + r;
        if (rr >= N) continue;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_actual) {
                float v = acc[r][j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0) ym[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(rr)] = v * sc;
            }
        }
    }
#else
    (void)w0_fp4; (void)w0_sf; (void)s0; (void)y0; (void)n0;
    (void)w1_fp4; (void)w1_sf; (void)s1; (void)y1; (void)n1;
    (void)w2_fp4; (void)w2_sf; (void)s2; (void)y2; (void)n2;
    (void)w3_fp4; (void)w3_sf; (void)s3; (void)y3; (void)n3;
    (void)kb16_pad; (void)xq; (void)K; (void)nc_actual;
#endif
}

#undef GLIMMER_NVFP4_FAST_DEV

} // namespace detail

// ---- Public Launch API ----

inline bool quant_f32_to_act48(const float* x_f32, int T, int K, uint8_t* act_buf, cudaStream_t s) {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    if (!x_f32 || !act_buf || T <= 0 || K < kStepK || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act_buf) & 15u) != 0u) return false;
    const int64_t nblk = static_cast<int64_t>(T) * static_cast<int64_t>(K >> 6);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((nblk + 7) / 8, 65535LL));
    detail::k_quant_f32_to_act48<<<grid, 256, 0, s>>>(x_f32, nblk, act_buf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)x_f32; (void)T; (void)K; (void)act_buf; (void)s;
    return false;
#endif
}

inline bool launch_nvfp4_tc_small_t(
    const uint8_t* w_fp4, const uint8_t* w_sf, int kb16_pad, float nvfp4_scale,
    const uint8_t* act_buf, float* y_f32, float* part_buf, size_t part_floats,
    int K, int N, int T, int sm_count, cudaStream_t s) {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    if (!w_fp4 || !w_sf || !act_buf || !y_f32 || K < 64 || (K & 63) != 0 || N <= 0 || T <= 0 || T > 32) return false;
    if ((reinterpret_cast<uintptr_t>(act_buf) & 15u) != 0u) return false;
    const int ns = K >> 6;
    const int n_tiles = (N + 15) >> 4;
    const unsigned gx4 = static_cast<unsigned>((n_tiles + 3) >> 2); // 4 warps = 64 rows/CTA
    const unsigned gy16 = static_cast<unsigned>((T + 15) >> 4);
    const unsigned gy32 = static_cast<unsigned>((T + 31) >> 5);

    // Per-sub-arch Split-K target waves: BW_BIG (RTX 5090, 170 SMs) vs BW_SMALL (RTX 5070/5080, 36..84 SMs).
    const int target_ctas = (sm_count >= 120) ? (sm_count * 2) : (sm_count * 3);
    const bool sk_aligned = part_buf != nullptr && ((N & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(part_buf) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u);
    int sk = 1;
    if (sk_aligned && static_cast<int>(gx4) < target_ctas && ns >= 32) {
        const int want = (target_ctas + static_cast<int>(gx4) - 1) / std::max(1, static_cast<int>(gx4));
        const int max_by_k = std::max(1, ns / 16);
        const int max_by_mem = static_cast<int>(part_floats / std::max<size_t>(1u, static_cast<size_t>(T) * static_cast<size_t>(N)));
        sk = std::min({want, max_by_k, max_by_mem, 8});
        if (sk < 2) sk = 1;
    }

    if (sk > 1) {
        if (T <= 8) {
            detail::k_nvfp4_tc_small_t<4, 1, true><<<dim3(gx4, static_cast<unsigned>(sk), 1u), 128, 0, s>>>(
                w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, part_buf, K, N, T, sk);
        } else if (T <= 16) {
            detail::k_nvfp4_tc_small_t<4, 2, true><<<dim3(gx4, static_cast<unsigned>(sk), gy16), 128, 0, s>>>(
                w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, part_buf, K, N, T, sk);
        } else {
            detail::k_nvfp4_tc_small_t<4, 4, true><<<dim3(gx4, static_cast<unsigned>(sk), gy32), 128, 0, s>>>(
                w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, part_buf, K, N, T, sk);
        }
        const int total4 = T * (N >> 2);
        detail::k_tc16_splitk_reduce_f4<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, s>>>(
            part_buf, y_f32, N, T, sk);
        return cudaGetLastError() == cudaSuccess;
    }

    if (T <= 8) {
        detail::k_nvfp4_tc_small_t<4, 1, false><<<dim3(gx4, 1u), 128, 0, s>>>(
            w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, y_f32, K, N, T, 1);
    } else if (T <= 16) {
        detail::k_nvfp4_tc_small_t<4, 2, false><<<dim3(gx4, gy16), 128, 0, s>>>(
            w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, y_f32, K, N, T, 1);
    } else {
        detail::k_nvfp4_tc_small_t<4, 4, false><<<dim3(gx4, gy32), 128, 0, s>>>(
            w_fp4, w_sf, kb16_pad, nvfp4_scale, act_buf, y_f32, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)w_fp4; (void)w_sf; (void)kb16_pad; (void)nvfp4_scale; (void)act_buf; (void)y_f32;
    (void)part_buf; (void)part_floats; (void)K; (void)N; (void)T; (void)sm_count; (void)s;
    return false;
#endif
}

inline bool launch_nvfp4_tc_multi_qkvg(
    const uint8_t* w0_fp4, const uint8_t* w0_sf, float s0, float* y0, int n0,
    const uint8_t* w1_fp4, const uint8_t* w1_sf, float s1, float* y1, int n1,
    const uint8_t* w2_fp4, const uint8_t* w2_sf, float s2, float* y2, int n2,
    const uint8_t* w3_fp4, const uint8_t* w3_sf, float s3, float* y3, int n3,
    int kb16_pad, const uint8_t* act_buf, int K, int T, cudaStream_t s) {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    const int n_tot = n0 + n1 + n2 + n3;
    if (!w0_fp4 || !w0_sf || !y0 || !act_buf || K < 64 || (K & 63) != 0 || n_tot <= 0 || T <= 0 || T > 32) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_nvfp4_tc_multi_qkvg<4, 2, 1><<<dim3(gx64, 1u), 256, 0, s>>>(
            w0_fp4, w0_sf, s0, y0, n0, w1_fp4, w1_sf, s1, y1, n1,
            w2_fp4, w2_sf, s2, y2, n2, w3_fp4, w3_sf, s3, y3, n3, kb16_pad, act_buf, K, T);
    } else {
        detail::k_nvfp4_tc_multi_qkvg<4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
            w0_fp4, w0_sf, s0, y0, n0, w1_fp4, w1_sf, s1, y1, n1,
            w2_fp4, w2_sf, s2, y2, n2, w3_fp4, w3_sf, s3, y3, n3, kb16_pad, act_buf, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)w0_fp4; (void)w0_sf; (void)s0; (void)y0; (void)n0;
    (void)w1_fp4; (void)w1_sf; (void)s1; (void)y1; (void)n1;
    (void)w2_fp4; (void)w2_sf; (void)s2; (void)y2; (void)n2;
    (void)w3_fp4; (void)w3_sf; (void)s3; (void)y3; (void)n3;
    (void)kb16_pad; (void)act_buf; (void)K; (void)T; (void)s;
    return false;
#endif
}

inline bool launch_nvfp4_tc_ffn_gu_act48(
    const uint8_t* g_fp4, const uint8_t* g_sf, float g_scale,
    const uint8_t* u_fp4, const uint8_t* u_sf, float u_scale,
    int kb16_pad, const uint8_t* act_in, uint8_t* act_out,
    int K, int N, int T, cudaStream_t s) {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    if (!g_fp4 || !g_sf || !u_fp4 || !u_sf || !act_in || !act_out) return false;
    if (K < 64 || (K & 63) != 0 || N < 64 || (N & 63) != 0 || T <= 0 || T > 32) return false;
    const unsigned gx64 = static_cast<unsigned>(N >> 6);
    const unsigned gy16 = static_cast<unsigned>((T + 15) >> 4);
    if (T <= 8) {
        detail::k_nvfp4_tc_ffn_gu_act48<1><<<dim3(gx64, 1u), 256, 0, s>>>(
            g_fp4, g_sf, g_scale, u_fp4, u_sf, u_scale, kb16_pad, act_in, act_out, K, N, T);
    } else {
        detail::k_nvfp4_tc_ffn_gu_act48<2><<<dim3(gx64, gy16), 256, 0, s>>>(
            g_fp4, g_sf, g_scale, u_fp4, u_sf, u_scale, kb16_pad, act_in, act_out, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)g_fp4; (void)g_sf; (void)g_scale; (void)u_fp4; (void)u_sf; (void)u_scale;
    (void)kb16_pad; (void)act_in; (void)act_out; (void)K; (void)N; (void)T; (void)s;
    return false;
#endif
}

inline bool launch_nvfp4_gemv_multi_q8_1(
    const uint8_t* w0_fp4, const uint8_t* w0_sf, float s0, float* y0, int n0,
    const uint8_t* w1_fp4, const uint8_t* w1_sf, float s1, float* y1, int n1,
    const uint8_t* w2_fp4, const uint8_t* w2_sf, float s2, float* y2, int n2,
    const uint8_t* w3_fp4, const uint8_t* w3_sf, float s3, float* y3, int n3,
    int kb16_pad, const void* x_q8_1, int K, int T, cudaStream_t s) {
#if GLIMMER_NVFP4_FAST_TOOLKIT
    const int n_tot = n0 + n1 + n2 + n3;
    if (!w0_fp4 || !w0_sf || !y0 || !x_q8_1 || K < 64 || (K & 63) != 0 || n_tot <= 0 || T <= 0 || T > 3) return false;
    if ((n0 & 3) != 0 || (n1 & 3) != 0 || (n2 & 3) != 0 || (n3 & 3) != 0) return false;
    const auto* xq = static_cast<const detail::Q81BlockLt*>(x_q8_1);
    constexpr int kR = 4, kWarps = 4;
    const unsigned grid = static_cast<unsigned>((n_tot + kR * kWarps - 1) / (kR * kWarps));
    if (T == 1) {
        detail::k_gemv_prepacked_nvfp4_multi_q8_1<1, kR, kWarps><<<grid, kWarps * 32, 0, s>>>(
            w0_fp4, w0_sf, s0, y0, n0, w1_fp4, w1_sf, s1, y1, n1,
            w2_fp4, w2_sf, s2, y2, n2, w3_fp4, w3_sf, s3, y3, n3, kb16_pad, xq, K, 1);
    } else if (T == 2) {
        detail::k_gemv_prepacked_nvfp4_multi_q8_1<2, kR, kWarps><<<grid, kWarps * 32, 0, s>>>(
            w0_fp4, w0_sf, s0, y0, n0, w1_fp4, w1_sf, s1, y1, n1,
            w2_fp4, w2_sf, s2, y2, n2, w3_fp4, w3_sf, s3, y3, n3, kb16_pad, xq, K, 2);
    } else {
        detail::k_gemv_prepacked_nvfp4_multi_q8_1<3, kR, kWarps><<<grid, kWarps * 32, 0, s>>>(
            w0_fp4, w0_sf, s0, y0, n0, w1_fp4, w1_sf, s1, y1, n1,
            w2_fp4, w2_sf, s2, y2, n2, w3_fp4, w3_sf, s3, y3, n3, kb16_pad, xq, K, 3);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)w0_fp4; (void)w0_sf; (void)s0; (void)y0; (void)n0;
    (void)w1_fp4; (void)w1_sf; (void)s1; (void)y1; (void)n1;
    (void)w2_fp4; (void)w2_sf; (void)s2; (void)y2; (void)n2;
    (void)w3_fp4; (void)w3_sf; (void)s3; (void)y3; (void)n3;
    (void)kb16_pad; (void)x_q8_1; (void)K; (void)T; (void)s;
    return false;
#endif
}

} // namespace strata::glimmer::nvfp4fast
