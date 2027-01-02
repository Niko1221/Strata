// ncx_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "ncx_kernels.hpp"

#include "ncx_codec.cuh"
#include "../nc_pdl.cuh"
#if !defined(STRATA_USE_HIP)
#include <cooperative_groups.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ncx_hip_dpp.cuh"  // RDNA2: register-file lane exchanges (bit-identical)
#if !defined(STRATA_USE_HIP)
#include <cublas_v2.h>
#endif


namespace ncx {

// ------------------------------------------------------------------------------------------------
// FWHT128 helper: all 128 threads of the block call it on s[0..127]
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        __syncthreads();
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;  // 1/sqrt(128)
    __syncthreads();
}

// Normalised 128-point Walsh-Hadamard transform of 128 values held by one warp (lane owns elements 4*lane .. 4*lane+3)
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// sp-pp-bw: experts whose two matrices are MXFP4 / S3_K / E8P can run on the sm_120 block-scaled MMA kernels (ncx_expert_bw.inc)
__device__ __forceinline__ bool ncx_bw_ok(const ExpDesc& d) {
    return (d.c1 == DC_MX || d.c1 == DC_S3 || d.c1 == DC_E8P) && (d.c2 == DC_MX || d.c2 == DC_S3 || d.c2 == DC_E8P);
}

__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);  // nc-fastmtp: never contracted into the transform's first add (fma(r, r, x)), so fused and unfused paths round alike
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ __half cvt_out<__half>(float v) { return __float2half_rn(v); }

// one block (128 threads) per matrix row; W = decode(code) [ -> FWHT128 along the columns ]
template <typename OutT>
__global__ void k_decode_mat(int code, const uint8_t* __restrict__ src, int rows, int cols, int fwht,
                             const uint8_t* __restrict__ e8p, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int cb = 0; cb < cols; cb += 128) {
        float v = mat_dec(code, src, rows, cols, row, cb + tid, e8p);
        s[tid] = v;
        if (fwht) {
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[(size_t)row * cols + cb + tid] = cvt_out<OutT>(v);
        __syncthreads();
    }
}

// Fast superblock-parallel GGUF IQ* / Q4_K / Q8_0 -> BF16/F32 decoder (1 warp = 32 lanes x 8 elems = 256-weight superblock)
template <typename OutT>
__global__ void k_decode_iq_mat(int code, const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + (size_t)sb_idx * (size_t)iq_sb_bytes(code);
    OutT* dst = out + (size_t)sb_idx * 256 + lane * 8;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    float v[8];
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                 (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ1_M: {
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                                 ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                          : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) | ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t sgn = sb[34 + lane];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {iqtab::iq3xxs_grid[sb[2 + lane * 2]], iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t mw[2] = {iqtab::iq3s_grid[i0], iqtab::iq3s_grid[i1]};
            const uint8_t sgn = sb[74 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
            if (l < 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] & 0x0Fu]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] >> 4]);
            }
            break;
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(mn);
            const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
            if (ib & 1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] >> 4), -ml);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] & 0x0Fu), -ml);
            }
            break;
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + l * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = d * static_cast<float>(qs[k]);
            break;
        }
        default:
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.0f;
            break;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = cvt_out<OutT>(v[k]);
}

// P18: Generic single-pass IQ/Q4_K/Q8_0 -> (int8_t wq[N, K], float wsc[N, K/64]) decoder (1 warp = 256 weights = 4 x 64-weight blocks)
__global__ void __launch_bounds__(256) k_decode_iq_to_q8_64(
    int code, const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const uint8_t* sb = src + (size_t)sb_idx * (size_t)iq_sb_bytes(code);
    float v[8];
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ1_M: {
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) | ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u) : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) | ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t sgn = sb[34 + lane];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {iqtab::iq3xxs_grid[sb[2 + lane * 2]], iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint8_t sgn = sb[74 + lane];
            const uint32_t mw[2] = {iqtab::iq3s_grid[i0], iqtab::iq3s_grid[i1]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
            if (l < 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] & 0x0Fu]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] >> 4]);
            }
            break;
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(mn);
            const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
            if (ib & 1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] >> 4), -ml);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] & 0x0Fu), -ml);
            }
            break;
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + l * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = d * static_cast<float>(qs[k]);
            break;
        }
        default:
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.0f;
            break;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc64 = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint2*>(wq + (size_t)sb_idx * 256u + (size_t)lane * 8u) = make_uint2(p0, p1);
    if ((lane & 7) == 0) wsc[(size_t)sb_idx * 4u + (size_t)(lane >> 3)] = sc64;
}

#if defined(STRATA_USE_HIP)
namespace hipiq {
bool launch_decode_r4_bf16(int code, const uint8_t* src, int rows, int cols, __nv_bfloat16* out, cudaStream_t st);
bool launch_decode_r4_f32(int code, const uint8_t* src, int rows, int cols, float* out, cudaStream_t st);
}
#else
#include "ncx_iq_repack.cuh"
#include "ncx_iq_trunk.cuh"
#endif

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (!fwht && (cols & 255) == 0 && hipiq::launch_decode_r4_bf16(code, src, rows, cols, out, st)) return;
#endif
    if (is_gguf_iq_code(code) && !fwht && (cols & 255) == 0) {
        const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
#if !defined(STRATA_USE_HIP)
        if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<__nv_bfloat16>(code, src, n_sb, out, st); return; }
#endif
        k_decode_iq_mat<__nv_bfloat16><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
        return;
    }
    k_decode_mat<__nv_bfloat16><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                       float* out, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (!fwht && (cols & 255) == 0 && hipiq::launch_decode_r4_f32(code, src, rows, cols, out, st)) return;
#endif
    if (is_gguf_iq_code(code) && !fwht && (cols & 255) == 0) {
        const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
#if !defined(STRATA_USE_HIP)
        if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<float>(code, src, n_sb, out, st); return; }
#endif
        k_decode_iq_mat<float><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
        return;
    }
    k_decode_mat<float><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
#if !defined(STRATA_USE_HIP)
void launch_decode_iq_h(int code, const uint8_t* src, int rows, int cols, __half* out, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<__half>(code, src, n_sb, out, st); return; }
    k_decode_iq_mat<__half><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
}
void launch_decode_iq_to_q8_64(int code, const uint8_t* src, int rows, int cols, int8_t* wq, float* wsc, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4_q8_64(code, src, n_sb, wq, wsc, st); return; }
    k_decode_iq_to_q8_64<<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, wq, wsc);
}
bool launch_repack_iq_to_r4(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st) {
    return launch_repack_iq_to_r4_impl(src_code, src, dst, total_blocks, st);
}
#endif

// ------------------------------------------------------------------------------------------------
__global__ void k_gather_embed(const __nv_bfloat16* __restrict__ table, const int* __restrict__ ids, int T, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) out[(size_t)t * H + h] = row[h];
}
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st) {
    k_gather_embed<<<T, 256, 0, st>>>(table, d_ids, T, H, out);
}

// ------------------------------------------------------------------------------------------------
// Routed experts. z [T,768] bf16 (the latent), ids [T*10], wts [T*10].
// ------------------------------------------------------------------------------------------------
// zp = plain float copy, zh = FWHT128 of z (per 128 block); block per token, 128 threads
__global__ void k_latent_prep(const __nv_bfloat16* __restrict__ z, int L, float* __restrict__ zp, float* __restrict__ zh) {
    __shared__ float s[128];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < L; cb += 128) {
        const float v = __bfloat162float(z[(size_t)t * L + cb + tid]);
        zp[(size_t)t * L + cb + tid] = v;
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        zh[(size_t)t * L + cb + tid] = s[tid];
        __syncthreads();
    }
}

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x), one warp per row; grid (4096/8, P)
template <int NCX_W1R>
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                            float* __restrict__ h, int p_off = 0) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) float xs[COLS];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {  // latent chunk of 128 -> (optionally H-transformed) float in smem
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + warp * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * NCX_W1R;
    float acc[NCX_W1R];
    SbRaw rr[NCX_W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
#if !defined(NCX_KDBG_LOADONLY) && !defined(NCX_KDBG_NOGATHER)
            sb_load2(d.c1, rr[j][sbi], e8p);
#endif
        }
    float xr[COLS / 256][8];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) load_x8(xs + sbi * 256, lane, xr[sbi]);
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
#ifdef NCX_KDBG_LOADONLY  // experiment: weight loads + prologue + reduction, no decode / dot
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += (float)(rr[j][sbi].a ^ rr[j][sbi].b ^ rr[j][sbi].c) * xr[sbi][0];
#else
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_x(d.c1, rr[j][sbi], xr[sbi]);
#endif
    }
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

// a = clamped relu^2 of h, then (when the w2 matrix wants it) FWHT128 over the 4096; block per pair, 128 threads
__global__ void k_expert_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* h, float clamp_scale, float* a, int skip_mx = 0, int p_off = 0) {
    __shared__ float s[128];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const int tid = threadIdx.x;

    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    if (skip_mx && ncx_bw_ok(d)) return;  // sp-pp-bw: that expert's activation is made by k_bw_act
    const bool fw = (d.flags & 2) != 0;
    {
        const int cb = blockIdx.x * 128;
        const float x = h[(size_t)p * 4096 + cb + tid];
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.f ? c : 0.f;
        float v = r * r;
        if (fw) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
            __syncthreads();
        }
        a[(size_t)p * 4096 + cb + tid] = v;
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a[p]); grid (768/8, P)
template <int NCX_W2P>
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y, int p_off = 0) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ __align__(16) float xs[];  // 4096 floats
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // a = clamped relu^2 of the w1 output, (optionally) H-transformed per 128 chunk, straight into smem
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    // warp w owns superblocks w and w+8 of the 16 of a row, for all 8 rows of a pass (16 independent load chains per pass)
    for (int ps = 0; ps < NCX_W2P; ++ps) {
        const int r0 = (blockIdx.x * NCX_W2P + ps) * 8;
        float acc[8];
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        float x0[8], x1[8];
        load_x8(xs + warp * 256, lane, x0);
        load_x8(xs + (warp + 8) * 256, lane, x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_x(d.c2, rr[j][0], x0) + sb_dot_x(d.c2, rr[j][1], x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// ---- int8-activation variants (dp4a): the latent / the activation is quantised to int8 per 64-group in the prologue ----
template <int W1R>
__global__ void k_expert_w1q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h, int p_off = 0) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[warp * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[warp * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * W1R;
    SbRaw rr[W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load2(d.c1, rr[j][sbi], e8p);
    int x0[COLS / 256], x1[COLS / 256];
    float xs_[COLS / 256];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        x0[sbi] = xq[sbi * 64 + 2 * lane];
        x1[sbi] = xq[sbi * 64 + 2 * lane + 1];
        xs_[sbi] = xsc[sbi * 4 + (lane >> 3)];
    }
    float acc[W1R];
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_q(d.c1, rr[j][sbi], x0[sbi], x1[sbi], xs_[sbi]);
    }
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

template <int W2P>
__global__ void k_expert_w2q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y, int p_off = 0) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[ch * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[ch * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    for (int ps = 0; ps < W2P; ++ps) {
        const int r0 = (blockIdx.x * W2P + ps) * 8;
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        const int xa0 = xq[warp * 64 + 2 * lane], xa1 = xq[warp * 64 + 2 * lane + 1];
        const int xb0 = xq[(warp + 8) * 64 + 2 * lane], xb1 = xq[(warp + 8) * 64 + 2 * lane + 1];
        const float sa = xsc[warp * 4 + (lane >> 3)], sb = xsc[(warp + 8) * 4 + (lane >> 3)];
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_q(d.c2, rr[j][0], xa0, xa1, sa) + sb_dot_q(d.c2, rr[j][1], xb0, xb1, sb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

__global__ void k_expert_combine(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                 __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const float w = wts[t * K10 + k];
            if (w != 0.f) acc = fmaf(y[((size_t)t * K10 + k) * 768 + j], w, acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

#if defined(STRATA_USE_HIP)
__global__ void k_expert_combine_hip_3x(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                        __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= 768) return;
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        if (k >= K10) break;
        const float w = wts[t * K10 + k];
        if (w != 0.f) acc = fmaf(y[((size_t)t * K10 + k) * 768 + j], w, acc);
    }
    out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
}
#endif

__global__ void k_expert_combine_f64(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                     __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        double acc = 0.0;
        for (int k = 0; k < K10; ++k) {
            const float w = wts[t * K10 + k];
            if (w != 0.f) acc += (double)y[((size_t)t * K10 + k) * 768 + j] * (double)w;
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn((float)acc);
    }
}

__global__ void k_expert_combine_accum(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
                                       const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                       float* __restrict__ z_acc, int first_group) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = first_group ? 0.f : z_acc[(size_t)t * 768 + j];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        z_acc[(size_t)t * 768 + j] = acc;
    }
}

__global__ void k_expert_combine_accum_f64(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
                                           const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                           double* __restrict__ z_acc, int first_group) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        double acc = first_group ? 0.0 : z_acc[(size_t)t * 768 + j];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) {
                const float w = wts[p];
                if (w != 0.f) acc += (double)y[p * 768 + j] * (double)w;
            }
        }
        z_acc[(size_t)t * 768 + j] = acc;
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_f64_to_bf16(const double* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn((float)src[i]);
    }
}

// int8 dp4a expert kernels (Ampere class); on AMD they run on v_dot4 (sudot4) through the hip_compat __dp4a, MXFP4 decode through v_perm
#include "ncx_sm86_experts.cuh"
#if defined(STRATA_USE_HIP)
#include "ncx_hip_experts_dedup.cuh"
#endif

void (*g_probe)(const char*) = nullptr;
int g_expert_i8 = 0;
int g_trunk_dp = 0;
int g_expert_mode = 0;  // kbench only: 1 = w1 kernel only, 2 = w2 kernel only
static thread_local int g_cur_T = 0;  // sp-moe: token rows of the forward call that launches the experts (set by the callers); the grouped TF32 path is a function of this ONLY, never of the pair count of a launch
#define NCX_GROUPED_MIN_T 32
static int g_grouped_dp4a = 0;
static int g_grouped_on = 0;  // set from the arch table (set_grouped_prefill)
static int g_bw_on = 0;       // sp-pp-bw: sm_120 block-scaled MXFP4 experts in the grouped prefill path (set_bw_experts; needs the sm_120a image)
static int g_bw_x2 = 0;       // M2: 0 = 1-plane MXFP8 (BT4=96, 2 CTAs/SM); set_bw_experts sets 1 unless NCX_BW_X2=0
#include "ncx_expert_grouped.inc"  // NVIDIA: TF32 / INT8 / sm_120 block-scaled mma.sync experts; AMD: INT8/f16 WMMA & RDNA2 fdot2 experts (ncx_expert_grouped_hip.inc)
#if defined(STRATA_USE_HIP)
void set_grouped_f16(bool) {}
static bool launch_expert_pairs_grouped_h(const ExpDesc*, const int*, const int*, int, int, float, const uint8_t*, ExpertScratch&, cudaStream_t) { return false; }
#else
#include "ncx_oldtc_experts.cuh"  // sp-pp-old: FP16 wmma variant for sm_70 / sm_75
#include "ncx_s60_decode.cuh"     // FP16 HFMA2 experts for sm_60 decode
void set_grouped_f16(bool on) { g_grouped_h_on = on ? 1 : 0; }
#endif
int g_w1r = 4, g_w2p = 4;  // launch shapes from the arch table (ncx_arch.hpp)
int g_expert_int8 = 0;      // int8 activations + dp4a expert kernels (arch table / NCX_EXPERT_INT8)

void set_grouped_dp4a(int mode) { g_grouped_dp4a = mode; }
void set_grouped_prefill(bool on) { g_grouped_on = on ? 1 : 0; }
void set_grouped_i8(int mode) { g_grouped_i8 = mode; }
void set_bw_experts(bool on) {
    g_bw_on = 0;
    if (!on) return;
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0, minor = 0, flag = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 12 || minor != 0) return;  // sm_120 (RTX 50, PRO 6000); GB10 (sm_121) would need its own image
    {   // does the image loaded for this GPU carry the sm_120a instructions? (a tiny kernel reports the feature macro of the pass it was compiled in)
        int* d = nullptr;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return; }
        cudaMemset(d, 0, sizeof(int));
        k_bw_feat<<<1, 1>>>(d);
        if (cudaMemcpy(&flag, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { (void)cudaGetLastError(); flag = 0; }
        cudaFree(d);
    }
    std::fprintf(stderr, "[ncx] BW experts (sm_120a block-scaled MXFP4 MMA): %s\n", flag == 1 ? "on" : "off (no sm_120a image)");
    if (flag != 1) return;
    g_bw_on = 1;
    g_bw_x2 = std::getenv("NCX_BW_X2") ? std::atoi(std::getenv("NCX_BW_X2")) : 1;
#endif
}
#if !defined(STRATA_USE_HIP)
// Cleanroom GPU inverse of repack_mxfp4_w2_colmajor: [6x128x2176 B] -> row-major MXFP4 [768x2048 B | 768x128 B].
// 8 groups/CTA (17 KiB SMEM) gives coalesced reads + 128 B nibble / 8 B scale writes, batched up to 4 experts.
struct W2PtrBatch4 { uint8_t* p[4]; };

__global__ void __launch_bounds__(256) k_unrepack_w2_col2row_batch(W2PtrBatch4 ptrs, uint8_t* __restrict__ tmp_base) {
    constexpr size_t W2_BYTES = 6u * 128u * 2176u;
    const int rs = blockIdx.x >> 4, b0 = (blockIdx.x & 15) * 8, tid = threadIdx.x;
    const uint8_t* __restrict__ src_col = ptrs.p[blockIdx.y];
    uint8_t* __restrict__ dst_row = tmp_base + (size_t)blockIdx.y * W2_BYTES;
    __shared__ __align__(16) uint8_t sm_nib[8 * 2048];
    __shared__ __align__(16) uint8_t sm_sc[8 * 128];

    const int g_idx = tid >> 5, lane = tid & 31;
    const uint8_t* grp = src_col + ((size_t)rs * 128u + (size_t)(b0 + g_idx)) * 2176u;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int bo = (c * 32 + lane) * 16;
        *reinterpret_cast<uint4*>(sm_nib + g_idx * 2048 + bo) = *reinterpret_cast<const uint4*>(grp + bo);
    }
    *reinterpret_cast<uint32_t*>(sm_sc + g_idx * 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(grp + 2048u + lane * 4);
    __syncthreads();

    const int gb = tid & 7, r_in_pass = tid >> 3;
    const uint8_t* sm_g = sm_nib + gb * 2048;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r_loc = pass * 32 + r_in_pass, off = ((r_loc & 64) >> 1) | (r_loc & 31), sh = (r_loc & 32) ? 4 : 0;
        uint32_t w[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t pack = 0;
            #pragma unroll
            for (int bj = 0; bj < 4; ++bj) {
                const int k2 = wi * 4 + bj;
                pack |= ((((uint32_t)sm_g[(2 * k2) * 64 + off] >> sh) & 0x0Fu) |
                         ((((uint32_t)sm_g[(2 * k2 + 1) * 64 + off] >> sh) & 0x0Fu) << 4)) << (8 * bj);
            }
            w[wi] = pack;
        }
        *reinterpret_cast<uint4*>(dst_row + (size_t)(rs * 128 + r_loc) * 2048u + (size_t)(b0 + gb) * 16u) = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (tid < 128) {
        uint32_t s0 = (uint32_t)sm_sc[tid] | ((uint32_t)sm_sc[128 + tid] << 8) | ((uint32_t)sm_sc[256 + tid] << 16) | ((uint32_t)sm_sc[384 + tid] << 24);
        uint32_t s1 = (uint32_t)sm_sc[512 + tid] | ((uint32_t)sm_sc[640 + tid] << 8) | ((uint32_t)sm_sc[768 + tid] << 16) | ((uint32_t)sm_sc[896 + tid] << 24);
        *reinterpret_cast<uint2*>(dst_row + (size_t)768u * 2048u + (size_t)(rs * 128 + tid) * 128u + (size_t)b0) = make_uint2(s0, s1);
    }
}

__global__ void k_copy_w2_u4_batch(const uint8_t* __restrict__ tmp_base, W2PtrBatch4 ptrs) {
    constexpr size_t W2_BYTES = 6u * 128u * 2176u;
    constexpr int n = (int)(W2_BYTES / 16u);
    const uint4* s = reinterpret_cast<const uint4*>(tmp_base + (size_t)blockIdx.y * W2_BYTES);
    uint4* d = reinterpret_cast<uint4*>(ptrs.p[blockIdx.y]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) d[i] = s[i];
}
#endif

void set_expert_rows(int t) { g_cur_T = t; }
void set_expert_shapes(int w1r, int w2p, int int8) { g_w1r = w1r; g_w2p = w2p; g_expert_int8 = int8; }
void launch_unrepack_w2_col2row_batch(uint8_t* const* w2_devs, int count, uint8_t* w2_tmp, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    for (int off = 0; off < count; off += 4) {
        const int n = (count - off < 4) ? (count - off) : 4;
        W2PtrBatch4 b{};
        for (int i = 0; i < n; ++i) b.p[i] = w2_devs[off + i];
        k_unrepack_w2_col2row_batch<<<dim3(96, n), 256, 0, st>>>(b, w2_tmp);
        k_copy_w2_u4_batch<<<dim3(128, n), 256, 0, st>>>(w2_tmp, b);
    }
#else
    (void)w2_devs; (void)count; (void)w2_tmp; (void)st;
#endif
}
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st) {
    sc.z = z;  // the latent transform now happens inside the w1 kernel (no separate launch)
}
static int g_gguf_iq_experts = 0;
void set_gguf_iq_experts(bool on) { g_gguf_iq_experts = on ? 1 : 0; }
// host copy of the current MoE layer's expert codes: selects the sm_75 IMMA prefill path (iqexp)
static thread_local int g_iq_host_c1 = 0, g_iq_host_c2 = 0;
void set_iq_host_codes(int c1, int c2) { g_iq_host_c1 = (c1 >= 32 && c1 <= 46) ? c1 : 0; g_iq_host_c2 = (c2 >= 32 && c2 <= 46) ? c2 : 0; }

#if defined(STRATA_USE_HIP)
#include "ncx_hip_iq_repack.cuh"
#include "ncx_hip_iq.cuh"
void launch_decode_iq_h(int code, const uint8_t* src, int rows, int cols, __half* out, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (hipiq::launch_decode_iq_h_hip(code, src, n_sb, out, st)) return;
    k_decode_iq_mat<__half><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
}
void launch_decode_iq_to_q8_64(int code, const uint8_t* src, int rows, int cols, int8_t* wq, float* wsc, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (hipiq::launch_decode_iq_to_q8_64_hip(code, src, n_sb, wq, wsc, st)) return;
    k_decode_iq_to_q8_64<<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, wq, wsc);
}
void set_iq_dedup(bool) {}
void prealloc_verify_scratch() { (void)hipdedup::ensure_scratch(); }
void set_gguf_iq_layer_codes(int c1, int c2, const uint8_t* const* colw2_ptrs) { hipiq::set_layer_codes(c1, c2, colw2_ptrs); }
int hip_r4_code_for_iq(int code) { return hipiq::r4_code_for_iq(code); }
int launch_repack_iq_to_r4_hip(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st) {
    return hipiq::launch_repack_iq_to_r4(src_code, src, dst, total_blocks, st);
}
size_t hip_colw2_expert_bytes(int code) { return hipiq::colw2::expert_bytes(code); }
bool launch_repack_iq_to_colw2_hip(int code, const uint8_t* src, uint8_t* dst, cudaStream_t st) {
    return hipiq::colw2::launch_repack(code, src, dst, st);
}
bool launch_colw2_hip(int code, const ExpDesc* tab, const uint8_t* const* colw2_ptrs,
                      const int* d_ids, const int* d_pairs, int np, const float* hbuf, float* y, cudaStream_t st) {
    return hipiq::colw2::launch_w2(code, tab, colw2_ptrs, d_ids, d_pairs, np, hbuf, y, st);
}
#else
#include "ncx_iq_experts.cuh"
void set_iq_dedup(bool on) { iqexp::g_iq_dedup_default = on ? 1 : 0; }
void prealloc_verify_scratch() { (void)iqexp::ensure_vbuf(); }
#endif
bool reserve_expert_verify() {
#if defined(STRATA_USE_HIP)
    return true;
#else
    return iqexp::ensure_vbuf() != nullptr;
#endif
}

// Dedicated cleanroom GSQ-RCO IQ* / Q4_K / Q8_0 FP32 fallback (used only when sc.aq == nullptr or NCX_IQ_FP32=1)
__global__ void k_expert_iq_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                               const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        *reinterpret_cast<float4*>(xs + warp * 128 + lane * 4) =
            make_float4(__bfloat162float(zr[0]), __bfloat162float(zr[1]), __bfloat162float(zr[2]), __bfloat162float(zr[3]));
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * 2;
    const int sbb = iq_sb_bytes(d.c1);
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint8_t* row0 = d.base + (size_t)r0 * 3 * sbb;
    const uint8_t* row1 = row0 + (size_t)3 * sbb;
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        float xv[8];
        load_x8(xs + sbi * 256, lane, xv);
        acc0 += iq_lane_dot_sb_f32(d.c1, row0 + (size_t)sbi * sbb, xv, lane);
        acc1 += iq_lane_dot_sb_f32(d.c1, row1 + (size_t)sbi * sbb, xv, lane);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    }
    if (lane == 0) {
        h[(size_t)p * ROWS + r0 + 0] = acc0;
        h[(size_t)p * ROWS + r0 + 1] = acc1;
    }
}

__global__ void k_expert_iq_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                               const float* __restrict__ hbuf, float clamp_scale, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ float xs[];  // 4096 floats
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) =
            make_float4(act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                        act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale));
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    const int sbb = iq_sb_bytes(d.c2);
    __shared__ float part[8][4];
    const int r0 = blockIdx.x * 4;
    float x0[8], x1[8];
    load_x8(xs + warp * 256, lane, x0);
    load_x8(xs + (warp + 8) * 256, lane, x1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t* rowp = base + (size_t)(r0 + j) * 16 * sbb;
        float v = iq_lane_dot_sb_f32(d.c2, rowp + (size_t)warp * sbb, x0, lane) +
                  iq_lane_dot_sb_f32(d.c2, rowp + (size_t)(warp + 8) * sbb, x1, lane);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[warp][j] = v;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
        y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
    }
}

// run the pairs in d_pairs[0..np) (or all T*K10 pairs when d_pairs == nullptr); tab is indexed by expert id
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0) return;
    static const int x_skip = std::getenv("NCX_X_SKIP") ? std::atoi(std::getenv("NCX_X_SKIP")) : 0;  // sp-moe experiment: 1 = skip the expert kernels (garbage output, upper bound of what a faster kernel can give)
    if (x_skip == 1) return;
    if (g_gguf_iq_experts) {
#if defined(STRATA_USE_HIP)
        if (hipiq::try_launch_expert_pairs_iq_hip(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, st, g_expert_mode, g_cur_T)) {
            return;
        }
#else
        static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
        if (!iq_fp32 && sc.aq != nullptr) {
            iqexp::launch_iq_experts(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, st);
            return;
        }
#endif
        if (g_expert_mode != 2) {
            k_expert_iq_w1<<<dim3(4096 / 16, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, K10, sc.h);
        }
        if (g_probe) g_probe("x_w1");
        if (g_expert_mode != 1) {
            k_expert_iq_w2<<<dim3(768 / 4, np), 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.y);
        }
        if (g_probe) g_probe("x_w2");
        return;
    }
    if (!g_grouped_dp4a && launch_expert_pairs_grouped_h(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (launch_expert_pairs_grouped(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (g_probe) g_probe("x_prep");
    if (g_expert_i8 && sc.aq && sc.as) {
#if defined(STRATA_USE_HIP)
        if (g_cur_T >= 2 && g_cur_T <= 8 &&
            hipdedup::try_launch_dedup(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st, g_expert_mode, g_expert_i8)) {
            if (g_probe) g_probe("x_w2");
            return;
        }
#endif
        sm86q::launch_pairs_q(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st, g_expert_mode, g_expert_i8);
        if (g_probe) g_probe("x_w2");
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (launch_expert_pairs_f16(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
#endif
    if (g_expert_mode != 2) {
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
            const dim3 g1(4096 / (8 * g_w1r), chunk);
            if (g_expert_int8) {
                switch (g_w1r) {
                    case 1: k_expert_w1q<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
                    case 2: k_expert_w1q<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
                    default: k_expert_w1q<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
                }
            } else switch (g_w1r) {
                case 1: k_expert_w1<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
                case 2: k_expert_w1<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
                default: k_expert_w1<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0); break;
            }
        }
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
            const dim3 g2(768 / (8 * g_w2p), chunk);
            if (g_expert_int8) {
                switch (g_w2p) {
                    case 1: k_expert_w2q<1><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
                    case 2: k_expert_w2q<2><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
                    default: k_expert_w2q<4><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
                }
            } else switch (g_w2p) {
                case 1: k_expert_w2<1><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
                case 2: k_expert_w2<2><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
                default: k_expert_w2<4><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0); break;
            }
        }
    }
    if (g_probe) g_probe("x_w2");
}
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    // P15: FP64 summation on prefill (T > 8) makes forward() and prefill_super() bit-identical regardless of VRAM pool order;
    // decode/verify (T <= 8) keeps exact FP32 summation.
    if (T > 8) k_expert_combine_f64<<<T, 256, 0, st>>>(y, wts, K10, z_out);
    else       k_expert_combine<<<T, 256, 0, st>>>(y, wts, K10, z_out);
#else
    k_expert_combine_hip_3x<<<dim3(3, T), 256, 0, st>>>(y, wts, K10, z_out);
#endif
    if (g_probe) g_probe("x_combine");
}
void launch_expert_combine_accum(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                 float* z_acc, bool first_group, cudaStream_t st) {
    k_expert_combine_accum<<<T, 256, 0, st>>>(tab, ids, y, wts, K10, z_acc, first_group ? 1 : 0);
}
void launch_expert_combine_accum_f64(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                     double* z_acc, bool first_group, cudaStream_t st) {
    k_expert_combine_accum_f64<<<T, 256, 0, st>>>(tab, ids, y, wts, K10, z_acc, first_group ? 1 : 0);
}
bool launch_gemv_iq_argmax_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                               float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    return hipiq::launch_gemv_iq_argmax_hip(code, raw, x, M, N, K, scratch_f32, out_id, out_val, st);
#else
    (void)code; (void)raw; (void)x; (void)M; (void)N; (void)K; (void)scratch_f32; (void)out_id; (void)out_val; (void)st;
    return false;
#endif
}
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st) {
    const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 65535);
    k_f32_to_bf16<<<blocks, 256, 0, st>>>(src, dst, n);
}
void launch_f64_to_bf16(const double* src, __nv_bfloat16* dst, size_t n, cudaStream_t st) {
    const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 65535);
    k_f64_to_bf16<<<blocks, 256, 0, st>>>(src, dst, n);
}
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st) {
    g_cur_T = T;
    launch_expert_prep(z, T, sc, st);
    launch_expert_pairs(tab, d_ids, nullptr, T * K10, K10, clamp_scale, e8p, sc, st);
    launch_expert_combine(sc.y, d_wts, T, K10, z_out, st);
}

// ------------------------------------------------------------------------------------------------
// Compressed trunk: S8_K tensors are re-laid out on the GPU as int8 q[N][K] + float eff[N][K/64] and applied with
// an int8 GEMV (M <= 8 tokens) or dequantised to BF16 scratch for cuBLAS (M > 8). The tensor is stored FWHT-rotated:
// W x = W' (H x), so the activation gets the 128-block Walsh-Hadamard transform first.
// ------------------------------------------------------------------------------------------------
__global__ void k_relayout_s8(const uint8_t* __restrict__ raw, int8_t* __restrict__ q, float* __restrict__ sc) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 256
    const uint8_t* p = raw + sb * 262;
    q[sb * 256 + t] = (int8_t)p[6 + t];
    if (t < 4) {
        const float D = ld_half_le(p);
        sc[sb * 4 + t] = D * ((float)p[2 + t] * (1.0f / 255.0f));
    }
}
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st) {
    k_relayout_s8<<<(unsigned)nsb, 256, 0, st>>>(raw, q, sc);
}

// x bf16 [M,K] -> xh float [M,K] (FWHT128 per block when fwht)
__global__ void k_xprep(const __nv_bfloat16* __restrict__ x, int K, int fwht, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st) {
    k_xprep<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, xh);
}
// nc-fastmtp: the same with the clamped relu^2 applied in float before the transform, exactly as the fused single-row GEMV (k_gemv_q8f<ACT>) does,
// so a row of a window gives the bits it gives alone (the bf16 round trip of nc_clamped_relu2_inplace made them differ).
__global__ void k_xprep_act(const __nv_bfloat16* __restrict__ x, int K, int fwht, float cs, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = act_relu2(__bfloat162float(x[(size_t)m * K + cb + tid]), cs);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st) {
    k_xprep_act<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, cs, xh);
}

// nc-fastmtp: RW weight rows per warp. A window's rows share every weight load AND every activation load across the RW rows, so the L1 traffic of
// the activations (the cost of an extra window row: 64 B of x per row per 16 weights) drops RW times. Each (row, m) keeps the exact arithmetic of the
// one-row kernel (same chunk order, same fmaf chain, same shuffle tree): the bits do not change.
template <int MT, int KT, int RW, typename OutT>
__global__ void k_gemv_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, const float* __restrict__ xh, int M, int N,
                          int K_unused, OutT* __restrict__ y) {
    constexpr int K = KT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    if (row0 >= N) return;
    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
    }
    const int8_t* qr[RW];
    const float* sr[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);  // rows past N read the last row and are not written
        qr[r] = q + (size_t)row * K;
        sr[r] = sc + (size_t)row * (K >> 6);
    }
    #pragma unroll
    for (int c = 0; c < (K & ~511); c += 512) {
        const int base = c + lane * 16;
        uint4 qq[RW];
        float e[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            qq[r] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + base));
            e[r] = sr[r][base >> 6];
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                float4 xv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) xv[i] = xp[i];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[r]);
                    float s = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s = fmaf((float)qb[4 * i + 0], xv[i].x, s);
                        s = fmaf((float)qb[4 * i + 1], xv[i].y, s);
                        s = fmaf((float)qb[4 * i + 2], xv[i].z, s);
                        s = fmaf((float)qb[4 * i + 3], xv[i].w, s);
                    }
                    acc[r][m] = fmaf(e[r], s, acc[r][m]);
                }
            }
        }
    }
    if constexpr ((KT & 256) != 0) {
        if (lane < 16) {
            const int base = (K & ~511) + lane * 16;
            uint4 qq[RW];
            float e[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                qq[r] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + base));
                e[r] = sr[r][base >> 6];
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                    float4 xv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = xp[i];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[r]);
                        float s = 0.f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s = fmaf((float)qb[4 * i + 0], xv[i].x, s);
                            s = fmaf((float)qb[4 * i + 1], xv[i].y, s);
                            s = fmaf((float)qb[4 * i + 2], xv[i].z, s);
                            s = fmaf((float)qb[4 * i + 3], xv[i].w, s);
                        }
                        acc[r][m] = fmaf(e[r], s, acc[r][m]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float a = acc[r][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && m < M && row0 + r < N) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
        }
    }
}
template <typename OutT>
static void gemv_dispatch(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, OutT* y, cudaStream_t st) {
    static const int rw_env = std::getenv("NCX_GEMV_RW") ? std::atoi(std::getenv("NCX_GEMV_RW")) : 4;
    const int RWV = (M >= 2 && rw_env >= 4) ? 4 : ((M >= 2 && rw_env >= 2) ? 2 : 1);
    const dim3 grid((N + 8 * RWV - 1) / (8 * RWV));
#define NCX_GEMV_MT(MTV, KTV)                                                                                \
    do {                                                                                                     \
        if (RWV == 4) k_gemv_q8<MTV, KTV, 4, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);           \
        else if (RWV == 2) k_gemv_q8<MTV, KTV, 2, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);      \
        else k_gemv_q8<MTV, KTV, 1, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);                    \
    } while (0)
#define NCX_GEMV_K(MTV)                                                                   \
    switch (K) {                                                                          \
        case 768: NCX_GEMV_MT(MTV, 768); break;                                           \
        case 1536: NCX_GEMV_MT(MTV, 1536); break;                                         \
        case 2048: NCX_GEMV_MT(MTV, 2048); break;                                         \
        case 3072: NCX_GEMV_MT(MTV, 3072); break;                                         \
        case 4096: NCX_GEMV_MT(MTV, 4096); break;                                         \
        case 6144: NCX_GEMV_MT(MTV, 6144); break;                                         \
        case 12288: NCX_GEMV_MT(MTV, 12288); break;                                       \
        default: std::fprintf(stderr, "gemv: unsupported K=%d\n", K); std::abort();       \
    }
    if (M <= 1) { NCX_GEMV_K(1) }
    else if (M <= 2) { NCX_GEMV_K(2) }
    else if (M <= 4) { NCX_GEMV_K(4) }
    else { NCX_GEMV_K(8) }
#undef NCX_GEMV_K
#undef NCX_GEMV_MT
}
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    gemv_dispatch<__nv_bfloat16>(q, sc, xh, M, N, K, y, st);
}
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st) {
    gemv_dispatch<float>(q, sc, xh, M, N, K, y, st);
}

// Fused single-token GEMV: the block first turns x (bf16) into float in smem - optionally through the clamped relu^2 and the
// 128-point Hadamard transform - then every warp does its rows of the int8 matrix. Saves the xprep / relu^2 launches.
template <int KT, bool ACT, typename OutT, bool WR = false>
__global__ void k_gemv_q8f(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N, int fwht,
                           float clamp_scale, OutT* __restrict__ y, WrArgs wr) {
    constexpr int K = KT, NC = K / 512;
    __shared__ __align__(16) float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    // sp-trunk: the weight words of the row are requested first, so the DRAM latency overlaps the activation prologue (same arithmetic as before)
    uint4 qq[NC];
    float ee[NC];
    if (row < N) {
        const int8_t* qr0 = q + (size_t)row * K;
        const float* sr0 = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr0 + base));
            ee[c] = sr0[base >> 6];
        }
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: x is the output of the previous kernel; the weights above are not
    for (int ch = warp; ch < K / 128; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (row >= N) return;
    float acc = 0.f;
    #pragma unroll
    for (int cc = 0; cc < NC; ++cc) {
        const int c = cc * 512;
        const int base = c + lane * 16;
        const float e = ee[cc];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[cc]);
        const float4* xp = reinterpret_cast<const float4*>(xs + base);
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 xv = xp[i];
            s = fmaf((float)qb[4 * i + 0], xv.x, s);
            s = fmaf((float)qb[4 * i + 1], xv.y, s);
            s = fmaf((float)qb[4 * i + 2], xv.z, s);
            s = fmaf((float)qb[4 * i + 3], xv.w, s);
        }
        acc = fmaf(e, s, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if constexpr (WR) {
            // sp-trunk: the residual write of the wide streams (nc_wide_write, T = 1) fused into the epilogue: same per-element arithmetic as k_wide_write_v4
            float u = __bfloat162float(__float2bfloat16_rn(acc));
            if (wr.extra) u += __bfloat162float(wr.extra[row]);
            const float sg0 = 1.0f / (1.0f + expf(-wr.wp[0])), sg1 = 1.0f / (1.0f + expf(-wr.wp[1])), sg2 = 1.0f / (1.0f + expf(-wr.wp[2]));
            const float w0 = 2.0f * sg0, w1 = 2.0f * sg1, w2 = 2.0f * sg2;
            const float r0 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[0])));
            const float r1 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[1])));
            const float r2 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[2])));
            wr.streams[row] = fmaf(wr.streams[row], r0, w0 * u);
            wr.streams[N + row] = fmaf(wr.streams[N + row], r1, w1 * u);
            wr.streams[2 * N + row] = fmaf(wr.streams[2 * N + row], r2, w2 * u);
        } else {
            y[row] = cvt_out<OutT>(acc);
        }
    }
}
// sp-trunk: L2 warm-up. A kernel on a side stream reads the weights of the NEXT layer while the current layer's latency-bound chain runs, so that
// the trunk GEMVs find their rows in L2 instead of paying the cold DRAM start (a cold 57 MB read costs 60 us, 20 us of it fixed ramp).
__global__ void __launch_bounds__(256) k_l2_prefetch(const uint4* __restrict__ p, size_t n16, unsigned* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { const uint4 a = p[i]; acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
// variant with the PTX prefetch hint (no registers held, no waiting on the data): one 128 B line per request
__global__ void __launch_bounds__(256) k_l2_prefetch_ptx(const uint8_t* __restrict__ p, size_t nlines) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nlines; i += stride)
#if !defined(STRATA_USE_HIP)  // PTX prefetch hint: NVIDIA only (HIP has no PTX; the hint is a no-op there, NCX_PF_PTX is opt-in anyway)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i * 128));
#else
        (void)p;
#endif
}
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st) {
    static const bool use_ptx = std::getenv("NCX_PF_PTX") != nullptr && std::atoi(std::getenv("NCX_PF_PTX")) != 0;
    if (use_ptx) {
        if (bytes >= 128) k_l2_prefetch_ptx<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint8_t*>(p), bytes / 128);
        return;
    }
    const size_t n16 = bytes / 16;
    if (n16 == 0) return;
    k_l2_prefetch<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint4*>(p), n16, sink);
}
bool gemv_fused_supported(int K) { return K == 1536 || K == 2048 || K == 3072 || K == 4096 || K == 6144; }
#include "ncx_sm86_trunk.cuh"
#if !defined(STRATA_USE_HIP)
#include "ncx_oldtc.cuh"  // sp-pp-old: FP16 tensor-core prefill helpers for sm_70 / sm_75
#else
__global__ void k_bf16_to_h_hip(const __nv_bfloat16* x, __half* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (n) k_bf16_to_h_hip<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
}
template <typename OutT>
__global__ void k_slice_out_hip(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * (size_t)nn) return;
    const int row = (int)(i / (size_t)nn), col = (int)(i % (size_t)nn);
    const float v = c[i];
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) y[(size_t)row * (size_t)N + n0 + col] = __float2bfloat16(v);
    else y[(size_t)row * (size_t)N + n0 + col] = v;
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_hip<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_hip<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
template <typename OutT>
__global__ void k_slice_out_h_hip(const __half* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * (size_t)nn) return;
    const int row = (int)(i / (size_t)nn), col = (int)(i % (size_t)nn);
    const float v = __half2float(c[i]);
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) y[(size_t)row * (size_t)N + n0 + col] = __float2bfloat16(v);
    else y[(size_t)row * (size_t)N + n0 + col] = v;
}
void launch_slice_out_h_bf16(const __half* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_h_hip<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_h_f32(const __half* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_h_hip<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
#endif
#include "ncx_pp_trunk.cuh"
#include "ncx_pp_trunk_dp4a.cuh"
#include "ncx_qsub_trunk.cuh"
#include "ncx_hip_trunk.cuh"
#if defined(STRATA_USE_HIP)
#include "ncx_hip_gemm.cuh"  // AMD: native Wave32 INT8 WMMA (gfx11/12) & fdot2 (gfx103x) prefill GEMM for S8_K and S4_K
#endif
void launch_gemv_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (code == DC_S4) {
        if (act ? hipq::try_launch_lds_tb<DC_S4, true, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st)
                : hipq::try_launch_lds_tb<DC_S4, false, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st))
            return;
    }
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
void launch_gemv_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                          const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    if (!act && code == DC_S4 && hipq::try_launch_lds_tb<DC_S4, false, float>(raw, nullptr, sd, su, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
template <bool ACT, typename OutT>
static void gemv_fused_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    if (g_trunk_dp) { sm86q::launch_dm<ACT, OutT>(q, sc, x, 1, N, K, fwht, cs, y, st); return; }
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 2048: ncpdl::launch(k_gemv_q8f<2048, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        default: std::fprintf(stderr, "fused gemv: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st) {
    if (act) gemv_fused_dispatch<true, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
    else gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
}
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
    if (act) gemv_fused_dispatch<true, float>(q, sc, x, N, K, fwht, cs, y, st);
    else gemv_fused_dispatch<false, float>(q, sc, x, N, K, fwht, 0.f, y, st);
}
// sp-trunk: fused GEMV + residual write (x -> W x -> bf16 -> update of the wide streams); K = 1536 / 3072 / 4096 / 6144
template <bool ACT>
static void gemv_write_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, const WrArgs& wr, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    __nv_bfloat16* yn = nullptr;
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        default: std::fprintf(stderr, "fused gemv+write: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st) {
    if (act) gemv_write_dispatch<true>(q, sc, x, N, K, fwht, cs, wr, st);
    else gemv_write_dispatch<false>(q, sc, x, N, K, fwht, cs, wr, st);
}
// Ampere class: 1..8 rows with dp4a (ncx_sm86_trunk.cuh); the same arithmetic for every row count (K = 1536 / 3072 / 4096 / 6144)
// sp-trunk: plane scratch of the dp4a trunk GEMV, one slot for `main_st` and one for `second_st` (the mixer branch); called once at load
void dm_set_global(bool on) { sm86q::g_dm_global = on; }
void dm_init_slots(cudaStream_t second_st) {
    const int dev = sm86q::dm_cur_dev();
    if (second_st) sm86q::g_dm_stream1[dev] = second_st;
    if (!sm86q::dm_slots_ready()) {
        for (int i = 0; i < 2; ++i) {
            sm86q::DmSlot& s = sm86q::g_dm_slot[dev][i];
            if (!s.xh) {
                cudaMalloc(&s.xh, (size_t)8 * 12288);
                cudaMalloc(&s.xl, (size_t)8 * 12288);
                cudaMalloc(&s.xsc, (size_t)8 * 96 * sizeof(float));
            }
        }
    }
#if !defined(STRATA_USE_HIP)
    iqtrunk::ensure_slots(second_st);
#endif
#if defined(STRATA_USE_HIP)
    (void)hipdedup::ensure_scratch();
#endif
    (void)0;
}
bool gemv_dm_supported(int K) { return g_trunk_dp && (K == 768 || K == 1536 || K == 2048 || K == 3072 || K == 4096 || K == 6144 || K == 12288); }
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                         cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (act ? hipq::try_launch_lds_tb<DC_S8, true, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st)
            : hipq::try_launch_lds_tb<DC_S8, false, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st))
        return;
#endif
    if (act) sm86q::launch_dm<true, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
    else sm86q::launch_dm<false, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
}
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    if (!act && hipq::try_launch_lds_tb<DC_S8, false, float>(q, sc, nullptr, nullptr, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    if (act) sm86q::launch_dm<true, float>(q, sc, x, M, N, K, fwht, cs, y, st);
    else sm86q::launch_dm<false, float>(q, sc, x, M, N, K, fwht, 0.f, y, st);
}

// ncx gbench: trunk GEMV variants on the real shapes with rotating weight buffers (the memory-side cache must not serve the repeats)
int gemv_bench_main() {
    struct Shape { int N, K; const char* what; };
    const Shape shapes[] = {{18528, 3072, "gdp in"}, {3072, 1536, "gdp wo"}, {4096, 3072, "dsa wq / shared w1"}, {3072, 4096, "dsa wo / shared w2"},
                            {12288, 3072, "dense w1"}, {3072, 12288, "dense w2"}, {262144, 3072, "lm head"}};
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    {   // host-side cost of one launch of a real kernel (tiny grid, so the GPU is never the limit)
        int8_t* q = nullptr; float* sc = nullptr; __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&q, 64 * 1536); cudaMalloc(&sc, 64 * 24 * 4); cudaMalloc(&x, 1536 * 2); cudaMalloc(&y, 64 * 2);
        cudaMemset(q, 1, 64 * 1536); cudaMemset(sc, 0, 64 * 24 * 4); cudaMemset(x, 0, 3072);
        for (int w = 0; w < 200; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        cudaDeviceSynchronize();
        const int n = 3000;
        auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < n; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        auto t1 = std::chrono::steady_clock::now();
        cudaDeviceSynchronize();
        auto t2 = std::chrono::steady_clock::now();
        std::printf("host launch cost of k_gemv_q8f (tiny grid): issue %.2f us/launch, with sync %.2f us/launch\n",
                    std::chrono::duration<double, std::micro>(t1 - t0).count() / n, std::chrono::duration<double, std::micro>(t2 - t0).count() / n);
        cudaFree(q); cudaFree(sc); cudaFree(x); cudaFree(y);
    }
    for (const Shape& s : shapes) {
        if (!gemv_fused_supported(s.K)) continue;
        const size_t wb = (size_t)s.N * s.K;
        const int nb = (int)std::max<size_t>(1, (size_t)(std::getenv("NCX_GB_MB") ? std::atoi(std::getenv("NCX_GB_MB")) : 768) * (1u << 20) / wb);
        std::vector<int8_t*> q((size_t)nb);
        std::vector<float*> sc((size_t)nb);
        for (int i = 0; i < nb; ++i) {
            cudaMalloc(&q[(size_t)i], wb);
            cudaMalloc(&sc[(size_t)i], wb / 64 * 4);
            cudaMemset(q[(size_t)i], 0x11 + i, wb);
            std::vector<float> h(wb / 64, 0.01f);
            cudaMemcpy(sc[(size_t)i], h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        }
        __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&x, (size_t)s.K * 2);
        cudaMalloc(&y, (size_t)s.N * 2);
        {
            std::vector<uint16_t> hx((size_t)s.K);
            for (size_t i = 0; i < hx.size(); ++i) { const float f = 0.5f * std::sin(0.37f * (float)i); uint32_t u; std::memcpy(&u, &f, 4); hx[i] = (uint16_t)(u >> 16); }
            cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        }
        const double mb = (double)wb * (1.0 + 4.0 / 64.0) / 1e6;
        std::printf("N=%d K=%d (%s) %.1f MB\n", s.N, s.K, s.what, mb);
        auto run = [&](const char* name, auto&& fn) {
            const int it = 60;
            for (int w = 0; w < 6; ++w) fn(w % nb);
            cudaEventRecord(a, 0);
            for (int w = 0; w < it; ++w) fn(w % nb);
            cudaEventRecord(b, 0);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::vector<uint16_t> hy(8);
            cudaMemcpy(hy.data(), y, 16, cudaMemcpyDeviceToHost);
            std::printf("   %-28s %8.1f us  %6.0f GB/s\n", name, 1000.0 * ms / it, mb * 1e6 / (1e-3 * ms / it) / 1e9);
        };
        const bool fw = true;
        run("current k_gemv_q8f", [&](int i) { gemv_fused_dispatch<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
        if (s.K != 12288) {
            run("sm86 dm (x16)", [&](int i) { sm86q::launch_dm<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, 1, s.N, s.K, fw, 0.f, y, 0); });
            for (int rw : {1, 2, 4})
                for (int x16 : {1, 0}) {
                    char nm[64];
                    std::snprintf(nm, sizeof nm, "hip q8h rw=%d %s", rw, x16 ? "x16" : "x8");
                    run(nm, [&](int i) { hipq::launch_h<false, __nv_bfloat16>(rw, x16 != 0, q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
                }
        }
        for (int i = 0; i < nb; ++i) { cudaFree(q[(size_t)i]); cudaFree(sc[(size_t)i]); }
        cudaFree(x);
        cudaFree(y);
    }
    return 0;
}

// CPU-computed expert outputs go into their pair rows of the y buffer (the combine kernel then sums all ten per token)
__global__ void k_scatter_rows(const float* __restrict__ src, const int* __restrict__ pidx, int n, float* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n) return;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) y[(size_t)pidx[r] * 768 + j] = src[(size_t)r * 768 + j];
}
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st) {
    if (n > 0) k_scatter_rows<<<n, 256, 0, st>>>(src, pidx, n, y);
}

// kbench helper: plain 16-byte streaming read of the selected slabs (upper bound of what any expert kernel can reach at this size)
__global__ void k_stream_slabs(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np, const uint32_t* __restrict__ nbytes,
                               unsigned long long* __restrict__ sink) {
    const int p = blockIdx.y;
    if (p >= np) return;
    const uint4* b = reinterpret_cast<const uint4*>(tab[ids[p]].base);
    const uint32_t n16 = nbytes[p] / 16;
    unsigned long long acc = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
        const uint4 v = ncx_ldcs_u4(b + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x123456789ull) sink[0] = acc;
}
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st) {
    k_stream_slabs<<<dim3(blocks_x, np), 256, 0, st>>>(tab, ids, np, nbytes, sink);
}

// Draft head helper: per row of n floats -> top-8 positions + values (descending) and the softmax maximum 1 / sum(exp(x - max)).
// One block of 256 threads per row; 8 block-wide argmax rounds that skip the already chosen positions.
__global__ void k_top8_softmax(const float* __restrict__ lg, int n, int* __restrict__ top_pos, float* __restrict__ top_val, float* __restrict__ pmax) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int chosen[8];
    __shared__ float red[256];
    __shared__ int redi[256];
    const float* row = lg + (size_t)blockIdx.x * n;
    const int tid = threadIdx.x;
    for (int r = 0; r < 8; ++r) {
        float bv = -3.0e38f;
        int bi = -1;
        for (int i = tid; i < n; i += 256) {
            bool skip = false;
            for (int c = 0; c < r; ++c) skip |= (chosen[c] == i);
            const float v = row[i];
            if (!skip && v > bv) { bv = v; bi = i; }
        }
        red[tid] = bv;
        redi[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = red[tid + s];
                const int oi = redi[tid + s];
                if (ov > red[tid] || (ov == red[tid] && oi >= 0 && (redi[tid] < 0 || oi < redi[tid]))) { red[tid] = ov; redi[tid] = oi; }
            }
            __syncthreads();
        }
        if (tid == 0) { chosen[r] = redi[0]; sv[r] = red[0]; si[r] = redi[0]; }
        __syncthreads();
    }
    const float mx = sv[0];
    float se = 0.f;
    for (int i = tid; i < n; i += 256) se += __expf(row[i] - mx);
    red[tid] = se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) pmax[blockIdx.x] = 1.0f / red[0];
    if (tid < 8) {
        top_pos[blockIdx.x * 8 + tid] = si[tid];
        top_val[blockIdx.x * 8 + tid] = sv[tid];
    }
}
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st) {
    k_top8_softmax<<<rows, 256, 0, st>>>(lg, n, top_pos, top_val, pmax);
}

// q8 -> BF16 [N,K] (with the inverse FWHT128 over the columns), block per row
__global__ void k_dequant_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __nv_bfloat16* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2bfloat16_rn(v);
        __syncthreads();
    }
}
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st) {
    k_dequant_q8<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

// nc-fastmtp: the indexer's top-k rows come out of k_dsa_radix_topk / k_dsa_emit11 in the order threads won an atomicAdd, so the
// attention summed the chosen keys in a different order from run to run (and from a window to a single row). Sort every row ascending
// (the set is exact; invalid -1 entries go last) so the bits depend only on the data. One block per row, n <= 2048.
__global__ void k_sort_topk_rows(int32_t* __restrict__ rows, int topk) {
    __shared__ int32_t s[2048];
    int32_t* r = rows + (size_t)blockIdx.x * topk;
    const int tid = threadIdx.x;  // 1024 threads, two elements each
    for (int i = tid; i < 2048; i += 1024) {
        int32_t v = i < topk ? r[i] : 0x7fffffff;
        s[i] = v < 0 ? 0x7fffffff : v;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    const int32_t a = s[i], b = s[ixj];
                    if ((a > b) == up) { s[i] = b; s[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 1024) r[i] = s[i] == 0x7fffffff ? -1 : s[i];
}
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st) {
    if (topk > 2048) { std::fprintf(stderr, "launch_sort_topk_rows: topk %d > 2048\n", topk); std::abort(); }
    k_sort_topk_rows<<<nrows, 1024, 0, st>>>(rows, topk);
}

__device__ __forceinline__ uint32_t ncx_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
// nc-fastmtp: deterministic exact top-k of the indexer scores, one block per row, rows up to 8192 keys.
// The indexer score is sum_h w_h relu(dot_h), so many positions score exactly 0 and tie at the k-th place; the library selection
// kept whichever tied positions won an atomicAdd, so a row's keys changed from run to run and between a window and a single row.
// Here: the same 4-pass radix search finds the threshold key and how many keys equal to it are needed, then ONE ordered pass emits
// the keys above the threshold and the FIRST needed tied keys by position, ascending. The output is sorted and tie-stable.
__global__ void k_topk_det(const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;  // 256
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    const float* s_row = scores + (int64_t)t * stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_out, s_ties;
    __shared__ uint32_t s_wsel[8], s_weq[8];
    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_out = 0; s_ties = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            const uint32_t key = ncx_ord_u32(s_row[j]);
            if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem, chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const uint32_t need_ties = s_rem;
    const int lane = tid & 31, warp = tid >> 5;
    for (int base = 0; base < kv_len; base += blockDim.x) {
        const int j = base + tid;
        uint32_t gt = 0, eq = 0;
        if (j < kv_len) {
            const uint32_t key = ncx_ord_u32(s_row[j]);
            gt = key > thresh;
            eq = key == thresh;
        }
        const uint32_t bq = __ballot_sync(0xffffffffu, eq);
        const uint32_t bg = __ballot_sync(0xffffffffu, gt);
        const uint32_t below = (1u << lane) - 1u;
        if (lane == 0) { s_weq[warp] = __popc(bq); }
        __syncthreads();
        // ties taken before this thread = the chunk's ties in lower warps and lanes, on top of the earlier chunks'
        uint32_t eq_before = s_ties + __popc(bq & below);
        for (int w = 0; w < warp; ++w) eq_before += s_weq[w];
        const bool take_eq = eq && eq_before < need_ties;
        const uint32_t sel = gt || take_eq;
        const uint32_t bs = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wsel[warp] = __popc(bs);
        __syncthreads();
        uint32_t pos = s_out + __popc(bs & below);
        for (int w = 0; w < warp; ++w) pos += s_wsel[w];
        if (sel && (int)pos < topk) dst[pos] = j;
        (void)bg;
        __syncthreads();
        if (tid == 0) {
            uint32_t ts = 0, so = 0;
            for (int w = 0; w < 8; ++w) { ts += s_weq[w]; so += s_wsel[w]; }
            s_ties += ts;
            s_out += so;
        }
        __syncthreads();
    }
}
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    k_topk_det<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}
}  // namespace ncx
#include "ncx_hip_mqa_r2.cuh"  // RDNA2: one-wave dot2 prompt attention over a Q8_0 K/V cache (default ON on gfx103x, #12018)
namespace ncx {
bool launch_mqa_prefill_r2_q8(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                              int pos_start, int T, int n_heads, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    return mqar2::launch_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, st);
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start; (void)T; (void)n_heads; (void)st;
    return false;
#endif
}

#include "ncx_mtp_kernels.cuh"

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace ncx

#include "ncx_gdp_prefill.cuh"
#include "ncx_dsa_prefill.cuh"
#include "ncx_topk_par.cuh"

namespace ncx {

bool reserve_gdp_halo(int T) { return gdppp::reserve_gdp_halo(T); }

void launch_gdp_prefill_fused(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                              const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                              float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                              void* wy_ws, size_t wy_ws_bytes,
                              int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    gdppp::launch_gdp_prefill_fused_impl(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias, ssm, o_norm_w, d_o, d_onorm,
                                         wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
}

void launch_gdp_verify_ro(const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                          int8_t* xq_out, float* xsc_out) {
    gdppp::launch_gdp_verify_ro_impl(desc, o_norm_w, d_o, d_onorm, T, H, decay_lower_bound, eps, st, xq_out, xsc_out);
}

void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, int n_commit, int H, float decay_lower_bound, cudaStream_t st) {
    gdppp::launch_gdp_commit_impl(d_descs, n_layers, n_commit, H, decay_lower_bound, st);
}

// ------------------------------------------------------------------------------------------------
// Fused wide-residual step: write (update [+ extra_update]) into 3 wide streams + 0, 1, or 2
// wide-read + RMSNorm outputs from the updated register values in ONE PDL-overlapped launch.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float ws_bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float2 ws_bf162_to_f32x2(uint32_t bits) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&bits);
    return make_float2(__bfloat162float(p[0]), __bfloat162float(p[1]));
}
__device__ __forceinline__ uint32_t ws_f32x2_to_bf162(float a, float b) {
    __nv_bfloat16 p[2];
    p[0] = __float2bfloat16_rn(a);
    p[1] = __float2bfloat16_rn(b);
    uint32_t r;
    memcpy(&r, p, 4);
    return r;
}

template <int K4, int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(256) k_wide_step_v4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;

    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
        w0 = prebaked ? write_param[0] : (2.0f * gdppp::fm_sigmoid(write_param[0]));
        w1 = prebaked ? write_param[1] : (2.0f * gdppp::fm_sigmoid(write_param[1]));
        w2 = prebaked ? write_param[2] : (2.0f * gdppp::fm_sigmoid(write_param[2]));
        r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]));
        r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]));
        r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]));
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0[K4];
    uint2 wreg1[NREADS >= 2 ? K4 : 1];
    if constexpr (NREADS >= 1) {
        f0a = prebaked ? rp0[0] : gdppp::fm_sigmoid(rp0[0]);
        f0b = prebaked ? rp0[1] : gdppp::fm_sigmoid(rp0[1]);
        f0c = prebaked ? rp0[2] : gdppp::fm_sigmoid(rp0[2]);
        const uint2* p0 = reinterpret_cast<const uint2*>(nw0);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg0[k] = (i < H4) ? p0[i] : make_uint2(0u, 0u);
        }
    }
    if constexpr (NREADS >= 2) {
        f1a = prebaked ? rp1[0] : gdppp::fm_sigmoid(rp1[0]);
        f1b = prebaked ? rp1[1] : gdppp::fm_sigmoid(rp1[1]);
        f1c = prebaked ? rp1[2] : gdppp::fm_sigmoid(rp1[2]);
        const uint2* p1 = reinterpret_cast<const uint2*>(nw1);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg1[k] = (i < H4) ? p1[i] : make_uint2(0u, 0u);
        }
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* u4 = DO_WRITE ? (reinterpret_cast<const uint2*>(update) + (int64_t)t * H4) : nullptr;
    const uint2* e4 = (DO_WRITE && extra_update) ? (reinterpret_cast<const uint2*>(extra_update) + (int64_t)t * H4) : nullptr;

    float4 xr0[NREADS >= 1 ? K4 : 1];
    float4 xr1[NREADS >= 2 ? K4 : 1];
    float ssq0 = 0.0f, ssq1 = 0.0f;

    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            if constexpr (DO_WRITE) {
                const uint2 ub = u4[i];
                float2 u01 = ws_bf162_to_f32x2(ub.x);
                float2 u23 = ws_bf162_to_f32x2(ub.y);
                if (e4 != nullptr) {
                    const uint2 eb = e4[i];
                    const float2 e01 = ws_bf162_to_f32x2(eb.x);
                    const float2 e23 = ws_bf162_to_f32x2(eb.y);
                    u01.x += e01.x; u01.y += e01.y;
                    u23.x += e23.x; u23.y += e23.y;
                }
                a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
                a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
                b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
                b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
                c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
                c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
                st0[i] = a; st1[i] = b; st2[i] = c;
            }
            if constexpr (NREADS >= 1) {
                float4 m;
                m.x = ws_bf16_round(fmaf(a.x, f0a, fmaf(b.x, f0b, c.x * f0c)));
                m.y = ws_bf16_round(fmaf(a.y, f0a, fmaf(b.y, f0b, c.y * f0c)));
                m.z = ws_bf16_round(fmaf(a.z, f0a, fmaf(b.z, f0b, c.z * f0c)));
                m.w = ws_bf16_round(fmaf(a.w, f0a, fmaf(b.w, f0b, c.w * f0c)));
                xr0[k] = m;
                ssq0 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq0))));
            }
            if constexpr (NREADS >= 2) {
                float4 m;
                m.x = ws_bf16_round(fmaf(a.x, f1a, fmaf(b.x, f1b, c.x * f1c)));
                m.y = ws_bf16_round(fmaf(a.y, f1a, fmaf(b.y, f1b, c.y * f1c)));
                m.z = ws_bf16_round(fmaf(a.z, f1a, fmaf(b.z, f1b, c.z * f1c)));
                m.w = ws_bf16_round(fmaf(a.w, f1a, fmaf(b.w, f1b, c.w * f1c)));
                xr1[k] = m;
                ssq1 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq1))));
            }
        }
    }

    if constexpr (NREADS == 0) return;

    __shared__ float s_w0[8];
    __shared__ float s_w1[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 8) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 8) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
            s_w0[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t0, (float)H) + eps);
            if constexpr (NREADS >= 2) s_w1[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t1, (float)H) + eps);
        }
    }
    __syncthreads();

    if constexpr (NREADS >= 1) {
        const float inv0 = s_w0[0];
        uint2* o4 = reinterpret_cast<uint2*>(out0 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg0[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg0[k].y);
                const float4 m = xr0[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv0 * w01.x, m.y * inv0 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv0 * w23.x, m.w * inv0 * w23.y);
                o4[i] = ob;
            }
        }
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_w1[0];
        uint2* o4 = reinterpret_cast<uint2*>(out1 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg1[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg1[k].y);
                const float4 m = xr1[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv1 * w01.x, m.y * inv1 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv1 * w23.x, m.w * inv1 * w23.y);
                o4[i] = ob;
            }
        }
    }
}

#if !defined(STRATA_USE_HIP)
// 4-CTA Hopper/Blackwell cluster fused wide_step for H = 3072 (H4 = 768 = 4 * 192 threads -> 1 float4/thread, zero loop, 4x SM parallelism at T=1..8)
template <int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(192) k_wide_step_c4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps, bool prebaked) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int cr = (int)cl.block_rank();
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int H4 = 768;
    const int i = cr * 192 + tid;

    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
        w0 = prebaked ? write_param[0] : (2.0f * gdppp::fm_sigmoid(write_param[0]));
        w1 = prebaked ? write_param[1] : (2.0f * gdppp::fm_sigmoid(write_param[1]));
        w2 = prebaked ? write_param[2] : (2.0f * gdppp::fm_sigmoid(write_param[2]));
        r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]));
        r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]));
        r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]));
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0 = make_uint2(0u, 0u), wreg1 = make_uint2(0u, 0u);
    if constexpr (NREADS >= 1) {
        f0a = prebaked ? rp0[0] : gdppp::fm_sigmoid(rp0[0]);
        f0b = prebaked ? rp0[1] : gdppp::fm_sigmoid(rp0[1]);
        f0c = prebaked ? rp0[2] : gdppp::fm_sigmoid(rp0[2]);
        wreg0 = reinterpret_cast<const uint2*>(nw0)[i];
    }
    if constexpr (NREADS >= 2) {
        f1a = prebaked ? rp1[0] : gdppp::fm_sigmoid(rp1[0]);
        f1b = prebaked ? rp1[1] : gdppp::fm_sigmoid(rp1[1]);
        f1c = prebaked ? rp1[2] : gdppp::fm_sigmoid(rp1[2]);
        wreg1 = reinterpret_cast<const uint2*>(nw1)[i];
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    float4 a = st0[i];
    float4 b = st1[i];
    float4 c = st2[i];
    if constexpr (DO_WRITE) {
        const uint2 ub = reinterpret_cast<const uint2*>(update)[(int64_t)t * H4 + i];
        float2 u01 = ws_bf162_to_f32x2(ub.x);
        float2 u23 = ws_bf162_to_f32x2(ub.y);
        if (extra_update != nullptr) {
            const uint2 eb = reinterpret_cast<const uint2*>(extra_update)[(int64_t)t * H4 + i];
            const float2 e01 = ws_bf162_to_f32x2(eb.x);
            const float2 e23 = ws_bf162_to_f32x2(eb.y);
            u01.x += e01.x; u01.y += e01.y;
            u23.x += e23.x; u23.y += e23.y;
        }
        a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
        a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
        b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
        b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
        c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
        c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
        st0[i] = a; st1[i] = b; st2[i] = c;
    }
    if constexpr (NREADS == 0) return;

    float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float ssq0 = 0.0f, ssq1 = 0.0f;
    if constexpr (NREADS >= 1) {
        m0.x = ws_bf16_round(fmaf(a.x, f0a, fmaf(b.x, f0b, c.x * f0c)));
        m0.y = ws_bf16_round(fmaf(a.y, f0a, fmaf(b.y, f0b, c.y * f0c)));
        m0.z = ws_bf16_round(fmaf(a.z, f0a, fmaf(b.z, f0b, c.z * f0c)));
        m0.w = ws_bf16_round(fmaf(a.w, f0a, fmaf(b.w, f0b, c.w * f0c)));
        ssq0 = fmaf(m0.x, m0.x, fmaf(m0.y, m0.y, fmaf(m0.z, m0.z, m0.w * m0.w)));
    }
    if constexpr (NREADS >= 2) {
        m1.x = ws_bf16_round(fmaf(a.x, f1a, fmaf(b.x, f1b, c.x * f1c)));
        m1.y = ws_bf16_round(fmaf(a.y, f1a, fmaf(b.y, f1b, c.y * f1c)));
        m1.z = ws_bf16_round(fmaf(a.z, f1a, fmaf(b.z, f1b, c.z * f1c)));
        m1.w = ws_bf16_round(fmaf(a.w, f1a, fmaf(b.w, f1b, c.w * f1c)));
        ssq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, m1.w * m1.w)));
    }

    __shared__ float s_w0[6];
    __shared__ float s_w1[6];
    __shared__ float s_part[2];
    __shared__ float s_inv[2];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 6) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 6) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
            s_part[0] = t0;
            if constexpr (NREADS >= 2) s_part[1] = t1;
        }
    }
    cl.sync();
    if (tid == 0) {
        float g0 = 0.0f, g1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* peer = cl.map_shared_rank(s_part, r);
            g0 += peer[0];
            if constexpr (NREADS >= 2) g1 += peer[1];
        }
        s_inv[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(g0, (float)H) + eps);
        if constexpr (NREADS >= 2) s_inv[1] = gdppp::fm_rsqrtf(gdppp::fm_divf(g1, (float)H) + eps);
    }
    __syncthreads();
    if constexpr (NREADS >= 1) {
        const float inv0 = s_inv[0];
        const float2 w01 = ws_bf162_to_f32x2(wreg0.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg0.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m0.x * inv0 * w01.x, m0.y * inv0 * w01.y);
        ob.y = ws_f32x2_to_bf162(m0.z * inv0 * w23.x, m0.w * inv0 * w23.y);
        reinterpret_cast<uint2*>(out0 + (int64_t)t * H)[i] = ob;
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_inv[1];
        const float2 w01 = ws_bf162_to_f32x2(wreg1.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg1.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m1.x * inv1 * w01.x, m1.y * inv1 * w01.y);
        ob.y = ws_f32x2_to_bf162(m1.z * inv1 * w23.x, m1.w * inv1 * w23.y);
        reinterpret_cast<uint2*>(out1 + (int64_t)t * H)[i] = ob;
    }
    cl.sync();
#endif
}

template <typename... KArgs, typename... Args>
static inline void launch_c4(void (*kern)(KArgs...), int T, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(4, T);
    cfg.blockDim = dim3(192);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 4;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    int na = 1;
    if (ncpdl::g_on) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    cfg.attrs = at;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
#endif

void launch_wide_step(float* streams,
                      const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                      const float* write_param, const float* ret_param, float max_forget,
                      const float* read_param0, const __nv_bfloat16* norm_w0, __nv_bfloat16* out0,
                      const float* read_param1, const __nv_bfloat16* norm_w1, __nv_bfloat16* out1,
                      int T, int H, float eps, cudaStream_t st, bool prebaked) {
    if (T <= 0) return;
    const bool dw = (update != nullptr && write_param != nullptr && ret_param != nullptr);
    const int nr = (out0 != nullptr ? 1 : 0) + (out1 != nullptr ? 1 : 0);
#if !defined(STRATA_USE_HIP)
    static const bool use_c4 = [] {
        if (const char* v = std::getenv("NCX_WIDE_CLUSTER"); v && std::atoi(v) == 0) return false;
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    if (use_c4 && H == 3072) {
        if (dw) {
            if (nr == 2) launch_c4(k_wide_step_c4<2, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else launch_c4(k_wide_step_c4<0, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) launch_c4(k_wide_step_c4<2, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
        return;
    }
#endif
    if (H <= 3072) {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else ncpdl::launch(k_wide_step_v4<3, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
    } else {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else ncpdl::launch(k_wide_step_v4<6, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
    }
}

bool launch_dsa_indexer_scores_fast(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const __nv_bfloat16* idx_k_cache, float* scores,
                                    int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
    return dsapp::launch_dsa_indexer_scores_fast_impl(q_idx, w_idx, idx_k_cache, scores, pos_start, T, idx_heads, idx_dim, sm_ver, st);
}

bool launch_dsa_indexer_topk_filtered(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                      const __nv_bfloat16* idx_k_cache, float* score_scratch, size_t score_scratch_elems,
                                      int32_t* topk_out, int pos_start, int T, int idx_heads, int idx_dim, int topk,
                                      int sm_ver, cudaStream_t st) {
    return dsapp::launch_dsa_indexer_topk_filtered_impl(q_idx, w_idx, idx_k_cache, score_scratch, score_scratch_elems,
                                                        topk_out, pos_start, T, idx_heads, idx_dim, topk, sm_ver, st);
}

bool launch_topk_par(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
                     uint32_t* scratch, size_t scratch_words, cudaStream_t st) {
    return dsapp::launch_topk_par(scores, stride, topk_out, pos_start, T, topk, scratch, scratch_words, st);
}

void launch_topk_det_fast(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    dsapp::launch_topk_det_fast_impl(scores, stride, topk_out, pos_start, T, topk, st);
}

bool launch_topk_det_fast_mb(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    return dsapp::launch_topk_det_fast_mb_impl(scores, stride, topk_out, pos_start, T, topk, st);
}

bool launch_mqa_prefill_whole_row(const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
                                  const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                  int pos_start, int T, int n_heads, int sm_ver, int kv_fmt, cudaStream_t st) {
    return dsapp::launch_mqa_prefill_whole_row_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, sm_ver, kv_fmt, st);
}
bool launch_mqa_prefill_whole_row_q8(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                                     const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                     int pos_start, int T, int n_heads, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    return dsapp::launch_mqa_prefill_whole_row_q8_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, st);
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start; (void)T; (void)n_heads; (void)st;
    return false;
#endif
}


// build38: dense causal attention over the whole key range for all query rows that can use it:
//   S = Q K^T (fp16 -> fp32), softmax (+ optional per-token sparse mask from the indexer top-k), O = P V.
// All GEMMs run on the fp16 tensor cores via cuBLAS (fp32 accumulate); Q is scaled by 1/16 = 1/sqrt(256)
// exactly like the scalar kernel (0.0625f is a power of two, so bf16 -> fp16 conversion stays exact for
// normal-range values). Returns the number of leading tokens processed (0 = not applicable).
// Only for batched-prefill tokens with sparse_idx != nullptr (DSA top-k mask); kv must be BF16.
int launch_mqa_prefill_dense(void* cublas_handle, const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                             const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                             int pos_start, int T, int n_heads, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    (void)cublas_handle; (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out;
    (void)pos_start; (void)T; (void)n_heads; (void)st;
    return 0;
#else
    static const int dense_on = []() { const char* e = std::getenv("NCX_MQA_DENSE"); return !e || std::atoi(e) != 0; }();
    if (!dense_on || n_heads != 16 || T < 16 || !cublas_handle || sparse_idx == nullptr) return 0;
    static int maxkv = -1, chunk = -1;
    if (maxkv < 0) {
        maxkv = 4096;
        if (const char* e = std::getenv("NCX_MQA_DENSE_MAXKV")) maxkv = std::atoi(e);
        if (maxkv > 4096) maxkv = 4096;
        if (maxkv < 64) maxkv = 64;
    }
    if (chunk < 0) {
        chunk = 64;
        if (const char* e = std::getenv("NCX_MQA_DENSE_CHUNK")) chunk = std::atoi(e);
        if (chunk < 8) chunk = 8;
        if (chunk > 128) chunk = 128;
    }
    int dense_t = T;
    if (pos_start + T > maxkv) dense_t = maxkv - pos_start;
    if (dense_t < 16) return 0;
    if (dense_t < T && T - dense_t <= 8) dense_t = T - 9;  // keep a >8-token remainder for launch_mqa_prefill_whole_row
    if (dense_t < 16) return 0;

    const int kv_alloc = std::min(maxkv, pos_start + dense_t);
    const int Mmax = chunk * n_heads;
    static __half *s_q16 = nullptr, *s_k16 = nullptr, *s_v16 = nullptr, *s_p16 = nullptr;
    static float *s_s32 = nullptr, *s_o32 = nullptr;
    static uint8_t* s_mask = nullptr;
    static size_t c_q = 0, c_k = 0, c_s = 0, c_p = 0, c_o = 0, c_m = 0;
    const size_t nq = (size_t)Mmax * 256 * sizeof(__half);
    const size_t nk = (size_t)kv_alloc * 256 * sizeof(__half);
    const size_t ns = (size_t)Mmax * kv_alloc * sizeof(float);
    const size_t np = (size_t)Mmax * kv_alloc * sizeof(__half);
    const size_t no = (size_t)Mmax * 256 * sizeof(float);
    const size_t nm = (size_t)chunk * kv_alloc;
    if (c_q < nq) { if (s_q16) cudaFree(s_q16); if (cudaMalloc(&s_q16, nq) != cudaSuccess) { s_q16 = nullptr; return 0; } c_q = nq; }
    if (c_k < nk) {
        if (s_k16) cudaFree(s_k16); if (s_v16) cudaFree(s_v16); s_k16 = s_v16 = nullptr;
        if (cudaMalloc(&s_k16, nk) != cudaSuccess) return 0;
        if (cudaMalloc(&s_v16, nk) != cudaSuccess) { cudaFree(s_k16); s_k16 = nullptr; return 0; }
        c_k = nk;
    }
    if (c_s < ns) { if (s_s32) cudaFree(s_s32); if (cudaMalloc(&s_s32, ns) != cudaSuccess) { s_s32 = nullptr; return 0; } c_s = ns; }
    if (c_p < np) { if (s_p16) cudaFree(s_p16); if (cudaMalloc(&s_p16, np) != cudaSuccess) { s_p16 = nullptr; return 0; } c_p = np; }
    if (c_o < no) { if (s_o32) cudaFree(s_o32); if (cudaMalloc(&s_o32, no) != cudaSuccess) { s_o32 = nullptr; return 0; } c_o = no; }
    if (c_m < nm) { if (s_mask) cudaFree(s_mask); if (cudaMalloc(&s_mask, nm) != cudaSuccess) { s_mask = nullptr; return 0; } c_m = nm; }
    if (!s_q16 || !s_k16 || !s_v16 || !s_s32 || !s_p16 || !s_o32 || !s_mask) return 0;

    const int nkv = kv_alloc * 256;
    dsapp::k_mqa_dense_kv_conv<<<(nkv + 255) / 256, 256, 0, st>>>(k_cache, v_cache, s_k16, s_v16, nkv);

    cublasHandle_t cb = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(cb, st);
    const float one = 1.0f, zero = 0.0f;
    for (int t0 = 0; t0 < dense_t; t0 += chunk) {
        const int nc = std::min(chunk, dense_t - t0);
        const int M = nc * n_heads;
        const int kv = std::min(kv_alloc, pos_start + t0 + nc);
        const int nq_chunk = M * 256;
        dsapp::k_mqa_dense_q_half<<<(nq_chunk + 255) / 256, 256, 0, st>>>(q + (size_t)t0 * n_heads * 256, s_q16, nq_chunk);
        cudaMemsetAsync(s_mask, 0, (size_t)nc * kv, st);
        const int tot = nc * topk;
        dsapp::k_mqa_dense_mask_scatter<<<(tot + 255) / 256, 256, 0, st>>>(sparse_idx, t0, nc, topk, kv, s_mask);
        cublasStatus_t rs = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, kv, M, 256, &one, s_k16, CUDA_R_16F, 256,
                                         s_q16, CUDA_R_16F, 256, &zero, s_s32, CUDA_R_32F, kv,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rs != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] dense mqa QK gemm failed (%d) kv=%d M=%d\n", (int)rs, kv, M); return 0; }
        dsapp::k_mqa_dense_softmax<<<M, 256, 0, st>>>(s_s32, kv, s_mask, t0, pos_start, n_heads, s_p16);
        rs = cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 256, M, kv, &one, s_v16, CUDA_R_16F, 256,
                          s_p16, CUDA_R_16F, kv, &zero, s_o32, CUDA_R_32F, 256,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rs != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] dense mqa PV gemm failed (%d) kv=%d M=%d\n", (int)rs, kv, M); return 0; }
        dsapp::k_mqa_dense_out_bf16<<<(nq_chunk + 255) / 256, 256, 0, st>>>(s_o32, out + (size_t)t0 * n_heads * 256, nq_chunk);
    }
    return dense_t;
#endif
}

__global__ void k_logit_hist_topk(const float* __restrict__ logits, int vocab, const float* __restrict__ d_max_val,
                                  uint32_t* __restrict__ d_hist) {
    __shared__ uint32_t sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();
    const float max_l = d_max_val[0];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        const float d = max_l - v;
        if (d < 32.0f) {
            int b = 255 - (int)(d * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&sh[b], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&d_hist[i], c);
    }
}

__global__ void k_hist_resolve_cut(const uint32_t* __restrict__ d_hist, int top_k, const float* __restrict__ d_max_val,
                                   float min_off, float* __restrict__ d_cut_out) {
    const float max_l = d_max_val[0];
    uint32_t cum = 0u;
    int chosen_b = 0;
    for (int b = 255; b >= 0; --b) {
        cum += d_hist[b];
        if ((int)cum >= top_k) { chosen_b = b; break; }
    }
    const float topk_cut = (chosen_b > 0) ? (max_l - (float)(256 - chosen_b) * 0.125f - 1e-4f) : -1e30f;
    const float minp_cut = (min_off > -1e29f) ? (max_l + min_off) : -1e30f;
    *d_cut_out = fmaxf(topk_cut, minp_cut);
}

__global__ void k_filter_logits(const float* __restrict__ logits, int vocab, const float* __restrict__ d_max_val,
                                float offset, int32_t* __restrict__ d_cnt, LogitCand* __restrict__ d_out, int max_out) {
    const float thr = d_max_val[0] + offset;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (isfinite(v) && v >= thr) {
            const int pos = atomicAdd(d_cnt, 1);
            if (pos < max_out) {
                d_out[pos].id = i;
                d_out[pos].val = v;
            }
        }
    }
}

void launch_filter_logits(const float* logits, int vocab, const float* d_max_val, float offset, int32_t* d_cnt,
                          LogitCand* d_out, int max_out, cudaStream_t st,
                          int top_k, uint32_t* d_hist, float* d_cut) {
    if (top_k > 0 && top_k <= max_out && d_hist && d_cut) {
        cudaMemsetAsync(d_hist, 0, 256u * sizeof(uint32_t), st);
        k_logit_hist_topk<<<64, 256, 0, st>>>(logits, vocab, d_max_val, d_hist);
        k_hist_resolve_cut<<<1, 1, 0, st>>>(d_hist, top_k, d_max_val, offset, d_cut);
        k_filter_logits<<<256, 256, 0, st>>>(logits, vocab, d_cut, 0.0f, d_cnt, d_out, max_out);
        return;
    }
    k_filter_logits<<<256, 256, 0, st>>>(logits, vocab, d_max_val, offset, d_cnt, d_out, max_out);
}

// P20: Single-pass multi-row batched logit filter for sampled speculative verify windows (R <= 8 rows).
// Eliminates per-row GPU->CPU syncs while preserving 100% bit-exact candidate sets per row.
__global__ void __launch_bounds__(256) k_row_max_batch_f32(const float* __restrict__ logits, int vocab, float* __restrict__ d_max_vals) {
    const int r = blockIdx.x;
    const float* row = logits + (size_t)r * vocab;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        const float v = row[i];
        if (isfinite(v) && v > mx) mx = v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) d_max_vals[r] = v;
    }
}

__global__ void __launch_bounds__(256) k_logit_hist_topk_batch(const float* __restrict__ logits, int vocab,
                                                               const float* __restrict__ d_max_vals, uint32_t* __restrict__ d_hists) {
    __shared__ uint32_t sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();
    const int r = blockIdx.y;
    const float max_l = d_max_vals[r];
    const float* row = logits + (size_t)r * vocab;
    uint32_t* hist = d_hists + (size_t)r * 256u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = row[i];
        if (!isfinite(v)) continue;
        const float d = max_l - v;
        if (d < 32.0f) {
            int b = 255 - (int)(d * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&sh[b], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&hist[i], c);
    }
}

__global__ void k_hist_resolve_cut_batch(const uint32_t* __restrict__ d_hists, int top_k,
                                         const float* __restrict__ d_max_vals, float min_off, float* __restrict__ d_cuts) {
    const int r = blockIdx.x;
    const float max_l = d_max_vals[r];
    const uint32_t* hist = d_hists + (size_t)r * 256u;
    uint32_t cum = 0u;
    int chosen_b = 0;
    for (int b = 255; b >= 0; --b) {
        cum += hist[b];
        if ((int)cum >= top_k) { chosen_b = b; break; }
    }
    const float topk_cut = (chosen_b > 0) ? (max_l - (float)(256 - chosen_b) * 0.125f - 1e-4f) : -1e30f;
    const float minp_cut = (min_off > -1e29f) ? (max_l + min_off) : -1e30f;
    d_cuts[r] = fmaxf(topk_cut, minp_cut);
}

__global__ void __launch_bounds__(256) k_filter_logits_batch(const float* __restrict__ logits, int vocab,
                                                             const float* __restrict__ d_thr_base, float offset,
                                                             int32_t* __restrict__ d_cnts, LogitCand* __restrict__ d_out, int max_out_per_row) {
    const int r = blockIdx.y;
    const float thr = d_thr_base[r] + offset;
    const float* row = logits + (size_t)r * vocab;
    LogitCand* out_r = d_out + (size_t)r * max_out_per_row;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = row[i];
        if (isfinite(v) && v >= thr) {
            const int pos = atomicAdd(&d_cnts[r], 1);
            if (pos < max_out_per_row) {
                out_r[pos].id = i;
                out_r[pos].val = v;
            }
        }
    }
}

void launch_filter_logits_batch(const float* logits, int n_rows, int vocab, float offset,
                                float* d_max_vals, int32_t* d_cnts, LogitCand* d_out, int max_out_per_row,
                                cudaStream_t st, int top_k, uint32_t* d_hists, float* d_cuts) {
    if (n_rows <= 0) return;
    k_row_max_batch_f32<<<n_rows, 256, 0, st>>>(logits, vocab, d_max_vals);
    cudaMemsetAsync(d_cnts, 0, (size_t)n_rows * sizeof(int32_t), st);
    if (top_k > 0 && top_k <= max_out_per_row && d_hists && d_cuts) {
        cudaMemsetAsync(d_hists, 0, (size_t)n_rows * 256u * sizeof(uint32_t), st);
        k_logit_hist_topk_batch<<<dim3(64, n_rows), 256, 0, st>>>(logits, vocab, d_max_vals, d_hists);
        k_hist_resolve_cut_batch<<<n_rows, 1, 0, st>>>(d_hists, top_k, d_max_vals, offset, d_cuts);
        k_filter_logits_batch<<<dim3(128, n_rows), 256, 0, st>>>(logits, vocab, d_cuts, 0.0f, d_cnts, d_out, max_out_per_row);
        return;
    }
    k_filter_logits_batch<<<dim3(128, n_rows), 256, 0, st>>>(logits, vocab, d_max_vals, offset, d_cnts, d_out, max_out_per_row);
}

// ------------------------------------------------------------------------------------------------
// Native GGUF IQ* / Q4_K / Q8_0 trunk GEMV (M <= 8 rows, K % 256 == 0) + 6-way GDP pack helper
// ------------------------------------------------------------------------------------------------
template <typename OutT>
__global__ void k_gemv_iq(int code, const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
                          int M, int N, int K, int act, float cs, OutT* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int nsb = K >> 8;
    const int sbb = iq_sb_bytes(code);
    const uint8_t* rowp = raw + (size_t)row * (size_t)nsb * (size_t)sbb;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sbi = 0; sbi < nsb; ++sbi) {
        const uint8_t* sb = rowp + (size_t)sbi * (size_t)sbb;
        const int col0 = sbi * 256 + lane * 8;
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x + (size_t)m * K + col0;
            float xv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(xm[k]);
                if (act) v = act_relu2(v, cs);
                xv[k] = v;
            }
            acc[m] += iq_lane_dot_sb_f32(code, sb, xv, lane);
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(size_t)m * N + row] = cvt_out<OutT>(v);
    }
}

void hip_act_buf_ptrs(int8_t** xq, float** xsc) {
#if defined(STRATA_USE_HIP)
    hipiq::get_act_buf_ptrs(xq, xsc);
#else
    if (xq) *xq = nullptr;
    if (xsc) *xsc = nullptr;
#endif
}

void launch_gemv_iq_bf16(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                         bool act, float cs, __nv_bfloat16* y, cudaStream_t st, bool x_prequant) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on) {
        if (act ? hipiq::launch_gemv_iq_hip<true, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st, 0, 0, x_prequant)
                : hipiq::launch_gemv_iq_hip<false, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st, 0, 0, x_prequant)) return;
    }
#else
    (void)x_prequant;
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 16 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<__nv_bfloat16>(code, raw, x, M, N, K, act, cs, y, st);
        return;
    }
#endif
    k_gemv_iq<__nv_bfloat16><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, act ? 1 : 0, cs, y);
}

void launch_gemv_iq_f32(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                        float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on && (act ? hipiq::launch_gemv_iq_hip<true, float>(code, raw, x, M, N, K, cs, y, st)
                          : hipiq::launch_gemv_iq_hip<false, float>(code, raw, x, M, N, K, 0.0f, y, st))) return;
#else
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 16 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<float>(code, raw, x, M, N, K, act, cs, y, st);
        return;
    }
#endif
    k_gemv_iq<float><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, act ? 1 : 0, cs, y);
}

void launch_gdp_in_iq6(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                       const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                       const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st, bool x_prequant) {
#if defined(STRATA_USE_HIP)
    hipiq::launch_gdp_in_iq6_hip(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st, x_prequant);
#else
    (void)x_prequant;
    iqtrunk::launch_gdp_in_iq6_impl(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st);
#endif
}

#if defined(STRATA_USE_HIP)
void hip_iq_init_act_buf() {
    hipiq::init_act_buf();
}
void hip_iq_dump_w2_zstat() {
    auto& ab = hipiq::cur_act_buf();
    if (!ab.w2_zstat) return;
    uint64_t h[2] = {0, 0};
    cudaDeviceSynchronize();
    cudaMemcpy(h, ab.w2_zstat, sizeof(h), cudaMemcpyDeviceToHost);
    if (h[1] > 0) {
        std::fprintf(stderr, "[p24] W2 activation zero-fraction: %llu / %llu = %.2f%%\n",
                     (unsigned long long)h[0], (unsigned long long)h[1], 100.0 * (double)h[0] / (double)h[1]);
    }
}
#endif

__global__ void k_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                              const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                              const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                              __nv_bfloat16* dst, int T) {
    const int tot = n0 + n1 + n2 + n3 + n4 + n5;
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= tot) return;
    __nv_bfloat16 v;
    if (c < n0) v = a0[(size_t)t * n0 + c];
    else if (c < n0 + n1) v = a1[(size_t)t * n1 + (c - n0)];
    else if (c < n0 + n1 + n2) v = a2[(size_t)t * n2 + (c - n0 - n1)];
    else if (c < n0 + n1 + n2 + n3) v = a3[(size_t)t * n3 + (c - n0 - n1 - n2)];
    else if (c < n0 + n1 + n2 + n3 + n4) v = a4[(size_t)t * n4 + (c - n0 - n1 - n2 - n3)];
    else v = a5[(size_t)t * n5 + (c - n0 - n1 - n2 - n3 - n4)];
    dst[(size_t)t * tot + c] = v;
}

void launch_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                        const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                        const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                        __nv_bfloat16* dst, int T, cudaStream_t st) {
    const int tot = n0 + n1 + n2 + n3 + n4 + n5;
    k_pack_6_bf16<<<dim3((tot + 255) / 256, T), 256, 0, st>>>(a0, n0, a1, n1, a2, n2, a3, n3, a4, n4, a5, n5, dst, T);
}

// Hot-selected-page VRAM cache/ring for --kv-resident (zero host sync, bit-exact)
// ============================================================================
struct KvHotCacheMeta {
    int32_t cursor;
    uint32_t epoch;
    int32_t n_misses;
    int32_t pad;
    uint64_t total_hits;
    uint64_t total_misses;
};

__global__ void k_kv_hot_init_prefix(int32_t* __restrict__ tok_to_slot, int32_t* __restrict__ slot_tok, int n_prefix) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_prefix) {
        tok_to_slot[i] = i;
        slot_tok[i] = i;
    }
}

// Rows [p0, p0 + n) are being rewritten (a decode window writes over the drafts the last one rejected): forget their VRAM copies.
__global__ void k_kv_hot_forget(int32_t* __restrict__ tok_to_slot, int32_t* __restrict__ slot_tok, int p0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t s = tok_to_slot[p0 + i];
    if (s < 0) return;
    slot_tok[s] = -1;
    tok_to_slot[p0 + i] = -1;
}

__global__ void k_kv_hot_plan(const int32_t* __restrict__ topk_in,
                              int32_t* __restrict__ topk_out,
                              int n_indices,
                              int32_t* __restrict__ tok_to_slot,
                              int32_t* __restrict__ slot_tok,
                              uint32_t* __restrict__ slot_epoch,
                              int32_t* __restrict__ miss_tok,
                              int32_t* __restrict__ miss_slot,
                              KvHotCacheMeta* __restrict__ meta,
                              int res_cells, int sink_slots) {
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_hits;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = meta->epoch + 1u;
        meta->epoch = ep;
        s_epoch = ep;
        s_hits = 0u;
    }
    __syncthreads();
    const uint32_t ep = s_epoch;

    // Pass 1: parallel hit probe + epoch pin so active hits are never evicted during Pass 2.
    uint32_t local_hits = 0u;
    for (int i = tid; i < n_indices; i += blockDim.x) {
        const int32_t tok = topk_in[i];
        if (tok < 0) {
            topk_out[i] = -1;
        } else {
            const int32_t s = tok_to_slot[tok];
            if (s >= 0) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                atomicExch(&slot_epoch[s], ep);
#else
                slot_epoch[s] = ep;
#endif
                topk_out[i] = s;
                ++local_hits;
            } else {
                topk_out[i] = -2;
            }
        }
    }
    if (local_hits > 0u) atomicAdd(&s_hits, local_hits);
    __syncthreads();

    // Pass 2: single-thread clock eviction & unique miss allocation (zero races, deduplicates repeated tokens).
    if (tid == 0) {
        const int eff_sink = sink_slots < res_cells ? sink_slots : 0;
        int32_t cur = meta->cursor;
        if (cur < eff_sink || cur >= res_cells) cur = eff_sink;
        const int ring_len = res_cells - eff_sink;
        int32_t n_miss = 0;
        uint32_t hits = s_hits;

        for (int i = 0; i < n_indices; ++i) {
            if (topk_out[i] != -2) continue;
            const int32_t tok = topk_in[i];
            const int32_t existing = tok_to_slot[tok];
            if (existing >= 0) {
                slot_epoch[existing] = ep;
                topk_out[i] = existing;
                ++hits;
                continue;
            }
            int32_t found = -1;
            for (int step = 0; step < ring_len; ++step) {
                if (slot_epoch[cur] != ep) {
                    found = cur;
                    cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
                    break;
                }
                cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
            }
            if (found < 0) {
                // Defensive fallback if caller ever passes > ring_len unique tokens: evict current cursor.
                found = cur;
                cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
            }
            const int32_t old_tok = slot_tok[found];
            if (old_tok >= 0) tok_to_slot[old_tok] = -1;
            slot_tok[found] = tok;
            tok_to_slot[tok] = found;
            slot_epoch[found] = ep;
            miss_tok[n_miss] = tok;
            miss_slot[n_miss] = found;
            topk_out[i] = found;
            ++n_miss;
        }
        meta->cursor = cur;
        meta->n_misses = n_miss;
        meta->total_hits += (uint64_t)hits;
        meta->total_misses += (uint64_t)n_miss;
    }
}

__global__ void k_kv_hot_copy(const void* __restrict__ d_kc_host,
                              const void* __restrict__ d_vc_host,
                              void* __restrict__ d_res_kc,
                              void* __restrict__ d_res_vc,
                              const int32_t* __restrict__ miss_tok,
                              const int32_t* __restrict__ miss_slot,
                              const KvHotCacheMeta* __restrict__ meta,
                              size_t kv_rb) {
    const int n_misses = meta->n_misses;
    if (n_misses <= 0) return;
    const int row_u4 = (int)(kv_rb >> 4);
    const int tid = threadIdx.x;
    const uint8_t* kc_h = static_cast<const uint8_t*>(d_kc_host);
    const uint8_t* vc_h = static_cast<const uint8_t*>(d_vc_host);
    uint8_t* kc_r = static_cast<uint8_t*>(d_res_kc);
    uint8_t* vc_r = static_cast<uint8_t*>(d_res_vc);
    for (int idx = blockIdx.x; idx < n_misses; idx += gridDim.x) {
        const size_t h_off = (size_t)miss_tok[idx] * kv_rb;
        const size_t r_off = (size_t)miss_slot[idx] * kv_rb;
        if (tid < row_u4) {
            reinterpret_cast<uint4*>(kc_r + r_off)[tid] = reinterpret_cast<const uint4*>(kc_h + h_off)[tid];
        } else if (tid >= 64 && (tid - 64) < row_u4) {
            const int j = tid - 64;
            reinterpret_cast<uint4*>(vc_r + r_off)[j] = reinterpret_cast<const uint4*>(vc_h + h_off)[j];
        }
    }
}

void launch_kv_hot_init_prefix(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int n_prefix, cudaStream_t st) {
    if (n_prefix <= 0) return;
    k_kv_hot_init_prefix<<<(n_prefix + 255) / 256, 256, 0, st>>>(d_tok_to_slot, d_slot_tok, n_prefix);
}

void launch_kv_hot_forget(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int p0, int n, cudaStream_t st) {
    if (n <= 0) return;
    k_kv_hot_forget<<<(n + 255) / 256, 256, 0, st>>>(d_tok_to_slot, d_slot_tok, p0, n);
}

void launch_kv_hot_fetch(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                         const void* d_kc_host, const void* d_vc_host,
                         void* d_res_kc, void* d_res_vc, size_t kv_rb,
                         int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                         int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                         int res_cells, int sink_slots, cudaStream_t st) {
    if (n_indices <= 0) return;
    k_kv_hot_plan<<<1, 256, 0, st>>>(d_topk_in, d_topk_out, n_indices,
                                     d_tok_to_slot, d_slot_tok, d_slot_epoch,
                                     d_miss_tok, d_miss_slot, d_meta,
                                     res_cells, sink_slots);
    k_kv_hot_copy<<<128, 128, 0, st>>>(d_kc_host, d_vc_host, d_res_kc, d_res_vc,
                                       d_miss_tok, d_miss_slot, d_meta, kv_rb);
}

__global__ void k_kv_hot_scatter_staged(const void* __restrict__ d_stg_k,
                                        const void* __restrict__ d_stg_v,
                                        void* __restrict__ d_res_kc,
                                        void* __restrict__ d_res_vc,
                                        const int32_t* __restrict__ miss_slot,
                                        int n_rows, size_t kv_rb) {
    const int row_u4 = (int)(kv_rb >> 4);
    const int tid = threadIdx.x;
    const uint8_t* ks = static_cast<const uint8_t*>(d_stg_k);
    const uint8_t* vs = static_cast<const uint8_t*>(d_stg_v);
    uint8_t* kr = static_cast<uint8_t*>(d_res_kc);
    uint8_t* vr = static_cast<uint8_t*>(d_res_vc);
    for (int idx = blockIdx.x; idx < n_rows; idx += gridDim.x) {
        const size_t s_off = (size_t)idx * kv_rb;
        const size_t r_off = (size_t)miss_slot[idx] * kv_rb;
        if (tid < row_u4) {
            reinterpret_cast<uint4*>(kr + r_off)[tid] = reinterpret_cast<const uint4*>(ks + s_off)[tid];
        } else if (tid >= 64 && (tid - 64) < row_u4) {
            const int j = tid - 64;
            reinterpret_cast<uint4*>(vr + r_off)[j] = reinterpret_cast<const uint4*>(vs + s_off)[j];
        }
    }
}

void launch_kv_hot_plan_only(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                             int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                             int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                             int res_cells, int sink_slots, cudaStream_t st) {
    if (n_indices <= 0) return;
    k_kv_hot_plan<<<1, 256, 0, st>>>(d_topk_in, d_topk_out, n_indices,
                                     d_tok_to_slot, d_slot_tok, d_slot_epoch,
                                     d_miss_tok, d_miss_slot, d_meta,
                                     res_cells, sink_slots);
}

void launch_kv_hot_scatter_staged(const void* d_stg_k, const void* d_stg_v,
                                  void* d_res_kc, void* d_res_vc,
                                  const int32_t* d_miss_slot, int n_rows, size_t kv_rb, cudaStream_t st) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows < 128) ? n_rows : 128;
    k_kv_hot_scatter_staged<<<blocks, 128, 0, st>>>(d_stg_k, d_stg_v, d_res_kc, d_res_vc, d_miss_slot, n_rows, kv_rb);
}
// build39: GDP prefill recurrence v2.
//   prep: one warp per (t,h): normalized k_hat (3x128) & q_hat (128) as fp32, beta_f, decay_f, cross products.
//   scan: 16 lanes per dv row (8 dk floats/lane), 2 dv rows per warp, 4 warps = 8 dv rows per block.
//         Same grid (n_heads, dv/8) as the original kernel, but 4x fewer warp-shuffle reductions per token.
// ================================================================================================
#if !defined(STRATA_USE_HIP)
namespace gdpr2 {
// build40: scratch layout in fp16 halves (528 halves = 1056 B per (t,h) row, half of fp32's 2080 B):
//   [0..383]   k_hat (3 x 128)
//   [384..511] q_hat (128)
//   [512..527] 7 fp32 scalars: beta0..2, c01,c02,c12, decay (stored as floats at byte 1024)
constexpr int GS16 = 528;
constexpr int OFF_KH = 0;
constexpr int OFF_QH = 384;
constexpr int OFF_SC = 512;  // in halves -> 7 floats

__device__ __forceinline__ float bf2f(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}
__device__ __forceinline__ float2 bf2f2(uint32_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair & 0xFFFF0000u);
    return r;
#endif
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softp(float x) { return (x <= 20.0f) ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float red32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float red16(float v) {
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 16);
    return v;
}
__device__ __forceinline__ void ld8h(const __half* p, float* o) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
    o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
}

__global__ void __launch_bounds__(128) k_gdp_rec2_prep(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    __half* __restrict__ scr, int T, int n_heads, float decay_lb, bool prebaked) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= T * n_heads) return;
    const int h = row % n_heads;
    const float neg_exp_a = prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    __half* hb = scr + (size_t)row * GS16;
    float kh[3][4];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint2 kb = reinterpret_cast<const uint2*>(k + (((size_t)row * 3 + i) * 128))[lane];
        const float2 a = bf2f2(kb.x), b = bf2f2(kb.y);
        const float ksq = red32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        const float kinv = rsqrtf(ksq + 1e-6f);
        kh[i][0] = a.x * kinv; kh[i][1] = a.y * kinv; kh[i][2] = b.x * kinv; kh[i][3] = b.y * kinv;
        __half2* dst = reinterpret_cast<__half2*>(hb + OFF_KH + i * 128 + lane * 4);
        dst[0] = __floats2half2_rn(kh[i][0], kh[i][1]);
        dst[1] = __floats2half2_rn(kh[i][2], kh[i][3]);
    }
    const float c01 = red32(kh[0][0] * kh[1][0] + kh[0][1] * kh[1][1] + kh[0][2] * kh[1][2] + kh[0][3] * kh[1][3]);
    const float c02 = red32(kh[0][0] * kh[2][0] + kh[0][1] * kh[2][1] + kh[0][2] * kh[2][2] + kh[0][3] * kh[2][3]);
    const float c12 = red32(kh[1][0] * kh[2][0] + kh[1][1] * kh[2][1] + kh[1][2] * kh[2][2] + kh[1][3] * kh[2][3]);
    {
        const uint2 qb = reinterpret_cast<const uint2*>(q + (size_t)row * 128)[lane];
        const float2 a = bf2f2(qb.x), b = bf2f2(qb.y);
        const float qsq = red32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        __half2* dst = reinterpret_cast<__half2*>(hb + OFF_QH + lane * 4);
        dst[0] = __floats2half2_rn(a.x * qinv, a.y * qinv);
        dst[1] = __floats2half2_rn(b.x * qinv, b.y * qinv);
    }
    if (lane == 0) {
        float* fl = reinterpret_cast<float*>(hb + OFF_SC);
        fl[0] = sigm(bf2f(beta_raw[(size_t)row * 3 + 0]));
        fl[1] = sigm(bf2f(beta_raw[(size_t)row * 3 + 1]));
        fl[2] = sigm(bf2f(beta_raw[(size_t)row * 3 + 2]));
        fl[3] = c01; fl[4] = c02; fl[5] = c12;
        const float d_in = bf2f(decay_raw[row]) + bias_h;
        fl[6] = expf(fmaxf(neg_exp_a * softp(d_in), decay_lb));
    }
}

__global__ void __launch_bounds__(128) k_gdp_rec2_scan(
    const __nv_bfloat16* __restrict__ v, const __half* __restrict__ scr,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int dv) {
    const int h = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 4;
    const int sub = lane & 15;
    const int dv0 = blockIdx.y * 8 + wid * 2 + grp;
    float* st_row = ssm_state + ((size_t)h * dv + dv0) * 128 + sub * 8;
    const float4 sa = *reinterpret_cast<const float4*>(st_row);
    const float4 sb = *reinterpret_cast<const float4*>(st_row + 4);
    float s[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
    for (int t = 0; t < T; ++t) {
        const __half* hb = scr + ((size_t)t * n_heads + h) * GS16;
        const float* fl = reinterpret_cast<const float*>(hb + OFF_SC);
        const float decay_f = fl[6];
        #pragma unroll
        for (int j = 0; j < 8; ++j) s[j] *= decay_f;
        float kh[3][8];
        #pragma unroll
        for (int i = 0; i < 3; ++i) ld8h(hb + OFF_KH + i * 128 + sub * 8, kh[i]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 = fmaf(s[j], kh[0][j], d0);
            d1 = fmaf(s[j], kh[1][j], d1);
            d2 = fmaf(s[j], kh[2][j], d2);
        }
        const float a0 = red16(d0), a1 = red16(d1), a2 = red16(d2);
        const float b0 = fl[0], b1 = fl[1], b2 = fl[2];
        const float c01 = fl[3], c02 = fl[4], c12 = fl[5];
        const size_t vbase = (((size_t)t * n_heads + h) * 3) * (size_t)dv + dv0;
        const float v0 = bf2f(v[vbase]);
        const float v1 = bf2f(v[vbase + dv]);
        const float v2 = bf2f(v[vbase + 2 * dv]);
        const float u0 = (v0 - a0) * b0;
        const float u1 = (v1 - a1 - u0 * c01) * b1;
        const float u2 = (v2 - a2 - u0 * c02 - u1 * c12) * b2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s[j] += u0 * kh[0][j] + u1 * kh[1][j] + u2 * kh[2][j];
        float q[8];
        ld8h(hb + OFF_QH + sub * 8, q);
        float o = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o = fmaf(s[j], q[j], o);
        o = red16(o);
        if (sub == 0) out[((size_t)t * n_heads + h) * dv + dv0] = __float2bfloat16_rn(o);
    }
    *reinterpret_cast<float4*>(st_row) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(st_row + 4) = make_float4(s[4], s[5], s[6], s[7]);
}
}  // namespace gdpr2
#endif  // !STRATA_USE_HIP

void launch_gdp_rec2_prep(const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                          const float* A_log, const float* dt_bias, float* scr,
                          int T, int n_heads, float decay_lb, bool prebaked, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    const int rows = T * n_heads;
    gdpr2::k_gdp_rec2_prep<<<(rows + 3) / 4, 128, 0, st>>>(q, k, decay_raw, beta_raw, A_log, dt_bias,
        reinterpret_cast<__half*>(scr), T, n_heads, decay_lb, prebaked);
#else
    (void)q; (void)k; (void)decay_raw; (void)beta_raw; (void)A_log; (void)dt_bias; (void)scr;
    (void)T; (void)n_heads; (void)decay_lb; (void)prebaked; (void)st;
#endif
}

void launch_gdp_rec2_scan(const __nv_bfloat16* v, const float* scr, float* ssm_state, __nv_bfloat16* out,
                          int T, int n_heads, int dv, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    dim3 grid(n_heads, dv / 8);
    gdpr2::k_gdp_rec2_scan<<<grid, 128, 0, st>>>(v, reinterpret_cast<const __half*>(scr), ssm_state, out, T, n_heads, dv);
#else
    (void)v; (void)scr; (void)ssm_state; (void)out; (void)T; (void)n_heads; (void)dv; (void)st;
#endif
}

void launch_gdp_rec2(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                     const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out,
                     float* scr, int T, int n_heads, int dv, float decay_lb, bool prebaked, cudaStream_t st) {
    if ((dv & 7) != 0) return;
    launch_gdp_rec2_prep(q, k, decay_raw, beta_raw, A_log, dt_bias, scr, T, n_heads, decay_lb, prebaked, st);
    launch_gdp_rec2_scan(v, scr, ssm_state, out, T, n_heads, dv, st);
}

}  // namespace ncx
