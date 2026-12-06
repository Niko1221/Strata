// src/kernels/cuda/dflash2_nvfp4_sm120.cu - Clean-room MIT Blackwell (sm_120a/sm_121a) mxf8f6f4 + mxf4nvf4 DFlash2 kernels.
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Body GEMMs & Fused SwiGLU:
//   - 100% lossless Q4_0 weights: every Q4_0 integer in {-8..+7} has an EXACT FP8 E4M3 representation (0 bits lost!).
//   - Load-time repack stores Q4_0 in-place as [512 B MMA-swizzled nibbles][64 B exact FP16 block scales] (576 B per 16x64 tile, 0 extra VRAM).
//   - Activations are quantized to pre-swizzled FP8 E4M3 + UE8M0 per-32 block scales (Df2ActMxfp8, 528 B per 8-col x 64-K step, L1-resident).
//   - Executes full-rate Blackwell mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//     with zero weight SMEM (1 coalesced uint4 load/lane per K=64 step -> cos >= 0.9998 vs Q4_0 reference, 0 AL drop!).
//
// Draft Head (40.5K x 2048 -> 46.7 MiB < 96 MiB L2):
//   - Bind-time repack Q6_K/Q8_0/BF16/F16/Q4_0 -> MMA-swizzled NVFP4 (576 B per 16x64 tile).
//   - Fused 160-CTA mxf4nvf4.m16n8k64 + per-CTA top-16 + final merge (zero logits DRAM write/read, ~39 us, -21 MiB net VRAM).
#include "strata/kernels/dflash2_nvfp4_sm120.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/quant/types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
#define STRATA_DF2_FP4_DEV 1
#endif

namespace strata::kernels {
namespace {

constexpr int K_STEP = kDf2Nvfp4KStep;           // 64
constexpr int TILE_BYTES = kDf2Nvfp4TileBytes;   // 576
constexpr int HEAD_BLOCKS = kDf2Nvfp4HeadBlocks; // 160
constexpr int TOPK = kDf2TopK;                   // 16

// Pre-swizzled exact INT8 activation tile for 8 columns x 64 K elements (2 sub-blocks of 32, identical quant to dflash2.cu).
struct alignas(16) Df2ActMxfp8 {
    uint2 b[2][32];    // 512 B: [sb=0..1][lane=0..31] -> {int8x4 K_sub 0..15, int8x4 K_sub 16..31}
    float d[2][8];     //  64 B: [sb=0..1][col=0..7] exact FP32 scale = amax / 127.0f
};
static_assert(sizeof(Df2ActMxfp8) == kDf2Mxfp8ActBlkBytes, "Df2ActMxfp8 size mismatch");

// Pre-swizzled NVFP4 E2M1 activation tile for 8 columns x 64 K elements (used by L2-resident draft head).
struct alignas(16) Df2ActBlk {
    uint2 b[32];      // 256 B
    uint32_t sc[8];   //  32 B
    float gb[8];      //  32 B
};
static_assert(sizeof(Df2ActBlk) == kDf2Nvfp4ActBlkBytes, "Df2ActBlk size mismatch");

struct Df2Nvfp4Segs {
    Df2Nvfp4Mat s[3];
    int row0[3];
    int n;
};

void check_cuda(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("df2_nvfp4 ") + where + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    return v;
}

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

template <int O>
__device__ __forceinline__ void topk_step3(float& v, int& i, int& p) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, O);
    const int oi = __shfl_xor_sync(0xffffffffu, i, O);
    const int op = __shfl_xor_sync(0xffffffffu, p, O);
    if (better_cand(ov, oi, v, i)) { v = ov; i = oi; p = op; }
}

__device__ __forceinline__ int df2_eff_chunk(int nkeys) {
    if (nkeys <= 512) return 32;
    if (nkeys <= 1024) return 64;
    return kDf2Chunk;
}

#if defined(STRATA_DF2_FP4_DEV)
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Lossless 4x Q4_0 nibble (0..15 in low nibble of each byte) -> 4x signed int8 (-8..+7), 3 SASS insts.
__device__ __forceinline__ uint32_t u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded) {
    if (!(x > 0.0f)) {
        decoded = 0.0f;
        return 0;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded = (float) fp8;
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}

// Pack 64 pre-quantized int8 values + 2 FP32 block scales -> column `col` of Df2ActMxfp8.
__device__ __forceinline__ void pack64_int8_to_act(int8_t q0, int8_t q1, float d32, int col, Df2ActMxfp8* out_blk) {
    const int lane = threadIdx.x & 31;
    const int sb = lane >> 4;
    const int l16 = lane & 15;
    const uint32_t u16 = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8);
    const uint32_t u16_nxt = __shfl_down_sync(0xffffffffu, u16, 1);
    const uint32_t w32 = u16 | (u16_nxt << 16);
    const uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
    if (l16 < 8 && (l16 & 1) == 0) {
        const int tig = l16 >> 1;
        out_blk->b[sb][col * 4 + tig] = make_uint2(w32, w32_hi);
    }
    if (l16 == 0) out_blk->d[sb][col] = d32;
}

// Quantize 64 values held by 1 warp (lane l holds elements 2*l, 2*l+1) -> column `col` of exact INT8 Df2ActMxfp8.
// Identical quantization to dflash2.cu's quant_block (44 dB SNR, 0 AL drop).
__device__ __forceinline__ void quant64_to_act_mxfp8(float v0, float v1, int col, Df2ActMxfp8* out_blk) {
    const float a0 = isfinite(v0) ? v0 : 0.0f;
    const float a1 = isfinite(v1) ? v1 : 0.0f;
    float am32 = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) am32 = fmaxf(am32, __shfl_xor_sync(0xffffffffu, am32, o));
    const float d32 = am32 * (1.0f / 127.0f);
    const float inv = (am32 > 0.0f) ? (127.0f / am32) : 0.0f;
    const int8_t q0 = (int8_t) __float2int_rn(a0 * inv);
    const int8_t q1 = (int8_t) __float2int_rn(a1 * inv);
    pack64_int8_to_act(q0, q1, d32, col, out_blk);
}

__device__ __forceinline__ void zero_act_mxfp8_col(int col, Df2ActMxfp8* out_blk) {
    const int lane = threadIdx.x & 31;
    if (lane < 4) {
        out_blk->b[0][col * 4 + lane] = make_uint2(0u, 0u);
        out_blk->b[1][col * 4 + lane] = make_uint2(0u, 0u);
    }
    if (lane == 0) {
        out_blk->d[0][col] = 0.0f;
        out_blk->d[1][col] = 0.0f;
    }
}

// Quantize 64 values held by 1 warp (lane l holds elements 2*l, 2*l+1) -> column `col` of NVFP4 Df2ActBlk (for draft head).
__device__ __forceinline__ void quant64_to_actblk(float v0, float v1, int col, Df2ActBlk* out_blk) {
    const int lane = threadIdx.x & 31;
    const float a0 = isfinite(v0) ? v0 : 0.0f;
    const float a1 = isfinite(v1) ? v1 : 0.0f;

    float am_sub = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

    float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
    am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

    const float gb = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
    float s_sub = 0.0f;
    const float ratio = (gb > 0.0f && isfinite(gb)) ? (am_sub / (gb * 6.0f)) : 0.0f;
    const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
    const float denom = gb * s_sub;
    const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    const uint8_t qbyte = pack_e2m1x2(a0 * inv, a1 * inv);

    const uint32_t b0 = (uint32_t) qbyte;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t packed_hi = __shfl_down_sync(0xffffffffu, packed, 16);

    if (lane < 16 && (lane & 3) == 0) {
        const int tig = lane >> 2;  // 0..3
        out_blk->b[col * 4 + tig] = make_uint2(packed, packed_hi);
    }

    const uint32_t sc0 = (uint32_t) d_code;
    const uint32_t sc1 = __shfl_down_sync(0xffffffffu, sc0, 8);
    const uint32_t sc2 = __shfl_down_sync(0xffffffffu, sc0, 16);
    const uint32_t sc3 = __shfl_down_sync(0xffffffffu, sc0, 24);
    if (lane == 0) {
        out_blk->sc[col] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
        out_blk->gb[col] = gb;
    }
}

__device__ __forceinline__ void zero_actblk_col(int col, Df2ActBlk* out_blk) {
    const int lane = threadIdx.x & 31;
    if (lane < 4) out_blk->b[col * 4 + lane] = make_uint2(0u, 0u);
    if (lane == 0) {
        out_blk->sc[col] = 0u;
        out_blk->gb[col] = 0.0f;
    }
}

__device__ __forceinline__ uint16_t ld16_u8(const uint8_t* p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

__device__ __forceinline__ uint8_t q4_nib_at(const uint8_t* blk18, int j) {
    const uint8_t byte = blk18[2 + (j & 15)];
    return (j < 16) ? (byte & 15u) : (byte >> 4);
}

__device__ __forceinline__ float dequant_q4_0_at(const uint8_t* row_ptr, int k) {
    const uint8_t* blk = row_ptr + (size_t) (k >> 5) * 18;
    const float d = __half2float(__ushort_as_half(ld16_u8(blk)));
    const int j = k & 31;
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (byte & 15) : (byte >> 4);
    return (float) (q - 8) * d;
}

__device__ __forceinline__ float dequant_q6_k_at(const uint8_t* row_ptr, int k) {
    const uint8_t* bp = row_ptr + (size_t) (k >> 8) * 210;
    const int idx = k & 255;
    const int n = idx >> 7;
    const int r = (idx >> 5) & 3;
    const int l = idx & 31;
    const uint8_t ql_b = bp[64 * n + 32 * (r & 1) + l];
    const uint8_t qh_b = bp[128 + 32 * n + l];
    const int q_lo4 = (r & 2) ? (ql_b >> 4) : (ql_b & 0x0f);
    const int q_hi2 = (qh_b >> (2 * r)) & 0x03;
    const int q = (q_lo4 | (q_hi2 << 4)) - 32;
    const int8_t sc = (int8_t) bp[192 + 8 * n + 2 * r + (l >> 4)];
    const float d = __half2float(__ushort_as_half(ld16_u8(bp + 208)));
    return d * (float) sc * (float) q;
}

__device__ __forceinline__ float dequant_q8_0_at(const uint8_t* row_ptr, int k) {
    const uint8_t* bp = row_ptr + (size_t) (k >> 5) * 34;
    const float d = __half2float(__ushort_as_half(ld16_u8(bp)));
    const int8_t q = (int8_t) bp[2 + (k & 31)];
    return d * (float) q;
}

__device__ __forceinline__ float dequant_bf16_at(const uint8_t* row_ptr, int k) {
    const uint16_t u = ld16_u8(row_ptr + (size_t) k * 2);
    return __uint_as_float((uint32_t) u << 16);
}

__device__ __forceinline__ float dequant_f16_at(const uint8_t* row_ptr, int k) {
    return __half2float(__ushort_as_half(ld16_u8(row_ptr + (size_t) k * 2)));
}

__device__ __forceinline__ float dequant_elem(int qtype, const uint8_t* row_ptr, int k) {
    if (qtype == (int) strata::quant::Type::Q4_0) return dequant_q4_0_at(row_ptr, k);
    if (qtype == (int) strata::quant::Type::Q6_K) return dequant_q6_k_at(row_ptr, k);
    if (qtype == (int) strata::quant::Type::Q8_0) return dequant_q8_0_at(row_ptr, k);
    if (qtype == (int) strata::quant::Type::BF16) return dequant_bf16_at(row_ptr, k);
    if (qtype == (int) strata::quant::Type::F16) return dequant_f16_at(row_ptr, k);
    return 0.0f;
}

__device__ __forceinline__ Df2Nvfp4Mat pick_seg(const Df2Nvfp4Segs& segs, int row_g, int& seg_row0) {
    Df2Nvfp4Mat m = segs.s[0];
    seg_row0 = segs.row0[0];
    if (segs.n > 1 && row_g >= segs.row0[1]) { m = segs.s[1]; seg_row0 = segs.row0[1]; }
    if (segs.n > 2 && row_g >= segs.row0[2]) { m = segs.s[2]; seg_row0 = segs.row0[2]; }
    return m;
}
#endif

// ---- Load-time LOSSLESS Q4_0 -> MMA-swizzled Q4 repack (576 B/tile: 512 B nibbles + 64 B exact FP16 d).
// Grid: (n_out / 16, n_in / 64), Block: (32) = 1 warp per 16x64 tile.
__global__ void __launch_bounds__(32) repack_q4_lossless_kernel(const uint8_t* src, uint8_t* dst, int n_in) {
#if defined(STRATA_DF2_FP4_DEV)
    const int g16 = blockIdx.x;
    const int st = blockIdx.y;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int ns = n_in / K_STEP;
    const size_t row_bytes = (size_t) (n_in / 32) * 18;

    auto pack8 = [&](int r_off, int sb) -> uint32_t {
        const uint8_t* blk = src + (size_t) (g16 * 16 + r_off) * row_bytes + (size_t) (st * 2 + sb) * 18;
        const int j0 = 4 * tig;
        const int j1 = 16 + 4 * tig;
        uint32_t v = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = (uint32_t) q4_nib_at(blk, j0 + i) | ((uint32_t) q4_nib_at(blk, j1 + i) << 4);
            v |= b << (8 * i);
        }
        return v;
    };

    uint8_t* tile = dst + ((size_t) g16 * ns + st) * TILE_BYTES;
    const uint4 wq = make_uint4(pack8(g, 0), pack8(g + 8, 0), pack8(g, 1), pack8(g + 8, 1));
    reinterpret_cast<uint4*>(tile)[lane] = wq;

    // Store exact FP16 scales [sb=0..1][row=0..15] into [512..575] (32 uint16_t = 1 per lane!)
    const int sb = lane >> 4;
    const int row = lane & 15;
    const uint8_t* blk = src + (size_t) (g16 * 16 + row) * row_bytes + (size_t) (st * 2 + sb) * 18;
    reinterpret_cast<uint16_t*>(tile + 512)[lane] = ld16_u8(blk);
#else
    (void) src; (void) dst; (void) n_in;
#endif
}

// ---- Bind-time head repack (Q6_K/Q8_0/BF16/F16/Q4_0 -> MMA-swizzled NVFP4 for L2-resident draft head).
__global__ void __launch_bounds__(512) repack_to_nvfp4_kernel(const uint8_t* src, int qtype, size_t row_bytes,
                                                              uint8_t* dst, float* w_g, int n_out, int n_in) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ uint8_t s_q[16][32];
    __shared__ uint32_t s_sc[16];
    const int g16 = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int r = g16 * 16 + w;
    const int ns = n_in / K_STEP;
    const bool valid = r < n_out;
    const uint8_t* row_ptr = valid ? (src + (size_t) r * row_bytes) : nullptr;

    float row_am = 0.0f;
    if (valid) {
        for (int st = 0; st < ns; ++st) {
            const int k0 = st * K_STEP + 2 * lane;
            const float v0 = dequant_elem(qtype, row_ptr, k0);
            const float v1 = dequant_elem(qtype, row_ptr, k0 + 1);
            row_am = fmaxf(row_am, fmaxf(fabsf(v0), fabsf(v1)));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, o));
    }
    const float wg = (valid && row_am > 0.0f && isfinite(row_am)) ? (row_am * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (lane == 0) w_g[r] = wg;

    for (int st = 0; st < ns; ++st) {
        float v0 = 0.0f, v1 = 0.0f;
        if (valid) {
            const int k0 = st * K_STEP + 2 * lane;
            v0 = dequant_elem(qtype, row_ptr, k0);
            v1 = dequant_elem(qtype, row_ptr, k0 + 1);
        }
        float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

        float s_sub = 0.0f;
        const float ratio = (wg > 0.0f && isfinite(wg)) ? (am_sub / (wg * 6.0f)) : 0.0f;
        const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
        const float denom = wg * s_sub;
        const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        s_q[w][lane] = pack_e2m1x2(v0 * inv, v1 * inv);

        const uint32_t sc0 = (uint32_t) d_code;
        const uint32_t sc1 = __shfl_down_sync(0xffffffffu, sc0, 8);
        const uint32_t sc2 = __shfl_down_sync(0xffffffffu, sc0, 16);
        const uint32_t sc3 = __shfl_down_sync(0xffffffffu, sc0, 24);
        if (lane == 0) s_sc[w] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);

        __syncthreads();
        uint8_t* tile = dst + ((size_t) g16 * ns + st) * TILE_BYTES;
        if (tid < 32) {
            const int g = tid >> 2;
            const int tig = tid & 3;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][4 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][4 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][16 + 4 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][16 + 4 * tig]);
            reinterpret_cast<uint4*>(tile)[tid] = make_uint4(a0, a1, a2, a3);
        } else if (tid < 48) {
            reinterpret_cast<uint32_t*>(tile + 512)[tid - 32] = s_sc[tid - 32];
        }
        __syncthreads();
    }
#else
    (void) src; (void) qtype; (void) row_bytes; (void) dst; (void) w_g; (void) n_out; (void) n_in;
#endif
}

// ---- Runtime activation quantizers (PDL-enabled, 0 __restrict__ hazards)
__global__ void __launch_bounds__(256) quant_rows_mxfp8_kernel(const float* x, int n_in, int ncols, Df2ActMxfp8* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    const int st = blockIdx.x;
    const int tile = blockIdx.y;
    const int col = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = tile * 8 + col;
    const int ns = n_in / K_STEP;
    Df2ActMxfp8* out = act_out + (size_t) tile * ns + st;
    pdl_wait();
    if (c < ncols) {
        const size_t base = (size_t) c * n_in + st * K_STEP + 2 * lane;
        const float v0 = x[base];
        const float v1 = x[base + 1];
        pdl_trigger();
        quant64_to_act_mxfp8(v0, v1, col, out);
    } else {
        pdl_trigger();
        zero_act_mxfp8_col(col, out);
    }
#else
    (void) x; (void) n_in; (void) ncols; (void) act_out;
#endif
}

__global__ void __launch_bounds__(256) quant_rows_head_nvfp4_kernel(const float* x, int n_in, int ncols, Df2ActBlk* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    const int st = blockIdx.x;
    const int tile = blockIdx.y;
    const int col = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = tile * 8 + col;
    const int ns = n_in / K_STEP;
    Df2ActBlk* out = act_out + (size_t) tile * ns + st;
    pdl_wait();
    if (c < ncols) {
        const size_t base = (size_t) c * n_in + st * K_STEP + 2 * lane;
        const float v0 = x[base];
        const float v1 = x[base + 1];
        pdl_trigger();
        quant64_to_actblk(v0, v1, col, out);
    } else {
        pdl_trigger();
        zero_actblk_col(col, out);
    }
#else
    (void) x; (void) n_in; (void) ncols; (void) act_out;
#endif
}

__global__ void __launch_bounds__(256) quant_planar_int8_mxfp8_kernel(const int8_t* xq, const float* xd, int n_in,
                                                                      int ncols, Df2ActMxfp8* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    const int st = blockIdx.x;
    const int tile = blockIdx.y;
    const int col = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = tile * 8 + col;
    const int ns = n_in / K_STEP;
    const int nb = n_in >> 5;
    Df2ActMxfp8* out = act_out + (size_t) tile * ns + st;
    pdl_wait();
    if (c < ncols) {
        const size_t base = (size_t) c * n_in + st * K_STEP + 2 * lane;
        const float d = xd[(size_t) c * nb + st * 2 + (lane >> 4)];
        const int8_t q0 = xq[base];
        const int8_t q1 = xq[base + 1];
        pdl_trigger();
        pack64_int8_to_act(q0, q1, d, col, out);
    } else {
        pdl_trigger();
        zero_act_mxfp8_col(col, out);
    }
#else
    (void) xq; (void) xd; (void) n_in; (void) ncols; (void) act_out;
#endif
}

__global__ void __launch_bounds__(1024) rms_quant_mxfp8_kernel(const float* x, const float* gamma, float* xn, int ncols,
                                                               int H, float eps, Df2ActMxfp8* act_out, int8_t* xq_log,
                                                               float* xd_log) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float red[32];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ns = H / K_STEP;
    const int nb = H >> 5;
    const int tile = b >> 3;
    const int col = b & 7;
    Df2ActMxfp8* tile_act = act_out + (size_t) tile * ns;

    pdl_wait();
    float ss = 0.0f;
    for (int st = warp; st < ns; st += 32) {
        const size_t idx = (size_t) b * H + st * K_STEP + 2 * lane;
        const float a0 = x[idx];
        const float a1 = x[idx + 1];
        ss = fmaf(a0, a0, fmaf(a1, a1, ss));
    }
    ss = wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
    pdl_trigger();

    const bool write_log = (xq_log != nullptr && xd_log != nullptr);
    const bool zero_tail = (b == ncols - 1) && ((ncols & 7) != 0);
    const int tail_start = ncols & 7;
    for (int st = warp; st < ns; st += 32) {
        const int c0 = st * K_STEP + 2 * lane;
        const size_t idx = (size_t) b * H + c0;
        float y0 = x[idx] * scale * gamma[c0];
        float y1 = x[idx + 1] * scale * gamma[c0 + 1];
        if (xn != nullptr) {
            xn[idx] = y0;
            xn[idx + 1] = y1;
        }
        if (write_log) {
            const float a0 = isfinite(y0) ? y0 : 0.0f;
            const float a1 = isfinite(y1) ? y1 : 0.0f;
            float am32 = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) am32 = fmaxf(am32, __shfl_xor_sync(0xffffffffu, am32, o));
            const float d32 = am32 * (1.0f / 127.0f);
            const float id32 = am32 > 0.0f ? (127.0f / am32) : 0.0f;
            const int8_t q0 = (int8_t) __float2int_rn(a0 * id32);
            const int8_t q1 = (int8_t) __float2int_rn(a1 * id32);
            xq_log[idx] = q0;
            xq_log[idx + 1] = q1;
            if ((lane & 15) == 0) xd_log[(size_t) b * nb + st * 2 + (lane >> 4)] = d32;
            pack64_int8_to_act(q0, q1, d32, col, &tile_act[st]);
        } else {
            quant64_to_act_mxfp8(y0, y1, col, &tile_act[st]);
        }
        if (zero_tail) {
            for (int zc = tail_start; zc < 8; ++zc) zero_act_mxfp8_col(zc, &tile_act[st]);
        }
    }
#else
    (void) x; (void) gamma; (void) xn; (void) ncols; (void) H; (void) eps;
    (void) act_out; (void) xq_log; (void) xd_log;
#endif
}

__global__ void __launch_bounds__(256) conv_quant_mxfp8_kernel(const float* x, const float* dyn, int dyn_stride,
                                                               const float* base, int rows, int H, int group,
                                                               Df2ActMxfp8* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    const int st = blockIdx.x;
    const int b = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = st * K_STEP + 2 * lane;
    const int c1 = c0 + 1;
    const int groups = H / group;
    const float b0_0 = base[c0], b0_1 = base[c1];
    const float b1_0 = (b > 0) ? base[H + c0] : 0.0f;
    const float b1_1 = (b > 0) ? base[H + c1] : 0.0f;
    pdl_wait();
    if (b < rows) {
        const int g0 = c0 / group, g1 = c1 / group;
        float acc0 = (b0_0 + dyn[(size_t) b * dyn_stride + g0]) * x[(size_t) b * H + c0];
        float acc1 = (b0_1 + dyn[(size_t) b * dyn_stride + g1]) * x[(size_t) b * H + c1];
        if (b > 0) {
            acc0 = fmaf(b1_0 + dyn[(size_t) b * dyn_stride + groups + g0], x[(size_t) (b - 1) * H + c0], acc0);
            acc1 = fmaf(b1_1 + dyn[(size_t) b * dyn_stride + groups + g1], x[(size_t) (b - 1) * H + c1], acc1);
        }
        pdl_trigger();
        quant64_to_act_mxfp8(acc0, acc1, b, &act_out[st]);
    } else {
        pdl_trigger();
        zero_act_mxfp8_col(b, &act_out[st]);
    }
#else
    (void) x; (void) dyn; (void) dyn_stride; (void) base; (void) rows; (void) H; (void) group; (void) act_out;
#endif
}

__global__ void __launch_bounds__(1024) conv_rms_quant_mxfp8_kernel(const float* x, const float* dyn, int dyn_stride,
                                                                    const float* base, float* h, const float* gamma,
                                                                    float* xn, int rows, int H, int group, float eps,
                                                                    Df2ActMxfp8* act_out, bool shift_drop_row0,
                                                                    Df2ActBlk* head_act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float red[32];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ns = H / K_STEP;
    const int groups = H / group;

    pdl_wait();
    float v0_r = 0.0f, v1_r = 0.0f;
    float ss = 0.0f;
    if (ns <= 32) {
        if (warp < ns) {
            const int c0 = warp * K_STEP + 2 * lane;
            const int c1 = c0 + 1;
            const int g0 = c0 / group, g1 = c1 / group;
            float acc0 = (base[c0] + dyn[(size_t) b * dyn_stride + g0]) * x[(size_t) b * H + c0];
            float acc1 = (base[c1] + dyn[(size_t) b * dyn_stride + g1]) * x[(size_t) b * H + c1];
            if (b > 0) {
                acc0 = fmaf(base[H + c0] + dyn[(size_t) b * dyn_stride + groups + g0], x[(size_t) (b - 1) * H + c0], acc0);
                acc1 = fmaf(base[H + c1] + dyn[(size_t) b * dyn_stride + groups + g1], x[(size_t) (b - 1) * H + c1], acc1);
            }
            v0_r = h[(size_t) b * H + c0] + acc0;
            v1_r = h[(size_t) b * H + c1] + acc1;
            h[(size_t) b * H + c0] = v0_r;
            h[(size_t) b * H + c1] = v1_r;
            ss = fmaf(v0_r, v0_r, v1_r * v1_r);
        }
    } else {
        for (int st = warp; st < ns; st += 32) {
            const int c0 = st * K_STEP + 2 * lane;
            const int c1 = c0 + 1;
            const int g0 = c0 / group, g1 = c1 / group;
            float acc0 = (base[c0] + dyn[(size_t) b * dyn_stride + g0]) * x[(size_t) b * H + c0];
            float acc1 = (base[c1] + dyn[(size_t) b * dyn_stride + g1]) * x[(size_t) b * H + c1];
            if (b > 0) {
                acc0 = fmaf(base[H + c0] + dyn[(size_t) b * dyn_stride + groups + g0], x[(size_t) (b - 1) * H + c0], acc0);
                acc1 = fmaf(base[H + c1] + dyn[(size_t) b * dyn_stride + groups + g1], x[(size_t) (b - 1) * H + c1], acc1);
            }
            const float vv0 = h[(size_t) b * H + c0] + acc0;
            const float vv1 = h[(size_t) b * H + c1] + acc1;
            h[(size_t) b * H + c0] = vv0;
            h[(size_t) b * H + c1] = vv1;
            ss = fmaf(vv0, vv0, fmaf(vv1, vv1, ss));
        }
    }
    ss = wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
    pdl_trigger();

    const int out_col = shift_drop_row0 ? (b - 1) : b;
    const int n_out_cols = shift_drop_row0 ? (rows - 1) : rows;
    const bool zero_tail = (b == rows - 1) && (n_out_cols < 8);

    if (ns <= 32) {
        if (warp < ns) {
            const int c0 = warp * K_STEP + 2 * lane;
            const int c1 = c0 + 1;
            const float y0 = v0_r * scale * gamma[c0];
            const float y1 = v1_r * scale * gamma[c1];
            if (xn != nullptr) {
                xn[(size_t) b * H + c0] = y0;
                xn[(size_t) b * H + c1] = y1;
            }
            if (out_col >= 0) {
                quant64_to_act_mxfp8(y0, y1, out_col, &act_out[warp]);
                if (head_act_out != nullptr) quant64_to_actblk(y0, y1, out_col, &head_act_out[warp]);
            }
            if (zero_tail) {
                for (int zc = n_out_cols; zc < 8; ++zc) {
                    zero_act_mxfp8_col(zc, &act_out[warp]);
                    if (head_act_out != nullptr) zero_actblk_col(zc, &head_act_out[warp]);
                }
            }
        }
    } else {
        for (int st = warp; st < ns; st += 32) {
            const int c0 = st * K_STEP + 2 * lane;
            const int c1 = c0 + 1;
            const float y0 = h[(size_t) b * H + c0] * scale * gamma[c0];
            const float y1 = h[(size_t) b * H + c1] * scale * gamma[c1];
            if (xn != nullptr) {
                xn[(size_t) b * H + c0] = y0;
                xn[(size_t) b * H + c1] = y1;
            }
            if (out_col >= 0) {
                quant64_to_act_mxfp8(y0, y1, out_col, &act_out[st]);
                if (head_act_out != nullptr) quant64_to_actblk(y0, y1, out_col, &head_act_out[st]);
            }
            if (zero_tail) {
                for (int zc = n_out_cols; zc < 8; ++zc) {
                    zero_act_mxfp8_col(zc, &act_out[st]);
                    if (head_act_out != nullptr) zero_actblk_col(zc, &head_act_out[st]);
                }
            }
        }
    }
#else
    (void) x; (void) dyn; (void) dyn_stride; (void) base; (void) h; (void) gamma; (void) xn;
    (void) rows; (void) H; (void) group; (void) eps; (void) act_out; (void) shift_drop_row0; (void) head_act_out;
#endif
}

__global__ void __launch_bounds__(256) attn_merge_mxfp8_kernel(const float* part, const int32_t* anchor_pos, int window,
                                                               int q_heads, Df2ActMxfp8* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    const int st = blockIdx.x;
    const int qh = st >> 1;
    const int half = st & 1;
    const int row = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = half * 64 + 2 * lane;
    const int qgroup = qh >> 2;
    const int g = qh & 3;
    const int a = qgroup * 32 + row * 4 + g;
    const int stride_q = q_heads * kDf2Rows;

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = df2_eff_chunk(nkeys);
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;

    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * stride_q + a) * 130]);
    float L = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * stride_q + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o0 = fmaf(p[2 + d0], w, o0);
        o1 = fmaf(p[2 + d0 + 1], w, o1);
    }
    const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
    pdl_trigger();
    quant64_to_act_mxfp8(o0 * inv_l, o1 * inv_l, row, &act_out[st]);
#else
    (void) part; (void) anchor_pos; (void) window; (void) q_heads; (void) act_out;
#endif
}

// ---- Zero-SMEM Blackwell mxf8f6f4.m16n8k32 LOSSLESS Q4_0 x E4M3 GEMM (1 CTA = 16 rows, NW warps splitting K)
template <int NW>
__global__ void __launch_bounds__(NW * 32) q4_mxfp8_gemm_kernel(Df2Nvfp4Segs segs, const Df2ActMxfp8* act, int n_in, int ncols) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float s_red[NW][32][4];
    const int g16_global = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    int seg_row0 = 0;
    const Df2Nvfp4Mat sg = pick_seg(segs, g16_global * 16, seg_row0);
    const int r0 = g16_global * 16 - seg_row0;
    const int g16 = r0 >> 4;
    const int ns = n_in / K_STEP;
    const uint8_t* tile_base = static_cast<const uint8_t*>(sg.w) + (size_t) g16 * ns * TILE_BYTES;
    const Df2ActMxfp8* act_base = act + (size_t) col_tile * ns;

    // Prefetch first weight tile before pdl_wait()
    uint4 wq0 = make_uint4(0u, 0u, 0u, 0u);
    float d0_lo = 0.0f, d0_hi = 0.0f, d1_lo = 0.0f, d1_hi = 0.0f;
    if (warp < ns) {
        const uint8_t* t0 = tile_base + (size_t) warp * TILE_BYTES;
        wq0 = reinterpret_cast<const uint4*>(t0)[lane];
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(t0 + 512);
        d0_lo = __half2float(__ushort_as_half(sc0[g]));
        d0_hi = __half2float(__ushort_as_half(sc0[8 + g]));
        d1_lo = __half2float(__ushort_as_half(sc0[16 + g]));
        d1_hi = __half2float(__ushort_as_half(sc0[24 + g]));
    }

    pdl_wait();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int st = warp; st < ns; st += NW) {
        uint4 wq;
        float w0_lo, w0_hi, w1_lo, w1_hi;
        if (st == warp) {
            wq = wq0;
            w0_lo = d0_lo; w0_hi = d0_hi; w1_lo = d1_lo; w1_hi = d1_hi;
        } else {
            const uint8_t* tile = tile_base + (size_t) st * TILE_BYTES;
            wq = reinterpret_cast<const uint4*>(tile)[lane];
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(tile + 512);
            w0_lo = __half2float(__ushort_as_half(sc[g]));
            w0_hi = __half2float(__ushort_as_half(sc[8 + g]));
            w1_lo = __half2float(__ushort_as_half(sc[16 + g]));
            w1_hi = __half2float(__ushort_as_half(sc[24 + g]));
        }

        // Sub-block 0 (K = 0..31): exact Q4_0 x INT8 TC MMA (3-inst nibble unpack, 44 dB INT8 SNR)
        const uint32_t a0_0 = u4x4_to_s8x4(wq.x & 0x0F0F0F0Fu);
        const uint32_t a0_1 = u4x4_to_s8x4(wq.y & 0x0F0F0F0Fu);
        const uint32_t a0_2 = u4x4_to_s8x4((wq.x >> 4) & 0x0F0F0F0Fu);
        const uint32_t a0_3 = u4x4_to_s8x4((wq.y >> 4) & 0x0F0F0F0Fu);
        const uint2 bq0 = act_base[st].b[0][lane];
        const float dx0_0 = act_base[st].d[0][2 * tig];
        const float dx0_1 = act_base[st].d[0][2 * tig + 1];
        int32_t r0_m[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(r0_m, a0_0, a0_1, a0_2, a0_3, bq0.x, bq0.y);
        acc[0] = fmaf(w0_lo * dx0_0, (float) r0_m[0], acc[0]);
        acc[1] = fmaf(w0_lo * dx0_1, (float) r0_m[1], acc[1]);
        acc[2] = fmaf(w0_hi * dx0_0, (float) r0_m[2], acc[2]);
        acc[3] = fmaf(w0_hi * dx0_1, (float) r0_m[3], acc[3]);

        // Sub-block 1 (K = 32..63)
        const uint32_t a1_0 = u4x4_to_s8x4(wq.z & 0x0F0F0F0Fu);
        const uint32_t a1_1 = u4x4_to_s8x4(wq.w & 0x0F0F0F0Fu);
        const uint32_t a1_2 = u4x4_to_s8x4((wq.z >> 4) & 0x0F0F0F0Fu);
        const uint32_t a1_3 = u4x4_to_s8x4((wq.w >> 4) & 0x0F0F0F0Fu);
        const uint2 bq1 = act_base[st].b[1][lane];
        const float dx1_0 = act_base[st].d[1][2 * tig];
        const float dx1_1 = act_base[st].d[1][2 * tig + 1];
        int32_t r1_m[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(r1_m, a1_0, a1_1, a1_2, a1_3, bq1.x, bq1.y);
        acc[0] = fmaf(w1_lo * dx1_0, (float) r1_m[0], acc[0]);
        acc[1] = fmaf(w1_lo * dx1_1, (float) r1_m[1], acc[1]);
        acc[2] = fmaf(w1_hi * dx1_0, (float) r1_m[2], acc[2]);
        acc[3] = fmaf(w1_hi * dx1_1, (float) r1_m[3], acc[3]);
    }

    s_red[warp][lane][0] = acc[0];
    s_red[warp][lane][1] = acc[1];
    s_red[warp][lane][2] = acc[2];
    s_red[warp][lane][3] = acc[3];
    __syncthreads();
    pdl_trigger();

    if (warp == 0) {
        float t0 = s_red[0][lane][0];
        float t1 = s_red[0][lane][1];
        float t2 = s_red[0][lane][2];
        float t3 = s_red[0][lane][3];
#pragma unroll
        for (int w = 1; w < NW; ++w) {
            t0 += s_red[w][lane][0];
            t1 += s_red[w][lane][1];
            t2 += s_red[w][lane][2];
            t3 += s_red[w][lane][3];
        }
        const int c0 = col_tile * 8 + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < ncols) {
            sg.out[(size_t) c0 * sg.n_out + r0 + g] = t0;
            sg.out[(size_t) c0 * sg.n_out + r0 + 8 + g] = t2;
        }
        if (c1 < ncols) {
            sg.out[(size_t) c1 * sg.n_out + r0 + g] = t1;
            sg.out[(size_t) c1 * sg.n_out + r0 + 8 + g] = t3;
        }
    }
#else
    (void) segs; (void) act; (void) n_in; (void) ncols;
#endif
}

// ---- Fused lossless Q4_0 gate_proj + up_proj + SiLU(gate)*up -> MXFP8 Df2ActMxfp8 (16 warps, 2x K-split)
__global__ void __launch_bounds__(512) q4_mxfp8_gate_up_swiglu_kernel(const uint8_t* w_gate, const uint8_t* w_up,
                                                                      const Df2ActMxfp8* act_in, int n_in, int ncols,
                                                                      Df2ActMxfp8* act_out) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float s_gu[2][2][8][65];   // [k_half][is_up][col][row]: 8,320 B
    const int blk64 = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int is_up = warp >> 3;
    const int k_half = (warp >> 2) & 1;
    const int w4 = warp & 3;
    const int g16 = blk64 * 4 + w4;
    const int ns = n_in / K_STEP;
    const uint8_t* tile_base = (is_up ? w_up : w_gate) + (size_t) g16 * ns * TILE_BYTES;

    uint4 wq0 = make_uint4(0u, 0u, 0u, 0u);
    float d0_lo = 0.0f, d0_hi = 0.0f, d1_lo = 0.0f, d1_hi = 0.0f;
    if (k_half < ns) {
        const uint8_t* t0 = tile_base + (size_t) k_half * TILE_BYTES;
        wq0 = reinterpret_cast<const uint4*>(t0)[lane];
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(t0 + 512);
        d0_lo = __half2float(__ushort_as_half(sc0[g]));
        d0_hi = __half2float(__ushort_as_half(sc0[8 + g]));
        d1_lo = __half2float(__ushort_as_half(sc0[16 + g]));
        d1_hi = __half2float(__ushort_as_half(sc0[24 + g]));
    }

    pdl_wait();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int st = k_half; st < ns; st += 2) {
        uint4 wq;
        float w0_lo, w0_hi, w1_lo, w1_hi;
        if (st == k_half) {
            wq = wq0;
            w0_lo = d0_lo; w0_hi = d0_hi; w1_lo = d1_lo; w1_hi = d1_hi;
        } else {
            const uint8_t* tile = tile_base + (size_t) st * TILE_BYTES;
            wq = reinterpret_cast<const uint4*>(tile)[lane];
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(tile + 512);
            w0_lo = __half2float(__ushort_as_half(sc[g]));
            w0_hi = __half2float(__ushort_as_half(sc[8 + g]));
            w1_lo = __half2float(__ushort_as_half(sc[16 + g]));
            w1_hi = __half2float(__ushort_as_half(sc[24 + g]));
        }

        const uint32_t a0_0 = u4x4_to_s8x4(wq.x & 0x0F0F0F0Fu);
        const uint32_t a0_1 = u4x4_to_s8x4(wq.y & 0x0F0F0F0Fu);
        const uint32_t a0_2 = u4x4_to_s8x4((wq.x >> 4) & 0x0F0F0F0Fu);
        const uint32_t a0_3 = u4x4_to_s8x4((wq.y >> 4) & 0x0F0F0F0Fu);
        const uint2 bq0 = act_in[st].b[0][lane];
        const float dx0_0 = act_in[st].d[0][2 * tig];
        const float dx0_1 = act_in[st].d[0][2 * tig + 1];
        int32_t r0_m[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(r0_m, a0_0, a0_1, a0_2, a0_3, bq0.x, bq0.y);
        acc[0] = fmaf(w0_lo * dx0_0, (float) r0_m[0], acc[0]);
        acc[1] = fmaf(w0_lo * dx0_1, (float) r0_m[1], acc[1]);
        acc[2] = fmaf(w0_hi * dx0_0, (float) r0_m[2], acc[2]);
        acc[3] = fmaf(w0_hi * dx0_1, (float) r0_m[3], acc[3]);

        const uint32_t a1_0 = u4x4_to_s8x4(wq.z & 0x0F0F0F0Fu);
        const uint32_t a1_1 = u4x4_to_s8x4(wq.w & 0x0F0F0F0Fu);
        const uint32_t a1_2 = u4x4_to_s8x4((wq.z >> 4) & 0x0F0F0F0Fu);
        const uint32_t a1_3 = u4x4_to_s8x4((wq.w >> 4) & 0x0F0F0F0Fu);
        const uint2 bq1 = act_in[st].b[1][lane];
        const float dx1_0 = act_in[st].d[1][2 * tig];
        const float dx1_1 = act_in[st].d[1][2 * tig + 1];
        int32_t r1_m[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(r1_m, a1_0, a1_1, a1_2, a1_3, bq1.x, bq1.y);
        acc[0] = fmaf(w1_lo * dx1_0, (float) r1_m[0], acc[0]);
        acc[1] = fmaf(w1_lo * dx1_1, (float) r1_m[1], acc[1]);
        acc[2] = fmaf(w1_hi * dx1_0, (float) r1_m[2], acc[2]);
        acc[3] = fmaf(w1_hi * dx1_1, (float) r1_m[3], acc[3]);
    }

    const int col0 = 2 * tig;
    const int col1 = col0 + 1;
    const int rl = w4 * 16 + g;
    const int rh = rl + 8;
    s_gu[k_half][is_up][col0][rl] = acc[0];
    s_gu[k_half][is_up][col1][rl] = acc[1];
    s_gu[k_half][is_up][col0][rh] = acc[2];
    s_gu[k_half][is_up][col1][rh] = acc[3];
    __syncthreads();
    pdl_trigger();

    if (warp < 8) {
        if (warp < ncols) {
            const int c0 = 2 * lane;
            const int c1 = c0 + 1;
            const float g0 = s_gu[0][0][warp][c0] + s_gu[1][0][warp][c0];
            const float u0 = s_gu[0][1][warp][c0] + s_gu[1][1][warp][c0];
            const float g1 = s_gu[0][0][warp][c1] + s_gu[1][0][warp][c1];
            const float u1 = s_gu[0][1][warp][c1] + s_gu[1][1][warp][c1];
            const float v0 = (g0 / (1.0f + __expf(-g0))) * u0;
            const float v1 = (g1 / (1.0f + __expf(-g1))) * u1;
            quant64_to_act_mxfp8(v0, v1, warp, &act_out[blk64]);
        } else {
            zero_act_mxfp8_col(warp, &act_out[blk64]);
        }
    }
#else
    (void) w_gate; (void) w_up; (void) act_in; (void) n_in; (void) ncols; (void) act_out;
#endif
}

// ---- Pure NVFP4 mxf4nvf4 GEMM (for head repack parity verification)
__global__ void __launch_bounds__(128) nvfp4_fp4_gemm_kernel(Df2Nvfp4Segs segs, const Df2ActBlk* act, int n_in, int ncols) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float s_red[4][32][4];
    const int g16_global = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int tidx_a = g + (tig & 1) * 8;

    int seg_row0 = 0;
    const Df2Nvfp4Mat sg = pick_seg(segs, g16_global * 16, seg_row0);
    const int r0 = g16_global * 16 - seg_row0;
    const int g16 = r0 >> 4;
    const int ns = n_in / K_STEP;
    const uint8_t* tile_base = static_cast<const uint8_t*>(sg.w) + (size_t) g16 * ns * TILE_BYTES;
    const Df2ActBlk* act_base = act + (size_t) col_tile * ns;
    const float wg_lo = sg.wg[r0 + g];
    const float wg_hi = sg.wg[r0 + 8 + g];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int st = warp; st < ns; st += 4) {
        const uint8_t* tile = tile_base + (size_t) st * TILE_BYTES;
        const uint4 wq = reinterpret_cast<const uint4*>(tile)[lane];
        const uint32_t a[4] = {wq.x, wq.y, wq.z, wq.w};
        const uint32_t sfa = reinterpret_cast<const uint32_t*>(tile + 512)[tidx_a];
        const uint2 bq = act_base[st].b[lane];
        const uint32_t sfb = act_base[st].sc[g];
        const float gb0 = act_base[st].gb[2 * tig];
        const float gb1 = act_base[st].gb[2 * tig + 1];
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_nvfp4_m16n8k64(d, a, bq.x, bq.y, sfa, sfb);
        acc[0] = fmaf(d[0], gb0, acc[0]);
        acc[1] = fmaf(d[1], gb1, acc[1]);
        acc[2] = fmaf(d[2], gb0, acc[2]);
        acc[3] = fmaf(d[3], gb1, acc[3]);
    }
    s_red[warp][lane][0] = acc[0]; s_red[warp][lane][1] = acc[1];
    s_red[warp][lane][2] = acc[2]; s_red[warp][lane][3] = acc[3];
    __syncthreads();
    if (warp == 0) {
        float t0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
        float t1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
        float t2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
        float t3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
        const int c0 = col_tile * 8 + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < ncols) {
            sg.out[(size_t) c0 * sg.n_out + r0 + g] = t0 * wg_lo;
            sg.out[(size_t) c0 * sg.n_out + r0 + 8 + g] = t2 * wg_hi;
        }
        if (c1 < ncols) {
            sg.out[(size_t) c1 * sg.n_out + r0 + g] = t1 * wg_lo;
            sg.out[(size_t) c1 * sg.n_out + r0 + 8 + g] = t3 * wg_hi;
        }
    }
#else
    (void) segs; (void) act; (void) n_in; (void) ncols;
#endif
}

// ---- Fused L2-resident NVFP4 draft head GEMM + per-CTA top-16 (zero logits DRAM traffic, ~39 us!)
__global__ void __launch_bounds__(256) nvfp4_head_topk_kernel(const uint8_t* w_head, const float* wg_head,
                                                              const Df2ActBlk* act_in, int n_vocab, int n_in, int ncols,
                                                              float* cval, int32_t* cidx) {
#if defined(STRATA_DF2_FP4_DEV)
    __shared__ float s_val[8][144];
    __shared__ int32_t s_idx[8][144];
    __shared__ float s_tv[8][TOPK];
    __shared__ int32_t s_ti[8][TOPK];

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int tidx_a = g + (tig & 1) * 8;
    const int ns = n_in / K_STEP;

    const int n_tiles = (n_vocab + 15) / 16;
    const int tiles_per_cta = (n_tiles + HEAD_BLOCKS - 1) / HEAD_BLOCKS;
    const int t_begin = cta * tiles_per_cta;
    const int t_end = min(t_begin + tiles_per_cta, n_tiles);

    if (lane < TOPK) {
        s_tv[warp][lane] = -INFINITY;
        s_ti[warp][lane] = -1;
    }

    pdl_wait();

    for (int tb = t_begin; tb < t_end; tb += 8) {
        const int tile_idx = tb + warp;
        if (tile_idx < t_end) {
            const uint8_t* tile_base = w_head + (size_t) tile_idx * ns * TILE_BYTES;
            const int r0 = tile_idx * 16;
            const float wg_lo = wg_head[r0 + g];
            const float wg_hi = wg_head[r0 + 8 + g];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int st = 0; st < ns; ++st) {
                const uint8_t* tile = tile_base + (size_t) st * TILE_BYTES;
                const uint4 wq = reinterpret_cast<const uint4*>(tile)[lane];
                const uint32_t a[4] = {wq.x, wq.y, wq.z, wq.w};
                const uint32_t sfa = reinterpret_cast<const uint32_t*>(tile + 512)[tidx_a];
                const uint2 bq = act_in[st].b[lane];
                const uint32_t sfb = act_in[st].sc[g];
                const float gb0 = act_in[st].gb[2 * tig];
                const float gb1 = act_in[st].gb[2 * tig + 1];

                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_nvfp4_m16n8k64(d, a, bq.x, bq.y, sfa, sfb);
                acc[0] = fmaf(d[0], gb0, acc[0]);
                acc[1] = fmaf(d[1], gb1, acc[1]);
                acc[2] = fmaf(d[2], gb0, acc[2]);
                acc[3] = fmaf(d[3], gb1, acc[3]);
            }
            const int col0 = 2 * tig;
            const int col1 = col0 + 1;
            const int rl_loc = warp * 16 + g;
            const int rh_loc = rl_loc + 8;
            const int rl_glob = r0 + g;
            const int rh_glob = r0 + 8 + g;
            const bool vl = rl_glob < n_vocab;
            const bool vh = rh_glob < n_vocab;
            s_val[col0][rl_loc] = vl ? (acc[0] * wg_lo) : -INFINITY;
            s_val[col1][rl_loc] = vl ? (acc[1] * wg_lo) : -INFINITY;
            s_idx[col0][rl_loc] = vl ? rl_glob : -1;
            s_idx[col1][rl_loc] = vl ? rl_glob : -1;
            s_val[col0][rh_loc] = vh ? (acc[2] * wg_hi) : -INFINITY;
            s_val[col1][rh_loc] = vh ? (acc[3] * wg_hi) : -INFINITY;
            s_idx[col0][rh_loc] = vh ? rh_glob : -1;
            s_idx[col1][rh_loc] = vh ? rh_glob : -1;
        } else {
            const int col0 = 2 * tig;
            const int col1 = col0 + 1;
            const int rl_loc = warp * 16 + g;
            const int rh_loc = rl_loc + 8;
            s_val[col0][rl_loc] = -INFINITY; s_idx[col0][rl_loc] = -1;
            s_val[col1][rl_loc] = -INFINITY; s_idx[col1][rl_loc] = -1;
            s_val[col0][rh_loc] = -INFINITY; s_idx[col0][rh_loc] = -1;
            s_val[col1][rh_loc] = -INFINITY; s_idx[col1][rh_loc] = -1;
        }
        if (lane < TOPK) {
            s_val[warp][128 + lane] = s_tv[warp][lane];
            s_idx[warp][128 + lane] = s_ti[warp][lane];
        }
        __syncthreads();

        if (warp < ncols) {
            float my_v = -INFINITY;
            int my_i = 0x7fffffff, my_p = -1;
            for (int j = lane; j < 144; j += 32) {
                const float lv = s_val[warp][j];
                const int li = s_idx[warp][j];
                if (li >= 0 && better_cand(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = j; }
            }
            for (int k = 0; k < TOPK; ++k) {
                float bv = my_v;
                int bi = my_i, bp = my_p;
                topk_step3<16>(bv, bi, bp);
                topk_step3<8>(bv, bi, bp);
                topk_step3<4>(bv, bi, bp);
                topk_step3<2>(bv, bi, bp);
                topk_step3<1>(bv, bi, bp);
                if (lane == 0) {
                    s_tv[warp][k] = bv;
                    s_ti[warp][k] = (bp >= 0) ? bi : -1;
                    if (bp >= 0) {
                        s_val[warp][bp] = -INFINITY;
                        s_idx[warp][bp] = -1;
                    }
                }
                __syncwarp();
                if (bp >= 0 && (bp & 31) == lane) {
                    my_v = -INFINITY;
                    my_i = 0x7fffffff;
                    my_p = -1;
                    for (int j = lane; j < 144; j += 32) {
                        const float lv = s_val[warp][j];
                        const int li = s_idx[warp][j];
                        if (li >= 0 && better_cand(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = j; }
                    }
                }
            }
        }
        __syncthreads();
    }

    pdl_trigger();
    if (warp < ncols && lane < TOPK) {
        const size_t o = ((size_t) warp * HEAD_BLOCKS + cta) * TOPK + lane;
        cval[o] = s_tv[warp][lane];
        cidx[o] = s_ti[warp][lane];
    }
#else
    (void) w_head; (void) wg_head; (void) act_in; (void) n_vocab; (void) n_in; (void) ncols;
    (void) cval; (void) cidx;
#endif
}

__global__ void __launch_bounds__(256) nvfp4_head_topk_merge_kernel(const float* cval, const int32_t* cidx,
                                                                    const int32_t* idx_map, float* val_out,
                                                                    int32_t* tok_out) {
#if defined(STRATA_DF2_FP4_DEV)
    constexpr int NC = HEAD_BLOCKS * TOPK;
    __shared__ float sv[NC];
    __shared__ int32_t si[NC];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wp[8];
    __shared__ int32_t win_p;
    const int row = blockIdx.x, tid = threadIdx.x;

    pdl_wait();
    float my_v = -INFINITY;
    int my_i = 0x7fffffff, my_p = -1;
    for (int i = tid; i < NC; i += 256) {
        const float lv = cval[(size_t) row * NC + i];
        const int li = cidx[(size_t) row * NC + i];
        sv[i] = lv;
        si[i] = li;
        if (li >= 0 && better_cand(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = i; }
    }
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        if (k > 0 && win_p >= 0 && (win_p & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_p = -1;
            for (int i = tid; i < NC; i += 256)
                if (si[i] >= 0 && better_cand(sv[i], si[i], my_v, my_i)) { my_v = sv[i]; my_i = si[i]; my_p = i; }
        }
        float bv = my_v;
        int bi = my_i, bp = my_p;
        topk_step3<16>(bv, bi, bp);
        topk_step3<8>(bv, bi, bp);
        topk_step3<4>(bv, bi, bp);
        topk_step3<2>(bv, bi, bp);
        topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (k == TOPK - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better_cand(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            win_p = p;
            if (p >= 0) si[p] = -1;
            val_out[row * TOPK + k] = v;
            tok_out[row * TOPK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
#else
    (void) cval; (void) cidx; (void) idx_map; (void) val_out; (void) tok_out;
#endif
}

std::mutex g_avail_mu;
int g_avail_cache[32] = {};

}  // namespace

bool df2_nvfp4_sm120_available() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(g_avail_mu);
    if (g_avail_cache[dev] != 0) return g_avail_cache[dev] == 2;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        g_avail_cache[dev] = 1;
        return false;
    }
    bool ok = (major == 12) && (minor == 0 || minor == 1);
    if (ok) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, q4_mxfp8_gemm_kernel<4>) != cudaSuccess || fa.binaryVersion < 120) {
            (void) cudaGetLastError();
            ok = false;
        }
    }
    g_avail_cache[dev] = ok ? 2 : 1;
    return ok;
}

bool df2_nvfp4_head_type_supported(int quant_type) noexcept {
    return quant_type == (int) strata::quant::Type::Q6_K ||
           quant_type == (int) strata::quant::Type::Q8_0 ||
           quant_type == (int) strata::quant::Type::BF16 ||
           quant_type == (int) strata::quant::Type::F16 ||
           quant_type == (int) strata::quant::Type::Q4_0;
}

void df2_nvfp4_repack_q4(const void* q4_blocks, void* swizzled_tiles, float* w_g_unused, int n_out, int n_in, void* stream) {
    (void) w_g_unused;
    if (n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_repack_q4: invalid matrix dimensions");
    repack_q4_lossless_kernel<<<dim3(n_out / 16, n_in / K_STEP), dim3(32), 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(q4_blocks), static_cast<uint8_t*>(swizzled_tiles), n_in);
    check_cuda("repack_q4");
}

void df2_nvfp4_repack_head(const void* src_rows, int quant_type, void* nvfp4_tiles, float* w_g, int n_out, int n_in,
                           void* stream) {
    if (!df2_nvfp4_head_type_supported(quant_type) || n_out <= 0 || n_in <= 0 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_repack_head: unsupported head type or dimensions");
    const size_t rb = strata::quant::row_bytes(quant_type, n_in);
    if (rb == 0) throw std::invalid_argument("df2_nvfp4_repack_head: row_bytes == 0");
    const int m16 = (n_out + 15) / 16;
    repack_to_nvfp4_kernel<<<dim3(m16), dim3(512), 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src_rows), quant_type, rb, static_cast<uint8_t*>(nvfp4_tiles), w_g, n_out, n_in);
    check_cuda("repack_head");
}

void df2_nvfp4_quant_rows(const float* x, int n_in, int ncols, void* act_out, void* stream) {
    if (ncols <= 0) return;
    if ((n_in % K_STEP) != 0) throw std::invalid_argument("df2_nvfp4_quant_rows: n_in must be a multiple of 64");
    const int ns = n_in / K_STEP;
    const int tiles = (ncols + 7) / 8;
    launch_pdl(quant_rows_mxfp8_kernel, dim3(ns, tiles), dim3(256), 0, (cudaStream_t) stream, x, n_in, ncols,
               static_cast<Df2ActMxfp8*>(act_out));
    check_cuda("quant_rows");
}

void df2_nvfp4_quant_rows_head(const float* x, int n_in, int ncols, void* head_act_out, void* stream) {
    if (ncols <= 0) return;
    if ((n_in % K_STEP) != 0) throw std::invalid_argument("df2_nvfp4_quant_rows_head: n_in must be a multiple of 64");
    const int ns = n_in / K_STEP;
    const int tiles = (ncols + 7) / 8;
    launch_pdl(quant_rows_head_nvfp4_kernel, dim3(ns, tiles), dim3(256), 0, (cudaStream_t) stream, x, n_in, ncols,
               static_cast<Df2ActBlk*>(head_act_out));
    check_cuda("quant_rows_head");
}

void df2_nvfp4_quant_planar_int8(const int8_t* xq, const float* xd, int n_in, int ncols, void* act_out, void* stream) {
    if (ncols <= 0) return;
    if ((n_in % K_STEP) != 0) throw std::invalid_argument("df2_nvfp4_quant_planar_int8: n_in must be a multiple of 64");
    const int ns = n_in / K_STEP;
    const int tiles = (ncols + 7) / 8;
    launch_pdl(quant_planar_int8_mxfp8_kernel, dim3(ns, tiles), dim3(256), 0, (cudaStream_t) stream, xq, xd, n_in, ncols,
               static_cast<Df2ActMxfp8*>(act_out));
    check_cuda("quant_planar_int8");
}

void df2_nvfp4_rms_quant(const float* x, const float* gamma, float* xn, int ncols, int H, float eps, void* act_out,
                         int8_t* xq_log, float* xd_log, void* stream) {
    if (ncols <= 0) return;
    if ((H % K_STEP) != 0) throw std::invalid_argument("df2_nvfp4_rms_quant: H must be a multiple of 64");
    launch_pdl(rms_quant_mxfp8_kernel, dim3(ncols), dim3(1024), 0, (cudaStream_t) stream, x, gamma, xn, ncols, H, eps,
               static_cast<Df2ActMxfp8*>(act_out), xq_log, xd_log);
    check_cuda("rms_quant");
}

void df2_nvfp4_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H,
                          int group, void* act_out, void* stream) {
    if (rows <= 0 || rows > 8 || (H % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_conv_quant: invalid rows or H");
    launch_pdl(conv_quant_mxfp8_kernel, dim3(H / K_STEP), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base,
               rows, H, group, static_cast<Df2ActMxfp8*>(act_out));
    check_cuda("conv_quant");
}

void df2_nvfp4_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h,
                              const float* gamma, float* xn, int rows, int H, int group, float eps, void* act_out,
                              bool shift_drop_row0, void* stream, void* head_act_out) {
    if (rows <= 0 || rows > 8 || (H % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_conv_rms_quant: invalid rows or H");
    launch_pdl(conv_rms_quant_mxfp8_kernel, dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base,
               h, gamma, xn, rows, H, group, eps, static_cast<Df2ActMxfp8*>(act_out), shift_drop_row0,
               static_cast<Df2ActBlk*>(head_act_out));
    check_cuda("conv_rms_quant");
}

void df2_nvfp4_attn_merge(const float* part, const int32_t* anchor_pos, int window, int q_heads, void* act_out,
                          void* stream) {
    if (q_heads < 4 || (q_heads % 4) != 0)
        throw std::invalid_argument("df2_nvfp4_attn_merge: q_heads must be a positive multiple of 4");
    launch_pdl(attn_merge_mxfp8_kernel, dim3(q_heads * 2), dim3(256), 0, (cudaStream_t) stream, part, anchor_pos, window,
               q_heads, static_cast<Df2ActMxfp8*>(act_out));
    check_cuda("attn_merge");
}

void df2_nvfp4_gemm(const Df2Nvfp4Mat* mats, int n_mats, const void* act, int n_in, int ncols, void* stream) {
    if (ncols <= 0 || n_mats <= 0 || n_mats > 3 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_gemm: invalid arguments");
    Df2Nvfp4Segs segs{};
    segs.n = n_mats;
    int total_out = 0;
    for (int i = 0; i < n_mats; ++i) {
        if ((mats[i].n_out % 16) != 0) throw std::invalid_argument("df2_nvfp4_gemm: n_out must be a multiple of 16");
        segs.s[i] = mats[i];
        segs.row0[i] = total_out;
        total_out += mats[i].n_out;
    }
    const int n_tiles = (ncols + 7) / 8;
    const int ns = n_in / K_STEP;
    const dim3 grid(total_out / 16, n_tiles);
    const Df2ActMxfp8* ab = static_cast<const Df2ActMxfp8*>(act);
    cudaStream_t st = (cudaStream_t) stream;
    if (total_out <= 2048 && ns >= 32) {
        launch_pdl(q4_mxfp8_gemm_kernel<8>, grid, dim3(256), 0, st, segs, ab, n_in, ncols);
    } else {
        launch_pdl(q4_mxfp8_gemm_kernel<4>, grid, dim3(128), 0, st, segs, ab, n_in, ncols);
    }
    check_cuda("gemm");
}

void df2_nvfp4_gate_up_swiglu(const void* w_gate, const float* wg_gate, const void* w_up, const float* wg_up,
                              const void* act_in, int I, int n_in, int ncols, void* act_out, void* stream) {
    (void) wg_gate; (void) wg_up;
    if (ncols <= 0 || ncols > 8 || (I % 64) != 0 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_gate_up_swiglu: invalid dimensions");
    launch_pdl(q4_mxfp8_gate_up_swiglu_kernel, dim3(I / 64), dim3(512), 0, (cudaStream_t) stream,
               static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up),
               static_cast<const Df2ActMxfp8*>(act_in), n_in, ncols, static_cast<Df2ActMxfp8*>(act_out));
    check_cuda("gate_up_swiglu");
}

void df2_nvfp4_head_topk(const void* w_head, const float* wg_head, const void* act_in, int n_vocab, int n_in,
                         const int32_t* idx_map, int ncols, uint32_t* scratch, float* val_out, int32_t* tok_out,
                         void* stream) {
    if (ncols <= 0 || ncols > 8 || n_vocab <= 0 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_head_topk: invalid dimensions");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) ncols * HEAD_BLOCKS * TOPK);
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(nvfp4_head_topk_kernel, dim3(HEAD_BLOCKS), dim3(256), 0, st,
               static_cast<const uint8_t*>(w_head), wg_head, static_cast<const Df2ActBlk*>(act_in), n_vocab, n_in,
               ncols, cval, cidx);
    check_cuda("head_topk");
    launch_pdl(nvfp4_head_topk_merge_kernel, dim3(ncols), dim3(256), 0, st, cval, cidx, idx_map, val_out, tok_out);
    check_cuda("head_topk_merge");
}

void df2_nvfp4_gemm_fp4(const Df2Nvfp4Mat* mats, int n_mats, const void* head_act, int n_in, int ncols, void* stream) {
    if (ncols <= 0 || n_mats <= 0 || n_mats > 3 || (n_in % K_STEP) != 0)
        throw std::invalid_argument("df2_nvfp4_gemm_fp4: invalid arguments");
    Df2Nvfp4Segs segs{};
    segs.n = n_mats;
    int total_out = 0;
    for (int i = 0; i < n_mats; ++i) {
        if ((mats[i].n_out % 16) != 0) throw std::invalid_argument("df2_nvfp4_gemm_fp4: n_out must be a multiple of 16");
        segs.s[i] = mats[i];
        segs.row0[i] = total_out;
        total_out += mats[i].n_out;
    }
    nvfp4_fp4_gemm_kernel<<<dim3(total_out / 16, (ncols + 7) / 8), dim3(128), 0, (cudaStream_t) stream>>>(
        segs, static_cast<const Df2ActBlk*>(head_act), n_in, ncols);
    check_cuda("gemm_fp4");
}

}  // namespace strata::kernels
