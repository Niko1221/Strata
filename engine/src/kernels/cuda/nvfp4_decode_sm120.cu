// src/kernels/cuda/nvfp4_decode_sm120.cu - Clean-room MIT Blackwell (sm_120a/sm_121a) Tensor Core NVFP4 decode/verify.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA (mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32,
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3) and GGML
// block_nvfp4 layout:
//   - block_nvfp4 (64 values, 36 bytes): uint8_t d[4] (UE4M3 sub-block scales per 16 vals), uint8_t qs[32] (64 E2M1).
//   - In each 16-value sub-block (8 bytes of qs), low nibbles are elements 0..7 and high nibbles are elements 8..15.
//   - Mode 1 (W4A8 INT8 TC m16n8k16): E2M1 x 2 maps losslessly to signed int8 via 4 inline uint32_t immediates.
//   - Modes 2/3 (W4A4 native mxf4nvf4.m16n8k64): O(1) deterministic tile builder (BN=16, 0 global atomics),
//     Q8_1 -> split-half NVFP4 activation quantizer, coalesced double-buffered SMEM pipeline, fused SwiGLU +
//     NVFP4 H quantizer, and coalesced down-projection scatter (0 spills).
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/core/emulate.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

constexpr int kTypeNVFP4 = 40;
constexpr int kCnMax = 16;

constexpr int kTcBN = 16;
constexpr int kTcBSNvfp4 = 36;
constexpr int kTcActBlk = 48;
constexpr int kTcWStride = 48;
constexpr int kTcAStride = 48;
constexpr int kTcMaxGroups = 4096;
constexpr int kTcMaxEntries = 4096;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct Nvfp4Block {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(Nvfp4Block) == 36);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_NVFP4_DEC_DEV 1
#endif

// 2 * E2M1 signed int8 codebook packed as 4 little-endian uint32 immediates:
//   pos lo: {0, 1, 2, 3}, pos hi: {4, 6, 8, 12}, neg lo: {0, -1, -2, -3}, neg hi: {-4, -6, -8, -12}
constexpr uint32_t kFp4W0 = 0x03020100u;
constexpr uint32_t kFp4W1 = 0x0C080604u;
constexpr uint32_t kFp4W2 = 0xFDFEFF00u;
constexpr uint32_t kFp4NegHi = 0xF4F8FAFCu;

__device__ __forceinline__ uint32_t ld32_u(const uint8_t* p) {
    if (((uintptr_t) p & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
        return (uint32_t) lo | ((uint32_t) hi << 16);
    }
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
           ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
}

__device__ __forceinline__ uint32_t ld32_fast(const uint8_t* p, bool aligned4) {
    return aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(p)) : ld32_u(p);
}

__device__ __forceinline__ float ld_f32_u(const uint8_t* p) {
    if (((uintptr_t) p & 3u) == 0u) return __ldg(reinterpret_cast<const float*>(p));
    return __uint_as_float(ld32_u(p));
}

// Convert UE4M3 byte to 0.5f * float (folding the 0.5 factor of kvalues_fp4 = 2 * E2M1!).
__device__ __forceinline__ float ue4m3_half_to_f32(uint8_t v) {
    if (v == 0u || v == 0x7Fu || v == 0xFFu) return 0.0f;
    const uint32_t exp = (uint32_t) (v >> 3) & 0x0Fu;
    const uint32_t man = (uint32_t) v & 0x07u;
    if (exp == 0u) return ldexpf((float) man, -10);
    return ldexpf((float) (8u + man), (int) exp - 11);
}

// Map 4 low nibbles (4-bit E2M1 codes in bytes 0..3) -> 4 signed int8 (2 * E2M1).
__device__ __forceinline__ uint32_t fp4_nib4_to_s8x4(uint32_t nib4) {
    const uint32_t sel = 0x32103210u | ((nib4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kFp4W0, kFp4W1, nib4);
    const uint32_t hi0 = __byte_perm(kFp4W2, kFp4NegHi, nib4);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kFp4W0, kFp4W1, nib4 >> 16);
    const uint32_t hi1 = __byte_perm(kFp4W2, kFp4NegHi, nib4 >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return __byte_perm(t0, t1, 0x6420);
}

#if defined(STRATA_NVFP4_DEC_DEV)
__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// Load up to 4 NVFP4 blocks (<= 36 uint32s = 144 B) per row for 16 contiguous rows owned by this warp into
// s_w_warp[16][36] using 100%-coalesced 32-lane transactions (one 128B + one 16B cache line per row).
__device__ __forceinline__ void stage_nvfp4_rows16(
    const uint8_t* __restrict__ base_row0, size_t row_stride, int r_start, int r_limit,
    int blk_offset, int n_blk64, bool aligned4, int lane, uint32_t (&s_w)[16][36]) {
    const int n_u32 = n_blk64 * 9;  // 9 uint32s = 36 B per block_nvfp4 (max 36 uint32s for 4 blocks)
    const size_t blk_byte_off = (size_t) blk_offset * sizeof(Nvfp4Block);
#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        if (r_start + rr < r_limit) {
            const uint8_t* p = base_row0 + (size_t) rr * row_stride + blk_byte_off;
            if (lane < n_u32) {
                s_w[rr][lane] = aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(p) + lane)
                                         : ld32_u(p + lane * 4);
            }
            if (lane + 32 < n_u32) {
                s_w[rr][lane + 32] = aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(p) + lane + 32)
                                              : ld32_u(p + (lane + 32) * 4);
            }
        } else {
            if (lane < n_u32) s_w[rr][lane] = 0u;
            if (lane + 32 < n_u32) s_w[rr][lane + 32] = 0u;
        }
    }
    __syncwarp();
}

// Evaluate 16 staged rows in s_w[16][36] against up to 16 tokens in s_xq[16 * 256] (one <=256-elem chunk).
__device__ __forceinline__ void eval_nvfp4_chunk256_tc_smem(
    const uint32_t (&s_w)[16][36], bool v0, bool v1, int n_blk64, bool has_hi,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx,
    int g, int tig, float (&acc)[2][4]) {
#if defined(STRATA_NVFP4_DEC_DEV)
    const int b_u32_off = (tig & 1);   // 0 or 1 (word offset within the 2-word = 8-byte sub-block)
    const int hi_nib = (tig >> 1);     // 0 for k=0..7 (low nibbles), 1 for k=8..15 (high nibbles)
    const uint32_t* w0 = s_w[g];
    const uint32_t* w1 = s_w[8 + g];

    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint32_t d0_pack = v0 ? w0[blk * 9] : 0u;
        const uint32_t d1_pack = v1 ? w1[blk * 9] : 0u;

#pragma unroll
        for (int is = 0; is < 4; ++is) {
            const float dw0 = v0 ? ue4m3_half_to_f32((uint8_t) ((d0_pack >> (8 * is)) & 0xFFu)) : 0.0f;
            const float dw1 = v1 ? ue4m3_half_to_f32((uint8_t) ((d1_pack >> (8 * is)) & 0xFFu)) : 0.0f;

            const int q_idx = blk * 9 + 1 + is * 2 + b_u32_off;
            const uint32_t raw0 = v0 ? w0[q_idx] : 0u;
            const uint32_t raw1 = v1 ? w1[q_idx] : 0u;
            const uint32_t nib0 = hi_nib ? ((raw0 >> 4) & 0x0F0F0F0Fu) : (raw0 & 0x0F0F0F0Fu);
            const uint32_t nib1 = hi_nib ? ((raw1 >> 4) & 0x0F0F0F0Fu) : (raw1 & 0x0F0F0F0Fu);
            const uint32_t a0 = v0 ? fp4_nib4_to_s8x4(nib0) : 0u;
            const uint32_t a1 = v1 ? fp4_nib4_to_s8x4(nib1) : 0u;

            const int b32 = blk * 2 + (is >> 1);
            const int half16 = is & 1;

            auto run_nt = [&](int nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b32];
                const float dx1 = s_dx[t1 * 8 + b32];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            };
            run_nt(0);
            if (has_hi) run_nt(1);
        }
    }
#else
    (void) s_w; (void) v0; (void) v1; (void) n_blk64; (void) has_hi;
    (void) s_xq; (void) s_dx; (void) g; (void) tig; (void) acc;
#endif
}

// Kernel 1: Fused NVFP4 gate + up + SwiGLU + Q8_1 quantization using INT8 Tensor Cores (m16n8k16, kCnMax = 16).
// Grid: (n_ff / 32, cap_groups), Block: 128 (4 warps: warps 0..1 = 32 gate rows, warps 2..3 = 32 up rows).
__global__ void __launch_bounds__(128) nvfp4_gu_tc_sm120_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const Q81Block* __restrict__ xq, NativeExpertLayout L, Q81Block* __restrict__ hq) {
#if defined(STRATA_NVFP4_DEC_DEV)
    const int g_idx = (int) blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int e0 = grp_start[g_idx], e1 = grp_start[g_idx + 1];
    if (e0 >= e1) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;      // 0,1 = gate rows [0..15], [16..31]; 2,3 = up rows [0..15], [16..31]
    const int lane = tid & 31;
    const int g = lane >> 2;        // 0..7
    const int tig = lane & 3;       // 0..3

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_idx]);
    const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((L.gu_row & 3u) == 0u) && ((L.up_off & 3u) == 0u);
    const float s_scale = L.tail_off ? ld_f32_u(blob + L.tail_off + ((warp < 2) ? 0u : 4u)) : 1.0f;

    const int r_tile = (int) blockIdx.x * 32 + (warp & 1) * 16;
    const size_t base_off = (warp < 2) ? 0u : L.up_off;
    const uint8_t* w_base = blob + base_off + (size_t) r_tile * L.gu_row;

    const int xb = (int) (L.n_embd >> 5);       // 80 Q8_1 blocks for 2560
    const int hb = (int) (L.n_ff >> 5);         // 20 Q8_1 blocks for 640
    const int n_chunks = (int) (L.n_embd >> 8); // 10 chunks of 256 elements (4 NVFP4 blocks = 8 Q8_1 blocks)

    __shared__ alignas(16) int8_t s_xq[kCnMax * 256]; // 4,096 B
    __shared__ float s_dx[kCnMax * 8];                //   512 B
    __shared__ float s_res[kCnMax][64];               // 4,096 B
    __shared__ alignas(16) uint32_t s_w[4][16][36];   // 9,216 B (total 17.9 KB -> max occupancy!)

    for (int c0 = e0; c0 < e1; c0 += kCnMax) {
        const int cn = min(kCnMax, e1 - c0);
        const bool has_hi = (cn > 8);
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int ch = 0; ch < n_chunks; ++ch) {
            __syncthreads();
            // Cooperatively load cn * 8 Q8_1 blocks (at most 128 blocks = 1 per thread) into 4 KB smem.
            {
                const int j = tid >> 3;
                const int b = tid & 7;
                if (j < cn) {
                    const Q81Block& blk = xq[(size_t) ent_tok[c0 + j] * xb + ch * 8 + b];
                    s_dx[tid] = __low2float(blk.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    uint4* d4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    s_dx[tid] = 0.0f;
                    uint4* d4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            stage_nvfp4_rows16(w_base, L.gu_row, r_tile, (int) L.n_ff, ch * 4, 4, aligned4, lane, s_w[warp]);
            __syncthreads();

            eval_nvfp4_chunk256_tc_smem(s_w[warp], true, true, 4, has_hi, s_xq, s_dx, g, tig, acc);
        }

        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int col0 = ((warp >= 2) ? 32 : 0) + (warp & 1) * 16 + g;
        const int col1 = col0 + 8;
        if (t0 < cn) {
            s_res[t0][col0] = acc[0][0] * s_scale;
            s_res[t0][col1] = acc[0][2] * s_scale;
        }
        if (t1 < cn) {
            s_res[t1][col0] = acc[0][1] * s_scale;
            s_res[t1][col1] = acc[0][3] * s_scale;
        }
        if (has_hi) {
            if (8 + t0 < cn) {
                s_res[8 + t0][col0] = acc[1][0] * s_scale;
                s_res[8 + t0][col1] = acc[1][2] * s_scale;
            }
            if (8 + t1 < cn) {
                s_res[8 + t1][col0] = acc[1][1] * s_scale;
                s_res[8 + t1][col1] = acc[1][3] * s_scale;
            }
        }
        __syncthreads();

        // Fused SwiGLU + exact Q8_1 quantization: 4 warps cover up to 16 tokens (4 iterations max).
        for (int j = warp; j < cn; j += 4) {
            const float gg = s_res[j][lane];
            const float uu = s_res[j][32 + lane];
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
            float amax = fabsf(xi);
            float sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            float d = amax / 127.0f;
            if (!isfinite(d)) d = 0.0f;
            int q = (d > 0.0f && isfinite(xi)) ? __float2int_rn(xi / d) : 0;
            q = max(-127, min(127, q));
            Q81Block* y = hq + (size_t) (c0 + j) * hb + blockIdx.x;
            y->qs[lane] = (int8_t) q;
            if (lane == 0) y->ds = __floats2half2_rn(d, isfinite(sum) ? sum : 0.0f);
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) xq; (void) L; (void) hq;
#endif
}

// Kernel 2: NVFP4 down projection using INT8 Tensor Cores (m16n8k16, kCnMax = 16).
// Grid: (ceil(n_embd / 64), cap_groups), Block: 128 (4 warps x 16 rows = 64 output rows/CTA).
__global__ void __launch_bounds__(128) nvfp4_down_tc_sm120_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const Q81Block* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
#if defined(STRATA_NVFP4_DEC_DEV)
    const int g_idx = (int) blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int e0 = grp_start[g_idx], e1 = grp_start[g_idx + 1];
    if (e0 >= e1) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * 64 + warp * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = (r0 < L.n_embd);
    const bool v1 = (r1 < L.n_embd);

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_idx]);
    const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((L.down_off & 3u) == 0u) && ((L.d_row & 3u) == 0u);
    const float s_down = L.tail_off ? ld_f32_u(blob + L.tail_off + 8) : 1.0f;

    const uint8_t* w_base = blob + L.down_off + (size_t) r_base * L.d_row;

    const int hb = (int) (L.n_ff >> 5);       // 20 Q8_1 blocks (n_ff = 640 -> 10 NVFP4 blocks)
    const int n_blk64 = (int) (L.n_ff >> 6);  // 10 NVFP4 blocks

    __shared__ alignas(16) int8_t s_xq[kCnMax * 256]; // 4,096 B
    __shared__ float s_dx[kCnMax * 8];                //   512 B
    __shared__ alignas(16) uint32_t s_w[4][16][36];   // 9,216 B (total 13.8 KB -> max occupancy!)

    for (int c0 = e0; c0 < e1; c0 += kCnMax) {
        const int cn = min(kCnMax, e1 - c0);
        const bool has_hi = (cn > 8);
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int b0 = 0; b0 < n_blk64; b0 += 4) {
            const int nb64 = min(4, n_blk64 - b0);
            const int nb32 = nb64 * 2;
            __syncthreads();
            {
                const int j = tid >> 3;
                const int b = tid & 7;
                if (j < cn && b < nb32) {
                    const Q81Block& blk = hq[(size_t) (c0 + j) * hb + b0 * 2 + b];
                    s_dx[tid] = __low2float(blk.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    uint4* d4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    s_dx[tid] = 0.0f;
                    uint4* d4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            stage_nvfp4_rows16(w_base, L.d_row, r_base, (int) L.n_embd, b0, nb64, aligned4, lane, s_w[warp]);
            __syncthreads();

            eval_nvfp4_chunk256_tc_smem(s_w[warp], v0, v1, nb64, has_hi, s_xq, s_dx, g, tig, acc);
        }

        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        if (t0 < cn) {
            const int dst = ent_dst[c0 + t0];
            if (v0) out[(size_t) dst * L.n_embd + r0] = acc[0][0] * s_down;
            if (v1) out[(size_t) dst * L.n_embd + r1] = acc[0][2] * s_down;
        }
        if (t1 < cn) {
            const int dst = ent_dst[c0 + t1];
            if (v0) out[(size_t) dst * L.n_embd + r0] = acc[0][1] * s_down;
            if (v1) out[(size_t) dst * L.n_embd + r1] = acc[0][3] * s_down;
        }
        if (has_hi) {
            if (8 + t0 < cn) {
                const int dst = ent_dst[c0 + 8 + t0];
                if (v0) out[(size_t) dst * L.n_embd + r0] = acc[1][0] * s_down;
                if (v1) out[(size_t) dst * L.n_embd + r1] = acc[1][2] * s_down;
            }
            if (8 + t1 < cn) {
                const int dst = ent_dst[c0 + 8 + t1];
                if (v0) out[(size_t) dst * L.n_embd + r0] = acc[1][1] * s_down;
                if (v1) out[(size_t) dst * L.n_embd + r1] = acc[1][3] * s_down;
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) hq; (void) L; (void) out;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src_glob));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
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

__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = (float) fp8;
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}
#endif

// O(1) deterministic tile descriptor builder (0 global atomics, loops over chunks of 512 up to cap_groups <= 4096).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
__global__ void __launch_bounds__(512) nvfp4_tc_build_tiles_kernel(
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    int32_t* __restrict__ total_ntiles,
    uint32_t* __restrict__ tile_desc,
    int max_groups,
    int max_tiles,
    int min_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    __shared__ int32_t s_warp_sum[16];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    if (ng > max_groups) ng = max_groups;
    if (ng > kTcMaxGroups) ng = kTcMaxGroups;

    int running_base = 0;
    for (int g0 = 0; g0 < ng; g0 += 512) {
        const int g = g0 + tid;
        int r0 = 0, cnt = 0, nt = 0;
        if (g < ng) {
            r0 = grp_start[g];
            const int r1 = grp_start[g + 1];
            cnt = (r1 > r0) ? (r1 - r0) : 0;
            nt = (cnt >= min_cnt) ? ((cnt + kTcBN - 1) / kTcBN) : 0;
        }

        int val = nt;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
            if (lane >= s) val += y;
        }
        if (lane == 31) s_warp_sum[warp] = val;
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
                if (lane >= s) wv += y;
            }
            if (lane < 16) s_warp_sum[lane] = wv;
        }
        __syncthreads();

        const int base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
        const int excl = running_base + base + val - nt;
        if (g < ng) {
            for (int lt = 0; lt < nt; ++lt) {
                const int dst_t = excl + lt;
                if (dst_t < max_tiles) {
                    const int rs = r0 + lt * kTcBN;
                    const int rc = min(kTcBN, cnt - lt * kTcBN);
                    tile_desc[dst_t] = ((uint32_t) g << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
                }
            }
        }
        running_base += s_warp_sum[15];
        __syncthreads();
    }

    if (tid == 0) {
        total_ntiles[0] = (running_base < max_tiles) ? running_base : max_tiles;
    }
#else
    (void) grp_start; (void) n_groups; (void) total_ntiles; (void) tile_desc;
    (void) max_groups; (void) max_tiles; (void) min_cnt;
#endif
}

// Kernel 1 (W4A4 mxf4nvf4): Fused NVFP4 gate + up + SwiGLU + split-half NVFP4 quantization.
// Grid: (n_ff / 64, max_tiles), Block: 256 (8 warps: warps 0..3 = 64 gate rows, warps 4..7 = 64 up rows).
__global__ void __launch_bounds__(256) nvfp4_tc_gu_mxf4_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Q81Block* __restrict__ xq,
    NativeExpertLayout L,
    uint8_t* __restrict__ hq_fp4,
    size_t hq_row_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const int ntile = (int) blockIdx.y;
    if (ntile >= total_ntiles_p[0]) return;

    const uint32_t desc = tile_desc[ntile];
    const int r_cnt = (int) (desc & 0x1Fu);
    const int r_start = (int) ((desc >> 5) & 0xFFFu);
    const int grp = (int) ((desc >> 17) & 0xFFFu);
    if (r_cnt <= 0) return;

    __shared__ union {
        struct {
            alignas(16) uint8_t wqs[2][128 * kTcWStride];
            uint32_t wsc[2][128];
        } mma;
        alignas(16) float epi[16][128];
    } u;
    __shared__ alignas(16) uint8_t s_aqs[2][kTcBN * kTcAStride];
    __shared__ uint32_t s_asc[2][kTcBN];
    __shared__ float s_agb[2][kTcBN];
    __shared__ uint32_t s_q8[8][18];
    __shared__ int32_t s_tok[kTcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int rl = tid >> 3;
    const int lc = tid & 7;

    if (tid < kTcBN) {
        s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        if (tid >= r_cnt) {
            s_asc[0][tid] = 0u;
            s_asc[1][tid] = 0u;
            s_agb[0][tid] = 0.0f;
            s_agb[1][tid] = 0.0f;
            uint4* z0 = reinterpret_cast<uint4*>(s_aqs[0] + tid * kTcAStride);
            uint4* z1 = reinterpret_cast<uint4*>(s_aqs[1] + tid * kTcAStride);
            z0[0] = make_uint4(0u, 0u, 0u, 0u);
            z0[1] = make_uint4(0u, 0u, 0u, 0u);
            z1[0] = make_uint4(0u, 0u, 0u, 0u);
            z1[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int f_tile = (int) blockIdx.x;
    const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
    const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((L.gu_row & 3u) == 0u) && ((L.up_off & 3u) == 0u);
    const float s_gate = L.tail_off ? ld_f32_u(blob + L.tail_off + 0u) : 1.0f;
    const float s_up   = L.tail_off ? ld_f32_u(blob + L.tail_off + 4u) : 1.0f;

    const int f_row0 = f_tile * 64;
    const uint8_t* const wr0 = blob + (size_t) (f_row0 + rl) * L.gu_row;
    const uint8_t* const wr1 = blob + (size_t) (f_row0 + rl + 32) * L.gu_row;
    const uint8_t* const wr2 = blob + L.up_off + (size_t) (f_row0 + rl) * L.gu_row;
    const uint8_t* const wr3 = blob + L.up_off + (size_t) (f_row0 + rl + 32) * L.gu_row;

    const int xb = (int) (L.n_embd >> 5);
    const int n_blk64 = (int) (L.n_embd >> 6);
    const int sub = lane >> 3;
    const int j = lane & 7;

    const int a_off = (warp * 16 + 8 * (lm & 1) + l8) * kTcWStride + 16 * (lm >> 1);
    const int b_off = (8 * (lm >> 1) + l8) * kTcAStride + 16 * (lm & 1);

    auto quant_act_step = [&](int st, int buf) {
        for (int p = 0; p < 2; ++p) {
            const int r = p * 8 + warp;
            if (r < r_cnt) {
                const int tok = s_tok[r];
                const uint8_t* ap = reinterpret_cast<const uint8_t*>(xq + (size_t) tok * xb + (size_t) st * 2u);
                const bool ap4 = (((uintptr_t) ap & 3u) == 0u);
                if (lane < 18) s_q8[warp][lane] = ld32_fast(ap + lane * 4, ap4);
                __syncwarp();

                const uint32_t* q32 = &s_q8[warp][0];
                const half2 ds_h2 = *reinterpret_cast<const half2*>(sub < 2 ? &q32[0] : &q32[9]);
                const float d_q8 = __low2float(ds_h2);
                const int8_t* qs_p = reinterpret_cast<const int8_t*>(sub < 2 ? &q32[1] : &q32[10]);
                const int off = 16 * (sub & 1) + j;
                const float r0 = d_q8 * (float) qs_p[off];
                const float r1 = d_q8 * (float) qs_p[off + 8];
                const float v0 = isfinite(r0) ? r0 : 0.0f;
                const float v1 = isfinite(r1) ? r1 : 0.0f;

                float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

                float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
                am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

                const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
                float s_sub = 0.0f;
                const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
                const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
                const float denom = g_blk * s_sub;
                const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
                const float q0 = v0 * inv;
                const float q1 = v1 * inv;

                s_aqs[buf][r * kTcAStride + lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
                uint32_t d_pack = (j == 0) ? ((uint32_t) d_code << (8 * sub)) : 0u;
                d_pack |= __shfl_xor_sync(0xffffffffu, d_pack, 8);
                d_pack |= __shfl_xor_sync(0xffffffffu, d_pack, 16);
                if (lane == 0) {
                    s_asc[buf][r] = d_pack;
                    s_agb[buf][r] = g_blk;
                }
            }
        }
    };

    auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
        const size_t sb = (size_t) st * kTcBSNvfp4;
        const size_t qo = sb + 4u + (size_t) lc * 4u;
        q0 = ld32_fast(wr0 + qo, aligned4);
        q1 = ld32_fast(wr1 + qo, aligned4);
        q2 = ld32_fast(wr2 + qo, aligned4);
        q3 = ld32_fast(wr3 + qo, aligned4);
        if (lc == 0) wsc = ld32_fast(wr0 + sb, aligned4);
        else if (lc == 1) wsc = ld32_fast(wr1 + sb, aligned4);
        else if (lc == 2) wsc = ld32_fast(wr2 + sb, aligned4);
        else if (lc == 3) wsc = ld32_fast(wr3 + sb, aligned4);
        else wsc = 0u;
    };

    auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 0) * kTcWStride + lc * 4) = q0;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 32) * kTcWStride + lc * 4) = q1;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 64) * kTcWStride + lc * 4) = q2;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 96) * kTcWStride + lc * 4) = q3;
        if (lc < 4) u.mma.wsc[buf][lc * 32 + rl] = wsc;
    };

    uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
    quant_act_step(0, 0);
    load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
    store_w_smem(0, wq0, wq1, wq2, wq3, wsc);
    __syncthreads();

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
    const bool on1 = (r_cnt > 8);

    for (int st = 0; st < n_blk64; ++st) {
        const int buf = st & 1;
        const int nxt = buf ^ 1;
        if (st + 1 < n_blk64) {
            load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
        }

        uint32_t a[4];
        ldsm4(a, u.mma.wqs[buf] + a_off);
        const uint32_t sfa = u.mma.wsc[buf][warp * 16 + tidx_a];

        uint32_t bq[4];
        ldsm4(bq, s_aqs[buf] + b_off);
        const uint32_t sfb0 = s_asc[buf][g];
        const float gb0_0 = s_agb[buf][2 * tig];
        const float gb0_1 = s_agb[buf][2 * tig + 1];

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
        acc0_0 = fmaf(d0[0], gb0_0, acc0_0);
        acc0_1 = fmaf(d0[1], gb0_1, acc0_1);
        acc0_2 = fmaf(d0[2], gb0_0, acc0_2);
        acc0_3 = fmaf(d0[3], gb0_1, acc0_3);

        if (on1) {
            const uint32_t sfb1 = s_asc[buf][8 + g];
            const float gb1_0 = s_agb[buf][8 + 2 * tig];
            const float gb1_1 = s_agb[buf][8 + 2 * tig + 1];
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
            acc1_0 = fmaf(d1[0], gb1_0, acc1_0);
            acc1_1 = fmaf(d1[1], gb1_1, acc1_1);
            acc1_2 = fmaf(d1[2], gb1_0, acc1_2);
            acc1_3 = fmaf(d1[3], gb1_1, acc1_3);
        }

        if (st + 1 < n_blk64) {
            quant_act_step(st + 1, nxt);
            store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            __syncthreads();
        }
    }

    __syncthreads();
    const float sc = (warp < 4) ? s_gate : s_up;
    const int col0 = ((warp >= 4) ? 64 : 0) + (warp & 3) * 16 + g;
    const int col1 = col0 + 8;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < r_cnt) {
        u.epi[t0][col0] = acc0_0 * sc;
        u.epi[t0][col1] = acc0_2 * sc;
    }
    if (t1 < r_cnt) {
        u.epi[t1][col0] = acc0_1 * sc;
        u.epi[t1][col1] = acc0_3 * sc;
    }
    if (on1) {
        if (8 + t0 < r_cnt) {
            u.epi[8 + t0][col0] = acc1_0 * sc;
            u.epi[8 + t0][col1] = acc1_2 * sc;
        }
        if (8 + t1 < r_cnt) {
            u.epi[8 + t1][col0] = acc1_1 * sc;
            u.epi[8 + t1][col1] = acc1_3 * sc;
        }
    }
    __syncthreads();

    for (int t = warp; t < r_cnt; t += 8) {
        const int idx0 = 16 * sub + j;
        const int idx1 = idx0 + 8;
        const float g0 = u.epi[t][idx0];
        const float u0 = u.epi[t][64 + idx0];
        const float g1 = u.epi[t][idx1];
        const float u1 = u.epi[t][64 + idx1];
        const float hv0 = __fmul_rn(g0 / (1.0f + __expf(-g0)), u0);
        const float hv1 = __fmul_rn(g1 / (1.0f + __expf(-g1)), u1);
        const float v0 = isfinite(hv0) ? hv0 : 0.0f;
        const float v1 = isfinite(hv1) ? hv1 : 0.0f;

        float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

        float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
        am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

        const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
        float s_sub = 0.0f;
        const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
        const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
        const float denom = g_blk * s_sub;
        const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        const float q0 = v0 * inv;
        const float q1 = v1 * inv;

        uint8_t* dst = hq_fp4 + (size_t) (r_start + t) * hq_row_bytes + (size_t) f_tile * kTcActBlk;
        dst[lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
        if (j == 0) dst[32 + sub] = d_code;
        if (lane == 0) *reinterpret_cast<float*>(dst + 36) = g_blk;
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) xq; (void) L; (void) hq_fp4; (void) hq_row_bytes;
#endif
}

// Kernel 2 (W4A4 mxf4nvf4): Down projection reading split-half NVFP4 H_fp4 and writing FP32 output.
// Grid: ((n_embd + 127) / 128, max_tiles), Block: 256 (8 warps = 128 output rows/CTA).
__global__ void __launch_bounds__(256) nvfp4_tc_down_mxf4_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const uint8_t* __restrict__ hq_fp4,
    size_t hq_row_bytes,
    NativeExpertLayout L,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const int ntile = (int) blockIdx.y;
    if (ntile >= total_ntiles_p[0]) return;

    const uint32_t desc = tile_desc[ntile];
    const int r_cnt = (int) (desc & 0x1Fu);
    const int r_start = (int) ((desc >> 5) & 0xFFFu);
    const int grp = (int) ((desc >> 17) & 0xFFFu);
    if (r_cnt <= 0) return;

    const int m0 = (int) blockIdx.x * 128;
    const int nrows = min(128, (int) L.n_embd - m0);
    if (nrows <= 0) return;

    __shared__ union {
        struct {
            alignas(16) uint8_t wqs[2][128 * kTcWStride];
            uint32_t wsc[2][128];
        } mma;
        alignas(16) float out[16][128];
    } u;
    __shared__ alignas(16) uint8_t s_aqs[2][kTcBN * kTcAStride];
    __shared__ uint32_t s_asc[2][kTcBN];
    __shared__ float s_agb[2][kTcBN];
    __shared__ int32_t s_dst[kTcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int rl = tid >> 3;
    const int lc = tid & 7;

    if (tid < kTcBN) {
        s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        if (tid >= r_cnt) {
            s_asc[0][tid] = 0u;
            s_asc[1][tid] = 0u;
            s_agb[0][tid] = 0.0f;
            s_agb[1][tid] = 0.0f;
            uint4* z0 = reinterpret_cast<uint4*>(s_aqs[0] + tid * kTcAStride);
            uint4* z1 = reinterpret_cast<uint4*>(s_aqs[1] + tid * kTcAStride);
            z0[0] = make_uint4(0u, 0u, 0u, 0u);
            z0[1] = make_uint4(0u, 0u, 0u, 0u);
            z1[0] = make_uint4(0u, 0u, 0u, 0u);
            z1[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
    const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((L.down_off & 3u) == 0u) && ((L.d_row & 3u) == 0u);
    const float s_down = L.tail_off ? ld_f32_u(blob + L.tail_off + 8u) : 1.0f;

    const bool act_aligned16 = (((uintptr_t) hq_fp4 & 15u) == 0u) && ((hq_row_bytes & 15u) == 0u);
    const bool act_aligned4 = (((uintptr_t) hq_fp4 & 3u) == 0u) && ((hq_row_bytes & 3u) == 0u);

    const uint8_t* const wr0 = (rl + 0 < nrows)  ? (blob + L.down_off + (size_t) (m0 + rl + 0) * L.d_row)  : nullptr;
    const uint8_t* const wr1 = (rl + 32 < nrows) ? (blob + L.down_off + (size_t) (m0 + rl + 32) * L.d_row) : nullptr;
    const uint8_t* const wr2 = (rl + 64 < nrows) ? (blob + L.down_off + (size_t) (m0 + rl + 64) * L.d_row) : nullptr;
    const uint8_t* const wr3 = (rl + 96 < nrows) ? (blob + L.down_off + (size_t) (m0 + rl + 96) * L.d_row) : nullptr;

    const int n_blk64 = (int) (L.n_ff >> 6);
    const int a_off = (warp * 16 + 8 * (lm & 1) + l8) * kTcWStride + 16 * (lm >> 1);
    const int b_off = (8 * (lm >> 1) + l8) * kTcAStride + 16 * (lm & 1);

    auto issue_act = [&](int st, int buf) {
        if (tid < 2 * kTcBN) {
            const int r = tid >> 1;
            const int h = tid & 1;
            if (r < r_cnt) {
                const uint8_t* ap = hq_fp4 + (size_t) (r_start + r) * hq_row_bytes + (size_t) st * kTcActBlk;
                if (act_aligned16) {
                    cp16_async(s_aqs[buf] + r * kTcAStride + 16 * h, ap + 16 * h);
                } else {
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_aqs[buf] + r * kTcAStride + 16 * h);
                    const uint8_t* sp = ap + 16 * h;
#pragma unroll
                    for (int k = 0; k < 4; ++k) dst32[k] = ld32_fast(sp + k * 4, act_aligned4);
                }
            }
        } else if (tid < 3 * kTcBN) {
            const int r = tid - 2 * kTcBN;
            if (r < r_cnt) {
                const uint8_t* ap = hq_fp4 + (size_t) (r_start + r) * hq_row_bytes + (size_t) st * kTcActBlk;
                s_asc[buf][r] = ld32_fast(ap + 32u, act_aligned4);
                s_agb[buf][r] = __uint_as_float(ld32_fast(ap + 36u, act_aligned4));
            }
        }
        if (act_aligned16) cp_commit();
    };

    auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
        const size_t sb = (size_t) st * kTcBSNvfp4;
        const size_t qo = sb + 4u + (size_t) lc * 4u;
        q0 = wr0 ? ld32_fast(wr0 + qo, aligned4) : 0u;
        q1 = wr1 ? ld32_fast(wr1 + qo, aligned4) : 0u;
        q2 = wr2 ? ld32_fast(wr2 + qo, aligned4) : 0u;
        q3 = wr3 ? ld32_fast(wr3 + qo, aligned4) : 0u;
        if (lc == 0) wsc = wr0 ? ld32_fast(wr0 + sb, aligned4) : 0u;
        else if (lc == 1) wsc = wr1 ? ld32_fast(wr1 + sb, aligned4) : 0u;
        else if (lc == 2) wsc = wr2 ? ld32_fast(wr2 + sb, aligned4) : 0u;
        else if (lc == 3) wsc = wr3 ? ld32_fast(wr3 + sb, aligned4) : 0u;
        else wsc = 0u;
    };

    auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 0) * kTcWStride + lc * 4) = q0;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 32) * kTcWStride + lc * 4) = q1;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 64) * kTcWStride + lc * 4) = q2;
        *reinterpret_cast<uint32_t*>(u.mma.wqs[buf] + (rl + 96) * kTcWStride + lc * 4) = q3;
        if (lc < 4) u.mma.wsc[buf][lc * 32 + rl] = wsc;
    };

    uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
    issue_act(0, 0);
    load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
    store_w_smem(0, wq0, wq1, wq2, wq3, wsc);
    if (act_aligned16) cp_wait0();
    __syncthreads();

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
    const bool on1 = (r_cnt > 8);

    for (int st = 0; st < n_blk64; ++st) {
        const int buf = st & 1;
        const int nxt = buf ^ 1;
        if (st + 1 < n_blk64) {
            issue_act(st + 1, nxt);
            load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
        }

        uint32_t a[4];
        ldsm4(a, u.mma.wqs[buf] + a_off);
        const uint32_t sfa = u.mma.wsc[buf][warp * 16 + tidx_a];

        uint32_t bq[4];
        ldsm4(bq, s_aqs[buf] + b_off);
        const uint32_t sfb0 = s_asc[buf][g];
        const float gb0_0 = s_agb[buf][2 * tig];
        const float gb0_1 = s_agb[buf][2 * tig + 1];

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
        acc0_0 = fmaf(d0[0], gb0_0, acc0_0);
        acc0_1 = fmaf(d0[1], gb0_1, acc0_1);
        acc0_2 = fmaf(d0[2], gb0_0, acc0_2);
        acc0_3 = fmaf(d0[3], gb0_1, acc0_3);

        if (on1) {
            const uint32_t sfb1 = s_asc[buf][8 + g];
            const float gb1_0 = s_agb[buf][8 + 2 * tig];
            const float gb1_1 = s_agb[buf][8 + 2 * tig + 1];
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
            acc1_0 = fmaf(d1[0], gb1_0, acc1_0);
            acc1_1 = fmaf(d1[1], gb1_1, acc1_1);
            acc1_2 = fmaf(d1[2], gb1_0, acc1_2);
            acc1_3 = fmaf(d1[3], gb1_1, acc1_3);
        }

        if (st + 1 < n_blk64) {
            store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            if (act_aligned16) cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < r_cnt) {
        u.out[t0][lr0] = acc0_0 * s_down;
        u.out[t0][lr1] = acc0_2 * s_down;
    }
    if (t1 < r_cnt) {
        u.out[t1][lr0] = acc0_1 * s_down;
        u.out[t1][lr1] = acc0_3 * s_down;
    }
    if (on1) {
        if (8 + t0 < r_cnt) {
            u.out[8 + t0][lr0] = acc1_0 * s_down;
            u.out[8 + t0][lr1] = acc1_2 * s_down;
        }
        if (8 + t1 < r_cnt) {
            u.out[8 + t1][lr0] = acc1_1 * s_down;
            u.out[8 + t1][lr1] = acc1_3 * s_down;
        }
    }
    __syncthreads();

    const int total_elems = r_cnt * 128;
    for (int idx = tid; idx < total_elems; idx += 256) {
        const int r = idx >> 7;
        const int c = idx & 127;
        const int col = m0 + c;
        const int dst = s_dst[r];
        if (dst >= 0 && col < (int) L.n_embd) {
            out[(size_t) dst * (size_t) L.n_embd + col] = u.out[r][c];
        }
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles_p; (void) tile_desc;
    (void) hq_fp4; (void) hq_row_bytes; (void) L; (void) out;
#endif
}

struct DevCap {
    bool ok_int8 = false;
    bool ok_mxf4 = false;
};

const DevCap& dev_cap() {
    static std::mutex mu;
    static DevCap cached[32];
    static bool done[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        static const DevCap none{};
        return none;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        DevCap dc{};
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            const int mj = strata::cc_major_of(major);
            const int mn = strata::cc_minor_of(minor);
            if (mj == 12 && (mn == 0 || mn == 1)) {
                dc.ok_int8 = true;
                int o_gu = 0, o_dn = 0;
                cudaFuncAttributes attr_gu{}, attr_dn{};
                if (cudaFuncGetAttributes(&attr_gu, nvfp4_tc_gu_mxf4_kernel) == cudaSuccess &&
                    cudaFuncGetAttributes(&attr_dn, nvfp4_tc_down_mxf4_kernel) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu, nvfp4_tc_gu_mxf4_kernel, 256, 0) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_dn, nvfp4_tc_down_mxf4_kernel, 256, 0) == cudaSuccess &&
                    o_gu > 0 && o_dn > 0) {
                    dc.ok_mxf4 = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
        cached[dev] = dc;
        done[dev] = true;
    }
    return cached[dev];
}

struct EnvConfig {
    int raw_mode = 0;
    bool check_in_scale = false;
};

const EnvConfig& env_config() {
    static const EnvConfig cfg = [] {
        EnvConfig c{};
        const char* v = std::getenv("STRATA_NVFP4_DEC_SM120");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) {
            c.raw_mode = 0;
        } else if (std::strcmp(v, "1") == 0 || std::strcmp(v, "w4a8") == 0 || std::strcmp(v, "int8") == 0) {
            c.raw_mode = 1;
        } else if (std::strcmp(v, "w4a4") == 0) {
            c.raw_mode = 2;
            c.check_in_scale = true;
        } else if (std::strcmp(v, "2") == 0) {
            c.raw_mode = 2;
            c.check_in_scale = true;
        } else if (std::strcmp(v, "w4a4_force") == 0) {
            c.raw_mode = 2;
        } else if (std::strcmp(v, "w4a4_all") == 0) {
            c.raw_mode = 3;
            c.check_in_scale = true;
        } else if (std::strcmp(v, "3") == 0) {
            c.raw_mode = 3;
            c.check_in_scale = true;
        } else if (std::strcmp(v, "w4a4_all_force") == 0) {
            c.raw_mode = 3;
        } else {
            c.raw_mode = 0;
        }
        return c;
    }();
    return cfg;
}

std::atomic<int> g_override{-1};

bool launch_grouped_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                         const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                         const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                         const void* x_q8_1, void* scratch, void* hq_scratch, float* out, void* stream,
                         bool allow_hot_cold, bool* ran_hot_only) {
    if (ran_hot_only != nullptr) *ran_hot_only = false;
    const int mode = nvfp4_decode_sm120_mode();
    if (mode == 0) return false;
    if (L.gu_type != kTypeNVFP4 || L.d_type != kTypeNVFP4 || L.gu_nib || L.had_block != 0) return false;

    cudaStream_t s = (cudaStream_t) stream;
    const auto* X = reinterpret_cast<const Q81Block*>(x_q8_1);

    if (mode == 1) {
        if (L.n_embd <= 0 || L.n_ff <= 0 || (L.n_embd % 256) != 0 || (L.n_ff % 64) != 0 || (L.n_ff % 32) != 0) {
            return false;
        }
        if (cap_groups <= 0 || cap_entries <= 0) return true;
        void* hq_ptr = hq_scratch;
        if (hq_ptr == nullptr && scratch != nullptr) {
            const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
            const size_t fa = (f + 255u) & ~(size_t) 255u;
            hq_ptr = static_cast<uint8_t*>(scratch) + 3u * fa;
        }
        if (hq_ptr == nullptr) return false;

        auto* HQ = reinterpret_cast<Q81Block*>(hq_ptr);
        const dim3 g_gu((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        nvfp4_gu_tc_sm120_kernel<<<g_gu, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);

        const dim3 g_d((unsigned) ((L.n_embd + 63) / 64), (unsigned) cap_groups);
        nvfp4_down_tc_sm120_kernel<<<g_d, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
        return cudaGetLastError() == cudaSuccess;
    }

    // Modes 2 and 3: native mxf4nvf4.m16n8k64 W4A4
    if (L.n_embd < 64 || (L.n_embd % 64) != 0 || L.n_ff < 64 || (L.n_ff % 64) != 0) return false;
    if (cap_groups > kTcMaxGroups || cap_entries > kTcMaxEntries) return false;
    if (cap_groups <= 0 || cap_entries <= 0) return true;

    const bool hot_only = (mode == 2) && allow_hot_cold && (scratch != nullptr);
    if (mode == 2 && !hot_only) {
        // Hot/Cold mode must not silently escalate to full W4A4 (different numerics, no input_scale
        // guarantee). Refuse so the caller runs the lossless W4A8 path instead. Explicit even though
        // the entry already zeroed it, so future callers that forget to init stay safe.
        if (ran_hot_only != nullptr) *ran_hot_only = false;
        return false;
    }
    if (ran_hot_only != nullptr) *ran_hot_only = hot_only;

    const int min_cnt = hot_only ? kTcHotMinCnt : 1;
    // kTcMaxTilesDiv is a provable upper bound on the real tile count; the builder drops
    // tiles past it silently, so never tighten it without re-proving the invariant in the header.
    const int max_tiles = hot_only ? (int) (cap_entries / kTcMaxTilesDiv) : (int) cap_entries;
    if (hot_only && (max_tiles <= 0 || cap_entries < kTcHotMinCnt)) {
        return true;  // No group can reach the hot threshold (cnt <= kTcHotMaxCnt); caller handles the cold-only path.
    }

    const size_t h_row_bytes = (size_t) (L.n_ff / 64) * kTcActBlk;
    const size_t h_bytes = (size_t) cap_entries * h_row_bytes;

    int32_t* total_ntiles = nullptr;
    uint32_t* tile_desc = nullptr;
    uint8_t* hq_fp4 = nullptr;

    if (scratch != nullptr) {
        const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
        const size_t fa = (f + 255u) & ~(size_t) 255u;
        const size_t h_off = (16u + (size_t) max_tiles * sizeof(uint32_t) + 255u) & ~(size_t) 255u;
        if (h_off + h_bytes > 3u * fa) return false;
        uint8_t* base = static_cast<uint8_t*>(scratch);
        total_ntiles = reinterpret_cast<int32_t*>(base);
        tile_desc = reinterpret_cast<uint32_t*>(base + 16u);
        hq_fp4 = base + h_off;
    } else {
        if (hq_scratch == nullptr) return false;
        const size_t hq_cap = (size_t) cap_entries * (size_t) (L.n_ff / 32) * sizeof(Q81Block);
        const size_t meta_off = (h_bytes + 15u) & ~(size_t) 15u;
        const size_t need_meta = 16u + (size_t) max_tiles * sizeof(uint32_t);
        if (meta_off + need_meta > hq_cap) return false;
        hq_fp4 = static_cast<uint8_t*>(hq_scratch);
        total_ntiles = reinterpret_cast<int32_t*>(hq_fp4 + meta_off);
        tile_desc = reinterpret_cast<uint32_t*>(hq_fp4 + meta_off + 16u);
    }

    nvfp4_tc_build_tiles_kernel<<<1, 512, 0, s>>>(
        grp_start, n_groups, total_ntiles, tile_desc, (int) cap_groups, max_tiles, min_cnt);

    const dim3 g_gu((unsigned) (L.n_ff / 64), (unsigned) max_tiles);
    nvfp4_tc_gu_mxf4_kernel<<<g_gu, 256, 0, s>>>(
        grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq_fp4, h_row_bytes);

    const dim3 g_dn((unsigned) ((L.n_embd + 127) / 128), (unsigned) max_tiles);
    nvfp4_tc_down_mxf4_kernel<<<g_dn, 256, 0, s>>>(
        grp_ptr, ent_dst, total_ntiles, tile_desc, hq_fp4, h_row_bytes, L, out);

    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

void nvfp4_decode_sm120_set_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_release);
}

int nvfp4_decode_sm120_mode() noexcept {
    int mode = 0;
    const int ov = g_override.load(std::memory_order_acquire);
    if (ov >= 0) {
        mode = (ov <= 3) ? ov : 0;
    } else {
        const EnvConfig& cfg = env_config();
        mode = cfg.raw_mode;
        if (cfg.check_in_scale && mode >= 2 && !strata::prefill::fp4_tc::model_has_input_scale()) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata: STRATA_NVFP4_DEC_SM120=%s requested, but model lacks <stem>.input_scale; "
                             "degrading to lossless W4A8 decode.\n",
                             (mode == 3) ? "w4a4_all" : "w4a4");
            }
            return 0;
        }
    }
    if (mode == 0) return 0;
    const DevCap& cap = dev_cap();
    if (mode == 1) return cap.ok_int8 ? 1 : 0;
    return cap.ok_mxf4 ? mode : 0;
}

bool nvfp4_decode_sm120_available() noexcept {
    return nvfp4_decode_sm120_mode() != 0;
}

bool nvfp4_decode_sm120_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* hq_scratch, float* out, void* stream) {
    bool ran_hot_only = false;
    return launch_grouped_impl(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                               cap_groups, cap_entries, x_q8_1, nullptr, hq_scratch, out, stream,
                               false, &ran_hot_only);
}

bool nvfp4_decode_sm120_grouped_tc(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                   const void* x_q8_1, void* scratch, float* out, void* stream,
                                   bool allow_hot_cold, bool* ran_hot_only) {
    if (cap_groups > 0 && cap_entries > 0 && scratch == nullptr) {
        if (ran_hot_only != nullptr) *ran_hot_only = false;
        return false;
    }
    return launch_grouped_impl(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                               cap_groups, cap_entries, x_q8_1, scratch, nullptr, out, stream,
                               allow_hot_cold, ran_hot_only);
}

}  // namespace strata::kernels
