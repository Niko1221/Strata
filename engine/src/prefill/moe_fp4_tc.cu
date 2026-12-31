// src/prefill/moe_fp4_tc.cu - clean-room MIT Blackwell (sm_120a / sm_121a) mxf4nvf4 Tensor Core prompt experts.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived from NVIDIA's public PTX ISA 8.7+ specification for block-scaled FP4 matrix multiply-accumulate:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// and Strata's own persistent tile scheduler / interleaved gate-up epilogue layout (src/prefill/moe_fused_iq.cu).
//
// v3 High-Bandwidth Coalesced Pipeline (NT=256, TR=64 single-pass, WR=128):
//   - 100% coalesced 32B/row weight loads: 8 consecutive lanes load 8 contiguous uint32 words of each 36B NVFP4 block,
//     eliminating 32-way strided L2/DRAM over-fetch;
//   - Single-pass TR=64 (8 warps = 2 weight-row halves x 4 routed-row quarters) eliminates double weight reads at T=2048;
//   - True software-pipelined register prefetch overlaps global weight loads + cp.async activations with mxf4nvf4 MMA
//     using only a single __syncthreads() per K=64 step (~21.2 KB smem, 0 spills).
#include "strata/prefill/moe_fp4_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/emulate.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#endif
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/quant/types.hpp"

namespace strata::prefill::fp4_tc {
namespace {

using strata::prefill::fused::Batch;
using strata::prefill::fused::NativeGeom;
using strata::prefill::fused::kMoeEmbd;
using strata::prefill::fused::kMoeFF;
using strata::prefill::fused::kTileRows;

constexpr int T_NVFP4 = (int) strata::quant::Type::NVFP4;
constexpr int AB = 80;
constexpr int K_STEP = 64;
constexpr int BS_NVFP4 = 36;
constexpr int NT = 512;          // 16 warps: wf in 0..3 (64 weight rows each -> 256 rows), wn in 0..3 (16 routed rows each -> 64 rows/pass)
constexpr int TR = 64;           // fused::group tile rows (single pass: zero double weight reads!)
constexpr int WR = 256;          // GU: 128 gate + 128 up = 128 SwiGLU features (2 NVFP4 blocks/fb); Down: 256 cols -> 2x fewer tiles & activation reads!
constexpr int W_STRIDE = 48;     // 32B qs + 16B pad (conflict-free ldmatrix)
constexpr int A_STRIDE = 48;

constexpr int GU_ROWS_N = 2 * kMoeFF;
constexpr int GU_ROWS_K = kMoeEmbd;
constexpr int D_ROWS_N = kMoeEmbd;
constexpr int D_ROWS_K = kMoeFF;
constexpr size_t X_ROW_BYTES = (size_t) (GU_ROWS_K / K_STEP) * AB;
constexpr size_t H_ROW_BYTES = (size_t) (D_ROWS_K / K_STEP) * AB;

constexpr int AB_V5 = 48;          // 32B E2M1 + 4B UE4M3 + 4B g_blk, 16B-aligned (<= AB=80: zero alloc change!)
constexpr int TR_V5 = 128;         // Super-tile pairs 2 adjacent TR=64 tiles in tb.tiles -> 50% fewer weight reads
constexpr int W_STRIDE_V5 = 32;    // Bank-conflict-free 16B XOR swizzle: col16 ^ ((row >> 2) & 1)
constexpr int A_STRIDE_V5 = 32;
constexpr size_t X_ROW_BYTES_V5 = (size_t) (GU_ROWS_K / K_STEP) * AB_V5;
constexpr size_t H_ROW_BYTES_V5 = (size_t) (D_ROWS_K / K_STEP) * AB_V5;

static_assert(AB_V5 <= AB, "V5 activation slot must fit inside existing AB=80 allocations");
static_assert(TR == kTileRows, "tile rows match fused::group");
constexpr bool kShapeOk = (GU_ROWS_K % K_STEP == 0) && (D_ROWS_K % K_STEP == 0) &&
                          (GU_ROWS_N % WR == 0) && (D_ROWS_N % WR == 0);

constexpr size_t kV5bDownWqsBytes = (size_t) (D_ROWS_K / K_STEP) * WR * W_STRIDE_V5;
constexpr size_t kV5bDownWscBytes = (size_t) (D_ROWS_K / K_STEP) * WR * sizeof(uint32_t);
constexpr size_t kV5bDownActBytes =
    2u * TR_V5 * A_STRIDE_V5 + 2u * TR_V5 * sizeof(uint32_t) + 2u * TR_V5 * sizeof(float);
constexpr size_t kV5bDownEpBytes = 16u * 8u * 36u * sizeof(float);
constexpr size_t kV5bDownSmemBytes =
    kV5bDownWqsBytes + kV5bDownWscBytes +
    (kV5bDownActBytes > kV5bDownEpBytes ? kV5bDownActBytes : kV5bDownEpBytes);
constexpr bool kV5bDownCapable = kShapeOk && (kV5bDownSmemBytes <= 101376u);

struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }

Tables tables_of(const void* scratch, int n_expert) {
    int32_t* p = (int32_t*) const_cast<void*>(scratch);
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) const_cast<void*>(scratch) + tiles_at(n_expert))};
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
#define STRATA_FP4_TC_DEV 1
#endif

__device__ __forceinline__ uint32_t ld32_unaligned(const uint8_t* p) {
    if (((uintptr_t) p & 1u) == 0u) {
        const uint16_t lo = __ldg((const uint16_t*) p);
        const uint16_t hi = __ldg((const uint16_t*) (p + 2));
        return (uint32_t) lo | ((uint32_t) hi << 16);
    }
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
           ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
}

__device__ __forceinline__ uint32_t ld32_fast(const uint8_t* p, bool aligned4) {
    return aligned4 ? __ldg((const uint32_t*) p) : ld32_unaligned(p);
}

#if defined(STRATA_FP4_TC_DEV)
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src_glob));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p)); }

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

__global__ void quant_act_fp4_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
#if defined(STRATA_FP4_TC_DEV)
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int j = lane & 7;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float* xb = x + w * K_STEP;
        const float r0 = xb[16 * sub + j];
        const float r1 = xb[16 * sub + 8 + j];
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

        uint8_t* out = xa + w * AB;
        out[lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
        if (j == 0) out[32 + sub] = d_code;
        if (lane == 0) *(float*) (out + 36) = g_blk;
    }
#else
    (void) x; (void) nblk; (void) xa;
#endif
}

// Optional per-row outer scale (STRATA_PF_FP4_ROW_SCALE=1): 1 warp/row over all cols so g_row is constant across the K-loop.
// Stores g_row in block 0's outer-scale slot (offset 36) to stay 100% compatible with AB=80 buffer layout.
__global__ void quant_act_fp4_row_kernel(const float* __restrict__ x, int64_t rows, int cols, uint8_t* __restrict__ xa) {
#if defined(STRATA_FP4_TC_DEV)
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int j = lane & 7;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    const int nb = cols / K_STEP;
    const size_t row_bytes = (size_t) nb * AB;

    for (int64_t r = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); r < rows; r += stride) {
        const float* xr = x + r * (int64_t) cols;
        float am_row = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float* xb = xr + b * K_STEP;
            const float r0 = xb[16 * sub + j];
            const float r1 = xb[16 * sub + 8 + j];
            const float v0 = isfinite(r0) ? fabsf(r0) : 0.0f;
            const float v1 = isfinite(r1) ? fabsf(r1) : 0.0f;
            am_row = fmaxf(am_row, fmaxf(v0, v1));
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) am_row = fmaxf(am_row, __shfl_xor_sync(0xffffffffu, am_row, o));

        const float g_row = (am_row > 0.0f && isfinite(am_row)) ? (am_row * (1.0f / (6.0f * 448.0f))) : 0.0f;
        uint8_t* out_row = xa + (size_t) r * row_bytes;
        for (int b = 0; b < nb; ++b) {
            const float* xb = xr + b * K_STEP;
            const float r0 = xb[16 * sub + j];
            const float r1 = xb[16 * sub + 8 + j];
            const float v0 = isfinite(r0) ? r0 : 0.0f;
            const float v1 = isfinite(r1) ? r1 : 0.0f;

            float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));

            float s_sub = 0.0f;
            const float ratio = (g_row > 0.0f && isfinite(g_row)) ? (am_sub / (g_row * 6.0f)) : 0.0f;
            const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
            const float denom = g_row * s_sub;
            const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            const float q0 = v0 * inv;
            const float q1 = v1 * inv;

            uint8_t* out = out_row + (size_t) b * AB;
            out[lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
            if (j == 0) out[32 + sub] = d_code;
            if (lane == 0) *(float*) (out + 36) = (b == 0) ? g_row : 1.0f;
        }
    }
#else
    (void) x; (void) rows; (void) cols; (void) xa;
#endif
}

// Persistent Blackwell mxf4nvf4 MoE kernel (v4):
//   - 512 threads (16 warps): wf = warp >> 2 (0..3: 64 weight rows each = 256 rows), wn = warp & 3 (0..3: 16 routed rows each = 64 rows).
//   - Halves CTA tile count (5 GU tiles, 10 Down tiles) and halves global activation traffic vs WR=128 (~35 KB static smem, 0 spills).
//   - DM16: coalesced SMEM-staged FP16 (or FP32) down-projection epilogue reusing s_wqs (0 extra SMEM).
//   - ROW_SCALE: GU-only per-row outer scale g_row hoisted out of the K-loop (0 scalar fmaf per warp per K-step).
template <bool GU, bool DM16 = false, bool ROW_SCALE = false>
__global__ void __launch_bounds__(NT, 1) fp4_tc_kernel(Batch b, NativeGeom geo, Tables tb, const uint8_t* __restrict__ act,
                                                       const int32_t* __restrict__ src, uint8_t* __restrict__ out,
                                                       float* __restrict__ dm) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kShapeOk) return;
    constexpr int ROWS_N = GU ? GU_ROWS_N : D_ROWS_N;
    constexpr int ROWS_K = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = ROWS_K / K_STEP;
    constexpr int NFB = ROWS_N / WR;
    constexpr size_t ACT_ROW_BYTES = GU ? X_ROW_BYTES : H_ROW_BYTES;

    __shared__ alignas(16) uint8_t s_wqs[2][WR * W_STRIDE]; // 2 * 12,288 = 24,576 B
    __shared__ alignas(16) uint8_t s_aqs[2][TR * A_STRIDE]; // 2 *  3,072 =  6,144 B
    __shared__ uint32_t s_wsc[2][WR];                       // 2 *  1,024 =  2,048 B
    __shared__ uint32_t s_asc[2][TR];                       // 2 *    256 =    512 B
    __shared__ float s_agb[2][TR];                          // 2 *    256 =    512 B
    __shared__ int32_t s_row[TR];                           //                 256 B
    __shared__ float s_am32[4][TR];                         //               1,024 B (total 35,072 B)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;          // 0..3: 64 weight rows per wf (256 weight rows/CTA)
    const int wn = warp & 3;           // 0..3: 16 routed rows per wn
    const int nb0 = 16 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;           // 0..63: row offset within 64-row quarter
    const int lc = tid & 7;            // 0..7: 8 consecutive lanes load 32 contiguous bytes of qs!

    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * W_STRIDE + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * A_STRIDE + 16 * (lm & 1);

    const int t0 = tb.ts[b.e0];
    const int nwork = (tb.ts[b.e1] - t0) * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* blob = b.blob[e - b.e0];
        const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((geo.gu_row & 3u) == 0u) &&
                              ((geo.d_row & 3u) == 0u) && ((geo.up_off & 3u) == 0u) && ((geo.down_off & 3u) == 0u);
        const int rbase = fb * WR;

        const uint8_t* tail = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
        float s_gate = 1.0f, s_up = 1.0f, s_down = 1.0f;
        if constexpr (GU) {
            s_gate = __uint_as_float(ld32_fast(tail, aligned4));
            s_up = __uint_as_float(ld32_fast(tail + 4, aligned4));
        } else {
            s_down = __uint_as_float(ld32_fast(tail + 8, aligned4));
        }

        // Precompute the 4 row pointers owned by lane-group `rl` (rows rl, rl+64, rl+128, rl+192).
        auto row_ptr = [&](int row) -> const uint8_t* {
            if constexpr (GU) {
                return blob + ((row & 8) ? geo.up_off : 0) +
                       (size_t) (fb * (WR / 2) + 8 * (row >> 4) + (row & 7)) * geo.gu_row;
            } else {
                return blob + geo.down_off + (size_t) (rbase + row) * geo.d_row;
            }
        };
        const uint8_t* const wr0 = row_ptr(rl);
        const uint8_t* const wr1 = row_ptr(rl + 64);
        const uint8_t* const wr2 = row_ptr(rl + 128);
        const uint8_t* const wr3 = row_ptr(rl + 192);
        if (lc == 0) {
            pf_l2(wr0); pf_l2(wr1); pf_l2(wr2); pf_l2(wr3);
            if (NS > 3) {
                pf_l2(wr0 + 3 * BS_NVFP4); pf_l2(wr1 + 3 * BS_NVFP4);
                pf_l2(wr2 + 3 * BS_NVFP4); pf_l2(wr3 + 3 * BS_NVFP4);
            }
        }

        __syncthreads();
        if (tid < TR) {
            const int sr = tid < nrows ? (GU ? src[row0 + tid] : (row0 + tid)) : -1;
            s_row[tid] = sr;
            if constexpr (GU && ROW_SCALE) {
                s_agb[0][tid] = (sr >= 0) ? *(const float*) (act + (size_t) sr * ACT_ROW_BYTES + 36) : 0.0f;
            }
            if (tid >= nrows) {
                s_asc[0][tid] = 0u; s_asc[1][tid] = 0u;
                s_agb[0][tid] = 0.0f; s_agb[1][tid] = 0.0f;
                uint4* z0 = (uint4*) (s_aqs[0] + tid * A_STRIDE);
                uint4* z1 = (uint4*) (s_aqs[1] + tid * A_STRIDE);
                z0[0] = make_uint4(0u, 0u, 0u, 0u); z0[1] = make_uint4(0u, 0u, 0u, 0u);
                z1[0] = make_uint4(0u, 0u, 0u, 0u); z1[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        auto issue_act = [&](int st, int buf) {
            if (tid < 2 * TR) {
                const int r = tid >> 1;
                const int h = tid & 1;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    cp16_async(s_aqs[buf] + r * A_STRIDE + 16 * h, ap + 16 * h);
                }
            } else if (tid < 3 * TR) {
                const int r = tid - 2 * TR;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB;
                    if constexpr (GU && ROW_SCALE) {
                        s_asc[buf][r] = *(const uint32_t*) (ap + 32);
                    } else {
                        const uint2 meta = *(const uint2*) (ap + 32);
                        s_asc[buf][r] = meta.x;
                        s_agb[buf][r] = __uint_as_float(meta.y);
                    }
                }
            }
            cp_commit();
        };

        auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
            const size_t sb = (size_t) st * BS_NVFP4;
            const size_t qo = sb + 4 + (size_t) lc * 4;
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
            *(uint32_t*) (s_wqs[buf] + (rl + 0) * W_STRIDE + lc * 4) = q0;
            *(uint32_t*) (s_wqs[buf] + (rl + 64) * W_STRIDE + lc * 4) = q1;
            *(uint32_t*) (s_wqs[buf] + (rl + 128) * W_STRIDE + lc * 4) = q2;
            *(uint32_t*) (s_wqs[buf] + (rl + 192) * W_STRIDE + lc * 4) = q3;
            if (lc < 4) s_wsc[buf][lc * 64 + rl] = wsc;
        };

        // Stage 0 prologue.
        uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
        issue_act(0, 0);
        load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
        store_w_smem(0, wq0, wq1, wq2, wq3, wsc);

        float acc[4][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        for (int st = 0; st < NS; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            // Issue stage st+1 async activation DMA + non-blocking global weight loads into registers BEFORE MMA!
            if (st + 1 < NS) {
                issue_act(st + 1, nxt);
                load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
                if (lc == 0 && ((st & 3) == 0) && st + 4 < NS) {
                    const size_t pf = (size_t) (st + 4) * BS_NVFP4;
                    pf_l2(wr0 + pf); pf_l2(wr1 + pf); pf_l2(wr2 + pf); pf_l2(wr3 + pf);
                }
            }

            if (on0) {
                uint32_t bq[4];
                ldsm4(bq, s_aqs[buf] + b_off);
                const uint32_t sfb0 = s_asc[buf][nb0 + g];
                const uint32_t sfb1 = on1 ? s_asc[buf][nb0 + 8 + g] : 0u;
                float gb00 = 0.0f, gb01 = 0.0f, gb10 = 0.0f, gb11 = 0.0f;
                if constexpr (!(GU && ROW_SCALE)) {
                    gb00 = s_agb[buf][nb0 + 2 * tig + 0];
                    gb01 = s_agb[buf][nb0 + 2 * tig + 1];
                    gb10 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 0] : 0.0f;
                    gb11 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 1] : 0.0f;
                }

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, s_wqs[buf] + a_off + 16 * i * W_STRIDE);
                    const uint32_t sfa = s_wsc[buf][64 * wf + 16 * i + tidx_a];

                    if constexpr (GU && ROW_SCALE) {
                        mma_nvfp4_m16n8k64(acc[i][0], a, bq[0], bq[1], sfa, sfb0);
                        if (on1) {
                            mma_nvfp4_m16n8k64(acc[i][1], a, bq[2], bq[3], sfa, sfb1);
                        }
                    } else {
                        float d0[4] = {};
                        mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
                        acc[i][0][0] = fmaf(d0[0], gb00, acc[i][0][0]);
                        acc[i][0][1] = fmaf(d0[1], gb01, acc[i][0][1]);
                        acc[i][0][2] = fmaf(d0[2], gb00, acc[i][0][2]);
                        acc[i][0][3] = fmaf(d0[3], gb01, acc[i][0][3]);

                        if (on1) {
                            float d1[4] = {};
                            mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
                            acc[i][1][0] = fmaf(d1[0], gb10, acc[i][1][0]);
                            acc[i][1][1] = fmaf(d1[1], gb11, acc[i][1][1]);
                            acc[i][1][2] = fmaf(d1[2], gb10, acc[i][1][2]);
                            acc[i][1][3] = fmaf(d1[3], gb11, acc[i][1][3]);
                        }
                    }
                }
            }

            // Store prefetched stage st+1 weights into `nxt` smem AFTER MMA finishes reading `buf`!
            if (st + 1 < NS) {
                store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            }
        }

        if constexpr (GU) {
            float h_val[2][2][4] = {};
            float am_sub0[2][2] = {}, am_sub1[2][2] = {};
            if (on0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r_g = nb0 + 8 * n + 2 * tig + c;
                        const float sg_r = ROW_SCALE ? (s_gate * ((r_g < TR) ? s_agb[0][r_g] : 0.0f)) : s_gate;
                        const float su_r = ROW_SCALE ? (s_up * ((r_g < TR) ? s_agb[0][r_g] : 0.0f)) : s_up;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gt = acc[i][n][c] * sg_r;
                            const float up = acc[i][n][2 + c] * su_r;
                            const float hv = (gt / (1.0f + __expf(-gt))) * up;
                            h_val[n][c][i] = isfinite(hv) ? hv : 0.0f;
                        }
                        float a0 = fmaxf(fabsf(h_val[n][c][0]), fabsf(h_val[n][c][1]));
                        float a1 = fmaxf(fabsf(h_val[n][c][2]), fabsf(h_val[n][c][3]));
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                        }
                        am_sub0[n][c] = a0;
                        am_sub1[n][c] = a1;
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (g == 0 && r < TR) s_am32[wf][r] = fmaxf(a0, a1);
                    }
                }
            }
            __syncthreads();
            if (on0) {
                const int wf_pair = wf >> 1;
                const int wf_half = wf & 1;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float am_64 = fmaxf(s_am32[2 * wf_pair + 0][r], s_am32[2 * wf_pair + 1][r]);
                            const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
                            float s0 = 0.0f, s1 = 0.0f;
                            const float r0 = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub0[n][c] / (g_blk * 6.0f)) : 0.0f;
                            const float r1 = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub1[n][c] / (g_blk * 6.0f)) : 0.0f;
                            const uint8_t d0 = encode_ue4m3(isfinite(r0) ? r0 : 0.0f, s0);
                            const uint8_t d1 = encode_ue4m3(isfinite(r1) ? r1 : 0.0f, s1);
                            const float den0 = g_blk * s0;
                            const float den1 = g_blk * s1;
                            const float inv0 = (den0 > 0.0f && isfinite(den0)) ? (1.0f / den0) : 0.0f;
                            const float inv1 = (den1 > 0.0f && isfinite(den1)) ? (1.0f / den1) : 0.0f;
                            const float q00 = h_val[n][c][0] * inv0;
                            const float q01 = h_val[n][c][1] * inv0;
                            const float q10 = h_val[n][c][2] * inv1;
                            const float q11 = h_val[n][c][3] * inv1;

                            uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) (2 * fb + wf_pair) * AB;
                            dst_slot[16 * wf_half + 0 + g] = pack_e2m1x2(isfinite(q00) ? q00 : 0.0f, isfinite(q01) ? q01 : 0.0f);
                            dst_slot[16 * wf_half + 8 + g] = pack_e2m1x2(isfinite(q10) ? q10 : 0.0f, isfinite(q11) ? q11 : 0.0f);
                            if (g == 0) {
                                dst_slot[32 + 2 * wf_half + 0] = d0;
                                dst_slot[32 + 2 * wf_half + 1] = d1;
                                if (wf_half == 0) *(float*) (dst_slot + 36) = g_blk;
                            }
                        }
                    }
                }
            }
        } else {
            // Coalesced SMEM-staged down epilogue reusing s_wqs (24,576 B >= 16 warps * 8 * 36 * 4 B = 18,432 B).
            __syncthreads();
            if (on0) {
                float* ep_all = reinterpret_cast<float*>(s_wqs);
                float* ep32 = ep_all + warp * (8 * 36);
                const int c_lane = lane & 7;
                const int r_off = lane >> 3;
                const int col_base = rbase + 64 * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
#pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                ep32[(2 * tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + g] =
                                    acc[2 * p + ii][n][q] * s_down;
                            }
                        }
                        __syncwarp();
                        const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int lr = r_off + 4 * rh;
                            const int r = nb0 + 8 * n + lr;
                            if (r < nrows) {
                                const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                                if constexpr (DM16) {
                                    const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                                    const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                                    uint2 pk;
                                    pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                                    pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dm) +
                                                              (size_t) (row0 + r) * kMoeEmbd + col) = pk;
                                } else {
                                    *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

__global__ void quant_act_fp4_v5_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
#if defined(STRATA_FP4_TC_DEV)
    // 16 threads per 64-element block (2 blocks per warp): LDG.128 + warp shfl + aligned STG.32.
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t = tid & 15;
    const int sub = t >> 2;
    const int q4 = t & 3;
    const int blk_in_warp = lane >> 4;
    const int64_t blks_per_cta = (int64_t) (blockDim.x >> 4);
    const int64_t stride = (int64_t) gridDim.x * blks_per_cta;
    const bool aligned16_x = (((uintptr_t) x & 15u) == 0u);
    const bool aligned4_xa = (((uintptr_t) xa & 3u) == 0u);

    for (int64_t w_warp = (int64_t) blockIdx.x * blks_per_cta + (int64_t) (warp << 1);
         w_warp < nblk; w_warp += stride) {
        const int64_t w = w_warp + blk_in_warp;
        const bool active = w < nblk;
        float4 ld = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float* xb = x + w * K_STEP + 16 * sub + 4 * q4;
            if (aligned16_x) {
                ld = *reinterpret_cast<const float4*>(xb);
            } else {
                ld = make_float4(xb[0], xb[1], xb[2], xb[3]);
            }
        }
        const float f0 = isfinite(ld.x) ? ld.x : 0.0f;
        const float f1 = isfinite(ld.y) ? ld.y : 0.0f;
        const float f2 = isfinite(ld.z) ? ld.z : 0.0f;
        const float f3 = isfinite(ld.w) ? ld.w : 0.0f;

        float am_sub = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 1));
        am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 2));

        float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 4));
        am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 8));

        const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
        float s_sub = 0.0f;
        const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
        const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
        const float denom = g_blk * s_sub;
        const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;

        const float q0 = f0 * inv;
        const float q1 = f1 * inv;
        const float q2 = f2 * inv;
        const float q3 = f3 * inv;
        const float sq0 = isfinite(q0) ? q0 : 0.0f;
        const float sq1 = isfinite(q1) ? q1 : 0.0f;
        const float sq2 = isfinite(q2) ? q2 : 0.0f;
        const float sq3 = isfinite(q3) ? q3 : 0.0f;

        const float h0 = __shfl_xor_sync(0xffffffffu, sq0, 2);
        const float h1 = __shfl_xor_sync(0xffffffffu, sq1, 2);
        const float h2 = __shfl_xor_sync(0xffffffffu, sq2, 2);
        const float h3 = __shfl_xor_sync(0xffffffffu, sq3, 2);

        const uint32_t d_xor4 = __shfl_xor_sync(0xffffffffu, (uint32_t) d_code, 4);
        const uint32_t d01 = (uint32_t) d_code | (d_xor4 << 8);
        const uint32_t d23 = __shfl_xor_sync(0xffffffffu, d01, 8);
        const uint32_t d_word = d01 | (d23 << 16);

        if (active) {
            uint8_t* out = xa + w * AB_V5;
            if ((t & 2) == 0) {
                const uint32_t word = (uint32_t) pack_e2m1x2(sq0, h0) |
                                      ((uint32_t) pack_e2m1x2(sq1, h1) << 8) |
                                      ((uint32_t) pack_e2m1x2(sq2, h2) << 16) |
                                      ((uint32_t) pack_e2m1x2(sq3, h3) << 24);
                if (aligned4_xa) {
                    *reinterpret_cast<uint32_t*>(out + 8 * sub + 4 * q4) = word;
                } else {
                    out[8 * sub + 4 * q4 + 0] = (uint8_t) (word & 0xffu);
                    out[8 * sub + 4 * q4 + 1] = (uint8_t) ((word >> 8) & 0xffu);
                    out[8 * sub + 4 * q4 + 2] = (uint8_t) ((word >> 16) & 0xffu);
                    out[8 * sub + 4 * q4 + 3] = (uint8_t) ((word >> 24) & 0xffu);
                }
            } else if (t == 2) {
                if (aligned4_xa) {
                    *reinterpret_cast<uint32_t*>(out + 32) = d_word;
                } else {
                    out[32] = (uint8_t) (d_word & 0xffu);
                    out[33] = (uint8_t) ((d_word >> 8) & 0xffu);
                    out[34] = (uint8_t) ((d_word >> 16) & 0xffu);
                    out[35] = (uint8_t) ((d_word >> 24) & 0xffu);
                }
            } else if (t == 3) {
                if (aligned4_xa) {
                    *reinterpret_cast<float*>(out + 36) = g_blk;
                } else {
                    const uint32_t gb_bits = __float_as_uint(g_blk);
                    out[36] = (uint8_t) (gb_bits & 0xffu);
                    out[37] = (uint8_t) ((gb_bits >> 8) & 0xffu);
                    out[38] = (uint8_t) ((gb_bits >> 16) & 0xffu);
                    out[39] = (uint8_t) ((gb_bits >> 24) & 0xffu);
                }
            }
        }
    }
#else
    (void) x; (void) nblk; (void) xa;
#endif
}

// Persistent Blackwell mxf4nvf4 MoE kernel (v5, opt-in STRATA_PF_FP4_V5=1):
//   - TR_V5=128 super-tiles pair 2 adjacent TR=64 tiles in tb.tiles -> 50% fewer weight reads;
//   - AB_V5=48 compact activation stride (40% less activation HBM traffic, fits inside AB=80 buffers);
//   - Bank-conflict-free 16B XOR swizzle col16 ^ ((row >> 2) & 1) -> 0 SMEM padding (31,232 B < 35,072 B).
//   - COMPACT=true (V5b GU): reads pre-compacted TR_V5 super-tiles from tb.tiles[t0..] + tb.fill[b.e0].
template <bool GU, bool DM16 = false, bool COMPACT = false>
__global__ void __launch_bounds__(NT, 1) fp4_tc_v5_kernel(Batch b, NativeGeom geo, Tables tb,
                                                          const uint8_t* __restrict__ act,
                                                          const int32_t* __restrict__ src,
                                                          uint8_t* __restrict__ out,
                                                          float* __restrict__ dm) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kShapeOk) return;
    constexpr int ROWS_N = GU ? GU_ROWS_N : D_ROWS_N;
    constexpr int ROWS_K = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = ROWS_K / K_STEP;
    constexpr int NFB = ROWS_N / WR;
    constexpr size_t ACT_ROW_BYTES = GU ? X_ROW_BYTES_V5 : H_ROW_BYTES_V5;

    __shared__ union {
        struct {
            alignas(16) uint8_t s_wqs[2][WR * W_STRIDE_V5];       // 16,384 B
            alignas(16) uint8_t s_aqs[2][TR_V5 * A_STRIDE_V5];    //  8,192 B
        } stg;                                                    // 24,576 B contiguous
        struct {
            alignas(16) float s_sub0[4 * TR_V5];                  //  2,048 B
            float s_sub1[4 * TR_V5];                              //  2,048 B
            alignas(16) uint8_t s_h_out[TR_V5][2 * AB_V5];        // 12,288 B
        } gu_ep;                                                  // 16,384 B <= 24,576 B
        alignas(16) float ep_all[16 * 8 * 36];                    // 18,432 B <= 24,576 B
    } u_sm;
    __shared__ uint32_t s_wsc[2][WR];                             //  2,048 B
    __shared__ uint32_t s_asc[2][TR_V5];                          //  1,024 B
    __shared__ alignas(8) float s_agb[2][TR_V5];                  //  1,024 B
    __shared__ int32_t s_row[TR_V5];                              //    512 B
    __shared__ float s_am32[4][TR_V5];                            //  2,048 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;          // 0..3: 64 weight rows per wf (256 weight rows/CTA)
    const int wn = warp & 3;           // 0..3: 32 routed rows per wn (128 routed rows/CTA)
    const int nb0 = 32 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;           // 0..63
    const int lc = tid & 7;            // 0..7
    const int lc_swz = lc ^ (((rl >> 2) & 1) << 2);

    const int a_row0 = 64 * wf + 8 * (lm & 1) + l8;
    const int a_off = a_row0 * W_STRIDE_V5 + (((lm >> 1) ^ ((a_row0 >> 2) & 1)) << 4);
    const int b_row0 = nb0 + 8 * (lm >> 1) + l8;
    const int b_off = b_row0 * A_STRIDE_V5 + (((lm & 1) ^ ((b_row0 >> 2) & 1)) << 4);

    const int t0 = tb.ts[b.e0];
    const int nwork = (COMPACT ? tb.fill[b.e0] : (tb.ts[b.e1] - t0)) * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        if constexpr (!COMPACT) {
            if (((row0 - tb.off[e]) & 64) != 0) continue;
        }
        const int nrows = min(TR_V5, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* blob = b.blob[e - b.e0];
        const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((geo.gu_row & 3u) == 0u) &&
                              ((geo.d_row & 3u) == 0u) && ((geo.up_off & 3u) == 0u) && ((geo.down_off & 3u) == 0u);
        const int rbase = fb * WR;

        const uint8_t* tail = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
        float s_gate = 1.0f, s_up = 1.0f, s_down = 1.0f;
        if constexpr (GU) {
            s_gate = __uint_as_float(ld32_fast(tail, aligned4));
            s_up = __uint_as_float(ld32_fast(tail + 4, aligned4));
        } else {
            s_down = __uint_as_float(ld32_fast(tail + 8, aligned4));
        }

        const uint8_t* const wr0 = GU
            ? (blob + ((rl & 8) ? geo.up_off : 0) +
               (size_t) (fb * (WR / 2) + 8 * (rl >> 4) + (rl & 7)) * geo.gu_row)
            : (blob + geo.down_off + (size_t) (rbase + rl) * geo.d_row);
        const uint32_t w_stride32 = (uint32_t) (GU ? (32u * geo.gu_row) : (64u * geo.d_row));
        if (lc == 0) {
            pf_l2(wr0);
            pf_l2(wr0 + w_stride32);
            pf_l2(wr0 + (size_t) 2 * w_stride32);
            pf_l2(wr0 + (size_t) 3 * w_stride32);
            if (NS > 3) {
                pf_l2(wr0 + 3 * BS_NVFP4);
                pf_l2(wr0 + w_stride32 + 3 * BS_NVFP4);
                pf_l2(wr0 + (size_t) 2 * w_stride32 + 3 * BS_NVFP4);
                pf_l2(wr0 + (size_t) 3 * w_stride32 + 3 * BS_NVFP4);
            }
        }

        __syncthreads();
        if (tid < TR_V5) {
            const int sr = tid < nrows ? (GU ? src[row0 + tid] : (row0 + tid)) : -1;
            s_row[tid] = sr;
            if (tid >= nrows) {
                s_asc[0][tid] = 0u; s_asc[1][tid] = 0u;
                s_agb[0][tid] = 0.0f; s_agb[1][tid] = 0.0f;
                uint4* z0 = (uint4*) (u_sm.stg.s_aqs[0] + tid * A_STRIDE_V5);
                uint4* z1 = (uint4*) (u_sm.stg.s_aqs[1] + tid * A_STRIDE_V5);
                z0[0] = make_uint4(0u, 0u, 0u, 0u); z0[1] = make_uint4(0u, 0u, 0u, 0u);
                z1[0] = make_uint4(0u, 0u, 0u, 0u); z1[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        auto issue_act = [&](int st, int buf) {
            if (tid < 2 * TR_V5) {
                const int r = tid >> 1;
                const int h = tid & 1;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB_V5;
                    cp16_async(u_sm.stg.s_aqs[buf] + r * A_STRIDE_V5 + ((h ^ ((r >> 2) & 1)) << 4), ap + 16 * h);
                }
            } else if (tid < 3 * TR_V5) {
                const int r = tid - 2 * TR_V5;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) s_row[r] * ACT_ROW_BYTES + (size_t) st * AB_V5;
                    const uint2 meta = *(const uint2*) (ap + 32);
                    s_asc[buf][r] = meta.x;
                    s_agb[buf][r] = __uint_as_float(meta.y);
                }
            }
            cp_commit();
        };

        auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
            const size_t sb = (size_t) st * BS_NVFP4;
            const size_t qo = sb + 4 + (size_t) lc * 4;
            const uint8_t* const p0 = wr0;
            const uint8_t* const p1 = wr0 + w_stride32;
            const uint8_t* const p2 = wr0 + (size_t) 2 * w_stride32;
            const uint8_t* const p3 = wr0 + (size_t) 3 * w_stride32;
            q0 = ld32_fast(p0 + qo, aligned4);
            q1 = ld32_fast(p1 + qo, aligned4);
            q2 = ld32_fast(p2 + qo, aligned4);
            q3 = ld32_fast(p3 + qo, aligned4);
            if (lc == 0) wsc = ld32_fast(p0 + sb, aligned4);
            else if (lc == 1) wsc = ld32_fast(p1 + sb, aligned4);
            else if (lc == 2) wsc = ld32_fast(p2 + sb, aligned4);
            else if (lc == 3) wsc = ld32_fast(p3 + sb, aligned4);
            else wsc = 0u;
        };

        auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
            *(uint32_t*) (u_sm.stg.s_wqs[buf] + (rl + 0) * W_STRIDE_V5 + lc_swz * 4) = q0;
            *(uint32_t*) (u_sm.stg.s_wqs[buf] + (rl + 64) * W_STRIDE_V5 + lc_swz * 4) = q1;
            *(uint32_t*) (u_sm.stg.s_wqs[buf] + (rl + 128) * W_STRIDE_V5 + lc_swz * 4) = q2;
            *(uint32_t*) (u_sm.stg.s_wqs[buf] + (rl + 192) * W_STRIDE_V5 + lc_swz * 4) = q3;
            if (lc < 4) s_wsc[buf][lc * 64 + rl] = wsc;
        };

        uint32_t wq0 = 0u, wq1 = 0u, wq2 = 0u, wq3 = 0u, wsc = 0u;
        issue_act(0, 0);
        load_w_regs(0, wq0, wq1, wq2, wq3, wsc);
        store_w_smem(0, wq0, wq1, wq2, wq3, wsc);

        float acc[4][4][4] = {};
        const int rem_rows = nrows - nb0;

        for (int st = 0; st < NS; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            if (st + 1 < NS) {
                issue_act(st + 1, nxt);
                load_w_regs(st + 1, wq0, wq1, wq2, wq3, wsc);
                if (lc == 0 && ((st & 3) == 0) && st + 4 < NS) {
                    const size_t pf = (size_t) (st + 4) * BS_NVFP4;
                    pf_l2(wr0 + pf);
                    pf_l2(wr0 + w_stride32 + pf);
                    pf_l2(wr0 + (size_t) 2 * w_stride32 + pf);
                    pf_l2(wr0 + (size_t) 3 * w_stride32 + pf);
                }
            }

            if (rem_rows > 0) {
                const uint32_t sfb0 = s_asc[buf][nb0 + g];
                const uint32_t sfb1 = (rem_rows > 8) ? s_asc[buf][nb0 + 8 + g] : 0u;
                const uint32_t sfb2 = (rem_rows > 16) ? s_asc[buf][nb0 + 16 + g] : 0u;
                const uint32_t sfb3 = (rem_rows > 24) ? s_asc[buf][nb0 + 24 + g] : 0u;
                const float2 gb0 = *reinterpret_cast<const float2*>(&s_agb[buf][nb0 + 2 * tig]);
                const float2 gb1 = *reinterpret_cast<const float2*>(&s_agb[buf][nb0 + 8 + 2 * tig]);
                const float2 gb2 = *reinterpret_cast<const float2*>(&s_agb[buf][nb0 + 16 + 2 * tig]);
                const float2 gb3 = *reinterpret_cast<const float2*>(&s_agb[buf][nb0 + 24 + 2 * tig]);
                uint32_t bq01[4];
                ldsm4(bq01, u_sm.stg.s_aqs[buf] + b_off);
                uint32_t bq23[4] = {};
                if (rem_rows > 16) {
                    ldsm4(bq23, u_sm.stg.s_aqs[buf] + b_off + 16 * A_STRIDE_V5);
                }

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, u_sm.stg.s_wqs[buf] + a_off + 16 * i * W_STRIDE_V5);
                    const uint32_t sfa = s_wsc[buf][64 * wf + 16 * i + tidx_a];

                    {
                        float d[4] = {};
                        mma_nvfp4_m16n8k64(d, a, bq01[0], bq01[1], sfa, sfb0);
                        acc[i][0][0] = fmaf(d[0], gb0.x, acc[i][0][0]);
                        acc[i][0][1] = fmaf(d[1], gb0.y, acc[i][0][1]);
                        acc[i][0][2] = fmaf(d[2], gb0.x, acc[i][0][2]);
                        acc[i][0][3] = fmaf(d[3], gb0.y, acc[i][0][3]);
                    }
                    if (rem_rows > 8) {
                        float d[4] = {};
                        mma_nvfp4_m16n8k64(d, a, bq01[2], bq01[3], sfa, sfb1);
                        acc[i][1][0] = fmaf(d[0], gb1.x, acc[i][1][0]);
                        acc[i][1][1] = fmaf(d[1], gb1.y, acc[i][1][1]);
                        acc[i][1][2] = fmaf(d[2], gb1.x, acc[i][1][2]);
                        acc[i][1][3] = fmaf(d[3], gb1.y, acc[i][1][3]);
                    }
                    if (rem_rows > 16) {
                        {
                            float d[4] = {};
                            mma_nvfp4_m16n8k64(d, a, bq23[0], bq23[1], sfa, sfb2);
                            acc[i][2][0] = fmaf(d[0], gb2.x, acc[i][2][0]);
                            acc[i][2][1] = fmaf(d[1], gb2.y, acc[i][2][1]);
                            acc[i][2][2] = fmaf(d[2], gb2.x, acc[i][2][2]);
                            acc[i][2][3] = fmaf(d[3], gb2.y, acc[i][2][3]);
                        }
                        if (rem_rows > 24) {
                            float d[4] = {};
                            mma_nvfp4_m16n8k64(d, a, bq23[2], bq23[3], sfa, sfb3);
                            acc[i][3][0] = fmaf(d[0], gb3.x, acc[i][3][0]);
                            acc[i][3][1] = fmaf(d[1], gb3.y, acc[i][3][1]);
                            acc[i][3][2] = fmaf(d[2], gb3.x, acc[i][3][2]);
                            acc[i][3][3] = fmaf(d[3], gb3.y, acc[i][3][3]);
                        }
                    }
                }
            }

            if (st + 1 < NS) {
                store_w_smem(nxt, wq0, wq1, wq2, wq3, wsc);
            }
        }

        if constexpr (GU) {
            // Compute SwiGLU in-place into acc[i][nn][c], stage per-sub-block amax in u_sm.gu_ep.s_sub0/s_sub1,
            // and stage packed NVFP4 H outputs in u_sm.gu_ep.s_h_out for coalesced STG.128 + STG.64.
            __syncthreads();
            float* s_sub0 = u_sm.gu_ep.s_sub0;
            float* s_sub1 = u_sm.gu_ep.s_sub1;
            const int wf_pair = wf >> 1;
            const int wf_half = wf & 1;
            if (rem_rows > 0) {
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    if (8 * nn >= rem_rows) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gt = acc[i][nn][c] * s_gate;
                            const float up = acc[i][nn][2 + c] * s_up;
                            const float hv = (gt / (1.0f + __expf(-gt))) * up;
                            acc[i][nn][c] = isfinite(hv) ? hv : 0.0f;
                        }
                        float a0 = fmaxf(fabsf(acc[0][nn][c]), fabsf(acc[1][nn][c]));
                        float a1 = fmaxf(fabsf(acc[2][nn][c]), fabsf(acc[3][nn][c]));
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                        }
                        const int r = nb0 + 8 * nn + 2 * tig + c;
                        if (g == 0 && r < TR_V5) {
                            s_sub0[wf * TR_V5 + r] = a0;
                            s_sub1[wf * TR_V5 + r] = a1;
                            s_am32[wf][r] = fmaxf(a0, a1);
                        }
                    }
                }
            }
            __syncthreads();
            if (rem_rows > 0) {
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    if (8 * nn >= rem_rows) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * nn + 2 * tig + c;
                        if (r < nrows) {
                            const float am_64 = fmaxf(s_am32[2 * wf_pair + 0][r], s_am32[2 * wf_pair + 1][r]);
                            const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
                            const float a0 = s_sub0[wf * TR_V5 + r];
                            const float a1 = s_sub1[wf * TR_V5 + r];
                            float s0 = 0.0f, s1 = 0.0f;
                            const float r0 = (g_blk > 0.0f && isfinite(g_blk)) ? (a0 / (g_blk * 6.0f)) : 0.0f;
                            const float r1 = (g_blk > 0.0f && isfinite(g_blk)) ? (a1 / (g_blk * 6.0f)) : 0.0f;
                            const uint8_t d0 = encode_ue4m3(isfinite(r0) ? r0 : 0.0f, s0);
                            const uint8_t d1 = encode_ue4m3(isfinite(r1) ? r1 : 0.0f, s1);
                            const float den0 = g_blk * s0;
                            const float den1 = g_blk * s1;
                            const float inv0 = (den0 > 0.0f && isfinite(den0)) ? (1.0f / den0) : 0.0f;
                            const float inv1 = (den1 > 0.0f && isfinite(den1)) ? (1.0f / den1) : 0.0f;
                            const float q00 = acc[0][nn][c] * inv0;
                            const float q01 = acc[1][nn][c] * inv0;
                            const float q10 = acc[2][nn][c] * inv1;
                            const float q11 = acc[3][nn][c] * inv1;

                            uint8_t* dst_slot = u_sm.gu_ep.s_h_out[r] + wf_pair * AB_V5;
                            dst_slot[16 * wf_half + 0 + g] = pack_e2m1x2(isfinite(q00) ? q00 : 0.0f, isfinite(q01) ? q01 : 0.0f);
                            dst_slot[16 * wf_half + 8 + g] = pack_e2m1x2(isfinite(q10) ? q10 : 0.0f, isfinite(q11) ? q11 : 0.0f);
                            if (g == 0) {
                                dst_slot[32 + 2 * wf_half + 0] = d0;
                                dst_slot[32 + 2 * wf_half + 1] = d1;
                                if (wf_half == 0) *(float*) (dst_slot + 36) = g_blk;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            const bool out_aligned16 = (((uintptr_t) out & 15u) == 0u);
            if (out_aligned16) {
                if (tid < 256) {
                    const int r = tid >> 1;
                    const int wp = tid & 1;
                    if (r < nrows) {
                        const uint8_t* src_slot = u_sm.gu_ep.s_h_out[r] + wp * AB_V5;
                        uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES_V5 + (size_t) (2 * fb + wp) * AB_V5;
                        *reinterpret_cast<uint4*>(dst_slot + 0) = *reinterpret_cast<const uint4*>(src_slot + 0);
                        *reinterpret_cast<uint4*>(dst_slot + 16) = *reinterpret_cast<const uint4*>(src_slot + 16);
                    }
                } else {
                    const int r = (tid - 256) >> 1;
                    const int wp = tid & 1;
                    if (r < nrows) {
                        const uint8_t* src_slot = u_sm.gu_ep.s_h_out[r] + wp * AB_V5;
                        uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES_V5 + (size_t) (2 * fb + wp) * AB_V5;
                        *reinterpret_cast<uint2*>(dst_slot + 32) = *reinterpret_cast<const uint2*>(src_slot + 32);
                    }
                }
            } else if (tid < 256) {
                const int r = tid >> 1;
                const int wp = tid & 1;
                if (r < nrows) {
                    const uint8_t* src_slot = u_sm.gu_ep.s_h_out[r] + wp * AB_V5;
                    uint8_t* dst_slot = out + (size_t) (row0 + r) * H_ROW_BYTES_V5 + (size_t) (2 * fb + wp) * AB_V5;
#pragma unroll
                    for (int bi = 0; bi < 40; ++bi) dst_slot[bi] = src_slot[bi];
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
            if (rem_rows > 0) {
                float* ep32 = u_sm.ep_all + warp * (8 * 36);
                const int c_lane = lane & 7;
                const int r_off = lane >> 3;
                const int col_base = rbase + 64 * wf;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (8 * n >= rem_rows) break;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
#pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                ep32[(2 * tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + g] =
                                    acc[2 * p + ii][n][q] * s_down;
                            }
                        }
                        __syncwarp();
                        const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int lr = r_off + 4 * rh;
                            const int r = nb0 + 8 * n + lr;
                            if (r < nrows) {
                                const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                                if constexpr (DM16) {
                                    const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                                    const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                                    uint2 pk;
                                    pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                                    pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dm) +
                                                              (size_t) (row0 + r) * kMoeEmbd + col) = pk;
                                } else {
                                    *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

// 1-CTA (256 threads) V5b worklist builder:
//   1. Compacts GU super-tiles (TR_V5=128) into tb.tiles[t0..] + tb.fill[e0];
//   2. Splits each active expert's super-tiles into chunks of up to MAX_ST=4 super-tiles (<= 512 rows/CTA)
//      and buckets them longest-first (4, 3, 2, 1) into d_chunks[0..*d_nchunks-1].
__global__ void v5b_prep_work_kernel(Tables tb, int e0, int e1, int2* __restrict__ d_chunks,
                                     int32_t* __restrict__ d_nchunks) {
#if defined(STRATA_FP4_TC_DEV)
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int sh_w[8];

    auto block_excl_sum = [&](int v, int& total) -> int {
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) sh_w[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int s = (lane < 8) ? sh_w[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, s, o);
                if (lane >= o) s += y;
            }
            sh_w[lane] = s;
        }
        __syncthreads();
        const int r = x - v + (warp > 0 ? sh_w[warp - 1] : 0);
        total = sh_w[7];
        __syncthreads();
        return r;
    };

    const int e = e0 + tid;
    const bool active = e < e1;
    const int off0 = active ? tb.off[e] : 0;
    const int c = active ? (tb.off[e + 1] - off0) : 0;
    const int n_st = (c + TR_V5 - 1) / TR_V5;

    int total_st = 0;
    const int st_off = block_excl_sum(n_st, total_st);
    const int t0 = tb.ts[e0];
    if (active) {
        for (int i = 0; i < n_st; ++i) {
            tb.tiles[t0 + st_off + i] = make_int2(e, off0 + i * TR_V5);
        }
    }
    if (tid == 0) {
        tb.fill[e0] = total_st;
    }

    const int full4 = n_st >> 2;
    const int rem_st = n_st & 3;
    int cnt4 = 0, cnt3 = 0, cnt2 = 0, cnt1 = 0;
    const int off4 = block_excl_sum(full4, cnt4);
    const int off3 = block_excl_sum(rem_st == 3 ? 1 : 0, cnt3);
    const int off2 = block_excl_sum(rem_st == 2 ? 1 : 0, cnt2);
    const int off1 = block_excl_sum(rem_st == 1 ? 1 : 0, cnt1);

    if (active) {
        for (int k = 0; k < full4; ++k) {
            d_chunks[off4 + k] = make_int2(e | (4 << 16), off0 + k * (4 * TR_V5));
        }
        if (rem_st > 0) {
            const int base = (rem_st == 3) ? (cnt4 + off3)
                           : (rem_st == 2) ? (cnt4 + cnt3 + off2)
                                           : (cnt4 + cnt3 + cnt2 + off1);
            d_chunks[base] = make_int2(e | (rem_st << 16), off0 + full4 * (4 * TR_V5));
        }
    }
    if (tid == 0) {
        *d_nchunks = cnt4 + cnt3 + cnt2 + cnt1;
    }
#else
    (void) tb; (void) e0; (void) e1; (void) d_chunks; (void) d_nchunks;
#endif
}

// Opt-in Blackwell V5b Weight-Stationary Dynamic-SMEM Down kernel (STRATA_PF_FP4_V5B=1 / STRATA_PF_FP4_V5=2):
//   - Holds s_wqs[NS=8] (65,536 B) + s_wsc[NS=8] (8,192 B) stationary across up to MAX_ST=4 super-tiles/chunk;
//   - Unions act (10,240 B) with ep_all (18,432 B) inside u_ep -> 92,160 B <= 101,376 B dynamic SMEM;
//   - Loads Down weights in an inner lexical scope before acc[4][4][4] + hoists ldsm4(bq01/23) -> REG<=128, STACK:0.
template <bool DM16 = false>
__global__ void __launch_bounds__(NT, 1) fp4_tc_v5b_down_kernel(Batch b, NativeGeom geo, Tables tb,
                                                               const uint8_t* __restrict__ act,
                                                               const int2* __restrict__ chunks,
                                                               const int32_t* __restrict__ nchunks_ptr,
                                                               float* __restrict__ dm) {
#if defined(STRATA_FP4_TC_DEV)
    if constexpr (!kV5bDownCapable) return;
    constexpr int NS = D_ROWS_K / K_STEP;
    constexpr int NFB = D_ROWS_N / WR;

    struct V5bDownSmem {
        alignas(16) uint8_t s_wqs[NS][WR * W_STRIDE_V5];
        uint32_t s_wsc[NS][WR];
        union {
            struct {
                alignas(16) uint8_t s_aqs[2][TR_V5 * A_STRIDE_V5];
                uint32_t s_asc[2][TR_V5];
                alignas(8) float s_agb[2][TR_V5];
            } act;
            alignas(16) float ep_all[16 * 8 * 36];
        } u_ep;
    };
    static_assert(sizeof(V5bDownSmem) == kV5bDownSmemBytes, "V5bDownSmem size mismatch");
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<V5bDownSmem*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;
    const int wn = warp & 3;
    const int nb0 = 32 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;
    const int lc = tid & 7;
    const int lc_swz = lc ^ (((rl >> 2) & 1) << 2);

    const int a_row0 = 64 * wf + 8 * (lm & 1) + l8;
    const int a_off = a_row0 * W_STRIDE_V5 + (((lm >> 1) ^ ((a_row0 >> 2) & 1)) << 4);
    const int b_row0 = nb0 + 8 * (lm >> 1) + l8;
    const int b_off = b_row0 * A_STRIDE_V5 + (((lm & 1) ^ ((b_row0 >> 2) & 1)) << 4);

    const int nwork = (*nchunks_ptr) * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 ch = chunks[w / NFB];
        const int fb = w % NFB;
        const int e = ch.x & 0xffff;
        const int chunk_st = ch.x >> 16;
        const int chunk_row0 = ch.y;
        const int rbase = fb * WR;
        const int e_end = tb.off[e + 1];

        const uint8_t* const blob = b.blob[e - b.e0];
        const bool aligned4 = (((uintptr_t) blob & 3u) == 0u) && ((geo.d_row & 3u) == 0u) && ((geo.down_off & 3u) == 0u);
        const uint8_t* const tail = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
        const float s_down = __uint_as_float(ld32_fast(tail + 8, aligned4));

        auto issue_act = [&](int st, int buf, int row0, int nrows) {
            if (tid < 2 * TR_V5) {
                const int r = tid >> 1;
                const int h = tid & 1;
                void* dst = sm.u_ep.act.s_aqs[buf] + r * A_STRIDE_V5 + ((h ^ ((r >> 2) & 1)) << 4);
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) (row0 + r) * H_ROW_BYTES_V5 + (size_t) st * AB_V5;
                    cp16_async(dst, ap + 16 * h);
                } else if (st < 2) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if (tid < 3 * TR_V5) {
                const int r = tid - 2 * TR_V5;
                if (r < nrows) {
                    const uint8_t* ap = act + (size_t) (row0 + r) * H_ROW_BYTES_V5 + (size_t) st * AB_V5;
                    const uint2 meta = *(const uint2*) (ap + 32);
                    sm.u_ep.act.s_asc[buf][r] = meta.x;
                    sm.u_ep.act.s_agb[buf][r] = __uint_as_float(meta.y);
                } else if (st < 2) {
                    sm.u_ep.act.s_asc[buf][r] = 0u;
                    sm.u_ep.act.s_agb[buf][r] = 0.0f;
                }
            }
            cp_commit();
        };

        // Overlap st_i=0, st=0 activation DMA with upfront stationary Down weight load.
        {
            const int nrows0 = min(TR_V5, e_end - chunk_row0);
            if (nrows0 > 0) issue_act(0, 0, chunk_row0, nrows0);
        }

        // Load all NS=8 Down weight stages in an inner lexical scope so weight pointers are dead before acc[4][4][4].
        {
            const uint8_t* const wr0 = blob + geo.down_off + (size_t) (rbase + rl) * geo.d_row;
            const uint32_t d_stride32 = (uint32_t) (64u * geo.d_row);
            const uint8_t* const wr1 = wr0 + d_stride32;
            const uint8_t* const wr2 = wr0 + (size_t) 2 * d_stride32;
            const uint8_t* const wr3 = wr0 + (size_t) 3 * d_stride32;
            if (lc == 0) {
                pf_l2(wr0); pf_l2(wr1); pf_l2(wr2); pf_l2(wr3);
            }
#pragma unroll
            for (int b4 = 0; b4 < NS; b4 += 4) {
                uint32_t q0[4], q1[4], q2[4], q3[4], wsc[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int st = b4 + k;
                    if (st < NS) {
                        const size_t sb = (size_t) st * BS_NVFP4;
                        const size_t qo = sb + 4 + (size_t) lc * 4;
                        q0[k] = ld32_fast(wr0 + qo, aligned4);
                        q1[k] = ld32_fast(wr1 + qo, aligned4);
                        q2[k] = ld32_fast(wr2 + qo, aligned4);
                        q3[k] = ld32_fast(wr3 + qo, aligned4);
                        if (lc == 0) wsc[k] = ld32_fast(wr0 + sb, aligned4);
                        else if (lc == 1) wsc[k] = ld32_fast(wr1 + sb, aligned4);
                        else if (lc == 2) wsc[k] = ld32_fast(wr2 + sb, aligned4);
                        else if (lc == 3) wsc[k] = ld32_fast(wr3 + sb, aligned4);
                        else wsc[k] = 0u;
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int st = b4 + k;
                    if (st < NS) {
                        *(uint32_t*) (sm.s_wqs[st] + (rl + 0) * W_STRIDE_V5 + lc_swz * 4) = q0[k];
                        *(uint32_t*) (sm.s_wqs[st] + (rl + 64) * W_STRIDE_V5 + lc_swz * 4) = q1[k];
                        *(uint32_t*) (sm.s_wqs[st] + (rl + 128) * W_STRIDE_V5 + lc_swz * 4) = q2[k];
                        *(uint32_t*) (sm.s_wqs[st] + (rl + 192) * W_STRIDE_V5 + lc_swz * 4) = q3[k];
                        if (lc < 4) sm.s_wsc[st][lc * 64 + rl] = wsc[k];
                    }
                }
            }
        }

        for (int st_i = 0; st_i < chunk_st; ++st_i) {
            const int row0 = chunk_row0 + st_i * TR_V5;
            const int nrows = min(TR_V5, e_end - row0);
            if (nrows <= 0) break;
            if (st_i > 0) {
                issue_act(0, 0, row0, nrows);
            }

            float acc[4][4][4] = {};
            const int rem_rows = nrows - nb0;

#pragma unroll
            for (int st = 0; st < NS; ++st) {
                const int buf = st & 1;
                const int nxt = buf ^ 1;
                cp_wait0();
                __syncthreads();

                if (st + 1 < NS) {
                    issue_act(st + 1, nxt, row0, nrows);
                }

                if (rem_rows > 0) {
                    const uint32_t sfb0 = sm.u_ep.act.s_asc[buf][nb0 + g];
                    const uint32_t sfb1 = (rem_rows > 8) ? sm.u_ep.act.s_asc[buf][nb0 + 8 + g] : 0u;
                    const uint32_t sfb2 = (rem_rows > 16) ? sm.u_ep.act.s_asc[buf][nb0 + 16 + g] : 0u;
                    const uint32_t sfb3 = (rem_rows > 24) ? sm.u_ep.act.s_asc[buf][nb0 + 24 + g] : 0u;
                    const float2 gb0 = *reinterpret_cast<const float2*>(&sm.u_ep.act.s_agb[buf][nb0 + 2 * tig]);
                    const float2 gb1 = *reinterpret_cast<const float2*>(&sm.u_ep.act.s_agb[buf][nb0 + 8 + 2 * tig]);
                    const float2 gb2 = *reinterpret_cast<const float2*>(&sm.u_ep.act.s_agb[buf][nb0 + 16 + 2 * tig]);
                    const float2 gb3 = *reinterpret_cast<const float2*>(&sm.u_ep.act.s_agb[buf][nb0 + 24 + 2 * tig]);
                    uint32_t bq01[4];
                    ldsm4(bq01, sm.u_ep.act.s_aqs[buf] + b_off);
                    uint32_t bq23[4] = {};
                    if (rem_rows > 16) {
                        ldsm4(bq23, sm.u_ep.act.s_aqs[buf] + b_off + 16 * A_STRIDE_V5);
                    }

#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, sm.s_wqs[st] + a_off + 16 * i * W_STRIDE_V5);
                        const uint32_t sfa = sm.s_wsc[st][64 * wf + 16 * i + tidx_a];

                        {
                            float d[4] = {};
                            mma_nvfp4_m16n8k64(d, a, bq01[0], bq01[1], sfa, sfb0);
                            acc[i][0][0] = fmaf(d[0], gb0.x, acc[i][0][0]);
                            acc[i][0][1] = fmaf(d[1], gb0.y, acc[i][0][1]);
                            acc[i][0][2] = fmaf(d[2], gb0.x, acc[i][0][2]);
                            acc[i][0][3] = fmaf(d[3], gb0.y, acc[i][0][3]);
                        }
                        if (rem_rows > 8) {
                            float d[4] = {};
                            mma_nvfp4_m16n8k64(d, a, bq01[2], bq01[3], sfa, sfb1);
                            acc[i][1][0] = fmaf(d[0], gb1.x, acc[i][1][0]);
                            acc[i][1][1] = fmaf(d[1], gb1.y, acc[i][1][1]);
                            acc[i][1][2] = fmaf(d[2], gb1.x, acc[i][1][2]);
                            acc[i][1][3] = fmaf(d[3], gb1.y, acc[i][1][3]);
                        }
                        if (rem_rows > 16) {
                            {
                                float d[4] = {};
                                mma_nvfp4_m16n8k64(d, a, bq23[0], bq23[1], sfa, sfb2);
                                acc[i][2][0] = fmaf(d[0], gb2.x, acc[i][2][0]);
                                acc[i][2][1] = fmaf(d[1], gb2.y, acc[i][2][1]);
                                acc[i][2][2] = fmaf(d[2], gb2.x, acc[i][2][2]);
                                acc[i][2][3] = fmaf(d[3], gb2.y, acc[i][2][3]);
                            }
                            if (rem_rows > 24) {
                                float d[4] = {};
                                mma_nvfp4_m16n8k64(d, a, bq23[2], bq23[3], sfa, sfb3);
                                acc[i][3][0] = fmaf(d[0], gb3.x, acc[i][3][0]);
                                acc[i][3][1] = fmaf(d[1], gb3.y, acc[i][3][1]);
                                acc[i][3][2] = fmaf(d[2], gb3.x, acc[i][3][2]);
                                acc[i][3][3] = fmaf(d[3], gb3.y, acc[i][3][3]);
                            }
                        }
                    }
                }
            }

            __syncthreads();
            if (rem_rows > 0) {
                float* ep32 = sm.u_ep.ep_all + warp * (8 * 36);
                const int c_lane = lane & 7;
                const int r_off = lane >> 3;
                const int col_base = rbase + 64 * wf;
                auto* const dm_nb16 = reinterpret_cast<uint16_t*>(dm) + (size_t) (row0 + nb0) * kMoeEmbd + col_base;
                float* const dm_nb32 = dm + (size_t) (row0 + nb0) * kMoeEmbd + col_base;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (8 * n >= rem_rows) break;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
#pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                ep32[(2 * tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + g] =
                                    acc[2 * p + ii][n][q] * s_down;
                            }
                        }
                        __syncwarp();
                        const int col_off = 32 * p + 4 * c_lane;
#pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int lr = r_off + 4 * rh;
                            const int r = 8 * n + lr;
                            if (r < rem_rows) {
                                const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                                if constexpr (DM16) {
                                    const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                                    const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                                    uint2 pk;
                                    pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                                    pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                                    *reinterpret_cast<uint2*>(dm_nb16 + (size_t) r * kMoeEmbd + col_off) = pk;
                                } else {
                                    *reinterpret_cast<float4*>(dm_nb32 + (size_t) r * kMoeEmbd + col_off) = v4;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) chunks; (void) nchunks_ptr; (void) dm;
#endif
}

struct DevState {
    bool ok = false;
    bool v5_ok = false;
    bool v5b_ok = false;
    int sms = 0;
    int occ_gu = 1;
    int occ_gu_rs = 1;
    int occ_d = 1;
    int occ_d16 = 1;
    int occ_gu_v5 = 1;
    int occ_d_v5 = 1;
    int occ_d16_v5 = 1;
    int occ_gu_v5b = 1;
    int occ_d_v5b = 1;
    int occ_d16_v5b = 1;
    int2* v5b_down_tiles = nullptr;
    int32_t* v5b_down_cnt = nullptr;
    int v5b_down_cap = 0;
};

const DevState& dev_state() {
    static std::mutex mu;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    static DevState per[64];   // [device + 32 x lane]: it holds the V5B work lists, which the GPU writes (STRATA_PP_TWIN)
    static bool done[64] = {};
#else
    static DevState per[32];
    static bool done[32] = {};
#endif
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        static const DevState none{};
        return none;
    }
    std::lock_guard<std::mutex> lock(mu);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    const int slot = strata::core::scratch_slot(dev);
#else
    const int slot = dev;
#endif
    if (!done[slot]) {
        DevState st;
        int major = 0, minor = 0, sms = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            const int mj = strata::cc_major_of(major);
            const int mn = strata::cc_minor_of(minor);
            if (kShapeOk && mj == 12 && (mn == 0 || mn == 1) && sms > 0) {
                cudaFuncAttributes attr_gu{}, attr_gu_rs{}, attr_d{}, attr_d16{};
                int o_gu = 0, o_gu_rs = 0, o_d = 0, o_d16 = 0;
                if (cudaFuncGetAttributes(&attr_gu, fp4_tc_kernel<true, false, false>) == cudaSuccess &&
                    cudaFuncGetAttributes(&attr_gu_rs, fp4_tc_kernel<true, false, true>) == cudaSuccess &&
                    cudaFuncGetAttributes(&attr_d, fp4_tc_kernel<false, false, false>) == cudaSuccess &&
                    cudaFuncGetAttributes(&attr_d16, fp4_tc_kernel<false, true, false>) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu, fp4_tc_kernel<true, false, false>, NT, 0) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu_rs, fp4_tc_kernel<true, false, true>, NT, 0) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d, fp4_tc_kernel<false, false, false>, NT, 0) == cudaSuccess &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d16, fp4_tc_kernel<false, true, false>, NT, 0) == cudaSuccess &&
                    o_gu > 0 && o_gu_rs > 0 && o_d > 0 && o_d16 > 0) {
                    st.ok = true;
                    st.sms = sms;
                    st.occ_gu = o_gu;
                    st.occ_gu_rs = o_gu_rs;
                    st.occ_d = o_d;
                    st.occ_d16 = o_d16;
                    cudaFuncAttributes attr_gu5{}, attr_d5{}, attr_d165{};
                    int o_gu5 = 0, o_d5 = 0, o_d165 = 0;
                    if (cudaFuncGetAttributes(&attr_gu5, fp4_tc_v5_kernel<true, false, false>) == cudaSuccess &&
                        cudaFuncGetAttributes(&attr_d5, fp4_tc_v5_kernel<false, false, false>) == cudaSuccess &&
                        cudaFuncGetAttributes(&attr_d165, fp4_tc_v5_kernel<false, true, false>) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu5, fp4_tc_v5_kernel<true, false, false>, NT, 0) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d5, fp4_tc_v5_kernel<false, false, false>, NT, 0) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d165, fp4_tc_v5_kernel<false, true, false>, NT, 0) == cudaSuccess &&
                        o_gu5 > 0 && o_d5 > 0 && o_d165 > 0) {
                        st.v5_ok = true;
                        st.occ_gu_v5 = o_gu5;
                        st.occ_d_v5 = o_d5;
                        st.occ_d16_v5 = o_d165;
                    } else {
                        (void) cudaGetLastError();
                    }
                    if constexpr (kV5bDownCapable) {
                        cudaFuncAttributes attr_gu5b{}, attr_d5b{}, attr_d165b{};
                        int o_gu5b = 0, o_d5b = 0, o_d165b = 0;
                        if (cudaFuncGetAttributes(&attr_gu5b, fp4_tc_v5_kernel<true, false, true>) == cudaSuccess &&
                            cudaFuncGetAttributes(&attr_d5b, fp4_tc_v5b_down_kernel<false>) == cudaSuccess &&
                            cudaFuncGetAttributes(&attr_d165b, fp4_tc_v5b_down_kernel<true>) == cudaSuccess &&
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_gu5b, fp4_tc_v5_kernel<true, false, true>, NT, 0) == cudaSuccess &&
                            cudaFuncSetAttribute(fp4_tc_v5b_down_kernel<false>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 (int) kV5bDownSmemBytes) == cudaSuccess &&
                            cudaFuncSetAttribute(fp4_tc_v5b_down_kernel<true>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 (int) kV5bDownSmemBytes) == cudaSuccess &&
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d5b, fp4_tc_v5b_down_kernel<false>, NT, kV5bDownSmemBytes) == cudaSuccess &&
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_d165b, fp4_tc_v5b_down_kernel<true>, NT, kV5bDownSmemBytes) == cudaSuccess &&
                            o_gu5b > 0 && o_d5b > 0 && o_d165b > 0) {
                            constexpr int kDefaultDownCap = 8192;
                            int2* d_tiles = nullptr;
                            int32_t* d_cnt = nullptr;
                            if (cudaMalloc((void**) &d_tiles, (size_t) kDefaultDownCap * sizeof(int2)) == cudaSuccess &&
                                cudaMalloc((void**) &d_cnt, sizeof(int32_t)) == cudaSuccess) {
                                st.v5b_ok = true;
                                st.occ_gu_v5b = o_gu5b;
                                st.occ_d_v5b = o_d5b;
                                st.occ_d16_v5b = o_d165b;
                                st.v5b_down_tiles = d_tiles;
                                st.v5b_down_cnt = d_cnt;
                                st.v5b_down_cap = kDefaultDownCap;
                            } else {
                                if (d_tiles) (void) cudaFree(d_tiles);
                                if (d_cnt) (void) cudaFree(d_cnt);
                                (void) cudaGetLastError();
                            }
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
        per[slot] = st;
        done[slot] = true;
    }
    return per[slot];
}

std::atomic<int> g_row_scale_override{-1};
std::atomic<int> g_v5_override{-1};

inline bool row_scale_enabled() {
    const int ov = g_row_scale_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = std::getenv("STRATA_PF_FP4_ROW_SCALE");
    return v != nullptr && v[0] == '1';
}

inline int v5_mode() {
    const int ov = g_v5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    const char* v5b = std::getenv("STRATA_PF_FP4_V5B");
    if (v5b != nullptr && v5b[0] == '1') return 2;
    const char* v = std::getenv("STRATA_PF_FP4_V5");
    if (v != nullptr) {
        if (v[0] == '2') return 2;
        if (v[0] == '1') return 1;
    }
    return 0;
}

}  // namespace

namespace {
bool g_model_has_input_scale = true;
thread_local bool g_dm16_want = false;
thread_local bool g_dm16_used = false;
}

bool built() { return true; }

bool available() { return dev_state().ok; }

void set_model_has_input_scale(bool has_scale) { g_model_has_input_scale = has_scale; }

bool model_has_input_scale() { return g_model_has_input_scale; }

void want_dm_f16(bool on) { g_dm16_want = on; }

bool dm_f16_used() { return g_dm16_used; }

void set_row_scale_override(int mode) {
    g_row_scale_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void set_v5_override(int mode) {
    g_v5_override.store(mode < 0 ? -1 : mode, std::memory_order_relaxed);
}

bool wanted() {
    if (!available()) return false;
    bool degraded = false;
    const Nvfp4PrefillPath p =
        resolve_nvfp4_prefill_path(std::getenv("STRATA_PREFILL_NVFP4"), true, false, &degraded, g_model_has_input_scale);
    if (degraded && !g_model_has_input_scale) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "strata: STRATA_PREFILL_NVFP4=w4a4 requested, but model lacks <stem>.input_scale; "
                         "degrading to lossless W4A8 prefill.\n");
        }
    }
    return p == Nvfp4PrefillPath::FusedW4A4;
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (cols < 0 || cols % K_STEP != 0) {
        std::fprintf(stderr, "fp4_tc::quantize_act: cols=%lld must be a non-negative multiple of %d\n",
                     (long long) cols, K_STEP);
        std::exit(1);
    }
    if (rows <= 0 || cols == 0) return;
    const int64_t blocks_per_row = cols / K_STEP;
    static constexpr int64_t kMaxGridX = 0x7fffffffLL;
    if (rows > (kMaxGridX * 8) / blocks_per_row) {
        std::fprintf(stderr, "fp4_tc::quantize_act: rows=%lld cols=%lld exceeds CUDA grid.x limit\n",
                     (long long) rows, (long long) cols);
        std::exit(1);
    }
    if (row_scale_enabled()) {
        const unsigned grid = (unsigned) ((rows + 7) / 8);
        quant_act_fp4_row_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, (int) cols, (uint8_t*) xa);
        ck(cudaGetLastError(), "fp4_tc::quantize_act(row_scale)");
        return;
    }
    const int64_t nblk = rows * blocks_per_row;
    const DevState& d = dev_state();
    if (v5_mode() >= 1 && d.v5_ok) {
        const unsigned grid = (unsigned) std::max<int64_t>(
            1, std::min<int64_t>((nblk + 15) / 16, (int64_t) std::max(d.sms, 1) * 6));
        quant_act_fp4_v5_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
        ck(cudaGetLastError(), "fp4_tc::quantize_act(v5)");
        return;
    }
    // Each warp handles one 64-value block. Large prefill chunks need more than 65535 CTAs in grid.x.
    const unsigned grid = (unsigned) ((nblk + 7) / 8);
    quant_act_fp4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "fp4_tc::quantize_act");
}

void experts(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
             const int32_t* src, void* ha, float* dm, void* stream, bool want_dm16, bool* dm16_out) {
    g_dm16_used = false;
    if (dm16_out != nullptr) *dm16_out = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevState& d = dev_state();
    if (!d.ok || g.gu_type != T_NVFP4 || g.d_type != T_NVFP4) {
        std::fprintf(stderr, "fp4_tc::experts: unavailable on this device or non-NVFP4 types (%d / %d)\n",
                     g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables_of(scratch, n_expert);
    const bool use_rs = row_scale_enabled();
    const int vm = use_rs ? 0 : v5_mode();
    const int64_t max_chunks = std::min<int64_t>(n, n / (4 * TR_V5) + (b.e1 - b.e0));
    const bool use_v5b = (vm >= 2) && d.v5b_ok && (max_chunks <= (int64_t) d.v5b_down_cap);
    const bool use_v5 = (vm >= 1) && d.v5_ok;
    const bool req_dm16 = want_dm16 || g_dm16_want;
    const bool use_dm16 = req_dm16 && (((uintptr_t) dm & 7u) == 0u);
    if (use_v5b) {
        const int64_t max_st = std::min<int64_t>(n, n / TR_V5 + (b.e1 - b.e0));
        const unsigned grid_gu = (unsigned) std::max<int64_t>(
            1, std::min<int64_t>(max_st * (GU_ROWS_N / WR), (int64_t) d.sms * d.occ_gu_v5b));
        const unsigned grid_d = (unsigned) std::max<int64_t>(
            1, std::min<int64_t>(max_chunks * (D_ROWS_N / WR),
                                 (int64_t) d.sms * (use_dm16 ? d.occ_d16_v5b : d.occ_d_v5b)));
        v5b_prep_work_kernel<<<1, 256, 0, s>>>(tb, b.e0, b.e1, d.v5b_down_tiles, d.v5b_down_cnt);
        fp4_tc_v5_kernel<true, false, true><<<grid_gu, NT, 0, s>>>(b, g, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
        if (use_dm16) {
            fp4_tc_v5b_down_kernel<true><<<grid_d, NT, kV5bDownSmemBytes, s>>>(
                b, g, tb, (const uint8_t*) ha, d.v5b_down_tiles, d.v5b_down_cnt, dm);
            g_dm16_used = true;
            if (dm16_out != nullptr) *dm16_out = true;
        } else {
            fp4_tc_v5b_down_kernel<false><<<grid_d, NT, kV5bDownSmemBytes, s>>>(
                b, g, tb, (const uint8_t*) ha, d.v5b_down_tiles, d.v5b_down_cnt, dm);
        }
        ck(cudaGetLastError(), "fp4_tc::experts(v5b)");
        return;
    }
    const int64_t tiles = (n + TR - 1) / TR + (b.e1 - b.e0);
    if (use_v5) {
        const unsigned grid_gu = (unsigned) std::max<int64_t>(
            1, std::min<int64_t>(tiles * (GU_ROWS_N / WR), (int64_t) d.sms * d.occ_gu_v5));
        const unsigned grid_d = (unsigned) std::max<int64_t>(
            1, std::min<int64_t>(tiles * (D_ROWS_N / WR), (int64_t) d.sms * (use_dm16 ? d.occ_d16_v5 : d.occ_d_v5)));
        fp4_tc_v5_kernel<true, false, false><<<grid_gu, NT, 0, s>>>(b, g, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
        if (use_dm16) {
            fp4_tc_v5_kernel<false, true, false><<<grid_d, NT, 0, s>>>(b, g, tb, (const uint8_t*) ha, src, nullptr, dm);
            g_dm16_used = true;
            if (dm16_out != nullptr) *dm16_out = true;
        } else {
            fp4_tc_v5_kernel<false, false, false><<<grid_d, NT, 0, s>>>(b, g, tb, (const uint8_t*) ha, src, nullptr, dm);
        }
        ck(cudaGetLastError(), "fp4_tc::experts(v5)");
        return;
    }
    const unsigned grid_gu = (unsigned) std::max<int64_t>(
        1, std::min<int64_t>(tiles * (GU_ROWS_N / WR), (int64_t) d.sms * (use_rs ? d.occ_gu_rs : d.occ_gu)));
    const unsigned grid_d = (unsigned) std::max<int64_t>(
        1, std::min<int64_t>(tiles * (D_ROWS_N / WR), (int64_t) d.sms * (use_dm16 ? d.occ_d16 : d.occ_d)));
    if (use_rs) {
        fp4_tc_kernel<true, false, true><<<grid_gu, NT, 0, s>>>(b, g, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
    } else {
        fp4_tc_kernel<true, false, false><<<grid_gu, NT, 0, s>>>(b, g, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
    }
    if (use_dm16) {
        fp4_tc_kernel<false, true, false><<<grid_d, NT, 0, s>>>(b, g, tb, (const uint8_t*) ha, src, nullptr, dm);
        g_dm16_used = true;
        if (dm16_out != nullptr) *dm16_out = true;
    } else {
        fp4_tc_kernel<false, false, false><<<grid_d, NT, 0, s>>>(b, g, tb, (const uint8_t*) ha, src, nullptr, dm);
    }
    ck(cudaGetLastError(), "fp4_tc::experts");
}

}  // namespace strata::prefill::fp4_tc
