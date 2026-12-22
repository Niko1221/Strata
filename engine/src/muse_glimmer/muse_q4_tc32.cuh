#pragma once
// Clean-room full-subblock INT8 Tensor Core (mma.sync.m16n8k32) Q4_K x Q8_1 GEMM.
//
// Each Q4_K sub-block has 32 quantized 4-bit weights sharing one 6-bit scale and
// one 6-bit min; each Q8_1 block has 32 int8 activations sharing one fp16 scale d
// and one precomputed fp16 sum s = sum(x[0..31]). One m16n8k32 instruction
// computes 16 output rows x 8 tokens x all 32 K-elements with 100% nonzero
// Tensor Core utilization and a single FP32 dequantization per sub-block.
//
// Opt-in via STRATA_MUSE_Q4_TC32=1. Supports SM86 (Ampere) and SM120 (Blackwell),
// with optional Programmatic Dependent Launch (PDL) on SM120.

#include "muse_pdl.cuh"
#include "muse_q4_kernel85.cuh"

namespace strata::muse_glimmer::q4_tc32 {

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace detail {

__device__ __forceinline__ int4 mma_s8_m16n8k32(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    int4 d{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
    return d;
}

// 32 output rows x (Tiles * 8) tokens per CTA.
// 8 warps = 4 Q4_K pairs (warp & 3) x 2 16-row halves (warp >> 2).
// Every Q4_K weight block is loaded once and reused across all Tiles*8 tokens.
template<int Tiles>
__global__ void __launch_bounds__(256) mm_q4k_tc32(const uint8_t* __restrict__ weights,
                                                   const unsigned* __restrict__ rows,
                                                   float* __restrict__ out,
                                                   int nb, int n_out,
                                                   const uint8_t* __restrict__ second,
                                                   float* __restrict__ out2,
                                                   const int* __restrict__ expert_idx_dev = nullptr,
                                                   int expert_slot = 0,
                                                   size_t expert_stride_bytes = 0,
                                                   const float* __restrict__ w_scale_dev = nullptr,
                                                   bool accumulate = false) {
    static_assert(Tiles == 1 || Tiles == 2 || Tiles == 4 || Tiles == 8);
    constexpr unsigned full = 0xffffffffu;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int pair = warp & 3;
    const int m_half = warp >> 2;
    const int group = lane >> 2;   // 0..7
    const int k4 = lane & 3;       // 0..3
    const int row0 = int(blockIdx.y) * 32 + m_half * 16;
    const int token0 = int(blockIdx.x) * Tiles * 8;
    const size_t x_stride = size_t(nb) * 72;  // 8 Q8_1 blocks * 9 uint32 per 256-elem block

    const size_t e_off = expert_idx_dev ? size_t(expert_idx_dev[expert_slot]) * expert_stride_bytes : 0;
    const uint8_t* w_base = (blockIdx.z ? second : weights) + e_off;
    float* y_base = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;

    // Precompute row pointers for row (row0 + group) and (row0 + group + 8).
    const uint4* w_r0 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group) * nb * 9;
    const uint4* w_r8 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group + 8) * nb * 9;

    // Wait for upstream producer (e.g. quantize_q8_1) before reading activations.
    muse_pdl_wait();

    float acc[Tiles][4] = {};

#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const size_t step = size_t(b) * 9;
        const uint4* blk0 = w_r0 + step;
        const uint4* blk8 = w_r8 + step;

        // Load Q4_K headers and 32 weight bytes for both 8-row halves.
        const uint4 h0 = blk0[0];
        const uint4 h8 = blk8[0];
        const float2 dm0 = q4_batch::detail85::halves(h0.x);
        const float2 dm8 = q4_batch::detail85::halves(h8.x);
        int2 u0, v0, u8, v8;
        q4_batch::detail85::unpack(h0, pair, u0, v0);
        q4_batch::detail85::unpack(h8, pair, u8, v8);

        // Weight-only scale/min factors, invariant across all token tiles.
        const float d0_lo = dm0.x * float(u0.x), m0_lo = dm0.y * float(u0.y);
        const float d0_hi = dm0.x * float(v0.x), m0_hi = dm0.y * float(v0.y);
        const float d8_lo = dm8.x * float(u8.x), m8_lo = dm8.y * float(u8.y);
        const float d8_hi = dm8.x * float(v8.x), m8_hi = dm8.y * float(v8.y);

        // Each thread reads its 2 uint32 words (bytes [k4*4..k4*4+3] and [16+k4*4..16+k4*4+3])
        // from the 32-byte pair region of row0+group and row0+group+8.
        const unsigned* qs0 = reinterpret_cast<const unsigned*>(blk0 + 1 + pair * 2);
        const unsigned* qs8 = reinterpret_cast<const unsigned*>(blk8 + 1 + pair * 2);
        const unsigned w0_a = qs0[k4],     w0_b = qs0[4 + k4];
        const unsigned w8_a = qs8[k4],     w8_b = qs8[4 + k4];

        const unsigned a0_lo = w0_a & 0x0f0f0f0fu;
        const unsigned a1_lo = w8_a & 0x0f0f0f0fu;
        const unsigned a2_lo = w0_b & 0x0f0f0f0fu;
        const unsigned a3_lo = w8_b & 0x0f0f0f0fu;

        const unsigned a0_hi = (w0_a >> 4) & 0x0f0f0f0fu;
        const unsigned a1_hi = (w8_a >> 4) & 0x0f0f0f0fu;
        const unsigned a2_hi = (w0_b >> 4) & 0x0f0f0f0fu;
        const unsigned a3_hi = (w8_b >> 4) & 0x0f0f0f0fu;

        const size_t x_blk_off = size_t(b) * 72 + size_t(pair) * 18;

#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const unsigned* q_lo = rows + size_t(token0 + t * 8 + group) * x_stride + x_blk_off;
            const unsigned* q_hi = q_lo + 9;

            // Load Q8_1 (d, sum) header once per token group and broadcast to (k4*2, k4*2+1).
            const unsigned ds_lo_g = q_lo[0];
            const unsigned ds_hi_g = q_hi[0];
            const float2 ds_lo0 = q4_batch::detail85::halves(__shfl_sync(full, ds_lo_g, (k4 * 2) * 4));
            const float2 ds_lo1 = q4_batch::detail85::halves(__shfl_sync(full, ds_lo_g, (k4 * 2 + 1) * 4));
            const float2 ds_hi0 = q4_batch::detail85::halves(__shfl_sync(full, ds_hi_g, (k4 * 2) * 4));
            const float2 ds_hi1 = q4_batch::detail85::halves(__shfl_sync(full, ds_hi_g, (k4 * 2 + 1) * 4));

            // Full 32-element sub-block integer dot products via m16n8k32.
            const int4 zlo = mma_s8_m16n8k32(a0_lo, a1_lo, a2_lo, a3_lo, q_lo[1 + k4], q_lo[5 + k4]);
            const int4 zhi = mma_s8_m16n8k32(a0_hi, a1_hi, a2_hi, a3_hi, q_hi[1 + k4], q_hi[5 + k4]);

            // Accumulate low-nibble and high-nibble sub-blocks.
            acc[t][0] = fmaf(d0_lo * ds_lo0.x, float(zlo.x), fmaf(-m0_lo, ds_lo0.y, acc[t][0]));
            acc[t][1] = fmaf(d0_lo * ds_lo1.x, float(zlo.y), fmaf(-m0_lo, ds_lo1.y, acc[t][1]));
            acc[t][2] = fmaf(d8_lo * ds_lo0.x, float(zlo.z), fmaf(-m8_lo, ds_lo0.y, acc[t][2]));
            acc[t][3] = fmaf(d8_lo * ds_lo1.x, float(zlo.w), fmaf(-m8_lo, ds_lo1.y, acc[t][3]));

            acc[t][0] = fmaf(d0_hi * ds_hi0.x, float(zhi.x), fmaf(-m0_hi, ds_hi0.y, acc[t][0]));
            acc[t][1] = fmaf(d0_hi * ds_hi1.x, float(zhi.y), fmaf(-m0_hi, ds_hi1.y, acc[t][1]));
            acc[t][2] = fmaf(d8_hi * ds_hi0.x, float(zhi.z), fmaf(-m8_hi, ds_hi0.y, acc[t][2]));
            acc[t][3] = fmaf(d8_hi * ds_hi1.x, float(zhi.w), fmaf(-m8_hi, ds_hi1.y, acc[t][3]));
        }
    }

    // Reduce the 4 pair-warps for each m_half in 4 KiB shared memory, 1 tile at a time.
    __shared__ float red[2][4][32][4];
    muse_pdl_trigger();

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        if (t > 0) __syncthreads();
        red[m_half][pair][lane][0] = acc[t][0];
        red[m_half][pair][lane][1] = acc[t][1];
        red[m_half][pair][lane][2] = acc[t][2];
        red[m_half][pair][lane][3] = acc[t][3];
        __syncthreads();
        if (pair == 0) {
            const float v0 = (red[m_half][0][lane][0] + red[m_half][2][lane][0]) +
                             (red[m_half][1][lane][0] + red[m_half][3][lane][0]);
            const float v1 = (red[m_half][0][lane][1] + red[m_half][2][lane][1]) +
                             (red[m_half][1][lane][1] + red[m_half][3][lane][1]);
            const float v2 = (red[m_half][0][lane][2] + red[m_half][2][lane][2]) +
                             (red[m_half][1][lane][2] + red[m_half][3][lane][2]);
            const float v3 = (red[m_half][0][lane][3] + red[m_half][2][lane][3]) +
                             (red[m_half][1][lane][3] + red[m_half][3][lane][3]);
            const size_t tok0 = size_t(t * 8 + k4 * 2);
            const size_t tok1 = tok0 + 1;
            if (w_scale_dev) {
                const float sc = w_scale_dev[expert_slot];
                if (accumulate) {
                    y_base[tok0 * n_out + group]     = fmaf(sc, v0, y_base[tok0 * n_out + group]);
                    y_base[tok1 * n_out + group]     = fmaf(sc, v1, y_base[tok1 * n_out + group]);
                    y_base[tok0 * n_out + group + 8] = fmaf(sc, v2, y_base[tok0 * n_out + group + 8]);
                    y_base[tok1 * n_out + group + 8] = fmaf(sc, v3, y_base[tok1 * n_out + group + 8]);
                } else {
                    y_base[tok0 * n_out + group]     = sc * v0;
                    y_base[tok1 * n_out + group]     = sc * v1;
                    y_base[tok0 * n_out + group + 8] = sc * v2;
                    y_base[tok1 * n_out + group + 8] = sc * v3;
                }
            } else {
                y_base[tok0 * n_out + group]     = v0;
                y_base[tok1 * n_out + group]     = v1;
                y_base[tok0 * n_out + group + 8] = v2;
                y_base[tok1 * n_out + group + 8] = v3;
            }
        }
    }
}

// Split-K=2 variant for small batch (Tiles=1, 8 tokens) on 16 output rows per CTA:
// 8 warps = 4 pairs x 2 block-parity warps -> doubles CTA count for better SM occupancy
// during speculative decode verification (8 rows).
__global__ void __launch_bounds__(256) mm_q4k_tc32_sk2(const uint8_t* __restrict__ weights,
                                                       const unsigned* __restrict__ rows,
                                                       float* __restrict__ out,
                                                       int nb, int n_out,
                                                       const uint8_t* __restrict__ second,
                                                       float* __restrict__ out2,
                                                       const int* __restrict__ expert_idx_dev = nullptr,
                                                       int expert_slot = 0,
                                                       size_t expert_stride_bytes = 0,
                                                       const float* __restrict__ w_scale_dev = nullptr,
                                                       bool accumulate = false) {
    constexpr unsigned full = 0xffffffffu;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int pair = warp & 3;
    const int parity = warp >> 2;
    const int group = lane >> 2;
    const int k4 = lane & 3;
    const int row0 = int(blockIdx.y) * 16;
    const int token0 = int(blockIdx.x) * 8;
    const size_t x_stride = size_t(nb) * 72;

    const size_t e_off = expert_idx_dev ? size_t(expert_idx_dev[expert_slot]) * expert_stride_bytes : 0;
    const uint8_t* w_base = (blockIdx.z ? second : weights) + e_off;
    float* y_base = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;

    const uint4* w_r0 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group) * nb * 9;
    const uint4* w_r8 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group + 8) * nb * 9;

    muse_pdl_wait();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

#pragma unroll 1
    for (int b = parity; b < nb; b += 2) {
        const size_t step = size_t(b) * 9;
        const uint4* blk0 = w_r0 + step;
        const uint4* blk8 = w_r8 + step;

        const uint4 h0 = blk0[0];
        const uint4 h8 = blk8[0];
        const float2 dm0 = q4_batch::detail85::halves(h0.x);
        const float2 dm8 = q4_batch::detail85::halves(h8.x);
        int2 u0, v0, u8, v8;
        q4_batch::detail85::unpack(h0, pair, u0, v0);
        q4_batch::detail85::unpack(h8, pair, u8, v8);

        const float d0_lo = dm0.x * float(u0.x), m0_lo = dm0.y * float(u0.y);
        const float d0_hi = dm0.x * float(v0.x), m0_hi = dm0.y * float(v0.y);
        const float d8_lo = dm8.x * float(u8.x), m8_lo = dm8.y * float(u8.y);
        const float d8_hi = dm8.x * float(v8.x), m8_hi = dm8.y * float(v8.y);

        const unsigned* qs0 = reinterpret_cast<const unsigned*>(blk0 + 1 + pair * 2);
        const unsigned* qs8 = reinterpret_cast<const unsigned*>(blk8 + 1 + pair * 2);
        const unsigned w0_a = qs0[k4],     w0_b = qs0[4 + k4];
        const unsigned w8_a = qs8[k4],     w8_b = qs8[4 + k4];

        const unsigned* q_lo = rows + size_t(token0 + group) * x_stride + size_t(b) * 72 + size_t(pair) * 18;
        const unsigned* q_hi = q_lo + 9;

        const unsigned ds_lo_g = q_lo[0];
        const unsigned ds_hi_g = q_hi[0];
        const float2 ds_lo0 = q4_batch::detail85::halves(__shfl_sync(full, ds_lo_g, (k4 * 2) * 4));
        const float2 ds_lo1 = q4_batch::detail85::halves(__shfl_sync(full, ds_lo_g, (k4 * 2 + 1) * 4));
        const float2 ds_hi0 = q4_batch::detail85::halves(__shfl_sync(full, ds_hi_g, (k4 * 2) * 4));
        const float2 ds_hi1 = q4_batch::detail85::halves(__shfl_sync(full, ds_hi_g, (k4 * 2 + 1) * 4));

        const int4 zlo = mma_s8_m16n8k32(w0_a & 0x0f0f0f0fu, w8_a & 0x0f0f0f0fu,
                                         w0_b & 0x0f0f0f0fu, w8_b & 0x0f0f0f0fu,
                                         q_lo[1 + k4], q_lo[5 + k4]);
        const int4 zhi = mma_s8_m16n8k32((w0_a >> 4) & 0x0f0f0f0fu, (w8_a >> 4) & 0x0f0f0f0fu,
                                         (w0_b >> 4) & 0x0f0f0f0fu, (w8_b >> 4) & 0x0f0f0f0fu,
                                         q_hi[1 + k4], q_hi[5 + k4]);

        acc0 = fmaf(d0_lo * ds_lo0.x, float(zlo.x), fmaf(-m0_lo, ds_lo0.y, acc0));
        acc1 = fmaf(d0_lo * ds_lo1.x, float(zlo.y), fmaf(-m0_lo, ds_lo1.y, acc1));
        acc2 = fmaf(d8_lo * ds_lo0.x, float(zlo.z), fmaf(-m8_lo, ds_lo0.y, acc2));
        acc3 = fmaf(d8_lo * ds_lo1.x, float(zlo.w), fmaf(-m8_lo, ds_lo1.y, acc3));

        acc0 = fmaf(d0_hi * ds_hi0.x, float(zhi.x), fmaf(-m0_hi, ds_hi0.y, acc0));
        acc1 = fmaf(d0_hi * ds_hi1.x, float(zhi.y), fmaf(-m0_hi, ds_hi1.y, acc1));
        acc2 = fmaf(d8_hi * ds_hi0.x, float(zhi.z), fmaf(-m8_hi, ds_hi0.y, acc2));
        acc3 = fmaf(d8_hi * ds_hi1.x, float(zhi.w), fmaf(-m8_hi, ds_hi1.y, acc3));
    }

    __shared__ float red[8][32][4];
    muse_pdl_trigger();
    red[warp][lane][0] = acc0;
    red[warp][lane][1] = acc1;
    red[warp][lane][2] = acc2;
    red[warp][lane][3] = acc3;
    __syncthreads();
    if (warp == 0) {
        auto sum8 = [&](int c) {
            const float e = (red[0][lane][c] + red[2][lane][c]) + (red[1][lane][c] + red[3][lane][c]);
            const float o = (red[4][lane][c] + red[6][lane][c]) + (red[5][lane][c] + red[7][lane][c]);
            return e + o;
        };
        const size_t tok0 = size_t(k4 * 2);
        const size_t tok1 = tok0 + 1;
        const float v0 = sum8(0), v1 = sum8(1), v2 = sum8(2), v3 = sum8(3);
        if (w_scale_dev) {
            const float sc = w_scale_dev[expert_slot];
            if (accumulate) {
                y_base[tok0 * n_out + group]     = fmaf(sc, v0, y_base[tok0 * n_out + group]);
                y_base[tok1 * n_out + group]     = fmaf(sc, v1, y_base[tok1 * n_out + group]);
                y_base[tok0 * n_out + group + 8] = fmaf(sc, v2, y_base[tok0 * n_out + group + 8]);
                y_base[tok1 * n_out + group + 8] = fmaf(sc, v3, y_base[tok1 * n_out + group + 8]);
            } else {
                y_base[tok0 * n_out + group]     = sc * v0;
                y_base[tok1 * n_out + group]     = sc * v1;
                y_base[tok0 * n_out + group + 8] = sc * v2;
                y_base[tok1 * n_out + group + 8] = sc * v3;
            }
        } else {
            y_base[tok0 * n_out + group]     = v0;
            y_base[tok1 * n_out + group]     = v1;
            y_base[tok0 * n_out + group + 8] = v2;
            y_base[tok1 * n_out + group + 8] = v3;
        }
    }
}

// High-throughput 64x64 double-buffered SMEM-staged m16n8k32 kernel for prefill (B >= 64, n_out % 64 == 0).
// 8 warps = 4 M-warps (64 output rows) x 2 N-warps (64 tokens = 4 tiles of 8 per warp).
// Software-pipelined double buffering (11.2 KiB SMEM) overlaps next-pair Q8_1 loads with
// current-pair m16n8k32 Tensor Core math and cuts barriers in half (1 __syncthreads per pair).
__global__ void __launch_bounds__(256) mm_q4k_tc32_smem64(const uint8_t* __restrict__ weights,
                                                          const unsigned* __restrict__ rows,
                                                          float* __restrict__ out,
                                                          int nb, int n_out,
                                                          const uint8_t* __restrict__ second,
                                                          float* __restrict__ out2,
                                                          const int* __restrict__ expert_idx_dev = nullptr,
                                                          int expert_slot = 0,
                                                          size_t expert_stride_bytes = 0,
                                                          const float* __restrict__ w_scale_dev = nullptr,
                                                          bool accumulate = false) {
    const int warp = threadIdx.y;      // 0..7
    const int lane = threadIdx.x;      // 0..31
    const int tid = warp * 32 + lane;  // 0..255
    const int m_warp = warp & 3;       // 0..3 -> 64 rows
    const int n_warp = warp >> 2;      // 0..1 -> 64 tokens (32 per n_warp)
    const int group = lane >> 2;       // 0..7
    const int k4 = lane & 3;           // 0..3

    const int row0 = int(blockIdx.y) * 64 + m_warp * 16;
    const int token_cta = int(blockIdx.x) * 64;
    const int n_base = n_warp * 32;
    const size_t x_stride = size_t(nb) * 72;

    const size_t e_off = expert_idx_dev ? size_t(expert_idx_dev[expert_slot]) * expert_stride_bytes : 0;
    const uint8_t* w_base = (blockIdx.z ? second : weights) + e_off;
    float* y_base = (blockIdx.z ? out2 : out) + size_t(token_cta + n_base) * n_out + row0;

    const uint4* w_r0 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group) * nb * 9;
    const uint4* w_r8 = reinterpret_cast<const uint4*>(w_base) + size_t(row0 + group + 8) * nb * 9;

    // Double-buffered SMEM (2 stages x 5.6 KiB = 11.2 KiB total -> high occupancy on SM86 & SM120).
    __shared__ unsigned sx_q[2][2][64][9];
    __shared__ float2 sx_ds[2][2][64];

    muse_pdl_wait();

    float acc[4][4] = {};

    const int ld_tok = tid >> 2;       // 0..63
    const int ld_part = tid & 3;       // 0..3
    const int ld_lh = ld_part >> 1;    // 0 (lo) or 1 (hi)
    const int ld_half = ld_part & 1;   // 0 (words 0..3) or 1 (words 4..7)
    const int woff = ld_half * 4;
    const unsigned* x_ld_base = rows + size_t(token_cta + ld_tok) * x_stride;

    auto load_stage = [&](int stage, int b_idx, int p_idx) {
        const unsigned* qptr = x_ld_base + size_t(b_idx) * 72 + size_t(p_idx) * 18 + size_t(ld_lh) * 9;
        if (ld_half == 0) {
            sx_ds[stage][ld_lh][ld_tok] = q4_batch::detail85::halves(__ldg(qptr));
        }
        sx_q[stage][ld_lh][ld_tok][woff + 0] = __ldg(qptr + 1 + woff + 0);
        sx_q[stage][ld_lh][ld_tok][woff + 1] = __ldg(qptr + 1 + woff + 1);
        sx_q[stage][ld_lh][ld_tok][woff + 2] = __ldg(qptr + 1 + woff + 2);
        sx_q[stage][ld_lh][ld_tok][woff + 3] = __ldg(qptr + 1 + woff + 3);
    };

    // Prologue: stage (b=0, pair=0) into buffer 0.
    load_stage(0, 0, 0);
    __syncthreads();

    const int total_pairs = nb * 4;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const size_t step = size_t(b) * 9;
        const uint4* blk0 = w_r0 + step;
        const uint4* blk8 = w_r8 + step;
        const uint4 h0 = __ldg(blk0);
        const uint4 h8 = __ldg(blk8);
        const float2 dm0 = q4_batch::detail85::halves(h0.x);
        const float2 dm8 = q4_batch::detail85::halves(h8.x);

#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int iter = b * 4 + pair;
            const int cur = iter & 1;
            const int nxt = cur ^ 1;

            // Issue next pair's global->SMEM load into the idle stage BEFORE MMA math.
            if (iter + 1 < total_pairs) {
                const int b_n = (pair == 3) ? (b + 1) : b;
                const int p_n = (pair + 1) & 3;
                load_stage(nxt, b_n, p_n);
            }

            int2 u0, v0, u8, v8;
            q4_batch::detail85::unpack(h0, pair, u0, v0);
            q4_batch::detail85::unpack(h8, pair, u8, v8);

            const float d0_lo = dm0.x * float(u0.x), nm0_lo = -dm0.y * float(u0.y);
            const float d0_hi = dm0.x * float(v0.x), nm0_hi = -dm0.y * float(v0.y);
            const float d8_lo = dm8.x * float(u8.x), nm8_lo = -dm8.y * float(u8.y);
            const float d8_hi = dm8.x * float(v8.x), nm8_hi = -dm8.y * float(v8.y);

            const unsigned* qs0 = reinterpret_cast<const unsigned*>(blk0 + 1 + pair * 2);
            const unsigned* qs8 = reinterpret_cast<const unsigned*>(blk8 + 1 + pair * 2);
            const unsigned w0_a = __ldg(qs0 + k4),     w0_b = __ldg(qs0 + 4 + k4);
            const unsigned w8_a = __ldg(qs8 + k4),     w8_b = __ldg(qs8 + 4 + k4);

            const unsigned a0_lo = w0_a & 0x0f0f0f0fu;
            const unsigned a1_lo = w8_a & 0x0f0f0f0fu;
            const unsigned a2_lo = w0_b & 0x0f0f0f0fu;
            const unsigned a3_lo = w8_b & 0x0f0f0f0fu;

            const unsigned a0_hi = (w0_a >> 4) & 0x0f0f0f0fu;
            const unsigned a1_hi = (w8_a >> 4) & 0x0f0f0f0fu;
            const unsigned a2_hi = (w0_b >> 4) & 0x0f0f0f0fu;
            const unsigned a3_hi = (w8_b >> 4) & 0x0f0f0f0fu;

#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int tok_g = n_base + t * 8 + group;
                const int tok_0 = n_base + t * 8 + k4 * 2;
                const int tok_1 = tok_0 + 1;

                const float2 ds_lo0 = sx_ds[cur][0][tok_0];
                const float2 ds_lo1 = sx_ds[cur][0][tok_1];
                const float2 ds_hi0 = sx_ds[cur][1][tok_0];
                const float2 ds_hi1 = sx_ds[cur][1][tok_1];

                const int4 zlo = mma_s8_m16n8k32(a0_lo, a1_lo, a2_lo, a3_lo,
                                                 sx_q[cur][0][tok_g][k4], sx_q[cur][0][tok_g][4 + k4]);
                const int4 zhi = mma_s8_m16n8k32(a0_hi, a1_hi, a2_hi, a3_hi,
                                                 sx_q[cur][1][tok_g][k4], sx_q[cur][1][tok_g][4 + k4]);

                acc[t][0] = fmaf(d0_lo * ds_lo0.x, float(zlo.x), fmaf(nm0_lo, ds_lo0.y, acc[t][0]));
                acc[t][1] = fmaf(d0_lo * ds_lo1.x, float(zlo.y), fmaf(nm0_lo, ds_lo1.y, acc[t][1]));
                acc[t][2] = fmaf(d8_lo * ds_lo0.x, float(zlo.z), fmaf(nm8_lo, ds_lo0.y, acc[t][2]));
                acc[t][3] = fmaf(d8_lo * ds_lo1.x, float(zlo.w), fmaf(nm8_lo, ds_lo1.y, acc[t][3]));

                acc[t][0] = fmaf(d0_hi * ds_hi0.x, float(zhi.x), fmaf(nm0_hi, ds_hi0.y, acc[t][0]));
                acc[t][1] = fmaf(d0_hi * ds_hi1.x, float(zhi.y), fmaf(nm0_hi, ds_hi1.y, acc[t][1]));
                acc[t][2] = fmaf(d8_hi * ds_hi0.x, float(zhi.z), fmaf(nm8_hi, ds_hi0.y, acc[t][2]));
                acc[t][3] = fmaf(d8_hi * ds_hi1.x, float(zhi.w), fmaf(nm8_hi, ds_hi1.y, acc[t][3]));
            }

            // Single barrier per pair: makes nxt stage visible and completes cur stage reads.
            if (iter + 1 < total_pairs) __syncthreads();
        }
    }

    muse_pdl_trigger();
    if (w_scale_dev) {
        const float sc = w_scale_dev[expert_slot];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const size_t tok0 = size_t(t * 8 + k4 * 2);
            const size_t tok1 = tok0 + 1;
            if (accumulate) {
                y_base[tok0 * n_out + group]     = fmaf(sc, acc[t][0], y_base[tok0 * n_out + group]);
                y_base[tok1 * n_out + group]     = fmaf(sc, acc[t][1], y_base[tok1 * n_out + group]);
                y_base[tok0 * n_out + group + 8] = fmaf(sc, acc[t][2], y_base[tok0 * n_out + group + 8]);
                y_base[tok1 * n_out + group + 8] = fmaf(sc, acc[t][3], y_base[tok1 * n_out + group + 8]);
            } else {
                y_base[tok0 * n_out + group]     = sc * acc[t][0];
                y_base[tok1 * n_out + group]     = sc * acc[t][1];
                y_base[tok0 * n_out + group + 8] = sc * acc[t][2];
                y_base[tok1 * n_out + group + 8] = sc * acc[t][3];
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const size_t tok0 = size_t(t * 8 + k4 * 2);
            const size_t tok1 = tok0 + 1;
            y_base[tok0 * n_out + group]     = acc[t][0];
            y_base[tok1 * n_out + group]     = acc[t][1];
            y_base[tok0 * n_out + group + 8] = acc[t][2];
            y_base[tok1 * n_out + group + 8] = acc[t][3];
        }
    }
}

}  // namespace detail
#endif

inline bool launch(const void* weights, const void* rows, float* y, int n_in, int n_out,
                   int sm, cudaStream_t stream, const void* second = nullptr, float* out2 = nullptr,
                   int tiles = 1, bool use_pdl = false,
                   const int* expert_idx_dev = nullptr, int expert_slot = 0,
                   size_t expert_stride_bytes = 0,
                   const float* w_scale_dev = nullptr, bool accumulate = false) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!weights || !rows || !y || (second && !out2) ||
        (sm != 86 && sm != 120) || n_in <= 0 || n_in % 256 || n_out <= 0 || n_out % 16 ||
        ((uintptr_t) weights & 15) || ((uintptr_t) rows & 3) || ((uintptr_t) second & 15) ||
        (expert_idx_dev && (expert_stride_bytes & 15)) ||
        tiles < 1 || tiles > 32)
        return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const unsigned*>(rows);
    const auto* w2 = static_cast<const uint8_t*>(second);
    const int nb = n_in / 256;
    const bool pdl = use_pdl && sm >= 90;

    if (tiles == 1 && n_out / 16 <= 65535) {
        muse_launch(detail::mm_q4k_tc32_sk2, dim3(1, unsigned(n_out / 16), second ? 2u : 1u),
                    dim3(32, 8), 0, stream, pdl, w, x, y, nb, n_out, w2, out2,
                    expert_idx_dev, expert_slot, expert_stride_bytes, w_scale_dev, accumulate);
        return true;
    }
    if (tiles == 1) return false;
    if (tiles % 8 == 0 && n_out % 64 == 0 && n_out / 64 <= 65535) {
        muse_launch(detail::mm_q4k_tc32_smem64, dim3(unsigned(tiles / 8), unsigned(n_out / 64), second ? 2u : 1u),
                    dim3(32, 8), 0, stream, pdl, w, x, y, nb, n_out, w2, out2,
                    expert_idx_dev, expert_slot, expert_stride_bytes, w_scale_dev, accumulate);
        return true;
    }
    if (n_out % 32 != 0 || n_out / 32 > 65535) return false;
    if (tiles % 4 == 0) {
        muse_launch(detail::mm_q4k_tc32<4>, dim3(unsigned(tiles / 4), unsigned(n_out / 32), second ? 2u : 1u),
                    dim3(32, 8), 0, stream, pdl, w, x, y, nb, n_out, w2, out2,
                    expert_idx_dev, expert_slot, expert_stride_bytes, w_scale_dev, accumulate);
        return true;
    }
    if (tiles % 2 == 0) {
        muse_launch(detail::mm_q4k_tc32<2>, dim3(unsigned(tiles / 2), unsigned(n_out / 32), second ? 2u : 1u),
                    dim3(32, 8), 0, stream, pdl, w, x, y, nb, n_out, w2, out2,
                    expert_idx_dev, expert_slot, expert_stride_bytes, w_scale_dev, accumulate);
        return true;
    }
    muse_launch(detail::mm_q4k_tc32<1>, dim3(unsigned(tiles), unsigned(n_out / 32), second ? 2u : 1u),
                dim3(32, 8), 0, stream, pdl, w, x, y, nb, n_out, w2, out2,
                expert_idx_dev, expert_slot, expert_stride_bytes, w_scale_dev, accumulate);
    return true;
#else
    (void) weights; (void) rows; (void) y; (void) n_in; (void) n_out;
    (void) sm; (void) stream; (void) second; (void) out2; (void) tiles; (void) use_pdl;
    (void) expert_idx_dev; (void) expert_slot; (void) expert_stride_bytes;
    (void) w_scale_dev; (void) accumulate;
    return false;
#endif
}

}  // namespace strata::muse_glimmer::q4_tc32
