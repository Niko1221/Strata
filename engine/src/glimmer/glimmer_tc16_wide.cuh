#pragma once
// engine/src/glimmer/glimmer_tc16_wide.cuh
// High-bandwidth BM=16/32/64 (RM=1/2/4) INT8 Tensor Core verify & batched decode kernels (T <= 64)
// for Muse-Glimmer k-quant, i-quant, Q8_0, Q2_0, and NVFP4 packs (SM75..SM121, 0 spills, <= 46 KiB SMEM).
//
// Key optimizations:
//   - K-doubled 512-col (2 superblock) 128-bit cp.async.cg weight pipelines for IQ1/IQ2/IQ3/Q2_K/Q3_K/Q2_0/IQ4_XS
//     with exact in-bounds [w_lo, w_hi) guards + rare edge fixup (0 OOB, 0 L1 thrash, 2x fewer barriers).
//   - Split 32-bit SMEM codebooks s_grid[2][...] for 64-bit IQ grids (1 LDS.32, 0 64-bit bank conflicts).
//   - Transposed __half s_dx[KBLK][BN] (1 half2 LDS.32 broadcast) and bank-conflict-free s_xq[BN][528/272].
//   - Shape-aware RTX 5090 (170 SMs) grid sizing: BM=16 (RM=1) for N<=6656 at T<=16 (full SM saturation),
//     BM=32/64 (RM=2/4) for FFN/LM-head and T>16.
//   - Full Programmatic Dependent Launch (PDL, sm_90+) overlapping weight DMA & codebook staging with predecessor.
//
// Included by glimmer_tc16.cuh inside namespace strata::glimmer::tc16.

namespace wide {

// Exact fast int32 -> float conversion for |x| <= 2^22 (single IADD + FADD vs quarter-rate I2F.S32 on Blackwell).
// Max magnitude of any 32-elem int8 dot product is 32 * 127 * 127 = 516,128 << 4,194,304.
__device__ __forceinline__ float tc16_i32_to_f32(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

// Vectorized split codebook staging (8B-guaranteed uint2, runtime-guarded 16B uint4).
template <int N_U64>
__device__ __forceinline__ void stage_grid_split_u64(
    uint32_t (&s_grid)[2][N_U64], const uint64_t* src, int tid) {
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((N_U64 & 1) == 0)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < (N_U64 >> 1); i += 256) {
            const uint4 v = __ldg(src4 + i);
            const int j = i << 1;
            s_grid[0][j + 0] = v.x;
            s_grid[1][j + 0] = v.y;
            s_grid[0][j + 1] = v.z;
            s_grid[1][j + 1] = v.w;
        }
    } else {
        const uint2* src2 = reinterpret_cast<const uint2*>(src);
        for (int i = tid; i < N_U64; i += 256) {
            const uint2 v = __ldg(src2 + i);
            s_grid[0][i] = v.x;
            s_grid[1][i] = v.y;
        }
    }
}

__device__ __forceinline__ void stage_ksigns_iq2xs(uint8_t (&s_ksigns)[128], int tid) {
    if (tid < 128) {
        s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);
    }
}

template <int N_U32>
__device__ __forceinline__ void stage_u32_grid(uint32_t (&s_grid)[N_U32], const uint32_t* src, int tid) {
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((N_U32 & 3) == 0)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(s_grid);
        for (int i = tid; i < (N_U32 >> 2); i += 256) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        for (int i = tid; i < N_U32; i += 256) {
            s_grid[i] = __ldg(src + i);
        }
    }
}

template <int RM, int NTILES, int BN>
__device__ __forceinline__ void reduce_and_store_wide(
    float (&acc)[RM][NTILES][4], float (&red)[8][BN][17],
    float* y_tile, int m0, int n_out, int T_cur,
    int tid, int warp, int g, int tig) {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            red[warp][t0][g] = acc[rm][nt][0];
            red[warp][t1][g] = acc[rm][nt][1];
            red[warp][t0][8 + g] = acc[rm][nt][2];
            red[warp][t1][8 + g] = acc[rm][nt][3];
        }
        __syncthreads();
        const int m_rm = m0 + rm * 16;
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int row = m_rm + lr;
            if (row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum += red[k][tk][lr];
                y_tile[static_cast<size_t>(tk) * n_out + row] = sum;
            }
        }
    }
}

// Stage 256 cols (8 Q81Blocks / token) into slot of a multi-buffered SMEM buffer with transposed __half dx.
template <int STAGES, int BN, bool WITH_XS = false>
__device__ __forceinline__ void stage_act_k256(
    const Q81Block* xq_tile, int chunk, int slot, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[STAGES][BN][272], __half (&s_dx)[STAGES][8][BN],
    float (*s_xs)[8][BN] = nullptr) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const half2 ds = pdl::ld_act(&blk.ds);
            s_dx[slot][b][tk] = __low2half(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = pdl::ld_act(s32 + 0), x1 = pdl::ld_act(s32 + 1);
            const uint32_t x2 = pdl::ld_act(s32 + 2), x3 = pdl::ld_act(s32 + 3);
            const uint32_t x4 = pdl::ld_act(s32 + 4), x5 = pdl::ld_act(s32 + 5);
            const uint32_t x6 = pdl::ld_act(s32 + 6), x7 = pdl::ld_act(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (WITH_XS) {
                int qsum = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x7), qsum);
                s_xs[slot][b][tk] = __low2float(ds) * static_cast<float>(qsum);
            }
        } else {
            s_dx[slot][b][tk] = __float2half(0.0f);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (WITH_XS) {
                s_xs[slot][b][tk] = 0.0f;
            }
        }
    }
}

// Single-buffered 256-col activation staging (used by Q6_K cp.async slab kernel).
template <int BN>
__device__ __forceinline__ void stage_act_k256_1s(
    const Q81Block* xq_tile, int chunk, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[BN][272], __half (&s_dx)[8][BN]) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            s_dx[b][tk] = __low2half(pdl::ld_act(&blk.ds));
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(pdl::ld_act(s32 + 0), pdl::ld_act(s32 + 1), pdl::ld_act(s32 + 2), pdl::ld_act(s32 + 3));
            dst4[1] = make_uint4(pdl::ld_act(s32 + 4), pdl::ld_act(s32 + 5), pdl::ld_act(s32 + 6), pdl::ld_act(s32 + 7));
        } else {
            s_dx[b][tk] = __float2half(0.0f);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Stage BN x 16 raw Q81Block activations (576 B/token) via 16B cp.async.ca into bank-conflict-free
// 592 B-strided SMEM (148 words == 20 mod 32). Magic mul (idx * 1821) >> 16 avoids persistent loop regs.
template <int BN>
__device__ __forceinline__ void stage_act_raw592_k512(
    const uint8_t* xraw_tile, int pair, int tid, size_t xrow_bytes, int T_cur,
    uint8_t (&s_raw)[BN][592]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(BN == 16, "stage_act_raw592_k512 requires BN == 16");
    constexpr int N_IT = (BN * 36 + 255) / 256;
    const size_t poff = static_cast<size_t>(pair) * 576u;
#pragma unroll
    for (int k = 0; k < N_IT; ++k) {
        const int idx = tid + k * 256;
        if (idx < BN * 36) {
            const int tk = (idx * 1821) >> 16; // exact idx / 36 for 0 <= idx < 576
            const int seg = idx - tk * 36;
            const bool ok = (tk < T_cur);
            const unsigned sd = static_cast<unsigned>(__cvta_generic_to_shared(&s_raw[tk][seg * 16]));
            const uint8_t* gs = xraw_tile + static_cast<size_t>(ok ? tk : 0) * xrow_bytes + poff + seg * 16;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sd), "l"(gs), "r"(ok ? 16 : 0) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    (void)xraw_tile; (void)pair; (void)tid; (void)xrow_bytes; (void)T_cur; (void)s_raw;
#endif
}

// Single-buffered 512-col (16 Q81Blocks / token) activation staging with transposed __half dx
// and exact int16 sub-block sums:
//   SUM_MODE == 0: none
//   SUM_MODE == 1: int16_t xs32[16][BN]  (32-elem sums for IQ1_S)
//   SUM_MODE == 2: int16_t xs16[32][BN]  (16-elem sums for Q2_K)
//   SUM_MODE == 3: int16_t xs8[BN][64]   (8-elem sums for IQ1_M)
template <int BN, int SUM_MODE = 0>
__device__ __forceinline__ void stage_act_k512(
    const Q81Block* xq_tile, int pair, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[BN][528], __half (&s_dx)[16][BN],
    int16_t (*s_xs32)[BN] = nullptr,
    int16_t (*s_xs16)[BN] = nullptr,
    int16_t (*s_xs8)[64] = nullptr) {
    for (int idx = tid; idx < BN * 16; idx += 256) {
        const int tk = idx >> 4;
        const int b = idx & 15;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + pair * 16 + b];
            s_dx[b][tk] = __low2half(pdl::ld_act(&blk.ds));
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = pdl::ld_act(s32 + 0), x1 = pdl::ld_act(s32 + 1);
            const uint32_t x2 = pdl::ld_act(s32 + 2), x3 = pdl::ld_act(s32 + 3);
            const uint32_t x4 = pdl::ld_act(s32 + 4), x5 = pdl::ld_act(s32 + 5);
            const uint32_t x6 = pdl::ld_act(s32 + 6), x7 = pdl::ld_act(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (SUM_MODE == 1) {
                int s = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s = tc16_dp4a(0x01010101, static_cast<int>(x1), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x2), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x3), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x4), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x5), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x6), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x7), s);
                s_xs32[b][tk] = static_cast<int16_t>(s);
            } else if constexpr (SUM_MODE == 2) {
                int s0 = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x1), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x2), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x3), s0);
                int s1 = tc16_dp4a(0x01010101, static_cast<int>(x4), 0);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x5), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x6), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x7), s1);
                s_xs16[b * 2 + 0][tk] = static_cast<int16_t>(s0);
                s_xs16[b * 2 + 1][tk] = static_cast<int16_t>(s1);
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[tk][b * 4 + 0] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x1), tc16_dp4a(0x01010101, static_cast<int>(x0), 0)));
                s_xs8[tk][b * 4 + 1] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x3), tc16_dp4a(0x01010101, static_cast<int>(x2), 0)));
                s_xs8[tk][b * 4 + 2] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x5), tc16_dp4a(0x01010101, static_cast<int>(x4), 0)));
                s_xs8[tk][b * 4 + 3] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x7), tc16_dp4a(0x01010101, static_cast<int>(x6), 0)));
            }
        } else {
            s_dx[b][tk] = __float2half(0.0f);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (SUM_MODE == 1) {
                s_xs32[b][tk] = 0;
            } else if constexpr (SUM_MODE == 2) {
                s_xs16[b * 2 + 0][tk] = 0;
                s_xs16[b * 2 + 1][tk] = 0;
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[tk][b * 4 + 0] = 0;
                s_xs8[tk][b * 4 + 1] = 0;
                s_xs8[tk][b * 4 + 2] = 0;
                s_xs8[tk][b * 4 + 3] = 0;
            }
        }
    }
}

// 128-bit cp.async.cg slab loader for non-16B-aligned stage bytes (PAIR_BYTES or Q6_K 210B).
// Copies the 16B-aligned covering slab [base16, base16 + SEGS*16) with strict [w_lo, w_hi) guards.
template <int RM, int STAGE_BYTES, int SEGS, int STRIDE>
__device__ __forceinline__ void cp_async_slab_wide(
    uint8_t (&sw_slot)[RM * 16][STRIDE],
    uintptr_t w_lo, uintptr_t w_hi,
    size_t rbytes, int m0, int n_out, int stage_idx, int w_row0, int w_seg) {
    static_assert(SEGS <= 16, "cp_async_slab_wide expects SEGS <= 16");
    if (w_seg < SEGS) {
        const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool row_ok = (gr < n_out);
            const uintptr_t p_addr = w_lo + static_cast<size_t>(row_ok ? gr : 0) * rbytes + s_off;
            const uintptr_t base16 = p_addr & ~uintptr_t(15);
            const uintptr_t seg_addr = base16 + static_cast<size_t>(w_seg) * 16u;
            const bool ok16 = row_ok && (seg_addr >= w_lo) && (seg_addr + 16u <= w_hi);
            tc16_cp_async_16(&sw_slot[lr][w_seg * 16], reinterpret_cast<const void*>(seg_addr), ok16);
        }
    }
    tc16_cp_async_commit();
}

// Rare boundary fixup (runs only on first/last CTA when a 16B slab touches w_lo or w_hi).
// Called after tc16_cp_async_wait<0>() and before __syncthreads() by the same (w_row0, w_seg) owner.
template <int RM, int STAGE_BYTES, int SEGS, int STRIDE>
__device__ __forceinline__ void fixup_slab_edge(
    uint8_t (&sw_slot)[RM * 16][STRIDE],
    uintptr_t w_lo, uintptr_t w_hi,
    size_t rbytes, int m0, int n_out, int stage_idx, int w_row0, int w_seg) {
    if (w_seg < SEGS) {
        const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            if (gr < n_out) {
                const uintptr_t p_addr = w_lo + static_cast<size_t>(gr) * rbytes + s_off;
                const uintptr_t base16 = p_addr & ~uintptr_t(15);
                const uintptr_t seg_addr = base16 + static_cast<size_t>(w_seg) * 16u;
                if (seg_addr < w_lo || seg_addr + 16u > w_hi) {
                    const uintptr_t copy_lo = (seg_addr > p_addr) ? seg_addr : p_addr;
                    const uintptr_t copy_hi = (seg_addr + 16u < p_addr + STAGE_BYTES)
                                                  ? (seg_addr + 16u)
                                                  : (p_addr + STAGE_BYTES);
                    for (uintptr_t a = copy_lo; a < copy_hi; a += 2u) {
                        const uint16_t v = pdl::ld_cs_u16(reinterpret_cast<const void*>(a));
                        const size_t dst_off = static_cast<size_t>(w_seg) * 16u + static_cast<size_t>(a - seg_addr);
                        *reinterpret_cast<uint16_t*>(&sw_slot[lr][dst_off]) = v;
                    }
                }
            }
        }
    }
}

// 128-bit cp.async.cg exact loader for 16B-aligned stage bytes (112, 144, 176, 272), zero division.
template <int RM, int STAGE_BYTES, int SEGS>
__device__ __forceinline__ void cp_async_exact_wide(
    uint8_t (&sw_slot)[RM * 16][STAGE_BYTES],
    const uint8_t* weights, size_t rbytes, int m0, int n_out,
    int stage_idx, int tid) {
    static_assert(SEGS * 16 == STAGE_BYTES && SEGS <= 17, "exact 16B stages <= 17 segs");
    const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    if constexpr (SEGS <= 16) {
        if (w_seg < SEGS) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + static_cast<size_t>(w_seg) * 16u;
                tc16_cp_async_16(&sw_slot[lr][w_seg * 16], src, ok);
            }
        }
    } else {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool ok = (gr < n_out);
            const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + static_cast<size_t>(w_seg) * 16u;
            tc16_cp_async_16(&sw_slot[lr][w_seg * 16], src, ok);
        }
        if (tid < RM * 16) {
            const int gr = m0 + tid;
            const bool ok = (gr < n_out);
            const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + 256u;
            tc16_cp_async_16(&sw_slot[tid][256], src, ok);
        }
    }
    tc16_cp_async_commit();
}

// ============================================================================
// 1. Q4_K (12, 144B): 3-stage cp.async.cg single-barrier ring, BM=16/32/64
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_3stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q4k_wide_3stage SMEM <= 48 KiB");

    if (chunks > 0) cp_async_exact_wide<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_exact_wide<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (chunks > 1) stage_act_k256<3, BN, true>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_exact_wide<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 1b. Q4_K (12) Split-K (3-stage cp.async.cg, BM=16/32/64, blockIdx.z T-tiling)
// ============================================================================
__device__ __forceinline__ void decode_k4_scale_min_u32(
    uint32_t sc0, uint32_t sc1, uint32_t sc2, int b, float& s, float& m) {
    const uint32_t sh = static_cast<uint32_t>(b & 3) * 8u;
    if (b < 4) {
        s = static_cast<float>((sc0 >> sh) & 63u);
        m = static_cast<float>((sc1 >> sh) & 63u);
    } else {
        const uint32_t b2 = (sc2 >> sh) & 0xFFu;
        s = static_cast<float>((b2 & 0x0Fu) | (((sc0 >> (sh + 6u)) & 0x03u) << 4));
        m = static_cast<float>((b2 >> 4) | (((sc1 >> (sh + 6u)) & 0x03u) << 4));
    }
}

template <int RM>
__device__ __forceinline__ void cp_async_q4k_gm_wide(
    uint4 (&smeta_slot)[RM * 16], uint4 (&sqs_slot)[RM * 16][8],
    const uint8_t* weights, size_t rbytes, int m0, int n_out,
    int chunk, int tid) {
    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    if (w_seg < 9) {
        const size_t c_off = static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool ok = (gr < n_out);
            const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + c_off;
            void* dst = (w_seg == 0)
                            ? static_cast<void*>(&smeta_slot[lr])
                            : static_cast<void*>(&sqs_slot[lr][(w_seg - 1) ^ (lr & 7)]);
            tc16_cp_async_16(dst, src, ok);
        }
    }
    tc16_cp_async_commit();
}

// Opt-in 0-ULP Q4_K group-major metadata split + XOR-swizzled sqs (3-stage cp.async.cg, BM=16/32/64).
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_3stage_gm(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint4 smeta[3][BM];
    __shared__ alignas(16) uint4 sqs[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(smeta) + sizeof(sqs) + sizeof(u) <= 49152u, "k_tc16_q4k_wide_3stage_gm SMEM <= 48 KiB");

    if (chunks > 0) cp_async_q4k_gm_wide<RM>(smeta[0], sqs[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_q4k_gm_wide<RM>(smeta[1], sqs[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (chunks > 1) stage_act_k256<3, BN, true>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_q4k_gm_wide<RM>(smeta[nslot], sqs[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            const int r0 = m0 + lr0, r1 = m0 + lr1;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint4 m0v = v0 ? smeta[slot][lr0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 m1v = v1 ? smeta[slot][lr1] : make_uint4(0u, 0u, 0u, 0u);
            half2 dm0, dm1;
            memcpy(&dm0, &m0v.x, sizeof(dm0));
            memcpy(&dm1, &m1v.x, sizeof(dm1));
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
            if (v1) decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_lo])[tig] : 0u;
            const uint32_t raw0_hi = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_hi])[tig] : 0u;
            const uint32_t raw1_lo = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_lo])[tig] : 0u;
            const uint32_t raw1_hi = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_hi])[tig] : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_splitk_s1_gm(
    const uint8_t* __restrict__ weights, const Q81Block* xq,
    float* part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.z) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const dst_y = part + (static_cast<size_t>(sk) * T + t_base) * n_out;

    if (c0 >= c1) {
        pdl::wait();
        pdl::trigger();
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T_cur * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint4 smeta[3][BM];
    __shared__ alignas(16) uint4 sqs[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(smeta) + sizeof(sqs) + sizeof(u) <= 49152u, "k_tc16_q4k_wide_splitk_s1_gm SMEM <= 48 KiB");

    cp_async_q4k_gm_wide<RM>(smeta[0], sqs[0], weights, rbytes, m0, n_out, c0, tid);
    if (c0 + 1 < c1) cp_async_q4k_gm_wide<RM>(smeta[1], sqs[1], weights, rbytes, m0, n_out, c0 + 1, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k256<3, BN, true>(xq_tile, c0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (c0 + 1 < c1) stage_act_k256<3, BN, true>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_q4k_gm_wide<RM>(smeta[nslot], sqs[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            const int r0 = m0 + lr0, r1 = m0 + lr1;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint4 m0v = v0 ? smeta[slot][lr0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 m1v = v1 ? smeta[slot][lr1] : make_uint4(0u, 0u, 0u, 0u);
            half2 dm0, dm1;
            memcpy(&dm0, &m0v.x, sizeof(dm0));
            memcpy(&dm1, &m1v.x, sizeof(dm1));
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
            if (v1) decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_lo])[tig] : 0u;
            const uint32_t raw0_hi = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_hi])[tig] : 0u;
            const uint32_t raw1_lo = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_lo])[tig] : 0u;
            const uint32_t raw1_hi = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_hi])[tig] : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* xq,
    float* part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.z) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const dst_y = part + (static_cast<size_t>(sk) * T + t_base) * n_out;

    if (c0 >= c1) {
        pdl::wait();
        pdl::trigger();
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T_cur * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q4k_wide_splitk_s1 SMEM <= 48 KiB");

    cp_async_exact_wide<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, c0, tid);
    if (c0 + 1 < c1) cp_async_exact_wide<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, c0 + 1, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k256<3, BN, true>(xq_tile, c0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (c0 + 1 < c1) stage_act_k256<3, BN, true>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_exact_wide<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

template <int UNUSED = 0>
__global__ void __launch_bounds__(256) k_tc16_splitk_reduce_f4(
    const float* part, float* y,
    int n_out, int T, int num_splits) {
    pdl::wait();
    pdl::trigger();
    const int n4 = n_out >> 2;
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tot4 = T * n4;
    if (idx4 >= tot4) return;
    const float4* p4 = reinterpret_cast<const float4*>(part) + idx4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sk = 0; sk < num_splits; ++sk) {
        const float4 v = pdl::ld_act(p4 + static_cast<size_t>(sk) * tot4);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    reinterpret_cast<float4*>(y)[idx4] = sum;
}

// ============================================================================
// 2. IQ3_XXS (18, 98B) / IQ3_S (21, 110B): K=512 cp.async.cg slab, BM=16/32/64
// ============================================================================
template <int QTYPE, int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq3_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    static_assert(QTYPE == 18 || QTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (USE_RAW592 || NTILES != 1) ? 1 : 2;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = (QTYPE == 18) ? 98 : 110;
    constexpr int PAIR_BYTES = CHUNK_BYTES * 2;
    constexpr int SEGS = (QTYPE == 18) ? 13 : 15;
    constexpr int STRIDE = (QTYPE == 18) ? 208 : 240;
    constexpr int GRID_U32 = (QTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_tc16_iq3_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (QTYPE == 18) {
        stage_u32_grid<256>(s_grid, strata::nemochonk::iq::c_iq3xxs_grid, tid);
        stage_ksigns_iq2xs(s_ksigns, tid);
    } else {
        stage_u32_grid<512>(s_grid, strata::nemochonk::iq::c_iq3s_grid, tid);
    }
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][boff + 4 + tig * 4]);
                        b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][boff + 4 + 16 + tig * 4]);
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if constexpr (QTYPE == 18) {
                    const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                    const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                    const uint32_t aux0 = v0 ? ((hf == 0) ? smem_u32_m2(blk0 + 66 + 4 * b) : smem_u32_a4(blk0 + 66 + 4 * b)) : 0u;
                    const uint32_t aux1 = v1 ? ((hf == 0) ? smem_u32_m2(blk1 + 66 + 4 * b) : smem_u32_a4(blk1 + 66 + 4 * b)) : 0u;
                    dw0 = v0 ? (d0_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux0 >> 28) + 1u))) : 0.0f;
                    dw1 = v1 ? (d1_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux1 >> 28) + 1u))) : 0.0f;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                              s_ksigns[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                              s_ksigns[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                } else {
                    const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
                    const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
                    const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(ls0));
                    dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(ls1));
                    const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                    const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                              blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                              blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                              blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                              blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 3. IQ2_S (22, 82B): K=512 cp.async.cg slab + split SMEM s_grid[2][1024] (NTILES<=4) + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq2s_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = 1;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    constexpr bool USE_SMEM_GRID = (NTILES <= 4);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 82;
    constexpr int PAIR_BYTES = 164;
    constexpr int SEGS = 11;
    constexpr int STRIDE = 176;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][USE_SMEM_GRID ? 1024 : 1];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "k_tc16_iq2s_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (USE_SMEM_GRID) {
        stage_grid_split_u64<1024>(s_grid, strata::nemochonk::iq::c_iq2s_grid, tid);
    }
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const g_half = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2s_grid) + half_w;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
            float d0_r[RM], d1_r[RM];
            uint8_t scb0_r[RM], scb1_r[RM], qh0_r[RM], qh1_r[RM];
            uint8_t off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                d0_r[rm] = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                d1_r[rm] = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                scb0_r[rm] = v0 ? blk0[74 + b] : 0u;
                scb1_r[rm] = v1 ? blk1[74 + b] : 0u;
                qh0_r[rm] = v0 ? blk0[66 + b] : 0u;
                qh1_r[rm] = v1 ? blk1[66 + b] : 0u;
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const int l = h16 * 2 + l_lo;
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        if constexpr (USE_RAW592) {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][b_act * 36 + 4 + h16 * 16 + tig * 4]);
                        } else {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                        }
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = v0 ? (d0_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb0_r[rm] >> 4) : (scb0_r[rm] & 0xFu)))) : 0.0f;
                    const float dw1 = v1 ? (d1_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb1_r[rm] >> 4) : (scb1_r[rm] & 0xFu)))) : 0.0f;
                    const uint32_t i0 = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh0_r[rm] >> (2 * l)) & 3u) << 8)) : 0u;
                    const uint32_t i1 = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh1_r[rm] >> (2 * l)) & 3u) << 8)) : 0u;
                    const uint32_t g0 = v0 ? (USE_SMEM_GRID ? my_grid[i0] : __ldg(g_half + (i0 << 1))) : 0u;
                    const uint32_t g1 = v1 ? (USE_SMEM_GRID ? my_grid[i1] : __ldg(g_half + (i1 << 1))) : 0u;
                    const uint8_t sb0 = v0 ? blk0[34 + 4 * b + l] : 0u;
                    const uint8_t sb1 = v1 ? blk1[34 + 4 * b + l] : 0u;
                    const uint32_t a0 = v0 ? apply_sign_nib4(g0, half_w ? (sb0 >> 4) : (sb0 & 0xFu)) : 0u;
                    const uint32_t a1 = v1 ? apply_sign_nib4(g1, half_w ? (sb1 >> 4) : (sb1 & 0xFu)) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 4. IQ2_XS (17, 74B): K=512 cp.async.cg slab + split SMEM s_grid[2][512] + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq2xs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (!USE_RAW592 && NTILES <= 2) ? 2 : 1;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 74;
    constexpr int PAIR_BYTES = 148;
    constexpr int SEGS = 10;
    constexpr int STRIDE = 176;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][512];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_tc16_iq2xs_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    stage_grid_split_u64<512>(s_grid, strata::nemochonk::iq::c_iq2xs_grid, tid);
    stage_ksigns_iq2xs(s_ksigns, tid);
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
            float d0_r[RM], d1_r[RM];
            uint8_t scb0_r[RM], scb1_r[RM], off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                d0_r[rm] = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                d1_r[rm] = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                scb0_r[rm] = v0 ? blk0[66 + b] : 0u;
                scb1_r[rm] = v1 ? blk1[66 + b] : 0u;
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const int l = h16 * 2 + l_lo;
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        if constexpr (USE_RAW592) {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][b_act * 36 + 4 + h16 * 16 + tig * 4]);
                        } else {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                        }
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = v0 ? (d0_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb0_r[rm] >> 4) : (scb0_r[rm] & 0xFu)))) : 0.0f;
                    const float dw1 = v1 ? (d1_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb1_r[rm] >> 4) : (scb1_r[rm] & 0xFu)))) : 0.0f;
                    const uint16_t q0 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l) * 2) : 0u;
                    const uint16_t q1 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l) * 2) : 0u;
                    const uint32_t g0 = v0 ? my_grid[q0 & 511u] : 0u;
                    const uint32_t g1 = v1 ? my_grid[q1 & 511u] : 0u;
                    const uint8_t s0 = v0 ? s_ksigns[q0 >> 9] : 0u;
                    const uint8_t s1 = v1 ? s_ksigns[q1 >> 9] : 0u;
                    const uint32_t a0 = v0 ? apply_sign_nib4(g0, half_w ? (s0 >> 4) : (s0 & 0xFu)) : 0u;
                    const uint32_t a1 = v1 ? apply_sign_nib4(g1, half_w ? (s1 >> 4) : (s1 & 0xFu)) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 5. Q2_K (10, 84B): K=512 cp.async.cg slab + scale-folded m16n8k32 + 1-barrier DB act
//    Exact int8 folding: q in [0..3], sc in [0..15] => q*sc in [0..45] < 128 (0 carry, 2x fewer MMAs!).
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_q2k_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 84;
    constexpr int PAIR_BYTES = 168;
    constexpr int SEGS = 12;
    constexpr int STRIDE = 208;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs16[ACT_STAGES][32][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q2k_wide SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 2>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, u.act.xs16[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 2>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot], nullptr, u.act.xs16[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            int32_t s0l_h[HOIST_N], s0h_h[HOIST_N], s1l_h[HOIST_N], s1h_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                    s0l_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0]);
                    s1l_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0 + 1]);
                    s0h_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0]);
                    s1h_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0 + 1]);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0 = __low2float(dm0), dm_0 = __high2float(dm0);
                const float d1 = __low2float(dm1), dm_1 = __high2float(dm1);
                const uint16_t sc16_0 = v0 ? smem_u16_a2(blk0 + 2 * b) : 0u;
                const uint16_t sc16_1 = v1 ? smem_u16_a2(blk1 + 2 * b) : 0u;
                const uint32_t sc0_lo = sc16_0 & 0xFu, mn0_lo = (sc16_0 >> 4) & 0xFu;
                const uint32_t sc0_hi = (sc16_0 >> 8) & 0xFu, mn0_hi = (sc16_0 >> 12) & 0xFu;
                const uint32_t sc1_lo = sc16_1 & 0xFu, mn1_lo = (sc16_1 >> 4) & 0xFu;
                const uint32_t sc1_hi = (sc16_1 >> 8) & 0xFu, mn1_hi = (sc16_1 >> 12) & 0xFu;
                const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + 16 + tig * 4) : 0u;
                const uint32_t a0 = ((raw0_lo >> shift) & 0x03030303u) * sc0_lo;
                const uint32_t a2 = ((raw0_hi >> shift) & 0x03030303u) * sc0_hi;
                const uint32_t a1 = ((raw1_lo >> shift) & 0x03030303u) * sc1_lo;
                const uint32_t a3 = ((raw1_hi >> shift) & 0x03030303u) * sc1_hi;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    int32_t s0l, s0h, s1l, s1h;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        s0l = s0l_h[nt]; s0h = s0h_h[nt];
                        s1l = s1l_h[nt]; s1h = s1h_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        s0l = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0]);
                        s1l = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0 + 1]);
                        s0h = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0]);
                        s1h = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0 + 1]);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    const int32_t m00 = static_cast<int32_t>(mn0_lo) * s0l + static_cast<int32_t>(mn0_hi) * s0h;
                    const int32_t m01 = static_cast<int32_t>(mn0_lo) * s1l + static_cast<int32_t>(mn0_hi) * s1h;
                    const int32_t m10 = static_cast<int32_t>(mn1_lo) * s0l + static_cast<int32_t>(mn1_hi) * s0h;
                    const int32_t m11 = static_cast<int32_t>(mn1_lo) * s1l + static_cast<int32_t>(mn1_hi) * s1h;
                    acc[rm][nt][0] = fmaf(dx0_v, fmaf(d0, tc16_i32_to_f32(d[0]), -dm_0 * tc16_i32_to_f32(m00)), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dx1_v, fmaf(d0, tc16_i32_to_f32(d[1]), -dm_0 * tc16_i32_to_f32(m01)), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dx0_v, fmaf(d1, tc16_i32_to_f32(d[2]), -dm_1 * tc16_i32_to_f32(m10)), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dx1_v, fmaf(d1, tc16_i32_to_f32(d[3]), -dm_1 * tc16_i32_to_f32(m11)), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 2>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, u.act.xs16[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 6. Q3_K (11, 110B): K=512 cp.async.cg slab + hoisted scales + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_q3k_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 110;
    constexpr int PAIR_BYTES = 220;
    constexpr int SEGS = 15;
    constexpr int STRIDE = 240;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q3k_wide SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, s = b & 3;
    const uint32_t hshift = static_cast<uint32_t>(4 * n + s);
    const int t_sc0 = 8 * n + 2 * s;
    auto q3k_sc_pair = [](const uint8_t* p, int t0, float d_all, float& dw_lo, float& dw_hi) {
        const uint16_t lo_pair = smem_u16_a2(p + 96 + (t0 & 7));
        const uint16_t hi_pair = smem_u16_a2(p + 104 + (t0 & 3));
        const int sb_lo0 = lo_pair & 0xFF, sb_lo1 = lo_pair >> 8;
        const int sb_hi0 = hi_pair & 0xFF, sb_hi1 = hi_pair >> 8;
        const int lo4_0 = (t0 < 8) ? (sb_lo0 & 15) : (sb_lo0 >> 4);
        const int lo4_1 = (t0 < 8) ? (sb_lo1 & 15) : (sb_lo1 >> 4);
        const int hsh = 2 * (t0 >> 2);
        const int hi2_0 = (sb_hi0 >> hsh) & 3;
        const int hi2_1 = (sb_hi1 >> hsh) & 3;
        dw_lo = d_all * tc16_i32_to_f32((lo4_0 | (hi2_0 << 4)) - 32);
        dw_hi = d_all * tc16_i32_to_f32((lo4_1 | (hi2_1 << 4)) - 32);
    };

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
            float dw0_r[RM][2], dw1_r[RM][2];
            uint8_t off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                if (v0) {
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    q3k_sc_pair(blk0, t_sc0, smem_f16_a2(blk0 + 108), dw0_r[rm][0], dw0_r[rm][1]);
                } else {
                    dw0_r[rm][0] = 0.0f; dw0_r[rm][1] = 0.0f;
                }
                if (v1) {
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    q3k_sc_pair(blk1, t_sc0, smem_f16_a2(blk1 + 108), dw1_r[rm][0], dw1_r[rm][1]);
                } else {
                    dw1_r[rm][0] = 0.0f; dw1_r[rm][1] = 0.0f;
                }
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = dw0_r[rm][h16];
                    const float dw1 = dw1_r[rm][h16];
                    const uint32_t hmw0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 16 * h16 + tig * 4) : smem_u32_m2(blk0 + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t qsw0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 32 + 32 * n + 16 * h16 + tig * 4) : smem_u32_m2(blk0 + 32 + 32 * n + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t hmw1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 16 * h16 + tig * 4) : smem_u32_m2(blk1 + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t qsw1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 32 + 32 * n + 16 * h16 + tig * 4) : smem_u32_m2(blk1 + 32 + 32 * n + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t a0 = ((qsw0 >> (2 * s)) & 0x03030303u) | (((~((hmw0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1 = ((qsw1 >> (2 * s)) & 0x03030303u) | (((~((hmw1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 7. IQ2_XXS (16, 66B): K=512 cp.async.cg slab + split u32 s_grid[2][256] + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_iq2xxs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 66;
    constexpr int PAIR_BYTES = 132;
    constexpr int SEGS = 9;
    constexpr int STRIDE = 144;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][256];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_tc16_iq2xxs_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    stage_grid_split_u64<256>(s_grid, strata::nemochonk::iq::c_iq2xxs_grid, tid);
    stage_ksigns_iq2xs(s_ksigns, tid);
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll 1
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0_0 = v0 ? ((hf == 0) ? smem_u32_m2(blk0 + 2 + b * 8) : smem_u32_a4(blk0 + 2 + b * 8)) : 0u;
                const uint32_t aux1_0 = v0 ? ((hf == 0) ? smem_u32_m2(blk0 + 6 + b * 8) : smem_u32_a4(blk0 + 6 + b * 8)) : 0u;
                const uint32_t aux0_1 = v1 ? ((hf == 0) ? smem_u32_m2(blk1 + 2 + b * 8) : smem_u32_a4(blk1 + 2 + b * 8)) : 0u;
                const uint32_t aux1_1 = v1 ? ((hf == 0) ? smem_u32_m2(blk1 + 6 + b * 8) : smem_u32_a4(blk1 + 6 + b * 8)) : 0u;
                const float dw0 = v0 ? (d0_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_0 >> 28)))) : 0.0f;
                const float dw1 = v1 ? (d1_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_1 >> 28)))) : 0.0f;
                const uint32_t g0l = v0 ? my_grid[(aux0_0 >> (8 * l_lo)) & 0xFFu] : 0u;
                const uint32_t g0h = v0 ? my_grid[(aux0_0 >> (8 * l_hi)) & 0xFFu] : 0u;
                const uint32_t g1l = v1 ? my_grid[(aux0_1 >> (8 * l_lo)) & 0xFFu] : 0u;
                const uint32_t g1h = v1 ? my_grid[(aux0_1 >> (8 * l_hi)) & 0xFFu] : 0u;
                const uint8_t s0l = v0 ? s_ksigns[(aux1_0 >> (7 * l_lo)) & 127u] : 0u;
                const uint8_t s0h = v0 ? s_ksigns[(aux1_0 >> (7 * l_hi)) & 127u] : 0u;
                const uint8_t s1l = v1 ? s_ksigns[(aux1_1 >> (7 * l_lo)) & 127u] : 0u;
                const uint8_t s1h = v1 ? s_ksigns[(aux1_1 >> (7 * l_hi)) & 127u] : 0u;
                const uint32_t a0 = v0 ? apply_sign_nib4(g0l, half_w ? (s0l >> 4) : (s0l & 0xFu)) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(g0h, half_w ? (s0h >> 4) : (s0h & 0xFu)) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(g1l, half_w ? (s1l >> 4) : (s1l & 0xFu)) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(g1h, half_w ? (s1h >> 4) : (s1h & 0xFu)) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 8. Q2_0 (42, 72B): K=512 exact 16B cp.async.cg (144B) + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_q2_0_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 72;
    constexpr int PAIR_BYTES = 144;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q2_0_wide SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    cp_async_exact_wide<RM, PAIR_BYTES, 9>(sw[0], weights, rbytes, m0, n_out, p_beg, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, q2_off = (b >> 1) * 18, q2_byte_off = (b & 1) * 8;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_exact_wide<RM, PAIR_BYTES, 9>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + hf * CHUNK_BYTES + q2_off;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + hf * CHUNK_BYTES + q2_off;
                const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + tig]) : 0u;
                const uint32_t a2 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + 4 + tig]) : 0u;
                const uint32_t a1 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + tig]) : 0u;
                const uint32_t a3 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + 4 + tig]) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 9. IQ4_XS (23, 136B): K=512 exact 16B cp.async.cg (272B) + 1-barrier DB act
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_iq4xs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2 && RM <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 136;
    constexpr int PAIR_BYTES = 272;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_iq4xs_wide SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    cp_async_exact_wide<RM, PAIR_BYTES, 17>(sw[0], weights, rbytes, m0, n_out, p_beg, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_exact_wide<RM, PAIR_BYTES, 17>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + hf * CHUNK_BYTES;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (v0) {
                    const uint16_t sh = smem_u16_a2(blk0 + 2);
                    const uint8_t sl = blk0[4 + (b >> 1)];
                    const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                    dw0 = smem_f16_a2(blk0) * tc16_i32_to_f32(ls - 32);
                }
                if (v1) {
                    const uint16_t sh = smem_u16_a2(blk1 + 2);
                    const uint8_t sl = blk1[4 + (b >> 1)];
                    const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                    dw1 = smem_f16_a2(blk1) * tc16_i32_to_f32(ls - 32);
                }
                const uint32_t raw0 = v0 ? smem_u32_a4(blk0 + 8 + b * 16 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_u32_a4(blk1 + 8 + b * 16 + tig * 4) : 0u;
                const uint32_t a0 = v0 ? unpack_iq4nl_4(raw0, false) : 0u;
                const uint32_t a2 = v0 ? unpack_iq4nl_4(raw0, true) : 0u;
                const uint32_t a1 = v1 ? unpack_iq4nl_4(raw1, false) : 0u;
                const uint32_t a3 = v1 ? unpack_iq4nl_4(raw1, true) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 10. Q5_K (13, 176B): Wide BM=16/32/64, 2-stage cp.async.cg, m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q5k_wide_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            alignas(16) __half dx[2][8][BN];
            alignas(16) float xs[2][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q5k_wide_cpasync SMEM <= 48 KiB");

    cp_async_exact_wide<RM, 176, 11>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_exact_wide<RM, 176, 11>(sw[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k256<2, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (chunks > 1) stage_act_k256<2, BN, true>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();

        const int slot = chunk & 1;
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 48 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 48 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t qh0_lo = v0 ? smem_u32_a4(blk0 + 16 + tig * 4) : 0u;
            const uint32_t qh0_hi = v0 ? smem_u32_a4(blk0 + 16 + 16 + tig * 4) : 0u;
            const uint32_t qh1_lo = v1 ? smem_u32_a4(blk1 + 16 + tig * 4) : 0u;
            const uint32_t qh1_hi = v1 ? smem_u32_a4(blk1 + 16 + 16 + tig * 4) : 0u;
            const uint32_t a0 = (hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu)) | (((qh0_lo >> b) & 0x01010101u) << 4);
            const uint32_t a2 = (hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu)) | (((qh0_hi >> b) & 0x01010101u) << 4);
            const uint32_t a1 = (hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu)) | (((qh1_lo >> b) & 0x01010101u) << 4);
            const uint32_t a3 = (hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu)) | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            cp_async_exact_wide<RM, 176, 11>(sw[slot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<2, BN, true>(xq_tile, chunk + 2, slot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 11. Q6_K (14, 210B): Wide BM=16/32/64, 128-bit cp.async.cg slab (224B/240B)
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q6k_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 210;
    constexpr int SEGS = 14;
    constexpr int STRIDE = 240;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][272];
            alignas(16) __half dx[8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q6k_wide SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    cp_async_slab_wide<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k256_1s<BN>(xq_tile, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, q_id = b & 3;
    const int ql_base = 64 * n + ((q_id & 1) ? 32 : 0);
    const bool ql_hi = (q_id >= 2);
    const int qh_base = 128 + 32 * n;
    const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
    const int sc_base = 192 + 8 * n + 2 * q_id;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            cp_async_slab_wide<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, chunk + 1, w_row0, w_seg);
        }
        const size_t c_off = static_cast<size_t>(chunk) * CHUNK_BYTES;
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            uint32_t b0_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b * 32 + h16 * 16 + tig * 4]);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r0) * rbytes + c_off) & 15u) : 0u;
                const uint32_t off1 = v1 ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r1) * rbytes + c_off) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
                const float dw0 = v0 ? (smem_f16_a2(blk0 + 208) * static_cast<float>(static_cast<int8_t>(blk0[sc_base + h16]))) : 0.0f;
                const float dw1 = v1 ? (smem_f16_a2(blk1 + 208) * static_cast<float>(static_cast<int8_t>(blk1[sc_base + h16]))) : 0.0f;
                const uint32_t ql0 = v0 ? smem_u32_a2(blk0 + ql_base + 16 * h16 + tig * 4) : 0u;
                const uint32_t qh0 = v0 ? smem_u32_a2(blk0 + qh_base + 16 * h16 + tig * 4) : 0u;
                const uint32_t ql1 = v1 ? smem_u32_a2(blk1 + ql_base + 16 * h16 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? smem_u32_a2(blk1 + qh_base + 16 * h16 + tig * 4) : 0u;
                const uint32_t u6_0 = (ql_hi ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u6_1 = (ql_hi ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
                const uint32_t a0 = v0 ? bias32_bytes(u6_0) : 0u;
                const uint32_t a1 = v1 ? bias32_bytes(u6_1) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b * 32 + h16 * 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[b][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (chunk + 1 < chunks) {
            __syncthreads();
            stage_act_k256_1s<BN>(xq_tile, chunk + 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, chunk + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 12. Q8_0 (8, 272B): Wide BM=16/32/64, 2-stage zero-div cp.async.cg, m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q8_0_wide_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 272;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            alignas(16) __half dx[2][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q8_0_wide_cpasync SMEM <= 48 KiB");

    cp_async_exact_wide<RM, 272, 17>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_exact_wide<RM, 272, 17>(sw[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k256<2, BN, false>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    if (chunks > 1) stage_act_k256<2, BN, false>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);

    float acc[RM][NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();

        const int slot = chunk & 1;
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + b * 34;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + b * 34;
            const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
            const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? smem_u32_a2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? smem_u32_a2(blk0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? smem_u32_a2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? smem_u32_a2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            cp_async_exact_wide<RM, 272, 17>(sw[slot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<2, BN, false>(xq_tile, chunk + 2, slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 13. IQ1_S (19, 50B): K=512 cp.async.cg slab + SMEM s_grid[2048] + 1-barrier DB act + Split-K
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_iq1s_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = 1;
    constexpr bool USE_SMEM_GRID = (NTILES <= 4);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 50;
    constexpr int PAIR_BYTES = 100;
    constexpr int SEGS = 7;
    constexpr int STRIDE = 112;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[USE_SMEM_GRID ? 2048 : 1];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs32[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "k_tc16_iq1s_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (USE_SMEM_GRID) {
        stage_u32_grid<2048>(s_grid, strata::nemochonk::iq::dev::iq1s_grid_gpu, tid);
    }
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }
    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 1>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], u.act.xs32[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 1>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot], u.act.xs32[next_slot]);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            float s0_h[HOIST_N], s1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                    s0_h[nt] = tc16_i32_to_f32(u.act.xs32[act_slot][b_act][t0]) * 0.125f;
                    s1_h[nt] = tc16_i32_to_f32(u.act.xs32[act_slot][b_act][t0 + 1]) * 0.125f;
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const uint16_t qhv0 = v0 ? smem_u16_a2(blk0 + 34 + b * 2) : 0u;
                const uint16_t qhv1 = v1 ? smem_u16_a2(blk1 + 34 + b * 2) : 0u;
                const float dl0 = v0 ? (smem_f16_a2(blk0) * tc16_i32_to_f32(static_cast<int32_t>(2u * ((qhv0 >> 12) & 7u) + 1u))) : 0.0f;
                const float dl1 = v1 ? (smem_f16_a2(blk1) * tc16_i32_to_f32(static_cast<int32_t>(2u * ((qhv1 >> 12) & 7u) + 1u))) : 0.0f;
                const bool neg0 = (qhv0 & 0x8000u) != 0u;
                const bool neg1 = (qhv1 & 0x8000u) != 0u;
                const uint32_t i0l = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_lo)) & 7u) << 8)) : 0u;
                const uint32_t i0h = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_hi)) & 7u) << 8)) : 0u;
                const uint32_t i1l = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_lo)) & 7u) << 8)) : 0u;
                const uint32_t i1h = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_hi)) & 7u) << 8)) : 0u;
                const uint32_t g0l = v0 ? (USE_SMEM_GRID ? s_grid[i0l] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i0l])) : 0u;
                const uint32_t g0h = v0 ? (USE_SMEM_GRID ? s_grid[i0h] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i0h])) : 0u;
                const uint32_t g1l = v1 ? (USE_SMEM_GRID ? s_grid[i1l] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i1l])) : 0u;
                const uint32_t g1h = v1 ? (USE_SMEM_GRID ? s_grid[i1h] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i1h])) : 0u;
                const uint32_t a0 = v0 ? __vsub4((half_w ? (g0l >> 4) : g0l) & 0x0F0F0F0Fu, 0x01010101u) : 0u;
                const uint32_t a2 = v0 ? __vsub4((half_w ? (g0h >> 4) : g0h) & 0x0F0F0F0Fu, 0x01010101u) : 0u;
                const uint32_t a1 = v1 ? __vsub4((half_w ? (g1l >> 4) : g1l) & 0x0F0F0F0Fu, 0x01010101u) : 0u;
                const uint32_t a3 = v1 ? __vsub4((half_w ? (g1h >> 4) : g1h) & 0x0F0F0F0Fu, 0x01010101u) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v, s0_v, s1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        s0_v = s0_h[nt]; s1_v = s1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        s0_v = tc16_i32_to_f32(u.act.xs32[act_slot][b_act][t0]) * 0.125f;
                        s1_v = tc16_i32_to_f32(u.act.xs32[act_slot][b_act][t0 + 1]) * 0.125f;
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    const float d0_s = neg0 ? -s0_v : s0_v;
                    const float d1_s = neg0 ? -s1_v : s1_v;
                    const float d2_s = neg1 ? -s0_v : s0_v;
                    const float d3_s = neg1 ? -s1_v : s1_v;
                    acc[rm][nt][0] = fmaf(dl0 * dx0_v, tc16_i32_to_f32(d[0]) + d0_s, acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dl0 * dx1_v, tc16_i32_to_f32(d[1]) + d1_s, acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dl1 * dx0_v, tc16_i32_to_f32(d[2]) + d2_s, acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dl1 * dx1_v, tc16_i32_to_f32(d[3]) + d3_s, acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 1>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], u.act.xs32[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 14. IQ1_M (29, 56B): K=512 exact 16B cp.async.cg (112B) + SMEM s_grid[2048] + scale-folded m16n8k32
//     Exact int8 folding: w in {-1,0,+1}, mul=(2*sc+1) in {1..15} => w*mul in [-15..+15] (2x fewer MMAs!).
// ============================================================================
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_iq1m_wide(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = 1;
    constexpr bool USE_SMEM_GRID = (NTILES <= 4);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 56;
    constexpr int PAIR_BYTES = 112;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ alignas(16) uint32_t s_grid[USE_SMEM_GRID ? 2048 : 1];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs8[ACT_STAGES][BN][64];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "k_tc16_iq1m_wide SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    if constexpr (USE_SMEM_GRID) {
        stage_u32_grid<2048>(s_grid, strata::nemochonk::iq::dev::iq1s_grid_gpu, tid);
    }
    cp_async_exact_wide<RM, PAIR_BYTES, 7>(sw[0], weights, rbytes, m0, n_out, p_beg, tid);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 3>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, nullptr, u.act.xs8[0]);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t qhb_sh = (l_lo & 1) ? 4u : 8u;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            cp_async_exact_wide<RM, PAIR_BYTES, 7>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 3>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot], nullptr, nullptr, u.act.xs8[next_slot]);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            const int s8_idx = b_act * 4;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            uint2 xs0_h[HOIST_N], xs1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                    xs0_h[nt] = *reinterpret_cast<const uint2*>(&u.act.xs8[act_slot][t0][s8_idx]);
                    xs1_h[nt] = *reinterpret_cast<const uint2*>(&u.act.xs8[act_slot][t0 + 1][s8_idx]);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                float d0 = 0.0f, d1 = 0.0f;
                uint32_t mul0_lo = 1u, mul0_hi = 1u, mul1_lo = 1u, mul1_hi = 1u;
                uint8_t qhb0_lo = 0u, qhb0_hi = 0u, qhb1_lo = 0u, qhb1_hi = 0u;
                uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
                if (v0) {
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + hf * CHUNK_BYTES;
                    const uint32_t sc01 = smem_u32_a4(blk0 + 48);
                    const uint32_t sc23 = smem_u32_a4(blk0 + 52);
                    const uint16_t s0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                    const uint16_t s1 = static_cast<uint16_t>(sc01 >> 16);
                    const uint16_t s2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                    const uint16_t s3 = static_cast<uint16_t>(sc23 >> 16);
                    const uint16_t scale_u16 = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                                     ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                    d0 = __half2float(__ushort_as_half(scale_u16));
                    const uint16_t sp = (b < 2) ? s0 : ((b < 4) ? s1 : ((b < 6) ? s2 : s3));
                    const uint16_t sc_ib = static_cast<uint16_t>(sp >> (6 * (b & 1)));
                    mul0_lo = 2u * (sc_ib & 7u) + 1u;
                    mul0_hi = 2u * ((sc_ib >> 3) & 7u) + 1u;
                    const uint16_t qhb16 = smem_u16_a2(blk0 + 32 + 2 * b);
                    qhb0_lo = static_cast<uint8_t>(qhb16 & 0xFFu);
                    qhb0_hi = static_cast<uint8_t>(qhb16 >> 8);
                    const uint32_t i0l = static_cast<uint32_t>(blk0[4 * b + l_lo]) | ((static_cast<uint32_t>(qhb0_lo) << qhb_sh) & 0x700u);
                    const uint32_t i0h = static_cast<uint32_t>(blk0[4 * b + l_hi]) | ((static_cast<uint32_t>(qhb0_hi) << qhb_sh) & 0x700u);
                    const uint32_t g0l = USE_SMEM_GRID ? s_grid[i0l] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i0l]);
                    const uint32_t g0h = USE_SMEM_GRID ? s_grid[i0h] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i0h]);
                    const uint32_t raw0l = (half_w ? (g0l >> 4) : g0l) & 0x0F0F0F0Fu;
                    const uint32_t raw0h = (half_w ? (g0h >> 4) : g0h) & 0x0F0F0F0Fu;
                    a0 = __vsub4(raw0l * mul0_lo, mul0_lo * 0x01010101u);
                    a2 = __vsub4(raw0h * mul0_hi, mul0_hi * 0x01010101u);
                }
                if (v1) {
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + hf * CHUNK_BYTES;
                    const uint32_t sc01 = smem_u32_a4(blk1 + 48);
                    const uint32_t sc23 = smem_u32_a4(blk1 + 52);
                    const uint16_t s0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                    const uint16_t s1 = static_cast<uint16_t>(sc01 >> 16);
                    const uint16_t s2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                    const uint16_t s3 = static_cast<uint16_t>(sc23 >> 16);
                    const uint16_t scale_u16 = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                                     ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                    d1 = __half2float(__ushort_as_half(scale_u16));
                    const uint16_t sp = (b < 2) ? s0 : ((b < 4) ? s1 : ((b < 6) ? s2 : s3));
                    const uint16_t sc_ib = static_cast<uint16_t>(sp >> (6 * (b & 1)));
                    mul1_lo = 2u * (sc_ib & 7u) + 1u;
                    mul1_hi = 2u * ((sc_ib >> 3) & 7u) + 1u;
                    const uint16_t qhb16 = smem_u16_a2(blk1 + 32 + 2 * b);
                    qhb1_lo = static_cast<uint8_t>(qhb16 & 0xFFu);
                    qhb1_hi = static_cast<uint8_t>(qhb16 >> 8);
                    const uint32_t i1l = static_cast<uint32_t>(blk1[4 * b + l_lo]) | ((static_cast<uint32_t>(qhb1_lo) << qhb_sh) & 0x700u);
                    const uint32_t i1h = static_cast<uint32_t>(blk1[4 * b + l_hi]) | ((static_cast<uint32_t>(qhb1_hi) << qhb_sh) & 0x700u);
                    const uint32_t g1l = USE_SMEM_GRID ? s_grid[i1l] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i1l]);
                    const uint32_t g1h = USE_SMEM_GRID ? s_grid[i1h] : __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[i1h]);
                    const uint32_t raw1l = (half_w ? (g1l >> 4) : g1l) & 0x0F0F0F0Fu;
                    const uint32_t raw1h = (half_w ? (g1h >> 4) : g1h) & 0x0F0F0F0Fu;
                    a1 = __vsub4(raw1l * mul1_lo, mul1_lo * 0x01010101u);
                    a3 = __vsub4(raw1h * mul1_hi, mul1_hi * 0x01010101u);
                }
                const bool n0a = (qhb0_lo & 0x08u) != 0u, n0b = (qhb0_lo & 0x80u) != 0u;
                const bool n0c = (qhb0_hi & 0x08u) != 0u, n0d = (qhb0_hi & 0x80u) != 0u;
                const bool n1a = (qhb1_lo & 0x08u) != 0u, n1b = (qhb1_lo & 0x80u) != 0u;
                const bool n1c = (qhb1_hi & 0x08u) != 0u, n1d = (qhb1_hi & 0x80u) != 0u;
                const int32_t m0l = static_cast<int32_t>(mul0_lo), m0h = static_cast<int32_t>(mul0_hi);
                const int32_t m1l = static_cast<int32_t>(mul1_lo), m1h = static_cast<int32_t>(mul1_hi);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    uint2 xs0_v, xs1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        xs0_v = xs0_h[nt]; xs1_v = xs1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        xs0_v = *reinterpret_cast<const uint2*>(&u.act.xs8[act_slot][t0][s8_idx]);
                        xs1_v = *reinterpret_cast<const uint2*>(&u.act.xs8[act_slot][t0 + 1][s8_idx]);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    const int32_t s0a = static_cast<int16_t>(xs0_v.x & 0xFFFFu);
                    const int32_t s0b = static_cast<int16_t>(xs0_v.x >> 16);
                    const int32_t s0c = static_cast<int16_t>(xs0_v.y & 0xFFFFu);
                    const int32_t s0d = static_cast<int16_t>(xs0_v.y >> 16);
                    const int32_t s1a = static_cast<int16_t>(xs1_v.x & 0xFFFFu);
                    const int32_t s1b = static_cast<int16_t>(xs1_v.x >> 16);
                    const int32_t s1c = static_cast<int16_t>(xs1_v.y & 0xFFFFu);
                    const int32_t s1d = static_cast<int16_t>(xs1_v.y >> 16);
                    const int32_t sb0_0 = m0l * ((n0a ? -s0a : s0a) + (n0b ? -s0b : s0b)) + m0h * ((n0c ? -s0c : s0c) + (n0d ? -s0d : s0d));
                    const int32_t sb0_1 = m0l * ((n0a ? -s1a : s1a) + (n0b ? -s1b : s1b)) + m0h * ((n0c ? -s1c : s1c) + (n0d ? -s1d : s1d));
                    const int32_t sb1_0 = m1l * ((n1a ? -s0a : s0a) + (n1b ? -s0b : s0b)) + m1h * ((n1c ? -s0c : s0c) + (n1d ? -s0d : s0d));
                    const int32_t sb1_1 = m1l * ((n1a ? -s1a : s1a) + (n1b ? -s1b : s1b)) + m1h * ((n1c ? -s1c : s1c) + (n1d ? -s1d : s1d));
                    acc[rm][nt][0] = fmaf(d0 * dx0_v, fmaf(0.125f, tc16_i32_to_f32(sb0_0), tc16_i32_to_f32(d[0])), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(d0 * dx1_v, fmaf(0.125f, tc16_i32_to_f32(sb0_1), tc16_i32_to_f32(d[1])), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(d1 * dx0_v, fmaf(0.125f, tc16_i32_to_f32(sb1_0), tc16_i32_to_f32(d[2])), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(d1 * dx1_v, fmaf(0.125f, tc16_i32_to_f32(sb1_1), tc16_i32_to_f32(d[3])), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 3>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, nullptr, u.act.xs8[0]);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 15. NVFP4 (40, 144B = 4 x 36B): 3-stage cp.async.cg single-barrier ring, BM=16/32/64
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_nvfp4_wide_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 144;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_nvfp4_wide_cpasync SMEM <= 48 KiB");

    if (chunks > 0) cp_async_exact_wide<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_exact_wide<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, false>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    if (chunks > 1) stage_act_k256<3, BN, false>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    const int nv_off = (b >> 1) * 36;
    const int half_blk = b & 1;
    const int byte_off = (tig & 1) * 4;
    const bool hi_nib = (tig >= 2);
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_exact_wide<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, false>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int s = half_blk * 2 + h16;
            uint32_t b0_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + nv_off;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + nv_off;
                const float dw0 = v0 ? nvfp4_ue4m3_half(blk0[s]) : 0.0f;
                const float dw1 = v1 ? nvfp4_ue4m3_half(blk1[s]) : 0.0f;
                const uint32_t raw0 = v0 ? smem_u32_a4(blk0 + 4 + s * 8 + byte_off) : 0u;
                const uint32_t raw1 = v1 ? smem_u32_a4(blk1 + 4 + s * 8 + byte_off) : 0u;
                const uint32_t a0 = v0 ? unpack_e2m1x2_4(raw0, hi_nib) : 0u;
                const uint32_t a1 = v1 ? unpack_e2m1x2_4(raw1, hi_nib) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

} // namespace wide

// Fused paired Q4_K ffn_gate + ffn_up + SwiGLU + Q8_1 quantization (T <= 16, BM = 32).
// Shares x_q8_1 cp.async loads and b0/b1 MMA fragments across both matrices (2x less activation traffic),
// eliminates intermediate ffn_g/ffn_u DRAM traffic, and removes the standalone SwiGLU+Q8_1 kernel launch.
// Requires n_in % 256 == 0, n_out % 32 == 0, 16-byte aligned weight pointers.
namespace wide {
__device__ __forceinline__ float ffn_q81_div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ffn_q81_clamp(float v) {
    return isfinite(v) ? v : 0.0f;
}

template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_ffn_gu_swiglu_q8_1(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int RM = 2;
    constexpr int BM = 32;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    Q81Block* const y_q8_tile = y_q8 + static_cast<size_t>(t_base) * static_cast<size_t>(n_out >> 5);

    __shared__ alignas(16) uint4 smeta_g[3][BM];
    __shared__ alignas(16) uint4 sqs_g[3][BM][8];
    __shared__ alignas(16) uint4 smeta_u[3][BM];
    __shared__ alignas(16) uint4 sqs_u[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(smeta_g) + sizeof(sqs_g) + sizeof(smeta_u) + sizeof(sqs_u) + sizeof(u) <= 49152u,
                  "k_tc16_q4k_ffn_gu_swiglu_q8_1 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    auto stage_weights = [&](int chunk, int slot) {
        if (w_seg < 9) {
            const size_t c_off = static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const size_t woff = static_cast<size_t>(gr) * rbytes + c_off;
                void* dg = (w_seg == 0)
                               ? static_cast<void*>(&smeta_g[slot][lr])
                               : static_cast<void*>(&sqs_g[slot][lr][(w_seg - 1) ^ (lr & 7)]);
                void* du = (w_seg == 0)
                               ? static_cast<void*>(&smeta_u[slot][lr])
                               : static_cast<void*>(&sqs_u[slot][lr][(w_seg - 1) ^ (lr & 7)]);
                tc16_cp_async_16(dg, wg + woff, true);
                tc16_cp_async_16(du, wu + woff, true);
            }
        }
        tc16_cp_async_commit();
    };

    if (chunks > 0) stage_weights(0, 0);
    if (chunks > 1) stage_weights(1, 1);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (chunks > 1) stage_act_k256<3, BN, true>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc_g[RM][NTILES][4] = {};
    float acc_u[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_weights(chunk + 2, nslot);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
            dx0[nt] = __low2float(hdx);
            dx1[nt] = __high2float(hdx);
            const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
            xs0[nt] = xsv.x;
            xs1[nt] = xsv.y;
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            // Gate matrix
            {
                const uint4 m0v = smeta_g[slot][lr0];
                const uint4 m1v = smeta_g[slot][lr1];
                half2 dm0, dm1;
                memcpy(&dm0, &m0v.x, sizeof(dm0));
                memcpy(&dm1, &m1v.x, sizeof(dm1));
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
                decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr0][swz_lo])[tig];
                const uint32_t raw0_hi = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr0][swz_hi])[tig];
                const uint32_t raw1_lo = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr1][swz_lo])[tig];
                const uint32_t raw1_hi = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr1][swz_hi])[tig];
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_g[rm][nt][0] = fmaf(ds0 * dx0[nt], tc16_i32_to_f32(d[0]), fmaf(-ms0, xs0[nt], acc_g[rm][nt][0]));
                    acc_g[rm][nt][1] = fmaf(ds0 * dx1[nt], tc16_i32_to_f32(d[1]), fmaf(-ms0, xs1[nt], acc_g[rm][nt][1]));
                    acc_g[rm][nt][2] = fmaf(ds1 * dx0[nt], tc16_i32_to_f32(d[2]), fmaf(-ms1, xs0[nt], acc_g[rm][nt][2]));
                    acc_g[rm][nt][3] = fmaf(ds1 * dx1[nt], tc16_i32_to_f32(d[3]), fmaf(-ms1, xs1[nt], acc_g[rm][nt][3]));
                }
            }
            // Up matrix
            {
                const uint4 m0v = smeta_u[slot][lr0];
                const uint4 m1v = smeta_u[slot][lr1];
                half2 dm0, dm1;
                memcpy(&dm0, &m0v.x, sizeof(dm0));
                memcpy(&dm1, &m1v.x, sizeof(dm1));
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
                decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr0][swz_lo])[tig];
                const uint32_t raw0_hi = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr0][swz_hi])[tig];
                const uint32_t raw1_lo = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr1][swz_lo])[tig];
                const uint32_t raw1_hi = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr1][swz_hi])[tig];
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_u[rm][nt][0] = fmaf(ds0 * dx0[nt], tc16_i32_to_f32(d[0]), fmaf(-ms0, xs0[nt], acc_u[rm][nt][0]));
                    acc_u[rm][nt][1] = fmaf(ds0 * dx1[nt], tc16_i32_to_f32(d[1]), fmaf(-ms0, xs1[nt], acc_u[rm][nt][1]));
                    acc_u[rm][nt][2] = fmaf(ds1 * dx0[nt], tc16_i32_to_f32(d[2]), fmaf(-ms1, xs0[nt], acc_u[rm][nt][2]));
                    acc_u[rm][nt][3] = fmaf(ds1 * dx1[nt], tc16_i32_to_f32(d[3]), fmaf(-ms1, xs1[nt], acc_u[rm][nt][3]));
                }
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // Reuse sqs_g / sqs_u (free after loop!) to hold reduced 32xBN gate and up outputs.
    float* s_g = reinterpret_cast<float*>(&sqs_g[0][0][0]); // [BN][32] (<= 2048 B)
    float* s_u = reinterpret_cast<float*>(&sqs_u[0][0][0]); // [BN][32] (<= 2048 B)
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_g[rm][nt][0];
            u.red[warp][t1][g] = acc_g[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_g[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_g[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_g[tk * 32 + rm * 16 + lr] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_u[rm][nt][0];
            u.red[warp][t1][g] = acc_u[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_u[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_u[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_u[tk * 32 + rm * 16 + lr] = sum;
        }
    }
    __syncthreads();

    // Fused SwiGLU + Q8_1 quantization: 1 warp = 32 contiguous rows = 1 exact Q8_1 block.
    const int n_blk_out = n_out >> 5;
    const int blk_col = m0 >> 5;
    for (int tk = warp; tk < T_cur; tk += 8) {
        const float gv = s_g[tk * 32 + lane];
        const float uv = s_u[tk * 32 + lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = ffn_q81_clamp(ffn_q81_div_full(amax, 127.0f));
        int8_t q = 0;
        if (amax != 0.0f) {
            const float qf = roundf(ffn_q81_div_full(v, d));
            q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
        }
        Q81Block& out_blk = y_q8_tile[static_cast<size_t>(tk) * n_blk_out + blk_col];
        out_blk.qs[lane] = q;
        if (lane == 0) {
            out_blk.ds = __halves2half2(__float2half(d), __float2half(ffn_q81_clamp(sum)));
        }
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// 2-Stage Group-Major Q4_K Fused FFN Gate+Up -> SwiGLU -> Q8_1 (28.7 KiB SMEM -> 3 CTAs/SM on sm_86!)
template <int NTILES>
__global__ void __launch_bounds__(256, 3) k_tc16_q4k_ffn_gu_swiglu_q8_1_2s(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int RM = 2;
    constexpr int BM = 32;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    Q81Block* const y_q8_tile = y_q8 + static_cast<size_t>(t_base) * static_cast<size_t>(n_out >> 5);

    __shared__ alignas(16) uint4 smeta_g[2][BM];
    __shared__ alignas(16) uint4 sqs_g[2][BM][8];
    __shared__ alignas(16) uint4 smeta_u[2][BM];
    __shared__ alignas(16) uint4 sqs_u[2][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            alignas(16) __half dx[2][8][BN];
            alignas(16) float xs[2][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(smeta_g) + sizeof(sqs_g) + sizeof(smeta_u) + sizeof(sqs_u) + sizeof(u) <= 32768u,
                  "k_tc16_q4k_ffn_gu_swiglu_q8_1_2s SMEM <= 32 KiB for 3 CTAs/SM");

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    auto stage_weights = [&](int chunk, int slot) {
        if (w_seg < 9) {
            const size_t c_off = static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const size_t woff = static_cast<size_t>(gr) * rbytes + c_off;
                void* dg = (w_seg == 0)
                               ? static_cast<void*>(&smeta_g[slot][lr])
                               : static_cast<void*>(&sqs_g[slot][lr][(w_seg - 1) ^ (lr & 7)]);
                void* du = (w_seg == 0)
                               ? static_cast<void*>(&smeta_u[slot][lr])
                               : static_cast<void*>(&sqs_u[slot][lr][(w_seg - 1) ^ (lr & 7)]);
                tc16_cp_async_16(dg, wg + woff, true);
                tc16_cp_async_16(du, wu + woff, true);
            }
        }
        tc16_cp_async_commit();
    };

    if (chunks > 0) stage_weights(0, 0);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<2, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc_g[RM][NTILES][4] = {};
    float acc_u[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1;
        const int nslot = slot ^ 1;
        if (chunk + 1 < chunks) {
            stage_weights(chunk + 1, nslot);
            stage_act_k256<2, BN, true>(xq_tile, chunk + 1, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
            dx0[nt] = __low2float(hdx);
            dx1[nt] = __high2float(hdx);
            const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
            xs0[nt] = xsv.x;
            xs1[nt] = xsv.y;
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            {
                const uint4 m0v = smeta_g[slot][lr0];
                const uint4 m1v = smeta_g[slot][lr1];
                half2 dm0, dm1;
                memcpy(&dm0, &m0v.x, sizeof(dm0));
                memcpy(&dm1, &m1v.x, sizeof(dm1));
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
                decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr0][swz_lo])[tig];
                const uint32_t raw0_hi = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr0][swz_hi])[tig];
                const uint32_t raw1_lo = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr1][swz_lo])[tig];
                const uint32_t raw1_hi = reinterpret_cast<const uint32_t*>(&sqs_g[slot][lr1][swz_hi])[tig];
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_g[rm][nt][0] = fmaf(ds0 * dx0[nt], tc16_i32_to_f32(d[0]), fmaf(-ms0, xs0[nt], acc_g[rm][nt][0]));
                    acc_g[rm][nt][1] = fmaf(ds0 * dx1[nt], tc16_i32_to_f32(d[1]), fmaf(-ms0, xs1[nt], acc_g[rm][nt][1]));
                    acc_g[rm][nt][2] = fmaf(ds1 * dx0[nt], tc16_i32_to_f32(d[2]), fmaf(-ms1, xs0[nt], acc_g[rm][nt][2]));
                    acc_g[rm][nt][3] = fmaf(ds1 * dx1[nt], tc16_i32_to_f32(d[3]), fmaf(-ms1, xs1[nt], acc_g[rm][nt][3]));
                }
            }
            {
                const uint4 m0v = smeta_u[slot][lr0];
                const uint4 m1v = smeta_u[slot][lr1];
                half2 dm0, dm1;
                memcpy(&dm0, &m0v.x, sizeof(dm0));
                memcpy(&dm1, &m1v.x, sizeof(dm1));
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
                decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr0][swz_lo])[tig];
                const uint32_t raw0_hi = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr0][swz_hi])[tig];
                const uint32_t raw1_lo = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr1][swz_lo])[tig];
                const uint32_t raw1_hi = reinterpret_cast<const uint32_t*>(&sqs_u[slot][lr1][swz_hi])[tig];
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_u[rm][nt][0] = fmaf(ds0 * dx0[nt], tc16_i32_to_f32(d[0]), fmaf(-ms0, xs0[nt], acc_u[rm][nt][0]));
                    acc_u[rm][nt][1] = fmaf(ds0 * dx1[nt], tc16_i32_to_f32(d[1]), fmaf(-ms0, xs1[nt], acc_u[rm][nt][1]));
                    acc_u[rm][nt][2] = fmaf(ds1 * dx0[nt], tc16_i32_to_f32(d[2]), fmaf(-ms1, xs0[nt], acc_u[rm][nt][2]));
                    acc_u[rm][nt][3] = fmaf(ds1 * dx1[nt], tc16_i32_to_f32(d[3]), fmaf(-ms1, xs1[nt], acc_u[rm][nt][3]));
                }
            }
        }
        if (chunk + 1 < chunks) {
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }

    float* s_g = reinterpret_cast<float*>(&sqs_g[0][0][0]);
    float* s_u = reinterpret_cast<float*>(&sqs_u[0][0][0]);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            u.red[warp][t0][g] = acc_g[rm][nt][0]; u.red[warp][t1][g] = acc_g[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_g[rm][nt][2]; u.red[warp][t1][8 + g] = acc_g[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_g[tk * 32 + rm * 16 + lr] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            u.red[warp][t0][g] = acc_u[rm][nt][0]; u.red[warp][t1][g] = acc_u[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_u[rm][nt][2]; u.red[warp][t1][8 + g] = acc_u[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_u[tk * 32 + rm * 16 + lr] = sum;
        }
    }
    __syncthreads();
    const int n_blk_out = n_out >> 5;
    const int blk_col = m0 >> 5;
    for (int tk = warp; tk < T_cur; tk += 8) {
        const float gv = s_g[tk * 32 + lane];
        const float uv = s_u[tk * 32 + lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = ffn_q81_clamp(ffn_q81_div_full(amax, 127.0f));
        int8_t q = 0;
        if (amax != 0.0f) {
            const float qf = roundf(ffn_q81_div_full(v, d));
            q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
        }
        Q81Block& out_blk = y_q8_tile[static_cast<size_t>(tk) * n_blk_out + blk_col];
        out_blk.qs[lane] = q;
        if (lane == 0) {
            out_blk.ds = __halves2half2(__float2half(d), __float2half(ffn_q81_clamp(sum)));
        }
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// 3-Stage Single-Barrier Group-Major Q4_K Multi-Projection Kernel (QKVG / QKV, BM=16/32, sm_80+)
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_multi_3stage_gm(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* xq, int n_in, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int mg = static_cast<int>(blockIdx.x) * BM;
    const uint8_t* weights = nullptr;
    float* y = nullptr;
    int m0 = 0, n_out = 0;
    if (mg < n0) {
        weights = w0; y = y0; m0 = mg; n_out = n0;
    } else if (mg < n0 + n1) {
        weights = w1; y = y1; m0 = mg - n0; n_out = n1;
    } else if (mg < n0 + n1 + n2) {
        weights = w2; y = y2; m0 = mg - n0 - n1; n_out = n2;
    } else {
        weights = w3; y = y3; m0 = mg - n0 - n1 - n2; n_out = n3;
    }
    if (!weights || !y || m0 >= n_out) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint4 smeta[3][BM];
    __shared__ alignas(16) uint4 sqs[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(smeta) + sizeof(sqs) + sizeof(u) <= 49152u, "k_tc16_q4k_multi_3stage_gm SMEM <= 48 KiB");

    if (chunks > 0) cp_async_q4k_gm_wide<RM>(smeta[0], sqs[0], weights, rbytes, m0, n_out, 0, tid);
    if (chunks > 1) cp_async_q4k_gm_wide<RM>(smeta[1], sqs[1], weights, rbytes, m0, n_out, 1, tid);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
    if (chunks > 1) stage_act_k256<3, BN, true>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_q4k_gm_wide<RM>(smeta[nslot], sqs[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, true>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            const int r0 = m0 + lr0, r1 = m0 + lr1;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint4 m0v = v0 ? smeta[slot][lr0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 m1v = v1 ? smeta[slot][lr1] : make_uint4(0u, 0u, 0u, 0u);
            half2 dm0, dm1;
            memcpy(&dm0, &m0v.x, sizeof(dm0));
            memcpy(&dm1, &m1v.x, sizeof(dm1));
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
            if (v1) decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_lo])[tig] : 0u;
            const uint32_t raw0_hi = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_hi])[tig] : 0u;
            const uint32_t raw1_lo = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_lo])[tig] : 0u;
            const uint32_t raw1_hi = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_hi])[tig] : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
    (void)xq; (void)n_in; (void)T;
#endif
}
} // namespace wide

inline bool launch_tc16_q4k_ffn_gu_swiglu_q8_1(
    const void* wg, const void* wu, const void* x_q8_1, void* y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    if (!tc16_device_supported()) return false;
    if ((K & 255) != 0 || (N & 31) != 0 || T <= 0 || T > 64) return false;
    if ((reinterpret_cast<uintptr_t>(wg) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(wu) & 15u) != 0) return false;
    const unsigned gx = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const auto* wgp = static_cast<const uint8_t*>(wg);
    const auto* wup = static_cast<const uint8_t*>(wu);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* y = static_cast<Q81Block*>(y_q8_1);
    if (tc16_current_sm_version() == 86) {
        if (T <= 8) pdl::launch(wide::k_tc16_q4k_ffn_gu_swiglu_q8_1_2s<1>, dim3(gx, 1), dim3(256), 0, s, wgp, wup, x, y, K, N, T);
        else        pdl::launch(wide::k_tc16_q4k_ffn_gu_swiglu_q8_1_2s<2>, dim3(gx, gy16), dim3(256), 0, s, wgp, wup, x, y, K, N, T);
    } else {
        if (T <= 8) pdl::launch(wide::k_tc16_q4k_ffn_gu_swiglu_q8_1<1>, dim3(gx, 1), dim3(256), 0, s, wgp, wup, x, y, K, N, T);
        else        pdl::launch(wide::k_tc16_q4k_ffn_gu_swiglu_q8_1<2>, dim3(gx, gy16), dim3(256), 0, s, wgp, wup, x, y, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}


// Q4_K Split-K launcher for small-N (N<=1024 -> BM=16, SK=10..13) and medium-N large-K (ffn_dn N=6656, K>=16384 -> BM=32, SK=2).
inline bool launch_tc16_q4k_multi_3stage(
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    const void* w3, float* y3, int n3,
    const void* x_q8_1, int K, int T, cudaStream_t s) {
    if (!tc16_device_supported() || tc16_current_sm_version() < 80) return false;
    if (K <= 0 || (K & 255) != 0 || T <= 0 || T > 32) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w0) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w1) & 15u) != 0) return false;
    if (n2 > 0 && (reinterpret_cast<uintptr_t>(w2) & 15u) != 0) return false;
    if (n3 > 0 && (reinterpret_cast<uintptr_t>(w3) & 15u) != 0) return false;
    const int n_tot = n0 + n1 + n2 + n3;
    if (n_tot <= 0) return false;
    const bool aligned64 = ((n0 & 63) == 0 && (n1 & 63) == 0 && (n2 & 63) == 0 && (n3 & 63) == 0);
    const bool aligned32 = ((n0 & 31) == 0 && (n1 & 31) == 0 && (n2 & 31) == 0 && (n3 & 31) == 0);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto* p0 = static_cast<const uint8_t*>(w0);
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    const auto* p3 = static_cast<const uint8_t*>(w3);
    if (tc16_current_sm_version() == 86 && aligned64 && n_tot >= 4096 && T <= 16) {
        // On RTX 3090 (82 SMs, 2 CTAs/SM = 164 CTAs/wave), BM=64 packs QKVG (8704 -> 136 CTAs) into 1 single wave!
        const unsigned gx64 = static_cast<unsigned>(n_tot >> 6);
        if (T <= 8) pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<4, 1>, dim3(gx64, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
        else        pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<4, 2>, dim3(gx64, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
    } else if (aligned32 && n_tot >= 4096 && T <= 16) {
        const unsigned gx = static_cast<unsigned>(n_tot >> 5);
        if (T <= 8) pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<2, 1>, dim3(gx, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
        else        pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<2, 2>, dim3(gx, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
    } else {
        const unsigned gx = static_cast<unsigned>(n_tot >> 4);
        if (T <= 8)       pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<1, 1>, dim3(gx, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
        else if (T <= 16) pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<1, 2>, dim3(gx, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
        else              pdl::launch(wide::k_tc16_q4k_multi_3stage_gm<1, 4>, dim3(gx, 1), dim3(256), 0, s, p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, x, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tc16_q4k_splitk(const void* weights, const void* x_q8_1, float* y,
                                   float* scratch, size_t scratch_floats,
                                   int K, int N, int T, cudaStream_t s,
                                   int force_bm = 0, int force_sk = 0,
                                   bool q4k_gm = false) {
    if (!tc16_device_supported() || !scratch || K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64 ||
        (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const int chunks = K >> 8;
    int bm = 0, sk = 0;
    if (force_bm > 0 && force_sk > 1) {
        bm = force_bm;
        sk = force_sk;
    } else if (N <= 1024) {
        bm = 16;
        const int n_tiles = (N + 15) / 16;
        sk = (chunks >= 26) ? 10 : ((chunks >= 16) ? 8 : ((chunks >= 8) ? 4 : 1));
        if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    } else if (N >= 6144 && N < 16384 && K >= 4096 && T <= 32) {
        if (tc16_current_sm_version() == 86 && T <= 16) {
            // RTX 3090 (82 SMs, 2 CTAs/SM = 164/wave): BM=64, SK=3 on ffn_dn -> 312 CTAs (1.90 waves) + 2x act reuse;
            // wo (K=4096) returns false so it runs 1-wave BM=32 group-major (208 CTAs, zero reduce kernel).
            if (K >= 16384) {
                bm = 64;
                sk = 3;
                q4k_gm = true;
            } else {
                return false;
            }
        } else {
            bm = 32;
            sk = 2;
        }
    } else {
        return false;
    }
    if (sk <= 1) return false;
    if (static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) > scratch_floats) return false;
    const unsigned n_tiles = static_cast<unsigned>((N + bm - 1) / bm);
    const unsigned usk = static_cast<unsigned>(sk);
    const unsigned gz32 = static_cast<unsigned>((T + 31) / 32);
    const unsigned gz16 = static_cast<unsigned>((T + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (q4k_gm && tc16_current_sm_version() >= 80) {
        if (bm == 16) {
            if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<1, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
            else if (T <= 16) pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<1, 2>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
            else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<1, 4>, dim3(n_tiles, usk, gz32), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        } else if (bm == 32) {
            if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<2, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
            else if (T <= 16) pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<2, 2>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
            else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<2, 4>, dim3(n_tiles, usk, gz32), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        } else if (bm == 64) {
            if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<4, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
            else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1_gm<4, 2>, dim3(n_tiles, usk, gz16), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        } else {
            return false;
        }
    } else if (bm == 16) {
        if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<1, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else if (T <= 16) pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<1, 2>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<1, 4>, dim3(n_tiles, usk, gz32), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    } else if (bm == 32) {
        if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<2, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else if (T <= 16) pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<2, 2>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<2, 4>, dim3(n_tiles, usk, gz32), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    } else if (bm == 64) {
        if (T <= 8)       pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<4, 1>, dim3(n_tiles, usk, 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else              pdl::launch(wide::k_tc16_q4k_wide_splitk_s1<4, 2>, dim3(n_tiles, usk, gz16), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    } else {
        return false;
    }
    if ((N & 3) == 0) {
        const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
        pdl::launch(wide::k_tc16_splitk_reduce_f4<0>, dim3((tot4 + 255u) / 256u), dim3(256), 0, s, scratch, y, N, T, sk);
    } else {
        const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
        pdl::launch(ext::k_tc16_q8_0_splitk_s2<0>, g2, dim3(256), 0, s, scratch, y, N, T, sk);
    }
    return cudaGetLastError() == cudaSuccess;
}

// High-SM Split-K launcher for GSQ-RCO / K-quant / IQ wide kernels (T <= 16, BM = 16).
// Eliminates 170-SM wave-tail idle on N=512 (wkv -> SK=5), N=4096 (wq/wgate/wo -> SK=2), N=6656 (ffn_dn -> SK=2).
inline bool launch_tc16_wide_splitk(int qtype, const void* weights, const void* x_q8_1, float* y,
                                    float* scratch, size_t scratch_floats,
                                    int K, int N, int T, int sm_count, cudaStream_t s) {
    if (!tc16_device_supported() || !scratch || sm_count < 128) return false;
    if (K < 4096 || (K & 511) != 0 || N <= 0 || N > 6656 || (N & 3) != 0 || T <= 0 || T > 16) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const bool a16 = ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0);
    const int pairs = K >> 9;
    const int n_tiles = (N + 15) / 16;
    int sk = 1;
    if (N <= 1024) {
        sk = std::min(pairs, std::max(2, sm_count / std::max(1, n_tiles)));
        if (sk > 6) sk = 6;
    } else if (N >= 6144 && N <= 6656 && K >= 16384 && pairs >= 16) {
        sk = 2;
    }
    if (sk <= 1) return false;
    if (static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) > scratch_floats) return false;

    const unsigned gx = static_cast<unsigned>(n_tiles);
    const unsigned usk = static_cast<unsigned>(sk);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);

#define LAUNCH_SK16(fn) do { \
    if (T <= 8) pdl::launch(fn<1, 1, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk); \
    else        pdl::launch(fn<1, 2, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk); \
} while (0)

    switch (qtype) {
    case 10: LAUNCH_SK16(wide::k_tc16_q2k_wide); break;
    case 11: LAUNCH_SK16(wide::k_tc16_q3k_wide); break;
    case 16:
        if (tc16_current_sm_version() == 89) return false;
        LAUNCH_SK16(wide::k_tc16_iq2xxs_wide); break;
    case 17: LAUNCH_SK16(wide::k_tc16_iq2xs_wide); break;
    case 18:
        if (tc16_current_sm_version() == 89) return false;
        if (T <= 8) pdl::launch(wide::k_tc16_iq3_wide<18, 1, 1, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else        pdl::launch(wide::k_tc16_iq3_wide<18, 1, 2, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        break;
    case 19: LAUNCH_SK16(wide::k_tc16_iq1s_wide); break;
    case 21:
        if (tc16_current_sm_version() == 89) return false;
        if (T <= 8) pdl::launch(wide::k_tc16_iq3_wide<21, 1, 1, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        else        pdl::launch(wide::k_tc16_iq3_wide<21, 1, 2, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
        break;
    case 22: LAUNCH_SK16(wide::k_tc16_iq2s_wide); break;
    case 23:
        if (!a16) return false;
        LAUNCH_SK16(wide::k_tc16_iq4xs_wide);
        break;
    case 29:
        if (!a16) return false;
        LAUNCH_SK16(wide::k_tc16_iq1m_wide);
        break;
    case 42:
        if (!a16) return false;
        LAUNCH_SK16(wide::k_tc16_q2_0_wide);
        break;
    default:
        return false;
    }
#undef LAUNCH_SK16

    const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
    pdl::launch(wide::k_tc16_splitk_reduce_f4<0>, dim3((tot4 + 255u) / 256u), dim3(256), 0, s, scratch, y, N, T, sk);
    return cudaGetLastError() == cudaSuccess;
}

// Dispatch wide BM=16/32/64 (RM=1/2/4) full-grid cp.async.cg tc16 kernels for T=1..64.
// bm_mode: <=0 = auto shape-aware (170-SM RTX 5090 saturation), 16 = BM=16, 32 = BM=32, 64 = BM=64.
inline bool launch_tc16_wide(int qtype, const void* weights, const void* x_q8_1, float* y,
                             int K, int N, int T, cudaStream_t s, int bm_mode = 0,
                             bool q4k_gm = false) {
    if (!tc16_device_supported() || K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;

    const bool k512 = ((K & 511) == 0);
    const bool a16 = ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0);

    int bm = 32;
    if (bm_mode == 16) {
        bm = 16;
    } else if (bm_mode == 32) {
        bm = 32;
    } else if (bm_mode == 64) {
        bm = 64;
    } else if (T > 16) {
        // For T=17..32 (C=32) and T=33..64 (C=64), BM=16 (RM=1) unlocks 1-pass BN=32 (<1,4>)
        // across all 16 quant types and 1-pass BN=64 (<1,8>) across all 14 non-3stage types
        // (1X weight reads, <= 48 KiB SMEM, 0 register spills).
        bm = 16;
    } else {
        // T <= 16 (DFlash-2 verify):
        //   N <= 6656: BM=16 saturates all 170 SMs.
        //   6656 < N < 16384: BM=32.
        //   16384 <= N < 32768 (FFN 19968): BM=64 for fast compact types (Q4_K/NVFP4/Q2_0);
        //                                   BM=32 for IQ/K-quant types (4-5 CTAs/SM, 0 spills!).
        //   N >= 32768 (LM head 202048): BM=64 for non-IQ1/2, BM=32 for IQ1_S/IQ1_M/IQ2_XXS.
        if (N < 4096) {
            bm = 16;
        } else if (N <= 6656) {
            const bool prefer_bm32 = (qtype == 11 || qtype == 18 || qtype == 21 || qtype == 23);
            bm = prefer_bm32 ? 32 : 16;
        } else if (N < 16384) {
            bm = 32;
        } else if (N < 32768) {
            const bool compact_w = (qtype == 12 || qtype == 40 || qtype == 42);
            bm = compact_w ? 64 : 32;
        } else {
            const bool iq_low_smem = (qtype == 16 || qtype == 19 || qtype == 29);
            bm = iq_low_smem ? 32 : 64;
        }
    }

    const unsigned gx = static_cast<unsigned>((N + bm - 1) / bm);
    const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);

// 3-stage K=256 kernels (Q4_K, NVFP4): max BN=32 (<1,4> / <2,4>) to stay <= 48 KiB SMEM.
#define LAUNCH_W_3STAGE(fn) do { \
    if (bm == 64) { \
        if (T <= 8)       pdl::launch(fn<4, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<4, 2>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T); \
    } else if (bm == 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 16) pdl::launch(fn<2, 2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<2, 4>, dim3(gx, gy32), dim3(256), 0, s, w, x, y, K, N, T); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 16) pdl::launch(fn<1, 2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<1, 4>, dim3(gx, gy32), dim3(256), 0, s, w, x, y, K, N, T); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

// Full BM=16/32/64 kernels (6-arg signature).
#define LAUNCH_W_NT8(fn) do { \
    if (bm == 64) { \
        if (T <= 8)       pdl::launch(fn<4, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<4, 2>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T); \
    } else if (bm == 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 16) pdl::launch(fn<2, 2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<2, 4>, dim3(gx, gy32), dim3(256), 0, s, w, x, y, K, N, T); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 16) pdl::launch(fn<1, 2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 32) pdl::launch(fn<1, 4>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<1, 8>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

// Full BM=16/32/64 kernels (7-arg SPLIT_K-capable signature, num_splits=1).
#define LAUNCH_W_NT8_SK(fn) do { \
    if (bm == 64) { \
        if (T <= 8)       pdl::launch(fn<4, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<4, 2, false>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else if (bm == 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<2, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<2, 4, false>, dim3(gx, gy32), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 32) pdl::launch(fn<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

// BM=16/32/64 kernels (7-arg SPLIT_K-capable signature, avoiding <2,4> register pressure).
#define LAUNCH_W_NT2_1P64_SK(fn) do { \
    if (bm == 64) { \
        if (T <= 8)       pdl::launch(fn<4, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<4, 2, false>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else if (bm == 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<2, 2, false>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 32) pdl::launch(fn<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

// BM<=32 kernels (6-arg signature, Q6_K).
#define LAUNCH_W_MAX32_1P64(fn) do { \
    if (bm >= 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1>, dim3(gx32, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<2, 2>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 16) pdl::launch(fn<1, 2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else if (T <= 32) pdl::launch(fn<1, 4>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
        else              pdl::launch(fn<1, 8>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

// BM<=32 kernels (7-arg SPLIT_K-capable signature, num_splits=1).
#define LAUNCH_W_MAX32_1P64_SK(fn) do { \
    if (bm >= 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1, false>, dim3(gx32, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<2, 2, false>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 32) pdl::launch(fn<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

    // SM120a Raw-592 cp.async.ca activation staging for large T=9..16 IQ3_S/IQ3_XXS/IQ2_XS/IQ2_S GEMMs.
    const bool use_raw592 = (bm >= 32 && T > 8 && T <= 16 && (K >= 19968 || N >= 19968) &&
                             ((reinterpret_cast<uintptr_t>(x_q8_1) & 15u) == 0u) &&
                             tc16_current_sm_version() >= 120);

    switch (qtype) {
    case 8:
        if (!a16) return false;
        LAUNCH_W_NT8(wide::k_tc16_q8_0_wide_cpasync);
    case 10:
        if (!k512) return false;
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_q2k_wide);
    case 11:
        if (!k512) return false;
        LAUNCH_W_NT2_1P64_SK(wide::k_tc16_q3k_wide);
    case 12:
        if (!a16) return false;
        if (q4k_gm && tc16_current_sm_version() >= 80) {
            LAUNCH_W_3STAGE(wide::k_tc16_q4k_wide_3stage_gm);
        }
        LAUNCH_W_3STAGE(wide::k_tc16_q4k_wide_3stage);
    case 13:
        if (!a16) return false;
        LAUNCH_W_NT8(wide::k_tc16_q5k_wide_cpasync);
    case 14:
        LAUNCH_W_MAX32_1P64(wide::k_tc16_q6k_wide);
    case 16:
        if (!k512 || tc16_current_sm_version() == 89) return false;
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_iq2xxs_wide);
    case 17:
        if (!k512) return false;
        if (use_raw592) {
            pdl::launch(wide::k_tc16_iq2xs_wide<2, 2, false, true>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
            return cudaGetLastError() == cudaSuccess;
        }
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_iq2xs_wide);
    case 18:
        if (!k512 || tc16_current_sm_version() == 89) return false;
        if (bm >= 32) {
            if (T <= 8)       pdl::launch(wide::k_tc16_iq3_wide<18, 2, 1, false>, dim3(gx32, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (use_raw592) pdl::launch(wide::k_tc16_iq3_wide<18, 2, 2, false, true>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else              pdl::launch(wide::k_tc16_iq3_wide<18, 2, 2, false>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
        } else {
            if (T <= 8)       pdl::launch(wide::k_tc16_iq3_wide<18, 1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (T <= 16) pdl::launch(wide::k_tc16_iq3_wide<18, 1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (T <= 32) pdl::launch(wide::k_tc16_iq3_wide<18, 1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else              pdl::launch(wide::k_tc16_iq3_wide<18, 1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
        }
        return cudaGetLastError() == cudaSuccess;
    case 19:
        if (!k512) return false;
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_iq1s_wide);
    case 21:
        if (!k512 || tc16_current_sm_version() == 89) return false;
        if (bm >= 32) {
            if (T <= 8)       pdl::launch(wide::k_tc16_iq3_wide<21, 2, 1, false>, dim3(gx32, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (use_raw592) pdl::launch(wide::k_tc16_iq3_wide<21, 2, 2, false, true>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else              pdl::launch(wide::k_tc16_iq3_wide<21, 2, 2, false>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
        } else {
            if (T <= 8)       pdl::launch(wide::k_tc16_iq3_wide<21, 1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (T <= 16) pdl::launch(wide::k_tc16_iq3_wide<21, 1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else if (T <= 32) pdl::launch(wide::k_tc16_iq3_wide<21, 1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
            else              pdl::launch(wide::k_tc16_iq3_wide<21, 1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1);
        }
        return cudaGetLastError() == cudaSuccess;
    case 22:
        if (!k512) return false;
        if (use_raw592) {
            pdl::launch(wide::k_tc16_iq2s_wide<2, 2, false, true>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1);
            return cudaGetLastError() == cudaSuccess;
        }
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_iq2s_wide);
    case 23:
        if (!k512 || !a16) return false;
        LAUNCH_W_NT2_1P64_SK(wide::k_tc16_iq4xs_wide);
    case 29:
        if (!k512 || !a16) return false;
        LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_iq1m_wide);
    case 40:
        if (!a16) return false;
        LAUNCH_W_3STAGE(wide::k_tc16_nvfp4_wide_cpasync);
    case 42:
        if (!k512 || !a16) return false;
        LAUNCH_W_NT8_SK(wide::k_tc16_q2_0_wide);
    default:
        return false;
    }
#undef LAUNCH_W_MAX32_1P64_SK
#undef LAUNCH_W_MAX32_1P64
#undef LAUNCH_W_NT2_1P64_SK
#undef LAUNCH_W_NT8_SK
#undef LAUNCH_W_NT8
#undef LAUNCH_W_3STAGE
}

// ============================================================================
// Cleanroom SM80+ BF16 Tensor-Core GEMM (T <= 32, K % 128 == 0, 16B aligned).
// Eliminates cuBLAS & k_f32_to_bf16 from DFlash-2 conv_proj/df_fc/df_sel_hidden
// and unlocks 100% pure-kernel CUDA Conditional Graph (While) capture!
// ============================================================================
namespace wide {

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    const half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    const uint32_t ulo = (__float_as_uint(lo) + 0x7FFFu + ((__float_as_uint(lo) >> 16) & 1u)) >> 16;
    const uint32_t uhi = (__float_as_uint(hi) + 0x7FFFu + ((__float_as_uint(hi) >> 16) & 1u)) >> 16;
    return (ulo & 0xFFFFu) | (uhi << 16);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_to_fp16x2_sm75(uint32_t v) {
    const float lo = __uint_as_float((v & 0xFFFFu) << 16);
    const float hi = __uint_as_float(v & 0xFFFF0000u);
    const half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16_f32_m16n8k16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a2), "r"(a3), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_bf16_gemm_tc_wide(
    const uint16_t* __restrict__ weights, const float* __restrict__ x_f32, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 7; // 128 BF16 cols per chunk = 256 B/row
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c_beg = SPLIT_K ? (sk * c_per) : 0;
    const int c_end = SPLIT_K ? min(chunks, c_beg + c_per) : chunks;

    const float* const x_tile = x_f32 + static_cast<size_t>(t_base) * static_cast<size_t>(n_in);
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint16_t sw[2][BM][128];
    __shared__ union {
        alignas(16) uint16_t sx[2][BN][136];
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_bf16_gemm_tc_wide SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (c_beg >= c_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    auto stage_w = [&](int slot, int c_idx) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool ok = (gr < n_out);
            const size_t off = static_cast<size_t>(ok ? gr : 0) * static_cast<size_t>(n_in) +
                               static_cast<size_t>(c_idx) * 128u + static_cast<size_t>(w_seg) * 8u;
            tc16_cp_async_16(&sw[slot][lr][w_seg * 8], weights + off, ok);
        }
        tc16_cp_async_commit();
    };
    auto stage_x = [&](int slot, int c_idx) {
        const size_t k_off = static_cast<size_t>(c_idx) * 128u;
        for (int idx = tid; idx < BN * 32; idx += 256) {
            const int tk = idx >> 5;
            const int c4 = idx & 31;
            uint2 pk = make_uint2(0u, 0u);
            if (tk < T_cur) {
                const float4 xv = pdl::ld_act(reinterpret_cast<const float4*>(
                    x_tile + static_cast<size_t>(tk) * static_cast<size_t>(n_in) + k_off + c4 * 4));
                pk.x = pack_bf16x2_f32(xv.x, xv.y);
                pk.y = pack_bf16x2_f32(xv.z, xv.w);
            }
            *reinterpret_cast<uint2*>(&u.sx[slot][tk][c4 * 4]) = pk;
        }
    };

    stage_w(0, c_beg);
    pdl::wait();
    pdl::trigger();
    stage_x(0, c_beg);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int k0 = warp * 16;

    for (int c = c_beg; c < c_end; ++c) {
        const int slot = (c - c_beg) & 1, next_slot = slot ^ 1;
        if (c + 1 < c_end) {
            stage_w(next_slot, c + 1);
            stage_x(next_slot, c + 1);
        }
        uint32_t b0_h[NTILES], b1_h[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.sx[slot][tg][k0 + tig * 2]);
            b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.sx[slot][tg][k0 + 8 + tig * 2]);
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sw[slot][rm * 16 + g][k0 + tig * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sw[slot][rm * 16 + g + 8][k0 + tig * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sw[slot][rm * 16 + g][k0 + 8 + tig * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sw[slot][rm * 16 + g + 8][k0 + 8 + tig * 2]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
            a0 = bf16x2_to_fp16x2_sm75(a0);
            a1 = bf16x2_to_fp16x2_sm75(a1);
            a2 = bf16x2_to_fp16x2_sm75(a2);
            a3 = bf16x2_to_fp16x2_sm75(a3);
#endif
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                mma_bf16_f32_m16n8k16(acc[rm][nt], a0, a1, a2, a3, b0_h[nt], b1_h[nt]);
            }
        }
        if (c + 1 < c_end) {
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)x_f32; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

} // namespace wide

inline bool launch_bf16_tc_wide(const void* weights, const float* x_f32, float* y,
                                float* scratch, size_t scratch_floats,
                                int K, int N, int T, int sm_major, int sm_count, cudaStream_t s) {
    (void)sm_major;
    if (!tc16_device_supported() || !weights || !x_f32 || !y) return false;
    if (K <= 0 || N <= 0 || (K & 127) != 0 || T <= 0 || T > 32) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u) return false;

    const auto* w = static_cast<const uint16_t*>(weights);
    const int chunks = K >> 7;

    // Use Split-K when N is small/medium (e.g., df_sel_hidden N=256, conv_proj N=1664) to saturate all SMs.
    if (scratch != nullptr && (N & 3) == 0 && N <= 2048 && chunks >= 4) {
        const int n_tiles = (N + 15) / 16;
        int sk = std::min(chunks, std::max(1, sm_count / std::max(1, n_tiles)));
        if (sk > 8) sk = 8;
        if (sk > 1 && static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) <= scratch_floats) {
            const unsigned gx = static_cast<unsigned>(n_tiles);
            const unsigned usk = static_cast<unsigned>(sk);
            const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
            if (T <= 8) pdl::launch(wide::k_bf16_gemm_tc_wide<1, 1, true>, dim3(gx, 1,    usk), dim3(256), 0, s, w, x_f32, scratch, K, N, T, sk);
            else        pdl::launch(wide::k_bf16_gemm_tc_wide<1, 2, true>, dim3(gx, gy16, usk), dim3(256), 0, s, w, x_f32, scratch, K, N, T, sk);
            const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
            pdl::launch(wide::k_tc16_splitk_reduce_f4<0>, dim3((tot4 + 255u) / 256u), dim3(256), 0, s, scratch, y, N, T, sk);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    const int bm = (T <= 16 && N >= 4096) ? 32 : 16;
    const unsigned gx = static_cast<unsigned>((N + bm - 1) / bm);
    if (bm == 32) {
        if (T <= 8) pdl::launch(wide::k_bf16_gemm_tc_wide<2, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x_f32, y, K, N, T, 1);
        else        pdl::launch(wide::k_bf16_gemm_tc_wide<2, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x_f32, y, K, N, T, 1);
    } else {
        if (T <= 8)       pdl::launch(wide::k_bf16_gemm_tc_wide<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x_f32, y, K, N, T, 1);
        else if (T <= 16) pdl::launch(wide::k_bf16_gemm_tc_wide<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x_f32, y, K, N, T, 1);
        else              pdl::launch(wide::k_bf16_gemm_tc_wide<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x_f32, y, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
}
