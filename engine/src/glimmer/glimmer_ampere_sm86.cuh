#pragma once
// engine/src/glimmer/glimmer_ampere_sm86.cuh
// Cleanroom dedicated NVIDIA Ampere (sm_80 / sm_86: RTX 3090, A4000, RTX 3060, A100)
// INT8 Tensor Core verify & batched decode kernels (T = 1..64, 0 spills, <= 48 KiB static SMEM).
//
// Strictly separated from Blackwell / Hopper / Ada / Turing / Volta / Pascal paths.
// Key Ampere sm_86 optimizations:
//   - Double-buffered K=512 cp.async.cg weight slabs + double-buffered vectorized Q8_1 activations
//     (1 __syncthreads() per 512 cols, 100% overlap of weight+act staging with Tensor Core math).
//   - SMEM-resident split 32-bit codebooks for ALL IQ formats (IQ2_S 8 KiB, IQ2_XS 4 KiB,
//     IQ1_S/IQ1_M packed 8 KiB, IQ2_XXS 2 KiB, IQ3_S 2 KiB, IQ3_XXS 1 KiB) -> 0 global LUT misses.
//   - Exact INT32 scale & delta merging across h16=0..1 sub-blocks in IQ2_S, IQ2_XS, IQ1_M, Q2_K, Q3_K
//     (halves FP32 conversions and post-MMA ALU while preserving exact numerical parity).
//   - Full compile-time hf=0..1 unroll and register discipline (<= 64-80 regs, 0 spills -> 3 CTAs/SM
//     on sm_86's 100 KiB SMEM / 65536-reg SM).
//   - 82-SM Ampere grid heuristic (BM=32 for N>=4096 at T<=16, 1-pass BN=32/64 for T=17..64).

#include "glimmer_tc16.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::amp86 {

using tc16::Q81Block;
using tc16::apply_sign_nib4;
using tc16::mma_s8_m16n8k16;
using tc16::mma_s8_m16n8k32;
using tc16::smem_f16_a2;
using tc16::smem_u16_a2;
using tc16::smem_u32_a2;
using tc16::smem_u32_a4;
using tc16::smem_u32_m2;
using tc16::tc16_cp_async_16;
using tc16::tc16_cp_async_commit;
using tc16::tc16_cp_async_wait;
using tc16::tc16_dp4a;
using tc16::unpack_iq4nl_4;
using tc16::unpack_q2_0_4;
using tc16::wide::cp_async_exact_wide;
using tc16::wide::cp_async_slab_wide;
using tc16::wide::fixup_slab_edge;
using tc16::wide::reduce_and_store_wide;
using tc16::wide::stage_grid_split_u64;
using tc16::wide::stage_ksigns_iq2xs;
using tc16::wide::tc16_i32_to_f32;

inline bool is_ampere_sm8x_device() {
    thread_local int8_t cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t st = cached[dev];
    if (st == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 8 && (min == 0 || min == 6)) {
            st = 1;
        } else {
            st = -1;
        }
        cached[dev] = st;
    }
    return st > 0;
}

template <typename KernelT>
inline void prefer_max_smem_once(KernelT kern) {
    static bool configured[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !configured[dev]) {
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        configured[dev] = true;
    }
}

// Stage packed 32-bit iq1s_grid_gpu[2048] (8 KiB) into SMEM using 128-bit uint4 loads (2 loads/thread).
__device__ __forceinline__ void stage_iq1s_grid_u32(uint32_t (&s_iq1s)[2048], int tid) {
    const uint4* src4 = reinterpret_cast<const uint4*>(strata::nemochonk::iq::dev::iq1s_grid_gpu);
    uint4* dst4 = reinterpret_cast<uint4*>(s_iq1s);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        dst4[tid + i * 256] = __ldg(src4 + tid + i * 256);
    }
}

__device__ __forceinline__ uint32_t iq1s_half_from_smem(const uint32_t (&s_iq1s)[2048], uint32_t idx, int half_w) {
    const uint32_t g = s_iq1s[idx];
    return __vsub4((half_w ? (g >> 4) : g) & 0x0F0F0F0Fu, 0x01010101u);
}

// Exact signed int8 scaling for IQ1_M: nibbles in {0, 1, 2} represent {-1, 0, +1};
// for odd scale s in {1, 3, ..., 15}, (u * s) - s fits in {-15 .. +15} with ZERO overflow -> 1x m16n8k32!
__device__ __forceinline__ uint32_t iq1m_scaled_half_from_smem(
    const uint32_t (&s_iq1s)[2048], uint32_t idx, int half_w, uint32_t s) {
    const uint32_t g = s_iq1s[idx];
    const uint32_t u = (half_w ? (g >> 4) : g) & 0x0F0F0F0Fu;
    return __vsub4(u * s, s * 0x01010101u);
}

// Multi-stage 512-col Q8_1 activation stager using __ldg directly (zero PDL overhead on Ampere).
// XQ_STRIDE = 528 (16B aligned uint4 stores) or 516 (4B aligned uint32 stores, saves 768B at BN=64).
// SUM_MODE: 0 = none, 1 = xs32[STAGES][16][BN], 2 = xs16[STAGES][32][BN], 3 = xs8[STAGES][BN][64].
template <int STAGES, int BN, int XQ_STRIDE, int SUM_MODE = 0>
__device__ __forceinline__ void stage_act_k512_ms(
    const Q81Block* __restrict__ xq_tile, int pair, int slot, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[STAGES][BN][XQ_STRIDE], __half (&s_dx)[STAGES][16][BN],
    int16_t (*s_xs32)[16][BN] = nullptr,
    int16_t (*s_xs16)[32][BN] = nullptr,
    int16_t (*s_xs8)[BN][64] = nullptr) {
    for (int idx = tid; idx < BN * 16; idx += 256) {
        const int tk = idx >> 4;
        const int b = idx & 15;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + pair * 16 + b];
            s_dx[slot][b][tk] = __low2half(__ldg(&blk.ds));
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1);
            const uint32_t x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5);
            const uint32_t x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            if constexpr ((XQ_STRIDE & 15) == 0) {
                uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_xq[slot][tk][b * 32]);
                dst32[0] = x0; dst32[1] = x1; dst32[2] = x2; dst32[3] = x3;
                dst32[4] = x4; dst32[5] = x5; dst32[6] = x6; dst32[7] = x7;
            }
            if constexpr (SUM_MODE == 1) {
                int s = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s = tc16_dp4a(0x01010101, static_cast<int>(x1), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x2), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x3), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x4), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x5), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x6), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x7), s);
                s_xs32[slot][b][tk] = static_cast<int16_t>(s);
            } else if constexpr (SUM_MODE == 2) {
                int s0 = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x1), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x2), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x3), s0);
                int s1 = tc16_dp4a(0x01010101, static_cast<int>(x4), 0);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x5), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x6), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x7), s1);
                s_xs16[slot][b * 2 + 0][tk] = static_cast<int16_t>(s0);
                s_xs16[slot][b * 2 + 1][tk] = static_cast<int16_t>(s1);
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[slot][tk][b * 4 + 0] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x1), tc16_dp4a(0x01010101, static_cast<int>(x0), 0)));
                s_xs8[slot][tk][b * 4 + 1] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x3), tc16_dp4a(0x01010101, static_cast<int>(x2), 0)));
                s_xs8[slot][tk][b * 4 + 2] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x5), tc16_dp4a(0x01010101, static_cast<int>(x4), 0)));
                s_xs8[slot][tk][b * 4 + 3] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x7), tc16_dp4a(0x01010101, static_cast<int>(x6), 0)));
            }
        } else {
            s_dx[slot][b][tk] = __float2half(0.0f);
            if constexpr ((XQ_STRIDE & 15) == 0) {
                uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_xq[slot][tk][b * 32]);
#pragma unroll
                for (int k = 0; k < 8; ++k) dst32[k] = 0u;
            }
            if constexpr (SUM_MODE == 1) {
                s_xs32[slot][b][tk] = 0;
            } else if constexpr (SUM_MODE == 2) {
                s_xs16[slot][b * 2 + 0][tk] = 0;
                s_xs16[slot][b * 2 + 1][tk] = 0;
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[slot][tk][b * 4 + 0] = 0;
                s_xs8[slot][tk][b * 4 + 1] = 0;
                s_xs8[slot][tk][b * 4 + 2] = 0;
                s_xs8[slot][tk][b * 4 + 3] = 0;
            }
        }
    }
}

// ============================================================================
// 1. IQ2_S (22, 82B): SMEM split s_grid[2][1024] (8 KiB) + INT32 h16 merge + hoisted acts
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int XQ_STRIDE = 528, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_iq2s(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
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
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][1024];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][XQ_STRIDE];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "k_amp86_iq2s SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_grid_split_u64<1024>(s_grid, strata::nemochonk::iq::c_iq2s_grid, tid);
    stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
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
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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

                const float d0_s = v0 ? (smem_f16_a2(blk0) * 0.125f) : 0.0f;
                const float d1_s = v1 ? (smem_f16_a2(blk1) * 0.125f) : 0.0f;
                const uint8_t scb0 = v0 ? blk0[74 + b] : 0u;
                const uint8_t scb1 = v1 ? blk1[74 + b] : 0u;
                const int32_t s0_0 = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
                const int32_t s0_1 = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
                const int32_t s1_0 = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
                const int32_t s1_1 = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);
                const uint8_t qh0 = v0 ? blk0[66 + b] : 0u;
                const uint8_t qh1 = v1 ? blk1[66 + b] : 0u;

                const uint32_t i0_0 = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l_lo]) | ((static_cast<uint32_t>(qh0 >> (2 * l_lo)) & 3u) << 8)) : 0u;
                const uint32_t i1_0 = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l_lo]) | ((static_cast<uint32_t>(qh1 >> (2 * l_lo)) & 3u) << 8)) : 0u;
                const uint8_t sb0_0 = v0 ? blk0[34 + 4 * b + l_lo] : 0u;
                const uint8_t sb1_0 = v1 ? blk1[34 + 4 * b + l_lo] : 0u;
                const uint32_t a0_0 = v0 ? apply_sign_nib4(my_grid[i0_0], half_w ? (sb0_0 >> 4) : (sb0_0 & 0xFu)) : 0u;
                const uint32_t a1_0 = v1 ? apply_sign_nib4(my_grid[i1_0], half_w ? (sb1_0 >> 4) : (sb1_0 & 0xFu)) : 0u;

                const uint32_t i0_1 = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l_hi]) | ((static_cast<uint32_t>(qh0 >> (2 * l_hi)) & 3u) << 8)) : 0u;
                const uint32_t i1_1 = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l_hi]) | ((static_cast<uint32_t>(qh1 >> (2 * l_hi)) & 3u) << 8)) : 0u;
                const uint8_t sb0_1 = v0 ? blk0[34 + 4 * b + l_hi] : 0u;
                const uint8_t sb1_1 = v1 ? blk1[34 + 4 * b + l_hi] : 0u;
                const uint32_t a0_1 = v0 ? apply_sign_nib4(my_grid[i0_1], half_w ? (sb0_1 >> 4) : (sb0_1 & 0xFu)) : 0u;
                const uint32_t a1_1 = v1 ? apply_sign_nib4(my_grid[i1_1], half_w ? (sb1_1 >> 4) : (sb1_1 & 0xFu)) : 0u;

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0, b1;
                    float dx0, dx1;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }
                    int32_t d0[4] = {0, 0, 0, 0};
                    int32_t d1[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d0, a0_0, a1_0, b0);
                    mma_s8_m16n8k16(d1, a0_1, a1_1, b1);
                    acc[rm][nt][0] = fmaf(d0_s * dx0, static_cast<float>(s0_0 * d0[0] + s0_1 * d1[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(d0_s * dx1, static_cast<float>(s0_0 * d0[1] + s0_1 * d1[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(d1_s * dx0, static_cast<float>(s1_0 * d0[2] + s1_1 * d1[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(d1_s * dx1, static_cast<float>(s1_0 * d0[3] + s1_1 * d1[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 2. IQ2_XS (17, 74B): SMEM split s_grid[2][512] (4 KiB) + INT32 h16 merge + 1-barrier ring
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_iq2xs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 74;
    constexpr int PAIR_BYTES = 148;
    constexpr int SEGS = 10;
    constexpr int STRIDE = 160; // Keeps <2,2,2> SMEM = 32,384 B <= 33.3 KiB -> 3 CTAs/SM on sm_86!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][512];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_amp86_iq2xs SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_grid_split_u64<512>(s_grid, strata::nemochonk::iq::c_iq2xs_grid, tid);
    stage_ksigns_iq2xs(s_ksigns, tid);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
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
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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

                const float d0_s = v0 ? (smem_f16_a2(blk0) * 0.125f) : 0.0f;
                const float d1_s = v1 ? (smem_f16_a2(blk1) * 0.125f) : 0.0f;
                const uint8_t scb0 = v0 ? blk0[66 + b] : 0u;
                const uint8_t scb1 = v1 ? blk1[66 + b] : 0u;
                const int32_t s0_0 = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
                const int32_t s0_1 = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
                const int32_t s1_0 = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
                const int32_t s1_1 = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);

                const uint16_t q0_0 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l_lo) * 2) : 0u;
                const uint16_t q1_0 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l_lo) * 2) : 0u;
                const uint8_t sg0_0 = v0 ? s_ksigns[q0_0 >> 9] : 0u;
                const uint8_t sg1_0 = v1 ? s_ksigns[q1_0 >> 9] : 0u;
                const uint32_t a0_0 = v0 ? apply_sign_nib4(my_grid[q0_0 & 511u], half_w ? (sg0_0 >> 4) : (sg0_0 & 0xFu)) : 0u;
                const uint32_t a1_0 = v1 ? apply_sign_nib4(my_grid[q1_0 & 511u], half_w ? (sg1_0 >> 4) : (sg1_0 & 0xFu)) : 0u;

                const uint16_t q0_1 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l_hi) * 2) : 0u;
                const uint16_t q1_1 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l_hi) * 2) : 0u;
                const uint8_t sg0_1 = v0 ? s_ksigns[q0_1 >> 9] : 0u;
                const uint8_t sg1_1 = v1 ? s_ksigns[q1_1 >> 9] : 0u;
                const uint32_t a0_1 = v0 ? apply_sign_nib4(my_grid[q0_1 & 511u], half_w ? (sg0_1 >> 4) : (sg0_1 & 0xFu)) : 0u;
                const uint32_t a1_1 = v1 ? apply_sign_nib4(my_grid[q1_1 & 511u], half_w ? (sg1_1 >> 4) : (sg1_1 & 0xFu)) : 0u;

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0, b1;
                    float dx0, dx1;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }
                    int32_t d0[4] = {0, 0, 0, 0};
                    int32_t d1[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d0, a0_0, a1_0, b0);
                    mma_s8_m16n8k16(d1, a0_1, a1_1, b1);
                    acc[rm][nt][0] = fmaf(d0_s * dx0, static_cast<float>(s0_0 * d0[0] + s0_1 * d1[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(d0_s * dx1, static_cast<float>(s0_0 * d0[1] + s0_1 * d1[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(d1_s * dx0, static_cast<float>(s1_0 * d0[2] + s1_1 * d1[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(d1_s * dx1, static_cast<float>(s1_0 * d0[3] + s1_1 * d1[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 3. IQ2_XXS (16, 66B): Full hf unroll + 1-barrier ring + 3 CTAs/SM register discipline
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_iq2xxs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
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
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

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
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_amp86_iq2xxs SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_grid_split_u64<256>(s_grid, strata::nemochonk::iq::c_iq2xxs_grid, tid);
    stage_ksigns_iq2xs(s_ksigns, tid);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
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
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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
                    uint32_t b0, b1;
                    float dx0, dx1;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[rm][nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 4. IQ3_XXS (18, 98B) / IQ3_S (21, 110B): Full hf unroll + 1-barrier ring + low regs
// ============================================================================
template <int QTYPE, int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_iq3(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    static_assert(QTYPE == 18 || QTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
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
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_amp86_iq3 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    if constexpr (QTYPE == 18) {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[tid]);
        stage_ksigns_iq2xs(s_ksigns, tid);
    } else {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid]);
        s_grid[tid + 256] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid + 256]);
    }
    stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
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
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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
                    uint32_t b0, b1;
                    float dx0, dx1;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[rm][nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 5. IQ1_M (29, 56B): Pre-scaled signed int8 weights -> 1x m16n8k32 (exact!) + hoisted acts
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_iq1m(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 56;
    constexpr int PAIR_BYTES = 112;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ alignas(16) uint32_t s_iq1s[2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs8[ACT_STAGES][BN][64];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_iq1s) + sizeof(u) <= 49152u, "k_amp86_iq1m SMEM <= 48 KiB");

    cp_async_exact_wide<RM, PAIR_BYTES, 7>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    stage_iq1s_grid_u32(s_iq1s, tid);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 3>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_exact_wide<RM, PAIR_BYTES, 7>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 3>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            const int s8_0 = b_act * 4;
            const int s8_1 = b_act * 4 + 2;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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

                float d0_s = 0.0f, d1_s = 0.0f;
                uint32_t s0_0 = 0u, s0_1 = 0u, s1_0 = 0u, s1_1 = 0u;
                if (v0) {
                    const uint32_t sc01 = smem_u32_a4(blk0 + 48);
                    const uint32_t sc23 = smem_u32_a4(blk0 + 52);
                    const uint16_t k0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                    const uint16_t k1 = static_cast<uint16_t>(sc01 >> 16);
                    const uint16_t k2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                    const uint16_t k3 = static_cast<uint16_t>(sc23 >> 16);
                    const uint16_t su16 = static_cast<uint16_t>((k0 >> 12) | ((k1 >> 8) & 0x00F0u) |
                                                                ((k2 >> 4) & 0x0F00u) | (k3 & 0xF000u));
                    d0_s = __half2float(__ushort_as_half(su16)) * 0.125f;
                    const uint16_t sp = (b < 2) ? k0 : ((b < 4) ? k1 : ((b < 6) ? k2 : k3));
                    const uint32_t sc = static_cast<uint32_t>(sp >> (6 * (b & 1)));
                    s0_0 = 2u * (sc & 7u) + 1u;
                    s0_1 = 2u * ((sc >> 3) & 7u) + 1u;
                }
                if (v1) {
                    const uint32_t sc01 = smem_u32_a4(blk1 + 48);
                    const uint32_t sc23 = smem_u32_a4(blk1 + 52);
                    const uint16_t k0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                    const uint16_t k1 = static_cast<uint16_t>(sc01 >> 16);
                    const uint16_t k2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                    const uint16_t k3 = static_cast<uint16_t>(sc23 >> 16);
                    const uint16_t su16 = static_cast<uint16_t>((k0 >> 12) | ((k1 >> 8) & 0x00F0u) |
                                                                ((k2 >> 4) & 0x0F00u) | (k3 & 0xF000u));
                    d1_s = __half2float(__ushort_as_half(su16)) * 0.125f;
                    const uint16_t sp = (b < 2) ? k0 : ((b < 4) ? k1 : ((b < 6) ? k2 : k3));
                    const uint32_t sc = static_cast<uint32_t>(sp >> (6 * (b & 1)));
                    s1_0 = 2u * (sc & 7u) + 1u;
                    s1_1 = 2u * ((sc >> 3) & 7u) + 1u;
                }

                // Pre-scale signed int8 weights into {-15..+15} so 1x m16n8k32 computes s0*dot0 + s1*dot1 directly!
                const uint8_t qhb0_0 = v0 ? blk0[32 + 2 * b] : 0u;
                const uint8_t qhb1_0 = v1 ? blk1[32 + 2 * b] : 0u;
                const uint32_t i0_0 = v0 ? (static_cast<uint32_t>(blk0[4 * b + l_lo]) | ((static_cast<uint32_t>(qhb0_0) << ((l_lo & 1) ? 4 : 8)) & 0x700u)) : 0u;
                const uint32_t i1_0 = v1 ? (static_cast<uint32_t>(blk1[4 * b + l_lo]) | ((static_cast<uint32_t>(qhb1_0) << ((l_lo & 1) ? 4 : 8)) & 0x700u)) : 0u;
                const uint32_t a0 = v0 ? iq1m_scaled_half_from_smem(s_iq1s, i0_0, half_w, s0_0) : 0u;
                const uint32_t a1 = v1 ? iq1m_scaled_half_from_smem(s_iq1s, i1_0, half_w, s1_0) : 0u;

                const uint8_t qhb0_1 = v0 ? blk0[32 + 2 * b + 1] : 0u;
                const uint8_t qhb1_1 = v1 ? blk1[32 + 2 * b + 1] : 0u;
                const uint32_t i0_1 = v0 ? (static_cast<uint32_t>(blk0[4 * b + l_hi]) | ((static_cast<uint32_t>(qhb0_1) << ((l_hi & 1) ? 4 : 8)) & 0x700u)) : 0u;
                const uint32_t i1_1 = v1 ? (static_cast<uint32_t>(blk1[4 * b + l_hi]) | ((static_cast<uint32_t>(qhb1_1) << ((l_hi & 1) ? 4 : 8)) & 0x700u)) : 0u;
                const uint32_t a2 = v0 ? iq1m_scaled_half_from_smem(s_iq1s, i0_1, half_w, s0_1) : 0u;
                const uint32_t a3 = v1 ? iq1m_scaled_half_from_smem(s_iq1s, i1_1, half_w, s1_1) : 0u;

                const int32_t sd0_0a = (qhb0_0 & 0x08u) ? -static_cast<int32_t>(s0_0) : static_cast<int32_t>(s0_0);
                const int32_t sd0_0b = (qhb0_0 & 0x80u) ? -static_cast<int32_t>(s0_0) : static_cast<int32_t>(s0_0);
                const int32_t sd1_0a = (qhb1_0 & 0x08u) ? -static_cast<int32_t>(s1_0) : static_cast<int32_t>(s1_0);
                const int32_t sd1_0b = (qhb1_0 & 0x80u) ? -static_cast<int32_t>(s1_0) : static_cast<int32_t>(s1_0);
                const int32_t sd0_1a = (qhb0_1 & 0x08u) ? -static_cast<int32_t>(s0_1) : static_cast<int32_t>(s0_1);
                const int32_t sd0_1b = (qhb0_1 & 0x80u) ? -static_cast<int32_t>(s0_1) : static_cast<int32_t>(s0_1);
                const int32_t sd1_1a = (qhb1_1 & 0x08u) ? -static_cast<int32_t>(s1_1) : static_cast<int32_t>(s1_1);
                const int32_t sd1_1b = (qhb1_1 & 0x80u) ? -static_cast<int32_t>(s1_1) : static_cast<int32_t>(s1_1);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0, b1;
                    float dx0, dx1;
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }

                    const uint32_t p0_0 = *reinterpret_cast<const uint32_t*>(&u.act.xs8[aslot][t0][s8_0]);
                    const uint32_t p1_0 = *reinterpret_cast<const uint32_t*>(&u.act.xs8[aslot][t0 + 1][s8_0]);
                    const uint32_t p0_1 = *reinterpret_cast<const uint32_t*>(&u.act.xs8[aslot][t0][s8_1]);
                    const uint32_t p1_1 = *reinterpret_cast<const uint32_t*>(&u.act.xs8[aslot][t0 + 1][s8_1]);
                    const int32_t x0_0a = static_cast<int16_t>(p0_0 & 0xFFFFu), x0_0b = static_cast<int16_t>(p0_0 >> 16);
                    const int32_t x1_0a = static_cast<int16_t>(p1_0 & 0xFFFFu), x1_0b = static_cast<int16_t>(p1_0 >> 16);
                    const int32_t x0_1a = static_cast<int16_t>(p0_1 & 0xFFFFu), x0_1b = static_cast<int16_t>(p0_1 >> 16);
                    const int32_t x1_1a = static_cast<int16_t>(p1_1 & 0xFFFFu), x1_1b = static_cast<int16_t>(p1_1 >> 16);

                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int32_t t00 = (d[0] << 3) + sd0_0a * x0_0a + sd0_0b * x0_0b + sd0_1a * x0_1a + sd0_1b * x0_1b;
                    const int32_t t01 = (d[1] << 3) + sd0_0a * x1_0a + sd0_0b * x1_0b + sd0_1a * x1_1a + sd0_1b * x1_1b;
                    const int32_t t10 = (d[2] << 3) + sd1_0a * x0_0a + sd1_0b * x0_0b + sd1_1a * x0_1a + sd1_1b * x0_1b;
                    const int32_t t11 = (d[3] << 3) + sd1_0a * x1_0a + sd1_0b * x1_0b + sd1_1a * x1_1a + sd1_1b * x1_1b;

                    acc[rm][nt][0] = fmaf(d0_s * dx0, tc16_i32_to_f32(t00), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(d0_s * dx1, tc16_i32_to_f32(t01), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(d1_s * dx0, tc16_i32_to_f32(t10), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(d1_s * dx1, tc16_i32_to_f32(t11), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 3>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 6. IQ1_S (19, 50B): SMEM packed s_iq1s[2048] (8 KiB) + exact INT32 delta + 1-barrier ring
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int XQ_STRIDE = 528>
__global__ void __launch_bounds__(256, 2) k_amp86_iq1s(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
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
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_iq1s[2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][XQ_STRIDE];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs32[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_iq1s) + sizeof(u) <= 49152u, "k_amp86_iq1s SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_iq1s_grid_u32(s_iq1s, tid);
    stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 1>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 1>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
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
                const float dl0 = v0 ? (smem_f16_a2(blk0) * 0.125f * tc16_i32_to_f32(static_cast<int32_t>(2u * ((qhv0 >> 12) & 7u) + 1u))) : 0.0f;
                const float dl1 = v1 ? (smem_f16_a2(blk1) * 0.125f * tc16_i32_to_f32(static_cast<int32_t>(2u * ((qhv1 >> 12) & 7u) + 1u))) : 0.0f;
                const bool neg0 = (qhv0 & 0x8000u) != 0u;
                const bool neg1 = (qhv1 & 0x8000u) != 0u;
                const uint32_t i0l = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_lo)) & 7u) << 8)) : 0u;
                const uint32_t i0h = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_hi)) & 7u) << 8)) : 0u;
                const uint32_t i1l = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_lo)) & 7u) << 8)) : 0u;
                const uint32_t i1h = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_hi)) & 7u) << 8)) : 0u;
                const uint32_t a0 = v0 ? iq1s_half_from_smem(s_iq1s, i0l, half_w) : 0u;
                const uint32_t a2 = v0 ? iq1s_half_from_smem(s_iq1s, i0h, half_w) : 0u;
                const uint32_t a1 = v1 ? iq1s_half_from_smem(s_iq1s, i1l, half_w) : 0u;
                const uint32_t a3 = v1 ? iq1s_half_from_smem(s_iq1s, i1h, half_w) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                    const float dx0 = __low2float(hdx);
                    const float dx1 = __high2float(hdx);
                    const int32_t xs0 = static_cast<int32_t>(u.act.xs32[aslot][b_act][t0]);
                    const int32_t xs1 = static_cast<int32_t>(u.act.xs32[aslot][b_act][t0 + 1]);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[rm][nt][0] = fmaf(dl0 * dx0, tc16_i32_to_f32((d[0] << 3) + (neg0 ? -xs0 : xs0)), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dl0 * dx1, tc16_i32_to_f32((d[1] << 3) + (neg0 ? -xs1 : xs1)), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dl1 * dx0, tc16_i32_to_f32((d[2] << 3) + (neg1 ? -xs0 : xs0)), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dl1 * dx1, tc16_i32_to_f32((d[3] << 3) + (neg1 ? -xs1 : xs1)), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 1>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 7. Q2_K (10, 84B): INT32 h16 merge (scale + min) + 1-barrier ring + 3 CTAs/SM
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_q2k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 84;
    constexpr int PAIR_BYTES = 168;
    constexpr int SEGS = 12;
    constexpr int STRIDE = 192; // Keeps <2,2,2> SMEM = 32,256 B <= 33.3 KiB -> 3 CTAs/SM on sm_86!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs16[ACT_STAGES][32][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_amp86_q2k SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 2>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 2>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            const int h0 = b_act * 2;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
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
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
                const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);

                const uint8_t sc0_0 = v0 ? blk0[2 * b + 0] : 0u;
                const uint8_t sc0_1 = v0 ? blk0[2 * b + 1] : 0u;
                const uint8_t sc1_0 = v1 ? blk1[2 * b + 0] : 0u;
                const uint8_t sc1_1 = v1 ? blk1[2 * b + 1] : 0u;

                const uint32_t raw0_0 = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw0_1 = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + 16 + tig * 4) : 0u;
                const uint32_t raw1_0 = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw1_1 = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + 16 + tig * 4) : 0u;

                // Exact int8 pre-scaling: w in {0..3}, s in {0..15} -> w * s <= 45 <= 127 (0 carry, 1x m16n8k32!)
                const uint32_t s0_0 = sc0_0 & 0xFu, s0_1 = sc0_1 & 0xFu;
                const uint32_t s1_0 = sc1_0 & 0xFu, s1_1 = sc1_1 & 0xFu;
                const int32_t mn0_0 = sc0_0 >> 4, mn0_1 = sc0_1 >> 4;
                const int32_t mn1_0 = sc1_0 >> 4, mn1_1 = sc1_1 >> 4;
                const uint32_t a0 = ((raw0_0 >> shift) & 0x03030303u) * s0_0;
                const uint32_t a2 = ((raw0_1 >> shift) & 0x03030303u) * s0_1;
                const uint32_t a1 = ((raw1_0 >> shift) & 0x03030303u) * s1_0;
                const uint32_t a3 = ((raw1_1 >> shift) & 0x03030303u) * s1_1;

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0, b1;
                    float dx0, dx1;
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (RM > 1) {
                        b0 = b0_h[nt]; b1 = b1_h[nt];
                        dx0 = dx0_h[nt]; dx1 = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                        b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                        dx0 = __low2float(hdx);
                        dx1 = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int32_t xs0_0 = u.act.xs16[aslot][h0][t0], xs0_1 = u.act.xs16[aslot][h0][t0 + 1];
                    const int32_t xs1_0 = u.act.xs16[aslot][h0 + 1][t0], xs1_1 = u.act.xs16[aslot][h0 + 1][t0 + 1];
                    const int32_t tm00 = mn0_0 * xs0_0 + mn0_1 * xs1_0;
                    const int32_t tm01 = mn0_0 * xs0_1 + mn0_1 * xs1_1;
                    const int32_t tm10 = mn1_0 * xs0_0 + mn1_1 * xs1_0;
                    const int32_t tm11 = mn1_0 * xs0_1 + mn1_1 * xs1_1;

                    acc[rm][nt][0] = fmaf(dx0, fmaf(d0_f, tc16_i32_to_f32(d[0]), m0_f * tc16_i32_to_f32(tm00)), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dx1, fmaf(d0_f, tc16_i32_to_f32(d[1]), m0_f * tc16_i32_to_f32(tm01)), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dx0, fmaf(d1_f, tc16_i32_to_f32(d[2]), m1_f * tc16_i32_to_f32(tm10)), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dx1, fmaf(d1_f, tc16_i32_to_f32(d[3]), m1_f * tc16_i32_to_f32(tm11)), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 2>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 8. Q3_K (11, 110B): INT32 h16 merge + compile-time hf unroll + 1-barrier ring + 3 CTAs/SM
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int XQ_STRIDE = 516, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_q3k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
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
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][XQ_STRIDE];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_amp86_q3k SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, s = b & 3;
    const uint32_t hshift = static_cast<uint32_t>(4 * n + s);
    const int t_sc0 = 8 * n + 2 * s;
    auto q3k_sc_i = [](const uint8_t* p, int t) -> int32_t {
        const uint8_t sb_lo = p[96 + (t & 7)];
        const uint8_t sb_hi = p[104 + (t & 3)];
        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
        return static_cast<int32_t>((lo4 | (hi2 << 4)) - 32);
    };

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const float d0_s = v0 ? smem_f16_a2(blk0 + 108) : 0.0f;
                const float d1_s = v1 ? smem_f16_a2(blk1 + 108) : 0.0f;
                const int32_t s0_0 = v0 ? q3k_sc_i(blk0, t_sc0) : 0;
                const int32_t s0_1 = v0 ? q3k_sc_i(blk0, t_sc0 + 1) : 0;
                const int32_t s1_0 = v1 ? q3k_sc_i(blk1, t_sc0) : 0;
                const int32_t s1_1 = v1 ? q3k_sc_i(blk1, t_sc0 + 1) : 0;

                const uint32_t hmw0_0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + tig * 4) : smem_u32_m2(blk0 + tig * 4)) : 0u;
                const uint32_t qsw0_0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 32 + 32 * n + tig * 4) : smem_u32_m2(blk0 + 32 + 32 * n + tig * 4)) : 0u;
                const uint32_t hmw1_0 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + tig * 4) : smem_u32_m2(blk1 + tig * 4)) : 0u;
                const uint32_t qsw1_0 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 32 + 32 * n + tig * 4) : smem_u32_m2(blk1 + 32 + 32 * n + tig * 4)) : 0u;
                const uint32_t a0_0 = ((qsw0_0 >> (2 * s)) & 0x03030303u) | (((~((hmw0_0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                const uint32_t a1_0 = ((qsw1_0 >> (2 * s)) & 0x03030303u) | (((~((hmw1_0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);

                const uint32_t hmw0_1 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 16 + tig * 4) : smem_u32_m2(blk0 + 16 + tig * 4)) : 0u;
                const uint32_t qsw0_1 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 32 + 32 * n + 16 + tig * 4) : smem_u32_m2(blk0 + 32 + 32 * n + 16 + tig * 4)) : 0u;
                const uint32_t hmw1_1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 16 + tig * 4) : smem_u32_m2(blk1 + 16 + tig * 4)) : 0u;
                const uint32_t qsw1_1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 32 + 32 * n + 16 + tig * 4) : smem_u32_m2(blk1 + 32 + 32 * n + 16 + tig * 4)) : 0u;
                const uint32_t a0_1 = ((qsw0_1 >> (2 * s)) & 0x03030303u) | (((~((hmw0_1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                const uint32_t a1_1 = ((qsw1_1 >> (2 * s)) & 0x03030303u) | (((~((hmw1_1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                    const float dx0 = __low2float(hdx);
                    const float dx1 = __high2float(hdx);
                    int32_t d0[4] = {0, 0, 0, 0};
                    int32_t d1[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d0, a0_0, a1_0, b0);
                    mma_s8_m16n8k16(d1, a0_1, a1_1, b1);
                    acc[rm][nt][0] = fmaf(d0_s * dx0, tc16_i32_to_f32(s0_0 * d0[0] + s0_1 * d1[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(d0_s * dx1, tc16_i32_to_f32(s0_0 * d0[1] + s0_1 * d1[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(d1_s * dx0, tc16_i32_to_f32(s1_0 * d0[2] + s1_1 * d1[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(d1_s * dx1, tc16_i32_to_f32(s1_0 * d0[3] + s1_1 * d1[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, XQ_STRIDE, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 9. Q2_0 (42, 72B -> 144B/pair): 1-barrier double-buffered ring + 3 CTAs/SM
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES, int MIN_BLKS = 2>
__global__ void __launch_bounds__(256, MIN_BLKS) k_amp86_q2_0(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 72;
    constexpr int PAIR_BYTES = 144;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_amp86_q2_0 SMEM <= 48 KiB");

    cp_async_exact_wide<RM, PAIR_BYTES, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, q2_off = (b >> 1) * 18, q2_byte_off = (b & 1) * 8;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_exact_wide<RM, PAIR_BYTES, 9>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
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
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                    const float dx0 = __low2float(hdx);
                    const float dx1 = __high2float(hdx);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[rm][nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 10. IQ4_XS (23, 136B -> 272B/pair): 1-barrier double-buffered ring
// ============================================================================
template <int RM, int NTILES, int ACT_STAGES>
__global__ void __launch_bounds__(256, 2) k_amp86_iq4xs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 136;
    constexpr int PAIR_BYTES = 272;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][PAIR_BYTES];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_amp86_iq4xs SMEM <= 48 KiB");

    cp_async_exact_wide<RM, PAIR_BYTES, 17>(sw[0], weights, rbytes, m0, n_out, 0, tid);
    stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        const int aslot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < pairs) {
            cp_async_exact_wide<RM, PAIR_BYTES, 17>(sw[next_slot], weights, rbytes, m0, n_out, p + 1, tid);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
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
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[aslot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[aslot][b_act][t0]);
                    const float dx0 = __low2float(hdx);
                    const float dx1 = __high2float(hdx);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[rm][nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512_ms<ACT_STAGES, BN, 528, 0>(xq_tile, p + 1, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
            tc16_cp_async_wait<0>();
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// Ampere (sm_80 / sm_86) Dedicated Dispatcher (T = 4..64)
// ============================================================================
inline bool launch_amp86_tc(int qtype, const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s, int bm_mode = 0) {
    if (!is_ampere_sm8x_device() || K <= 0 || N <= 0 || (K & 511) != 0 || T <= 0 || T > 64 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0) {
        return false;
    }

    const bool a16 = ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0);
    // Ampere 82-SM optimal BM sizing: BM=32 for N>=4096 at ALL T=4..64 (2x activation reuse + 2-3 CTAs/SM!),
    // BM=16 for N<4096 (maximizes SM saturation on narrow Q/K/V/O projections).
    int bm = 32;
    if (bm_mode == 16) bm = 16;
    else if (bm_mode == 32) bm = 32;
    else if (N < 4096) bm = 16;
    else bm = 32;

    const unsigned gx16 = static_cast<unsigned>((N + 15) / 16);
    const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);

    switch (qtype) {
    case 22: // IQ2_S
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2s<2, 1, 2, 528, 3>);
                k_amp86_iq2s<2, 1, 2, 528, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2s<2, 2, 2, 528, 2>);
                k_amp86_iq2s<2, 2, 2, 528, 2><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2s<2, 4, 1, 528, 2>);
                k_amp86_iq2s<2, 4, 1, 528, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2s<1, 1, 2, 528, 3>);
                k_amp86_iq2s<1, 1, 2, 528, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2s<1, 2, 2, 528, 3>);
                k_amp86_iq2s<1, 2, 2, 528, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq2s<1, 4, 2, 516, 2>);
                k_amp86_iq2s<1, 4, 2, 516, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2s<1, 8, 1, 516, 2>);
                k_amp86_iq2s<1, 8, 1, 516, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 17: // IQ2_XS
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2xs<2, 1, 2, 3>);
                k_amp86_iq2xs<2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2xs<2, 2, 2, 3>);
                k_amp86_iq2xs<2, 2, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2xs<2, 4, 1, 2>);
                k_amp86_iq2xs<2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2xs<1, 1, 2, 3>);
                k_amp86_iq2xs<1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2xs<1, 2, 2, 3>);
                k_amp86_iq2xs<1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq2xs<1, 4, 2, 2>);
                k_amp86_iq2xs<1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2xs<1, 8, 1, 2>);
                k_amp86_iq2xs<1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 16: // IQ2_XXS
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2xxs<2, 1, 2, 3>);
                k_amp86_iq2xxs<2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2xxs<2, 2, 2, 3>);
                k_amp86_iq2xxs<2, 2, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2xxs<2, 4, 1, 2>);
                k_amp86_iq2xxs<2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq2xxs<1, 1, 2, 3>);
                k_amp86_iq2xxs<1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq2xxs<1, 2, 2, 3>);
                k_amp86_iq2xxs<1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq2xxs<1, 4, 2, 2>);
                k_amp86_iq2xxs<1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq2xxs<1, 8, 1, 2>);
                k_amp86_iq2xxs<1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 18: // IQ3_XXS
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq3<18, 2, 1, 2, 3>);
                k_amp86_iq3<18, 2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq3<18, 2, 2, 2, 3>);
                k_amp86_iq3<18, 2, 2, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq3<18, 2, 4, 1, 2>);
                k_amp86_iq3<18, 2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq3<18, 1, 1, 2, 3>);
                k_amp86_iq3<18, 1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq3<18, 1, 2, 2, 3>);
                k_amp86_iq3<18, 1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq3<18, 1, 4, 2, 2>);
                k_amp86_iq3<18, 1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq3<18, 1, 8, 1, 2>);
                k_amp86_iq3<18, 1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 21: // IQ3_S
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq3<21, 2, 1, 2, 3>);
                k_amp86_iq3<21, 2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq3<21, 2, 2, 2, 2>);
                k_amp86_iq3<21, 2, 2, 2, 2><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq3<21, 2, 4, 1, 2>);
                k_amp86_iq3<21, 2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq3<21, 1, 1, 2, 3>);
                k_amp86_iq3<21, 1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq3<21, 1, 2, 2, 3>);
                k_amp86_iq3<21, 1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq3<21, 1, 4, 2, 2>);
                k_amp86_iq3<21, 1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq3<21, 1, 8, 1, 2>);
                k_amp86_iq3<21, 1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 29: // IQ1_M
        if (!a16) return false;
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq1m<2, 1, 2, 3>);
                k_amp86_iq1m<2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq1m<2, 2, 2, 2>);
                k_amp86_iq1m<2, 2, 2, 2><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq1m<2, 4, 1, 2>);
                k_amp86_iq1m<2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq1m<1, 1, 2, 3>);
                k_amp86_iq1m<1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq1m<1, 2, 2, 3>);
                k_amp86_iq1m<1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq1m<1, 4, 1, 2>);
                k_amp86_iq1m<1, 4, 1, 2><<<dim3(gx16, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 19: // IQ1_S
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq1s<2, 1, 2, 528>);
                k_amp86_iq1s<2, 1, 2, 528><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq1s<2, 2, 2, 528>);
                k_amp86_iq1s<2, 2, 2, 528><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq1s<2, 4, 1, 528>);
                k_amp86_iq1s<2, 4, 1, 528><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq1s<1, 1, 2, 528>);
                k_amp86_iq1s<1, 1, 2, 528><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq1s<1, 2, 2, 528>);
                k_amp86_iq1s<1, 2, 2, 528><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq1s<1, 4, 1, 528>);
                k_amp86_iq1s<1, 4, 1, 528><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq1s<1, 8, 1, 516>);
                k_amp86_iq1s<1, 8, 1, 516><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 10: // Q2_K
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q2k<2, 1, 2, 3>);
                k_amp86_q2k<2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q2k<2, 2, 2, 3>);
                k_amp86_q2k<2, 2, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q2k<2, 4, 1, 2>);
                k_amp86_q2k<2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q2k<1, 1, 2, 3>);
                k_amp86_q2k<1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q2k<1, 2, 2, 3>);
                k_amp86_q2k<1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_q2k<1, 4, 2, 2>);
                k_amp86_q2k<1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q2k<1, 8, 1, 2>);
                k_amp86_q2k<1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 11: // Q3_K
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q3k<2, 1, 2, 516, 3>);
                k_amp86_q3k<2, 1, 2, 516, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q3k<2, 2, 2, 516, 3>);
                k_amp86_q3k<2, 2, 2, 516, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q3k<2, 4, 1, 528, 2>);
                k_amp86_q3k<2, 4, 1, 528, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q3k<1, 1, 2, 528, 3>);
                k_amp86_q3k<1, 1, 2, 528, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q3k<1, 2, 2, 528, 3>);
                k_amp86_q3k<1, 2, 2, 528, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_q3k<1, 4, 2, 528, 2>);
                k_amp86_q3k<1, 4, 2, 528, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q3k<1, 8, 1, 528, 2>);
                k_amp86_q3k<1, 8, 1, 528, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 42: // Q2_0
        if (!a16) return false;
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q2_0<2, 1, 2, 3>);
                k_amp86_q2_0<2, 1, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q2_0<2, 2, 2, 3>);
                k_amp86_q2_0<2, 2, 2, 3><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q2_0<2, 4, 1, 2>);
                k_amp86_q2_0<2, 4, 1, 2><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_q2_0<1, 1, 2, 3>);
                k_amp86_q2_0<1, 1, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_q2_0<1, 2, 2, 3>);
                k_amp86_q2_0<1, 2, 2, 3><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_q2_0<1, 4, 2, 2>);
                k_amp86_q2_0<1, 4, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_q2_0<1, 8, 1, 2>);
                k_amp86_q2_0<1, 8, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    case 23: // IQ4_XS
        if (!a16) return false;
        if (bm >= 32) {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq4xs<2, 1, 2>);
                k_amp86_iq4xs<2, 1, 2><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq4xs<2, 2, 2>);
                k_amp86_iq4xs<2, 2, 2><<<dim3(gx32, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq4xs<2, 4, 1>);
                k_amp86_iq4xs<2, 4, 1><<<dim3(gx32, gy32), 256, 0, s>>>(w, x, y, K, N, T);
            }
        } else {
            if (T <= 8) {
                prefer_max_smem_once(k_amp86_iq4xs<1, 1, 2>);
                k_amp86_iq4xs<1, 1, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 16) {
                prefer_max_smem_once(k_amp86_iq4xs<1, 2, 2>);
                k_amp86_iq4xs<1, 2, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else if (T <= 32) {
                prefer_max_smem_once(k_amp86_iq4xs<1, 4, 2>);
                k_amp86_iq4xs<1, 4, 2><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            } else {
                prefer_max_smem_once(k_amp86_iq4xs<1, 8, 1>);
                k_amp86_iq4xs<1, 8, 1><<<dim3(gx16, 1), 256, 0, s>>>(w, x, y, K, N, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;

    default:
        return false;
    }
}

} // namespace strata::glimmer::amp86
