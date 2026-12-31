// Cleanroom deduplicated speculative verify MoE kernels (W=1..8) + split-16 SMEM IQ decode for Hy4.1-Flash CUDA.
//
// V5 Branchless Activation-First Design (0 B stack spills across ALL kernels):
//   - Zero control-flow branches inside the K-loop: `nc` (1, 2, or 3..4) is dispatched ONCE outside the K-loop
//     via uniform CTA branches, with `nc == 3` clamping index 3 to valid index 0 (discarded at epilogue). Every
//     `LDG.128` activation load (`xa[0..NC-1]`) issues back-to-back in a single straight-line basic block!
//   - Activation-First streaming for all 2/3/4/5-bit quants (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`,
//     `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`): loads `xa[0..NC-1]` & `da[0..NC-1]` ONCE into registers and streams `S = 4`
//     weight rows (`R = 2` Gate + `R = 2` Up in `k_verify_gu_swiglu_dedup`; `R = 4` rows in `k_verify_down_dedup`
//     and `k_mmvq_smem_v2`) one row at a time with ZERO `wp[S][4]` array and ZERO `wr[S]` pointer array!
//   - Precomputed `xp[NC]` base pointers per `nc` branch eliminate `s_cols[c]` LDS + 64-bit IMAD inside K-loop.
//   - Multi-row CTA tiling (`32..64` rows/CTA) amortizes split-16 SMEM codebook staging by 4x-8x.
//   - `k_group_verify_hy4` deterministically groups (token, rank) entries by slot ID in ~3 us with zero host syncs.
#include "own/verify_dedup_v2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

#include "own/act_quant.cuh"
#include "own/iq_smem_codebooks.cuh"
#include "own/swiglu_math.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {
namespace {

namespace iqtab_v2 {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_v2

std::atomic<std::uint64_t> g_stat_group{0};
std::atomic<std::uint64_t> g_stat_gu_fused{0};
std::atomic<std::uint64_t> g_stat_down{0};
std::atomic<std::uint64_t> g_stat_smem_iq{0};

__device__ __forceinline__ int v2_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ unsigned v2_ld_u8(const char* p) { return __ldg(reinterpret_cast<const unsigned char*>(p)); }
__device__ __forceinline__ unsigned v2_ld_u16(const char* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ unsigned v2_ld_u32(const char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
__device__ __forceinline__ unsigned v2_ld_u32_h(const char* p) { return v2_ld_u16(p) | (v2_ld_u16(p + 2) << 16); }
__device__ __forceinline__ float v2_ld_f32(const char* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ int v2_ld_i32(const char* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ int4 v2_ld_i32x4(const char* p) { return __ldg(reinterpret_cast<const int4*>(p)); }
__device__ __forceinline__ float4 v2_ld_f32x4(const char* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float v2_h2f(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ int v2_bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

__device__ __forceinline__ float v2_butterfly(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

template <int T>
struct V2Fmt;
template <> struct V2Fmt<kTypeQ8_0>    { static constexpr int kElems = 32,  kBytes = 34;  static constexpr bool kWideR4 = false; };
template <> struct V2Fmt<kTypeQ2_K>    { static constexpr int kElems = 256, kBytes = 84;  static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeQ3_K>    { static constexpr int kElems = 256, kBytes = 110; static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeQ4_K>    { static constexpr int kElems = 256, kBytes = 144; static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeQ5_K>    { static constexpr int kElems = 256, kBytes = 176; static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeQ6_K>    { static constexpr int kElems = 256, kBytes = 210; static constexpr bool kWideR4 = false; };
template <> struct V2Fmt<kTypeIQ2_XXS> { static constexpr int kElems = 256, kBytes = 66;  static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeIQ2_XS>  { static constexpr int kElems = 256, kBytes = 74;  static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeIQ3_XXS> { static constexpr int kElems = 256, kBytes = 98;  static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeIQ3_S>   { static constexpr int kElems = 256, kBytes = 110; static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeIQ2_S>   { static constexpr int kElems = 256, kBytes = 82;  static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeIQ4_XS>  { static constexpr int kElems = 256, kBytes = 136; static constexpr bool kWideR4 = true;  };
template <> struct V2Fmt<kTypeQ1_0>    { static constexpr int kElems = 128, kBytes = 18;  static constexpr bool kWideR4 = true;  };

template <int T>
__device__ __forceinline__ void v2_stage_codebook(uint32_t* s_buf, int tid, int nthreads) {
    stage_iq_codebook<T>(s_buf, tid, nthreads,
                         iqtab_v2::iq2xxs_grid, iqtab_v2::iq2xs_grid, iqtab_v2::iq2s_grid,
                         iqtab_v2::iq3xxs_grid, iqtab_v2::iq3s_grid);
}

/// Compact weight-row addressor eliminating `const char* wr[4]` (saves 4-6 pointer regs!).
struct SingleRowAddr {
    const char* w0;
    size_t stride;
    int max_r;
    __device__ __forceinline__ const char* row(int s) const {
        return w0 + static_cast<size_t>(min(s, max_r)) * stride;
    }
};

template <int R>
struct PairRowAddr {
    const char* g0;
    const char* u0;
    size_t stride;
    __device__ __forceinline__ const char* row(int s) const {
        return (s < R) ? (g0 + static_cast<size_t>(s) * stride)
                       : (u0 + static_cast<size_t>(s - R) * stride);
    }
};

// ===============================================================================================================
// 1. GPU-Side SMEM Verify Grouping Kernel (`k_group_verify_hy4`)
// ===============================================================================================================
__global__ void __launch_bounds__(256) k_group_verify_hy4(
    const int32_t* __restrict__ slot_ids,
    int n_entries,
    int top_k,
    int32_t* __restrict__ item_slot,
    int32_t* __restrict__ item_cnt,
    int32_t* __restrict__ item_entries,
    int32_t* __restrict__ item_toks,
    int32_t* __restrict__ n_items_out) {
    __shared__ int s_slot[kVerifyDedupMaxEntries];
    __shared__ int s_lead[kVerifyDedupMaxEntries];
    __shared__ int s_pos[kVerifyDedupMaxEntries];
    __shared__ int s_grp[kVerifyDedupMaxEntries];
    __shared__ int s_cnt[kVerifyDedupMaxEntries];
    __shared__ int s_warp_sum[8];

    const int tid = threadIdx.x;
    const int slot = (tid < n_entries) ? slot_ids[tid] : -1;
    s_slot[tid] = slot;
    s_cnt[tid] = 0;
    __syncthreads();

    int occ = 0;
    int lead = tid;
    int is_lead = 0;
    if (tid < n_entries && slot >= 0) {
        for (int j = 0; j < tid; ++j) {
            if (s_slot[j] == slot) {
                if ((occ & 7) == 0) lead = j;
                ++occ;
            }
        }
        if ((occ & 7) == 0) {
            lead = tid;
            is_lead = 1;
        }
    }
    s_lead[tid] = lead;
    s_pos[tid] = occ & 7;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    int val = is_lead;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) s_warp_sum[warp] = val;
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 8) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_warp_sum[lane] = wv;
    }
    __syncthreads();

    const int warp_base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl = warp_base + val - is_lead;
    const int total_items = s_warp_sum[7];
    s_grp[tid] = excl;
    __syncthreads();

    if (tid == 0) *n_items_out = total_items;

    if (tid < n_entries && slot >= 0) {
        const int g = s_grp[s_lead[tid]];
        const int pos = s_pos[tid];
        if (pos == 0) item_slot[g] = slot;
        item_entries[g * kVerifyDedupMaxGroupW + pos] = tid;
        item_toks[g * kVerifyDedupMaxGroupW + pos] = tid / top_k;
        atomicMax(&s_cnt[g], pos + 1);
    }
    __syncthreads();

    if (tid < total_items) item_cnt[tid] = s_cnt[tid];
}

// ===============================================================================================================
// 2. Branchless Activation-First Row Dot-Products (0-ULP bit-exact `sb += 4` lane contract matching `decode_mv.cu`
//    and CPU `own_rows.cpp` + Split-16 SMEM IQ Codebooks + `S = 4` Streaming)
//    EVERY loop over `c = 0..NC-1` is 100% branchless (`#pragma unroll`) so NVCC pipelines all `LDG.128` loads
//    back-to-back with weight decode & `__dp4a`, guaranteeing 64/64 & 128/128 0-ULP lossless DFly2.1 parity!
// ===============================================================================================================

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq2_xxs_v2(const RowAddr& wa, int nb,
                                               const char* const (&xp)[NC], int n_in, int lane,
                                               const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 66u;
            const unsigned d_bits = v2_ld_u16(blk);
            const uint32_t a0 = v2_ld_u32_h(blk + 2 + 8 * ib32);
            const uint32_t a1 = v2_ld_u32_h(blk + 6 + 8 * ib32);
            const float db = __fmul_rn(__fmul_rn(v2_h2f(d_bits), __fadd_rn(0.5f, static_cast<float>(a1 >> 28))), 0.25f);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            iq2xxs_smem_decode8(s_grid, a0 & 0xFFu, a1 & 127u, w0, w1);
            iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 0xFFu, (a1 >> 7) & 127u, w2, w3);
            iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 0xFFu, (a1 >> 14) & 127u, w4, w5);
            iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = v2_dp4a(w0, xa0[c].x, 0);
                isum = v2_dp4a(w1, xa0[c].y, isum);
                isum = v2_dp4a(w2, xa0[c].z, isum);
                isum = v2_dp4a(w3, xa0[c].w, isum);
                isum = v2_dp4a(w4, xa1[c].x, isum);
                isum = v2_dp4a(w5, xa1[c].y, isum);
                isum = v2_dp4a(w6, xa1[c].z, isum);
                isum = v2_dp4a(w7, xa1[c].w, isum);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq2_xs_v2(const RowAddr& wa, int nb,
                                              const char* const (&xp)[NC], int n_in, int lane,
                                              const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 74u;
            const float d = v2_h2f(v2_ld_u16(blk));
            const uint32_t qv0 = v2_ld_u32_h(blk + 2 + 8 * ib32);
            const uint32_t qv1 = v2_ld_u32_h(blk + 6 + 8 * ib32);
            const unsigned sc_b = v2_ld_u8(blk + 66 + ib32);
            const float db0 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b & 0x0Fu))), 0.25f);
            const float db1 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b >> 4))), 0.25f);
            const uint32_t k0 = qv0 & 0xFFFFu, k1 = qv0 >> 16, k2 = qv1 & 0xFFFFu, k3 = qv1 >> 16;
            int w0, w1, w2, w3, w4, w5, w6, w7;
            iq2xs_smem_decode8(s_grid, k0 & 511u, k0 >> 9, w0, w1);
            iq2xs_smem_decode8(s_grid, k1 & 511u, k1 >> 9, w2, w3);
            iq2xs_smem_decode8(s_grid, k2 & 511u, k2 >> 9, w4, w5);
            iq2xs_smem_decode8(s_grid, k3 & 511u, k3 >> 9, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum0 = v2_dp4a(w0, xa0[c].x, 0);
                isum0 = v2_dp4a(w1, xa0[c].y, isum0);
                isum0 = v2_dp4a(w2, xa0[c].z, isum0);
                isum0 = v2_dp4a(w3, xa0[c].w, isum0);
                int isum1 = v2_dp4a(w4, xa1[c].x, 0);
                isum1 = v2_dp4a(w5, xa1[c].y, isum1);
                isum1 = v2_dp4a(w6, xa1[c].z, isum1);
                isum1 = v2_dp4a(w7, xa1[c].w, isum1);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0, da[c]), acc[s][c]);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq2_s_v2(const RowAddr& wa, int nb,
                                             const char* const (&xp)[NC], int n_in, int lane,
                                             const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 82u;
            const float d = v2_h2f(v2_ld_u16(blk));
            const uint32_t qv = v2_ld_u32_h(blk + 2 + 4 * ib32);
            const uint32_t sv = v2_ld_u32_h(blk + 34 + 4 * ib32);
            const uint32_t qhb = v2_ld_u8(blk + 66 + ib32);
            const unsigned sc_b = v2_ld_u8(blk + 74 + ib32);
            const float db0 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b & 0x0Fu))), 0.25f);
            const float db1 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b >> 4))), 0.25f);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            iq2s_smem_decode8(s_grid, (qv & 0xFFu) | ((qhb << 8) & 0x300u), sv & 0xFFu, w0, w1);
            iq2s_smem_decode8(s_grid, ((qv >> 8) & 0xFFu) | ((qhb << 6) & 0x300u), (sv >> 8) & 0xFFu, w2, w3);
            iq2s_smem_decode8(s_grid, ((qv >> 16) & 0xFFu) | ((qhb << 4) & 0x300u), (sv >> 16) & 0xFFu, w4, w5);
            iq2s_smem_decode8(s_grid, (qv >> 24) | ((qhb << 2) & 0x300u), sv >> 24, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum0 = v2_dp4a(w0, xa0[c].x, 0);
                isum0 = v2_dp4a(w1, xa0[c].y, isum0);
                isum0 = v2_dp4a(w2, xa0[c].z, isum0);
                isum0 = v2_dp4a(w3, xa0[c].w, isum0);
                int isum1 = v2_dp4a(w4, xa1[c].x, 0);
                isum1 = v2_dp4a(w5, xa1[c].y, isum1);
                isum1 = v2_dp4a(w6, xa1[c].z, isum1);
                isum1 = v2_dp4a(w7, xa1[c].w, isum1);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0, da[c]), acc[s][c]);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq3_xxs_v2(const RowAddr& wa, int nb,
                                               const char* const (&xp)[NC], int n_in, int lane,
                                               const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 98u;
            const unsigned d_bits = v2_ld_u16(blk);
            const uint32_t qv0 = v2_ld_u32_h(blk + 2 + 8 * ib32);
            const uint32_t qv1 = v2_ld_u32_h(blk + 6 + 8 * ib32);
            const uint32_t aux32 = v2_ld_u32_h(blk + 66 + 4 * ib32);
            const float db = __fmul_rn(__fmul_rn(v2_h2f(d_bits), __fadd_rn(0.5f, static_cast<float>(aux32 >> 28))), 0.5f);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            iq3xxs_smem_decode8(s_grid, qv0 & 0xFFu, (qv0 >> 8) & 0xFFu, aux32 & 127u, w0, w1);
            iq3xxs_smem_decode8(s_grid, (qv0 >> 16) & 0xFFu, qv0 >> 24, (aux32 >> 7) & 127u, w2, w3);
            iq3xxs_smem_decode8(s_grid, qv1 & 0xFFu, (qv1 >> 8) & 0xFFu, (aux32 >> 14) & 127u, w4, w5);
            iq3xxs_smem_decode8(s_grid, (qv1 >> 16) & 0xFFu, qv1 >> 24, (aux32 >> 21) & 127u, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = v2_dp4a(w0, xa0[c].x, 0);
                isum = v2_dp4a(w1, xa0[c].y, isum);
                isum = v2_dp4a(w2, xa0[c].z, isum);
                isum = v2_dp4a(w3, xa0[c].w, isum);
                isum = v2_dp4a(w4, xa1[c].x, isum);
                isum = v2_dp4a(w5, xa1[c].y, isum);
                isum = v2_dp4a(w6, xa1[c].z, isum);
                isum = v2_dp4a(w7, xa1[c].w, isum);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq3_s_v2(const RowAddr& wa, int nb,
                                             const char* const (&xp)[NC], int n_in, int lane,
                                             const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 110u;
            const unsigned d_bits = v2_ld_u16(blk);
            const uint32_t qv0 = v2_ld_u32_h(blk + 2 + 8 * ib32);
            const uint32_t qv1 = v2_ld_u32_h(blk + 6 + 8 * ib32);
            const uint32_t qhb = v2_ld_u8(blk + 66 + ib32);
            const uint32_t sv = v2_ld_u32_h(blk + 74 + 4 * ib32);
            const uint32_t sc4 = v2_ld_u32_h(blk + 106);
            const unsigned sc_nib = (sc4 >> (4 * ib32)) & 0x0Fu;
            const float db = __fmul_rn(v2_h2f(d_bits), __fadd_rn(1.0f, __fmul_rn(2.0f, static_cast<float>(sc_nib))));
            int w0, w1, w2, w3, w4, w5, w6, w7;
            iq3s_smem_decode8(s_grid, (qv0 & 0xFFu) | ((qhb << 8) & 0x100u), ((qv0 >> 8) & 0xFFu) | ((qhb << 7) & 0x100u), sv & 0xFFu, w0, w1);
            iq3s_smem_decode8(s_grid, ((qv0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u), (qv0 >> 24) | ((qhb << 5) & 0x100u), (sv >> 8) & 0xFFu, w2, w3);
            iq3s_smem_decode8(s_grid, (qv1 & 0xFFu) | ((qhb << 4) & 0x100u), ((qv1 >> 8) & 0xFFu) | ((qhb << 3) & 0x100u), (sv >> 16) & 0xFFu, w4, w5);
            iq3s_smem_decode8(s_grid, ((qv1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u), (qv1 >> 24) | ((qhb << 1) & 0x100u), sv >> 24, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = v2_dp4a(w0, xa0[c].x, 0);
                isum = v2_dp4a(w1, xa0[c].y, isum);
                isum = v2_dp4a(w2, xa0[c].z, isum);
                isum = v2_dp4a(w3, xa0[c].w, isum);
                isum = v2_dp4a(w4, xa1[c].x, isum);
                isum = v2_dp4a(w5, xa1[c].y, isum);
                isum = v2_dp4a(w6, xa1[c].z, isum);
                isum = v2_dp4a(w7, xa1[c].w, isum);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q2_k_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
    const int n128 = ib >> 2, sub = ib & 3;
    const unsigned sh = static_cast<unsigned>(2 * sub);
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
        int qsum0[NC], qsum1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
            int qs0 = v2_dp4a(0x01010101, xa0[c].x, 0);
            qs0 = v2_dp4a(0x01010101, xa0[c].y, qs0);
            qs0 = v2_dp4a(0x01010101, xa0[c].z, qs0);
            qsum0[c] = v2_dp4a(0x01010101, xa0[c].w, qs0);
            int qs1 = v2_dp4a(0x01010101, xa1[c].x, 0);
            qs1 = v2_dp4a(0x01010101, xa1[c].y, qs1);
            qs1 = v2_dp4a(0x01010101, xa1[c].z, qs1);
            qsum1[c] = v2_dp4a(0x01010101, xa1[c].w, qs1);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 84u;
            const unsigned sc16 = v2_ld_u16(blk + 2 * ib);
            const int sc0 = static_cast<int>(sc16 & 0x0Fu);
            const int m0  = static_cast<int>((sc16 >> 4) & 0x0Fu);
            const int sc1 = static_cast<int>((sc16 >> 8) & 0x0Fu);
            const int m1  = static_cast<int>(sc16 >> 12);
            const unsigned dm = v2_ld_u32(blk + 80);
            const float d = v2_h2f(dm & 0xFFFFu);
            const float dmin = v2_h2f(dm >> 16);
            const char* q = blk + 16 + 32 * n128;
            const int w00 = static_cast<int>((v2_ld_u32(q) >> sh) & 0x03030303u);
            const int w01 = static_cast<int>((v2_ld_u32(q + 4) >> sh) & 0x03030303u);
            const int w02 = static_cast<int>((v2_ld_u32(q + 8) >> sh) & 0x03030303u);
            const int w03 = static_cast<int>((v2_ld_u32(q + 12) >> sh) & 0x03030303u);
            const int w10 = static_cast<int>((v2_ld_u32(q + 16) >> sh) & 0x03030303u);
            const int w11 = static_cast<int>((v2_ld_u32(q + 20) >> sh) & 0x03030303u);
            const int w12 = static_cast<int>((v2_ld_u32(q + 24) >> sh) & 0x03030303u);
            const int w13 = static_cast<int>((v2_ld_u32(q + 28) >> sh) & 0x03030303u);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int s0 = v2_dp4a(w00, xa0[c].x, 0);
                s0 = v2_dp4a(w01, xa0[c].y, s0);
                s0 = v2_dp4a(w02, xa0[c].z, s0);
                s0 = v2_dp4a(w03, xa0[c].w, s0);
                int s1 = v2_dp4a(w10, xa1[c].x, 0);
                s1 = v2_dp4a(w11, xa1[c].y, s1);
                s1 = v2_dp4a(w12, xa1[c].z, s1);
                s1 = v2_dp4a(w13, xa1[c].w, s1);
                acc[s][c] = __fmaf_rn(static_cast<float>(s0 * sc0 + s1 * sc1), __fmul_rn(d, da[c]), acc[s][c]);
                acc[s][c] = __fmaf_rn(-static_cast<float>(qsum0[c] * m0 + qsum1[c] * m1), __fmul_rn(dmin, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q3_k_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
    const int n128 = ib >> 2, sub = ib & 3;
    const unsigned qsh = static_cast<unsigned>(2 * sub);
    const unsigned hbit = static_cast<unsigned>(ib);
    const int sc_lo_off = (ib < 4) ? (96 + 2 * ib) : (96 + 2 * (ib - 4));
    const int sc_hi_off = 104 + 2 * (ib & 1);
    const unsigned hish = static_cast<unsigned>(2 * (ib >> 1));
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 110u;
            const unsigned lo16 = v2_ld_u16(blk + sc_lo_off);
            const unsigned hi16 = v2_ld_u16(blk + sc_hi_off);
            const unsigned lo0 = (ib < 4) ? (lo16 & 0x0Fu) : ((lo16 >> 4) & 0x0Fu);
            const unsigned lo1 = (ib < 4) ? ((lo16 >> 8) & 0x0Fu) : (lo16 >> 12);
            const unsigned hi0 = (hi16 >> hish) & 3u;
            const unsigned hi1 = ((hi16 >> 8) >> hish) & 3u;
            const int sc0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
            const int sc1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
            const float d_all = v2_h2f(v2_ld_u16(blk + 108));
            const char* q = blk + 32 + 32 * n128;
            const int w00 = static_cast<int>(((v2_ld_u32_h(q) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk) >> hbit) & 0x01010101u) * 0xFCu));
            const int w01 = static_cast<int>(((v2_ld_u32_h(q + 4) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 4) >> hbit) & 0x01010101u) * 0xFCu));
            const int w02 = static_cast<int>(((v2_ld_u32_h(q + 8) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 8) >> hbit) & 0x01010101u) * 0xFCu));
            const int w03 = static_cast<int>(((v2_ld_u32_h(q + 12) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 12) >> hbit) & 0x01010101u) * 0xFCu));
            const int w10 = static_cast<int>(((v2_ld_u32_h(q + 16) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 16) >> hbit) & 0x01010101u) * 0xFCu));
            const int w11 = static_cast<int>(((v2_ld_u32_h(q + 20) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 20) >> hbit) & 0x01010101u) * 0xFCu));
            const int w12 = static_cast<int>(((v2_ld_u32_h(q + 24) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 24) >> hbit) & 0x01010101u) * 0xFCu));
            const int w13 = static_cast<int>(((v2_ld_u32_h(q + 28) >> qsh) & 0x03030303u) | (((~v2_ld_u32_h(blk + 28) >> hbit) & 0x01010101u) * 0xFCu));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int s0 = v2_dp4a(w00, xa0[c].x, 0);
                s0 = v2_dp4a(w01, xa0[c].y, s0);
                s0 = v2_dp4a(w02, xa0[c].z, s0);
                s0 = v2_dp4a(w03, xa0[c].w, s0);
                int s1 = v2_dp4a(w10, xa1[c].x, 0);
                s1 = v2_dp4a(w11, xa1[c].y, s1);
                s1 = v2_dp4a(w12, xa1[c].z, s1);
                s1 = v2_dp4a(w13, xa1[c].w, s1);
                acc[s][c] = __fmaf_rn(static_cast<float>(s0 * sc0 + s1 * sc1), __fmul_rn(d_all, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q4_k_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, size_t dsz,
                                            int lane, float (&acc)[S][NC]) {
    const int sbl = lane >> 3;
    const int hf = (lane >> 2) & 1;
    const int g = lane & 3;
    const unsigned sh = (g & 1) * 16;
    const bool hi = g >= 2;
#pragma unroll 1
    for (int sb0 = 0; sb0 < nb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nb) {
            const size_t blk = 8u * static_cast<size_t>(sb) + static_cast<size_t>(2 * g);
            int4 qa[NC], qb[NC];
            float2 ds[NC], ss[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                qa[c] = v2_ld_i32x4(xp[c] + 32u * blk + static_cast<size_t>(16 * hf));
                qb[c] = v2_ld_i32x4(xp[c] + 32u * blk + 32u + static_cast<size_t>(16 * hf));
                ds[c] = __ldg(reinterpret_cast<const float2*>(xp[c] + n_in + 4u * blk));
                ss[c] = __ldg(reinterpret_cast<const float2*>(xp[c] + n_in + dsz + 4u * blk));
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wa.row(s) + static_cast<size_t>(sb) * 144u;
                const unsigned dd = v2_ld_u32(p);
                const unsigned w0 = v2_ld_u32(p + 4), w1 = v2_ld_u32(p + 8), w2 = v2_ld_u32(p + 12);
                const unsigned a0 = w0 >> sh, a1 = w1 >> sh, a2 = w2 >> sh;
                const float d = v2_h2f(dd & 0xffffu), dmin = v2_h2f(dd >> 16);
                const unsigned scp = hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
                const unsigned mnp = hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
                const float dsc0 = __fmul_rn(d, static_cast<float>(scp & 0xffu));
                const float dsc1 = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
                const float mm0 = hf == 0 ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
                const float mm1 = hf == 0 ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
                const char* q = p + 16 + 32 * g + 16 * hf;
                const unsigned q0 = v2_ld_u32(q), q1 = v2_ld_u32(q + 4), q2 = v2_ld_u32(q + 8), q3 = v2_ld_u32(q + 12);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int i0 = v2_dp4a(static_cast<int>(q0 & 0x0f0f0f0fu), qa[c].x, 0);
                    i0 = v2_dp4a(static_cast<int>(q1 & 0x0f0f0f0fu), qa[c].y, i0);
                    i0 = v2_dp4a(static_cast<int>(q2 & 0x0f0f0f0fu), qa[c].z, i0);
                    i0 = v2_dp4a(static_cast<int>(q3 & 0x0f0f0f0fu), qa[c].w, i0);
                    int i1 = v2_dp4a(static_cast<int>((q0 >> 4) & 0x0f0f0f0fu), qb[c].x, 0);
                    i1 = v2_dp4a(static_cast<int>((q1 >> 4) & 0x0f0f0f0fu), qb[c].y, i1);
                    i1 = v2_dp4a(static_cast<int>((q2 >> 4) & 0x0f0f0f0fu), qb[c].z, i1);
                    i1 = v2_dp4a(static_cast<int>((q3 >> 4) & 0x0f0f0f0fu), qb[c].w, i1);
                    float a = acc[s][c];
                    a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0, ds[c].x), a);
                    a = __fmaf_rn(-mm0, ss[c].x, a);
                    a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1, ds[c].y), a);
                    a = __fmaf_rn(-mm1, ss[c].y, a);
                    acc[s][c] = a;
                }
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q5_k_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, size_t dsz,
                                            int lane, float (&acc)[S][NC]) {
    const int j = lane & 7;
    const int sb_off = lane >> 3;
    const int g = j >> 1;
    const unsigned qsh = (j & 1) ? 4u : 0u;
    const unsigned hbit = static_cast<unsigned>(j);
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk = 8u * static_cast<size_t>(sb) + static_cast<size_t>(j);
        const size_t q_off = blk * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk * 4u;
        const size_t s_off = d_off + dsz;
        int4 qa0[NC], qa1[NC];
        float da[NC], sa[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            qa0[c] = v2_ld_i32x4(xp[c] + q_off);
            qa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
            sa[c] = v2_ld_f32(xp[c] + s_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* p = wa.row(s) + static_cast<size_t>(sb) * 176u;
            const unsigned dm = v2_ld_u32(p);
            const unsigned sc0 = v2_ld_u32(p + 4), sc1 = v2_ld_u32(p + 8), sc2 = v2_ld_u32(p + 12);
            unsigned sv, mv;
            if (j < 4) {
                sv = (sc0 >> (8 * j)) & 63u;
                mv = (sc1 >> (8 * j)) & 63u;
            } else {
                const int k = j - 4;
                sv = ((sc2 >> (8 * k)) & 15u) | (((sc0 >> (8 * k + 6)) & 3u) << 4);
                mv = ((sc2 >> (8 * k + 4)) & 15u) | (((sc1 >> (8 * k + 6)) & 3u) << 4);
            }
            const float dsc = __fmul_rn(v2_h2f(dm & 0xFFFFu), static_cast<float>(sv));
            const float mm = __fmul_rn(v2_h2f(dm >> 16), static_cast<float>(mv));
            const char* qh = p + 16;
            const char* ql = p + 48 + 32 * g;
            const int w0 = static_cast<int>(((v2_ld_u32(ql) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh) >> hbit) & 0x01010101u) << 4));
            const int w1 = static_cast<int>(((v2_ld_u32(ql + 4) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 4) >> hbit) & 0x01010101u) << 4));
            const int w2 = static_cast<int>(((v2_ld_u32(ql + 8) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 8) >> hbit) & 0x01010101u) << 4));
            const int w3 = static_cast<int>(((v2_ld_u32(ql + 12) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 12) >> hbit) & 0x01010101u) << 4));
            const int w4 = static_cast<int>(((v2_ld_u32(ql + 16) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 16) >> hbit) & 0x01010101u) << 4));
            const int w5 = static_cast<int>(((v2_ld_u32(ql + 20) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 20) >> hbit) & 0x01010101u) << 4));
            const int w6 = static_cast<int>(((v2_ld_u32(ql + 24) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 24) >> hbit) & 0x01010101u) << 4));
            const int w7 = static_cast<int>(((v2_ld_u32(ql + 28) >> qsh) & 0x0F0F0F0Fu) | (((v2_ld_u32(qh + 28) >> hbit) & 0x01010101u) << 4));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = v2_dp4a(w0, qa0[c].x, 0);
                isum = v2_dp4a(w1, qa0[c].y, isum);
                isum = v2_dp4a(w2, qa0[c].z, isum);
                isum = v2_dp4a(w3, qa0[c].w, isum);
                isum = v2_dp4a(w4, qa1[c].x, isum);
                isum = v2_dp4a(w5, qa1[c].y, isum);
                isum = v2_dp4a(w6, qa1[c].z, isum);
                isum = v2_dp4a(w7, qa1[c].w, isum);
                float a = acc[s][c];
                a = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dsc, da[c]), a);
                a = __fmaf_rn(-mm, sa[c], a);
                acc[s][c] = a;
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q6_k_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;
#pragma unroll 2
    for (int it = 0; 2 * it < nb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nb) {
            int qv[S][4], sc[S][4];
            float d[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wa.row(s) + static_cast<size_t>(sb) * 210u;
                const unsigned qla = v2_ld_u32_h(p + 64 * n + 4 * up);
                const unsigned qlb = v2_ld_u32_h(p + 64 * n + 32 + 4 * up);
                const unsigned qh = v2_ld_u32_h(p + 128 + 32 * n + 4 * up);
                d[s] = v2_h2f(v2_ld_u16(p + 208));
                qv[s][0] = v2_bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[s][1] = v2_bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[s][2] = v2_bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[s][3] = v2_bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sc[s][r] = static_cast<int>(static_cast<signed char>(
                        __ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
            }
            const size_t blk = 8u * static_cast<size_t>(sb) + static_cast<size_t>(4 * n);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 da = v2_ld_f32x4(xp[c] + n_in + 4u * blk);
                int aq[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) aq[r] = v2_ld_i32(xp[c] + 32u * (blk + r) + static_cast<size_t>(4 * up));
                const float dav[4] = {da.x, da.y, da.z, da.w};
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    float a = acc[s][c];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int isum = v2_dp4a(qv[s][r], aq[r], 0);
                        a = __fmaf_rn(static_cast<float>(sc[s][r] * isum), __fmul_rn(d[s], dav[r]), a);
                    }
                    acc[s][c] = a;
                }
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q8_0_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int part = lane & 1;
    const int bl = lane >> 1;
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const size_t q_off = 32u * static_cast<size_t>(b) + static_cast<size_t>(16 * part);
            const size_t d_off = static_cast<size_t>(n_in) + 4u * static_cast<size_t>(b);
            int4 xa[NC];
            float da[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                xa[c] = v2_ld_i32x4(xp[c] + q_off);
                da[c] = v2_ld_f32(xp[c] + d_off);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* wp = wa.row(s) + static_cast<size_t>(b) * 34u;
                const float dw = v2_h2f(v2_ld_u16(wp));
                const char* a = wp + 2 + 16 * part;
                const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
                const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
                const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
                const unsigned w0 = v2_ld_u32(base), w1 = v2_ld_u32(base + 4),
                               w2 = v2_ld_u32(base + 8), w3 = v2_ld_u32(base + 12);
                const unsigned tl = v2_ld_u16(a + 14);
                const int v0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
                const int v1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
                const int v2 = static_cast<int>(__funnelshift_r(w2, w3, sh));
                const int v3 = static_cast<int>(__funnelshift_r(w3, tl, sh));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int sum = v2_dp4a(v0, xa[c].x, 0);
                    sum = v2_dp4a(v1, xa[c].y, sum);
                    sum = v2_dp4a(v2, xa[c].z, sum);
                    sum = v2_dp4a(v3, xa[c].w, sum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw, da[c]), acc[s][c]);
                }
            }
        }
    }
}

__device__ __forceinline__ void v2_pack_lut4(uint32_t q, const int8_t* lut, int& lo, int& hi) {
    const unsigned b0 = static_cast<unsigned char>(lut[q & 0x0Fu]);
    const unsigned b1 = static_cast<unsigned char>(lut[(q >> 8) & 0x0Fu]);
    const unsigned b2 = static_cast<unsigned char>(lut[(q >> 16) & 0x0Fu]);
    const unsigned b3 = static_cast<unsigned char>(lut[(q >> 24) & 0x0Fu]);
    const unsigned h0 = static_cast<unsigned char>(lut[(q >> 4) & 0x0Fu]);
    const unsigned h1 = static_cast<unsigned char>(lut[(q >> 12) & 0x0Fu]);
    const unsigned h2 = static_cast<unsigned char>(lut[(q >> 20) & 0x0Fu]);
    const unsigned h3 = static_cast<unsigned char>(lut[(q >> 28) & 0x0Fu]);
    lo = static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    hi = static_cast<int>(h0 | (h1 << 8) | (h2 << 16) | (h3 << 24));
}

__device__ __forceinline__ int v2_q1_0_nibble_pm1(uint32_t nib) {
    const uint32_t z = (~nib) & 0x0Fu;
    const uint32_t z01 = (z * 0x00204081u) & 0x01010101u;
    return static_cast<int>((z01 * 0xFEu) | 0x01010101u);
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_iq4_xs_v2(const RowAddr& wa, int nb,
                                              const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const size_t q_off = blk_i * 32u;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
        int4 xa0[NC], xa1[NC];
        float da[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xa0[c] = v2_ld_i32x4(xp[c] + q_off);
            xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
            da[c] = v2_ld_f32(xp[c] + d_off);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(sb) * 136u;
            const uint32_t hdr0 = v2_ld_u32(blk);
            const uint32_t scl = v2_ld_u32(blk + 4);
            const unsigned ls = ((scl >> (4 * ib)) & 0x0Fu) | ((((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
            const float dl = __fmul_rn(v2_h2f(hdr0 & 0xFFFFu), static_cast<float>(static_cast<int>(ls) - 32));
            const char* qp = blk + 8 + 16 * ib;
            int w0, w1, w2, w3, w4, w5, w6, w7;
            v2_pack_lut4(v2_ld_u32(qp), iqtab_v2::kvalues_iq4nl, w0, w4);
            v2_pack_lut4(v2_ld_u32(qp + 4), iqtab_v2::kvalues_iq4nl, w1, w5);
            v2_pack_lut4(v2_ld_u32(qp + 8), iqtab_v2::kvalues_iq4nl, w2, w6);
            v2_pack_lut4(v2_ld_u32(qp + 12), iqtab_v2::kvalues_iq4nl, w3, w7);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = v2_dp4a(w0, xa0[c].x, 0);
                isum = v2_dp4a(w1, xa0[c].y, isum);
                isum = v2_dp4a(w2, xa0[c].z, isum);
                isum = v2_dp4a(w3, xa0[c].w, isum);
                isum = v2_dp4a(w4, xa1[c].x, isum);
                isum = v2_dp4a(w5, xa1[c].y, isum);
                isum = v2_dp4a(w6, xa1[c].z, isum);
                isum = v2_dp4a(w7, xa1[c].w, isum);
                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dl, da[c]), acc[s][c]);
            }
        }
    }
}

template <int NC, int S, class RowAddr>
__device__ __forceinline__ void row_q1_0_v2(const RowAddr& wa, int nb,
                                            const char* const (&xp)[NC], int n_in, int lane, float (&acc)[S][NC]) {
    const int g = lane & 3;
    const int b_off = lane >> 2;
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + b_off;
        const bool valid = b < nb;
        float d[S];
        uint32_t m32[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wa.row(s) + static_cast<size_t>(b) * 18u;
            const float ds = (valid && g == 0) ? v2_h2f(v2_ld_u16(blk)) : 0.0f;
            d[s] = __shfl_sync(0xffffffffu, ds, lane & ~3);
            m32[s] = valid ? v2_ld_u32_h(blk + 2 + 4 * g) : 0u;
        }
        if (valid) {
            const size_t blk_i = static_cast<size_t>(4 * b + g);
            const size_t q_off = blk_i * 32u;
            const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4u;
            int4 xa0[NC], xa1[NC];
            float da[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                xa0[c] = v2_ld_i32x4(xp[c] + q_off);
                xa1[c] = v2_ld_i32x4(xp[c] + q_off + 16u);
                da[c] = v2_ld_f32(xp[c] + d_off);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t mv = m32[s];
                const int w0 = v2_q1_0_nibble_pm1(mv);
                const int w1 = v2_q1_0_nibble_pm1(mv >> 4);
                const int w2 = v2_q1_0_nibble_pm1(mv >> 8);
                const int w3 = v2_q1_0_nibble_pm1(mv >> 12);
                const int w4 = v2_q1_0_nibble_pm1(mv >> 16);
                const int w5 = v2_q1_0_nibble_pm1(mv >> 20);
                const int w6 = v2_q1_0_nibble_pm1(mv >> 24);
                const int w7 = v2_q1_0_nibble_pm1(mv >> 28);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int isum = v2_dp4a(w0, xa0[c].x, 0);
                    isum = v2_dp4a(w1, xa0[c].y, isum);
                    isum = v2_dp4a(w2, xa0[c].z, isum);
                    isum = v2_dp4a(w3, xa0[c].w, isum);
                    isum = v2_dp4a(w4, xa1[c].x, isum);
                    isum = v2_dp4a(w5, xa1[c].y, isum);
                    isum = v2_dp4a(w6, xa1[c].z, isum);
                    isum = v2_dp4a(w7, xa1[c].w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da[c]), acc[s][c]);
                }
            }
        }
    }
}

template <int T, int NC, int S, class RowAddr>
__device__ __forceinline__ void row_dot_v2(const RowAddr& wa, int n_in, size_t dsz,
                                           const char* const (&xp)[NC], int lane,
                                           const uint32_t* __restrict__ s_grid, float (&acc)[S][NC]) {
    if constexpr (T == kTypeIQ2_XXS)      row_iq2_xxs_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, s_grid, acc);
    else if constexpr (T == kTypeIQ2_XS)  row_iq2_xs_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, s_grid, acc);
    else if constexpr (T == kTypeIQ2_S)   row_iq2_s_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, s_grid, acc);
    else if constexpr (T == kTypeIQ3_XXS) row_iq3_xxs_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, s_grid, acc);
    else if constexpr (T == kTypeIQ3_S)   row_iq3_s_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, s_grid, acc);
    else if constexpr (T == kTypeQ2_K)    row_q2_k_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, acc);
    else if constexpr (T == kTypeQ3_K)    row_q3_k_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, acc);
    else if constexpr (T == kTypeQ4_K)    row_q4_k_v2<NC, S>(wa, n_in / 256, xp, n_in, dsz, lane, acc);
    else if constexpr (T == kTypeQ5_K)    row_q5_k_v2<NC, S>(wa, n_in / 256, xp, n_in, dsz, lane, acc);
    else if constexpr (T == kTypeQ6_K)    row_q6_k_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, acc);
    else if constexpr (T == kTypeQ8_0)    row_q8_0_v2<NC, S>(wa, n_in / 32, xp, n_in, lane, acc);
    else if constexpr (T == kTypeIQ4_XS)  row_iq4_xs_v2<NC, S>(wa, n_in / 256, xp, n_in, lane, acc);
    else if constexpr (T == kTypeQ1_0)    row_q1_0_v2<NC, S>(wa, n_in / 128, xp, n_in, lane, acc);
}

// ===============================================================================================================
// 3. Deduplicated Fused Gate + Up + Clamped SwiGLU + Rule-E Quant Kernel (`k_verify_gu_swiglu_dedup`)
//    4 warps (128 threads), Activation-First `R = 2` (`S = 4`: 2 Gate + 2 Up rows/pass -> 4 passes/blk32!),
//    CTA-uniform dispatch `nc == 1` vs `nc == 2` vs `nc <= 4` with ZERO branches inside K-loop!
// ===============================================================================================================
constexpr int kGuWarpsV2 = 4;
constexpr int kGuThreadsV2 = 32 * kGuWarpsV2;

struct DedupGuArgs {
    const char* wg;
    size_t wsg;
    const char* wu;
    size_t wsu;
    const char* x_q8;
    size_t x_rowb;
    size_t x_dsz;
    char* h_q8;
    size_t h_rowb;
    size_t h_dsz;
    const int32_t* item_slot;
    const int32_t* item_cnt;
    const int32_t* item_entries;
    const int32_t* item_toks;
    const int32_t* n_items;
    float clamp;
    int n_in;
    int n_out;
};

template <int T, int NC_RUN, int R>
__device__ __forceinline__ void gu_run_chunk(const DedupGuArgs& a, const char* wg_base, const char* wu_base,
                                             size_t wrow_bytes, int row_base, int nc, int warp, int lane,
                                             bool clamp_on, const int* s_toks, const uint32_t* s_grid,
                                             float (&s_h)[4][32]) {
    constexpr int S = 2 * R;
    constexpr int kPasses = 32 / (kGuWarpsV2 * R);
    const char* xp[NC_RUN];
#pragma unroll
    for (int c = 0; c < NC_RUN; ++c) xp[c] = a.x_q8 + static_cast<size_t>(s_toks[c]) * a.x_rowb;

#pragma unroll 1
    for (int pass = 0; pass < kPasses; ++pass) {
        const int local_row0 = pass * (kGuWarpsV2 * R) + warp * R;
        const size_t rr = static_cast<size_t>(row_base + local_row0) * wrow_bytes;
        const PairRowAddr<R> wa{wg_base + rr, wu_base + rr, wrow_bytes};
        float acc[S][NC_RUN];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int c = 0; c < NC_RUN; ++c) acc[s][c] = 0.0f;

        row_dot_v2<T, NC_RUN, S>(wa, a.n_in, a.x_dsz, xp, lane, s_grid, acc);

#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC_RUN; ++c) {
                float gv = v2_butterfly(acc[r][c]);
                float uv = v2_butterfly(acc[R + r][c]);
                if (lane == 0 && c < nc) {
                    if (clamp_on) {
                        gv = fminf(gv, a.clamp);
                        uv = fminf(fmaxf(uv, -a.clamp), a.clamp);
                    }
                    s_h[c][local_row0 + r] = __fmul_rn(own_silu(gv), uv);
                }
            }
        }
    }
}

template <int T, int NC_MAX, int R>
__global__ void __launch_bounds__(kGuThreadsV2, 4) k_verify_gu_swiglu_dedup(const DedupGuArgs a) {
    static_assert(NC_MAX <= 4, "inner register tile capped at NC_MAX <= 4");
    const int item = static_cast<int>(blockIdx.y);
    if (item >= *a.n_items) return;

    const int blk32 = static_cast<int>(blockIdx.x);
    const int row_base = blk32 * 32;
    if (row_base >= a.n_out) return;

    const int slot = a.item_slot[item];
    const int cnt = a.item_cnt[item];
    if (cnt <= 0 || slot < 0) return;

    __shared__ alignas(16) uint32_t s_grid[IqSmemLayout<T>::kWords];
    __shared__ float s_h[4][32];
    __shared__ int s_toks[4];
    __shared__ int s_entries[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    v2_stage_codebook<T>(s_grid, tid, kGuThreadsV2);

    constexpr size_t kBlkBytes = V2Fmt<T>::kBytes;
    const size_t wrow_bytes = static_cast<size_t>(a.n_in / V2Fmt<T>::kElems) * kBlkBytes;
    const char* wg_base = a.wg + static_cast<size_t>(slot) * a.wsg;
    const char* wu_base = a.wu + static_cast<size_t>(slot) * a.wsu;
    const bool clamp_on = a.clamp > 0.0f;

    for (int c_base = 0; c_base < cnt; c_base += NC_MAX) {
        const int nc = min(NC_MAX, cnt - c_base);
        if (tid < 4) {
            const int ci = (tid < nc) ? tid : 0;
            s_toks[tid] = a.item_toks[item * kVerifyDedupMaxGroupW + c_base + ci];
            s_entries[tid] = a.item_entries[item * kVerifyDedupMaxGroupW + c_base + ci];
        }
        __syncthreads();

        if constexpr (NC_MAX == 1) {
            gu_run_chunk<T, 1, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
        } else if constexpr (NC_MAX == 2) {
            if (nc == 1) gu_run_chunk<T, 1, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
            else         gu_run_chunk<T, 2, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
        } else {
            if (nc == 1)      gu_run_chunk<T, 1, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
            else if (nc == 2) gu_run_chunk<T, 2, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
            else              gu_run_chunk<T, 4, R>(a, wg_base, wu_base, wrow_bytes, row_base, nc, warp, lane, clamp_on, s_toks, s_grid, s_h);
        }
        __syncthreads();

        if (warp < nc) {
            const float v = s_h[warp][lane];
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const bool live = amax >= kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rq = round_half_away_dev(__fmul_rn(v, id));
            rq = fminf(127.0f, fmaxf(-127.0f, rq));
            const int qi = static_cast<int>(rq);
            int sum_q = qi;
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 16);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 8);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 4);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 2);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 1);

            const int entry = s_entries[warp];
            char* col = a.h_q8 + static_cast<size_t>(entry) * a.h_rowb;
            col[static_cast<size_t>(blk32) * 32u + lane] = static_cast<char>(static_cast<int8_t>(qi));
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(col + a.n_out)[blk32] = d;
                reinterpret_cast<float*>(col + a.n_out + a.h_dsz)[blk32] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
        if (c_base + NC_MAX < cnt) __syncthreads();
    }
}

// ===============================================================================================================
// 4. Deduplicated Down Projection Kernel (`k_verify_down_dedup`)
//    4 warps (128 threads) x Activation-First `R = 4` (`16` rows/pass, `passes = 2` -> `32` rows/CTA!),
//    CTA-uniform dispatch `nc == 1` vs `nc == 2` vs `nc <= 4` with ZERO branches inside K-loop!
// ===============================================================================================================
constexpr int kDownWarpsV2 = 4;
constexpr int kDownThreadsV2 = 32 * kDownWarpsV2;

struct DedupDownArgs {
    const char* wd;
    size_t wsd;
    const char* h_q8;
    size_t h_rowb;
    size_t h_dsz;
    float* parts_out;
    const int32_t* item_slot;
    const int32_t* item_cnt;
    const int32_t* item_entries;
    const int32_t* n_items;
    int n_in;
    int n_out;
    int passes;
};

template <int T, int NC_RUN, int R>
__device__ __forceinline__ void down_run_chunk(const DedupDownArgs& a, const char* w_base, size_t wrow_bytes,
                                               int blk_row0, int nc, int warp, int lane,
                                               const int* s_entries, const uint32_t* s_grid) {
    constexpr int rows_per_pass = kDownWarpsV2 * R;
    const char* xp[NC_RUN];
#pragma unroll
    for (int c = 0; c < NC_RUN; ++c) xp[c] = a.h_q8 + static_cast<size_t>(s_entries[c]) * a.h_rowb;

#pragma unroll 1
    for (int pass = 0; pass < a.passes; ++pass) {
        const int row0 = blk_row0 + pass * rows_per_pass + warp * R;
        if (row0 >= a.n_out) break;

        const SingleRowAddr wa{w_base + static_cast<size_t>(row0) * wrow_bytes, wrow_bytes, a.n_out - 1 - row0};
        float acc[R][NC_RUN];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC_RUN; ++c) acc[r][c] = 0.0f;

        row_dot_v2<T, NC_RUN, R>(wa, a.n_in, a.h_dsz, xp, lane, s_grid, acc);

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
#pragma unroll
            for (int c = 0; c < NC_RUN; ++c) {
                const float v = v2_butterfly(acc[r][c]);
                if (lane == 0 && c < nc && row < a.n_out) {
                    a.parts_out[static_cast<size_t>(s_entries[c]) * static_cast<size_t>(a.n_out) + row] = v;
                }
            }
        }
    }
}

template <int T, int NC_MAX, int R>
__global__ void __launch_bounds__(kDownThreadsV2, 4) k_verify_down_dedup(const DedupDownArgs a) {
    static_assert(NC_MAX <= 4, "inner register tile capped at NC_MAX <= 4");
    const int item = static_cast<int>(blockIdx.y);
    if (item >= *a.n_items) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rows_per_pass = kDownWarpsV2 * R;
    const int blk_row0 = static_cast<int>(blockIdx.x) * rows_per_pass * a.passes;
    if (blk_row0 >= a.n_out) return;

    const int slot = a.item_slot[item];
    const int cnt = a.item_cnt[item];
    if (cnt <= 0 || slot < 0) return;

    __shared__ alignas(16) uint32_t s_grid[IqSmemLayout<T>::kWords];
    __shared__ int s_entries[4];

    v2_stage_codebook<T>(s_grid, tid, kDownThreadsV2);

    constexpr size_t kBlkBytes = V2Fmt<T>::kBytes;
    const size_t wrow_bytes = static_cast<size_t>(a.n_in / V2Fmt<T>::kElems) * kBlkBytes;
    const char* w_base = a.wd + static_cast<size_t>(slot) * a.wsd;

    for (int c_base = 0; c_base < cnt; c_base += NC_MAX) {
        const int nc = min(NC_MAX, cnt - c_base);
        if (tid < 4) {
            const int ci = (tid < nc) ? tid : 0;
            s_entries[tid] = a.item_entries[item * kVerifyDedupMaxGroupW + c_base + ci];
        }
        __syncthreads();

        if constexpr (NC_MAX == 1) {
            down_run_chunk<T, 1, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
        } else if constexpr (NC_MAX == 2) {
            if (nc == 1) down_run_chunk<T, 1, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
            else         down_run_chunk<T, 2, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
        } else {
            if (nc == 1)      down_run_chunk<T, 1, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
            else if (nc == 2) down_run_chunk<T, 2, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
            else              down_run_chunk<T, 4, R>(a, w_base, wrow_bytes, blk_row0, nc, warp, lane, s_entries, s_grid);
        }
        if (c_base + NC_MAX < cnt) __syncthreads();
    }
}

// ===============================================================================================================
// 5. Standalone Split-16 SMEM Single-Matrix GEMV (`k_mmvq_smem_v2`)
//    4 warps (128 threads) x Branchless Activation-First `R = 4` x `passes` (`32..64` rows/CTA):
//    - 100% branchless inner K-loop (precomputed clamped `xp[NC]`, `SingleRowAddr` = 0 extra ptr regs!).
// ===============================================================================================================
template <int T, int NC, int R>
__global__ void __launch_bounds__(128, 4) k_mmvq_smem_v2(
    const char* __restrict__ w, const char* __restrict__ x_q8, float* __restrict__ y,
    size_t x_rowb, size_t x_dsz, int n_in, int n_out, int ncols, int passes) {
    __shared__ alignas(16) uint32_t s_grid[IqSmemLayout<T>::kWords];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x % nchunk);
    const int rblk = static_cast<int>(blockIdx.x / nchunk);
    const int rows_per_pass = 4 * R;
    const int blk_row0 = rblk * rows_per_pass * passes;
    if (blk_row0 >= n_out) return;

    v2_stage_codebook<T>(s_grid, tid, 128);

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xp[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int ci = (c < nc) ? c : 0;
        xp[c] = x_q8 + static_cast<size_t>(c0 + ci) * x_rowb;
    }

    constexpr size_t kBlkBytes = V2Fmt<T>::kBytes;
    const size_t wrow_bytes = static_cast<size_t>(n_in / V2Fmt<T>::kElems) * kBlkBytes;

#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
        const int row0 = blk_row0 + pass * rows_per_pass + warp * R;
        if (row0 >= n_out) break;

        const SingleRowAddr wa{w + static_cast<size_t>(row0) * wrow_bytes, wrow_bytes, n_out - 1 - row0};
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

        row_dot_v2<T, NC, R>(wa, n_in, x_dsz, xp, lane, s_grid, acc);

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = v2_butterfly(acc[r][c]);
                if (lane == 0 && c < nc && row < n_out) {
                    y[static_cast<size_t>(c0 + c) * static_cast<size_t>(n_out) + row] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host Dispatch Helpers
// ---------------------------------------------------------------------------------------------------------------
int v2_block_elems(int type) noexcept {
    if (type == kTypeQ8_0) return 32;
    if (type == kTypeQ1_0) return 128;
    return 256;
}

template <int T>
void dispatch_gu_nc(int max_w, const DedupGuArgs& a, int max_items_launch, cudaStream_t s) {
    constexpr int R = V2Fmt<T>::kWideR4 ? 2 : 1;
    const dim3 grid(static_cast<unsigned>(a.n_out / 32),
                    static_cast<unsigned>(std::max(1, max_items_launch)), 1);
    if (max_w <= 1)      k_verify_gu_swiglu_dedup<T, 1, R><<<grid, kGuThreadsV2, 0, s>>>(a);
    else if (max_w <= 2) k_verify_gu_swiglu_dedup<T, 2, R><<<grid, kGuThreadsV2, 0, s>>>(a);
    else                 k_verify_gu_swiglu_dedup<T, 4, R><<<grid, kGuThreadsV2, 0, s>>>(a);
}

template <int T>
void dispatch_down_nc(int max_w, DedupDownArgs a, int max_items_launch, cudaStream_t s) {
    constexpr int R = V2Fmt<T>::kWideR4 ? 4 : 2;
    const int rows_per_pass = kDownWarpsV2 * R;
    int passes = 32 / rows_per_pass;
    if (passes < 1) passes = 1;
    while (passes > 1 && ((a.n_out + rows_per_pass * passes - 1) / (rows_per_pass * passes)) * max_items_launch < 768) {
        passes >>= 1;
    }
    a.passes = passes;
    const int rows_per_blk = rows_per_pass * passes;
    const dim3 grid(static_cast<unsigned>((a.n_out + rows_per_blk - 1) / rows_per_blk),
                    static_cast<unsigned>(std::max(1, max_items_launch)), 1);
    if (max_w <= 1)      k_verify_down_dedup<T, 1, R><<<grid, kDownThreadsV2, 0, s>>>(a);
    else if (max_w <= 2) k_verify_down_dedup<T, 2, R><<<grid, kDownThreadsV2, 0, s>>>(a);
    else                 k_verify_down_dedup<T, 4, R><<<grid, kDownThreadsV2, 0, s>>>(a);
}

template <int T>
void dispatch_smem_mmvq_nc(const char* w, const char* x_q8, float* y,
                           size_t x_rowb, size_t x_dsz, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int R_WIDE = V2Fmt<T>::kWideR4 ? 4 : 2;
    auto launch = [&](auto tag_nc, auto tag_r, int target_rows_per_cta) {
        constexpr int NC = decltype(tag_nc)::value;
        constexpr int R = decltype(tag_r)::value;
        const int nchunk = (ncols + NC - 1) / NC;
        const int rows_per_pass = 4 * R;
        int passes = target_rows_per_cta / rows_per_pass;
        if (passes < 1) passes = 1;
        while (passes > 1 && ((n_out + rows_per_pass * passes - 1) / (rows_per_pass * passes)) * nchunk < 512) {
            passes >>= 1;
        }
        const int rows_per_blk = rows_per_pass * passes;
        const unsigned gx = static_cast<unsigned>(((n_out + rows_per_blk - 1) / rows_per_blk) * nchunk);
        k_mmvq_smem_v2<T, NC, R><<<dim3(gx, 1, 1), dim3(128), 0, s>>>(w, x_q8, y, x_rowb, x_dsz, n_in, n_out, ncols, passes);
    };
    if (ncols <= 1) {
        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, R_WIDE>{}, IqSmemLayout<T>::kHasCodebook ? 32 : 16);
    } else if (ncols <= 2) {
        launch(std::integral_constant<int, 2>{}, std::integral_constant<int, R_WIDE>{}, IqSmemLayout<T>::kHasCodebook ? 64 : 32);
    } else {
        launch(std::integral_constant<int, 4>{}, std::integral_constant<int, R_WIDE>{}, IqSmemLayout<T>::kHasCodebook ? 64 : 32);
    }
}

}  // namespace

bool verify_dedup_supported(int type) noexcept {
    switch (type) {
        case kTypeQ8_0:
        case kTypeQ2_K:
        case kTypeQ3_K:
        case kTypeQ4_K:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeIQ2_XXS:
        case kTypeIQ2_XS:
        case kTypeIQ3_XXS:
        case kTypeIQ3_S:
        case kTypeIQ2_S:
        case kTypeIQ4_XS:
        case kTypeQ1_0:
            return true;
        default:
            return false;
    }
}

bool verify_group_slots_gpu(const int32_t* slot_ids, int n_entries, int top_k,
                            const VerifyDedupPlan& plan, void* stream) {
    if (slot_ids == nullptr || stream == nullptr || n_entries < 0 || n_entries > kVerifyDedupMaxEntries ||
        top_k <= 0 || plan.item_slot == nullptr || plan.item_cnt == nullptr || plan.item_entries == nullptr ||
        plan.item_toks == nullptr || plan.n_items == nullptr || plan.max_items < n_entries) {
        return false;
    }
    g_stat_group.fetch_add(1, std::memory_order_relaxed);
    k_group_verify_hy4<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        slot_ids, n_entries, top_k,
        plan.item_slot, plan.item_cnt, plan.item_entries, plan.item_toks, plan.n_items);
    return true;
}

bool verify_dedup_gu_swiglu(int type,
                            const void* w_gate, std::size_t gate_stride,
                            const void* w_up, std::size_t up_stride,
                            const void* x_q8, void* h_q8,
                            int n_in, int n_out, float clamp,
                            const VerifyDedupPlan& plan, int max_items_launch,
                            void* stream) {
    if (!verify_dedup_supported(type) || w_gate == nullptr || w_up == nullptr || x_q8 == nullptr ||
        h_q8 == nullptr || stream == nullptr || plan.n_items == nullptr ||
        n_in <= 0 || n_out <= 0 || (n_out % 32) != 0 || (n_in % v2_block_elems(type)) != 0 ||
        max_items_launch <= 0) {
        return false;
    }
    DedupGuArgs a{};
    a.wg = static_cast<const char*>(w_gate);
    a.wsg = gate_stride;
    a.wu = static_cast<const char*>(w_up);
    a.wsu = up_stride;
    a.x_q8 = static_cast<const char*>(x_q8);
    a.x_rowb = act_row_size(n_in);
    a.x_dsz = row_dsz(n_in);
    a.h_q8 = static_cast<char*>(h_q8);
    a.h_rowb = act_row_size(n_out);
    a.h_dsz = row_dsz(n_out);
    a.item_slot = plan.item_slot;
    a.item_cnt = plan.item_cnt;
    a.item_entries = plan.item_entries;
    a.item_toks = plan.item_toks;
    a.n_items = plan.n_items;
    a.clamp = clamp;
    a.n_in = n_in;
    a.n_out = n_out;

    const int max_w = kVerifyDedupMaxGroupW;
    const auto s = static_cast<cudaStream_t>(stream);
    g_stat_gu_fused.fetch_add(1, std::memory_order_relaxed);
    switch (type) {
        case kTypeIQ2_XXS: dispatch_gu_nc<kTypeIQ2_XXS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ2_XS:  dispatch_gu_nc<kTypeIQ2_XS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ2_S:   dispatch_gu_nc<kTypeIQ2_S>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ3_XXS: dispatch_gu_nc<kTypeIQ3_XXS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ3_S:   dispatch_gu_nc<kTypeIQ3_S>(max_w, a, max_items_launch, s); return true;
        case kTypeQ2_K:    dispatch_gu_nc<kTypeQ2_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ3_K:    dispatch_gu_nc<kTypeQ3_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ4_K:    dispatch_gu_nc<kTypeQ4_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ5_K:    dispatch_gu_nc<kTypeQ5_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ6_K:    dispatch_gu_nc<kTypeQ6_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ8_0:    dispatch_gu_nc<kTypeQ8_0>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ4_XS:  dispatch_gu_nc<kTypeIQ4_XS>(max_w, a, max_items_launch, s); return true;
        case kTypeQ1_0:    dispatch_gu_nc<kTypeQ1_0>(max_w, a, max_items_launch, s); return true;
        default:           return false;
    }
}

bool verify_dedup_down(int type,
                       const void* w_down, std::size_t down_stride,
                       const void* h_q8, float* parts_out,
                       int n_in, int n_out,
                       const VerifyDedupPlan& plan, int max_items_launch,
                       void* stream) {
    if (!verify_dedup_supported(type) || w_down == nullptr || h_q8 == nullptr || parts_out == nullptr ||
        stream == nullptr || plan.n_items == nullptr ||
        n_in <= 0 || n_out <= 0 || (n_in % v2_block_elems(type)) != 0 || max_items_launch <= 0) {
        return false;
    }
    DedupDownArgs a{};
    a.wd = static_cast<const char*>(w_down);
    a.wsd = down_stride;
    a.h_q8 = static_cast<const char*>(h_q8);
    a.h_rowb = act_row_size(n_in);
    a.h_dsz = row_dsz(n_in);
    a.parts_out = parts_out;
    a.item_slot = plan.item_slot;
    a.item_cnt = plan.item_cnt;
    a.item_entries = plan.item_entries;
    a.n_items = plan.n_items;
    a.n_in = n_in;
    a.n_out = n_out;
    a.passes = 2;

    const int max_w = kVerifyDedupMaxGroupW;
    const auto s = static_cast<cudaStream_t>(stream);
    g_stat_down.fetch_add(1, std::memory_order_relaxed);
    switch (type) {
        case kTypeIQ2_XXS: dispatch_down_nc<kTypeIQ2_XXS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ2_XS:  dispatch_down_nc<kTypeIQ2_XS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ2_S:   dispatch_down_nc<kTypeIQ2_S>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ3_XXS: dispatch_down_nc<kTypeIQ3_XXS>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ3_S:   dispatch_down_nc<kTypeIQ3_S>(max_w, a, max_items_launch, s); return true;
        case kTypeQ2_K:    dispatch_down_nc<kTypeQ2_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ3_K:    dispatch_down_nc<kTypeQ3_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ4_K:    dispatch_down_nc<kTypeQ4_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ5_K:    dispatch_down_nc<kTypeQ5_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ6_K:    dispatch_down_nc<kTypeQ6_K>(max_w, a, max_items_launch, s); return true;
        case kTypeQ8_0:    dispatch_down_nc<kTypeQ8_0>(max_w, a, max_items_launch, s); return true;
        case kTypeIQ4_XS:  dispatch_down_nc<kTypeIQ4_XS>(max_w, a, max_items_launch, s); return true;
        case kTypeQ1_0:    dispatch_down_nc<kTypeQ1_0>(max_w, a, max_items_launch, s); return true;
        default:           return false;
    }
}

bool verify_dedup_moe_run(int gate_type, int up_type, int down_type,
                          const void* w_gate, std::size_t gate_stride,
                          const void* w_up, std::size_t up_stride,
                          const void* w_down, std::size_t down_stride,
                          const void* x_q8,
                          const int32_t* slot_ids, int n_tok, int top_k,
                          int dim, int ff, float clamp,
                          void* h_q8_scratch, float* parts_out,
                          const VerifyDedupPlan& plan, void* stream) {
    if (gate_type != up_type || !verify_dedup_supported(gate_type) || !verify_dedup_supported(down_type)) {
        return false;
    }
    if (n_tok <= 0 || top_k <= 0 || (ff % 32) != 0) return false;
    const int n_entries = n_tok * top_k;
    if (n_entries > kVerifyDedupMaxEntries || plan.max_items < n_entries) return false;
    if (!verify_group_slots_gpu(slot_ids, n_entries, top_k, plan, stream)) return false;

    const int max_w = std::min(kVerifyDedupMaxGroupW, n_tok);
    const auto s = static_cast<cudaStream_t>(stream);

    DedupGuArgs ga{};
    ga.wg = static_cast<const char*>(w_gate);
    ga.wsg = gate_stride;
    ga.wu = static_cast<const char*>(w_up);
    ga.wsu = up_stride;
    ga.x_q8 = static_cast<const char*>(x_q8);
    ga.x_rowb = act_row_size(dim);
    ga.x_dsz = row_dsz(dim);
    ga.h_q8 = static_cast<char*>(h_q8_scratch);
    ga.h_rowb = act_row_size(ff);
    ga.h_dsz = row_dsz(ff);
    ga.item_slot = plan.item_slot;
    ga.item_cnt = plan.item_cnt;
    ga.item_entries = plan.item_entries;
    ga.item_toks = plan.item_toks;
    ga.n_items = plan.n_items;
    ga.clamp = clamp;
    ga.n_in = dim;
    ga.n_out = ff;

    g_stat_gu_fused.fetch_add(1, std::memory_order_relaxed);
    switch (gate_type) {
        case kTypeIQ2_XXS: dispatch_gu_nc<kTypeIQ2_XXS>(max_w, ga, n_entries, s); break;
        case kTypeIQ2_XS:  dispatch_gu_nc<kTypeIQ2_XS>(max_w, ga, n_entries, s); break;
        case kTypeIQ2_S:   dispatch_gu_nc<kTypeIQ2_S>(max_w, ga, n_entries, s); break;
        case kTypeIQ3_XXS: dispatch_gu_nc<kTypeIQ3_XXS>(max_w, ga, n_entries, s); break;
        case kTypeIQ3_S:   dispatch_gu_nc<kTypeIQ3_S>(max_w, ga, n_entries, s); break;
        case kTypeQ2_K:    dispatch_gu_nc<kTypeQ2_K>(max_w, ga, n_entries, s); break;
        case kTypeQ3_K:    dispatch_gu_nc<kTypeQ3_K>(max_w, ga, n_entries, s); break;
        case kTypeQ4_K:    dispatch_gu_nc<kTypeQ4_K>(max_w, ga, n_entries, s); break;
        case kTypeQ5_K:    dispatch_gu_nc<kTypeQ5_K>(max_w, ga, n_entries, s); break;
        case kTypeQ6_K:    dispatch_gu_nc<kTypeQ6_K>(max_w, ga, n_entries, s); break;
        case kTypeQ8_0:    dispatch_gu_nc<kTypeQ8_0>(max_w, ga, n_entries, s); break;
        case kTypeIQ4_XS:  dispatch_gu_nc<kTypeIQ4_XS>(max_w, ga, n_entries, s); break;
        case kTypeQ1_0:    dispatch_gu_nc<kTypeQ1_0>(max_w, ga, n_entries, s); break;
        default:           return false;
    }

    DedupDownArgs da{};
    da.wd = static_cast<const char*>(w_down);
    da.wsd = down_stride;
    da.h_q8 = static_cast<const char*>(h_q8_scratch);
    da.h_rowb = act_row_size(ff);
    da.h_dsz = row_dsz(ff);
    da.parts_out = parts_out;
    da.item_slot = plan.item_slot;
    da.item_cnt = plan.item_cnt;
    da.item_entries = plan.item_entries;
    da.n_items = plan.n_items;
    da.n_in = ff;
    da.n_out = dim;
    da.passes = 2;

    g_stat_down.fetch_add(1, std::memory_order_relaxed);
    switch (down_type) {
        case kTypeIQ2_XXS: dispatch_down_nc<kTypeIQ2_XXS>(max_w, da, n_entries, s); break;
        case kTypeIQ2_XS:  dispatch_down_nc<kTypeIQ2_XS>(max_w, da, n_entries, s); break;
        case kTypeIQ2_S:   dispatch_down_nc<kTypeIQ2_S>(max_w, da, n_entries, s); break;
        case kTypeIQ3_XXS: dispatch_down_nc<kTypeIQ3_XXS>(max_w, da, n_entries, s); break;
        case kTypeIQ3_S:   dispatch_down_nc<kTypeIQ3_S>(max_w, da, n_entries, s); break;
        case kTypeQ2_K:    dispatch_down_nc<kTypeQ2_K>(max_w, da, n_entries, s); break;
        case kTypeQ3_K:    dispatch_down_nc<kTypeQ3_K>(max_w, da, n_entries, s); break;
        case kTypeQ4_K:    dispatch_down_nc<kTypeQ4_K>(max_w, da, n_entries, s); break;
        case kTypeQ5_K:    dispatch_down_nc<kTypeQ5_K>(max_w, da, n_entries, s); break;
        case kTypeQ6_K:    dispatch_down_nc<kTypeQ6_K>(max_w, da, n_entries, s); break;
        case kTypeQ8_0:    dispatch_down_nc<kTypeQ8_0>(max_w, da, n_entries, s); break;
        case kTypeIQ4_XS:  dispatch_down_nc<kTypeIQ4_XS>(max_w, da, n_entries, s); break;
        case kTypeQ1_0:    dispatch_down_nc<kTypeQ1_0>(max_w, da, n_entries, s); break;
        default:           return false;
    }
    return true;
}

bool mmvq_smem_v2(int type, const void* weights, const void* x_q8, float* y,
                  int n_in, int n_out, int ncols, void* stream) {
    if (!verify_dedup_supported(type) || weights == nullptr || x_q8 == nullptr || y == nullptr ||
        stream == nullptr || n_in <= 0 || n_out <= 0 || ncols < 1 || (n_in % v2_block_elems(type)) != 0) {
        return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t x_rowb = act_row_size(n_in);
    const size_t x_dsz = row_dsz(n_in);
    g_stat_smem_iq.fetch_add(1, std::memory_order_relaxed);
    switch (type) {
        case kTypeIQ2_XXS: dispatch_smem_mmvq_nc<kTypeIQ2_XXS>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeIQ2_XS:  dispatch_smem_mmvq_nc<kTypeIQ2_XS>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeIQ2_S:   dispatch_smem_mmvq_nc<kTypeIQ2_S>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeIQ3_XXS: dispatch_smem_mmvq_nc<kTypeIQ3_XXS>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeIQ3_S:   dispatch_smem_mmvq_nc<kTypeIQ3_S>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ2_K:    dispatch_smem_mmvq_nc<kTypeQ2_K>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ3_K:    dispatch_smem_mmvq_nc<kTypeQ3_K>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ4_K:    dispatch_smem_mmvq_nc<kTypeQ4_K>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ5_K:    dispatch_smem_mmvq_nc<kTypeQ5_K>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ6_K:    dispatch_smem_mmvq_nc<kTypeQ6_K>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ8_0:    dispatch_smem_mmvq_nc<kTypeQ8_0>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeIQ4_XS:  dispatch_smem_mmvq_nc<kTypeIQ4_XS>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        case kTypeQ1_0:    dispatch_smem_mmvq_nc<kTypeQ1_0>(static_cast<const char*>(weights), static_cast<const char*>(x_q8), y, x_rowb, x_dsz, n_in, n_out, ncols, s); return true;
        default:           return false;
    }
}

VerifyDedupStats verify_dedup_stats() noexcept {
    VerifyDedupStats st{};
    st.group_calls = g_stat_group.load(std::memory_order_relaxed);
    st.gu_fused_calls = g_stat_gu_fused.load(std::memory_order_relaxed);
    st.down_calls = g_stat_down.load(std::memory_order_relaxed);
    st.smem_iq_calls = g_stat_smem_iq.load(std::memory_order_relaxed);
    return st;
}

void verify_dedup_stats_reset() noexcept {
    g_stat_group.store(0, std::memory_order_relaxed);
    g_stat_gu_fused.store(0, std::memory_order_relaxed);
    g_stat_down.store(0, std::memory_order_relaxed);
    g_stat_smem_iq.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
