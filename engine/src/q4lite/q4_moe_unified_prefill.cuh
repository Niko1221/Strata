// src/q4lite/q4_moe_unified_prefill.cuh - Phase 2 PR 2.4:
//   1. Unified Single-Grid Multi-Codec MoE Prefill (400 -> 80 launches/chunk, bit-exact to stock k_tc8<C>!)
//      - Sorts tile_e / tile_j by (slab_code, expert_id) in SMEM (preserving per-expert tile order).
//      - Dispatches ONE single grid k_tc8_unified<DN, NS, TN> over all codecs {1, 2, 3, 4, 5, 6, 7, 8},
//        eliminating empty-CTA SMEM occupancy waste and per-layer cudaFuncSetAttribute overhead.
//   2. Fused [12352, 2048] GDN Input GEMM (4 -> 1 launch per GDN layer, 120 -> 30 launches/chunk, exact!)
//      - Single grid combining S6_K qkv [8192, 2048], S6_K z [4096, 2048] (sharing pre-quantized xr),
//        and FP32 a [32, 2048] + b [32, 2048] (reading unrotated x) with zero weight duplication!
//
// Included inside q4_moe.cu's CUDA (!STRATA_USE_HIP) anonymous namespace right after q4_moe_i8_host.inc.
#pragma once

#include "q4_arch_switches.hpp"

#include <atomic>
#include <cstdint>

#if !defined(STRATA_USE_HIP)

constexpr int kUnifiedMaxTilesSmem = 4096;

// Single-CTA stable bucket sort of (tile_e[0..nt-1], tile_j[0..nt-1]) by (slab_code, expert_id).
// Preserves exact tile set and within-code expert ordering; 0 extra global memory!
template <bool DN>
__global__ void __launch_bounds__(256)
k_sort_tiles_by_code(const ExpertDesc* __restrict__ desc, int layer_base,
                     int* __restrict__ tile_e, int* __restrict__ tile_j,
                     const int* __restrict__ ntiles) {
    const int nt = ntiles[0];
    if (nt <= 1 || nt > kUnifiedMaxTilesSmem) return;

    __shared__ int s_e[kUnifiedMaxTilesSmem];
    __shared__ int s_j[kUnifiedMaxTilesSmem];
    __shared__ int s_cnt[16];
    __shared__ int s_off[16];

    const int tid = threadIdx.x;
    for (int i = tid; i < nt; i += 256) {
        s_e[i] = tile_e[i];
        s_j[i] = tile_j[i];
    }
    if (tid < 16) s_cnt[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < nt; ++i) {
            const ExpertDesc d = desc[layer_base + s_e[i]];
            const int c = (DN ? d.dn_code : d.gu_code) & 15;
            ++s_cnt[c];
        }
        int run = 0;
        for (int c = 0; c < 16; ++c) {
            s_off[c] = run;
            run += s_cnt[c];
        }
        for (int i = 0; i < nt; ++i) {
            const int e = s_e[i];
            const ExpertDesc d = desc[layer_base + e];
            const int c = (DN ? d.dn_code : d.gu_code) & 15;
            const int pos = s_off[c]++;
            tile_e[pos] = e;
            tile_j[pos] = s_j[i];
        }
    }
}

// Compute maximum dynamic SMEM required across all codecs present in `mask` (never wastes S8_K SMEM on S4_K layers!).
inline size_t unified_tc8_smem_for_mask(unsigned mask, int ns, int tn) {
    size_t sm = 0;
    auto chk = [&](int code, size_t b) {
        if ((mask & (1u << code)) && b > sm) sm = b;
    };
    chk(1, tc8_smem_bytes<1>(ns, tn));
    chk(2, tc8_smem_bytes<2>(ns, tn));
    chk(3, tc8_smem_bytes<3>(ns, tn));
    chk(4, tc8_smem_bytes<4>(ns, tn));
    chk(5, tc8_smem_bytes<5>(ns, tn));
    chk(6, tc8_smem_bytes<6>(ns, tn));
    chk(7, tc8_smem_bytes<7>(ns, tn));
    chk(8, tc8_smem_bytes<8>(ns, tn));
    return sm;
}

// Out-of-line codec specializations keep register allocation and ptxas compile time tight per codec.
template <int C, bool DN, int NS, int TN>
__device__ __noinline__ void tc8_body_ni(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1,
                                         const int* perm, int tok0, int nt, int top_k,
                                         const int8_t* x1, const int8_t* x2, const float* xs,
                                         float* out, int out_stride, const uint32_t* e8p) {
    tc8_body<C, DN, NS, TN>(smem, wbase, rows, K, sb0, sb1, perm, tok0, nt, top_k, x1, x2, xs, out, out_stride, e8p);
}

// Unified single-grid multi-codec INT8 Tensor-Core MoE prefill kernel.
// Every active tile executes the EXACT tc8_body<C, DN, NS, TN> matching its expert's slab_code!
template <bool DN, int NS, int TN>
__global__ void __launch_bounds__(128)
k_tc8_unified(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
              const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
              const int* __restrict__ tile_e, const int* __restrict__ tile_j,
              const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
              const int* __restrict__ ntiles, int top_k, int rows, int K, int I,
              const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs,
              float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int first = exp_start[e] + j * TN;
    const int nt = min(TN, exp_cnt[e] - j * TN);
    const int nsb = K >> 8;

    switch (code) {
    case 1: tc8_body_ni<1, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 2: tc8_body_ni<2, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 3: tc8_body_ni<3, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 4: tc8_body_ni<4, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 5: tc8_body_ni<5, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 6: tc8_body_ni<6, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 7: tc8_body_ni<7, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    case 8: tc8_body_ni<8, DN, NS, TN>(smem, wbase, rows, K, 0, nsb, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p); break;
    default: break;
    }
#endif
}

// Lock-free cached attribute setup + unified single-grid launch (zero per-layer std::mutex or cudaFuncSetAttribute overhead!)
template <bool DN, int NS, int TN>
void tc8_unified_launch(const TcArgs& a, int dev) {
    const GroupWork& w = *a.w;
    const size_t smem = unified_tc8_smem_for_mask(a.mask, NS, TN);
    if (smem == 0) return;

    auto kern = k_tc8_unified<DN, NS, TN>;
    static std::atomic<int> max_smem_set[64];
    const int dslot = dev & 63;
    const int need = static_cast<int>(smem);
    if (max_smem_set[dslot].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = max_smem_set[dslot].load(std::memory_order_relaxed);
        while (cur < need && !max_smem_set[dslot].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }

    // Sort tiles by (slab_code, expert_id) so adjacent CTAs execute the same codec
    k_sort_tiles_by_code<DN><<<1, 256, 0, a.s>>>(a.desc, a.layer_base, w.tile_e, w.tile_j, w.ntiles);

    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    kern<<<grid, 128, smem, a.s>>>(
        a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j,
        w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I,
        reinterpret_cast<const int8_t*>(w.xh), reinterpret_cast<const int8_t*>(w.xl), w.xs, a.out, e8p_dev());
}

template <bool DN, int NS>
void tc8_unified_tn(const TcArgs& a, int dev) {
    switch (a.w->tn) {
    case 64: tc8_unified_launch<DN, NS, 64>(a, dev); break;
    case 32: tc8_unified_launch<DN, NS, 32>(a, dev); break;
    default: tc8_unified_launch<DN, NS, 16>(a, dev); break;
    }
}

inline bool tc8_unified_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                           const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I,
                           const float* x, float* out, int ns, unsigned mask, int dev, cudaStream_t s) {
    const int K = dn ? I : D;
    const size_t n_rows = dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k);
    if (!tc8_split(w, x, n_rows, K, ns, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    if (dn) {
        if (ns >= 2) tc8_unified_tn<true, 2>(a, dev);
        else tc8_unified_tn<true, 1>(a, dev);
    } else {
        if (ns >= 2) tc8_unified_tn<false, 2>(a, dev);
        else tc8_unified_tn<false, 1>(a, dev);
    }
    return true;
}

// =====================================================================================================================
// Fused [12352, 2048] GDN Input GEMM (4 projections -> 1 single grid launch!)
//   grid.x = qkv_blocks (128) + z_blocks (64) + ab_blocks (1) = 193
//   grid.y = (N + TN - 1) / TN
//   block  = 128 (4 warps)
//     - bx < qkv_blocks:           tc8_dense_row0<C_QKV> on W_qkv -> pj_qkv [N, 8192]
//     - bx < qkv_blocks + z_blocks: tc8_dense_row0<C_Z>  on W_z   -> pj_z   [N, 4096]
//     - bx == qkv_blocks + z_blocks: exact FP32 dot of [W_a (hv) ; W_b (hv)] against unrotated x -> pj_a, pj_b [N, hv]
// =====================================================================================================================
// Clean UB-free tc8_body wrapper accepting an explicit `row0` instead of `blockIdx.x * kTcM`,
// used by k_gdn_in_fused_12352_clean so QKV, Z, and A+B all execute in ONE single grid!
template <int C, int NS, int TN>
__device__ __noinline__ void tc8_dense_row0(uint8_t* smem, const uint8_t* wbase, int row0, int rows, int K,
                                            int tok0, int nt, const int8_t* __restrict__ x1,
                                            const int8_t* __restrict__ x2, const float* __restrict__ xs,
                                            float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int SB = Tc8Stage<C, false>::kBytes;
    constexpr int NQ = TN / 16;
    uint8_t* stg[2] = {smem, smem + (Q4I8_NST >= 2 ? SB : 0)};
    uint8_t* Ws = smem + Q4I8_NST * SB;
    uint8_t* X1 = Ws + kTcM * kI8Ld;
    uint8_t* X2 = X1 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X1 + NS * TN * kI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;

    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (tok0 + tk) : -1;
    }
    const int sxrow = tid < nt ? (tok0 + tid) : -1;
    fill_tab<C, 1>(s_tab, e8p, tid, 128);   // (L = 1: the run-time table mode of q4_moe.cu; this path runs only on request, STRATA_Q4_MOE_UNIFIED)

    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;

    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if constexpr (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                if constexpr (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };

    if constexpr (Q4I8_NST >= 2) {
        tc8_stage_issue<C, false>(stg[0], wbase, row0, rows, nsb, 0, tid);
        dk::cp_async_commit();
    }
    fetch_x(0);
    store_x();

    for (int sb = 0; sb < nsb; ++sb) {
        if constexpr (Q4I8_NST >= 2) {
            if (sb + 1 < nsb) {
                tc8_stage_issue<C, false>(stg[(sb + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
                dk::cp_async_commit();
                dk::cp_async_wait<1>();
            } else {
                dk::cp_async_wait<0>();
            }
        } else {
            tc8_stage_issue<C, false>(stg[0], wbase, row0, rows, nsb, sb, tid);
            dk::cp_async_commit();
            dk::cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* cur = stg[Q4I8_NST >= 2 ? (sb & 1) : 0];
        const uint8_t* blk = tc8_stage_row<C, false>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc8_stage_row<C, false>(cur, wbase, okA ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = tc8_stage_row<C, false>(cur, wbase, okB ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C, 1>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = i8_decode8<C>(w0, w1);
            }
            __syncthreads();
            uint32_t a[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                dk::ldsm_x4(a[ks], Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + ks * 32 + (lane >> 4) * 16);
            int cg[TN / 8][4];
            int cg1[TN / 8][4];
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0;
                if constexpr (NS >= 2) cg1[jj][0] = cg1[jj][1] = cg1[jj][2] = cg1[jj][3] = 0;
            }
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(X1 + (jj * 8 + gq) * kI8Ld + ks * 32 + tq * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(X1 + (jj * 8 + gq) * kI8Ld + ks * 32 + 16 + tq * 4);
                    mma16832_s8(cg[jj], a[ks], b0, b1);
                    if constexpr (NS >= 2) {
                        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(X2 + (jj * 8 + gq) * kI8Ld + ks * 32 + tq * 4);
                        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(X2 + (jj * 8 + gq) * kI8Ld + ks * 32 + 16 + tq * 4);
                        mma16832_s8(cg1[jj], a[ks], b2, b3);
                    }
                }
            }
            const float effA = DhA * div255(blkA[2 + g]) * kHalfScale;
            const float effB = DhB * div255(blkB[2 + g]) * kHalfScale;
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                const float s0 = Sx[jj * 8 + 2 * tq], s1 = Sx[jj * 8 + 2 * tq + 1];
                if constexpr (NS >= 2) {
                    tot[jj][0] = fmaf(static_cast<float>(cg[jj][0] * 254 + cg1[jj][0]), effA * s0, tot[jj][0]);
                    tot[jj][1] = fmaf(static_cast<float>(cg[jj][1] * 254 + cg1[jj][1]), effA * s1, tot[jj][1]);
                    tot[jj][2] = fmaf(static_cast<float>(cg[jj][2] * 254 + cg1[jj][2]), effB * s0, tot[jj][2]);
                    tot[jj][3] = fmaf(static_cast<float>(cg[jj][3] * 254 + cg1[jj][3]), effB * s1, tot[jj][3]);
                } else {
                    tot[jj][0] = fmaf(static_cast<float>(cg[jj][0]), effA * s0, tot[jj][0]);
                    tot[jj][1] = fmaf(static_cast<float>(cg[jj][1]), effA * s1, tot[jj][1]);
                    tot[jj][2] = fmaf(static_cast<float>(cg[jj][2]), effB * s0, tot[jj][2]);
                    tot[jj][3] = fmaf(static_cast<float>(cg[jj][3]), effB * s1, tot[jj][3]);
                }
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA]     = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB]     = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(tok0 + c) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

template <int NS, int TN>
__global__ void __launch_bounds__(128)
k_gdn_in_fused_12352_clean(const uint8_t* __restrict__ w_qkv, int code_qkv, int rows_qkv,
                           const uint8_t* __restrict__ w_z,   int code_z,   int rows_z,
                           const float*   __restrict__ w_a,   const float* __restrict__ w_b, int hv,
                           int K, int N,
                           const int8_t*  __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs,
                           const float*   __restrict__ x_f32,
                           float* __restrict__ out_qkv, float* __restrict__ out_z,
                           float* __restrict__ out_a,   float* __restrict__ out_b,
                           const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int qkv_blks = (rows_qkv + kTcM - 1) / kTcM;
    const int z_blks   = (rows_z   + kTcM - 1) / kTcM;
    const int bx = static_cast<int>(blockIdx.x);
    const int tok0 = static_cast<int>(blockIdx.y) * TN;
    const int nt = min(TN, N - tok0);
    if (nt <= 0) return;

    if (bx < qkv_blks) {
        const int r0 = bx * kTcM;
        switch (code_qkv) {
        case 4: tc8_dense_row0<4, NS, TN>(smem, w_qkv, r0, rows_qkv, K, tok0, nt, x1, x2, xs, out_qkv, rows_qkv, e8p); break;
        case 5: tc8_dense_row0<5, NS, TN>(smem, w_qkv, r0, rows_qkv, K, tok0, nt, x1, x2, xs, out_qkv, rows_qkv, e8p); break;
        case 6: tc8_dense_row0<6, NS, TN>(smem, w_qkv, r0, rows_qkv, K, tok0, nt, x1, x2, xs, out_qkv, rows_qkv, e8p); break;
        default: tc8_dense_row0<8, NS, TN>(smem, w_qkv, r0, rows_qkv, K, tok0, nt, x1, x2, xs, out_qkv, rows_qkv, e8p); break;
        }
    } else if (bx < qkv_blks + z_blks) {
        const int r0 = (bx - qkv_blks) * kTcM;
        switch (code_z) {
        case 4: tc8_dense_row0<4, NS, TN>(smem, w_z, r0, rows_z, K, tok0, nt, x1, x2, xs, out_z, rows_z, e8p); break;
        case 5: tc8_dense_row0<5, NS, TN>(smem, w_z, r0, rows_z, K, tok0, nt, x1, x2, xs, out_z, rows_z, e8p); break;
        case 6: tc8_dense_row0<6, NS, TN>(smem, w_z, r0, rows_z, K, tok0, nt, x1, x2, xs, out_z, rows_z, e8p); break;
        default: tc8_dense_row0<8, NS, TN>(smem, w_z, r0, rows_z, K, tok0, nt, x1, x2, xs, out_z, rows_z, e8p); break;
        }
    } else {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int total_ab = 2 * hv;
        for (int r = warp; r < total_ab; r += 4) {
            const bool is_b = (r >= hv);
            const int h = is_b ? (r - hv) : r;
            const float* wr = (is_b ? w_b : w_a) + static_cast<size_t>(h) * K;
            float* dst = is_b ? out_b : out_a;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_f32 + static_cast<size_t>(tok0 + t) * K;
                float acc = 0.0f;
                for (int k = lane * 4; k < K; k += 128) {
                    const float4 wv = *reinterpret_cast<const float4*>(wr + k);
                    const float4 xv = *reinterpret_cast<const float4*>(xt + k);
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                    acc = fmaf(wv.z, xv.z, acc);
                    acc = fmaf(wv.w, xv.w, acc);
                }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                if (lane == 0) dst[static_cast<size_t>(tok0 + t) * hv + h] = acc;
            }
        }
    }
#endif
}

template <int NS, int TN>
void launch_gdn_in_fused_t(const int8_t* x1, const int8_t* x2, const float* xs,
                           const uint8_t* w_qkv, int code_qkv, int rows_qkv,
                           const uint8_t* w_z, int code_z, int rows_z,
                           const float* w_a, const float* w_b, int hv,
                           int K, int N, const float* x_f32,
                           float* out_qkv, float* out_z, float* out_a, float* out_b,
                           int dev, cudaStream_t s) {
    auto sm_for = [](int c) -> size_t {
        switch (c) {
        case 4: return tc8_smem_bytes<4>(NS, TN);
        case 5: return tc8_smem_bytes<5>(NS, TN);
        case 6: return tc8_smem_bytes<6>(NS, TN);
        default: return tc8_smem_bytes<8>(NS, TN);
        }
    };
    const size_t sm_q = sm_for(code_qkv);
    const size_t sm_z = sm_for(code_z);
    const size_t smem = sm_q > sm_z ? sm_q : sm_z;
    auto kern = k_gdn_in_fused_12352_clean<NS, TN>;
    static std::atomic<int> max_smem_set[64];
    const int dslot = dev & 63;
    const int need = static_cast<int>(smem);
    if (max_smem_set[dslot].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = max_smem_set[dslot].load(std::memory_order_relaxed);
        while (cur < need && !max_smem_set[dslot].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const int qkv_blks = (rows_qkv + kTcM - 1) / kTcM;
    const int z_blks   = (rows_z   + kTcM - 1) / kTcM;
    const dim3 grid(qkv_blks + z_blks + 1, (N + TN - 1) / TN);
    kern<<<grid, 128, smem, s>>>(
        w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N,
        x1, x2, xs, x_f32, out_qkv, out_z, out_a, out_b, e8p_dev());
}

#endif  // !defined(STRATA_USE_HIP)
