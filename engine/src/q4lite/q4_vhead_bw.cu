// src/q4lite/q4_vhead_bw.cu - Lossless kBlocks=64 (n_in=2048) 2-Stage Cauchy-Schwarz
// Bit-Plane S8_K lm_head Verifier for NVIDIA Blackwell (sm_120).
#include "q4_vhead_bw.hpp"
#include "q4_bw.hpp"
#include "q4_tier.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

constexpr int kK = 2048;
constexpr int kNsb = 8;          // 2048 / 256
constexpr int kGroups = 32;      // 2048 / 64
constexpr int kSbBytes = 262;    // S8_K superblock bytes
constexpr int kMaxSurv = 65536;  // upper bound on survivors stored per token (safe overflow fallback)
constexpr int kStage2Blocks = 64;
constexpr int kTopKMax = 64;

__device__ __forceinline__ bool vhead_better(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

// Build hi_nibbles [V][1024] (and optionally group_scales [V][32]) from wire S8_K on GPU.
// Grid: (V), Block: 256 (8 warps = 8 superblocks per row; lane l handles 8 consecutive elements).
__global__ void __launch_bounds__(256) k_pack_s8k_bitplane(
    const uint8_t* __restrict__ wire_s8k,
    int V,
    uint8_t* __restrict__ hi_out,
    float* __restrict__ ep_out) {
    const int row = blockIdx.x;
    if (row >= V) return;
    const int sb = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;

    const uint8_t* sbp = wire_s8k + (static_cast<size_t>(row) * kNsb + sb) * kSbBytes;
    if (ep_out && (lane & 7) == 0) {
        const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
        ep_out[static_cast<size_t>(row) * kGroups + sb * 4 + g] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    }

    const int8_t* qs = reinterpret_cast<const int8_t*>(sbp + 6 + idx0);
    uint8_t* dst = hi_out + static_cast<size_t>(row) * 1024 + sb * 128 + (idx0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h0 = (static_cast<int>(qs[2 * i + 0]) >> 4) + 8;   // arithmetic shift -> h in [-8, 7], h+8 in [0, 15]
        const int h1 = (static_cast<int>(qs[2 * i + 1]) >> 4) + 8;
        dst[i] = static_cast<uint8_t>((h0 & 0x0F) | ((h1 & 0x0F) << 4));
    }
}

__global__ void __launch_bounds__(256) k_pack_qp_bitplane(
    const int8_t* __restrict__ qp,
    int V,
    uint8_t* __restrict__ hi_out) {
    const int row = blockIdx.x;
    if (row >= V) return;
    const int sb = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;
    const int8_t* qs = qp + (static_cast<size_t>(row) * kNsb + sb) * 256 + idx0;
    uint8_t* dst = hi_out + static_cast<size_t>(row) * 1024 + sb * 128 + (idx0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h0 = (static_cast<int>(qs[2 * i + 0]) >> 4) + 8;
        const int h1 = (static_cast<int>(qs[2 * i + 1]) >> 4) + 8;
        dst[i] = static_cast<uint8_t>((h0 & 0x0F) | ((h1 & 0x0F) << 4));
    }
}

// Stage 0: Per-token group bounds P^+_g and P^-_g + reset per-token accumulators.
// Grid: (N), Block: 256 (8 warps; each warp processes 4 groups of 64 elements).
__global__ void __launch_bounds__(256) k_bp_prep(
    const float* __restrict__ x,
    int N,
    int V,
    float* __restrict__ p_pos,
    float* __restrict__ p_neg,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb,
    int* __restrict__ surv_cnt,
    unsigned int* __restrict__ part_ctr,
    float eps_scale = 0.0f) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* xt = x + static_cast<size_t>(tok) * kK;

    for (int g = warp; g < kGroups; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float sp = (v.x > 0.0f ? v.x : 0.0f) + (v.y > 0.0f ? v.y : 0.0f);
        float sn = (v.x < 0.0f ? -v.x : 0.0f) + (v.y < 0.0f ? -v.y : 0.0f);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            sp += __shfl_xor_sync(0xFFFFFFFFu, sp, o);
            sn += __shfl_xor_sync(0xFFFFFFFFu, sn, o);
        }
        if (lane == 0) {
            const float margin = (eps_scale > 0.0f) ? eps_scale * (sp + sn) : 0.0f;
            p_pos[tok * kGroups + g] = 15.0f * sp + margin;
            p_neg[tok * kGroups + g] = 15.0f * sn + margin;
        }
    }
    if (threadIdx.x == 0) {
        seed_pack[tok] = (static_cast<unsigned long long>(float_to_ordered_u32(-3.0e38f)) << 32) | static_cast<unsigned long long>(static_cast<uint32_t>(V - 1));
        max_lb[tok] = float_to_ordered_u32(-3.0e38f);
        surv_cnt[tok] = 0;
        part_ctr[tok] = 0u;
    }
}

// Stage 1: Scan 4-bit upper plane (1024 B/row) for NT tokens simultaneously (weight reuse across N=1..16!).
// 4 warps/block = 4 rows/block (1 warp per row). Race-free 64-bit atomicMax tracks (U_r, r).
template <int NT>
__global__ void __launch_bounds__(128) k_bp_stage1(
    const uint8_t* __restrict__ hi_nibbles,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const float* __restrict__ p_pos,
    const float* __restrict__ p_neg,
    int V,
    int nv,
    float* __restrict__ ub_out,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb) {
    __shared__ float s_ppos[NT][kGroups];
    __shared__ float s_pneg[NT][kGroups];
    for (int i = threadIdx.x; i < NT * kGroups; i += 128) {
        const int t = i >> 5;
        const int g = i & 31;
        if (t < nv) {
            s_ppos[t][g] = p_pos[t * kGroups + g];
            s_pneg[t][g] = p_neg[t * kGroups + g];
        } else {
            s_ppos[t][g] = 0.0f;
            s_pneg[t][g] = 0.0f;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    float u_acc[NT];
    float err_hi[NT];
    float err_lo[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        u_acc[t] = 0.0f;
        err_hi[t] = 0.0f;
        err_lo[t] = 0.0f;
    }

    if (row < V) {
        const uint8_t* hr = hi_nibbles + static_cast<size_t>(row) * 1024;
        const float* er = ep + static_cast<size_t>(row) * kGroups;
        const int g_in_sb = lane >> 3;
        const int sub_off = (lane & 7) * 4;     // 4 bytes = 8 nibbles per lane
        const int elem_off = g_in_sb * 64 + (lane & 7) * 8;

#pragma unroll 4
        for (int sb = 0; sb < kNsb; ++sb) {
            const int g = sb * 4 + g_in_sb;
            const float sc = er[g];
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(hr + sb * 128 + g_in_sb * 32 + sub_off);

            float h[8];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (pk >> (8 * b)) & 0xFFu;
                h[2 * b + 0] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                h[2 * b + 1] = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8);
            }

#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kK + sb * 256 + elem_off);
                const float4 xa = xp[0], xb = xp[1];
                const float s = h[0] * xa.x + h[1] * xa.y + h[2] * xa.z + h[3] * xa.w
                              + h[4] * xb.x + h[5] * xb.y + h[6] * xb.z + h[7] * xb.w;
                u_acc[t] = fmaf(16.0f * sc, s, u_acc[t]);
            }
            if ((lane & 7) == 0) {
                const float asc = fabsf(sc);
                const bool pos_sc = (sc >= 0.0f);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (NT > 4 && t >= nv) break;
                    err_hi[t] = fmaf(asc, pos_sc ? s_ppos[t][g] : s_pneg[t][g], err_hi[t]);
                    err_lo[t] = fmaf(asc, pos_sc ? s_pneg[t][g] : s_ppos[t][g], err_lo[t]);
                }
            }
        }
    }

    __shared__ float s_blk_u[4][NT];
    __shared__ float s_blk_lb[4][NT];
    __shared__ int s_blk_r[4];

    if (lane == 0) s_blk_r[warp] = row;

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT > 4 && t >= nv) break;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            u_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, u_acc[t], o);
            err_hi[t] += __shfl_xor_sync(0xFFFFFFFFu, err_hi[t], o);
            err_lo[t] += __shfl_xor_sync(0xFFFFFFFFu, err_lo[t], o);
        }
        if (lane == 0) {
            if (row < V) {
                const float u = u_acc[t];
                const float ub = u + err_hi[t];
                const float lb = u - err_lo[t];
                ub_out[static_cast<size_t>(t) * V + row] = ub;
                s_blk_u[warp][t] = u;
                s_blk_lb[warp][t] = lb;
            } else {
                s_blk_u[warp][t] = -3.0e38f;
                s_blk_lb[warp][t] = -3.0e38f;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < nv) {
        const int t = threadIdx.x;
        float best_u = s_blk_u[0][t];
        int best_r = s_blk_r[0];
        float best_lb = s_blk_lb[0][t];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_blk_u[w][t] > best_u || (s_blk_u[w][t] == best_u && s_blk_r[w] < best_r)) {
                best_u = s_blk_u[w][t];
                best_r = s_blk_r[w];
            }
            if (s_blk_lb[w][t] > best_lb) best_lb = s_blk_lb[w][t];
        }
        if (best_r < V) {
            const unsigned long long pk = (static_cast<unsigned long long>(float_to_ordered_u32(best_u)) << 32) |
                                          static_cast<unsigned long long>(static_cast<uint32_t>(V - 1 - best_r));
            if (pk > seed_pack[t]) atomicMax(&seed_pack[t], pk);
        }
        const uint32_t lb_ord = float_to_ordered_u32(best_lb);
        if (lb_ord > max_lb[t]) atomicMax(&max_lb[t], lb_ord);
    }
}

// Compute one warp's half (part in {0, 1}) of an exact S8_K row dot, matching k_s8_split / k_s8f_split bit-for-bit!
__device__ __forceinline__ float exact_s8_half_dot(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    int row,
    const float* __restrict__ x_tok,
    int part,
    int lane) {
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;
    float acc = 0.0f;
    if (qp) {
        const int8_t* qr = qp + static_cast<size_t>(row) * kK;
        const float* er = ep + static_cast<size_t>(row) * kGroups;
#pragma unroll
        for (int sb = part; sb < kNsb; sb += 2) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
            const float4* xp = reinterpret_cast<const float4*>(x_tok + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc += eff * s;
        }
    } else {
        const uint8_t* wr = wire_s8k + static_cast<size_t>(row) * kNsb * kSbBytes;
#pragma unroll
        for (int sb = part; sb < kNsb; sb += 2) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * kSbBytes;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = __funnelshift_r(w0, w1, 16);
                ww[1] = __funnelshift_r(w1, w2, 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
            const float4* xp = reinterpret_cast<const float4*>(x_tok + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc += eff * s;
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    return acc;
}

// Stage 1.5: Evaluate exact S8_K dot on Stage-1 winner (2 warps = 64 threads per token) to establish
// certified threshold thresh[tok].
__global__ void __launch_bounds__(64) k_bp_seed_exact(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const unsigned long long* __restrict__ seed_pack,
    const unsigned int* __restrict__ max_lb,
    int N,
    int V,
    float* __restrict__ thresh) {
    __shared__ float s_part[2];
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int part = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (V - 1) - static_cast<int>(static_cast<uint32_t>(seed_pack[tok] & 0xFFFFFFFFull));
    const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x + static_cast<size_t>(tok) * kK, part, lane);
    if (lane == 0) s_part[part] = hacc;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float ex = s_part[0] + s_part[1];
        const float lb = ordered_u32_to_float(max_lb[tok]);
        const float best = fmaxf(ex, lb);
        // Conservative FP32 associativity guard ensures 0 false negatives under FMA reordering
        const float guard = 1e-4f * fabsf(best) + 1e-4f;
        thresh[tok] = best - guard;
    }
}

// Stage 2a: Compact survivor rows with ub[t][r] >= thresh[t] into surv_idx[t][0..cnt-1].
__global__ void __launch_bounds__(256) k_bp_filter(
    const float* __restrict__ ub,
    const float* __restrict__ thresh,
    int V,
    int* __restrict__ surv_idx,
    int* __restrict__ surv_cnt) {
    const int tok = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const float th = thresh[tok];
    const bool keep = (r < V) && (ub[static_cast<size_t>(tok) * V + r] >= th);
    const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask == 0u) return;
    const int lane = threadIdx.x & 31;
    const int n_warp = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(&surv_cnt[tok], n_warp);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (keep) {
        const int off = __popc(mask & ((1u << lane) - 1u));
        const int pos = base + off;
        if (pos < kMaxSurv) surv_idx[static_cast<size_t>(tok) * kMaxSurv + pos] = r;
    }
}

// Stage 2b: Fixed-grid persistent exact S8_K evaluation over survivors (constant grid -> CUDA-Graph safe!).
// Grid: (kStage2Blocks, N), Block: 128 (2 rows in parallel, 2 warps per row = exact WPR=2!).
// CTA-uniform loop bound `base` guarantees zero __syncthreads() divergence on odd survivor counts.
__global__ void __launch_bounds__(128) k_bp_stage2_exact(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const int* __restrict__ surv_idx,
    const int* __restrict__ surv_cnt,
    const unsigned long long* __restrict__ seed_pack,
    int V,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    unsigned int* __restrict__ part_ctr,
    int* __restrict__ argmax_out) {
    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;   // 0 or 1 (2 rows per CTA)
    const int part = warp & 1;     // 0 or 1 (WPR=2)

    const int raw_cnt = surv_cnt[tok];
    const bool overflow = (raw_cnt > kMaxSurv);
    const int total = overflow ? V : raw_cnt;
    const int* sidx = surv_idx + static_cast<size_t>(tok) * kMaxSurv;
    const float* x_tok = x + static_cast<size_t>(tok) * kK;

    __shared__ float s_part[2][2];
    __shared__ float s_bv[2];
    __shared__ int s_bi[2];
    __shared__ bool s_last;

    float best_v = -3.402823466e+38f;
    int best_i = 0;

    // CTA-uniform loop bound so all 4 warps hit every __syncthreads() together!
    const int stride = nb * 2;
    for (int base = b * 2; base < total; base += stride) {
        const int idx = base + rslot;
        const bool active = (idx < total);
        const int r = active ? (overflow ? idx : sidx[idx]) : 0;
        if (active) {
            const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x_tok, part, lane);
            if (lane == 0) s_part[rslot][part] = hacc;
        }
        __syncthreads();
        if (active && part == 0 && lane == 0) {
            const float val = s_part[rslot][0] + s_part[rslot][1];
            if (val > best_v || (val == best_v && r < best_i)) {
                best_v = val;
                best_i = r;
            }
        }
        __syncthreads();
    }

    if (part == 0 && lane == 0) {
        s_bv[rslot] = best_v;
        s_bi[rslot] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_bv[0];
        int bi = s_bi[0];
        if (s_bv[1] > bv || (s_bv[1] == bv && s_bi[1] < bi)) {
            bv = s_bv[1];
            bi = s_bi[1];
        }
        part_v[tok * kStage2Blocks + b] = bv;
        part_i[tok * kStage2Blocks + b] = bi;
        __threadfence();
        s_last = (atomicAdd(&part_ctr[tok], 1u) == static_cast<unsigned int>(nb - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < 32) {
        float bv = -3.402823466e+38f;
        int bi = (V - 1) - static_cast<int>(static_cast<uint32_t>(seed_pack[tok] & 0xFFFFFFFFull));
        for (int k = threadIdx.x; k < nb; k += 32) {
            const float ov = static_cast<const volatile float*>(part_v)[tok * kStage2Blocks + k];
            const int oi = static_cast<const volatile int*>(part_i)[tok * kStage2Blocks + k];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) {
            argmax_out[tok] = bi;
            part_ctr[tok] = 0u;
        }
    }
}

template <int NT>
void launch_bp_stage1(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int nv, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((bp.V + 3) / 4);
    k_bp_stage1<NT><<<grid, 128, 0, s>>>(bp.hi_nibbles, bp.ep_view, x, sc.p_pos, sc.p_neg, bp.V, nv,
                                         sc.ub, sc.seed_pack, sc.max_lb);
}

// =====================================================================================================================
// DFlash2 Draft Head Top-16 Reusing Resident BwVheadBitplane (0 MiB extra head VRAM, sm_120 m16n8k32 INT8 TC!)
// =====================================================================================================================
constexpr int kDraftBlocks = 128;
constexpr int kDraftCandK  = 32;

__device__ __forceinline__ uint32_t vhead_u16_to_s8x4(uint32_t u16) {
    // 2 packed nibble bytes -> 4 unsigned nibbles [0..15] in bytes 0..3 -> exact signed int8 (q - 8) in [-8..7]
    const uint32_t q = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) |
                       ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

// Stage 0 (TC N=2..16): NS=2 per-64-group quantization + mathematically rigorous Cauchy-Schwarz + quant-error bounds.
// For every S8_K weight q = 16*h + l (h in [-8..7], l in [0..15]), |16*h*(x - x_hat)| <= 128*|x - x_hat| is added
// into p_pos / p_neg so UB_r >= exact_dot_r ALWAYS holds with 0 false negatives (100% bit-exact after Stage 2!).
__global__ void __launch_bounds__(256) k_bp_prep_tc(
    const float* __restrict__ x, int N, int V,
    int8_t* __restrict__ xq1, int8_t* __restrict__ xq2, float* __restrict__ xs,
    float* __restrict__ p_pos, float* __restrict__ p_neg,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb,
    int* __restrict__ surv_cnt,
    unsigned int* __restrict__ part_ctr) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* xt = x + static_cast<size_t>(tok) * kK;

    for (int g = warp; g < kGroups; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
        float sp = (v.x > 0.0f ? v.x : 0.0f) + (v.y > 0.0f ? v.y : 0.0f);
        float sn = (v.x < 0.0f ? -v.x : 0.0f) + (v.y < 0.0f ? -v.y : 0.0f);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
            sp += __shfl_xor_sync(0xFFFFFFFFu, sp, o);
            sn += __shfl_xor_sync(0xFFFFFFFFu, sn, o);
        }
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const float u0 = v.x * inv, u1 = v.y * inv;
        const float r0 = rintf(u0), r1 = rintf(u1);
        const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
        const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
        const uint32_t h2 = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(xq1 + static_cast<size_t>(tok) * kK + g * 64 + lane * 2) = static_cast<uint16_t>(h1);
        *reinterpret_cast<uint16_t*>(xq2 + static_cast<size_t>(tok) * kK + g * 64 + lane * 2) = static_cast<uint16_t>(h2);

        const float sc = am * (1.0f / (127.0f * 254.0f));
        const float xh0 = sc * fmaf(254.0f, r0, d0);
        const float xh1 = sc * fmaf(254.0f, r1, d1);
        float qerr = 128.0f * (fabsf(v.x - xh0) + fabsf(v.y - xh1));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) qerr += __shfl_xor_sync(0xFFFFFFFFu, qerr, o);
        if (lane == 0) {
            const float margin = qerr + 1e-3f * am;
            xs[tok * kGroups + g]    = 16.0f * sc;
            p_pos[tok * kGroups + g] = 15.0f * sp + margin;
            p_neg[tok * kGroups + g] = 15.0f * sn + margin;
        }
    }
    if (threadIdx.x == 0) {
        seed_pack[tok] = (static_cast<unsigned long long>(float_to_ordered_u32(-3.0e38f)) << 32) | static_cast<unsigned long long>(static_cast<uint32_t>(V - 1));
        max_lb[tok] = float_to_ordered_u32(-3.0e38f);
        surv_cnt[tok] = 0;
        part_ctr[tok] = 0u;
    }
}

// Stage 1 (TC N=2..16): Coalesced 16B cp.async.cg + m16n8k32 INT8 Tensor-Core upper-plane scan (~0.22 ms vs 2.44 ms scalar!).
// Grid: ((V + 63) / 64), Block: 128 (4 warps x 16 rows). 0 register spills on sm_120/sm_120a.
template <int NBLK>
__global__ void __launch_bounds__(128, 3) k_bp_stage1_tc(
    const uint8_t* __restrict__ hi_nibbles,
    const float* __restrict__ ep,
    const int8_t* __restrict__ xq1,
    const int8_t* __restrict__ xq2,
    const float* __restrict__ xs,
    const float* __restrict__ p_pos,
    const float* __restrict__ p_neg,
    int V, int nv,
    float* __restrict__ ub_out,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kActPad = 272;                          // 256B + 16B odd-stride pad -> 0 bank conflicts
    __shared__ __align__(16) uint8_t s_hi[64][144];       //  9,216 B (64 rows x 128B + 16B odd pad)
    __shared__ float s_ep[64][4];                         //  1,024 B
    __shared__ __align__(16) int8_t s_x1[NBLK][kActPad];  //  2,176 B (NBLK=8) / 4,352 B (NBLK=16)
    __shared__ __align__(16) int8_t s_x2[NBLK][kActPad];  //  2,176 B (NBLK=8) / 4,352 B (NBLK=16)
    __shared__ float s_xs[NBLK][4];
    __shared__ float s_pp[NBLK][4];
    __shared__ float s_pn[NBLK][4];
    __shared__ float s_blk_u[4][NBLK];
    __shared__ int   s_blk_r[4][NBLK];
    __shared__ float s_blk_lb[4][NBLK];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq   = lane >> 2;
    const int tq   = lane & 3;
    const int t0   = 2 * tq;
    const int t1   = t0 + 1;

    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int lim  = min(64, V - row0);
    const int rA_l = warp * 16 + gq;
    const int rB_l = rA_l + 8;
    const int rA   = row0 + rA_l;
    const int rB   = row0 + rB_l;
    const bool okA = (rA < V);
    const bool okB = (rB < V);

    // Zero unused token slots in SMEM once
    for (int i = tid; i < NBLK * 16; i += 128) {
        const int xt = i >> 4;
        const int c16 = i & 15;
        if (xt >= nv) {
            *reinterpret_cast<uint4*>(&s_x1[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x2[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float u0[4] = {0.f, 0.f, 0.f, 0.f}, eh0[4] = {0.f, 0.f, 0.f, 0.f}, el0[4] = {0.f, 0.f, 0.f, 0.f};
    float u1[4] = {0.f, 0.f, 0.f, 0.f}, eh1[4] = {0.f, 0.f, 0.f, 0.f}, el1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int sb = 0; sb < kNsb; ++sb) {
        // 100% coalesced 128B cacheline cp.async.cg of hi_nibbles (8 threads/row)
        for (int i = tid; i < lim * 8; i += 128) {
            const int r = i >> 3;
            const int c16 = i & 7;
            const void* src = hi_nibbles + static_cast<size_t>(row0 + r) * 1024 + sb * 128 + c16 * 16;
            void* dst = &s_hi[r][c16 * 16];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src));
        }
        for (int i = tid; i < nv * 16; i += 128) {
            const int xt = i >> 4;
            const int c16 = i & 15;
            const size_t xo = static_cast<size_t>(xt) * kK + sb * 256 + c16 * 16;
            void* d1 = &s_x1[xt][c16 * 16];
            void* d2 = &s_x2[xt][c16 * 16];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"(static_cast<unsigned>(__cvta_generic_to_shared(d1))), "l"(xq1 + xo));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"(static_cast<unsigned>(__cvta_generic_to_shared(d2))), "l"(xq2 + xo));
        }
        if (tid < lim) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * kGroups + sb * 4);
        }
        if (tid < NBLK * 4) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            const int gi = sb * 4 + g;
            s_xs[xt][g] = (xt < nv) ? xs[xt * kGroups + gi] : 0.0f;
            s_pp[xt][g] = (xt < nv) ? p_pos[xt * kGroups + gi] : 0.0f;
            s_pn[xt][g] = (xt < nv) ? p_neg[xt * kGroups + gi] : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

#pragma unroll 1
        for (int gg = 0; gg < 4; ++gg) {
            const int goff = gg * 64;
            const uint8_t* pA = &s_hi[okA ? rA_l : 0][gg * 32];
            const uint8_t* pB = &s_hi[okB ? rB_l : 0][gg * 32];
            uint32_t a0[4], a1[4];
            a0[0] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + tq * 2));
            a0[1] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pB + tq * 2));
            a0[2] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + 8 + tq * 2));
            a0[3] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pB + 8 + tq * 2));
            a1[0] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + 16 + tq * 2));
            a1[1] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pB + 16 + tq * 2));
            a1[2] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + 24 + tq * 2));
            a1[3] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pB + 24 + tq * 2));

            const float scA = okA ? s_ep[rA_l][gg] : 0.0f;
            const float scB = okB ? s_ep[rB_l][gg] : 0.0f;
            const float ascA = fabsf(scA), ascB = fabsf(scB);
            const bool posA = (scA >= 0.0f), posB = (scB >= 0.0f);

            auto do_half = [&](int tb, float (&u)[4], float (&eh)[4], float (&el)[4]) {
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tb + gq][goff + tq * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tb + gq][goff + 16 + tq * 4]);
                bw::sm120_mma_s8_m16n8k32(d0, a0, b, d0);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tb + gq][goff + 32 + tq * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tb + gq][goff + 48 + tq * 4]);
                bw::sm120_mma_s8_m16n8k32(d0, a1, b, d0);

                b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tb + gq][goff + tq * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tb + gq][goff + 16 + tq * 4]);
                bw::sm120_mma_s8_m16n8k32(d1, a0, b, d1);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tb + gq][goff + 32 + tq * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tb + gq][goff + 48 + tq * 4]);
                bw::sm120_mma_s8_m16n8k32(d1, a1, b, d1);

                const float f0 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(d0[0]), bw::i32_to_f32_fast_0x4B400000(d1[0]));
                const float f1 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(d0[1]), bw::i32_to_f32_fast_0x4B400000(d1[1]));
                const float f2 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(d0[2]), bw::i32_to_f32_fast_0x4B400000(d1[2]));
                const float f3 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(d0[3]), bw::i32_to_f32_fast_0x4B400000(d1[3]));

                const float c0 = s_xs[tb + t0][gg], c1 = s_xs[tb + t1][gg];
                u[0] = fmaf(scA * c0, f0, u[0]);
                u[1] = fmaf(scA * c1, f1, u[1]);
                u[2] = fmaf(scB * c0, f2, u[2]);
                u[3] = fmaf(scB * c1, f3, u[3]);

                const float pp0 = s_pp[tb + t0][gg], pn0 = s_pn[tb + t0][gg];
                const float pp1 = s_pp[tb + t1][gg], pn1 = s_pn[tb + t1][gg];
                eh[0] = fmaf(ascA, posA ? pp0 : pn0, eh[0]);
                el[0] = fmaf(ascA, posA ? pn0 : pp0, el[0]);
                eh[1] = fmaf(ascA, posA ? pp1 : pn1, eh[1]);
                el[1] = fmaf(ascA, posA ? pn1 : pp1, el[1]);
                eh[2] = fmaf(ascB, posB ? pp0 : pn0, eh[2]);
                el[2] = fmaf(ascB, posB ? pn0 : pp0, el[2]);
                eh[3] = fmaf(ascB, posB ? pp1 : pn1, eh[3]);
                el[3] = fmaf(ascB, posB ? pn1 : pp1, el[3]);
            };

            do_half(0, u0, eh0, el0);
            if constexpr (NBLK == 16) do_half(8, u1, eh1, el1);
        }
        if (sb + 1 < kNsb) __syncthreads();
    }

    auto finish_tok = [&](int tok, float ua, float eha, float ela, float ub, float ehb, float elb) {
        const bool okT = (tok < nv);
        if (okT && okA) ub_out[static_cast<size_t>(tok) * V + rA] = ua + eha;
        if (okT && okB) ub_out[static_cast<size_t>(tok) * V + rB] = ub + ehb;
        const float vuA = (okT && okA) ? ua : -3.0e38f;
        const float vuB = (okT && okB) ? ub : -3.0e38f;
        float bu = vuA;
        int   br = (okT && okA) ? rA : V;
        if (vuB > bu || (vuB == bu && ((okT && okB) ? rB : V) < br)) { bu = vuB; br = (okT && okB) ? rB : V; }
        float bl = fmaxf((okT && okA) ? (ua - ela) : -3.0e38f, (okT && okB) ? (ub - elb) : -3.0e38f);
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            const float ou = __shfl_xor_sync(0xFFFFFFFFu, bu, off);
            const int   orow = __shfl_xor_sync(0xFFFFFFFFu, br, off);
            const float ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
            if (ou > bu || (ou == bu && orow < br)) { bu = ou; br = orow; }
            if (ol > bl) bl = ol;
        }
        if (okT && gq == 0) {
            s_blk_u[warp][tok] = bu;
            s_blk_r[warp][tok] = br;
            s_blk_lb[warp][tok] = bl;
        }
    };
    finish_tok(t0, u0[0], eh0[0], el0[0], u0[2], eh0[2], el0[2]);
    finish_tok(t1, u0[1], eh0[1], el0[1], u0[3], eh0[3], el0[3]);
    if constexpr (NBLK == 16) {
        finish_tok(8 + t0, u1[0], eh1[0], el1[0], u1[2], eh1[2], el1[2]);
        finish_tok(8 + t1, u1[1], eh1[1], el1[1], u1[3], eh1[3], el1[3]);
    }
    __syncthreads();

    if (tid < nv) {
        float best_u = s_blk_u[0][tid];
        int   best_r = s_blk_r[0][tid];
        float best_lb = s_blk_lb[0][tid];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_blk_u[w][tid] > best_u || (s_blk_u[w][tid] == best_u && s_blk_r[w][tid] < best_r)) {
                best_u = s_blk_u[w][tid];
                best_r = s_blk_r[w][tid];
            }
            if (s_blk_lb[w][tid] > best_lb) best_lb = s_blk_lb[w][tid];
        }
        if (best_r < V) {
            const unsigned long long pk = (static_cast<unsigned long long>(float_to_ordered_u32(best_u)) << 32) |
                                          static_cast<unsigned long long>(static_cast<uint32_t>(V - 1 - best_r));
            if (pk > seed_pack[tid]) atomicMax(&seed_pack[tid], pk);
        }
        const uint32_t lb_ord = float_to_ordered_u32(best_lb);
        if (lb_ord > max_lb[tid]) atomicMax(&max_lb[tid], lb_ord);
    }
#else
    (void)hi_nibbles; (void)ep; (void)xq1; (void)xq2; (void)xs; (void)p_pos; (void)p_neg;
    (void)V; (void)nv; (void)ub_out; (void)seed_pack; (void)max_lb;
#endif
}

// Step A: Quantize ndraft <= 8 rotated rows [ndraft][2048] into per-64-group int8 + scale + centered +7.5*sum(x) bias.
__global__ void __launch_bounds__(256) k_bp_draft_quant(
    const float* __restrict__ x, int ndraft,
    int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xbias) {
    const int tok = blockIdx.x;
    if (tok >= ndraft) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* xt = x + static_cast<size_t>(tok) * kK;
    for (int g = warp; g < kGroups; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
        float sm = v.x + v.y;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
            sm += __shfl_xor_sync(0xFFFFFFFFu, sm, o);
        }
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const int q0 = __float2int_rn(v.x * inv);
        const int q1 = __float2int_rn(v.y * inv);
        xq[static_cast<size_t>(tok) * kK + g * 64 + lane * 2 + 0] = static_cast<int8_t>(q0);
        xq[static_cast<size_t>(tok) * kK + g * 64 + lane * 2 + 1] = static_cast<int8_t>(q1);
        if (lane == 0) {
            xd[tok * kGroups + g] = 16.0f * (am / 127.0f);
            xbias[tok * kGroups + g] = 7.5f * sm;
        }
    }
}

// Step B: Persistent 128-CTA sm_120 m16n8k32 INT8 TC scan of 4-bit hi_nibbles [V][1024] for all ndraft <= 8 rows at once!
// Stages 64 rows x 128 B (1 superblock = 4 groups) into SMEM via 100% coalesced 16B cp.async.cg (1 full 128B cacheline/row).
__global__ void __launch_bounds__(128, 3) k_bp_draft_scan_tc(
    const uint8_t* __restrict__ hi_nibbles,
    const float* __restrict__ ep,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ xbias,
    int V, int ndraft,
    float* __restrict__ cval_out,
    int32_t* __restrict__ cidx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t s_xq[8][kK];        // 16,384 B
    __shared__ __align__(16) uint8_t s_hi[64][144];     //  9,216 B (128B/row + 16B odd-stride pad -> 0 bank conflicts)
    __shared__ float s_ep[64][4];                       //  1,024 B (4 group scales per row per superblock)
    __shared__ float s_xd[8][kGroups];                  //  1,024 B
    __shared__ float s_xb[8][kGroups];                  //  1,024 B
    __shared__ float s_sc[64][8];                       //  2,048 B
    __shared__ float s_topv[8][kDraftCandK];            //  1,024 B
    __shared__ int32_t s_topi[8][kDraftCandK];          //  1,024 B
    __shared__ float s_minv[8];                         //     32 B
    __shared__ int32_t s_minp[8];                       //     32 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;       // 0..7
    const int tq = lane & 3;        // 0..3
    const int t0 = 2 * tq;
    const int t1 = t0 + 1;

    // Load all ndraft <= 8 quantized activations once into SMEM (reused across all ~31 vocab row-blocks!)
    for (int i = tid; i < 8 * (kK / 16); i += 128) {
        const int t = i >> 7;
        const int k16 = i & 127;
        *reinterpret_cast<uint4*>(&s_xq[t][k16 * 16]) =
            (t < ndraft) ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * kK + k16 * 16)
                         : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < 8 * kGroups; i += 128) {
        const int t = i >> 5;
        const int g = i & 31;
        s_xd[t][g] = (t < ndraft) ? xd[t * kGroups + g] : 0.0f;
        s_xb[t][g] = (t < ndraft) ? xbias[t * kGroups + g] : 0.0f;
        s_topv[t][g] = -3.0e38f;
        s_topi[t][g] = -1;
    }
    if (tid < 8) { s_minv[tid] = -3.0e38f; s_minp[tid] = 0; }
    __syncthreads();

    const int rA_off = warp * 16 + gq;
    const int rB_off = rA_off + 8;

    for (int row0 = blockIdx.x * 64; row0 < V; row0 += gridDim.x * 64) {
        const int rA = row0 + rA_off;
        const int rB = row0 + rB_off;
        const bool okA = (rA < V);
        const bool okB = (rB < V);
        const int lim = min(64, V - row0);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int sb = 0; sb < kNsb; ++sb) {
            // Coalesced 16B cp.async.cg: 8 consecutive threads load 128 consecutive bytes (1 cacheline) of 1 row!
            for (int i = tid; i < lim * 8; i += 128) {
                const int r = i >> 3;
                const int c16 = i & 7;
                const void* src = hi_nibbles + static_cast<size_t>(row0 + r) * 1024 + sb * 128 + c16 * 16;
                void* dst = &s_hi[r][c16 * 16];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                             "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src));
            }
            if (tid < lim) {
                *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                    *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * kGroups + sb * 4);
            }
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

#pragma unroll 1
            for (int gg = 0; gg < 4; ++gg) {
                const int g = sb * 4 + gg;
                int32_t d[4] = {0, 0, 0, 0};
                const uint8_t* pA = &s_hi[okA ? rA_off : 0][gg * 32];
                const uint8_t* pB = &s_hi[okB ? rB_off : 0][gg * 32];
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint8_t* sA = pA + ks * 16;
                    const uint8_t* sB = pB + ks * 16;
                    uint32_t a[4];
                    a[0] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(sA + tq * 2));
                    a[1] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(sB + tq * 2));
                    a[2] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(sA + 8 + tq * 2));
                    a[3] = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(sB + 8 + tq * 2));
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_xq[gq][g * 64 + ks * 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_xq[gq][g * 64 + ks * 32 + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d, a, b, d);
                }
                const float scA = okA ? s_ep[rA_off][gg] : 0.0f;
                const float scB = okB ? s_ep[rB_off][gg] : 0.0f;
                if (t0 < ndraft) {
                    const float f0 = bw::i32_to_f32_fast_0x4B400000(d[0]);
                    const float f2 = bw::i32_to_f32_fast_0x4B400000(d[2]);
                    const float d0 = s_xd[t0][g], b0 = s_xb[t0][g];
                    acc[0] = fmaf(scA, fmaf(d0, f0, b0), acc[0]);
                    acc[2] = fmaf(scB, fmaf(d0, f2, b0), acc[2]);
                }
                if (t1 < ndraft) {
                    const float f1 = bw::i32_to_f32_fast_0x4B400000(d[1]);
                    const float f3 = bw::i32_to_f32_fast_0x4B400000(d[3]);
                    const float d1 = s_xd[t1][g], b1 = s_xb[t1][g];
                    acc[1] = fmaf(scA, fmaf(d1, f1, b1), acc[1]);
                    acc[3] = fmaf(scB, fmaf(d1, f3, b1), acc[3]);
                }
            }
            __syncthreads();
        }
        s_sc[rA_off][t0] = okA ? acc[0] : -3.0e38f;
        s_sc[rA_off][t1] = okA ? acc[1] : -3.0e38f;
        s_sc[rB_off][t0] = okB ? acc[2] : -3.0e38f;
        s_sc[rB_off][t1] = okB ? acc[3] : -3.0e38f;
        __syncthreads();

        // Update block-local top-32 for each draft token (1 thread per token checks 64 rows against s_minv[t];
        // fast-path skips ~99% of rows with 1 register compare).
        if (tid < ndraft) {
            const int t = tid;
            float mv = s_minv[t];
            int mp = s_minp[t];
            for (int r = 0; r < lim; ++r) {
                const float v = s_sc[r][t];
                if (v > mv) {
                    s_topv[t][mp] = v;
                    s_topi[t][mp] = row0 + r;
                    float nmv = s_topv[t][0];
                    int nmp = 0;
#pragma unroll 4
                    for (int k = 1; k < kDraftCandK; ++k) {
                        if (s_topv[t][k] < nmv) { nmv = s_topv[t][k]; nmp = k; }
                    }
                    mv = nmv;
                    mp = nmp;
                }
            }
            s_minv[t] = mv;
            s_minp[t] = mp;
        }
        __syncthreads();
    }

    // Write this CTA's 32 candidates per draft token
    for (int i = tid; i < ndraft * kDraftCandK; i += 128) {
        const int t = i / kDraftCandK;
        const int k = i % kDraftCandK;
        const size_t dst = (static_cast<size_t>(t) * kDraftBlocks + blockIdx.x) * kDraftCandK + k;
        cval_out[dst] = s_topv[t][k];
        cidx_out[dst] = s_topi[t][k];
    }
#else
    (void)hi_nibbles; (void)ep; (void)xq; (void)xd; (void)xbias;
    (void)V; (void)ndraft; (void)cval_out; (void)cidx_out;
#endif
}

// Step C: Merge 128 * 32 = 4,096 candidates per draft row -> top-32 -> exact S8_K rescore (WPR=2) -> exact sorted top-16!
__global__ void __launch_bounds__(256) k_bp_draft_merge_exact(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const float* __restrict__ cval,
    const int32_t* __restrict__ cidx,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_tok) {
    constexpr int kNC = kDraftBlocks * kDraftCandK;   // 4,096
    __shared__ float sv[kNC];
    __shared__ int32_t si[kNC];
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ int32_t wp[8];
    __shared__ int32_t top32_i[kDraftCandK];
    __shared__ float top32_v[kDraftCandK];
    __shared__ float s_half[4][2];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = static_cast<size_t>(tok) * kNC;
    for (int i = tid; i < kNC; i += 256) {
        sv[i] = cval[base + i];
        si[i] = cidx[base + i];
    }
    __syncthreads();

    // Pick top-32 approximate candidates
    for (int k = 0; k < kDraftCandK; ++k) {
        float bv = -3.0e38f;
        int32_t bi = 0x7fffffff;
        int32_t bp = -1;
        for (int i = tid; i < kNC; i += 256) {
            const int32_t ix = si[i];
            if (ix >= 0) {
                const float v = sv[i];
                if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; bp = i; }
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; wp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int32_t ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            }
            if (p >= 0) si[p] = -1;
            top32_i[k] = (p >= 0) ? ix : 0;
        }
        __syncthreads();
    }

    // Re-score all 32 candidates with exact S8_K dot (8 warps = 4 rows x WPR=2 per pass, 8 passes)
    const int rslot = warp >> 1;   // 0..3
    const int part  = warp & 1;    // 0..1
    const float* x_tok = x + static_cast<size_t>(tok) * kK;
    for (int c0 = 0; c0 < kDraftCandK; c0 += 4) {
        const int r = top32_i[c0 + rslot];
        const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x_tok, part, lane);
        if (lane == 0) s_half[rslot][part] = hacc;
        __syncthreads();
        if (part == 0 && lane == 0) top32_v[c0 + rslot] = s_half[rslot][0] + s_half[rslot][1];
        __syncthreads();
    }

    // Sort top-16 descending by exact S8_K score
    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            int bj = k;
            float bv = top32_v[k];
            int32_t bi = top32_i[k];
            for (int j = k + 1; j < kDraftCandK; ++j) {
                const float vj = top32_v[j];
                const int32_t ij = top32_i[j];
                if (vj > bv || (vj == bv && ij < bi)) { bv = vj; bi = ij; bj = j; }
            }
            if (bj != k) {
                top32_v[bj] = top32_v[k];
                top32_i[bj] = top32_i[k];
                top32_v[k] = bv;
                top32_i[k] = bi;
            }
            out_val[tok * 16 + k] = top32_v[k];
            out_tok[tok * 16 + k] = top32_i[k];
        }
    }
}

// =====================================================================================================================
// Opt-in Lossless Top-K (1 <= K <= 64) Cauchy-Schwarz Verifier (STRATA_BW_Q4_VHEAD_TOPK=1)
// Reuses Stage-1 ub[N][V] + resident 4-bit hi_nibbles (0 MiB extra head VRAM) and exact_s8_half_dot (0 ULP).
// =====================================================================================================================

// Stage 1.5a: Grid (kStage2Blocks=64, N), Block 256. Each block extracts exact Top-M (M <= 64) of ub over its disjoint
// vocab slice using 1-thread-refresh (only the 1 winning thread rescans its <=16 local elements per iteration).
__global__ void __launch_bounds__(256) k_bp_ub_blk_topk(
    const float* __restrict__ ub,
    int V,
    int M,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_i) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_win_i;

    const int b = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int per_blk = (V + kStage2Blocks - 1) / kStage2Blocks;
    const int lo = b * per_blk;
    const int hi = min(V, lo + per_blk);
    const float* urow = ub + static_cast<size_t>(tok) * V;
    const size_t base = (static_cast<size_t>(tok) * kStage2Blocks + b) * kTopKMax;

    constexpr int kMaxPerThr = 16;
    const bool fits_reg = (hi - lo) <= 256 * kMaxPerThr;
    float lv[kMaxPerThr];
    int32_t li[kMaxPerThr];

    float tv = -3.402823466e+38f;
    int32_t ti = 0x7fffffff;
#pragma unroll
    for (int m = 0; m < kMaxPerThr; ++m) {
        const int idx = lo + tid + 256 * m;
        if (fits_reg && idx < hi) {
            const float v = urow[idx];
            lv[m] = v;
            li[m] = idx;
            if (vhead_better(v, idx, tv, ti)) { tv = v; ti = idx; }
        } else {
            lv[m] = -3.402823466e+38f;
            li[m] = -1;
        }
    }

    for (int k = 0; k < M; ++k) {
        float wv = tv;
        int32_t wi = ti;
        if (!fits_reg) {
            wv = -3.402823466e+38f;
            wi = 0x7fffffff;
            for (int idx = lo + tid; idx < hi; idx += 256) {
                bool used = false;
                for (int prev = 0; prev < k; ++prev) {
                    if (out_i[base + prev] == idx) { used = true; break; }
                }
                if (!used) {
                    const float v = urow[idx];
                    if (vhead_better(v, idx, wv, wi)) { wv = v; wi = idx; }
                }
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (vhead_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (tid < 32) {
            float gv = (tid < 8) ? s_v[tid] : -3.402823466e+38f;
            int32_t gi = (tid < 8) ? s_i[tid] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (vhead_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) {
                s_win_i = gi;
                out_v[base + k] = (gi < V) ? gv : -3.402823466e+38f;
                out_i[base + k] = (gi < V) ? gi : -1;
            }
        }
        __syncthreads();
        if (fits_reg && ti == s_win_i) {
            tv = -3.402823466e+38f;
            ti = 0x7fffffff;
#pragma unroll
            for (int m = 0; m < kMaxPerThr; ++m) {
                if (li[m] == s_win_i) li[m] = -1;
                else if (li[m] >= 0 && vhead_better(lv[m], li[m], tv, ti)) { tv = lv[m]; ti = li[m]; }
            }
        }
    }
}

// Stage 1.5b: Grid (N), Block 256. Merge 64*M disjoint block winners -> Top-M distinct seed rows -> evaluate exact S8_K
// dot (4 rows x WPR=2 per pass) -> certified K-th largest exact score sets thresh[tok] (0 false negatives by pigeonhole).
__global__ void __launch_bounds__(256) k_bp_seed_topk_exact(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const float* __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    int V,
    int K,
    int M,
    float* __restrict__ thresh) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_win_i;
    __shared__ int32_t seed_i[kTopKMax];
    __shared__ float seed_v[kTopKMax];
    __shared__ float s_half[4][2];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int kCandPerThr = (kStage2Blocks * kTopKMax + 255) / 256;  // 16
    const size_t rbase = static_cast<size_t>(tok) * kStage2Blocks * kTopKMax;

    float cv[kCandPerThr];
    int32_t ci[kCandPerThr];
    float tv = -3.402823466e+38f;
    int32_t ti = 0x7fffffff;
#pragma unroll
    for (int m = 0; m < kCandPerThr; ++m) {
        const int c = tid + 256 * m;
        const int rem = c & (kTopKMax - 1);
        if (rem < M) {
            const int32_t ix = blk_i[rbase + c];
            const float v = blk_v[rbase + c];
            cv[m] = v;
            ci[m] = ix;
            if (ix >= 0 && vhead_better(v, ix, tv, ti)) { tv = v; ti = ix; }
        } else {
            cv[m] = -3.402823466e+38f;
            ci[m] = -1;
        }
    }

    for (int k = 0; k < M; ++k) {
        float wv = tv;
        int32_t wi = ti;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (vhead_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (tid < 32) {
            float gv = (tid < 8) ? s_v[tid] : -3.402823466e+38f;
            int32_t gi = (tid < 8) ? s_i[tid] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (vhead_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) {
                s_win_i = gi;
                seed_i[k] = (gi < V) ? gi : -1;
            }
        }
        __syncthreads();
        if (ti == s_win_i) {
            tv = -3.402823466e+38f;
            ti = 0x7fffffff;
#pragma unroll
            for (int m = 0; m < kCandPerThr; ++m) {
                if (ci[m] == s_win_i) ci[m] = -1;
                else if (ci[m] >= 0 && vhead_better(cv[m], ci[m], tv, ti)) { tv = cv[m]; ti = ci[m]; }
            }
        }
    }

    // Evaluate exact S8_K dot on all M distinct seed rows (8 warps = 4 rows x WPR=2 per pass)
    const int rslot = warp >> 1;
    const int part = warp & 1;
    const float* x_tok = x + static_cast<size_t>(tok) * kK;
    for (int c0 = 0; c0 < M; c0 += 4) {
        const int slot = c0 + rslot;
        const int32_t r = (slot < M) ? seed_i[slot] : -1;
        const bool active = (r >= 0 && r < V);
        if (active) {
            const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x_tok, part, lane);
            if (lane == 0) s_half[rslot][part] = hacc;
        }
        __syncthreads();
        if (slot < M && part == 0 && lane == 0) {
            seed_v[slot] = active ? (s_half[rslot][0] + s_half[rslot][1]) : -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int nvalid = 0;
        for (int j = 0; j < M; ++j) {
            if (seed_i[j] >= 0 && isfinite(seed_v[j])) {
                seed_v[nvalid++] = seed_v[j];
            }
        }
        if (nvalid < K) {
            thresh[tok] = -3.402823466e+38f;
        } else {
            for (int k = 0; k < K; ++k) {
                int bj = k;
                float bv = seed_v[k];
                for (int j = k + 1; j < nvalid; ++j) {
                    if (seed_v[j] > bv) { bv = seed_v[j]; bj = j; }
                }
                if (bj != k) {
                    seed_v[bj] = seed_v[k];
                    seed_v[k] = bv;
                }
            }
            const float kth = seed_v[K - 1];
            const float guard = 1e-4f * fabsf(kth) + 1e-4f;
            thresh[tok] = kth - guard;
        }
    }
}

// Stage 2b: Fixed-grid persistent exact S8_K Top-K over survivors (constant grid -> CUDA-Graph safe!).
// Grid: (kStage2Blocks, N), Block: 128 (2 rows x WPR=2). Automatic full-vocab fallback if surv_cnt > kMaxSurv or < K.
__global__ void __launch_bounds__(128) k_bp_stage2_exact_topk(
    const uint8_t* __restrict__ wire_s8k,
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    const float* __restrict__ x,
    const int* __restrict__ surv_idx,
    const int* __restrict__ surv_cnt,
    int V,
    int K,
    float* __restrict__ blk_v,
    int32_t* __restrict__ blk_i) {
    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;
    const int part = warp & 1;

    const int raw_cnt = surv_cnt[tok];
    const bool overflow = (raw_cnt > kMaxSurv) || (raw_cnt < K);
    const int total = overflow ? V : raw_cnt;
    const int* sidx = surv_idx + static_cast<size_t>(tok) * kMaxSurv;
    const float* x_tok = x + static_cast<size_t>(tok) * kK;

    __shared__ float s_part[2][2];
    __shared__ float s_topv[kTopKMax];
    __shared__ int32_t s_topi[kTopKMax];
    __shared__ float s_minv;
    __shared__ int32_t s_mini;
    __shared__ int s_minp;

    if (threadIdx.x < kTopKMax) {
        s_topv[threadIdx.x] = -3.402823466e+38f;
        s_topi[threadIdx.x] = 0x7fffffff;
    }
    if (threadIdx.x == 0) {
        s_minv = -3.402823466e+38f;
        s_mini = 0x7fffffff;
        s_minp = 0;
    }
    __syncthreads();

    const int stride = nb * 2;
    for (int base = b * 2; base < total; base += stride) {
        const int idx = base + rslot;
        const bool active = (idx < total);
        const int r = active ? (overflow ? idx : sidx[idx]) : 0;
        if (active) {
            const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x_tok, part, lane);
            if (lane == 0) s_part[rslot][part] = hacc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int rs = 0; rs < 2; ++rs) {
                const int idx_rs = base + rs;
                if (idx_rs >= total) break;
                const int32_t r_rs = overflow ? idx_rs : sidx[idx_rs];
                const float val = s_part[rs][0] + s_part[rs][1];
                if (vhead_better(val, r_rs, s_minv, s_mini)) {
                    s_topv[s_minp] = val;
                    s_topi[s_minp] = r_rs;
                    float mv = s_topv[0];
                    int32_t mi = s_topi[0];
                    int mp = 0;
                    for (int j = 1; j < K; ++j) {
                        if (vhead_better(mv, mi, s_topv[j], s_topi[j])) {
                            mv = s_topv[j];
                            mi = s_topi[j];
                            mp = j;
                        }
                    }
                    s_minv = mv;
                    s_mini = mi;
                    s_minp = mp;
                }
            }
        }
        __syncthreads();
    }

    const size_t dst = (static_cast<size_t>(tok) * kStage2Blocks + b) * kTopKMax;
    if (threadIdx.x < kTopKMax) {
        const int k = threadIdx.x;
        if (k < K && s_topi[k] < V) {
            blk_v[dst + k] = s_topv[k];
            blk_i[dst + k] = s_topi[k];
        } else {
            blk_v[dst + k] = -3.402823466e+38f;
            blk_i[dst + k] = -1;
        }
    }
}

// Stage 2c: Grid (N), Block 256. Merge 64*K exact block winners into exact descending Top-K [N][64].
__global__ void __launch_bounds__(256) k_bp_stage2_merge_topk(
    const float* __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    int V,
    int K,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_win_i;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int kCandPerThr = (kStage2Blocks * kTopKMax + 255) / 256;  // 16
    const size_t rbase = static_cast<size_t>(tok) * kStage2Blocks * kTopKMax;

    float cv[kCandPerThr];
    int32_t ci[kCandPerThr];
    float tv = -3.402823466e+38f;
    int32_t ti = 0x7fffffff;
#pragma unroll
    for (int m = 0; m < kCandPerThr; ++m) {
        const int c = tid + 256 * m;
        const int rem = c & (kTopKMax - 1);
        if (rem < K) {
            const int32_t ix = blk_i[rbase + c];
            const float v = blk_v[rbase + c];
            cv[m] = v;
            ci[m] = ix;
            if (ix >= 0 && vhead_better(v, ix, tv, ti)) { tv = v; ti = ix; }
        } else {
            cv[m] = -3.402823466e+38f;
            ci[m] = -1;
        }
    }

    const size_t obase = static_cast<size_t>(tok) * kTopKMax;
    for (int k = 0; k < K; ++k) {
        float wv = tv;
        int32_t wi = ti;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (vhead_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (tid < 32) {
            float gv = (tid < 8) ? s_v[tid] : -3.402823466e+38f;
            int32_t gi = (tid < 8) ? s_i[tid] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (vhead_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) {
                s_win_i = gi;
                out_val[obase + k] = (gi < V) ? gv : -3.402823466e+38f;
                out_idx[obase + k] = (gi < V) ? gi : -1;
            }
        }
        __syncthreads();
        if (ti == s_win_i) {
            tv = -3.402823466e+38f;
            ti = 0x7fffffff;
#pragma unroll
            for (int m = 0; m < kCandPerThr; ++m) {
                if (ci[m] == s_win_i) ci[m] = -1;
                else if (ci[m] >= 0 && vhead_better(cv[m], ci[m], tv, ti)) { tv = cv[m]; ti = ci[m]; }
            }
        }
    }
    if (tid >= K && tid < kTopKMax) {
        out_val[obase + tid] = -3.402823466e+38f;
        out_idx[obase + tid] = -1;
    }
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_vhead_build(BwVheadBitplane& bp, const uint8_t* wire_s8k, const int8_t* qp, const float* ep,
                    int V, int K, uint64_t keep_free, int device, std::string& err) {
    bw_vhead_release(bp);
#if defined(STRATA_USE_HIP)
    (void)wire_s8k; (void)qp; (void)ep; (void)V; (void)K; (void)keep_free; (void)device; (void)err;
    return true;
#else
    if (!bw::vhead_on(device) || (!wire_s8k && !(qp && ep)) || K != 2048 || V <= 0) return true;
    const size_t hi_bytes = static_cast<size_t>(V) * 1024;
    const size_t ep_bytes = ep ? 0 : static_cast<size_t>(V) * kGroups * sizeof(float);
    const uint64_t need = hi_bytes + ep_bytes;
    const uint64_t freeb = q4_free_device_bytes(device, nullptr);
    if (need + keep_free > freeb) {
        std::fprintf(stderr, "q4lite bw: bit-plane lm_head skipped (need %.1f MiB + reserve %.1f MiB > free %.1f MiB)\n",
                     need / 1048576.0, keep_free / 1048576.0, freeb / 1048576.0);
        return true;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&bp.hi_nibbles), hi_bytes);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    if (!ep) {
        e = cudaMalloc(reinterpret_cast<void**>(&bp.group_scales), ep_bytes);
        if (e != cudaSuccess) {
            cudaFree(bp.hi_nibbles);
            bp.hi_nibbles = nullptr;
            (void)cudaGetLastError();
            return true;
        }
        bp.ep_view = bp.group_scales;
        bp.borrowed_ep = false;
    } else {
        bp.ep_view = ep;
        bp.borrowed_ep = true;
    }
    bp.wire_s8k = wire_s8k;
    bp.qp_view = qp;
    bp.V = V;
    bp.K = K;
    bp.bytes = need;

    if (wire_s8k) {
        k_pack_s8k_bitplane<<<V, 256>>>(wire_s8k, V, bp.hi_nibbles, bp.borrowed_ep ? nullptr : bp.group_scales);
    } else {
        k_pack_qp_bitplane<<<V, 256>>>(qp, V, bp.hi_nibbles);
    }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        err = std::string("bw_vhead_build: ") + cudaGetErrorString(e);
        bw_vhead_release(bp);
        return false;
    }
    std::fprintf(stderr, "q4lite bw: lossless kBlocks=64 bit-plane lm_head built (%.1f MiB, V=%d, qp=%s)\n",
                 bp.bytes / 1048576.0, V, qp ? "yes" : "wire");
    return true;
#endif
}

void bw_vhead_release(BwVheadBitplane& bp) {
    if (bp.hi_nibbles) cudaFree(bp.hi_nibbles);
    if (bp.group_scales && !bp.borrowed_ep) cudaFree(bp.group_scales);
    bp = BwVheadBitplane{};
}

bool bw_vhead_scratch_alloc(BwVheadScratch& sc, int max_n, int V, std::string& err, bool alloc_topk) {
    bw_vhead_scratch_free(sc);
#if defined(STRATA_USE_HIP)
    (void)max_n; (void)V; (void)err; (void)alloc_topk;
    return true;
#else
    if (max_n <= 0 || V <= 0) return true;
    const int mn = std::min(max_n, 16);
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t b_p  = al(static_cast<size_t>(mn) * kGroups * sizeof(float));
    const size_t b_ub = al(static_cast<size_t>(mn) * V * sizeof(float));
    const size_t b_sp = al(static_cast<size_t>(mn) * sizeof(unsigned long long));
    const size_t b_sm = al(static_cast<size_t>(mn) * sizeof(int));
    const size_t b_su = al(static_cast<size_t>(mn) * sizeof(unsigned int));
    const size_t b_sf = al(static_cast<size_t>(mn) * sizeof(float));
    const size_t b_si = al(static_cast<size_t>(mn) * kMaxSurv * sizeof(int));
    const size_t b_pv = al(static_cast<size_t>(mn) * kStage2Blocks * sizeof(float));
    const size_t b_pi = al(static_cast<size_t>(mn) * kStage2Blocks * sizeof(int));
    const size_t b_txq = al(static_cast<size_t>(mn) * kK * sizeof(int8_t));
    const size_t b_txs = al(static_cast<size_t>(mn) * kGroups * sizeof(float));
    const size_t b_dxq = al(8ull * kK * sizeof(int8_t));
    const size_t b_dxd = al(8ull * kGroups * sizeof(float));
    const size_t b_dcv = al(8ull * kDraftBlocks * kDraftCandK * sizeof(float));
    const size_t b_dci = al(8ull * kDraftBlocks * kDraftCandK * sizeof(int32_t));
    const size_t b_tkbv = alloc_topk ? al(static_cast<size_t>(mn) * kStage2Blocks * kTopKMax * sizeof(float)) : 0;
    const size_t b_tkbi = alloc_topk ? al(static_cast<size_t>(mn) * kStage2Blocks * kTopKMax * sizeof(int32_t)) : 0;
    const size_t b_tkov = alloc_topk ? al(static_cast<size_t>(mn) * kTopKMax * sizeof(float)) : 0;
    const size_t b_tkoi = alloc_topk ? al(static_cast<size_t>(mn) * kTopKMax * sizeof(int32_t)) : 0;
    const size_t total = 2 * b_p + b_ub + b_sp + b_sm + 2 * b_su + b_sf + b_si + b_pv + b_pi +
                         2 * b_txq + b_txs + b_dxq + 2 * b_dxd + b_dcv + b_dci +
                         b_tkbv + b_tkbi + b_tkov + b_tkoi;

    cudaError_t e = cudaMalloc(&sc.arena, total);
    if (e != cudaSuccess) {
        err = std::string("bw_vhead_scratch_alloc: ") + cudaGetErrorString(e);
        return false;
    }
    sc.arena_bytes = total;
    sc.max_n = mn;
    sc.V = V;
    uint8_t* p = static_cast<uint8_t*>(sc.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += b; return static_cast<void*>(r); };
    sc.p_pos       = static_cast<float*>(take(b_p));
    sc.p_neg       = static_cast<float*>(take(b_p));
    sc.ub          = static_cast<float*>(take(b_ub));
    sc.seed_pack   = static_cast<unsigned long long*>(take(b_sp));
    sc.surv_cnt    = static_cast<int*>(take(b_sm));
    sc.max_lb      = static_cast<unsigned int*>(take(b_su));
    sc.part_ctr    = static_cast<unsigned int*>(take(b_su));
    sc.thresh      = static_cast<float*>(take(b_sf));
    sc.surv_idx    = static_cast<int*>(take(b_si));
    sc.part_v      = static_cast<float*>(take(b_pv));
    sc.part_i      = static_cast<int*>(take(b_pi));
    sc.tc_xq1      = static_cast<int8_t*>(take(b_txq));
    sc.tc_xq2      = static_cast<int8_t*>(take(b_txq));
    sc.tc_xs       = static_cast<float*>(take(b_txs));
    sc.draft_xq    = static_cast<int8_t*>(take(b_dxq));
    sc.draft_xd    = static_cast<float*>(take(b_dxd));
    sc.draft_xbias = static_cast<float*>(take(b_dxd));
    sc.draft_cval  = static_cast<float*>(take(b_dcv));
    sc.draft_cidx  = static_cast<int32_t*>(take(b_dci));
    if (alloc_topk) {
        sc.topk_blk_v = static_cast<float*>(take(b_tkbv));
        sc.topk_blk_i = static_cast<int32_t*>(take(b_tkbi));
        sc.topk_out_v = static_cast<float*>(take(b_tkov));
        sc.topk_out_i = static_cast<int32_t*>(take(b_tkoi));
    }
    return true;
#endif
}

void bw_vhead_scratch_free(BwVheadScratch& sc) {
    if (sc.arena) cudaFree(sc.arena);
    sc = BwVheadScratch{};
}

void bw_vhead_argmax(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N,
                     int* d_argmax, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)bp; (void)sc; (void)x; (void)N; (void)d_argmax; (void)s;
#else
    if (!bp.valid() || !sc.arena || N < 1 || sc.max_n < 1) return;
    int dev = 0;
    const bool has_tc80 = (cudaGetDevice(&dev) == cudaSuccess) && bw::device_profile(dev).has_tc_sm80;
    const unsigned grid_tc = static_cast<unsigned>((bp.V + 63) / 64);
    for (int off = 0; off < N; off += sc.max_n) {
        const int nb = std::min(sc.max_n, N - off);
        const float* x_sub = x + static_cast<size_t>(off) * kK;
        int* am_sub = d_argmax + off;
        if (nb == 1 || !has_tc80) {
            k_bp_prep<<<nb, 256, 0, s>>>(x_sub, nb, bp.V, sc.p_pos, sc.p_neg, sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr);
            if (nb == 1) launch_bp_stage1<1>(bp, sc, x_sub, 1, s);
            else if (nb == 2) launch_bp_stage1<2>(bp, sc, x_sub, 2, s);
            else if (nb == 3) launch_bp_stage1<3>(bp, sc, x_sub, 3, s);
            else if (nb == 4) launch_bp_stage1<4>(bp, sc, x_sub, 4, s);
            else if (nb <= 8) launch_bp_stage1<8>(bp, sc, x_sub, nb, s);
            else if (nb <= 12) launch_bp_stage1<12>(bp, sc, x_sub, nb, s);
            else launch_bp_stage1<16>(bp, sc, x_sub, nb, s);
        } else {
            k_bp_prep_tc<<<nb, 256, 0, s>>>(x_sub, nb, bp.V, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                            sc.p_pos, sc.p_neg, sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr);
            if (nb <= 8) {
                k_bp_stage1_tc<8><<<grid_tc, 128, 0, s>>>(bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                                          sc.p_pos, sc.p_neg, bp.V, nb, sc.ub, sc.seed_pack, sc.max_lb);
            } else {
                k_bp_stage1_tc<16><<<grid_tc, 128, 0, s>>>(bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                                           sc.p_pos, sc.p_neg, bp.V, nb, sc.ub, sc.seed_pack, sc.max_lb);
            }
        }
        k_bp_seed_exact<<<nb, 64, 0, s>>>(bp.wire_s8k, bp.qp_view, bp.ep_view, x_sub, sc.seed_pack, sc.max_lb, nb, bp.V, sc.thresh);
        k_bp_filter<<<dim3(static_cast<unsigned>((bp.V + 255) / 256), nb), 256, 0, s>>>(sc.ub, sc.thresh, bp.V, sc.surv_idx, sc.surv_cnt);
        k_bp_stage2_exact<<<dim3(kStage2Blocks, nb), 128, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, x_sub, sc.surv_idx, sc.surv_cnt, sc.seed_pack,
            bp.V, sc.part_v, sc.part_i, sc.part_ctr, am_sub);
    }
#endif
}

void bw_vhead_topk64(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N, int K,
                     float* out_val, int32_t* out_idx, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)bp; (void)sc; (void)x; (void)N; (void)K; (void)out_val; (void)out_idx; (void)s;
#else
    if (!bp.valid() || !sc.topk_ready() || N < 1 || sc.max_n < 1 || !out_val || !out_idx) return;
    const int k_eff = std::min(std::max(1, K), std::min(kTopKMax, bp.V));
    const int m_seed = std::min(bp.V, std::min(kTopKMax, std::max(k_eff + 16, 32)));
    int dev = 0;
    const bool has_tc80 = (cudaGetDevice(&dev) == cudaSuccess) && bw::device_profile(dev).has_tc_sm80;
    const unsigned grid_tc = static_cast<unsigned>((bp.V + 63) / 64);
    for (int off = 0; off < N; off += sc.max_n) {
        const int nb = std::min(sc.max_n, N - off);
        const float* x_sub = x + static_cast<size_t>(off) * kK;
        float* ov_sub = out_val + static_cast<size_t>(off) * kTopKMax;
        int32_t* oi_sub = out_idx + static_cast<size_t>(off) * kTopKMax;
        if (nb == 1 || !has_tc80) {
            k_bp_prep<<<nb, 256, 0, s>>>(x_sub, nb, bp.V, sc.p_pos, sc.p_neg, sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr, 1e-4f);
            if (nb == 1) launch_bp_stage1<1>(bp, sc, x_sub, 1, s);
            else if (nb == 2) launch_bp_stage1<2>(bp, sc, x_sub, 2, s);
            else if (nb == 3) launch_bp_stage1<3>(bp, sc, x_sub, 3, s);
            else if (nb == 4) launch_bp_stage1<4>(bp, sc, x_sub, 4, s);
            else if (nb <= 8) launch_bp_stage1<8>(bp, sc, x_sub, nb, s);
            else if (nb <= 12) launch_bp_stage1<12>(bp, sc, x_sub, nb, s);
            else launch_bp_stage1<16>(bp, sc, x_sub, nb, s);
        } else {
            k_bp_prep_tc<<<nb, 256, 0, s>>>(x_sub, nb, bp.V, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                            sc.p_pos, sc.p_neg, sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr);
            if (nb <= 8) {
                k_bp_stage1_tc<8><<<grid_tc, 128, 0, s>>>(bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                                          sc.p_pos, sc.p_neg, bp.V, nb, sc.ub, sc.seed_pack, sc.max_lb);
            } else {
                k_bp_stage1_tc<16><<<grid_tc, 128, 0, s>>>(bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xq2, sc.tc_xs,
                                                           sc.p_pos, sc.p_neg, bp.V, nb, sc.ub, sc.seed_pack, sc.max_lb);
            }
        }
        k_bp_ub_blk_topk<<<dim3(kStage2Blocks, nb), 256, 0, s>>>(sc.ub, bp.V, m_seed, sc.topk_blk_v, sc.topk_blk_i);
        k_bp_seed_topk_exact<<<nb, 256, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, x_sub, sc.topk_blk_v, sc.topk_blk_i, bp.V, k_eff, m_seed, sc.thresh);
        k_bp_filter<<<dim3(static_cast<unsigned>((bp.V + 255) / 256), nb), 256, 0, s>>>(
            sc.ub, sc.thresh, bp.V, sc.surv_idx, sc.surv_cnt);
        k_bp_stage2_exact_topk<<<dim3(kStage2Blocks, nb), 128, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, x_sub, sc.surv_idx, sc.surv_cnt, bp.V, k_eff, sc.topk_blk_v, sc.topk_blk_i);
        k_bp_stage2_merge_topk<<<nb, 256, 0, s>>>(sc.topk_blk_v, sc.topk_blk_i, bp.V, k_eff, ov_sub, oi_sub);
    }
#endif
}

void bw_vhead_draft_topk16(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x_rot, int ndraft,
                           float* out_val, int32_t* out_tok, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)bp; (void)sc; (void)x_rot; (void)ndraft; (void)out_val; (void)out_tok; (void)s;
#else
    int dev = 0;
    if (!bp.valid() || !sc.arena || !sc.draft_xq || ndraft < 1 || ndraft > 8) return;
    if (cudaGetDevice(&dev) != cudaSuccess || !bw::device_profile(dev).has_tc_sm80) return;
    k_bp_draft_quant<<<ndraft, 256, 0, s>>>(x_rot, ndraft, sc.draft_xq, sc.draft_xd, sc.draft_xbias);
    k_bp_draft_scan_tc<<<kDraftBlocks, 128, 0, s>>>(
        bp.hi_nibbles, bp.ep_view, sc.draft_xq, sc.draft_xd, sc.draft_xbias,
        bp.V, ndraft, sc.draft_cval, sc.draft_cidx);
    k_bp_draft_merge_exact<<<ndraft, 256, 0, s>>>(
        bp.wire_s8k, bp.qp_view, bp.ep_view, x_rot, sc.draft_cval, sc.draft_cidx, out_val, out_tok);
#endif
}

}  // namespace strata::q4lite::gpu
