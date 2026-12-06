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
    unsigned int* __restrict__ part_ctr) {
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
            p_pos[tok * kGroups + g] = 15.0f * sp;
            p_neg[tok * kGroups + g] = 15.0f * sn;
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

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_vhead_build(BwVheadBitplane& bp, const uint8_t* wire_s8k, const int8_t* qp, const float* ep,
                    int V, int K, uint64_t keep_free, int device, std::string& err) {
    bw_vhead_release(bp);
#if defined(STRATA_USE_HIP)
    (void)wire_s8k; (void)qp; (void)ep; (void)V; (void)K; (void)keep_free; (void)device; (void)err;
    return true;
#else
    if (!bw::vhead_on(device) || !wire_s8k || K != 2048 || V <= 0) return true;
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

    k_pack_s8k_bitplane<<<V, 256>>>(wire_s8k, V, bp.hi_nibbles, bp.borrowed_ep ? nullptr : bp.group_scales);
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

bool bw_vhead_scratch_alloc(BwVheadScratch& sc, int max_n, int V, std::string& err) {
    bw_vhead_scratch_free(sc);
#if defined(STRATA_USE_HIP)
    (void)max_n; (void)V; (void)err;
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
    const size_t total = 2 * b_p + b_ub + b_sp + b_sm + 2 * b_su + b_sf + b_si + b_pv + b_pi;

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
    sc.p_pos     = static_cast<float*>(take(b_p));
    sc.p_neg     = static_cast<float*>(take(b_p));
    sc.ub        = static_cast<float*>(take(b_ub));
    sc.seed_pack = static_cast<unsigned long long*>(take(b_sp));
    sc.surv_cnt  = static_cast<int*>(take(b_sm));
    sc.max_lb    = static_cast<unsigned int*>(take(b_su));
    sc.part_ctr  = static_cast<unsigned int*>(take(b_su));
    sc.thresh    = static_cast<float*>(take(b_sf));
    sc.surv_idx  = static_cast<int*>(take(b_si));
    sc.part_v    = static_cast<float*>(take(b_pv));
    sc.part_i    = static_cast<int*>(take(b_pi));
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
    if (!bp.valid() || !sc.arena || N < 1 || N > sc.max_n) return;
    k_bp_prep<<<N, 256, 0, s>>>(x, N, bp.V, sc.p_pos, sc.p_neg, sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr);
    if (N == 1) launch_bp_stage1<1>(bp, sc, x, 1, s);
    else if (N == 2) launch_bp_stage1<2>(bp, sc, x, 2, s);
    else if (N == 3) launch_bp_stage1<3>(bp, sc, x, 3, s);
    else if (N == 4) launch_bp_stage1<4>(bp, sc, x, 4, s);
    else if (N <= 8) launch_bp_stage1<8>(bp, sc, x, N, s);
    else launch_bp_stage1<16>(bp, sc, x, N, s);
    k_bp_seed_exact<<<N, 64, 0, s>>>(bp.wire_s8k, bp.qp_view, bp.ep_view, x, sc.seed_pack, sc.max_lb, N, bp.V, sc.thresh);
    k_bp_filter<<<dim3(static_cast<unsigned>((bp.V + 255) / 256), N), 256, 0, s>>>(sc.ub, sc.thresh, bp.V, sc.surv_idx, sc.surv_cnt);
    k_bp_stage2_exact<<<dim3(kStage2Blocks, N), 128, 0, s>>>(
        bp.wire_s8k, bp.qp_view, bp.ep_view, x, sc.surv_idx, sc.surv_cnt, sc.seed_pack,
        bp.V, sc.part_v, sc.part_i, sc.part_ctr, d_argmax);
#endif
}

}  // namespace strata::q4lite::gpu
