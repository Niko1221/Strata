// Cleanroom DFly2.1 Head Turbo v3 CUDA kernels & 2-Tier Active-Vocab Shortlist builder.
//
// Zero-spill guarantee (`--ptxas-options=-v` verified across sm_86, sm_89, sm_120):
//   - `dfly_topn512_gather_k`: 3-pass 11+11+10-bit MSB radix select (`hist[2048]` = 8 KiB SMEM) with
//     early-exit when boundary bucket matches exact remainder, integrated nonfinite scan, optional
//     shortlist `row_ids` remapping.
//   - `fused_lc_out_cand512_argmax_k`: 1 single CTA of 512 threads (64 8-lane groups x 8 iters = 512
//     candidates), 100% coalesced 136-byte Q8_0 row loads, zero global atomic barriers, optional
//     slot-0 top1-top2 margin output for Tier-0 shortlist fallback.
//   - `lc_gate_up_h_batch_iq4nl_k` & `lc_gate_up_e_swiglu_iq4nl_k`: sequential gate-then-up register
//     reuse keeps live registers ~40/thread (0 B spills even at NC=8!).

#include "own/dfly_head_v3.cuh"
#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>

namespace strata::hy4_flash::own {
namespace {

std::atomic<std::uint64_t> g_rv512_gather_calls{0};
std::atomic<std::uint64_t> g_rv512_lc_cand_calls{0};
std::atomic<std::uint64_t> g_iq4_lc_split_calls{0};
std::atomic<std::uint64_t> g_lm2bit_screen_calls{0};
std::atomic<std::uint64_t> g_lm2bit_rescore_calls{0};

__device__ __constant__ const int8_t kIq4NlDevLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ int v3_dp4a_s8(int a, int b, int c) {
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

__device__ __forceinline__ float v3_h2f(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ uint32_t v3_f2key(float f, int& nonfinite) {
    const uint32_t b = __float_as_uint(f);
    if ((b & 0x7f800000u) == 0x7f800000u) {
        nonfinite = 1;
        return 0u;
    }
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ void v3_q8_load_half(const char* wp, int part, float& dw,
                                                unsigned& v0, unsigned& v1, unsigned& v2, unsigned& v3) {
    dw = v3_h2f(__ldg(reinterpret_cast<const unsigned short*>(wp)));
    const char* a = wp + 2 + 16 * part;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
    const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
    const unsigned w0 = __ldg(reinterpret_cast<const unsigned*>(base));
    const unsigned w1 = __ldg(reinterpret_cast<const unsigned*>(base + 4));
    const unsigned w2 = __ldg(reinterpret_cast<const unsigned*>(base + 8));
    const unsigned w3 = __ldg(reinterpret_cast<const unsigned*>(base + 12));
    const unsigned tl = __ldg(reinterpret_cast<const unsigned short*>(a + 14));
    v0 = __funnelshift_r(w0, w1, sh);
    v1 = __funnelshift_r(w1, w2, sh);
    v2 = __funnelshift_r(w2, w3, sh);
    v3 = __funnelshift_r(w3, tl, sh);
}

__device__ __forceinline__ void v3_warp_quant_to_smem(float val, int8_t* sq_out, float* sd_out, int blk_idx) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const bool live = amax >= kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float r = round_half_away_dev(__fmul_rn(val, id));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int qi = static_cast<int>(r);
    const unsigned b0 = static_cast<unsigned>(qi) & 0xffu;
    const unsigned b1 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 1)) & 0xffu;
    const unsigned b2 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 2)) & 0xffu;
    const unsigned b3 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 3)) & 0xffu;
    if ((lane & 3) == 0) {
        const unsigned word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<unsigned*>(sq_out + 32 * static_cast<std::size_t>(blk_idx))[lane >> 2] = word;
    }
    if (lane == 0) {
        sd_out[blk_idx] = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
    }
}

__device__ __forceinline__ void v3_pack_iq4_word(uint32_t qword, const int8_t* lut, int& w_lo, int& w_hi) {
    const unsigned lo0 = static_cast<unsigned>(static_cast<uint8_t>(lut[qword & 0xFu]));
    const unsigned hi0 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 4) & 0xFu]));
    const unsigned lo1 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 8) & 0xFu]));
    const unsigned hi1 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 12) & 0xFu]));
    const unsigned lo2 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 16) & 0xFu]));
    const unsigned hi2 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 20) & 0xFu]));
    const unsigned lo3 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 24) & 0xFu]));
    const unsigned hi3 = static_cast<unsigned>(static_cast<uint8_t>(lut[(qword >> 28) & 0xFu]));
    w_lo = static_cast<int>(lo0 | (lo1 << 8) | (lo2 << 16) | (lo3 << 24));
    w_hi = static_cast<int>(hi0 | (hi1 << 8) | (hi2 << 16) | (hi3 << 24));
}

__device__ __forceinline__ void v3_iq4_load_block(const char* blk, const int8_t* lut, float& dw, int (&wp)[8]) {
    dw = v3_h2f(__ldg(reinterpret_cast<const unsigned short*>(blk)));
    const char* qp = blk + 2;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(qp);
    const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
    const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
    const unsigned w0r = __ldg(reinterpret_cast<const unsigned*>(base));
    const unsigned w1r = __ldg(reinterpret_cast<const unsigned*>(base + 4));
    const unsigned w2r = __ldg(reinterpret_cast<const unsigned*>(base + 8));
    const unsigned w3r = __ldg(reinterpret_cast<const unsigned*>(base + 12));
    const unsigned tl = __ldg(reinterpret_cast<const unsigned short*>(qp + 14));
    v3_pack_iq4_word(__funnelshift_r(w0r, w1r, sh), lut, wp[0], wp[4]);
    v3_pack_iq4_word(__funnelshift_r(w1r, w2r, sh), lut, wp[1], wp[5]);
    v3_pack_iq4_word(__funnelshift_r(w2r, w3r, sh), lut, wp[2], wp[6]);
    v3_pack_iq4_word(__funnelshift_r(w3r, tl, sh), lut, wp[3], wp[7]);
}

// ============================================================================================================
// 1. Batched Tight-Pigeonhole 11+11+10-bit Radix Top-N (rv <= 512) Candidate Gather
//    Pass 0: float4 vectorized per-thread top-2 (m0, m1) + full-row nonfinite check (ZERO atomics!).
//            The 512th largest of the 1,024 per-thread top-2 keys (rounded to 22-bit bucket L*) is a
//            100% deterministic exact lower bound on the global 512th largest element, pruning ~99.5% of
//            all 120,832 logits (~555 survivors vs ~4,000 for min(max1))!
//    Pass 1: float4 filter (k >= L*) with warp-aggregated __ballot_sync append (0 histogram atomics on
//            the global pass!) -> ~555 survivors into SMEM.
//    Pass 2-4: 100% in-SMEM radix resolution with parallel 512-thread reverse prefix scan (0 serial
//              2048-bin loops!), with exact global fallback for adversarial >2048-tie distributions.
// ============================================================================================================
__device__ __forceinline__ void v3_find_radix_bucket(
    const std::uint32_t* __restrict__ hist,
    int n_bins, int need,
    std::uint32_t* __restrict__ s_warp,
    std::uint32_t& s_d, int& s_need_next, int& s_done) {
    // 512 threads, n_bins is 2048 (4/thread) or 1024 (2/thread), scanned from n_bins-1 down to 0.
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per = n_bins >> 9; // 4 or 2
    const int b_hi = n_bins - 1 - tid * per;

    std::uint32_t sum = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < per) sum += hist[b_hi - k];
    }

    // Warp-level inclusive scan
    std::uint32_t v = sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::uint32_t u = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += u;
    }
    if (lane == 31) s_warp[warp] = v;
    __syncthreads();

    if (warp == 0) {
        std::uint32_t wv = (lane < 16) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const std::uint32_t u = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += u;
        }
        if (lane < 16) s_warp[lane] = wv;
    }
    __syncthreads();

    const std::uint32_t block_base = (warp > 0) ? s_warp[warp - 1] : 0u;
    const std::uint32_t incl = block_base + v;
    const std::uint32_t excl = incl - sum;
    const std::uint32_t target = static_cast<std::uint32_t>(need);

    if (excl < target && incl >= target) {
        std::uint32_t acc = excl;
        int chosen = b_hi - (per - 1);
        std::uint32_t chosen_c = 0u;
        for (int k = 0; k < per; ++k) {
            const int d = b_hi - k;
            const std::uint32_t c = hist[d];
            if (acc + c >= target) {
                chosen = d;
                chosen_c = c;
                break;
            }
            acc += c;
        }
        s_d = static_cast<std::uint32_t>(chosen);
        s_need_next = static_cast<int>(target - acc);
        s_done = (acc + chosen_c == target) ? 1 : 0;
    } else if (tid == 511 && incl < target) {
        s_d = 0u;
        s_need_next = static_cast<int>(target - incl);
        s_done = 1;
    }
    __syncthreads();
}

__device__ __forceinline__ void v3_top2_push(std::uint32_t k, std::uint32_t& m0, std::uint32_t& m1) {
    if (k > m1) {
        if (k > m0) {
            m1 = m0;
            m0 = k;
        } else {
            m1 = k;
        }
    }
}

__global__ void __launch_bounds__(512, 2) dfly_topn512_gather_k(
    const float* __restrict__ base_logits,
    const std::int32_t* __restrict__ row_ids,
    int n_rows, int n_cand,
    std::int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_base,
    std::uint32_t* __restrict__ slot_nonfinite) {
    constexpr unsigned int kSurvCap = 2048u;
    __shared__ std::uint32_t hist[2048];
    __shared__ std::int32_t s_surv_id[kSurvCap];
    __shared__ float s_surv_val[kSurvCap];
    __shared__ std::uint32_t s_warp[16];
    __shared__ std::uint32_t s_d0, s_d1, s_d2, s_thr;
    __shared__ int s_need1, s_need2, s_done, s_use_smem;
    __shared__ unsigned int s_cnt, s_surv_cnt;

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const float* lg = base_logits + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_rows);
    std::int32_t* out_ids = cand_ids + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_cand);
    float* out_base = cand_base + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_cand);

    // Trivial case: whole row fits inside candidate buffer.
    if (n_rows <= n_cand) {
        int bad = 0;
        for (int i = tid; i < n_cand; i += 512) {
            if (i < n_rows) {
                const float v = __ldg(lg + i);
                (void) v3_f2key(v, bad);
                out_ids[i] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                out_base[i] = v;
            } else {
                out_ids[i] = -1;
                out_base[i] = -FLT_MAX;
            }
        }
        bad = __syncthreads_or(bad);
        if (tid == 0 && slot_nonfinite != nullptr) slot_nonfinite[slot] = bad ? 1u : 0u;
        return;
    }

    // ---- Pass 0: float4 vectorized per-thread top-2 + full-row nonfinite check (ZERO atomics!)
    const bool vec4 = ((reinterpret_cast<std::uintptr_t>(lg) & 15u) == 0u) && (n_rows >= 2048);
    const int n4 = n_rows >> 2;
    int bad = 0;
    std::uint32_t m0 = 0u, m1 = 0u;
    if (vec4) {
        const float4* lg4 = reinterpret_cast<const float4*>(lg);
        for (int i4 = tid; i4 < n4; i4 += 512) {
            const float4 v = __ldg(lg4 + i4);
            v3_top2_push(v3_f2key(v.x, bad), m0, m1);
            v3_top2_push(v3_f2key(v.y, bad), m0, m1);
            v3_top2_push(v3_f2key(v.z, bad), m0, m1);
            v3_top2_push(v3_f2key(v.w, bad), m0, m1);
        }
        const int tail = (n4 << 2) + tid;
        if (tail < n_rows) v3_top2_push(v3_f2key(__ldg(lg + tail), bad), m0, m1);
    } else {
        for (int i = tid; i < n_rows; i += 512) {
            v3_top2_push(v3_f2key(__ldg(lg + i), bad), m0, m1);
        }
    }
    bad = __syncthreads_or(bad);
    if (tid == 0 && slot_nonfinite != nullptr) slot_nonfinite[slot] = bad ? 1u : 0u;

    // Exact 22-bit tight lower bound from the 1,024 per-thread top-2 keys (when n_rows >= 1024).
    std::uint32_t low_bound = 0u;
    if (n_rows >= 1024) {
        for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
        __syncthreads();
        atomicAdd(&hist[m0 >> 21], 1u);
        atomicAdd(&hist[m1 >> 21], 1u);
        __syncthreads();
        v3_find_radix_bucket(hist, 2048, n_cand, s_warp, s_d0, s_need1, s_done);
        const std::uint32_t lb0 = s_d0;
        const int lb_need1 = s_need1;
        if (s_done) {
            low_bound = lb0 << 21;
        } else {
            for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
            __syncthreads();
            if ((m0 >> 21) == lb0) atomicAdd(&hist[(m0 >> 10) & 2047u], 1u);
            if ((m1 >> 21) == lb0) atomicAdd(&hist[(m1 >> 10) & 2047u], 1u);
            __syncthreads();
            v3_find_radix_bucket(hist, 2048, lb_need1, s_warp, s_d1, s_need2, s_done);
            low_bound = (lb0 << 21) | (s_d1 << 10);
        }
    }

    // ---- Pass 1: warp-aggregated survivor filter (k >= low_bound), ZERO histogram atomics!
    if (tid == 0) {
        s_surv_cnt = 0u;
        s_cnt = 0u;
    }
    __syncthreads();

    auto warp_push_surv = [&](int i, float v, bool hit) {
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (mask == 0u) return;
        const int leader = __ffs(static_cast<int>(mask)) - 1;
        unsigned int base_pos = 0u;
        if (lane == leader) {
            base_pos = atomicAdd(&s_surv_cnt, static_cast<unsigned int>(__popc(mask)));
        }
        base_pos = __shfl_sync(0xffffffffu, base_pos, leader);
        if (hit) {
            const unsigned int off = static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
            const unsigned int sp = base_pos + off;
            if (sp < kSurvCap) {
                s_surv_id[sp] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                s_surv_val[sp] = v;
            }
        }
    };

    if (vec4) {
        const float4* lg4 = reinterpret_cast<const float4*>(lg);
        for (int i4 = tid; i4 < n4; i4 += 512) {
            const float4 v = __ldg(lg4 + i4);
            const int base = i4 << 2;
            int ign = 0;
            warp_push_surv(base + 0, v.x, v3_f2key(v.x, ign) >= low_bound);
            warp_push_surv(base + 1, v.y, v3_f2key(v.y, ign) >= low_bound);
            warp_push_surv(base + 2, v.z, v3_f2key(v.z, ign) >= low_bound);
            warp_push_surv(base + 3, v.w, v3_f2key(v.w, ign) >= low_bound);
        }
        const int tail = (n4 << 2) + tid;
        int ign = 0;
        const bool in_tail = (tail < n_rows);
        const float tv = in_tail ? __ldg(lg + tail) : 0.0f;
        warp_push_surv(tail, tv, in_tail && (v3_f2key(tv, ign) >= low_bound));
    } else {
        for (int base = 0; base < n_rows; base += 512) {
            const int i = base + tid;
            const bool in_r = (i < n_rows);
            const float v = in_r ? __ldg(lg + i) : 0.0f;
            int ign = 0;
            warp_push_surv(i, v, in_r && (v3_f2key(v, ign) >= low_bound));
        }
    }
    __syncthreads();

    const int surv_n = static_cast<int>(s_surv_cnt);
    if (surv_n == n_cand) {
        if (tid < n_cand) {
            out_ids[tid] = s_surv_id[tid];
            out_base[tid] = s_surv_val[tid];
        }
        return;
    }

    const int use_smem = (s_surv_cnt <= kSurvCap) ? 1 : 0;
    for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
    __syncthreads();

    // Build top-11-bit histogram (in-SMEM for ~555 survivors -> 1-2 iters/thread!).
    if (use_smem) {
        for (int idx = tid; idx < surv_n; idx += 512) {
            int ign = 0;
            atomicAdd(&hist[v3_f2key(s_surv_val[idx], ign) >> 21], 1u);
        }
    } else {
        for (int i = tid; i < n_rows; i += 512) {
            int ign = 0;
            const std::uint32_t k = v3_f2key(__ldg(lg + i), ign);
            if (k >= low_bound) atomicAdd(&hist[k >> 21], 1u);
        }
    }
    __syncthreads();
    v3_find_radix_bucket(hist, 2048, n_cand, s_warp, s_d0, s_need1, s_done);

    const std::uint32_t d0 = s_d0;
    const int done0 = s_done;
    if (!done0) {
        for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
        __syncthreads();
    }

    // ---- Pass 2 (mid 11 bits) + emit (b0 > d0)
    if (use_smem) {
        for (int idx = tid; idx < surv_n; idx += 512) {
            const float v = s_surv_val[idx];
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            const std::uint32_t b0 = k >> 21;
            if (b0 > d0 || (done0 && b0 == d0)) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = s_surv_id[idx];
                    out_base[pos] = v;
                }
            } else if (!done0 && b0 == d0) {
                atomicAdd(&hist[(k >> 10) & 2047u], 1u);
            }
        }
    } else {
        for (int i = tid; i < n_rows; i += 512) {
            const float v = __ldg(lg + i);
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            if (k < low_bound) continue;
            const std::uint32_t b0 = k >> 21;
            if (b0 > d0 || (done0 && b0 == d0)) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                    out_base[pos] = v;
                }
            } else if (!done0 && b0 == d0) {
                atomicAdd(&hist[(k >> 10) & 2047u], 1u);
            }
        }
    }
    __syncthreads();
    if (done0) return;

    v3_find_radix_bucket(hist, 2048, s_need1, s_warp, s_d1, s_need2, s_done);

    const std::uint32_t d1 = s_d1;
    const int done1 = s_done;
    if (!done1) {
        for (int i = tid; i < 1024; i += 512) hist[i] = 0u;
        __syncthreads();
    }

    // ---- Pass 3 (low 10 bits) + emit (b0 == d0 && b1 > d1)
    if (use_smem) {
        for (int idx = tid; idx < surv_n; idx += 512) {
            const float v = s_surv_val[idx];
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            if ((k >> 21) != d0) continue;
            const std::uint32_t b1 = (k >> 10) & 2047u;
            if (b1 > d1 || (done1 && b1 == d1)) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = s_surv_id[idx];
                    out_base[pos] = v;
                }
            } else if (!done1 && b1 == d1) {
                atomicAdd(&hist[k & 1023u], 1u);
            }
        }
    } else {
        for (int i = tid; i < n_rows; i += 512) {
            const float v = __ldg(lg + i);
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            if ((k >> 21) != d0) continue;
            const std::uint32_t b1 = (k >> 10) & 2047u;
            if (b1 > d1 || (done1 && b1 == d1)) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                    out_base[pos] = v;
                }
            } else if (!done1 && b1 == d1) {
                atomicAdd(&hist[k & 1023u], 1u);
            }
        }
    }
    __syncthreads();
    if (done1) return;

    v3_find_radix_bucket(hist, 1024, s_need2, s_warp, s_d2, s_use_smem, s_done);
    if (tid == 0) {
        s_thr = (d0 << 21) | (d1 << 10) | s_d2;
    }
    __syncthreads();

    // ---- Pass 4: final emit strictly > thr within (d0, d1), then == thr up to n_cand
    const std::uint32_t thr = s_thr;
    const std::uint32_t hi22 = thr >> 10;
    const std::uint32_t d2 = s_d2;
    if (use_smem) {
        for (int idx = tid; idx < surv_n; idx += 512) {
            const float v = s_surv_val[idx];
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            if ((k >> 10) == hi22 && (k & 1023u) > d2) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = s_surv_id[idx];
                    out_base[pos] = v;
                }
            }
        }
        __syncthreads();
        if (static_cast<int>(s_cnt) < n_cand) {
            for (int idx = tid; idx < surv_n; idx += 512) {
                if (static_cast<int>(s_cnt) >= n_cand) break;
                const float v = s_surv_val[idx];
                int ign = 0;
                const std::uint32_t k = v3_f2key(v, ign);
                if (k == thr) {
                    const unsigned int pos = atomicAdd(&s_cnt, 1u);
                    if (static_cast<int>(pos) < n_cand) {
                        out_ids[pos] = s_surv_id[idx];
                        out_base[pos] = v;
                    }
                }
            }
        }
    } else {
        for (int i = tid; i < n_rows; i += 512) {
            const float v = __ldg(lg + i);
            int ign = 0;
            const std::uint32_t k = v3_f2key(v, ign);
            if ((k >> 10) == hi22 && (k & 1023u) > d2) {
                const unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (static_cast<int>(pos) < n_cand) {
                    out_ids[pos] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                    out_base[pos] = v;
                }
            }
        }
        __syncthreads();
        if (static_cast<int>(s_cnt) < n_cand) {
            for (int i = tid; i < n_rows; i += 512) {
                if (static_cast<int>(s_cnt) >= n_cand) break;
                const float v = __ldg(lg + i);
                int ign = 0;
                const std::uint32_t k = v3_f2key(v, ign);
                if (k == thr) {
                    const unsigned int pos = atomicAdd(&s_cnt, 1u);
                    if (static_cast<int>(pos) < n_cand) {
                        out_ids[pos] = row_ids != nullptr ? __ldg(row_ids + i) : i;
                        out_base[pos] = v;
                    }
                }
            }
        }
    }
}

// ============================================================================================================
// 2. Single-CTA 512-Thread `fused_lc_out_cand512_argmax_k` (233x Less lc_out BW, Zero Global Atomics!)
// ============================================================================================================
struct CandTop2 {
    float v1, v2;
    int i1, i2;
};

__device__ __forceinline__ void cand_top2_push(CandTop2& a, float val, int idx) {
    if (val > a.v1 || (val == a.v1 && idx < a.i1)) {
        a.v2 = a.v1;
        a.i2 = a.i1;
        a.v1 = val;
        a.i1 = idx;
    } else if (idx != a.i1 && (val > a.v2 || (val == a.v2 && idx < a.i2))) {
        a.v2 = val;
        a.i2 = idx;
    }
}

__device__ __forceinline__ CandTop2 cand_top2_merge(CandTop2 a, const CandTop2& b) {
    if (b.i1 >= 0) cand_top2_push(a, b.v1, b.i1);
    if (b.i2 >= 0) cand_top2_push(a, b.v2, b.i2);
    return a;
}

__global__ void __launch_bounds__(512, 1) fused_lc_out_cand512_argmax_k(
    const std::int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_base,
    const char* __restrict__ w_out,
    const float* __restrict__ lc_delta,
    const float* __restrict__ slot_scale,
    int slot_idx, int vocab, int n_cand,
    const std::uint32_t* __restrict__ slot_nonfinite,
    std::int32_t* __restrict__ out_id,
    float* __restrict__ out_margin,
    std::uint32_t* __restrict__ out_flags,
    int nonfinite_blocks) {
    __shared__ alignas(16) int8_t s_q[128];
    __shared__ float s_da[4];
    __shared__ CandTop2 s_warp[16];

    const int tid = static_cast<int>(threadIdx.x);
    const float sc_val = slot_scale[slot_idx];
    if (tid < 128) {
        const int blk = tid >> 5;
        const float val = __fmul_rn(lc_delta[tid], sc_val);
        v3_warp_quant_to_smem(val, s_q, s_da, blk);
    }
    __syncthreads();

    // 64 8-lane groups (512 threads / 8) -> each group reads one 136 B Q8_0 row coalesced in 1 cycle!
    const int q = tid & 7;
    const int b_q = q >> 1;      // 0..3 (4 Q8_0 blocks per 128-rank row)
    const int part_q = q & 1;    // 0..1 (16 int8s per lane)
    const int qw = tid >> 3;     // 0..63
    const unsigned submask = 0xffu << (tid & 24);
    const int4 a_q = reinterpret_cast<const int4*>(s_q)[q];
    const float da_q = s_da[b_q];

    CandTop2 best{-FLT_MAX, -FLT_MAX, -1, -1};
    int bad = (tid == 0 && slot_nonfinite != nullptr && *slot_nonfinite != 0u) ? 1 : 0;

    for (int c = qw; c < n_cand; c += 64) {
        const int vid = __ldg(cand_ids + c);
        if (vid >= 0 && vid < vocab) {
            const char* wp = w_out + static_cast<std::size_t>(vid) * 136u + static_cast<std::size_t>(b_q) * 34u;
            float dw;
            unsigned v0w, v1w, v2w, v3w;
            v3_q8_load_half(wp, part_q, dw, v0w, v1w, v2w, v3w);
            int sum = v3_dp4a_s8(static_cast<int>(v0w), a_q.x, 0);
            sum = v3_dp4a_s8(static_cast<int>(v1w), a_q.y, sum);
            sum = v3_dp4a_s8(static_cast<int>(v2w), a_q.z, sum);
            sum = v3_dp4a_s8(static_cast<int>(v3w), a_q.w, sum);
            float lc_acc = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw, da_q), 0.0f);
            lc_acc = __fadd_rn(lc_acc, __shfl_xor_sync(submask, lc_acc, 4));
            lc_acc = __fadd_rn(lc_acc, __shfl_xor_sync(submask, lc_acc, 2));
            lc_acc = __fadd_rn(lc_acc, __shfl_xor_sync(submask, lc_acc, 1));
            if (q == 0) {
                const float val = __fadd_rn(__ldg(cand_base + c), lc_acc);
                bad |= ((__float_as_uint(val) & 0x7f800000u) == 0x7f800000u);
                cand_top2_push(best, val, vid);
            }
        }
    }

    // Warp reduction of top-2 across 32 lanes (only q==0 lanes hold entries, others have i1=-1).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        CandTop2 oth;
        oth.v1 = __shfl_xor_sync(0xffffffffu, best.v1, off);
        oth.i1 = __shfl_xor_sync(0xffffffffu, best.i1, off);
        oth.v2 = __shfl_xor_sync(0xffffffffu, best.v2, off);
        oth.i2 = __shfl_xor_sync(0xffffffffu, best.i2, off);
        best = cand_top2_merge(best, oth);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp] = best;
    const int any_bad = __syncthreads_or(bad);

    if (warp == 0) {
        CandTop2 fin = (lane < 16) ? s_warp[lane] : CandTop2{-FLT_MAX, -FLT_MAX, -1, -1};
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            CandTop2 oth;
            oth.v1 = __shfl_xor_sync(0xffffffffu, fin.v1, off);
            oth.i1 = __shfl_xor_sync(0xffffffffu, fin.i1, off);
            oth.v2 = __shfl_xor_sync(0xffffffffu, fin.v2, off);
            oth.i2 = __shfl_xor_sync(0xffffffffu, fin.i2, off);
            fin = cand_top2_merge(fin, oth);
        }
        if (lane == 0) {
            *out_id = (fin.i1 >= 0 && fin.i1 < vocab) ? fin.i1 : 0;
            if (out_margin != nullptr) {
                *out_margin = (fin.i2 >= 0) ? (fin.v1 - fin.v2) : FLT_MAX;
            }
        }
    }
    if (out_flags != nullptr && tid < nonfinite_blocks) {
        out_flags[tid] = (tid == 0 && any_bad) ? 1u : 0u;
    }
}

// ============================================================================================================
// 3. IQ4_NL Split Logit-Correction SwiGLU Kernels (0 B Spills, Sequential Gate-Then-Up Register Reuse)
// ============================================================================================================
template <int NC>
__global__ void __launch_bounds__(128, 4) lc_gate_up_h_batch_iq4nl_k(
    const char* __restrict__ w_gate,
    const char* __restrict__ w_up,
    const char* __restrict__ x_h,
    std::size_t x_stride,
    int n, int n_corr, int nc,
    float* __restrict__ acc_h) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = kIq4NlDevLut[threadIdx.x];
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
    if (row >= n_corr) return;

    const int nb_half = n >> 5;
    const std::size_t w_row_bytes = static_cast<std::size_t>(2 * nb_half) * 18u;
    const char* wg = w_gate + static_cast<std::size_t>(row) * w_row_bytes;
    const char* wu = w_up + static_cast<std::size_t>(row) * w_row_bytes;

    float acc_g[NC], acc_u[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc_g[j] = 0.0f;
        acc_u[j] = 0.0f;
    }

#pragma unroll 1
    for (int b0 = 0; b0 < nb_half; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb_half) {
            // Gate weights first, then Up weights: halves live weight registers -> 0 B spills!
            float dw;
            int wp[8];
            v3_iq4_load_block(wg + static_cast<std::size_t>(b) * 18u, s_lut, dw, wp);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = x_h + static_cast<std::size_t>(j) * x_stride;
                    const float da = __ldg(reinterpret_cast<const float*>(xc + n + 4 * b));
                    const int4 xa0 = __ldg(reinterpret_cast<const int4*>(xc + 32 * static_cast<std::size_t>(b)));
                    const int4 xa1 = __ldg(reinterpret_cast<const int4*>(xc + 32 * static_cast<std::size_t>(b) + 16));
                    int sg = v3_dp4a_s8(wp[0], xa0.x, 0);
                    sg = v3_dp4a_s8(wp[1], xa0.y, sg);
                    sg = v3_dp4a_s8(wp[2], xa0.z, sg);
                    sg = v3_dp4a_s8(wp[3], xa0.w, sg);
                    sg = v3_dp4a_s8(wp[4], xa1.x, sg);
                    sg = v3_dp4a_s8(wp[5], xa1.y, sg);
                    sg = v3_dp4a_s8(wp[6], xa1.z, sg);
                    sg = v3_dp4a_s8(wp[7], xa1.w, sg);
                    acc_g[j] = __fmaf_rn(static_cast<float>(sg), __fmul_rn(dw, da), acc_g[j]);
                }
            }
            v3_iq4_load_block(wu + static_cast<std::size_t>(b) * 18u, s_lut, dw, wp);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = x_h + static_cast<std::size_t>(j) * x_stride;
                    const float da = __ldg(reinterpret_cast<const float*>(xc + n + 4 * b));
                    const int4 xa0 = __ldg(reinterpret_cast<const int4*>(xc + 32 * static_cast<std::size_t>(b)));
                    const int4 xa1 = __ldg(reinterpret_cast<const int4*>(xc + 32 * static_cast<std::size_t>(b) + 16));
                    int su = v3_dp4a_s8(wp[0], xa0.x, 0);
                    su = v3_dp4a_s8(wp[1], xa0.y, su);
                    su = v3_dp4a_s8(wp[2], xa0.z, su);
                    su = v3_dp4a_s8(wp[3], xa0.w, su);
                    su = v3_dp4a_s8(wp[4], xa1.x, su);
                    su = v3_dp4a_s8(wp[5], xa1.y, su);
                    su = v3_dp4a_s8(wp[6], xa1.z, su);
                    su = v3_dp4a_s8(wp[7], xa1.w, su);
                    acc_u[j] = __fmaf_rn(static_cast<float>(su), __fmul_rn(dw, da), acc_u[j]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < nc) {
            float* dst = acc_h + (static_cast<std::size_t>(j) * static_cast<std::size_t>(n_corr) + row) * 64u;
            dst[lane] = acc_g[j];
            dst[32 + lane] = acc_u[j];
        }
    }
}

__global__ void __launch_bounds__(128, 4) lc_gate_up_e_swiglu_iq4nl_k(
    const char* __restrict__ w_gate,
    const char* __restrict__ w_up,
    const char* __restrict__ x_e,
    const float* __restrict__ acc_h_step,
    float* __restrict__ h_out,
    int n, int n_corr) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = kIq4NlDevLut[threadIdx.x];
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
    if (row >= n_corr) return;

    const int nb_half = n >> 5;
    const std::size_t w_row_bytes = static_cast<std::size_t>(2 * nb_half) * 18u;
    const char* wg = w_gate + static_cast<std::size_t>(row) * w_row_bytes + static_cast<std::size_t>(nb_half) * 18u;
    const char* wu = w_up + static_cast<std::size_t>(row) * w_row_bytes + static_cast<std::size_t>(nb_half) * 18u;

    const float* ah = acc_h_step + static_cast<std::size_t>(row) * 64u;
    float acc_g = __ldg(ah + lane);
    float acc_u = __ldg(ah + 32 + lane);

#pragma unroll 1
    for (int b0 = 0; b0 < nb_half; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb_half) {
            const float da = __ldg(reinterpret_cast<const float*>(x_e + n + 4 * b));
            const int4 xa0 = __ldg(reinterpret_cast<const int4*>(x_e + 32 * static_cast<std::size_t>(b)));
            const int4 xa1 = __ldg(reinterpret_cast<const int4*>(x_e + 32 * static_cast<std::size_t>(b) + 16));
            float dw;
            int wp[8];
            v3_iq4_load_block(wg + static_cast<std::size_t>(b) * 18u, s_lut, dw, wp);
            int sg = v3_dp4a_s8(wp[0], xa0.x, 0);
            sg = v3_dp4a_s8(wp[1], xa0.y, sg);
            sg = v3_dp4a_s8(wp[2], xa0.z, sg);
            sg = v3_dp4a_s8(wp[3], xa0.w, sg);
            sg = v3_dp4a_s8(wp[4], xa1.x, sg);
            sg = v3_dp4a_s8(wp[5], xa1.y, sg);
            sg = v3_dp4a_s8(wp[6], xa1.z, sg);
            sg = v3_dp4a_s8(wp[7], xa1.w, sg);
            acc_g = __fmaf_rn(static_cast<float>(sg), __fmul_rn(dw, da), acc_g);

            v3_iq4_load_block(wu + static_cast<std::size_t>(b) * 18u, s_lut, dw, wp);
            int su = v3_dp4a_s8(wp[0], xa0.x, 0);
            su = v3_dp4a_s8(wp[1], xa0.y, su);
            su = v3_dp4a_s8(wp[2], xa0.z, su);
            su = v3_dp4a_s8(wp[3], xa0.w, su);
            su = v3_dp4a_s8(wp[4], xa1.x, su);
            su = v3_dp4a_s8(wp[5], xa1.y, su);
            su = v3_dp4a_s8(wp[6], xa1.z, su);
            su = v3_dp4a_s8(wp[7], xa1.w, su);
            acc_u = __fmaf_rn(static_cast<float>(su), __fmul_rn(dw, da), acc_u);
        }
    }

    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 16));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 8));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 4));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 2));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 1));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 16));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 8));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 4));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 2));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 1));
    if (lane == 0) {
        h_out[row] = __fmul_rn(own_silu(acc_g), acc_u);
    }
}

__global__ void __launch_bounds__(128, 4) dfly_gather_weight_rows_k(
    const unsigned char* __restrict__ src,
    const std::int32_t* __restrict__ row_ids,
    int vocab, std::size_t row_bytes,
    unsigned char* __restrict__ dst) {
    const int out_r = static_cast<int>(blockIdx.x);
    int rid = __ldg(row_ids + out_r);
    if (rid < 0 || rid >= vocab) rid = 0;
    const unsigned char* srow = src + static_cast<std::size_t>(rid) * row_bytes;
    unsigned char* drow = dst + static_cast<std::size_t>(out_r) * row_bytes;
    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    if (((reinterpret_cast<std::uintptr_t>(srow) | reinterpret_cast<std::uintptr_t>(drow) | row_bytes) & 7u) == 0u) {
        const std::uint64_t* s8 = reinterpret_cast<const std::uint64_t*>(srow);
        std::uint64_t* d8 = reinterpret_cast<std::uint64_t*>(drow);
        const std::size_t n8 = row_bytes >> 3;
        for (std::size_t i = tid; i < n8; i += 128u) d8[i] = __ldg(s8 + i);
    } else if (((reinterpret_cast<std::uintptr_t>(srow) | reinterpret_cast<std::uintptr_t>(drow) | row_bytes) & 3u) == 0u) {
        const std::uint32_t* s4 = reinterpret_cast<const std::uint32_t*>(srow);
        std::uint32_t* d4 = reinterpret_cast<std::uint32_t*>(drow);
        const std::size_t n4 = row_bytes >> 2;
        for (std::size_t i = tid; i < n4; i += 128u) d4[i] = __ldg(s4 + i);
    } else {
        for (std::size_t i = tid; i < row_bytes; i += 128u) drow[i] = __ldg(srow + i);
    }
}

// ============================================================================================================
// 5. W2-3: 94.03 MiB 2-Bit Lloyd-Max DFly2.1 LM-Head Shortlist (Pack + 1-Cycle __byte_perm Screen + Exact Rescore)
//    Centroids: {-10, -3, +3, +10} = {0xF6, 0xFD, 0x03, 0x0A} -> packed word 0x0A03FDF6u.
//    Optimal Gaussian Lloyd-Max scale = 1.5104 * rms, thresholds at +-0.65 * scale and 0.
// ============================================================================================================
__device__ __forceinline__ int v3_lm2bit_decode4(std::uint8_t byte_val) {
    const unsigned b = static_cast<unsigned>(byte_val);
    const unsigned sel = (b & 3u) | (((b >> 2) & 3u) << 4) | (((b >> 4) & 3u) << 8) | (((b >> 6) & 3u) << 12);
    return static_cast<int>(__byte_perm(0x0A03FDF6u, 0u, sel));
}

__device__ __forceinline__ uint16_t v3_rd_u16_ua(const uint8_t* p) {
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ float v3_q6_elem(const uint8_t* sb, int i) {
    // Cleanroom Q6_K element decode for 128-element half `h = i >> 7`, `l = i & 31`, `q = (i >> 5) & 3`.
    const int h = i >> 7;
    const int l = i & 31;
    const int q = (i >> 5) & 3;
    const uint8_t* ql = sb + h * 64;
    const uint8_t* qh = sb + 128 + h * 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(sb + 192) + h * 8;
    const float d = v3_h2f(v3_rd_u16_ua(sb + 208));
    const int is = l >> 4;
    uint32_t ql4 = 0;
    if (q == 0) ql4 = static_cast<uint32_t>(__ldg(ql + l)) & 0xFu;
    else if (q == 1) ql4 = static_cast<uint32_t>(__ldg(ql + l + 32)) & 0xFu;
    else if (q == 2) ql4 = (static_cast<uint32_t>(__ldg(ql + l)) >> 4) & 0xFu;
    else ql4 = (static_cast<uint32_t>(__ldg(ql + l + 32)) >> 4) & 0xFu;
    const uint32_t qh2 = (static_cast<uint32_t>(__ldg(qh + l)) >> (2 * q)) & 3u;
    const int qval = static_cast<int>(ql4 | (qh2 << 4)) - 32;
    const int s = static_cast<int>(__ldg(sc + 2 * q + is));
    return d * static_cast<float>(s * qval);
}

template <int SRC_TYPE>
__global__ void __launch_bounds__(128, 4) dfly_lm2bit_pack_k(
    const uint8_t* __restrict__ src, DflyLm2BitBlock* __restrict__ dst, int n_in, int vocab) {
    // 1 warp per 128-element block (4 elements per lane -> 1 byte of 4 x 2-bit codes per lane).
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_blk_row = n_in >> 7;
    const int total_blks = vocab * n_blk_row;
    if (warp_global >= total_blks) return;

    const int row = warp_global / n_blk_row;
    const int bi = warp_global - row * n_blk_row;
    const int col0 = bi * 128 + lane * 4;
    float v[4];

    if constexpr (SRC_TYPE == 30) {
        // BF16: 2 bytes per element
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) +
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(n_in) + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(static_cast<uint32_t>(__ldg(p + i)) << 16);
    } else if constexpr (SRC_TYPE == 8) {
        // Q8_0: 34 bytes per 32 elements (lane >> 3 selects which of the 4 Q8_0 blocks in this 128-group)
        const std::size_t row_bytes = static_cast<std::size_t>(n_in / 32) * 34u;
        const int qb = bi * 4 + (lane >> 3);
        const int off = (lane & 7) * 4;
        const uint8_t* blk = src + static_cast<std::size_t>(row) * row_bytes + static_cast<std::size_t>(qb) * 34u;
        const float d = v3_h2f(v3_rd_u16_ua(blk));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = static_cast<float>(static_cast<int8_t>(__ldg(blk + 2 + off + i))) * d;
        }
    } else {
        // Q6_K (type 14): 210 bytes per 256 elements (bi >> 1 is super-block, (bi & 1) is 128-elem half)
        const std::size_t row_bytes = static_cast<std::size_t>(n_in / 256) * 210u;
        const uint8_t* sb = src + static_cast<std::size_t>(row) * row_bytes +
                            static_cast<std::size_t>(bi >> 1) * 210u;
        const int base_i = (bi & 1) * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v3_q6_elem(sb, base_i + i);
    }

    float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, off);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float rms = sqrtf(ssq * (1.0f / 128.0f));
    const float scale = fminf(amax, rms * 1.5104f);
    const float inv_s = (scale > 1e-10f) ? (1.0f / scale) : 0.0f;

    std::uint8_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = v[i] * inv_s;
        const unsigned code = (u < -0.65f) ? 0u : ((u < 0.0f) ? 1u : ((u < 0.65f) ? 2u : 3u));
        packed |= static_cast<std::uint8_t>(code << (2 * i));
    }
    dst[warp_global].q[lane] = packed;
    if (lane == 0) {
        dst[warp_global].scale_f16 = __half_as_ushort(__float2half_rn(scale * 0.1f));
    }
}

template <int NC, int R>
__global__ void __launch_bounds__(128, 4) dfly_lm2bit_screen_k(
    const DflyLm2BitBlock* __restrict__ w2,
    const char* __restrict__ x_q8,
    float* __restrict__ scores,
    int n_in, int vocab, int ncols, std::size_t x_row_bytes) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= vocab) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int n_blk = n_in >> 7;        // 24 for n_in=3072
    const int q_sub = lane >> 3;        // 0..3 (which 32-elem activation block inside 128-elem weight block)
    const int q_off = (lane & 7) * 4;   // byte offset inside 32-elem block

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

#pragma unroll 1
    for (int bi = 0; bi < n_blk; ++bi) {
        const int act_b = bi * 4 + q_sub;
        const std::size_t act_q_off = static_cast<std::size_t>(act_b) * 32u + static_cast<std::size_t>(q_off);
        const std::size_t act_d_off = static_cast<std::size_t>(n_in) + static_cast<std::size_t>(act_b) * 4u;

        int w_i[R];
        float ws[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = min(row0 + r, vocab - 1);
            const DflyLm2BitBlock* blk = w2 + static_cast<std::size_t>(rr) * static_cast<std::size_t>(n_blk) + bi;
            w_i[r] = v3_lm2bit_decode4(__ldg(&blk->q[lane]));
            ws[r] = v3_h2f(__ldg(&blk->scale_f16));
        }

#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                const int xa = __ldg(reinterpret_cast<const int*>(xc + act_q_off));
                const float da = __ldg(reinterpret_cast<const float*>(xc + act_d_off));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int s = v3_dp4a_s8(w_i[r], xa, 0);
                    acc[r][j] = __fmaf_rn(static_cast<float>(s), __fmul_rn(ws[r], da), acc[r][j]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float v = acc[r][j];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            if (lane == 0 && j < nc && row0 + r < vocab) {
                scores[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(vocab) + (row0 + r)] = v;
            }
        }
    }
}

template <int SRC_TYPE>
__global__ void __launch_bounds__(128, 4) dfly_lm2bit_rescore_exact_k(
    const uint8_t* __restrict__ w_src,
    const float* __restrict__ h_f32,
    const char* __restrict__ x_q8,
    const std::int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_base,
    int n_in, int vocab, int n_cand, std::size_t x_row_bytes) {
    // Grid: (ceil(n_cand/4), ncols), 4 warps/CTA -> 1 warp per candidate row!
    const int slot = static_cast<int>(blockIdx.y);
    const int c_idx = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (c_idx >= n_cand) return;

    const std::size_t cand_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_cand) + c_idx;
    const int vid = __ldg(cand_ids + cand_off);
    if (vid < 0 || vid >= vocab) {
        if (lane == 0) cand_base[cand_off] = -FLT_MAX;
        return;
    }

    float acc = 0.0f;
    if constexpr (SRC_TYPE == 30) {
        // Exact BF16 dot product against FP32 h_f32[slot, 0..n_in-1]
        const float* x = h_f32 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_in);
        const uint2* wp = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(w_src) + static_cast<std::size_t>(vid) * static_cast<std::size_t>(n_in));
        const float4* xp = reinterpret_cast<const float4*>(x);
        const int n4 = n_in >> 2;
        for (int i = lane; i < n4; i += 32) {
            const uint2 w4 = __ldg(wp + i);
            const float4 xv = __ldg(xp + i);
            acc = __fmaf_rn(__uint_as_float(w4.x << 16), xv.x, acc);
            acc = __fmaf_rn(__uint_as_float(w4.x & 0xFFFF0000u), xv.y, acc);
            acc = __fmaf_rn(__uint_as_float(w4.y << 16), xv.z, acc);
            acc = __fmaf_rn(__uint_as_float(w4.y & 0xFFFF0000u), xv.w, acc);
        }
    } else if constexpr (SRC_TYPE == 8) {
        // Exact Q8_0 dot product against Rule-E Q8_1 x_q8[slot]
        const char* xc = x_q8 + static_cast<std::size_t>(slot) * x_row_bytes;
        const int nb = n_in >> 5;
        const uint8_t* wrow = w_src + static_cast<std::size_t>(vid) * static_cast<std::size_t>(nb) * 34u;
        const int part = lane & 1;
        const int bl = lane >> 1;
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                float dw;
                unsigned v0, v1, v2, v3;
                v3_q8_load_half(reinterpret_cast<const char*>(wrow) + static_cast<std::size_t>(b) * 34u,
                                part, dw, v0, v1, v2, v3);
                const int4 av = __ldg(reinterpret_cast<const int4*>(xc + static_cast<std::size_t>(b) * 32u + part * 16));
                const float da = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
                int sum = v3_dp4a_s8(static_cast<int>(v0), av.x, 0);
                sum = v3_dp4a_s8(static_cast<int>(v1), av.y, sum);
                sum = v3_dp4a_s8(static_cast<int>(v2), av.z, sum);
                sum = v3_dp4a_s8(static_cast<int>(v3), av.w, sum);
                acc = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw, da), acc);
            }
        }
    } else {
        // Exact Q6_K dot product against FP32 h_f32[slot, 0..n_in-1]
        const float* x = h_f32 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(n_in);
        const int nsb = n_in >> 8;
        const uint8_t* wrow = w_src + static_cast<std::size_t>(vid) * static_cast<std::size_t>(nsb) * 210u;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = wrow + static_cast<std::size_t>(sb) * 210u;
            const int base = sb * 256;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int elem = k * 32 + lane;
                acc = __fmaf_rn(v3_q6_elem(p, elem), __ldg(x + base + elem), acc);
            }
        }
    }

    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) cand_base[cand_off] = acc;
}

}  // namespace

bool dfly_topn512_gather(const float* base_logits, const std::int32_t* row_ids,
                         int n_rows, int ncols, int n_cand,
                         std::int32_t* cand_ids, float* cand_base,
                         std::uint32_t* slot_nonfinite, void* stream) {
    if (base_logits == nullptr || cand_ids == nullptr || cand_base == nullptr || stream == nullptr ||
        n_rows <= 0 || ncols <= 0 || n_cand <= 0 || n_cand > kDflyCandRv) {
        return false;
    }
    g_rv512_gather_calls.fetch_add(1, std::memory_order_relaxed);
    dfly_topn512_gather_k<<<static_cast<unsigned>(ncols), 512, 0, static_cast<cudaStream_t>(stream)>>>(
        base_logits, row_ids, n_rows, n_cand, cand_ids, cand_base, slot_nonfinite);
    return true;
}

bool dfly_lc_out_cand512_argmax(const std::int32_t* cand_ids, const float* cand_base,
                                const char* w_lc_out_q8, const float* lc_delta,
                                const float* slot_scale, int slot_idx, int vocab, int n_cand,
                                const std::uint32_t* slot_nonfinite,
                                std::int32_t* out_id, float* out_margin,
                                std::uint32_t* out_flags, int nonfinite_blocks, void* stream) {
    if (cand_ids == nullptr || cand_base == nullptr || w_lc_out_q8 == nullptr || lc_delta == nullptr ||
        slot_scale == nullptr || out_id == nullptr || stream == nullptr ||
        vocab <= 0 || n_cand <= 0 || n_cand > kDflyCandRv) {
        return false;
    }
    g_rv512_lc_cand_calls.fetch_add(1, std::memory_order_relaxed);
    fused_lc_out_cand512_argmax_k<<<1u, 512u, 0, static_cast<cudaStream_t>(stream)>>>(
        cand_ids, cand_base, w_lc_out_q8, lc_delta, slot_scale, slot_idx, vocab, n_cand,
        slot_nonfinite, out_id, out_margin, out_flags, nonfinite_blocks);
    return true;
}

bool dfly_lc_gate_up_h_batch_iq4nl(const char* w_gate_iq4, const char* w_up_iq4,
                                   const char* x_h_q8, std::size_t x_stride,
                                   int n, int n_corr, int k, float* acc_h, void* stream) {
    if (w_gate_iq4 == nullptr || w_up_iq4 == nullptr || x_h_q8 == nullptr || acc_h == nullptr ||
        stream == nullptr || n <= 0 || (n % 32) != 0 || n_corr <= 0 || k <= 0 || k > 8) {
        return false;
    }
    g_iq4_lc_split_calls.fetch_add(1, std::memory_order_relaxed);
    const unsigned grid = static_cast<unsigned>((n_corr + 3) / 4);
    const auto s = static_cast<cudaStream_t>(stream);
    if (k <= 1) lc_gate_up_h_batch_iq4nl_k<1><<<grid, 128, 0, s>>>(w_gate_iq4, w_up_iq4, x_h_q8, x_stride, n, n_corr, k, acc_h);
    else if (k <= 2) lc_gate_up_h_batch_iq4nl_k<2><<<grid, 128, 0, s>>>(w_gate_iq4, w_up_iq4, x_h_q8, x_stride, n, n_corr, k, acc_h);
    else if (k <= 4) lc_gate_up_h_batch_iq4nl_k<4><<<grid, 128, 0, s>>>(w_gate_iq4, w_up_iq4, x_h_q8, x_stride, n, n_corr, k, acc_h);
    else lc_gate_up_h_batch_iq4nl_k<8><<<grid, 128, 0, s>>>(w_gate_iq4, w_up_iq4, x_h_q8, x_stride, n, n_corr, k, acc_h);
    return true;
}

bool dfly_lc_gate_up_e_swiglu_iq4nl(const char* w_gate_iq4, const char* w_up_iq4,
                                    const char* x_e_q8, const float* acc_h_step,
                                    float* h_out, int n, int n_corr, void* stream) {
    if (w_gate_iq4 == nullptr || w_up_iq4 == nullptr || x_e_q8 == nullptr || acc_h_step == nullptr ||
        h_out == nullptr || stream == nullptr || n <= 0 || (n % 32) != 0 || n_corr <= 0) {
        return false;
    }
    const unsigned grid = static_cast<unsigned>((n_corr + 3) / 4);
    lc_gate_up_e_swiglu_iq4nl_k<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        w_gate_iq4, w_up_iq4, x_e_q8, acc_h_step, h_out, n, n_corr);
    return true;
}

bool dfly_gather_weight_rows(const void* src_weights, const std::int32_t* row_ids,
                             int n_rows, int vocab, std::size_t row_bytes,
                             void* dst_weights, void* stream) {
    if (src_weights == nullptr || row_ids == nullptr || dst_weights == nullptr || stream == nullptr ||
        n_rows <= 0 || vocab <= 0 || row_bytes == 0) {
        return false;
    }
    dfly_gather_weight_rows_k<<<static_cast<unsigned>(n_rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char*>(src_weights), row_ids, vocab, row_bytes,
        static_cast<unsigned char*>(dst_weights));
    return true;
}

bool dfly_lm2bit_pack_gpu(int output_type, const void* src_weights, DflyLm2BitBlock* dst_blocks,
                          int n_in, int vocab, void* stream) {
    if (!dfly_lm2bit_supported(output_type) || src_weights == nullptr || dst_blocks == nullptr ||
        stream == nullptr || n_in <= 0 || (n_in & 255) != 0 || vocab <= 0) {
        return false;
    }
    const int total_blks = vocab * (n_in >> 7);
    const unsigned grid = static_cast<unsigned>((total_blks + 3) / 4);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* src = static_cast<const uint8_t*>(src_weights);
    if (output_type == 30)      dfly_lm2bit_pack_k<30><<<grid, 128, 0, st>>>(src, dst_blocks, n_in, vocab);
    else if (output_type == 8)  dfly_lm2bit_pack_k<8><<<grid, 128, 0, st>>>(src, dst_blocks, n_in, vocab);
    else if (output_type == 14) dfly_lm2bit_pack_k<14><<<grid, 128, 0, st>>>(src, dst_blocks, n_in, vocab);
    else return false;
    return cudaGetLastError() == cudaSuccess;
}

bool dfly_lm2bit_screen(const DflyLm2BitBlock* w_2bit, const void* x_q8, float* scores,
                        int n_in, int vocab, int ncols, void* stream) {
    if (w_2bit == nullptr || x_q8 == nullptr || scores == nullptr || stream == nullptr ||
        n_in <= 0 || (n_in & 127) != 0 || vocab <= 0 || ncols < 1) {
        return false;
    }
    const std::size_t rb = act_size(n_in, 1);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const char*>(x_q8);
    if (ncols == 1) {
        const unsigned grid = static_cast<unsigned>((vocab + 15) / 16);
        dfly_lm2bit_screen_k<1, 4><<<grid, 128, 0, st>>>(w_2bit, x, scores, n_in, vocab, ncols, rb);
    } else if (ncols <= 2) {
        const unsigned grid = static_cast<unsigned>(((vocab + 15) / 16) * ((ncols + 1) / 2));
        dfly_lm2bit_screen_k<2, 4><<<grid, 128, 0, st>>>(w_2bit, x, scores, n_in, vocab, ncols, rb);
    } else if (ncols <= 4) {
        const unsigned grid = static_cast<unsigned>(((vocab + 7) / 8) * ((ncols + 3) / 4));
        dfly_lm2bit_screen_k<4, 2><<<grid, 128, 0, st>>>(w_2bit, x, scores, n_in, vocab, ncols, rb);
    } else {
        const unsigned grid = static_cast<unsigned>(((vocab + 7) / 8) * ((ncols + 7) / 8));
        dfly_lm2bit_screen_k<8, 2><<<grid, 128, 0, st>>>(w_2bit, x, scores, n_in, vocab, ncols, rb);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_lm2bit_screen_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool dfly_lm2bit_rescore_exact(int output_type, const void* src_weights,
                               const float* h_f32, const void* x_q8,
                               const std::int32_t* cand_ids, float* cand_base,
                               int n_in, int vocab, int ncols, int n_cand, void* stream) {
    if (!dfly_lm2bit_supported(output_type) || src_weights == nullptr || cand_ids == nullptr ||
        cand_base == nullptr || stream == nullptr || n_in <= 0 || (n_in & 255) != 0 ||
        vocab <= 0 || ncols < 1 || n_cand <= 0 || n_cand > kDflyCandRv) {
        return false;
    }
    if ((output_type == 30 || output_type == 14) && h_f32 == nullptr) return false;
    if (output_type == 8 && x_q8 == nullptr) return false;
    const dim3 grid(static_cast<unsigned>((n_cand + 3) / 4), static_cast<unsigned>(ncols), 1u);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* src = static_cast<const uint8_t*>(src_weights);
    const std::size_t rb = act_size(n_in, 1);
    if (output_type == 30) {
        dfly_lm2bit_rescore_exact_k<30><<<grid, 128, 0, st>>>(
            src, h_f32, static_cast<const char*>(x_q8), cand_ids, cand_base, n_in, vocab, n_cand, rb);
    } else if (output_type == 8) {
        dfly_lm2bit_rescore_exact_k<8><<<grid, 128, 0, st>>>(
            src, h_f32, static_cast<const char*>(x_q8), cand_ids, cand_base, n_in, vocab, n_cand, rb);
    } else {
        dfly_lm2bit_rescore_exact_k<14><<<grid, 128, 0, st>>>(
            src, h_f32, static_cast<const char*>(x_q8), cand_ids, cand_base, n_in, vocab, n_cand, rb);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_lm2bit_rescore_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ============================================================================================================
// 4. 2-Tier Dynamic Active-Vocab Shortlist Builder
// ============================================================================================================
void DflyActiveVocabShortlist::configure(int vocab_size, int k_short) {
    vocab_ = std::max(0, vocab_size);
    if (k_short <= 0 || vocab_ <= 0 || k_short >= vocab_) {
        k_short_ = 0;
        ids_.clear();
        seen_.clear();
        dirty_ = false;
        return;
    }
    k_short_ = std::min(k_short, std::min(kMaxShortlist, vocab_));
    // Allocate ~25% dynamic context slots (up to 3584 prompt + 512 output ring for 16K; 1536 + 512 for 8K).
    ring_cap_ = std::min(512, k_short_ / 8);
    prompt_cap_ = std::min(3584, std::max(0, k_short_ / 4 - ring_cap_));
    const int special_n = (vocab_ > kSpecialBegin) ? std::min(kSpecialCount, vocab_ - kSpecialBegin) : 0;
    k_static_ = std::max(0, k_short_ - prompt_cap_ - ring_cap_ - special_n);
    seen_.assign(static_cast<std::size_t>(vocab_), 0u);
    ids_.clear();
    ids_.reserve(static_cast<std::size_t>(k_short_));
    prompt_dyn_.clear();
    ring_dyn_.clear();
    ring_head_ = 0;
    rebuild_locked();
}

void DflyActiveVocabShortlist::reset_for_prompt(const std::int32_t* prompt, std::size_t n_prompt) {
    if (k_short_ <= 0 || vocab_ <= 0) return;
    prompt_dyn_.clear();
    ring_dyn_.clear();
    ring_head_ = 0;
    if (prompt != nullptr && n_prompt > 0 && prompt_cap_ > 0) {
        std::fill(seen_.begin(), seen_.end(), 0u);
        for (int id = 0; id < k_static_; ++id) seen_[static_cast<std::size_t>(id)] = 1u;
        const int sp_end = std::min(vocab_, kSpecialBegin + kSpecialCount);
        for (int id = kSpecialBegin; id < sp_end; ++id) seen_[static_cast<std::size_t>(id)] = 1u;
        // Scan backwards from the prompt tail so the most recent context / domain vocabulary gets priority!
        for (std::size_t i = n_prompt; i-- > 0 && static_cast<int>(prompt_dyn_.size()) < prompt_cap_;) {
            const int id = prompt[i];
            if (id >= 0 && id < vocab_ && !seen_[static_cast<std::size_t>(id)]) {
                seen_[static_cast<std::size_t>(id)] = 1u;
                prompt_dyn_.push_back(id);
            }
        }
    }
    rebuild_locked();
}

bool DflyActiveVocabShortlist::observe_output_tokens(const std::int32_t* tokens, std::size_t n_tokens) {
    if (k_short_ <= 0 || vocab_ <= 0 || tokens == nullptr || n_tokens == 0 || ring_cap_ <= 0) return false;
    bool added = false;
    for (std::size_t i = 0; i < n_tokens; ++i) {
        const int id = tokens[i];
        if (id < 0 || id >= vocab_) continue;
        if (id < k_static_) continue;
        if (id >= kSpecialBegin && id < kSpecialBegin + kSpecialCount) continue;
        if (seen_[static_cast<std::size_t>(id)]) continue;
        // Insert into rolling ring buffer.
        if (static_cast<int>(ring_dyn_.size()) < ring_cap_) {
            ring_dyn_.push_back(id);
        } else {
            ring_dyn_[ring_head_] = id;
            ring_head_ = (ring_head_ + 1u) % static_cast<std::size_t>(ring_cap_);
        }
        added = true;
    }
    if (added) rebuild_locked();
    return added;
}

void DflyActiveVocabShortlist::rebuild_locked() {
    if (k_short_ <= 0 || vocab_ <= 0) return;
    std::fill(seen_.begin(), seen_.end(), 0u);
    ids_.clear();

    auto push = [&](int id) {
        if (id < 0 || id >= vocab_ || static_cast<int>(ids_.size()) >= k_short_) return;
        if (seen_[static_cast<std::size_t>(id)]) return;
        seen_[static_cast<std::size_t>(id)] = 1u;
        ids_.push_back(id);
    };

    // 1. Static BPE top-frequency core (exact BPE merge order: ASCII, code, English, top CJK).
    for (int id = 0; id < k_static_; ++id) push(id);
    // 2. Hy4.1 special & control tokens (<think:opensource> 120029, </think:opensource> 120030, etc.).
    const int sp_end = std::min(vocab_, kSpecialBegin + kSpecialCount);
    for (int id = kSpecialBegin; id < sp_end; ++id) push(id);
    // 3. Dynamic unique prompt tokens + rolling recent output tokens.
    const int before_dyn = static_cast<int>(ids_.size());
    for (int id : prompt_dyn_) push(id);
    for (int id : ring_dyn_) push(id);
    dynamic_count_ = static_cast<int>(ids_.size()) - before_dyn;
    // 4. Fill any unused dynamic slots with next-highest BPE merge rank tokens (zero wasted rows).
    for (int id = k_static_; id < vocab_ && static_cast<int>(ids_.size()) < k_short_; ++id) push(id);
    // Sort IDs ascending for coalesced HBM row accesses in bf16_gemv_r4_indexed!
    std::sort(ids_.begin(), ids_.end());
    dirty_ = true;
}

DflyHeadV3Stats dfly_head_v3_stats() noexcept {
    DflyHeadV3Stats st{};
    st.rv512_gather_calls = g_rv512_gather_calls.load(std::memory_order_relaxed);
    st.rv512_lc_cand_calls = g_rv512_lc_cand_calls.load(std::memory_order_relaxed);
    st.iq4_lc_split_calls = g_iq4_lc_split_calls.load(std::memory_order_relaxed);
    st.lm2bit_screen_calls = g_lm2bit_screen_calls.load(std::memory_order_relaxed);
    st.lm2bit_rescore_calls = g_lm2bit_rescore_calls.load(std::memory_order_relaxed);
    return st;
}

void dfly_head_v3_stats_reset() noexcept {
    g_rv512_gather_calls.store(0, std::memory_order_relaxed);
    g_rv512_lc_cand_calls.store(0, std::memory_order_relaxed);
    g_iq4_lc_split_calls.store(0, std::memory_order_relaxed);
    g_lm2bit_screen_calls.store(0, std::memory_order_relaxed);
    g_lm2bit_rescore_calls.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
