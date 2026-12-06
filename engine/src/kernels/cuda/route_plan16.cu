// src/kernels/cuda/route_plan16.cu - 9..16 rows of the 256 x 8 router routed and planned in one launch (dec2;
// route_and_plan_256x8 with route_and_plan_256x8_wide_on).  Built with native_router.cu's --use_fast_math (the cmake list):
// each row's top-8 is route_topk_logits' code, copied, so the ids and weights are native_router_topk_logits' bits; the plan
// is resident_plan_kernel<128, false>'s with skip == nullptr over those ids (first occurrence, rank among the earlier
// equal entries, the warp prefix of count << 16 | 1; found with a warp match instead of its loop): the same plan words.
// route_plan16_parity checks all of it.  (sm_70+: __match_any_sync; the router's fused path needs it already.)
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && STRATA_VERIFY_MAX_T > 8
namespace {

constexpr int NE = 256, K = 8, V = NE / 32, NT = 16 * K, NW = NT / 32;

__global__ void __launch_bounds__(512) route_plan16_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                           float* __restrict__ weights, int n_tok,
                                                           const int32_t* __restrict__ res, const uint8_t* cache_base,
                                                           const unsigned long long* slot_off, long long blob,
                                                           int32_t* __restrict__ pl, long long capx,
                                                           volatile uint32_t* plan_err) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700   // the sm_60 / sm_61 pass of a multi-arch build has no __match_any_sync (the host only launches this on sm_86)
    __trap();
#else
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int32_t s_wcnt[NW][NE];   // entries of expert e in warp w's 32 entries
    __shared__ int32_t s_first[NE];      // the first entry of expert e
    __shared__ int s_bad;
    const int lane = threadIdx.x, tk = threadIdx.y, tid = tk * 32 + lane;
    const int nthr = 32 * n_tok;
    if (tid == 0) s_bad = 0;
    for (int i = tid; i < NW * NE; i += nthr) (&s_wcnt[0][0])[i] = 0;
    for (int i = tid; i < NE; i += nthr) s_first[i] = 0x7fffffff;
    {   // route_topk_logits<256, 8>'s body for row tk (the eid a lane picks at rank == lane kept for the plan)
        const float* lg = logits + (size_t) tk * NE;
        int32_t* id = ids + (size_t) tk * K;
        float* wt = weights + (size_t) tk * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = lg[lane + i * 32];
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float sel_logit = -FLT_MAX;
        float top0_logit = -FLT_MAX;
        int32_t sel_eid = -1;
#pragma unroll
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    if (lane + i * 32 == expert) values[i] = -INFINITY;
                }
                id[rank] = expert;
            }
            if (rank == lane) { sel_logit = best; sel_eid = expert; }
        }
        const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
        float selected_sum = w_raw;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
        selected_sum = max(selected_sum, 6.103515625e-5f);
        if (lane < K) wt[lane] = w_raw / selected_sum;
        if (lane < K) s_ids[tk * K + lane] = sel_eid;
    }
    __syncthreads();
    const int n = n_tok * K;
    int32_t eid = -1, slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < NE) ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) {   // #871: as resident_plan_kernel without skip - an empty plan and the host told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // resident_plan_kernel's per-entry loop (first occurrence, rank among the earlier equal entries, count) from a warp
    // match and per-warp counts: the same integers.  Entries past n hold a unique negative key and count nowhere.
    const int warp = tid >> 5;
    int first_j = tid, rank_in_group = 0, count_same = 0;
    if (warp < NW) {
        const int32_t key = tid < n ? eid : -2 - tid;
        const unsigned match = __match_any_sync(0xffffffffu, key);
        if (tid < n) {
            rank_in_group = __popc(match & ((1u << lane) - 1u));
            if (rank_in_group == 0) {   // the warp's first entry of this expert
                s_wcnt[warp][eid] = __popc(match);
                atomicMin(&s_first[eid], tid);
            }
        }
    }
    __syncthreads();
    if (tid < n) {
        first_j = s_first[eid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int c = s_wcnt[w][eid];
            if (w < warp) rank_in_group += c;
            count_same += c;
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_pack = ((is_first ? count_same : 0) << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    if (tid < NT) s_excl[tid] = pref - my_pack;
    if (warp < NW && lane == 31) s_wsum[warp] = pref;
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < warp) tot += s_wsum[w];
        const int grp_idx = tot & 0xffff;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = tot >> 16;
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < fj_warp) fj_tot += s_wsum[w];
        dst[(fj_tot >> 16) + rank_in_group] = tid;
        tok[(fj_tot >> 16) + rank_in_group] = tid / K;
    }
    if (tid == 0) {
        int groups = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) groups += (s_wsum[w] & 0xffff);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
#endif
}

}  // namespace

void route_plan16_launch(const float* logits, int32_t* ids, float* weights, int n_tok, const int32_t* res_layer,
                         const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                         long long capx, void* stream, uint32_t* plan_err) {
    if (n_tok < 9 || n_tok > 16) {
        std::fprintf(stderr, "route_plan16_launch: %d rows (9..16)\n", n_tok);
        std::exit(1);
    }
    route_plan16_kernel<<<1, dim3(32, (unsigned) n_tok), 0, (cudaStream_t) stream>>>(
        logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
}
#elif defined(STRATA_Q4_OPT)
void route_plan16_launch(const float*, int32_t*, float*, int, const int32_t*, const uint8_t*, const unsigned long long*,
                         long long, int32_t*, long long, void*, uint32_t*) {
    std::fprintf(stderr, "route_plan16_launch: not in this build\n");
    std::exit(1);
}
#endif

}  // namespace strata::kernels
