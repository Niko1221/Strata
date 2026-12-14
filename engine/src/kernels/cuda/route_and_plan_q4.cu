// src/kernels/cuda/route_and_plan_q4.cu - the qwen4-opt fused 256 x 8 router + all-resident expert plan (route_and_plan_256x8,
// see include/strata/kernels/verify_kernels.hpp), split out of verify_kernels.cu.
//
// Built with --use_fast_math like native_router.cu (cmake/strata_gpu_engine.cmake): the fused router must give the same ids and
// the same weight bits as native_router_topk_logits, whose expf / divide are the fast-math forms.  Inside verify_kernels.cu
// (IEEE expf and divide) the weights came out about an ulp off the separate router's.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
namespace {
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 x 8 router fused with the all-resident expert plan.  q4_lite only; CUDA only (the match-any kernels need sm_70+).
__device__ __forceinline__ int32_t topk_256x8_warp(const float* STRATA_PDL_RESTRICT logits,
                                                    int32_t* STRATA_PDL_RESTRICT ids,
                                                    float* STRATA_PDL_RESTRICT weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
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
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
    return sel_eid;
}

__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* logits_, int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
    }
}

#else   // sm_60 / sm_61: no __match_any_sync; never launched there (route_and_plan_256x8_supported() is false), but every pass must see the kernel
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float*, int32_t*, float*, int,
    const int32_t*, const uint8_t*,
    const unsigned long long*, long long,
    int32_t*, long long, volatile uint32_t*) {}
#endif
__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        atomicAdd(&s_cnt[f], 1);
        // the rank in the group from the routing order (resident_plan's: a group's entries ascending), not the atomic's arrival order
        for (int j = 0; j < tid; ++j) rank_in_grp += s_ids[j] == eid;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

#if STRATA_VERIFY_MAX_T >= 16
// Wide-64 fused router top-8 (256 experts) + exact 64-bin O(n) descending-count LPT all-resident plan
// (n_tok in 9..64). Launched with dim3(32, 16) so threadIdx.x is always lane (0..31) matching topk_256x8_warp.
// Ordering active expert groups by descending token count schedules heavy experts in wave 0 of MoE instead of
// straggling in the tail. Clean PDL ordering: pdl_wait() before reading logits, pdl_trigger() after all writes.
__global__ void __launch_bounds__(512) route_and_plan_256x8_w64_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[64];
    __shared__ int32_t s_bin_grp_base[64];
    __shared__ int32_t s_bin_ent_base[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 64) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else rank_in_grp = atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Exact 64-bin descending count sort: bin b = 64 - cnt puts cnt=64 first (b=0) and cnt=1 last (b=63).
    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 0) {
            my_bin = 64 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 64) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (64 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (tid == 31) s_w0_tot = b_pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (warp == 1) b_pref += s_w0_tot;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 63) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#endif  // STRATA_VERIFY_MAX_T >= 16
}  // namespace

bool route_and_plan_256x8_supported() {
    if (!strata::core::q4_opt_enabled()) return false;
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;   // __match_any_sync: Volta and newer (Pascal and HIP keep the two-launch path)
}
// #8211 launches the fused router/plan kernels with the PDL attribute; a card outside the #8211 table (strata/core/nv8211.hpp: STRATA_NV8211=0, the
// architecture's off switch, an unmeasured sm_120 SKU) keeps the released plain launch (REVIEW-NV M4)
template <class Kern, class... Args>
static void launch_router_plan(Kern kernel, dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    if (strata::nv8211_current()) launch_pdl(kernel, grid, block, 0, st, args...);
    else kernel<<<grid, block, 0, st>>>(args...);
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tok == 1) {
        launch_router_plan(route_and_plan_256x8_t1_kernel, dim3(1), dim3(32), st,
                   logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else if (n_tok <= 4) {
        launch_router_plan(route_and_plan_256x8_m4_kernel, dim3(1), dim3(32, n_tok), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else if (n_tok <= 8) {
        launch_router_plan(route_and_plan_256x8_m8_kernel, dim3(1), dim3(32, n_tok), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#if STRATA_VERIFY_MAX_T >= 16
    } else {
        launch_router_plan(route_and_plan_256x8_w64_kernel, dim3(1), dim3(32, 16), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
    }
    check("route_and_plan_256x8");
}
#elif defined(STRATA_Q4_OPT)   // HIP: the fused kernels are CUDA-only
bool route_and_plan_256x8_supported() { return false; }
void route_and_plan_256x8(const float*, int32_t*, float*, int, const int32_t*, const uint8_t*, const unsigned long long*, long long,
                          int32_t*, long long, void*, uint32_t*) {}
#endif
}  // namespace strata::kernels
