// src/kernels/cuda/router_fuse.cu - router product, top-8, softmax and the all-resident expert plan in one launch, for 1..32 tokens.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_ROUTER_FUSE=1 (opt-in, called by verify.cpp).  Compiled WITHOUT --use_fast_math like verify_kernels.cu, whose top-8 and softmax it repeats; the
// product repeats native_bf16.cu (a fast-math file), so its multiply-adds and sums are written with the .ftz instructions that file compiles to.
//
// Grid: (64 blocks of 4 matrix rows, with 8 tokens a block 128 of 2, + 1 for the shared expert's gate row, one column of blocks per 8 tokens).  The block that finishes a column last picks the
// top 8 of its tokens, one warp a token; the block that finishes the last column makes the plan.  Nobody waits for anybody: the counters only say who is last.
// The plan is the present one: up to 8 tokens the experts in order of their first use, above 8 the most used first (the present kernel leaves the order
// among equally used experts to chance; here the lower expert goes first).  Entries of an expert ascend.
#include "strata/core/ar_router_exact.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/router_fuse.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float add_ftz(float a, float b) { float r; asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float bf16f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float warp_sum_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = add_ftz(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// topk_256x8_warp (verify_kernels.cu, its IEEE form) for one row of 256 logits; the logits come past the L1 cache (other blocks wrote them)
__device__ __forceinline__ int32_t top8(const float* logits, int32_t* ids, float* weights, int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f, top0 = -3.402823466e+38f;
    int32_t sel = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0 = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (lane + i * 32 == expert) values[i] = -INFINITY;
        }
        if (rank == lane) { sel_logit = best; sel = expert; }
    }
    const float raw = lane < 8 ? expf(sel_logit - top0) : 0.0f;
    float sum = raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask, 32);
    sum = fmaxf(sum, 6.103515625e-5f);
    if (lane < 8) { ids[lane] = sel; weights[lane] = raw / sum; }
    return sel;
}

struct PlanMem {
    int32_t ids[256];        // the expert of entry i (token i / 8, rank i % 8)
    uint32_t mask[256][8];   // per expert: its entries
    uint32_t bin[33][8];     // more than 8 tokens: per number of uses: the experts used so often
    int32_t bin_g[33], bin_e[33];   // groups and entries before a bin
    int32_t start[256];      // per expert: its first place in the entry list
    int32_t w0, bad;
};

// NT tokens a block, R matrix rows a block (8 tokens with 2 rows, else 4: at most 64 registers)
template <int NT, int R>
__global__ void __launch_bounds__(256) router_fuse_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w, float* y_, int64_t ldy,
                                                          const uint16_t* __restrict__ w_aux, float* y_aux_, int32_t* ids_, float* weights_, int n_tok,
                                                          const int32_t* res_, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                                                          int32_t* pl_, long long capx, volatile uint32_t* plan_err, uint32_t* ctr, int early) {
    __shared__ union { float part[R][NT][8]; PlanMem p; } sm;
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, col = blockIdx.y;
    const bool aux = (int) blockIdx.x >= 256 / R;
    const int rows = aux ? 1 : R, nt = n_tok - col * 8 < NT ? n_tok - col * 8 : NT;
    {
        uint32_t wv[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(aux ? w_aux : w + (size_t) (blockIdx.x * R + r) * 2048);
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[r][q] = r < rows ? __ldg(p + t + q * 256) : 0u;   // constants: before the wait
        }
        pdl_wait();
        if (early) { __threadfence(); pdl_trigger(); }
        const float* x = x_ + (size_t) col * 8 * ldx;
        float acc[R][NT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float2 in = k < nt ? *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + q * 256)) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][k] = fma_ftz(bf16f(wv[r][q] & 0xffffu), in.x, acc[r][k]);
                    acc[r][k] = fma_ftz(bf16f(wv[r][q] >> 16), in.y, acc[r][k]);
                }
            }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = warp_sum_ftz(acc[r][k]);
                if (lane == 0) sm.part[r][k][warp] = s;
            }
        __syncthreads();
        if (warp < rows) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = warp_sum_ftz(lane < 8 ? sm.part[warp][k][lane] : 0.0f);
                if (lane == 0 && k < nt) {
                    if (aux) y_aux_[col * 8 + k] = s;
                    else y_[(size_t) (col * 8 + k) * ldy + blockIdx.x * R + warp] = s;
                }
            }
        }
    }
    // who is last in this column of blocks?  Every store of a block is visible before it counts itself
    __threadfence();
    __syncthreads();
    if (t == 0) s_last = atomicAdd(ctr + col, 1u) == gridDim.x - 1u ? 1 : 0;
    __syncthreads();
    if (s_last) {
        if (t == 0) atomicExch(ctr + col, 0u);
        __threadfence();
        if (warp < nt) {
            const int32_t sel = top8(y_ + (size_t) (col * 8 + warp) * ldy, ids_ + (size_t) (col * 8 + warp) * 8, weights_ + (size_t) (col * 8 + warp) * 8, lane);
            if (gridDim.y == 1 && lane < 8) sm.p.ids[warp * 8 + lane] = sel;
        }
        __threadfence();
        __syncthreads();
        if (gridDim.y > 1) {
            if (t == 0) s_last = atomicAdd(ctr + 8, 1u) == gridDim.y - 1u ? 1 : 0;
            __syncthreads();
            if (s_last) {
                if (t == 0) atomicExch(ctr + 8, 0u);
                __threadfence();
                if (t < n_tok * 8) sm.p.ids[t] = __ldcg(ids_ + t);
            }
        }
    }
    __syncthreads();
    if (s_last) {   // ---- the plan (the layout of route_and_plan_256x8)
        PlanMem& p = sm.p;
        const int n = n_tok * 8;
        const bool wide = n_tok > 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) p.mask[t][i] = 0u;
        if (wide && t < 33) for (int i = 0; i < 8; ++i) p.bin[t][i] = 0u;
        if (t == 0) p.bad = 0;
        __syncthreads();
        int32_t* start = pl_ + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl_ + ptr_off);
        int32_t* start2 = pl_ + ptr_off + 4 * capx;
        auto blob_of = [&](int32_t slot) { return (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob)); };
        int e = -1;
        if (t < n) {
            e = p.ids[t];
            if (e < 0 || e >= 256 || res_[e] < 0) p.bad = 1;
            else atomicOr(&p.mask[e][t >> 5], 1u << (t & 31));
        }
        __syncthreads();
        if (p.bad) {   // an expert that is not on the card: an empty plan and the error word, as the present kernels
            if (t == 0) {
                pl_[0] = 0; pl_[1] = 0; pl_[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        } else {
            auto below = [&](const uint32_t* m, int i) {   // bits set before bit i
                int c = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) c += k < (i >> 5) ? __popc(m[k]) : k == (i >> 5) ? __popc(m[k] & ((1u << (i & 31)) - 1u)) : 0;
                return c;
            };
            int groups = 0;
            if (!wide) {   // in order of first use: a prefix sum over the (at most 64) entries
                int pack = 0, pre = 0;
                if (t < 64) {
                    if (t < n && below(p.mask[e], t) == 0) pack = ((__popc(p.mask[e][0]) + __popc(p.mask[e][1])) << 16) | 1;
                    pre = pack;
#pragma unroll
                    for (int d = 1; d < 32; d <<= 1) { const int up = __shfl_up_sync(0xffffffffu, pre, d); if (lane >= d) pre += up; }
                    if (t == 31) p.w0 = pre;
                }
                __syncthreads();
                if (t < 64) {
                    if (warp == 1) pre += p.w0;
                    if (pack) {
                        const int g = (pre - pack) & 0xffff, at = (pre - pack) >> 16;
                        ptr[g] = blob_of(res_[e]);
                        start[g] = at;
                        p.start[e] = at;
                    }
                    if (t == 63) groups = pre & 0xffff;
                }
            } else {   // the most used first: 32 bins by the number of uses
                int c = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) c += __popc(p.mask[t][k]);
                if (c) atomicOr(&p.bin[c][t >> 5], 1u << (t & 31));
                __syncthreads();
                if (t < 32) {   // lane l: the experts used 32 - l times
                    const int uses = 32 - lane;
                    int g = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) g += __popc(p.bin[uses][k]);
                    const int pack = ((g * uses) << 16) | g;
                    int pre = pack;
#pragma unroll
                    for (int d = 1; d < 32; d <<= 1) { const int up = __shfl_up_sync(0xffffffffu, pre, d); if (lane >= d) pre += up; }
                    p.bin_g[uses] = (pre - pack) & 0xffff;
                    p.bin_e[uses] = (pre - pack) >> 16;
                    if (lane == 31) p.w0 = pre & 0xffff;
                }
                __syncthreads();
                if (c) {
                    const int r = below(p.bin[c], t), g = p.bin_g[c] + r, at = p.bin_e[c] + r * c;
                    ptr[g] = blob_of(res_[t]);
                    start[g] = at;
                    p.start[t] = at;
                }
                if (t == 63) groups = p.w0;
            }
            __syncthreads();
            if (t < n) {
                const int at = p.start[e] + below(p.mask[e], t);
                dst[at] = t;
                tok[at] = t >> 3;
            }
            if (t == 63) { start[groups] = n; start2[0] = n; pl_[0] = groups; pl_[1] = n; pl_[2] = 0; }
        }
    }
    if (!early) { __threadfence(); __syncthreads(); pdl_trigger(); }
}

bool device_ok() {
    static std::atomic<int> state[64];
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_acquire);
    if (s == 0) {
        s = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 ? 2 : 1;
        (void) cudaGetLastError();
        state[dev].store(s, std::memory_order_release);
    }
    return s == 2;
}
}  // namespace

bool router_fuse_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTER_FUSE"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool router_fuse(const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy, const uint16_t* w_aux, float* y_aux, int32_t* ids,
                 float* weights, int n_tok, const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                 int32_t* plan, long long capx, uint32_t* plan_err, uint32_t* counters, void* stream) {
    if (n_tok < 1 || n_tok > 32 || !x || !w || !logits || !ids || !weights || !res_layer || !plan || !counters || ldy < 256 || capx < (long long) n_tok * 8)
        return false;
    if ((ldx & 1) != 0 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0) return false;
    if (w_aux != nullptr && (y_aux == nullptr || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0)) return false;
    if (strata::core::ar_router_exact_mode() != 0 || !device_ok()) return false;   // only the present default arithmetic
    static const int early = [] { const char* v = std::getenv("STRATA_SPARSE_PDL_EARLY"); return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }();
    const auto s = static_cast<cudaStream_t>(stream);
    const int rows = n_tok <= 4 ? 4 : 2;
    const dim3 grid((unsigned) (256 / rows + (w_aux != nullptr ? 1 : 0)), (unsigned) ((n_tok + 7) / 8));
    auto run = [&](auto kernel) {
        launch_pdl(kernel, grid, dim3(256), 0, s, x, ldx, w, logits, ldy, w_aux, y_aux, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx,
                   (volatile uint32_t*) plan_err, counters, early);
    };
    if (n_tok == 1) run(router_fuse_kernel<1, 4>);
    else if (n_tok <= 4) run(router_fuse_kernel<4, 4>);
    else run(router_fuse_kernel<8, 2>);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_fuse launch: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace strata::kernels
