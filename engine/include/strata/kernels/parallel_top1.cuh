#pragma once
#include "greedy_plan.h"
#include <cuda_runtime.h>

// The device-scope atomics below need CUDA 12.8. Other toolchains retain
// the original selection kernels. All launches use the caller's stream.
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_METAL) && CUDART_VERSION >= 12080
#define STRATA_HAS_PARALLEL_GREEDY 1
namespace strata::greedy {

struct Rank {
    int key, id;
};

static __device__ __forceinline__ Rank warp_best(Rank a) {
#if __CUDA_ARCH__ >= 800
    const int key = __reduce_max_sync(0xffffffffu, a.key);
    const int id = __reduce_min_sync(0xffffffffu, a.key == key ? a.id : 0x7fffffff);
    return {key, id};
#else
    for (int offset = 16; offset; offset >>= 1) {
        const int key = __shfl_xor_sync(0xffffffffu, a.key, offset);
        const int id = __shfl_xor_sync(0xffffffffu, a.id, offset);
        if (key > a.key || (key == a.key && id < a.id)) a = {key, id};
    }
    return a;
#endif
}

struct ReadLogits {
    __device__ __forceinline__ float4 operator()(float4 v, int, int) const { return v; }
};

// Finite checks must cover every value, not just the winner. Preserve
// existing errors from earlier layers; only the request owner clears them.
struct CheckFinite {
    int* error;
    __device__ __forceinline__ float4 operator()(float4 v, int, int) const {
        if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w)))
            atomicExch(error, 1);
        return v;
    }
};

// One row per CTA group. Each lane scans float4 values in increasing ID
// order. Preserve the first maximum on ties, including mixed signed zeros.
// The DS4 sampler ignores NaNs. The host scan used by Muse instead starts
// at the first logit, so a leading NaN must win there.
template<int Vocab, bool KeepFirstNaN, int Blocks, class Read>
static __global__ void parallel_top1(const float* __restrict__ logits, int* __restrict__ ids,
                                     strata_greedy_row* __restrict__ work, float* scores, Read read) {
    static_assert(Vocab > 0 && Vocab % 4 == 0 && Blocks > 0);
    constexpr int threads = 256, stride = threads * Blocks;
    const int t = threadIdx.x;
    const float* row = logits + size_t(blockIdx.y) * Vocab;
    const auto* vectors = reinterpret_cast<const float4*>(row);
    float hi = __int_as_float(0xff800000u);
    int id = 0;
#pragma unroll
    for (int i = int(blockIdx.x) * threads + t; i < Vocab / 4; i += stride) {
        const float4 v = read(vectors[i], i, blockIdx.y);
        const float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (m > hi) {
            id = i * 4 + (m == v.x ? 0 : m == v.y ? 1 : m == v.z ? 2 : 3);
            hi = m;
        }
    }
    // Map ordered floats to signed integers for the two warp reductions.
    const int bits = __float_as_int(hi);
    const int key = hi == 0.f ? 0 : bits ^ ((bits >> 31) & 0x7fffffff);
    Rank p = warp_best({key, id});
    __shared__ Rank warps[8];
    if (!(t & 31)) warps[t >> 5] = p;
    __syncthreads();
    if (t >= 32) return;
    p = warp_best(warps[t & 7]);

    if (t != 0) return;
    auto& slot = work[blockIdx.y];
    // Unsigned comparison first orders the signed score keys, then prefers
    // the lowest ID. Even -infinity encodes above the reset value of zero.
    const auto key64 = (static_cast<unsigned long long>(unsigned(p.key) ^ 0x80000000u) << 32) | ~unsigned(p.id);
    atomicMax(&slot.best, key64);
    // The last CTA acquires all prior publications. No CTA waits for its
    // peers. Only the last CTA resets the slot for the next stream launch.
    if (__nv_atomic_fetch_add(&slot.done, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) == Blocks - 1) {
        const int pick = KeepFirstNaN && isnan(row[0]) ? 0 : int(~unsigned(slot.best));
        ids[blockIdx.y] = pick;
        if (scores) scores[blockIdx.y] = row[pick];
        slot.best = 0;
        __nv_atomic_store_n(&slot.done, 0, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    }
}

template<int Vocab, bool KeepFirstNaN>
static inline void parallel_select(const float* logits, int n, int* ids, strata_greedy_row* work,
                                   cudaStream_t stream, float* scores = nullptr) {
    parallel_top1<Vocab, KeepFirstNaN, 32><<<dim3(32, n), 256, 0, stream>>>(
        logits, ids, work, scores, ReadLogits{});
}

// Layout returned to the host: one sticky error word then a token per row.
template<int Vocab, int Blocks>
static inline void checked_select(const float* logits, int n, int* packet, strata_greedy_row* work,
                                  cudaStream_t stream) {
    parallel_top1<Vocab, true, Blocks><<<dim3(Blocks, n), 256, 0, stream>>>(
        logits, packet + 1, work, nullptr, CheckFinite{packet});
}

}  // namespace strata::greedy
#endif
