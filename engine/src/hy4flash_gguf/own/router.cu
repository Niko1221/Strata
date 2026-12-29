// Hy4-Flash router: sigmoid gate + selection bias, top-16. Clean-room, from the model's definition (see own.hpp).
#include "strata/hy4flash_gguf/own.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::hy4_flash::own {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTopK = 16;
constexpr int kMaxExperts = 4096;

struct Cand {
    float v;
    int i;
};

/// a beats b: larger value, or an equal value at the lower index.
__device__ __forceinline__ bool better(const Cand& a, const Cand& b) {
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

/// One block a token. Dynamic shared memory: n_expert floats of ranking values (a chosen expert is overwritten with -inf),
/// then n_expert floats of probabilities.
__global__ void __launch_bounds__(kThreads)
    router_kernel(const float* logits, const float* bias, int* ids, float* weights, int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    extern __shared__ float smem[];
    float* rank = smem;
    float* prob = smem + n_expert;
    __shared__ Cand warp_best[kWarps];
    __shared__ int chosen[kTopK];

    const int row = blockIdx.x;
    const float* lg = logits + (long long) row * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += kThreads) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        prob[e] = p;
        rank[e] = p + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < kTopK; ++r) {
        // each thread: best of its own elements (ascending index, so an equal value keeps the lower index)
        Cand best{-INFINITY, 0x7fffffff};
        for (int e = threadIdx.x; e < n_expert; e += kThreads) {
            const Cand c{rank[e], e};
            if (better(c, best)) best = c;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Cand other;
            other.v = __shfl_xor_sync(0xffffffffu, best.v, o, 32);
            other.i = __shfl_xor_sync(0xffffffffu, best.i, o, 32);
            if (better(other, best)) best = other;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            Cand b = warp_best[0];
            for (int w = 1; w < kWarps; ++w)
                if (better(warp_best[w], b)) b = warp_best[w];
            chosen[r] = b.i;
            rank[b.i] = -INFINITY;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) sum += prob[chosen[r]];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float s = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < kTopK; ++r) {
            ids[(long long) row * kTopK + r] = chosen[r];
            weights[(long long) row * kTopK + r] = prob[chosen[r]] / denom * s;
        }
    }
}

__device__ __forceinline__ bool rgt512(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}
__device__ __forceinline__ void cswap512(float& va, int& ia, float& vb, int& ib, bool desc) {
    if (rgt512(va, ia, vb, ib) != desc) {
        float tv = va; va = vb; vb = tv;
        int ti = ia; ia = ib; ib = ti;
    }
}
__device__ __forceinline__ void merge32_512(float& v, int& id, int lane, bool desc) {
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, st);
        const int   oi = __shfl_xor_sync(0xffffffffu, id, st);
        const bool hi = (lane & st) != 0;
        if (rgt512(ov, oi, v, id) == (desc != hi)) { v = ov; id = oi; }
    }
}
__device__ __forceinline__ void sort32_512(float& v, int& id, int lane, bool desc) {
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool dir = ((lane & sz) == 0) ? desc : !desc;
#pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, st);
            const int   oi = __shfl_xor_sync(0xffffffffu, id, st);
            const bool hi = (lane & st) != 0;
            if (rgt512(ov, oi, v, id) == (dir != hi)) { v = ov; id = oi; }
        }
    }
}

/// 3-sync warp-bitonic top-16 router for n_expert <= 512 (0-ULP bit-exact with router_kernel).
__global__ void __launch_bounds__(256)
    router_warpbitonic_512_k(const float* __restrict__ logits, const float* __restrict__ bias,
                             int* __restrict__ ids, float* __restrict__ weights, int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float s_v[128];
    __shared__ int   s_i[128];
    __shared__ float s_v2[64];
    __shared__ int   s_i2[64];
    __shared__ float s_p[512];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lg = logits + (long long) row * n_expert;

    const int e0 = warp * 64 + lane;
    const int e1 = warp * 64 + 32 + lane;
    float v0 = -INFINITY, v1 = -INFINITY;
    int i0 = 0x7fffffff, i1 = 0x7fffffff;
    if (e0 < n_expert) {
        const float p = 1.0f / (1.0f + expf(-lg[e0]));
        s_p[e0] = p;
        v0 = p + (bias != nullptr ? bias[e0] : 0.0f);
        i0 = e0;
    }
    if (e1 < n_expert) {
        const float p = 1.0f / (1.0f + expf(-lg[e1]));
        s_p[e1] = p;
        v1 = p + (bias != nullptr ? bias[e1] : 0.0f);
        i1 = e1;
    }

    const bool warp_desc = ((warp & 1) == 0);
    sort32_512(v0, i0, lane, warp_desc);
    sort32_512(v1, i1, lane, !warp_desc);
    cswap512(v0, i0, v1, i1, warp_desc);
    merge32_512(v0, i0, lane, warp_desc);
    merge32_512(v1, i1, lane, warp_desc);

    if (warp_desc) {
        if (lane < 16) { s_v[warp * 16 + lane] = v0; s_i[warp * 16 + lane] = i0; }
    } else {
        if (lane >= 16) { s_v[warp * 16 + (31 - lane)] = v1; s_i[warp * 16 + (31 - lane)] = i1; }
    }
    __syncthreads();

    if (tid < 128) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int src = (l < 16) ? (2 * w * 16 + l) : ((2 * w + 1) * 16 + (31 - l));
        float mv = s_v[src]; int mi = s_i[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v2[w * 16 + l] = mv; s_i2[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 64) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int src = (l < 16) ? (2 * w * 16 + l) : ((2 * w + 1) * 16 + (31 - l));
        float mv = s_v2[src]; int mi = s_i2[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v[w * 16 + l] = mv; s_i[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 32) {
        const int l = tid;
        const int src = (l < 16) ? l : (16 + (31 - l));
        float mv = s_v[src]; int mi = s_i[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v2[l] = s_p[mi]; s_i2[l] = mi; }
        __syncwarp();
        if (l == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r) sum += s_v2[r];
            const float denom = fmaxf(sum, 6.103515625e-5f);
            const float sc = scale != 0.0f ? scale : 1.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r) {
                ids[(long long) row * kTopK + r] = s_i2[r];
                weights[(long long) row * kTopK + r] = s_v2[r] / denom * sc;
            }
        }
    }
}

/// Residency-prior general top-16 router (opt-in `--route-prior <lambda>`).
/// Adds `+lambda` ONLY to finite selection rank when `res_slots[e] >= 0`; output weights are strictly UNBIASED.
__global__ void __launch_bounds__(kThreads)
    router_prior_kernel(const float* logits, const float* bias, const int* res_slots, float lambda,
                        int* ids, float* weights, int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    extern __shared__ float smem[];
    float* rank = smem;
    float* prob = smem + n_expert;
    __shared__ Cand warp_best[kWarps];
    __shared__ int chosen[kTopK];

    const int row = blockIdx.x;
    const float* lg = logits + (long long) row * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += kThreads) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        prob[e] = p;
        float r = p + (bias != nullptr ? bias[e] : 0.0f);
        if (res_slots[e] >= 0 && isfinite(r)) r += lambda;
        rank[e] = r;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < kTopK; ++r) {
        Cand best{-INFINITY, 0x7fffffff};
        for (int e = threadIdx.x; e < n_expert; e += kThreads) {
            const Cand c{rank[e], e};
            if (better(c, best)) best = c;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Cand other;
            other.v = __shfl_xor_sync(0xffffffffu, best.v, o, 32);
            other.i = __shfl_xor_sync(0xffffffffu, best.i, o, 32);
            if (better(other, best)) best = other;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            Cand b = warp_best[0];
            for (int w = 1; w < kWarps; ++w)
                if (better(warp_best[w], b)) b = warp_best[w];
            chosen[r] = b.i;
            rank[b.i] = -INFINITY;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) sum += prob[chosen[r]];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float s = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < kTopK; ++r) {
            ids[(long long) row * kTopK + r] = chosen[r];
            weights[(long long) row * kTopK + r] = prob[chosen[r]] / denom * s;
        }
    }
}

/// 3-sync warp-bitonic top-16 residency-prior router for n_expert <= 512 (opt-in `--route-prior <lambda>`).
__global__ void __launch_bounds__(256)
    router_warpbitonic_512_prior_k(const float* __restrict__ logits, const float* __restrict__ bias,
                                   const int* __restrict__ res_slots, float lambda,
                                   int* __restrict__ ids, float* __restrict__ weights, int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float s_v[128];
    __shared__ int   s_i[128];
    __shared__ float s_v2[64];
    __shared__ int   s_i2[64];
    __shared__ float s_p[512];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lg = logits + (long long) row * n_expert;

    const int e0 = warp * 64 + lane;
    const int e1 = warp * 64 + 32 + lane;
    float v0 = -INFINITY, v1 = -INFINITY;
    int i0 = 0x7fffffff, i1 = 0x7fffffff;
    if (e0 < n_expert) {
        const float p = 1.0f / (1.0f + expf(-lg[e0]));
        s_p[e0] = p;
        float r = p + (bias != nullptr ? bias[e0] : 0.0f);
        if (res_slots[e0] >= 0 && isfinite(r)) r += lambda;
        v0 = r;
        i0 = e0;
    }
    if (e1 < n_expert) {
        const float p = 1.0f / (1.0f + expf(-lg[e1]));
        s_p[e1] = p;
        float r = p + (bias != nullptr ? bias[e1] : 0.0f);
        if (res_slots[e1] >= 0 && isfinite(r)) r += lambda;
        v1 = r;
        i1 = e1;
    }

    const bool warp_desc = ((warp & 1) == 0);
    sort32_512(v0, i0, lane, warp_desc);
    sort32_512(v1, i1, lane, !warp_desc);
    cswap512(v0, i0, v1, i1, warp_desc);
    merge32_512(v0, i0, lane, warp_desc);
    merge32_512(v1, i1, lane, warp_desc);

    if (warp_desc) {
        if (lane < 16) { s_v[warp * 16 + lane] = v0; s_i[warp * 16 + lane] = i0; }
    } else {
        if (lane >= 16) { s_v[warp * 16 + (31 - lane)] = v1; s_i[warp * 16 + (31 - lane)] = i1; }
    }
    __syncthreads();

    if (tid < 128) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int src = (l < 16) ? (2 * w * 16 + l) : ((2 * w + 1) * 16 + (31 - l));
        float mv = s_v[src]; int mi = s_i[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v2[w * 16 + l] = mv; s_i2[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 64) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int src = (l < 16) ? (2 * w * 16 + l) : ((2 * w + 1) * 16 + (31 - l));
        float mv = s_v2[src]; int mi = s_i2[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v[w * 16 + l] = mv; s_i[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 32) {
        const int l = tid;
        const int src = (l < 16) ? l : (16 + (31 - l));
        float mv = s_v[src]; int mi = s_i[src];
        merge32_512(mv, mi, l, true);
        if (l < 16) { s_v2[l] = s_p[mi]; s_i2[l] = mi; }
        __syncwarp();
        if (l == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r) sum += s_v2[r];
            const float denom = fmaxf(sum, 6.103515625e-5f);
            const float sc = scale != 0.0f ? scale : 1.0f;
#pragma unroll
            for (int r = 0; r < kTopK; ++r) {
                ids[(long long) row * kTopK + r] = s_i2[r];
                weights[(long long) row * kTopK + r] = s_v2[r] / denom * sc;
            }
        }
    }
}

/// Plan 3 Y1 + Y2: top-32 ranked expert IDs and scores (sigmoid + bias) per token.
__global__ void __launch_bounds__(kThreads)
    router_top32_kernel(const float* logits, const float* bias, int* ids32, float* scores32, int n_expert) {
    extern __shared__ float smem[];
    float* rank = smem;
    __shared__ Cand warp_best[kWarps];

    const int row = blockIdx.x;
    const float* lg = logits + (long long) row * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += kThreads) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        rank[e] = p + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int k_out = n_expert < 32 ? n_expert : 32;
    for (int r = 0; r < k_out; ++r) {
        Cand best{-INFINITY, 0x7fffffff};
        for (int e = threadIdx.x; e < n_expert; e += kThreads) {
            const Cand c{rank[e], e};
            if (better(c, best)) best = c;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Cand other;
            other.v = __shfl_xor_sync(0xffffffffu, best.v, o, 32);
            other.i = __shfl_xor_sync(0xffffffffu, best.i, o, 32);
            if (better(other, best)) best = other;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            Cand b = warp_best[0];
            for (int w = 1; w < kWarps; ++w)
                if (better(warp_best[w], b)) b = warp_best[w];
            ids32[(long long) row * 32 + r] = b.i;
            if (scores32 != nullptr) scores32[(long long) row * 32 + r] = b.v;
            rank[b.i] = -INFINITY;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int r = k_out; r < 32; ++r) {
            ids32[(long long) row * 32 + r] = -1;
            if (scores32 != nullptr) scores32[(long long) row * 32 + r] = -INFINITY;
        }
    }
}

}  // namespace

bool router_sigmoid_supported(int n_expert, int k) { return k == kTopK && n_expert >= k && n_expert <= kMaxExperts; }

void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || stream == nullptr || n_tok <= 0 ||
        !router_sigmoid_supported(n_expert, k))
        throw std::invalid_argument("router_sigmoid: a stream, non-null buffers, k == 16 and 16 <= n_expert <= 4096");
    if (n_expert <= 512) {
        own_launch_pdl(router_warpbitonic_512_k, dim3(static_cast<unsigned>(n_tok)), dim3(kThreads), 0,
                       static_cast<cudaStream_t>(stream), logits, bias, ids, weights, n_expert, scale);
    } else {
        const std::size_t smem = static_cast<std::size_t>(2 * n_expert) * sizeof(float);
        own_launch_pdl(router_kernel, dim3(static_cast<unsigned>(n_tok)), dim3(kThreads), smem,
                       static_cast<cudaStream_t>(stream), logits, bias, ids, weights, n_expert, scale);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid: ") + cudaGetErrorString(e));
}

void router_sigmoid_prior(const float* logits, const float* bias, const std::int32_t* res_slots, float lambda,
                          std::int32_t* ids, float* weights, int n_expert, int k, int n_tok, float scale,
                          void* stream) {
    if (res_slots == nullptr || !(lambda > 0.0f)) {
        router_sigmoid(logits, bias, ids, weights, n_expert, k, n_tok, scale, stream);
        return;
    }
    if (logits == nullptr || ids == nullptr || weights == nullptr || stream == nullptr || n_tok <= 0 ||
        !router_sigmoid_supported(n_expert, k))
        throw std::invalid_argument("router_sigmoid_prior: invalid arguments");
    if (n_expert <= 512) {
        own_launch_pdl(router_warpbitonic_512_prior_k, dim3(static_cast<unsigned>(n_tok)), dim3(kThreads), 0,
                       static_cast<cudaStream_t>(stream), logits, bias, res_slots, lambda, ids, weights, n_expert,
                       scale);
    } else {
        const std::size_t smem = static_cast<std::size_t>(2 * n_expert) * sizeof(float);
        own_launch_pdl(router_prior_kernel, dim3(static_cast<unsigned>(n_tok)), dim3(kThreads), smem,
                       static_cast<cudaStream_t>(stream), logits, bias, res_slots, lambda, ids, weights, n_expert,
                       scale);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid_prior: ") + cudaGetErrorString(e));
}

void router_sigmoid_top32(const float* logits, const float* bias, std::int32_t* ids32, float* scores32,
                          int n_expert, int n_tok, void* stream) {
    if (logits == nullptr || ids32 == nullptr || stream == nullptr || n_tok <= 0 ||
        n_expert < 1 || n_expert > kMaxExperts)
        throw std::invalid_argument("router_sigmoid_top32: invalid arguments");
    const std::size_t smem = static_cast<std::size_t>(n_expert) * sizeof(float);
    router_top32_kernel<<<dim3(static_cast<unsigned>(n_tok)), dim3(kThreads), smem,
                          static_cast<cudaStream_t>(stream)>>>(logits, bias, ids32, scores32, n_expert);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid_top32: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash::own
