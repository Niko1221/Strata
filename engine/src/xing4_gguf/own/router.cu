// Xing4.0 router: sigmoid gate + selection bias, top-16. Clean-room, from the model's definition (see own.hpp).
#include "strata/xing4_gguf/own.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::xing4_0::own {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxTopK = 16;  // shared-memory cap; the selected count k is now a kernel argument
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
    router_kernel(const float* logits, const float* bias, int* ids, float* weights, int n_expert, int k,
                  float scale) {
    extern __shared__ float smem[];
    float* rank = smem;
    float* prob = smem + n_expert;
    __shared__ Cand warp_best[kWarps];
    __shared__ int chosen[kMaxTopK];

    const int row = blockIdx.x;
    const float* lg = logits + (long long) row * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += kThreads) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        prob[e] = p;
        rank[e] = p + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < k; ++r) {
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
        for (int r = 0; r < k; ++r) sum += prob[chosen[r]];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float s = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < k; ++r) {
            ids[(long long) row * k + r] = chosen[r];
            weights[(long long) row * k + r] = prob[chosen[r]] / denom * s;
        }
    }
}

}  // namespace

bool router_sigmoid_supported(int n_expert, int k) {
    return k >= 1 && k <= kMaxTopK && n_expert >= k && n_expert <= kMaxExperts;
}

void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || stream == nullptr || n_tok <= 0 ||
        !router_sigmoid_supported(n_expert, k))
        throw std::invalid_argument(
            "router_sigmoid: a stream, non-null buffers, 1 <= k <= 16 and k <= n_expert <= 4096");
    const std::size_t smem = static_cast<std::size_t>(2 * n_expert) * sizeof(float);
    router_kernel<<<static_cast<unsigned>(n_tok), kThreads, smem, static_cast<cudaStream_t>(stream)>>>(
        logits, bias, ids, weights, n_expert, k, scale);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid: ") + cudaGetErrorString(e));
}

}  // namespace strata::xing4_0::own
