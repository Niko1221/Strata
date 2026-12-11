// src/kernels/cuda/coprune.cu - CUDA / HIP kernels for STRATA_COPRUNE (core-anchored window-coherent MoE pruning)
// and zero-skip MoE combine (omits reads of unwritten pruned expert rows).
#include "strata/kernels/coprune.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {

inline void check_coprune(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) coprune_window_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                            int n_tok, int k, int k_min, float w_min) {
    __shared__ int32_t s_ids[NT];
    __shared__ float   s_w[NT];
    __shared__ float   s_orig[NT];   // indexed by token t in [0, n_tok)
    __shared__ uint8_t s_drop[NT];

    const int tid = (int) threadIdx.x;
    const int n = n_tok * k;

    if (tid < n) {
        s_ids[tid] = ids[tid];
        s_w[tid] = w[tid];
    } else {
        s_ids[tid] = -1;
        s_w[tid] = 0.0f;
    }
    s_drop[tid] = 0;
    __syncthreads();

    if (tid < n_tok) {
        float s = 0.0f;
        const int base = tid * k;
        for (int r = 0; r < k; ++r) {
            const float wr = s_w[base + r];
            if (s_ids[base + r] >= 0 && isfinite(wr) && wr > 0.0f) s += wr;
        }
        s_orig[tid] = s;
    }
    __syncthreads();

    if (tid < n) {
        const int r = tid % k;
        const int32_t e = s_ids[tid];
        if (e >= 0 && r >= k_min) {
            bool in_core = false;
            for (int t = 0; t < n_tok && !in_core; ++t) {
                const int base = t * k;
                for (int cr = 0; cr < k_min; ++cr) {
                    if (s_ids[base + cr] == e) { in_core = true; break; }
                }
            }
            if (!in_core) {
                float u = 0.0f;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == e) {
                        const float st = s_orig[j / k];
                        const float wj = s_w[j];
                        if (st > 0.0f && isfinite(wj) && wj > 0.0f) u += wj / st;
                    }
                }
                if (u < w_min) s_drop[tid] = 1;
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        const int base = tid * k;
        bool any_drop = false;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const int i = base + r;
            if (s_drop[i]) {
                any_drop = true;
                ids[i] = -1;
                w[i] = 0.0f;
            } else if (s_ids[i] >= 0 && isfinite(s_w[i]) && s_w[i] > 0.0f) {
                kept_sum += s_w[i];
            }
        }
        if (any_drop && kept_sum > 0.0f && s_orig[tid] > 0.0f) {
            const float scale = s_orig[tid] / kept_sum;
            for (int r = 0; r < k; ++r) {
                const int i = base + r;
                if (!s_drop[i] && s_ids[i] >= 0) w[i] = s_w[i] * scale;
            }
        }
    }
}

__global__ void combine_skip_zero_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                         const float* __restrict__ shared, float* __restrict__ output,
                                         int64_t n_embd, int k) {
    const int64_t tk = (int64_t) blockIdx.y;
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    const float* p_row = parts + tk * (int64_t) k * n_embd;
    const float* w_row = weights + tk * (int64_t) k;
    float sum = 0.0f;
    for (int e = 0; e < k; ++e) {
        const float we = w_row[e];
        if (we != 0.0f) sum += p_row[(int64_t) e * n_embd + col] * we;
    }
    if (shared != nullptr) sum += shared[tk * n_embd + col];
    output[tk * n_embd + col] = sum;
}

}  // namespace

void coprune_window(int32_t* ids, float* weights, int n_tok, int k, const CoPruneConfig& cfg, void* stream) {
    if (!cfg.enabled || n_tok <= 1 || k <= 1 || k > 16 || cfg.k_min <= 0 || cfg.k_min >= k) return;
    const int n = n_tok * k;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (n <= 128) {
        coprune_window_kernel<128><<<1, 128, 0, st>>>(ids, weights, n_tok, k, cfg.k_min, cfg.w_min);
    } else if (n <= 1024) {
        coprune_window_kernel<1024><<<1, 1024, 0, st>>>(ids, weights, n_tok, k, cfg.k_min, cfg.w_min);
    } else {
        std::fprintf(stderr, "coprune_window: %d entries exceeds limit 1024\n", n);
        std::exit(1);
    }
    check_coprune("coprune_window");
}

void native_moe_combine_multi_skip_zero(const float* parts, const float* weights, const float* shared, float* output,
                                        int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 16 || n_tok < 1)
        throw std::invalid_argument("native_moe_combine_multi_skip_zero: invalid arguments");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((n_embd + 255) / 256), static_cast<unsigned>(n_tok));
    combine_skip_zero_kernel<<<grid, dim3(256), 0, st>>>(parts, weights, shared, output, n_embd, (int) k);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

}  // namespace strata::kernels
