// src/kernels/cuda/echoroute.cu - STRATA_ECHOROUTE (opt-in, changes the output): core-protected causal working-set
// and residency-aware routing in MoE verify windows.  Portable across CUDA (sm_60..sm_120) and HIP (ROCm).
#include "strata/kernels/echoroute.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

__device__ __forceinline__ int wsum_i(int v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// Single 32-lane warp processes all n_tok tokens of one layer strictly causally in registers.
// kPerLane = 8 for NE = 256; kPerLane = 16 for NE = 512.
template <int kPerLane>
__global__ void echoroute_window_k(const float* __restrict__ logits, const int32_t* __restrict__ res,
                                   float* __restrict__ state, float* __restrict__ hist,
                                   int32_t* __restrict__ ids, float* __restrict__ weights,
                                   int n_tok, int k, float gamma, float g_res, float alpha,
                                   int k_core, int w_cap, int res_gate, int max_decay) {
    constexpr int kNE = 32 * kPerLane;
    const int lane = threadIdx.x;

    float st[kPerLane];
    int32_t rv[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        st[i] = state[e];
        rv[i] = (res != nullptr) ? res[e] : 0;
    }

    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * kNE;
        int32_t* id_row = ids + (size_t) t * k;
        float* w_row = weights + (size_t) t * k;
        float* hist_row = hist != nullptr ? (hist + (size_t) t * kNE) : nullptr;

        float raw[kPerLane];
        float p[kPerLane];
        float sc[kPerLane];
        unsigned int ok_mask = 0u;
        int pos_inf = 0;
        int n_fin = 0;
        float mx = -FLT_MAX;
        float sum_lg = 0.0f;

#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const float v = lg[lane + 32 * i];
            raw[i] = v;
            if (isinf(v) && v > 0.0f) pos_inf = 1;
            if (isfinite(v) && v > -FLT_MAX) {
                ok_mask |= (1u << i);
                if (v > mx) mx = v;
                sum_lg += v;
                ++n_fin;
            }
        }
        pos_inf = wsum_i(pos_inf);
        n_fin = wsum_i(n_fin);
        mx = wmax(mx);
        sum_lg = wsum(sum_lg);

        if (pos_inf > 0 || n_fin < k || !isfinite(mx)) {
            if (hist_row != nullptr) {
#pragma unroll
                for (int i = 0; i < kPerLane; ++i) hist_row[lane + 32 * i] = st[i];
            }
            continue;
        }

        const float mean = sum_lg / (float) n_fin;
        float var_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if ((ok_mask >> i) & 1u) {
                const float d = raw[i] - mean;
                var_sum += d * d;
                p[i] = expf(raw[i] - mx);
            } else {
                p[i] = 0.0f;
            }
        }
        var_sum = wsum(var_sum);
        float sigma = sqrtf(var_sum > 0.0f ? (var_sum / (float) n_fin) : 0.0f);
        sigma = fminf(fmaxf(sigma, 0.05f), 10.0f);

#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if ((ok_mask >> i) & 1u) {
                const float rb = (res != nullptr && rv[i] >= 0) ? g_res : 0.0f;
                sc[i] = raw[i] + sigma * (gamma * st[i] + rb);
            } else {
                sc[i] = -FLT_MAX;
            }
        }

        unsigned int used_mask = 0u;
        int sel_id = -1;
        float sel_p = 0.0f;
        float sel_sum = 0.0f;
        int sel_n = 0;

        // Phase A: core ranks [0, k_core) strictly unbiased.
        for (int rank = 0; rank < k_core; ++rank) {
            float best = -FLT_MAX, bp = 0.0f;
            int be = 1 << 30;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                if (((ok_mask & ~used_mask) >> i) & 1u) {
                    if (raw[i] > best) {
                        best = raw[i];
                        be = lane + 32 * i;
                        bp = p[i];
                    }
                }
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
                const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
                const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
                if (ob > best || (ob == best && oe < be)) {
                    best = ob;
                    be = oe;
                    bp = op;
                }
            }
            if (be >= kNE) break;
            if ((be & 31) == lane) used_mask |= (1u << (be >> 5));
            if (lane == rank) {
                sel_id = be;
                sel_p = bp;
            }
            sel_sum += bp;
            ++sel_n;
        }

        // Phase B: tail ranks [k_core, k) with echo + residency bias.
        for (int rank = k_core; rank < k && sel_n == rank; ++rank) {
            float best = -FLT_MAX, bp = 0.0f;
            int be = 1 << 30;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                if (((ok_mask & ~used_mask) >> i) & 1u) {
                    if (sc[i] > best) {
                        best = sc[i];
                        be = lane + 32 * i;
                        bp = p[i];
                    }
                }
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
                const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
                const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
                if (ob > best || (ob == best && oe < be)) {
                    best = ob;
                    be = oe;
                    bp = op;
                }
            }
            if (be >= kNE) break;
            if ((be & 31) == lane) used_mask |= (1u << (be >> 5));
            if (lane == rank) {
                sel_id = be;
                sel_p = bp;
            }
            sel_sum += bp;
            ++sel_n;
        }

        if (sel_n != k || !isfinite(sel_sum) || !(sel_sum > 0.0f)) {
            if (hist_row != nullptr) {
#pragma unroll
                for (int i = 0; i < kPerLane; ++i) hist_row[lane + 32 * i] = st[i];
            }
            continue;
        }

        if (lane < k) {
            id_row[lane] = sel_id;
            w_row[lane] = sel_p / sel_sum;
        }

        // Strictly causal state update with bounded support |supp(state)| <= w_cap.
        int local_active = 0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            float v = st[i] * alpha;
            if (v < 1e-6f) v = 0.0f;
            if ((used_mask >> i) & 1u) {
                if (!res_gate || res == nullptr || rv[i] >= 0) {
                    v = max_decay ? fmaxf(v, 1.0f) : (v + 1.0f);
                }
            }
            st[i] = v;
            if (v > 0.0f) ++local_active;
        }

        if (w_cap > 0 && w_cap < kNE) {
            int active = wsum_i(local_active);
            while (active > w_cap) {
                float mv = FLT_MAX;
                int me = -1;
#pragma unroll
                for (int i = 0; i < kPerLane; ++i) {
                    const float v = st[i];
                    const int e = lane + 32 * i;
                    if (v > 0.0f && (v < mv || (v == mv && e > me))) {
                        mv = v;
                        me = e;
                    }
                }
#pragma unroll
                for (int m = 16; m; m >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, mv, m, 32);
                    const int oe = __shfl_xor_sync(0xffffffffu, me, m, 32);
                    if (ov < mv || (ov == mv && oe > me)) {
                        mv = ov;
                        me = oe;
                    }
                }
                if (me < 0) break;
                if ((me & 31) == lane) st[me >> 5] = 0.0f;
                --active;
            }
        }

        if (hist_row != nullptr) {
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) hist_row[lane + 32 * i] = st[i];
        }
    }

#pragma unroll
    for (int i = 0; i < kPerLane; ++i) state[lane + 32 * i] = st[i];
}

__global__ void echoroute_commit_layers_k(float* __restrict__ state, const float* __restrict__ hist,
                                          int n_layers, int ne, int max_t, const int32_t* __restrict__ commit_dev) {
    const int l = blockIdx.x;
    if (l >= n_layers) return;
    int idx = commit_dev[1];
    if (idx < 0) idx = 0;
    if (idx >= max_t) idx = max_t - 1;
    const float* src = hist + ((size_t) l * (size_t) max_t + (size_t) idx) * (size_t) ne;
    float* dst = state + (size_t) l * (size_t) ne;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) dst[e] = src[e];
}

}  // namespace

void echoroute_window(const float* logits, const int32_t* res_layer, float* state, float* hist,
                      int32_t* ids, float* weights, int n_tok, int ne, int k,
                      const EchoRouteConfig& cfg, void* stream) {
    if (!cfg.enabled || n_tok <= 0 || k <= 0 || k > 16 || logits == nullptr || state == nullptr ||
        ids == nullptr || weights == nullptr)
        return;
    const int kc = cfg.k_core < 0 ? 0 : (cfg.k_core > k ? k : cfg.k_core);
    if (ne == 512) {
        echoroute_window_k<16><<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, res_layer, state, hist, ids, weights, n_tok, k,
            cfg.gamma, cfg.g_res, cfg.alpha, kc, cfg.w_cap, cfg.res_gate ? 1 : 0, cfg.max_decay ? 1 : 0);
    } else if (ne == 256) {
        echoroute_window_k<8><<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, res_layer, state, hist, ids, weights, n_tok, k,
            cfg.gamma, cfg.g_res, cfg.alpha, kc, cfg.w_cap, cfg.res_gate ? 1 : 0, cfg.max_decay ? 1 : 0);
    }
}

void echoroute_reset(float* state, int n_layers, int ne, void* stream) {
    if (state == nullptr || n_layers <= 0 || ne <= 0) return;
    (void) cudaMemsetAsync(state, 0, (size_t) n_layers * (size_t) ne * sizeof(float), (cudaStream_t) stream);
}

void echoroute_commit_layers(float* state, const float* hist, int n_layers, int ne, int max_t,
                             const int32_t* commit_dev, void* stream) {
    if (state == nullptr || hist == nullptr || commit_dev == nullptr || n_layers <= 0 || ne <= 0 || max_t <= 0) return;
    const int threads = ne <= 256 ? 256 : 512;
    echoroute_commit_layers_k<<<n_layers, threads, 0, (cudaStream_t) stream>>>(state, hist, n_layers, ne, max_t, commit_dev);
}

}  // namespace strata::kernels
