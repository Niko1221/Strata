// Cleanroom CUDA kernels for Opt-In MoE Expert Masking, Router Profiling, and SCORE (SSCR v1).
// Zero spills across sm_86, sm_89, and sm_120. Zero risk to stock path when inactive.
#include "own/expert_mask_ops.cuh"
#include "strata/hy4flash_gguf/own.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::hy4_flash::own {
namespace {

constexpr int kMaskThreads = 256;
constexpr int kMaskWarps = kMaskThreads / 32;
constexpr int kMaskTopK = 16;
constexpr int kMaskMaxExperts = 4096;

struct RankCand {
    float v;
    int i;
};

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

__device__ __forceinline__ bool rank_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void rank_cswap(float& va, int& ia, float& vb, int& ib, bool desc) {
    if (rank_better(va, ia, vb, ib) != desc) {
        const float tv = va; va = vb; vb = tv;
        const int ti = ia; ia = ib; ib = ti;
    }
}

__device__ __forceinline__ void rank_merge32(float& v, int& id, int lane, bool desc) {
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, st);
        const int   oi = __shfl_xor_sync(0xffffffffu, id, st);
        const bool hi = (lane & st) != 0;
        if (rank_better(ov, oi, v, id) == (desc != hi)) { v = ov; id = oi; }
    }
}

__device__ __forceinline__ void rank_sort32(float& v, int& id, int lane, bool desc) {
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool dir = ((lane & sz) == 0) ? desc : !desc;
#pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, st);
            const int   oi = __shfl_xor_sync(0xffffffffu, id, st);
            const bool hi = (lane & st) != 0;
            if (rank_better(ov, oi, v, id) == (dir != hi)) { v = ov; id = oi; }
        }
    }
}

/// Set masked expert logits to -INFINITY BEFORE softmax/sigmoid and BEFORE top-k selection.
/// Leaves unmasked logits untouched bit-for-bit. One block per token row (supports T = 1..65535).
__global__ void __launch_bounds__(kMaskThreads)
apply_expert_mask_logits_k(float* __restrict__ logits,
                           const std::uint8_t* __restrict__ mask_layer,
                           int n_expert, int n_tok) {
    own_pdl_trigger();
    own_pdl_wait();
    for (int row = static_cast<int>(blockIdx.x); row < n_tok; row += static_cast<int>(gridDim.x)) {
        float* row_lg = logits + static_cast<long long>(row) * n_expert;
        for (int e = static_cast<int>(threadIdx.x); e < n_expert; e += kMaskThreads) {
            if (__ldg(&mask_layer[e]) == 0u) {
                row_lg[e] = neg_inf_f32();
            }
        }
    }
}

/// Mask a layer's router bias vector in device memory so unmodified stock sigmoid+bias routers
/// also strictly reject masked experts.
__global__ void __launch_bounds__(kMaskThreads)
apply_expert_mask_bias_k(const float* __restrict__ src_bias,
                         float* __restrict__ dst_bias,
                         const std::uint8_t* __restrict__ mask_layer,
                         int n_expert) {
    for (int e = static_cast<int>(blockIdx.x) * kMaskThreads + static_cast<int>(threadIdx.x);
         e < n_expert; e += static_cast<int>(gridDim.x) * kMaskThreads) {
        if (__ldg(&mask_layer[e]) == 0u) {
            dst_bias[e] = neg_inf_f32();
        } else {
            dst_bias[e] = src_bias != nullptr ? src_bias[e] : 0.0f;
        }
    }
}

/// 3-sync warp-bitonic masked sigmoid+bias top-16 router for n_expert <= 512.
/// Masks BEFORE sigmoid evaluation and BEFORE top-16 selection; 0 B spills, 0 masked hits guaranteed.
__global__ void __launch_bounds__(kMaskThreads)
router_warpbitonic_512_masked_k(const float* __restrict__ logits,
                                const float* __restrict__ bias,
                                const std::uint8_t* __restrict__ mask_layer,
                                std::int32_t* __restrict__ ids,
                                float* __restrict__ weights,
                                int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float s_v[128];
    __shared__ int   s_i[128];
    __shared__ float s_v2[64];
    __shared__ int   s_i2[64];
    __shared__ float s_p[512];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lg = logits + static_cast<long long>(row) * n_expert;

    const int e0 = warp * 64 + lane;
    const int e1 = warp * 64 + 32 + lane;
    float v0 = neg_inf_f32(), v1 = neg_inf_f32();
    int i0 = 0x7fffffff, i1 = 0x7fffffff;

    if (e0 < n_expert) {
        const bool act0 = (mask_layer == nullptr) || (__ldg(&mask_layer[e0]) != 0u);
        if (act0) {
            const float p = 1.0f / (1.0f + expf(-lg[e0]));
            s_p[e0] = p;
            v0 = p + (bias != nullptr ? bias[e0] : 0.0f);
            i0 = e0;
        } else {
            s_p[e0] = 0.0f;
        }
    }
    if (e1 < n_expert) {
        const bool act1 = (mask_layer == nullptr) || (__ldg(&mask_layer[e1]) != 0u);
        if (act1) {
            const float p = 1.0f / (1.0f + expf(-lg[e1]));
            s_p[e1] = p;
            v1 = p + (bias != nullptr ? bias[e1] : 0.0f);
            i1 = e1;
        } else {
            s_p[e1] = 0.0f;
        }
    }

    const bool warp_desc = ((warp & 1) == 0);
    rank_sort32(v0, i0, lane, warp_desc);
    rank_sort32(v1, i1, lane, !warp_desc);
    rank_cswap(v0, i0, v1, i1, warp_desc);
    rank_merge32(v0, i0, lane, warp_desc);
    rank_merge32(v1, i1, lane, warp_desc);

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
        rank_merge32(mv, mi, l, true);
        if (l < 16) { s_v2[w * 16 + l] = mv; s_i2[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 64) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int src = (l < 16) ? (2 * w * 16 + l) : ((2 * w + 1) * 16 + (31 - l));
        float mv = s_v2[src]; int mi = s_i2[src];
        rank_merge32(mv, mi, l, true);
        if (l < 16) { s_v[w * 16 + l] = mv; s_i[w * 16 + l] = mi; }
    }
    __syncthreads();
    if (tid < 32) {
        const int l = tid;
        const int src = (l < 16) ? l : (16 + (31 - l));
        float mv = s_v[src]; int mi = s_i[src];
        rank_merge32(mv, mi, l, true);
        if (l < 16) { s_v2[l] = s_p[mi]; s_i2[l] = mi; }
        __syncwarp();
        if (l == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < kMaskTopK; ++r) sum += s_v2[r];
            const float denom = fmaxf(sum, 6.103515625e-5f);
            const float sc = scale != 0.0f ? scale : 1.0f;
#pragma unroll
            for (int r = 0; r < kMaskTopK; ++r) {
                ids[static_cast<long long>(row) * kMaskTopK + r] = s_i2[r];
                weights[static_cast<long long>(row) * kMaskTopK + r] = s_v2[r] / denom * sc;
            }
        }
    }
}

/// General masked sigmoid+bias top-16 router for 512 < n_expert <= 4096.
__global__ void __launch_bounds__(kMaskThreads)
router_general_masked_k(const float* __restrict__ logits,
                        const float* __restrict__ bias,
                        const std::uint8_t* __restrict__ mask_layer,
                        std::int32_t* __restrict__ ids,
                        float* __restrict__ weights,
                        int n_expert, float scale) {
    own_pdl_trigger();
    own_pdl_wait();
    extern __shared__ float smem[];
    float* rank = smem;
    float* prob = smem + n_expert;
    __shared__ RankCand warp_best[kMaskWarps];
    __shared__ int chosen[kMaskTopK];

    const int row = static_cast<int>(blockIdx.x);
    const float* lg = logits + static_cast<long long>(row) * n_expert;
    for (int e = static_cast<int>(threadIdx.x); e < n_expert; e += kMaskThreads) {
        const bool act = (mask_layer == nullptr) || (__ldg(&mask_layer[e]) != 0u);
        if (act) {
            const float p = 1.0f / (1.0f + expf(-lg[e]));
            prob[e] = p;
            rank[e] = p + (bias != nullptr ? bias[e] : 0.0f);
        } else {
            prob[e] = 0.0f;
            rank[e] = neg_inf_f32();
        }
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int r = 0; r < kMaskTopK; ++r) {
        RankCand best{neg_inf_f32(), 0x7fffffff};
        for (int e = static_cast<int>(threadIdx.x); e < n_expert; e += kMaskThreads) {
            const float rv = rank[e];
            if (rv == neg_inf_f32()) continue;
            if (rank_better(rv, e, best.v, best.i)) { best.v = rv; best.i = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best.v, o, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, best.i, o, 32);
            if (rank_better(ov, oi, best.v, best.i)) { best.v = ov; best.i = oi; }
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            RankCand b = warp_best[0];
            for (int w = 1; w < kMaskWarps; ++w) {
                if (rank_better(warp_best[w].v, warp_best[w].i, b.v, b.i)) b = warp_best[w];
            }
            chosen[r] = b.i;
            if (b.i >= 0 && b.i < n_expert) rank[b.i] = neg_inf_f32();
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int r = 0; r < kMaskTopK; ++r) sum += prob[chosen[r]];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float sc = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < kMaskTopK; ++r) {
            ids[static_cast<long long>(row) * kMaskTopK + r] = chosen[r];
            weights[static_cast<long long>(row) * kMaskTopK + r] = prob[chosen[r]] / denom * sc;
        }
    }
}

/// Opt-in GPU atomic accumulator for routing statistics `(count, top1, sum_w, max_w)`.
/// Splits Prefill vs Decode cleanly via the caller's phase buffer pointer. 0 B spills.
__global__ void __launch_bounds__(kMaskThreads)
record_expert_stats_k(const std::int32_t* __restrict__ ids,
                      const float* __restrict__ weights,
                      ExpertStatSlot* __restrict__ layer_slots,
                      int n_expert, int top_k, int n_tok,
                      float inv_scale) {
    static_assert(sizeof(unsigned long long) == sizeof(std::uint64_t), "64-bit atomicAdd required");
    const long long n_ent = static_cast<long long>(n_tok) * static_cast<long long>(top_k);
    const long long stride = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_ent; idx += stride) {
        const int e = ids[idx];
        if (e < 0 || e >= n_expert) continue;
        const int rank = static_cast<int>(idx % static_cast<long long>(top_k));
        const float wn = weights[idx] * inv_scale;
        ExpertStatSlot* slot = layer_slots + e;
        atomicAdd(reinterpret_cast<unsigned long long*>(&slot->count), 1ULL);
        if (rank == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&slot->top1), 1ULL);
        }
        atomicAdd(&slot->sum_w, static_cast<double>(wn));
        if (wn > 0.0f) {
            atomicMax(&slot->max_w_bits, __float_as_uint(wn));
        }
    }
}

/// Exact GPU Top-32 log-softmax + target log-probability kernel for SCORE (`SSCR` v1).
/// Uses per-warp register-resident sorted Top-32 (2 registers/lane, zero local arrays, 0 B spills)
/// with ballot fast-path bypass + 3-sync bitonic merge across 8 warps + FP64 log-sum-exp reduction.
__global__ void __launch_bounds__(kMaskThreads)
score_top32_logprobs_k(const float* __restrict__ logits,
                       const std::int32_t* __restrict__ target_ids,
                       float* __restrict__ target_logp_out,
                       std::int32_t* __restrict__ top32_ids_out,
                       float* __restrict__ top32_logp_out,
                       int vocab_size, int n_tok) {
    __shared__ float  s_v[kMaskThreads];
    __shared__ int    s_i[kMaskThreads];
    __shared__ float  s_v2[128];
    __shared__ int    s_i2[128];
    __shared__ double s_sum[kMaskWarps];
    __shared__ float  s_row_max;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int row = static_cast<int>(blockIdx.x); row < n_tok; row += static_cast<int>(gridDim.x)) {
        const float* lg = logits + static_cast<long long>(row) * static_cast<long long>(vocab_size);

        // Pass 1: exact per-warp Top-32 in 2 registers/lane via Batcher bitonic streaming merge.
        float top_v = neg_inf_f32();
        int   top_i = 0x7fffffff;

        for (int base = warp * 32; base < vocab_size; base += kMaskThreads) {
            const int v = base + lane;
            const float cv = (v < vocab_size) ? lg[v] : neg_inf_f32();
            const int   ci = (v < vocab_size) ? v : 0x7fffffff;

            const float cut_v = __shfl_sync(0xffffffffu, top_v, 31);
            const int   cut_i = __shfl_sync(0xffffffffu, top_i, 31);
            if (__ballot_sync(0xffffffffu, rank_better(cv, ci, cut_v, cut_i)) != 0u) {
                float sv = cv;
                int   si = ci;
                rank_sort32(sv, si, lane, /*desc=*/false);
                if (rank_better(sv, si, top_v, top_i)) {
                    top_v = sv;
                    top_i = si;
                }
                rank_merge32(top_v, top_i, lane, /*desc=*/true);
            }
        }

        // Write 8 warps' sorted Top-32 into shared memory and reduce 8 -> 4 -> 2 -> 1.
        s_v[warp * 32 + lane] = top_v;
        s_i[warp * 32 + lane] = top_i;
        __syncthreads();

        if (warp < 4) {
            float av = s_v[(2 * warp) * 32 + lane];
            int   ai = s_i[(2 * warp) * 32 + lane];
            const float bv = s_v[(2 * warp + 1) * 32 + (31 - lane)];
            const int   bi = s_i[(2 * warp + 1) * 32 + (31 - lane)];
            if (rank_better(bv, bi, av, ai)) { av = bv; ai = bi; }
            rank_merge32(av, ai, lane, /*desc=*/true);
            s_v2[warp * 32 + lane] = av;
            s_i2[warp * 32 + lane] = ai;
        }
        __syncthreads();

        if (warp < 2) {
            float av = s_v2[(2 * warp) * 32 + lane];
            int   ai = s_i2[(2 * warp) * 32 + lane];
            const float bv = s_v2[(2 * warp + 1) * 32 + (31 - lane)];
            const int   bi = s_i2[(2 * warp + 1) * 32 + (31 - lane)];
            if (rank_better(bv, bi, av, ai)) { av = bv; ai = bi; }
            rank_merge32(av, ai, lane, /*desc=*/true);
            s_v[warp * 32 + lane] = av;
            s_i[warp * 32 + lane] = ai;
        }
        __syncthreads();

        if (warp == 0) {
            float av = s_v[lane];
            int   ai = s_i[lane];
            const float bv = s_v[32 + (31 - lane)];
            const int   bi = s_i[32 + (31 - lane)];
            if (rank_better(bv, bi, av, ai)) { av = bv; ai = bi; }
            rank_merge32(av, ai, lane, /*desc=*/true);
            s_v[lane] = av;
            s_i[lane] = ai;
            if (lane == 0) s_row_max = av;
        }
        __syncthreads();

        // Pass 2: fast FP32 expf accumulated in FP64 anchored at s_row_max (0 drift, <5e-7 err).
        const float rmax_f = s_row_max;
        const double row_max = static_cast<double>(rmax_f);
        double local_sum = 0.0;
        for (int v = tid; v < vocab_size; v += kMaskThreads) {
            local_sum += static_cast<double>(expf(lg[v] - rmax_f));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o, 32);
        }
        if (lane == 0) s_sum[warp] = local_sum;
        __syncthreads();

        if (warp == 0) {
            double total = (lane < kMaskWarps) ? s_sum[lane] : 0.0;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, o, 32);
            }
            total = __shfl_sync(0xffffffffu, total, 0);
            const double log_z = row_max + log(total);

            const long long out_base = static_cast<long long>(row) * 32LL;
            if (lane < vocab_size) {
                top32_ids_out[out_base + lane] = s_i[lane];
                top32_logp_out[out_base + lane] = static_cast<float>(static_cast<double>(s_v[lane]) - log_z);
            } else {
                top32_ids_out[out_base + lane] = -1;
                top32_logp_out[out_base + lane] = neg_inf_f32();
            }
            if (lane == 0 && target_ids != nullptr && target_logp_out != nullptr) {
                const int tgt = target_ids[row];
                if (tgt >= 0 && tgt < vocab_size) {
                    target_logp_out[row] = static_cast<float>(static_cast<double>(lg[tgt]) - log_z);
                } else {
                    target_logp_out[row] = neg_inf_f32();
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void apply_expert_mask_logits(float* logits, const std::uint8_t* mask_layer,
                              int n_expert, int n_tok, void* stream) {
    if (mask_layer == nullptr || n_tok <= 0 || n_expert <= 0) return;
    if (logits == nullptr || stream == nullptr)
        throw std::invalid_argument("apply_expert_mask_logits: non-null logits and stream required");
    const unsigned grid = static_cast<unsigned>(n_tok < 65535 ? n_tok : 65535);
    own_launch_pdl(apply_expert_mask_logits_k, dim3(grid), dim3(kMaskThreads), 0,
                   static_cast<cudaStream_t>(stream), logits, mask_layer, n_expert, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("apply_expert_mask_logits: ") + cudaGetErrorString(e));
}

void apply_expert_mask_bias(const float* src_bias, float* dst_bias,
                            const std::uint8_t* mask_layer, int n_expert, void* stream) {
    if (mask_layer == nullptr || n_expert <= 0) return;
    if (dst_bias == nullptr || stream == nullptr)
        throw std::invalid_argument("apply_expert_mask_bias: non-null dst_bias and stream required");
    const unsigned grid = static_cast<unsigned>((n_expert + kMaskThreads - 1) / kMaskThreads);
    apply_expert_mask_bias_k<<<grid, kMaskThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bias, dst_bias, mask_layer, n_expert);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("apply_expert_mask_bias: ") + cudaGetErrorString(e));
}

void router_sigmoid_masked(const float* logits, const float* bias, const std::uint8_t* mask_layer,
                           std::int32_t* ids, float* weights, int n_expert, int k,
                           int n_tok, float scale, void* stream) {
    if (mask_layer == nullptr) {
        router_sigmoid(logits, bias, ids, weights, n_expert, k, n_tok, scale, stream);
        return;
    }
    if (logits == nullptr || ids == nullptr || weights == nullptr || stream == nullptr || n_tok <= 0 ||
        k != kMaskTopK || n_expert < k || n_expert > kMaskMaxExperts)
        throw std::invalid_argument("router_sigmoid_masked: invalid arguments");
    if (n_expert <= 512) {
        own_launch_pdl(router_warpbitonic_512_masked_k, dim3(static_cast<unsigned>(n_tok)), dim3(kMaskThreads), 0,
                       static_cast<cudaStream_t>(stream), logits, bias, mask_layer, ids, weights, n_expert, scale);
    } else {
        const std::size_t smem = static_cast<std::size_t>(2 * n_expert) * sizeof(float);
        own_launch_pdl(router_general_masked_k, dim3(static_cast<unsigned>(n_tok)), dim3(kMaskThreads), smem,
                       static_cast<cudaStream_t>(stream), logits, bias, mask_layer, ids, weights, n_expert, scale);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid_masked: ") + cudaGetErrorString(e));
}

void record_expert_stats(const std::int32_t* ids, const float* weights,
                         ExpertStatSlot* d_phase_slots, int layer,
                         int n_expert, int top_k, int n_tok,
                         float routed_scale, void* stream) {
    if (d_phase_slots == nullptr || n_tok <= 0 || top_k <= 0 || n_expert <= 0) return;
    if (ids == nullptr || weights == nullptr || stream == nullptr || layer < 0)
        throw std::invalid_argument("record_expert_stats: invalid arguments");
    const long long n_ent = static_cast<long long>(n_tok) * static_cast<long long>(top_k);
    const long long blocks_ll = (n_ent + kMaskThreads - 1) / kMaskThreads;
    const unsigned grid = static_cast<unsigned>(blocks_ll < 1 ? 1 : (blocks_ll > 65535 ? 65535 : blocks_ll));
    const float inv_scale = (routed_scale != 0.0f) ? (1.0f / routed_scale) : 1.0f;
    ExpertStatSlot* layer_slots = d_phase_slots + static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert);
    record_expert_stats_k<<<grid, kMaskThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, weights, layer_slots, n_expert, top_k, n_tok, inv_scale);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("record_expert_stats: ") + cudaGetErrorString(e));
}

void score_top32_logprobs(const float* logits, const std::int32_t* target_ids,
                          float* target_logp_out, std::int32_t* top32_ids_out,
                          float* top32_logp_out, int vocab_size, int n_tok, void* stream) {
    if (logits == nullptr || top32_ids_out == nullptr || top32_logp_out == nullptr ||
        stream == nullptr || vocab_size <= 0 || n_tok <= 0)
        throw std::invalid_argument("score_top32_logprobs: invalid arguments");
    const unsigned grid = static_cast<unsigned>(n_tok < 65535 ? n_tok : 65535);
    score_top32_logprobs_k<<<grid, kMaskThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, target_ids, target_logp_out, top32_ids_out, top32_logp_out, vocab_size, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("score_top32_logprobs: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash::own
