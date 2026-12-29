// engine/src/dsv41/ds4_sm120_ops.cu
// Cleanroom Selective Blackwell Wave 2 (sm_120a) Dispatch for DeepSeek-V4.1-Flash (`strata-dsv41`).
//
// Wires ONLY verified compatible high-ROI kernels from `strata/cuda/sm120/`:
//   1. `dsv41::attn_wo_a_grouped` (8 x [1024 x 4096], Q8_0 / Q6_K / BF16) + dense GEMVs (`wq_a`, `wq_b`, `wkv`, `wo_b`, `lm_head`).
//   2. Routed MoE `gate_up` (contiguous N=4608 or kSlack-gapped split N=2304) & `down` (5120 x 2304) for
//      IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K with O(1)-cached v2 tuning tables (`table_adapters_v2.hpp`).
//   3. Task 17 `glue_sm120.cuh` PDL RMSNorm + ResidualNorm + SwiGLU fused Q8_1 quantization.
//   4. Task 20 `allreduce_sm120.cuh` dual-Blackwell fused AllReduce (`tp::launch_allreduce`).
//   5. Task 15 `expert_overlap_sm120.cuh` (`moe::OverlappedMoe` PCIe-overlapped expert streaming, kSlack-aware + >= 8 GB/s guard).
//   6. Task 14b `prefill_sm120.cuh` (`tma_quant_gemm` Q4_K/IQ*) & `mxfp4_sm120.cuh` (opt-in MXFP4 FP4-TC prefill).
//   7. Strictly NEVER calls `dsv41::attention*` or `dsv41::index_topk` (deleted at compile time in Wave 0 Patch 6).
//
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sm120_bridge.cuh"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#if DS4_HAS_SM120_WAVE2

#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/dsv41_sm120.cuh"
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
// CUDA 13.0 added `const cudaGraphEdgeData*` parameters to three stream-capture/graph APIs.
// Provide 12.x-compatible inline overloads locally before including `expert_overlap_sm120.cuh`.
static inline cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status,
                                                   unsigned long long* id, cudaGraph_t* graph,
                                                   const cudaGraphNode_t** deps, std::size_t* numDeps) {
    return ::cudaStreamGetCaptureInfo(stream, status, id, graph, deps, nullptr, numDeps);
}
static inline cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* deps,
                                                              std::size_t numDeps, unsigned int flags) {
    return ::cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, numDeps, flags);
}
static inline cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph,
                                           const cudaGraphNode_t* deps, std::size_t numDeps,
                                           cudaGraphNodeParams* params) {
    return ::cudaGraphAddNode(node, graph, deps, nullptr, numDeps, params);
}
#endif
#include "strata/cuda/sm120/expert_overlap_sm120.cuh"
#include "strata/cuda/sm120/glue_sm120.cuh"
#include "strata/cuda/sm120/mxfp4_sm120.cuh"
#include "strata/cuda/sm120/prefill_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ds4_sm120_cb {
#include "strata/quant/strata-quant-common.h"
}

namespace strata::ds4::sm120 {

namespace {

namespace sm = strata::cuda::sm120;
namespace gg = strata::ds4::gguf;
namespace iq_ds4 = strata::ds4::gguf::iq;

constexpr int kMaxDevs = 16;
constexpr int kMaxKAct = 32768;
constexpr int kMaxM = 8;
constexpr int kMaxExperts = 8;
constexpr int kDs4Dim = 5120;
constexpr int kDs4Ff = 2304;
constexpr double kMinOverlapLinkGbps = 8.0;

struct Ptr8 {
    const std::uint8_t* p[8];
};

__global__ void store_ptr8_kernel(const std::uint8_t** dst, std::int32_t* ids, Ptr8 src) {
    const int i = threadIdx.x;
    if (i < 8) {
        dst[i] = src.p[i];
        ids[i] = i;
    }
}

__global__ void prep_moe_ptrs_kernel(const unsigned long long* __restrict__ plan_ptr, int k,
                                     size_t tr0, size_t tr1, size_t tr2,
                                     const std::uint8_t** w1_out, const std::uint8_t** w3_out,
                                     const std::uint8_t** w2_out, std::int32_t* ids_out) {
    const int i = threadIdx.x;
    if (i < k) {
        const unsigned long long base = plan_ptr[i];
        if (base != 0ull) {
            const auto* b = reinterpret_cast<const std::uint8_t*>(base);
            w1_out[i] = b + tr0;
            w3_out[i] = b + tr1;
            w2_out[i] = b + tr2;
            ids_out[i] = i;
        } else {
            w1_out[i] = nullptr;
            w3_out[i] = nullptr;
            w2_out[i] = nullptr;
            ids_out[i] = -1;
        }
    }
}

__global__ void offset_ptrs_kernel(const std::uint8_t* const* __restrict__ base_ptrs,
                                   const std::int32_t* __restrict__ ids, int k, size_t off,
                                   const std::uint8_t** __restrict__ out_ptrs) {
    const int i = threadIdx.x;
    if (i < k) {
        const bool ok = (ids == nullptr || ids[i] >= 0) && base_ptrs[i] != nullptr;
        out_ptrs[i] = ok ? (base_ptrs[i] + off) : nullptr;
    }
}

__global__ void pack_gate_up_rows_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                         const std::int32_t* __restrict__ ids, int k, int n_ff,
                                         float* __restrict__ gu_out) {
    const int e = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= k || c >= n_ff) return;
    if (ids != nullptr && ids[e] < 0) return;
    const size_t src_i = (size_t) e * (size_t) n_ff + c;
    float* dst = gu_out + (size_t) e * (size_t) (2 * n_ff);
    dst[c] = gbuf[src_i];
    dst[n_ff + c] = ubuf[src_i];
}

__device__ __forceinline__ float ds4_swiglu_exact(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}

// Clamped SwiGLU from contiguous [gate | up] layout ([k][2 * n_ff]) into h ([k][n_ff]), skipping empty ids[e] < 0.
__global__ void swiglu_fused_t1_kernel(const float* __restrict__ gu, const std::int32_t* __restrict__ ids,
                                       int k, int n_ff, float limit, float* __restrict__ h) {
    const int e = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= k || c >= n_ff || ids[e] < 0) return;
    const float* row = gu + (size_t) e * (size_t) (2 * n_ff);
    h[(size_t) e * (size_t) n_ff + c] = ds4_swiglu_exact(row[c], row[n_ff + c], limit);
}

// Clamped SwiGLU from separate gate ([k][n_ff]) and up ([k][n_ff]) buffers (kSlack-gapped blobs), skipping ids[e] < 0.
__global__ void swiglu_split_t1_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                       const std::int32_t* __restrict__ ids,
                                       int k, int n_ff, float limit, float* __restrict__ h) {
    const int e = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= k || c >= n_ff || ids[e] < 0) return;
    const size_t idx = (size_t) e * (size_t) n_ff + c;
    h[idx] = ds4_swiglu_exact(gbuf[idx], ubuf[idx], limit);
}

// ---- Task 14b Prefill Helper Kernels ----

// Gather FP32 rows x[row_idx[m]] (or contiguous x[m] when row_idx == nullptr) and quantize directly into planar ActQ81.
// Grid: (K / 32, M), Block: 32 threads (1 warp = 1 Q8_1 block of 32 floats).
__global__ void gather_quant_f32_to_q81_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ row_idx,
                                               int M, int K, std::int8_t* __restrict__ q_out,
                                               sm::Q81Meta* __restrict__ meta_out) {
    const int blk = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M || blk * 32 >= K) return;
    const int src_row = (row_idx != nullptr) ? row_idx[m] : m;
    const float v = x[(size_t) src_row * (size_t) ldx + blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int qsum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, o);
    }
    q_out[(size_t) m * (size_t) K + blk * 32 + lane] = static_cast<std::int8_t>(qi);
    if (lane == 0) {
        sm::Q81Meta md;
        md.scale = d;
        md.sum = qsum;
        meta_out[(size_t) m * (size_t) (K / 32) + blk] = md;
    }
}

// Quantize FP16 rows h16[m][0..K-1] directly into planar ActQ81.
__global__ void quant_f16_to_q81_kernel(const __half* __restrict__ xh, int ldx, int M, int K,
                                        std::int8_t* __restrict__ q_out, sm::Q81Meta* __restrict__ meta_out) {
    const int blk = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M || blk * 32 >= K) return;
    const float v = __half2float(xh[(size_t) m * (size_t) ldx + blk * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int qsum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, o);
    }
    q_out[(size_t) m * (size_t) K + blk * 32 + lane] = static_cast<std::int8_t>(qi);
    if (lane == 0) {
        sm::Q81Meta md;
        md.scale = d;
        md.sum = qsum;
        meta_out[(size_t) m * (size_t) (K / 32) + blk] = md;
    }
}

// Clamped SwiGLU -> FP16 epilogue for prefill (contiguous [M][2*n_ff] or split g[M][n_ff], u[M][n_ff]).
__global__ void prefill_swiglu_f16_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                          bool interleaved_gu, int M, int n_ff, float limit,
                                          __half* __restrict__ h16, int ldh) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= n_ff) return;
    float gv, uv;
    if (interleaved_gu) {
        const float* row = gbuf + (size_t) m * (size_t) (2 * n_ff);
        gv = row[c];
        uv = row[n_ff + c];
    } else {
        const size_t idx = (size_t) m * (size_t) n_ff + c;
        gv = gbuf[idx];
        uv = ubuf[idx];
    }
    h16[(size_t) m * (size_t) ldh + c] = __float2half_rn(ds4_swiglu_exact(gv, uv, limit));
}

// ---- Cleanroom MXFP4 GPU Repack & Activation Quantizer (`mxfp4_sm120.cuh` Task 14b) ----

__device__ __forceinline__ std::uint8_t f32_to_e2m1_nib(float v) {
    const std::uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    std::uint8_t mag = 0u;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a < 5.0f) mag = 6u;
    else mag = 7u;
    return static_cast<std::uint8_t>(sign | mag);
}

// Repack GGUF 17-byte MXFP4 blocks [N, K/32] into Blackwell TMA dual-plane layout (values [N, K/2] + grouped scales).
// Matches `sm::mxfp4::repack()` bit-for-bit, running directly on GPU in ~0.04 ms with zero host round-trip.
__global__ void repack_mxfp4_gpu_kernel(const std::uint8_t* __restrict__ blocks, int N, int K,
                                        std::uint8_t* __restrict__ values, std::uint8_t* __restrict__ scales) {
    const int per_row = K / 32;
    const int n_pad = (N + sm::gemm::MXFP4::kRowGroup - 1) / sm::gemm::MXFP4::kRowGroup * sm::gemm::MXFP4::kRowGroup;
    const int n = blockIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_pad || b >= per_row) return;
    const size_t sc_off = sm::gemm::scale_offset<sm::gemm::MXFP4>(n, b / 4, K) + static_cast<size_t>(b % 4);
    if (n >= N) {
        scales[sc_off] = 0u;
        return;
    }
    const std::uint8_t* from = blocks + (static_cast<size_t>(n) * per_row + b) * 17u;
    std::uint8_t* to = values + (static_cast<size_t>(n) * per_row + b) * 16u;
    scales[sc_off] = from[0];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        to[i] = static_cast<std::uint8_t>((from[1 + 2 * i] & 15u) | ((from[2 + 2 * i] & 15u) << 4));
        to[8 + i] = static_cast<std::uint8_t>((from[1 + 2 * i] >> 4) | (from[2 + 2 * i] & 0xF0u));
    }
}

// Quantize FP32 (row_idx gathered) or FP16 activations [M, K] into Blackwell MXFP4 dual-plane layout (values + grouped scales).
// Grid: (K / 32, ceil16(M)), Block: 32 threads (1 warp = 1 block of 32 elements).
template <bool IS_F16>
__global__ void quant_act_mxfp4_kernel(const void* __restrict__ src, int ldx, const int* __restrict__ row_idx,
                                       int M, int K, std::uint8_t* __restrict__ values,
                                       std::uint8_t* __restrict__ scales) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int per_row = K / 32;
    if (b >= per_row) return;
    const size_t sc_off = sm::gemm::scale_offset<sm::gemm::MXFP4>(m, b / 4, K) + static_cast<size_t>(b % 4);
    if (m >= M) {
        if (lane == 0) scales[sc_off] = 0u;
        return;
    }
    float v = 0.0f;
    if constexpr (IS_F16) {
        const auto* xh = static_cast<const __half*>(src);
        v = __half2float(xh[(size_t) m * (size_t) ldx + b * 32 + lane]);
    } else {
        const auto* xf = static_cast<const float*>(src);
        const int sr = (row_idx != nullptr) ? row_idx[m] : m;
        v = xf[(size_t) sr * (size_t) ldx + b * 32 + lane];
    }
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    std::uint8_t e_byte = 127u;
    float inv_s = 0.0f;
    if (amax > 0.0f && isfinite(amax)) {
        const float need = amax * (1.0f / 6.0f);
        const std::uint32_t bits = __float_as_uint(need);
        std::uint32_t e = (bits + 0x007FFFFFu) >> 23;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        e_byte = static_cast<std::uint8_t>(e);
        inv_s = __uint_as_float((254u - e) << 23);
    }
    const std::uint8_t nib = f32_to_e2m1_nib(v * inv_s);
    const std::uint8_t nib_hi = static_cast<std::uint8_t>(__shfl_down_sync(0xFFFFFFFFu, static_cast<int>(nib), 1));
    if ((lane & 1) == 0) {
        values[(size_t) m * (size_t) (K / 2) + b * 16 + (lane >> 1)] =
            static_cast<std::uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
    }
    if (lane == 0) scales[sc_off] = e_byte;
}

__global__ void store_single_ptr_kernel(const std::uint8_t** ptr_out, std::int32_t* id_out, const std::uint8_t* p) {
    if (threadIdx.x == 0) {
        ptr_out[0] = p;
        id_out[0] = 0;
    }
}

__global__ void add_vec_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                                   int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ---- O(1) Tuning Table Cache Key ----

struct TuneKey {
    std::uint8_t kind;     // 0=dense_gemv, 1=q4_gemv, 2=iq_gemv, 3=tma_quant_gemm, 4=tma_fp_gemm
    std::uint8_t qv;
    std::uint8_t pdl;
    std::uint8_t var_id;
    std::int32_t M, N, K, experts;
    bool operator==(const TuneKey& o) const noexcept {
        return kind == o.kind && qv == o.qv && pdl == o.pdl && var_id == o.var_id &&
               M == o.M && N == o.N && K == o.K && experts == o.experts;
    }
};

struct TuneKeyHash {
    std::size_t operator()(const TuneKey& k) const noexcept {
        std::size_t h = (static_cast<std::size_t>(k.kind) << 24) ^ (static_cast<std::size_t>(k.qv) << 16) ^
                        (static_cast<std::size_t>(k.pdl) << 8) ^ static_cast<std::size_t>(k.var_id);
        auto mix = [&](std::int32_t v) {
            h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(v)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.M); mix(k.N); mix(k.K); mix(k.experts);
        return h;
    }
};

struct DevState {
    std::atomic<int> init_state{0};   // 0=uninit, 1=ready, -1=disabled/unsupported
    bool is_sm120 = false;
    sm::models::Device dev{};
    sm::prefill::Books pf_books{};

    // Decode activation & MoE scratch
    std::int8_t* q8 = nullptr;
    sm::Q81Meta* meta = nullptr;
    const float* q8_src = nullptr;
    int q8_m = 0;
    int q8_k = 0;
    bool q8_valid = false;

    // Dedicated SwiGLU -> down planar Q8_1 scratch (Task 17 PDL chain inside MoE!)
    std::int8_t* h_q8 = nullptr;
    sm::Q81Meta* h_meta = nullptr;
    const float* h_q8_src = nullptr;
    int h_q8_k = 0;
    bool h_q8_valid = false;

    const std::uint8_t** wo_ptrs = nullptr;
    std::int32_t* wo_ids = nullptr;
    const std::uint8_t** w1_ptrs = nullptr;
    const std::uint8_t** w3_ptrs = nullptr;
    const std::uint8_t** w2_ptrs = nullptr;
    std::int32_t* moe_ids = nullptr;
    float* gu_tmp = nullptr;   // kMaxExperts * 4608 floats

    // Task 14b prefill dynamic scratch (grows monotonically per device)
    int pf_m_cap = 0;
    std::int8_t* pf_q8 = nullptr;
    sm::Q81Meta* pf_meta = nullptr;
    float* pf_gu = nullptr;           // [pf_m_cap, 4608]
    std::uint32_t* pf_prog = nullptr;
    size_t pf_prog_words = 0;
    const std::uint8_t** pf_wptr = nullptr;
    std::int32_t* pf_wid = nullptr;

    // Task 14b opt-in MXFP4 prefill scratch (128-byte aligned by cudaMalloc)
    int mx_m_cap = 0;
    std::uint8_t* mx_xval = nullptr;
    std::uint8_t* mx_xsc = nullptr;
    std::uint8_t* mx_wval = nullptr;  // max(4608*5120/2, 5120*2304/2) = 11.8 MB
    std::uint8_t* mx_wsc = nullptr;   // max scale plane (~370 KB)
    CUtensorMap* mx_maps = nullptr;   // 2 descriptors on device
    std::int32_t* mx_ids = nullptr;   // [1] = {0}
    std::uint32_t* mx_prog = nullptr;
    size_t mx_prog_words = 0;

    // O(1) v2 tuning table cache
    std::unordered_map<TuneKey, sm::TuningResultV2, TuneKeyHash> tune_cache;
    std::atomic<uint64_t> v2_hits{0};
    std::mutex mu;
};

DevState g_devs[kMaxDevs];

bool env_flag_on(const char* name, bool def_on) {
    const char* v = std::getenv(name);
    if (v == nullptr) return def_on;
    return std::atoi(v) != 0;
}

bool env_sm120_enabled() {
    static const bool on = env_flag_on("DS4_SM120_WAVE2", true);
    return on;
}
bool env_woa_enabled() {
    static const bool on = env_flag_on("DS4_SM120_WOA", true);
    return on;
}
bool env_dense_enabled() {
    static const bool on = env_flag_on("DS4_SM120_DENSE", true);
    return on;
}
bool env_moe_enabled() {
    static const bool on = env_flag_on("DS4_SM120_MOE", true);
    return on;
}
bool env_moe_iq_enabled() {
    static const bool on = env_flag_on("DS4_SM120_MOE_IQ", false);
    return on;
}
bool env_glue_enabled() {
    static const bool on = env_flag_on("DS4_SM120_GLUE", true);
    return on;
}
bool env_prefill_enabled() {
    // Proven 2.0x-4.6x faster across RTX PRO 6000, RTX 5090, and RTX 5080 (kSlack=0 & 8192, Q4_K/IQ2/IQ3).
    static const bool on = env_flag_on("DS4_SM120_PREFILL", true);
    return on;
}
bool env_prefill_mxfp4_enabled() {
    static const bool on = env_flag_on("DS4_SM120_PREFILL_MXFP4", false);
    return on;
}
int env_overlap_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DS4_SM120_OVERLAP");
        return v ? std::atoi(v) : 0;  // 0=off (opt-in until A/B proven), 1=on (>=8 GB/s), 2=force
    }();
    return mode;
}

bool ensure_device(int dev_id, DevState*& out) {
    if (!env_sm120_enabled() || dev_id < 0 || dev_id >= kMaxDevs) return false;
    DevState& st = g_devs[dev_id];
    const int s = st.init_state.load(std::memory_order_acquire);
    if (s == 1) {
        out = &st;
        return st.is_sm120;
    }
    if (s < 0) return false;

    std::lock_guard<std::mutex> lk(st.mu);
    if (st.init_state.load(std::memory_order_relaxed) != 0) {
        out = &st;
        return st.is_sm120;
    }

    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }
    if (maj != 12 || min != 0) {
        st.is_sm120 = false;
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    if (sm::models::init_device(&st.dev, dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    // Register all Strata public GGUF codebooks with verified units (Wave 0 Patch 5 compliant).
    std::vector<std::uint8_t> mag_iq2xxs(256 * 8), mag_iq2xs(512 * 8), mag_iq2s(1024 * 8);
    std::vector<std::uint8_t> mag_iq3xxs(256 * 4), mag_iq3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xxs[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xs[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2s[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3xxs[c * 4 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3s[c * 4 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    const bool cb_ok =
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XXS, mag_iq2xxs.data(), 256, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XS,  mag_iq2xs.data(),  512, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_S,   mag_iq2s.data(),  1024, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_XXS, mag_iq3xxs.data(), 256, 4, 0.25f)  == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_S,   mag_iq3s.data(),   512, 4, 1.0f)   == cudaSuccess &&
        sm::models::register_levels(&st.dev, ds4_sm120_cb::kvalues_iq4nl) == cudaSuccess &&
        sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ2_XXS, mag_iq2xxs.data(), 256, 8, 0.125f) == cudaSuccess &&
        sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ2_S,   mag_iq2s.data(),  1024, 8, 0.125f) == cudaSuccess &&
        sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ3_XXS, mag_iq3xxs.data(), 256, 4, 0.25f)  == cudaSuccess &&
        sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ3_S,   mag_iq3s.data(),   512, 4, 1.0f)   == cudaSuccess;

    const size_t q8_bytes = (size_t) kMaxM * kMaxKAct;
    const size_t meta_bytes = (size_t) kMaxM * (kMaxKAct / 32) * sizeof(sm::Q81Meta);
    const size_t hq_bytes = (size_t) kMaxExperts * kDs4Ff;
    const size_t hm_bytes = (size_t) kMaxExperts * (kDs4Ff / 32) * sizeof(sm::Q81Meta);
    const bool mem_ok =
        cb_ok &&
        cudaMalloc(&st.q8, q8_bytes) == cudaSuccess &&
        cudaMalloc(&st.meta, meta_bytes) == cudaSuccess &&
        cudaMalloc(&st.h_q8, hq_bytes) == cudaSuccess &&
        cudaMalloc(&st.h_meta, hm_bytes) == cudaSuccess &&
        cudaMalloc(&st.wo_ptrs, 8 * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.wo_ids, 8 * sizeof(std::int32_t)) == cudaSuccess &&
        cudaMalloc(&st.w1_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.w3_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.w2_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.moe_ids, kMaxExperts * sizeof(std::int32_t)) == cudaSuccess &&
        cudaMalloc(&st.gu_tmp, (size_t) kMaxExperts * 4608u * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&st.pf_wptr, sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.pf_wid, sizeof(std::int32_t)) == cudaSuccess;

    if (!mem_ok) {
        (void) cudaGetLastError();
        if (st.q8) cudaFree(st.q8);
        if (st.meta) cudaFree(st.meta);
        if (st.h_q8) cudaFree(st.h_q8);
        if (st.h_meta) cudaFree(st.h_meta);
        if (st.wo_ptrs) cudaFree(st.wo_ptrs);
        if (st.wo_ids) cudaFree(st.wo_ids);
        if (st.w1_ptrs) cudaFree(st.w1_ptrs);
        if (st.w3_ptrs) cudaFree(st.w3_ptrs);
        if (st.w2_ptrs) cudaFree(st.w2_ptrs);
        if (st.moe_ids) cudaFree(st.moe_ids);
        if (st.gu_tmp) cudaFree(st.gu_tmp);
        if (st.pf_wptr) cudaFree(st.pf_wptr);
        if (st.pf_wid) cudaFree(st.pf_wid);
        st.q8 = nullptr; st.meta = nullptr;
        sm::prefill::release_books(&st.pf_books);
        sm::models::release_device(&st.dev);
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    st.is_sm120 = true;
    st.init_state.store(1, std::memory_order_release);
    out = &st;
    return true;
}

inline sm::TuningResultV2 find_tier_tuning_uncached(const sm::Card& card, const sm::TuningQueryV2& q) {
    if (card.tier == sm::Tier::BW_BIG) return sm::find_bw_big_tuning_v2(q);
    if (card.tier == sm::Tier::BW_MID) return sm::find_bw_mid_tuning_v2(q);
    return sm::find_bw_small_tuning_v2(q);
}

inline sm::TuningResultV2 find_tier_tuning_cached(DevState& st, std::uint8_t kind, const char* kname,
                                                  sm::QuantV2 qv, int M, int N, int K, bool pdl, int experts,
                                                  std::uint8_t var_id, std::string_view variant) {
    const TuneKey key{kind, static_cast<std::uint8_t>(qv), static_cast<std::uint8_t>(pdl ? 1 : 0), var_id,
                      M, N, K, experts};
    {
        std::lock_guard<std::mutex> lk(st.mu);
        auto it = st.tune_cache.find(key);
        if (it != st.tune_cache.end()) {
            if (it->second.found()) st.v2_hits.fetch_add(1, std::memory_order_relaxed);
            return it->second;
        }
    }
    const sm::TuningResultV2 res = find_tier_tuning_uncached(
        st.dev.card, {kname, qv, M, N, K, st.dev.card.sm_count, st.dev.card.vram_gb, pdl, experts, variant});
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.tune_cache.emplace(key, res);
    }
    if (res.found()) st.v2_hits.fetch_add(1, std::memory_order_relaxed);
    return res;
}

inline bool map_dense_fmt(int gg_fmt, int gg_ktype, sm::WeightFormat& wf, sm::QuantV2& qv) {
    if (gg_fmt == gg::kFmtQ8_0) {
        wf = sm::WeightFormat::Q8_0;
        qv = sm::QuantV2::Q8_0;
        return true;
    }
    if (gg_fmt == gg::kFmtBF16) {
        wf = sm::WeightFormat::BF16;
        qv = sm::QuantV2::BF16;
        return true;
    }
    if (gg_fmt == gg::kFmtGG && gg_ktype == iq_ds4::kQ6_K) {
        wf = sm::WeightFormat::Q6_K;
        qv = sm::QuantV2::Q6_K;
        return true;
    }
    return false;
}

inline bool map_moe_fmt(int t, sm::WeightFormat& wf, sm::QuantV2& qv, sm::iq::Format& iqf, bool& is_q4) {
    is_q4 = false;
    switch (t) {
        case iq_ds4::kIQ2_XXS: wf = sm::WeightFormat::IQ2_XXS; qv = sm::QuantV2::IQ2_XXS; iqf = sm::iq::Format::kIQ2_XXS; return true;
        case iq_ds4::kIQ2_XS:  wf = sm::WeightFormat::IQ2_XS;  qv = sm::QuantV2::IQ2_XS;  iqf = sm::iq::Format::kIQ2_XS;  return true;
        case iq_ds4::kIQ2_S:   wf = sm::WeightFormat::IQ2_S;   qv = sm::QuantV2::IQ2_S;   iqf = sm::iq::Format::kIQ2_S;   return true;
        case iq_ds4::kIQ3_XXS: wf = sm::WeightFormat::IQ3_XXS; qv = sm::QuantV2::IQ3_XXS; iqf = sm::iq::Format::kIQ3_XXS; return true;
        case iq_ds4::kIQ3_S:   wf = sm::WeightFormat::IQ3_S;   qv = sm::QuantV2::IQ3_S;   iqf = sm::iq::Format::kIQ3_S;   return true;
        case iq_ds4::kQ4_K:    wf = sm::WeightFormat::Q4_K;    qv = sm::QuantV2::Q4_K;    is_q4 = true; return true;
        default: return false;
    }
}

inline bool map_prefill_fmt(int t, sm::WeightFormat& wf, sm::QuantV2& qv, sm::qgemm::Format& qgf) {
    switch (t) {
        case iq_ds4::kIQ2_XXS: wf = sm::WeightFormat::IQ2_XXS; qv = sm::QuantV2::IQ2_XXS; qgf = sm::qgemm::Format::kIQ2_XXS; return true;
        case iq_ds4::kIQ2_S:   wf = sm::WeightFormat::IQ2_S;   qv = sm::QuantV2::IQ2_S;   qgf = sm::qgemm::Format::kIQ2_S;   return true;
        case iq_ds4::kIQ3_XXS: wf = sm::WeightFormat::IQ3_XXS; qv = sm::QuantV2::IQ3_XXS; qgf = sm::qgemm::Format::kIQ3_XXS; return true;
        case iq_ds4::kIQ3_S:   wf = sm::WeightFormat::IQ3_S;   qv = sm::QuantV2::IQ3_S;   qgf = sm::qgemm::Format::kIQ3_S;   return true;
        case iq_ds4::kQ4_K:    wf = sm::WeightFormat::Q4_K;    qv = sm::QuantV2::Q4_K;    qgf = sm::qgemm::Format::kQ4_K;    return true;
        default: return false;
    }
}

template <const sm::models::Op& kOp>
bool run_dense_op(DevState& st, sm::WeightFormat wf, sm::QuantV2 qv, const std::uint8_t* raw,
                  const float* x, float* y, int T, cudaStream_t s) {
    if (wf == sm::WeightFormat::BF16) {
        sm::GroupedGemv<sm::ActF32> g{};
        g.dense = raw;
        g.x = {x};
        g.y = y;
        g.M = T;
        g.shared_x = true;
        sm::models::Plan p = sm::models::make_plan<kOp, sm::ActF32>(st.dev, wf, T, 1, false, /*pdl=*/false);
        if (p.status != cudaSuccess) return false;
        const sm::TuningResultV2 hit = find_tier_tuning_cached(
            st, 0, "dense_gemv", qv, T, kOp.N, kOp.K, false, 1, 0, "act=f32,sum=0,shared_x=1");
        p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
        return sm::models::run<kOp, sm::ActF32, sm::models::kAnyFormat>(st.dev, wf, g, s, false, &p) == cudaSuccess;
    }
    const bool reuse_q8 = st.q8_valid && st.q8_src == x && st.q8_m == T && st.q8_k == kOp.K;
    st.q8_valid = false;
    if (!reuse_q8) {
        if (sm::act::launch_quantize<std::int8_t>(x, st.q8, st.meta, T, kOp.K, s, false) != cudaSuccess) return false;
    }
    sm::GroupedGemv<sm::ActQ81> g{};
    g.dense = raw;
    g.x = {st.q8, st.meta};
    g.y = y;
    g.M = T;
    g.shared_x = true;
    sm::models::Plan p = sm::models::make_plan<kOp, sm::ActQ81>(st.dev, wf, T, 1, false, /*pdl=*/true);
    if (p.status != cudaSuccess) return false;
    const sm::TuningResultV2 hit = find_tier_tuning_cached(
        st, 0, "dense_gemv", qv, T, kOp.N, kOp.K, true, 1, 1, "act=q81,sum=0,shared_x=1");
    p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
    return sm::models::run<kOp, sm::ActQ81, sm::models::kAnyFormat>(st.dev, wf, g, s, true, &p) == cudaSuccess;
}

bool launch_moe_gemv_q81_act(DevState& st, sm::WeightFormat wf, sm::QuantV2 qv, sm::iq::Format iqf, bool is_q4,
                             const std::uint8_t* const* ptrs, const std::int32_t* ids, int k, int N, int K,
                             const sm::ActQ81& act, bool shared_x, float* y, cudaStream_t s, bool pdl) {
    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = {ptrs, ids, k};
    g.x = act;
    g.y = y;
    g.M = 1;
    g.N = N;
    g.K = K;
    g.shared_x = shared_x;
    g.sum = false;
    const std::string_view var = shared_x ? std::string_view("act=q81,sum=0,shared_x=1")
                                          : std::string_view("act=q81,sum=0,shared_x=0");
    const std::uint8_t var_id = shared_x ? 1u : 0u;
    if (is_q4) {
        sm::q4::Config cfg = sm::q4::default_config<sm::ActQ81>(
            st.dev.card, sm::q4::Format::Q4_K, 1, N, K, k, pdl, /*early=*/false, false, /*list=*/true);
        const sm::TuningResultV2 hit = find_tier_tuning_cached(
            st, 1, "q4_gemv_sm120", qv, 1, N, K, pdl, k, var_id, var);
        cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_q4_v2<sm::q4::Config>(r); }, cfg);
        return sm::q4::launch_as<sm::q4::Format::Q4_K>(g, cfg, s, pdl) == cudaSuccess;
    }
    const sm::iq::Book& bk = st.dev.book[static_cast<int>(wf)];
    sm::iq::Config cfg = sm::iq::default_config(st.dev.card, bk, 1, N, K, k, false, false);
    const sm::TuningResultV2 hit = find_tier_tuning_cached(
        st, 2, "iq_sm120", qv, 1, N, K, pdl, k, var_id, var);
    cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, cfg); }, cfg);
    switch (iqf) {
        case sm::iq::Format::kIQ2_XXS: return sm::iq::launch_as<sm::iq::Format::kIQ2_XXS>(g, cfg, s, pdl) == cudaSuccess;
        case sm::iq::Format::kIQ2_XS:  return sm::iq::launch_as<sm::iq::Format::kIQ2_XS>(g, cfg, s, pdl) == cudaSuccess;
        case sm::iq::Format::kIQ2_S:   return sm::iq::launch_as<sm::iq::Format::kIQ2_S>(g, cfg, s, pdl) == cudaSuccess;
        case sm::iq::Format::kIQ3_XXS: return sm::iq::launch_as<sm::iq::Format::kIQ3_XXS>(g, cfg, s, pdl) == cudaSuccess;
        case sm::iq::Format::kIQ3_S:   return sm::iq::launch_as<sm::iq::Format::kIQ3_S>(g, cfg, s, pdl) == cudaSuccess;
        default: return false;
    }
}

bool ensure_prefill_scratch(DevState& st, int nrows, size_t need_prog_words) {
    if (nrows > st.pf_m_cap) {
        const int new_cap = std::max(nrows, std::max(512, st.pf_m_cap * 2));
        std::int8_t* nq = nullptr;
        sm::Q81Meta* nm = nullptr;
        float* ngu = nullptr;
        const size_t q_b = (size_t) new_cap * kDs4Dim;
        const size_t m_b = (size_t) new_cap * (kDs4Dim / 32) * sizeof(sm::Q81Meta);
        const size_t gu_b = (size_t) new_cap * (2 * kDs4Ff) * sizeof(float);
        if (cudaMalloc(&nq, q_b) != cudaSuccess ||
            cudaMalloc(&nm, m_b) != cudaSuccess ||
            cudaMalloc(&ngu, gu_b) != cudaSuccess) {
            (void) cudaGetLastError();
            if (nq) cudaFree(nq);
            if (nm) cudaFree(nm);
            if (ngu) cudaFree(ngu);
            return false;
        }
        if (st.pf_q8) cudaFree(st.pf_q8);
        if (st.pf_meta) cudaFree(st.pf_meta);
        if (st.pf_gu) cudaFree(st.pf_gu);
        st.pf_q8 = nq;
        st.pf_meta = nm;
        st.pf_gu = ngu;
        st.pf_m_cap = new_cap;
    }
    if (need_prog_words > st.pf_prog_words) {
        const size_t nw = std::max(need_prog_words, std::max<size_t>(4096, st.pf_prog_words * 2));
        std::uint32_t* np = nullptr;
        if (cudaMalloc(&np, nw * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMemset(np, 0, nw * sizeof(std::uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (np) cudaFree(np);
            return false;
        }
        if (st.pf_prog) cudaFree(st.pf_prog);
        st.pf_prog = np;
        st.pf_prog_words = nw;
    }
    return true;
}

bool ensure_mxfp4_scratch(DevState& st, int nrows, size_t need_prog_words) {
    if (st.mx_wval == nullptr) {
        const size_t wv_b = std::max(sm::mxfp4::value_bytes(2 * kDs4Ff, kDs4Dim),
                                     sm::mxfp4::value_bytes(kDs4Dim, kDs4Ff));
        const size_t ws_b = std::max(sm::mxfp4::scale_bytes(2 * kDs4Ff, kDs4Dim),
                                     sm::mxfp4::scale_bytes(kDs4Dim, kDs4Ff));
        const std::int32_t zero_id = 0;
        if (cudaMalloc(&st.mx_wval, wv_b) != cudaSuccess ||
            cudaMalloc(&st.mx_wsc, ws_b) != cudaSuccess ||
            cudaMalloc(&st.mx_maps, 2 * sizeof(CUtensorMap)) != cudaSuccess ||
            cudaMalloc(&st.mx_ids, sizeof(std::int32_t)) != cudaSuccess ||
            cudaMemcpy(st.mx_ids, &zero_id, sizeof(std::int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            if (st.mx_wval) { cudaFree(st.mx_wval); st.mx_wval = nullptr; }
            if (st.mx_wsc) { cudaFree(st.mx_wsc); st.mx_wsc = nullptr; }
            if (st.mx_maps) { cudaFree(st.mx_maps); st.mx_maps = nullptr; }
            if (st.mx_ids) { cudaFree(st.mx_ids); st.mx_ids = nullptr; }
            return false;
        }
    }
    if (nrows > st.mx_m_cap) {
        const int new_cap = std::max(nrows, std::max(512, st.mx_m_cap * 2));
        const size_t xv_b = sm::mxfp4::value_bytes(new_cap, kDs4Dim);
        const size_t xs_b = sm::mxfp4::scale_bytes(new_cap, kDs4Dim);
        std::uint8_t* nxv = nullptr;
        std::uint8_t* nxs = nullptr;
        if (cudaMalloc(&nxv, xv_b) != cudaSuccess || cudaMalloc(&nxs, xs_b) != cudaSuccess) {
            (void) cudaGetLastError();
            if (nxv) cudaFree(nxv);
            if (nxs) cudaFree(nxs);
            return false;
        }
        if (st.mx_xval) cudaFree(st.mx_xval);
        if (st.mx_xsc) cudaFree(st.mx_xsc);
        st.mx_xval = nxv;
        st.mx_xsc = nxs;
        st.mx_m_cap = new_cap;
    }
    if (need_prog_words > st.mx_prog_words) {
        const size_t nw = std::max(need_prog_words, std::max<size_t>(4096, st.mx_prog_words * 2));
        std::uint32_t* np = nullptr;
        if (cudaMalloc(&np, nw * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMemset(np, 0, nw * sizeof(std::uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (np) cudaFree(np);
            return false;
        }
        if (st.mx_prog) cudaFree(st.mx_prog);
        st.mx_prog = np;
        st.mx_prog_words = nw;
    }
    return ensure_prefill_scratch(st, nrows, 0);
}

}  // namespace

// ============================================================================
// Task 20: Dual-Blackwell Fused AllReduce (`allreduce_sm120.cuh`)
// ============================================================================
struct TpChannel {
    sm::tp::Channel ch{};
    sm::tp::SyncConfig cfg{};
    std::int8_t* d_q[2] = {nullptr, nullptr};
    sm::Q81Meta* d_meta[2] = {nullptr, nullptr};
    bool created = false;
    const char* tname = "pinned";

    ~TpChannel() {
        for (int r = 0; r < 2; ++r) {
            if (d_q[r] || d_meta[r]) {
                const sm::tp::DeviceScope on(ch.device[r]);
                if (d_q[r]) { cudaFree(d_q[r]); d_q[r] = nullptr; }
                if (d_meta[r]) { cudaFree(d_meta[r]); d_meta[r] = nullptr; }
            }
        }
        if (created) {
            (void) sm::tp::destroy_channel(&ch);
            created = false;
        }
    }
};

TpChannel* tp_create(int dev0, int dev1, int max_rows) {
    if (!env_sm120_enabled() || !env_flag_on("DS4_SM120_ALLREDUCE", true)) return nullptr;
    if (max_rows < 1) max_rows = 64;
    cudaDeviceProp p0{}, p1{};
    if (cudaGetDeviceProperties(&p0, dev0) != cudaSuccess ||
        cudaGetDeviceProperties(&p1, dev1) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (p0.major != 12 || p0.minor != 0 || p1.major != 12 || p1.minor != 0) return nullptr;

    bool peer_ok = false;
    (void) sm::tp::query_peer_access(dev0, dev1, &peer_ok);
    sm::tp::Transport tr = peer_ok ? sm::tp::Transport::kPeer : sm::tp::Transport::kPinned;
    const char* tname = peer_ok ? "peer" : "pinned";
    if (const char* tenv = std::getenv("DS4_SM120_AR_TRANSPORT"); tenv != nullptr && tenv[0] != '\0') {
        if (std::strcmp(tenv, "pinned") == 0) {
            tr = sm::tp::Transport::kPinned;
            tname = "pinned";
        } else if (std::strcmp(tenv, "pinned_wc") == 0) {
            tr = sm::tp::Transport::kPinnedWC;
            tname = "pinned_wc";
        } else if (std::strcmp(tenv, "peer") == 0 && peer_ok) {
            tr = sm::tp::Transport::kPeer;
            tname = "peer";
        }
    }

    auto* out = new TpChannel();
    cudaError_t e = sm::tp::create_channel(&out->ch, dev0, dev1, tr, max_rows);
    if (e != cudaSuccess && tr != sm::tp::Transport::kPinned) {
        tr = sm::tp::Transport::kPinned;
        tname = "pinned";
        e = sm::tp::create_channel(&out->ch, dev0, dev1, tr, max_rows);
    }
    if (e != cudaSuccess) {
        delete out;
        return nullptr;
    }
    out->created = true;
    out->tname = tname;
    out->cfg = sm::tp::default_config(out->ch);
    if (const char* penv = std::getenv("DS4_SM120_AR_PROTO"); penv != nullptr && penv[0] != '\0') {
        if (std::strcmp(penv, "packet") == 0 && !sm::tp::uses_peer(tr)) out->cfg.proto = sm::tp::Proto::kPacket;
        else if (std::strcmp(penv, "flag") == 0) out->cfg.proto = sm::tp::Proto::kFlag;
        else if (std::strcmp(penv, "dense") == 0) out->cfg.proto = sm::tp::Proto::kDense;
    }

    const size_t q_b = static_cast<size_t>(max_rows) * static_cast<size_t>(sm::tp::kMaxD);
    const size_t m_b = static_cast<size_t>(max_rows) * static_cast<size_t>(sm::tp::kMaxD / 32) * sizeof(sm::Q81Meta);
    for (int r = 0; r < 2; ++r) {
        const sm::tp::DeviceScope on(out->ch.device[r]);
        if (on.error() != cudaSuccess ||
            cudaMalloc(&out->d_q[r], q_b) != cudaSuccess ||
            cudaMalloc(&out->d_meta[r], m_b) != cudaSuccess) {
            delete out;
            return nullptr;
        }
    }
    return out;
}

void tp_destroy(TpChannel* ch) { delete ch; }
const char* tp_transport_name(const TpChannel* ch) { return (ch && ch->created) ? ch->tname : "none"; }

bool tp_allreduce_f32(TpChannel* ch, int rank, float* x, int M, int D, cudaStream_t s, bool pdl) {
    if (!ch || !ch->created || (rank != 0 && rank != 1) || x == nullptr || M < 1 || D < 32 || (D & 31) != 0)
        return false;
    int eff_d = D;
    int eff_m = M;
    if (eff_d > sm::tp::kMaxD) {
        if ((eff_d & 1) != 0) return false;
        eff_d >>= 1;
        eff_m <<= 1;
    }
    if (eff_d > sm::tp::kMaxD || (eff_d & 31) != 0) return false;

    const int step = ch->ch.max_rows;
    for (int m0 = 0; m0 < eff_m; m0 += step) {
        const int cm = std::min(step, eff_m - m0);
        float* ptr = x + static_cast<size_t>(m0) * static_cast<size_t>(eff_d);
        sm::tp::SyncJob job{};
        job.part = ptr;
        job.elem = sm::tp::Elem::kF32;
        job.residual = nullptr;
        job.gamma = nullptr;
        job.hidden = ptr;
        job.q = ch->d_q[rank];
        job.meta = ch->d_meta[rank];
        job.eps = 1e-5f;
        job.M = cm;
        job.D = eff_d;
        if (sm::tp::launch_allreduce(ch->ch, rank, job, ch->cfg, s, pdl && m0 == 0) != cudaSuccess) return false;
    }
    return true;
}

bool tp_check_ok(const TpChannel* ch, int* bad_rank, uint32_t* bad_code) {
    if (!ch || !ch->created) return true;
    sm::tp::Status st{};
    int br = -1;
    const sm::tp::StatusCode code = sm::tp::read_status(ch->ch, &st, &br);
    if (bad_rank) *bad_rank = br;
    if (bad_code) *bad_code = static_cast<uint32_t>(code);
    return code == sm::tp::kOk;
}

bool tp_reset(TpChannel* ch) {
    return ch && ch->created && sm::tp::reset_channel(ch->ch) == cudaSuccess;
}

// ============================================================================
// Task 15: Overlapped PCIe Expert Streaming (`expert_overlap_sm120.cuh`)
// ============================================================================
struct OverlapRunner {
    int dev_id = 0;
    int n_layers = 0;
    int n_experts = 0;
    int top_k = 0;
    sm::WeightFormat wf_gu = sm::WeightFormat::Q4_K;
    sm::WeightFormat wf_dn = sm::WeightFormat::Q4_K;
    sm::QuantV2 qv_gu = sm::QuantV2::Q4_K;
    sm::QuantV2 qv_dn = sm::QuantV2::Q4_K;
    sm::iq::Format iqf_gu{};
    sm::iq::Format iqf_dn{};
    bool is_q4_gu = true;
    bool is_q4_dn = true;
    size_t tr[3] = {0, 0, 0};
    bool gu_contiguous = true;
    double link_gbps = 0.0;
    const float* bias_vl = nullptr;

    sm::moe::ExpertShape shape{};
    sm::moe::OverlappedMoe moe{};
    bool moe_init = false;

    // Dedicated split-kSlack staging buffers (when !gu_contiguous): 2 disjoint banks so OverlappedMoe's
    // concurrent hit and miss graph branches never race on d_w3_ptrs / d_g_tmp / d_u_tmp.
    const std::uint8_t** d_w3_ptrs[2] = {nullptr, nullptr};
    float* d_g_tmp[2] = {nullptr, nullptr};
    float* d_u_tmp[2] = {nullptr, nullptr};

    // Per-layer captured CUDA Graph cache keyed by (layer, logits, x, sh_out, out, use_bias_vl)
    struct LayerGraph {
        cudaGraphExec_t exec = nullptr;
        const float* logits = nullptr;
        const float* x = nullptr;
        const float* sh_out = nullptr;
        float* out = nullptr;
        bool use_bias_vl = false;
    };
    std::vector<LayerGraph> graphs;

    ~OverlapRunner() {
        (void) cudaSetDevice(dev_id);
        for (auto& g : graphs) {
            if (g.exec) { cudaGraphExecDestroy(g.exec); g.exec = nullptr; }
        }
        for (int b = 0; b < 2; ++b) {
            if (d_w3_ptrs[b]) cudaFree(d_w3_ptrs[b]);
            if (d_g_tmp[b]) cudaFree(d_g_tmp[b]);
            if (d_u_tmp[b]) cudaFree(d_u_tmp[b]);
        }
    }
};

OverlapRunner* overlap_create(int n_layers, int n_experts, int top_k, int tg, int td, const size_t tr[3],
                              float route_scale, float act_limit, cudaStream_t s, bool force) {
    if (!env_sm120_enabled()) return nullptr;
    const int mode = env_overlap_mode();
    if (!force && mode == 0) return nullptr;
    if (n_layers < 1 || n_experts < 1 || n_experts > sm::moe::kMaxExperts ||
        top_k < 1 || top_k > kMaxExperts || tr == nullptr)
        return nullptr;

    sm::WeightFormat wf_gu, wf_dn;
    sm::QuantV2 qv_gu, qv_dn;
    sm::iq::Format iqf_gu{}, iqf_dn{};
    bool is_q4_gu = false, is_q4_dn = false;
    if (!map_moe_fmt(tg, wf_gu, qv_gu, iqf_gu, is_q4_gu) ||
        !map_moe_fmt(td, wf_dn, qv_dn, iqf_dn, is_q4_dn))
        return nullptr;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return nullptr;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return nullptr;

    // Measure PCIe H2D link speed via `moe::measure_link` (Decision #8: require >= 8 GB/s unless forced).
    constexpr size_t kProbeBytes = 4u * 1024u * 1024u;
    void* probe_pin = nullptr;
    if (cudaHostAlloc(&probe_pin, kProbeBytes, cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::memset(probe_pin, 0, kProbeBytes);
    sm::moe::Link link{};
    const cudaError_t le = sm::moe::measure_link(static_cast<const std::uint8_t*>(probe_pin), kProbeBytes, s, &link);
    cudaFreeHost(probe_pin);
    if (le != cudaSuccess) return nullptr;
    const double gbps = static_cast<double>(link.pull_gbs);
    if (!force && mode < 2 && gbps < kMinOverlapLinkGbps) return nullptr;

    auto* r = new OverlapRunner();
    r->dev_id = dev_id;
    r->n_layers = n_layers;
    r->n_experts = n_experts;
    r->top_k = top_k;
    r->wf_gu = wf_gu;
    r->wf_dn = wf_dn;
    r->qv_gu = qv_gu;
    r->qv_dn = qv_dn;
    r->iqf_gu = iqf_gu;
    r->iqf_dn = iqf_dn;
    r->is_q4_gu = is_q4_gu;
    r->is_q4_dn = is_q4_dn;
    r->tr[0] = tr[0]; r->tr[1] = tr[1]; r->tr[2] = tr[2];
    r->link_gbps = gbps;

    const size_t rb_gu = sm::models::row_bytes(wf_gu, kDs4Dim);
    const size_t rb_dn = sm::models::row_bytes(wf_dn, kDs4Ff);
    r->gu_contiguous = w1_w3_contiguous(tr[0], tr[1], kDs4Ff, rb_gu);

    r->shape = sm::dsv41::expert_shape(wf_gu, wf_dn, route_scale);
    r->shape.experts = n_experts;
    r->shape.top_k = top_k;
    r->shape.act_limit = act_limit;
    if (!r->gu_contiguous) {
        // Explicit kSlack adapter: Part 1 covers [0 .. tr[2]) so pull_kernel fetches both w1 (tr[0]) and w3 (tr[1]).
        r->shape.bytes1 = (tr[2] + 15u) & ~size_t{15u};
        r->shape.offset2 = tr[2];
        r->shape.bytes2 = (static_cast<size_t>(kDs4Dim) * rb_dn + 15u) & ~size_t{15u};
        for (int b = 0; b < 2; ++b) {
            if (cudaMalloc(&r->d_w3_ptrs[b], (size_t) top_k * sizeof(const std::uint8_t*)) != cudaSuccess ||
                cudaMalloc(&r->d_g_tmp[b], (size_t) top_k * kDs4Ff * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&r->d_u_tmp[b], (size_t) top_k * kDs4Ff * sizeof(float)) != cudaSuccess) {
                delete r;
                return nullptr;
            }
        }
    } else if (tr[2] > r->shape.offset2) {
        r->shape.offset2 = tr[2];
    }

    sm::moe::StepConfig scfg = sm::moe::default_step_config(link, r->shape);
    if (r->moe.init(r->shape, n_layers, scfg) != cudaSuccess) {
        delete r;
        return nullptr;
    }
    r->moe_init = true;
    r->graphs.resize(static_cast<size_t>(n_layers));
    return r;
}

void overlap_destroy(OverlapRunner* r) { delete r; }
double overlap_link_gbps(const OverlapRunner* r) { return r ? r->link_gbps : 0.0; }

bool overlap_set_tables(OverlapRunner* r, cudaStream_t s, const uint8_t* const* resident, const uint8_t* const* host,
                        const float* bias, const float* bias_vl) {
    if (!r || !r->moe_init) return false;
    r->bias_vl = bias_vl;
    r->moe.set_bias(bias);
    r->moe.set_bias_vl(bias_vl, false);
    return r->moe.set_tables(s, resident, host) == cudaSuccess;
}

bool overlap_run_layer_t1(OverlapRunner* r, int layer, const float* logits, const float* x, const float* sh_out,
                          float* out, bool use_bias_vl, cudaStream_t s) {
    if (!r || !r->moe_init || layer < 0 || layer >= r->n_layers || !logits || !x || !out) return false;
    DevState* st = nullptr;
    if (!ensure_device(r->dev_id, st)) return false;

    auto& lg = r->graphs[static_cast<size_t>(layer)];
    const bool need_capture = (lg.exec == nullptr || lg.logits != logits || lg.x != x ||
                               lg.sh_out != sh_out || lg.out != out || lg.use_bias_vl != use_bias_vl);
    if (need_capture) {
        if (lg.exec) {
            cudaGraphExecDestroy(lg.exec);
            lg.exec = nullptr;
        }
        r->moe.set_bias_vl(r->bias_vl, use_bias_vl);
        auto gemv1 = [st, r, layer](const sm::GroupedGemv<sm::ActQ81>& g, cudaStream_t strm, bool pdl) -> cudaError_t {
            if (r->gu_contiguous) {
                return launch_moe_gemv_q81_act(*st, r->wf_gu, r->qv_gu, r->iqf_gu, r->is_q4_gu,
                                               g.experts.ptr, g.experts.ids, g.experts.count,
                                               2 * kDs4Ff, kDs4Dim, g.x, true, g.y, strm, pdl)
                           ? cudaSuccess
                           : cudaErrorInvalidValue;
            }
            // kSlack-gapped expert blob: compute w1 at offset 0 (tr[0]) and w3 at offset tr[1], then pack [g|u].
            // Pick disjoint bank 1 for the miss branch so concurrent hit/miss CUDA Graph branches never race.
            const int bank = (g.experts.ids == r->moe.state(layer)->miss) ? 1 : 0;
            offset_ptrs_kernel<<<1, 32, 0, strm>>>(g.experts.ptr, g.experts.ids, g.experts.count, r->tr[1] - r->tr[0],
                                                   r->d_w3_ptrs[bank]);
            if (!launch_moe_gemv_q81_act(*st, r->wf_gu, r->qv_gu, r->iqf_gu, r->is_q4_gu,
                                         g.experts.ptr, g.experts.ids, g.experts.count,
                                         kDs4Ff, kDs4Dim, g.x, true, r->d_g_tmp[bank], strm, pdl))
                return cudaErrorInvalidValue;
            if (!launch_moe_gemv_q81_act(*st, r->wf_gu, r->qv_gu, r->iqf_gu, r->is_q4_gu,
                                         r->d_w3_ptrs[bank], g.experts.ids, g.experts.count,
                                         kDs4Ff, kDs4Dim, g.x, true, r->d_u_tmp[bank], strm, false))
                return cudaErrorInvalidValue;
            const dim3 pk_grid((kDs4Ff + 255) / 256, static_cast<unsigned>(g.experts.count));
            pack_gate_up_rows_kernel<<<pk_grid, 256, 0, strm>>>(r->d_g_tmp[bank], r->d_u_tmp[bank], g.experts.ids,
                                                                g.experts.count, kDs4Ff, g.y);
            return cudaGetLastError();
        };
        auto gemv2 = [st, r](const sm::GroupedGemv<sm::ActQ81>& g, cudaStream_t strm, bool pdl) -> cudaError_t {
            return launch_moe_gemv_q81_act(*st, r->wf_dn, r->qv_dn, r->iqf_dn, r->is_q4_dn,
                                           g.experts.ptr, g.experts.ids, g.experts.count,
                                           kDs4Dim, kDs4Ff, g.x, false, g.y, strm, pdl)
                       ? cudaSuccess
                       : cudaErrorInvalidValue;
        };

        cudaGraph_t raw = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cudaError_t ce = r->moe.begin(s);
        if (ce == cudaSuccess) ce = sm::act::launch_quantize<std::int8_t>(x, st->q8, st->meta, 1, kDs4Dim, s, false);
        if (ce == cudaSuccess) {
            const sm::ActQ81 ax{st->q8, st->meta};
            ce = r->moe.layer(s, layer, logits, ax, out, gemv1, gemv2);
        }
        if (ce == cudaSuccess && sh_out != nullptr) {
            add_vec_f32_kernel<<<(kDs4Dim + 255) / 256, 256, 0, s>>>(out, sh_out, out, kDs4Dim);
            ce = cudaGetLastError();
        }
        const cudaError_t end_e = cudaStreamEndCapture(s, &raw);
        if (ce != cudaSuccess || end_e != cudaSuccess || raw == nullptr) {
            if (raw) cudaGraphDestroy(raw);
            (void) cudaGetLastError();
            return false;
        }
        const cudaError_t inst_e = cudaGraphInstantiate(&lg.exec, raw, nullptr, nullptr, 0);
        cudaGraphDestroy(raw);
        if (inst_e != cudaSuccess || lg.exec == nullptr) {
            (void) cudaGetLastError();
            lg.exec = nullptr;
            return false;
        }
        lg.logits = logits;
        lg.x = x;
        lg.sh_out = sh_out;
        lg.out = out;
        lg.use_bias_vl = use_bias_vl;
    }
    st->q8_valid = false;
    return r->moe.launch_step(lg.exec, s) == cudaSuccess;
}

// ============================================================================
// Existing + Upgraded Dense, MoE, Task 17 Glue, and Task 14b Prefill Entrypoints
// ============================================================================

bool enabled_on_device() {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DevState* st = nullptr;
    return ensure_device(dev_id, st);
}

uint64_t v2_table_hits() {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= kMaxDevs) return 0;
    return g_devs[dev_id].v2_hits.load(std::memory_order_relaxed);
}

void invalidate_q8() {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= kMaxDevs) return;
    g_devs[dev_id].q8_valid = false;
    g_devs[dev_id].h_q8_valid = false;
}

// Task 17: Fused RMSNorm + planar Q8_1 quantization with PDL.
bool rmsnorm_q8(const float* x, const float* gamma, float* out_f, int M, int K, float eps, cudaStream_t s, bool pdl) {
    if (!env_glue_enabled() || x == nullptr || gamma == nullptr || out_f == nullptr) return false;
    if (M < 1 || M > kMaxM || K < 32 || K > 8192 || (K & 31) != 0) return false;
    if (((uintptr_t) x & 15u) != 0u || ((uintptr_t) gamma & 15u) != 0u || ((uintptr_t) out_f & 15u) != 0u) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const sm::glue::Out<std::int8_t> out{out_f, st->q8, st->meta};
    if (sm::glue::launch_rmsnorm<std::int8_t>(x, gamma, out, M, K, eps, s, pdl, sm::glue::Trigger::kAfterWait) !=
        cudaSuccess) {
        st->q8_valid = false;
        return false;
    }
    st->q8_src = out_f;
    st->q8_m = M;
    st->q8_k = K;
    st->q8_valid = true;
    return true;
}

// Task 17: Fused Residual-Add (+ optional post-norm) + Pre-RMSNorm + planar Q8_1 quantization with PDL.
bool residual_norm_q8(float* res, const float* a, const float* b, const float* post_gamma, const float* pre_gamma,
                      float* out_f, int M, int K, float eps, cudaStream_t s, bool pdl) {
    if (!env_glue_enabled() || res == nullptr || a == nullptr || pre_gamma == nullptr || out_f == nullptr) return false;
    if (M < 1 || M > kMaxM || K < 32 || K > 8192 || (K & 31) != 0) return false;
    if (((uintptr_t) res & 15u) != 0u || ((uintptr_t) a & 15u) != 0u || ((uintptr_t) out_f & 15u) != 0u) return false;
    if (b != nullptr && ((uintptr_t) b & 15u) != 0u) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    sm::glue::ResidualNorm rn{};
    rn.residual = res;
    rn.a = a;
    rn.b = b;
    rn.post_gamma = post_gamma;
    rn.pre_gamma = pre_gamma;
    rn.K = K;
    rn.eps = eps;
    const sm::glue::Out<std::int8_t> out{out_f, st->q8, st->meta};
    if (sm::glue::launch_residual_norm<std::int8_t>(rn, out, M, s, pdl, sm::glue::Trigger::kAfterWait) != cudaSuccess) {
        st->q8_valid = false;
        return false;
    }
    st->q8_src = out_f;
    st->q8_m = M;
    st->q8_k = K;
    st->q8_valid = true;
    return true;
}

bool wo_a_grouped(const void* const* raw_ptrs, int gg_fmt, int gg_ktype, int n_groups, int n_out, int k_in,
                  const float* x, float* y, int T, cudaStream_t s) {
    if (!env_woa_enabled()) return false;
    if (T != 1 || n_groups != 8 || n_out != 1024 || k_in != 4096 || raw_ptrs == nullptr || x == nullptr || y == nullptr)
        return false;
    if (((uintptr_t) x & 15u) != 0u || ((uintptr_t) y & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    if (!map_dense_fmt(gg_fmt, gg_ktype, wf, qv)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    Ptr8 p8{};
    for (int i = 0; i < 8; ++i) {
        if (raw_ptrs[i] == nullptr || ((uintptr_t) raw_ptrs[i] & 15u) != 0u) return false;
        p8.p[i] = static_cast<const std::uint8_t*>(raw_ptrs[i]);
    }
    store_ptr8_kernel<<<1, 32, 0, s>>>(st->wo_ptrs, st->wo_ids, p8);

    if (wf == sm::WeightFormat::BF16) {
        sm::GroupedGemv<sm::ActF32> g{};
        g.experts = {st->wo_ptrs, st->wo_ids, 8};
        g.x = {x};
        g.y = y;
        g.M = 1;
        g.shared_x = false;
        sm::models::Plan p = sm::dsv41::attn_wo_a_grouped.plan<sm::ActF32>(st->dev, wf, 1, 8, false, false);
        if (p.status != cudaSuccess) return false;
        const sm::TuningResultV2 hit = find_tier_tuning_cached(
            *st, 0, "dense_gemv", qv, 1, 1024, 4096, false, 8, 2, "act=f32,sum=0,shared_x=0");
        p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
        return sm::dsv41::attn_wo_a_grouped(st->dev, wf, g, s, false, &p) == cudaSuccess;
    }

    st->q8_valid = false;
    if (sm::act::launch_quantize<std::int8_t>(x, st->q8, st->meta, 8, 4096, s, false) != cudaSuccess) return false;
    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = {st->wo_ptrs, st->wo_ids, 8};
    g.x = {st->q8, st->meta};
    g.y = y;
    g.M = 1;
    g.shared_x = false;
    sm::models::Plan p = sm::dsv41::attn_wo_a_grouped.plan<sm::ActQ81>(st->dev, wf, 1, 8, false, true);
    if (p.status != cudaSuccess) return false;
    const sm::TuningResultV2 hit = find_tier_tuning_cached(
        *st, 0, "dense_gemv", qv, 1, 1024, 4096, true, 8, 3, "act=q81,sum=0,shared_x=0");
    p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
    return sm::dsv41::attn_wo_a_grouped(st->dev, wf, g, s, true, &p) == cudaSuccess;
}

bool dense_mv(const void* raw, int gg_fmt, int gg_ktype, int n_out, int k_in, const float* x, float* y, int T,
              cudaStream_t s) {
    if (!env_dense_enabled()) return false;
    if (raw == nullptr || x == nullptr || y == nullptr) return false;
    if (T != 1 && T != 4 && T != 8) return false;
    if (((uintptr_t) raw & 15u) != 0u || ((uintptr_t) x & 15u) != 0u || ((uintptr_t) y & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    if (!map_dense_fmt(gg_fmt, gg_ktype, wf, qv)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const auto* w = static_cast<const std::uint8_t*>(raw);
    if (n_out == 1280 && k_in == 5120) return run_dense_op<sm::dsv41::ops::attn_wq_a>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 32768 && k_in == 1280 && wf != sm::WeightFormat::Q8_0)
        return run_dense_op<sm::dsv41::ops::attn_wq_b>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 512 && k_in == 5120 && wf != sm::WeightFormat::Q6_K)
        return run_dense_op<sm::dsv41::ops::attn_wkv>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 5120 && k_in == 8192) return run_dense_op<sm::dsv41::ops::attn_wo_b>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 129280 && k_in == 5120) return run_dense_op<sm::dsv41::ops::lm_head>(*st, wf, qv, w, x, y, T, s);
    return false;
}

bool moe_gate_up_t1(const unsigned long long* plan_ptr, const size_t tr[3], int tg, int k, int n_embd, int n_ff,
                    float limit, const float* x, float* h, cudaStream_t s, bool force_iq) {
    if (!env_moe_enabled()) return false;
    if (plan_ptr == nullptr || x == nullptr || h == nullptr) return false;
    if (k < 1 || k > kMaxExperts || n_embd != kDs4Dim || n_ff != kDs4Ff) return false;
    if (((uintptr_t) x & 15u) != 0u || ((uintptr_t) h & 15u) != 0u || (tr[0] & 15u) != 0u || (tr[1] & 15u) != 0u)
        return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::iq::Format iqf{};
    bool is_q4 = false;
    if (!map_moe_fmt(tg, wf, qv, iqf, is_q4)) return false;
    if (!is_q4 && !force_iq && !env_moe_iq_enabled()) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    st->h_q8_valid = false;
    prep_moe_ptrs_kernel<<<1, 32, 0, s>>>(plan_ptr, k, tr[0], tr[1], tr[2], st->w1_ptrs, st->w3_ptrs, st->w2_ptrs,
                                          st->moe_ids);
    const bool reuse_x_q8 = st->q8_valid && st->q8_src == x && st->q8_m == 1 && st->q8_k == n_embd;
    st->q8_valid = false;
    if (!reuse_x_q8) {
        if (sm::act::launch_quantize<std::int8_t>(x, st->q8, st->meta, 1, n_embd, s, false) != cudaSuccess) return false;
    }

    const size_t rb = sm::models::row_bytes(wf, n_embd);
    const sm::ActQ81 ax{st->q8, st->meta};
    if (w1_w3_contiguous(tr[0], tr[1], (size_t) n_ff, rb)) {
        // Contiguous [w1; w3]: single fused N = 4608 Wave 2 grouped GEMV + Task 17 PDL SwiGLU+Q8_1!
        if (!launch_moe_gemv_q81_act(*st, wf, qv, iqf, is_q4, st->w1_ptrs, st->moe_ids, k, 2 * n_ff, n_embd,
                                     ax, /*shared_x=*/true, st->gu_tmp, s, /*pdl=*/true))
            return false;
        if (env_glue_enabled()) {
            const float lim = (limit > 0.0f) ? limit : HUGE_VALF;
            const sm::glue::Out<std::int8_t> hout{h, st->h_q8, st->h_meta};
            if (sm::glue::launch_swiglu<std::int8_t>(st->gu_tmp, hout, st->moe_ids, k, 1, n_ff, lim, s, /*pdl=*/true,
                                                     sm::glue::Trigger::kAfterWait) == cudaSuccess) {
                st->h_q8_src = h;
                st->h_q8_k = k;
                st->h_q8_valid = true;
                return true;
            }
        }
        const dim3 sw_grid((unsigned) ((n_ff + 255) / 256), (unsigned) k);
        swiglu_fused_t1_kernel<<<sw_grid, 256, 0, s>>>(st->gu_tmp, st->moe_ids, k, n_ff, limit, h);
    } else {
        // kSlack gap between w1 (tr[0]) and w3 (tr[1]): split N = 2304 dispatch without moving weight blobs.
        float* g_tmp = st->gu_tmp;
        float* u_tmp = st->gu_tmp + (size_t) k * (size_t) n_ff;
        if (!launch_moe_gemv_q81_act(*st, wf, qv, iqf, is_q4, st->w1_ptrs, st->moe_ids, k, n_ff, n_embd,
                                     ax, /*shared_x=*/true, g_tmp, s, /*pdl=*/true))
            return false;
        if (!launch_moe_gemv_q81_act(*st, wf, qv, iqf, is_q4, st->w3_ptrs, st->moe_ids, k, n_ff, n_embd,
                                     ax, /*shared_x=*/true, u_tmp, s, /*pdl=*/true))
            return false;
        const dim3 sw_grid((unsigned) ((n_ff + 255) / 256), (unsigned) k);
        swiglu_split_t1_kernel<<<sw_grid, 256, 0, s>>>(g_tmp, u_tmp, st->moe_ids, k, n_ff, limit, h);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_down_t1(const unsigned long long* plan_ptr, const size_t tr[3], int td, int k, int n_embd, int n_ff,
                 const float* h, float* part, cudaStream_t s, bool force_iq) {
    if (!env_moe_enabled()) return false;
    if (plan_ptr == nullptr || h == nullptr || part == nullptr) return false;
    if (k < 1 || k > kMaxExperts || n_embd != kDs4Dim || n_ff != kDs4Ff) return false;
    if (((uintptr_t) h & 15u) != 0u || ((uintptr_t) part & 15u) != 0u || (tr[2] & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::iq::Format iqf{};
    bool is_q4 = false;
    if (!map_moe_fmt(td, wf, qv, iqf, is_q4)) return false;
    if (!is_q4 && !force_iq && !env_moe_iq_enabled()) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    prep_moe_ptrs_kernel<<<1, 32, 0, s>>>(plan_ptr, k, tr[0], tr[1], tr[2], st->w1_ptrs, st->w3_ptrs, st->w2_ptrs,
                                          st->moe_ids);
    sm::ActQ81 h_act{};
    if (st->h_q8_valid && st->h_q8_src == h && st->h_q8_k == k) {
        // Consume Task 17 PDL-fused SwiGLU Q8_1 activations directly (zero redundant quantize kernel!).
        h_act = {st->h_q8, st->h_meta};
    } else {
        st->q8_valid = false;
        if (sm::act::launch_quantize<std::int8_t>(h, st->q8, st->meta, k, n_ff, s, false) != cudaSuccess) return false;
        h_act = {st->q8, st->meta};
    }
    st->h_q8_valid = false;
    if (!launch_moe_gemv_q81_act(*st, wf, qv, iqf, is_q4, st->w2_ptrs, st->moe_ids, k, n_embd, n_ff,
                                 h_act, /*shared_x=*/false, part, s, /*pdl=*/true))
        return false;
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Task 14b: INT8-TC (`prefill_sm120.cuh`) Expert Prefill (Q4_K / IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S)
// ============================================================================

static bool launch_qgemm_single_expert(DevState& st, sm::WeightFormat wf, sm::QuantV2 qv, sm::qgemm::Format qgf,
                                       const std::uint8_t* w_ptr, int nrows, int N, int K, float* y_out,
                                       cudaStream_t s) {
    store_single_ptr_kernel<<<1, 1, 0, s>>>(st.pf_wptr, st.pf_wid, w_ptr);
    sm::qgemm::Config cfg = sm::qgemm::default_config(st.dev.card, qgf, nrows, N, K, 1);
    cfg.book = st.pf_books.book[static_cast<int>(qgf)];
    const sm::TuningResultV2 hit = find_tier_tuning_cached(
        st, 3, "tma_quant_gemm", qv, nrows, N, K, true, 1, 0, "act=q81");
    cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_quant_gemm_v2(r, cfg); }, cfg);
    const size_t pw = sm::qgemm::progress_words(nrows, N, 1);
    if (!ensure_prefill_scratch(st, nrows, pw)) return false;
    cfg.progress = st.pf_prog;

    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = {st.pf_wptr, st.pf_wid, 1};
    g.x = {st.pf_q8, st.pf_meta};
    g.y = y_out;
    g.M = nrows;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    g.sum = false;

    switch (wf) {
        case sm::WeightFormat::Q4_K:    return sm::qgemm::launch<sm::qgemm::Q4_K>(g, cfg, s, true) == cudaSuccess;
        case sm::WeightFormat::IQ2_XXS: return sm::qgemm::launch<sm::qgemm::IQ2_XXS>(g, cfg, s, true) == cudaSuccess;
        case sm::WeightFormat::IQ2_S:   return sm::qgemm::launch<sm::qgemm::IQ2_S>(g, cfg, s, true) == cudaSuccess;
        case sm::WeightFormat::IQ3_XXS: return sm::qgemm::launch<sm::qgemm::IQ3_XXS>(g, cfg, s, true) == cudaSuccess;
        case sm::WeightFormat::IQ3_S:   return sm::qgemm::launch<sm::qgemm::IQ3_S>(g, cfg, s, true) == cudaSuccess;
        default: return false;
    }
}

bool prefill_active(int tg, int td, bool is_mxfp4, int* min_rows_out) {
    if (!env_sm120_enabled()) return false;
    if (is_mxfp4) {
        if (!env_prefill_mxfp4_enabled()) return false;
    } else {
        if (!env_prefill_enabled()) return false;
        sm::WeightFormat wf;
        sm::QuantV2 qv;
        sm::qgemm::Format qgf{};
        if (!map_prefill_fmt(tg, wf, qv, qgf) || !map_prefill_fmt(td, wf, qv, qgf)) return false;
    }
    if (!enabled_on_device()) return false;
    if (min_rows_out) {
        const char* ev = std::getenv("DS4_SM120_PREFILL_ROWS");
        *min_rows_out = ev ? std::max(17, std::atoi(ev)) : 64;
    }
    return true;
}

bool prefill_expert_gate_up(const uint8_t* wblob, const size_t tr[3], int tg, const float* x, int ldx,
                            const int* row_idx, int nrows, int n_embd, int n_ff, float limit, uint16_t* h16, int ldh,
                            cudaStream_t s, bool force) {
    if (!force && !env_prefill_enabled()) return false;
    if (!wblob || !tr || !x || !h16 || nrows < 16 || n_embd != kDs4Dim || n_ff != kDs4Ff) return false;
    if (((uintptr_t) (wblob + tr[0]) & 15u) != 0u || ((uintptr_t) (wblob + tr[1]) & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::qgemm::Format qgf{};
    if (!map_prefill_fmt(tg, wf, qv, qgf)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const size_t pw = sm::qgemm::progress_words(nrows, 2 * n_ff, 1);
    if (!ensure_prefill_scratch(*st, nrows, pw)) return false;

    const dim3 qgrid((unsigned) (n_embd / 32), (unsigned) nrows);
    gather_quant_f32_to_q81_kernel<<<qgrid, 32, 0, s>>>(x, ldx, row_idx, nrows, n_embd, st->pf_q8, st->pf_meta);

    const size_t rb = sm::models::row_bytes(wf, n_embd);
    const dim3 sw_grid((unsigned) ((n_ff + 255) / 256), (unsigned) nrows);
    if (w1_w3_contiguous(tr[0], tr[1], (size_t) n_ff, rb)) {
        // Contiguous [w1; w3]: prefer `sm::prefill::dsv41::moe_routed_gate_up` (N = 4608), fallback to direct qgemm
        // for formats like IQ3_XXS supported by `tma_quant_gemm` but not in `dsv41::ops::moe_routed_gate_up.listed`.
        sm::prefill::Plan p = sm::prefill::dsv41::moe_routed_gate_up.plan(st->dev, st->pf_books, wf, nrows, 1);
        if (p.status == cudaSuccess) {
            const sm::TuningResultV2 hit = find_tier_tuning_cached(
                *st, 3, "tma_quant_gemm", qv, nrows, 2 * n_ff, n_embd, true, 1, 0, "act=q81");
            p.config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_quant_gemm_v2(r, p.config); }, p.config);
            store_single_ptr_kernel<<<1, 1, 0, s>>>(st->pf_wptr, st->pf_wid, wblob + tr[0]);
            sm::GroupedGemv<sm::ActQ81> g{};
            g.experts = {st->pf_wptr, st->pf_wid, 1};
            g.x = {st->pf_q8, st->pf_meta};
            g.y = st->pf_gu;
            g.M = nrows;
            g.shared_x = true;
            if (sm::prefill::dsv41::moe_routed_gate_up(g, p, st->pf_prog, s, true) != cudaSuccess) return false;
        } else {
            if (!launch_qgemm_single_expert(*st, wf, qv, qgf, wblob + tr[0], nrows, 2 * n_ff, n_embd, st->pf_gu, s))
                return false;
        }
        prefill_swiglu_f16_kernel<<<sw_grid, 256, 0, s>>>(st->pf_gu, nullptr, true, nrows, n_ff, limit,
                                                          reinterpret_cast<__half*>(h16), ldh);
    } else {
        // kSlack-gapped expert blob: split N = 2304 TMA INT8-TC GEMM for w1 (tr[0]) and w3 (tr[1]).
        float* g_buf = st->pf_gu;
        float* u_buf = st->pf_gu + (size_t) nrows * (size_t) n_ff;
        if (!launch_qgemm_single_expert(*st, wf, qv, qgf, wblob + tr[0], nrows, n_ff, n_embd, g_buf, s)) return false;
        if (!launch_qgemm_single_expert(*st, wf, qv, qgf, wblob + tr[1], nrows, n_ff, n_embd, u_buf, s)) return false;
        prefill_swiglu_f16_kernel<<<sw_grid, 256, 0, s>>>(g_buf, u_buf, false, nrows, n_ff, limit,
                                                          reinterpret_cast<__half*>(h16), ldh);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool prefill_expert_down(const uint8_t* wblob, const size_t tr[3], int td, const uint16_t* h16, int ldh, int nrows,
                         int n_embd, int n_ff, float* y, int ldy, cudaStream_t s, bool force) {
    if (!force && !env_prefill_enabled()) return false;
    if (!wblob || !tr || !h16 || !y || nrows < 16 || n_embd != kDs4Dim || n_ff != kDs4Ff || ldy != n_embd)
        return false;
    if (((uintptr_t) (wblob + tr[2]) & 15u) != 0u || ((uintptr_t) y & 7u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::qgemm::Format qgf{};
    if (!map_prefill_fmt(td, wf, qv, qgf)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const dim3 qgrid((unsigned) (n_ff / 32), (unsigned) nrows);
    sm::prefill::Plan p = sm::prefill::dsv41::moe_routed_down.plan(st->dev, st->pf_books, wf, nrows, 1);
    if (p.status == cudaSuccess) {
        if (!ensure_prefill_scratch(*st, nrows, p.progress_words)) return false;
        const sm::TuningResultV2 hit = find_tier_tuning_cached(
            *st, 3, "tma_quant_gemm", qv, nrows, n_embd, n_ff, true, 1, 0, "act=q81");
        p.config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_quant_gemm_v2(r, p.config); }, p.config);

        quant_f16_to_q81_kernel<<<qgrid, 32, 0, s>>>(reinterpret_cast<const __half*>(h16), ldh, nrows, n_ff,
                                                     st->pf_q8, st->pf_meta);
        store_single_ptr_kernel<<<1, 1, 0, s>>>(st->pf_wptr, st->pf_wid, wblob + tr[2]);

        sm::GroupedGemv<sm::ActQ81> g{};
        g.experts = {st->pf_wptr, st->pf_wid, 1};
        g.x = {st->pf_q8, st->pf_meta};
        g.y = y;
        g.M = nrows;
        g.shared_x = true;
        return sm::prefill::dsv41::moe_routed_down(g, p, st->pf_prog, s, true) == cudaSuccess;
    }
    if (!ensure_prefill_scratch(*st, nrows, sm::qgemm::progress_words(nrows, n_embd, 1))) return false;
    quant_f16_to_q81_kernel<<<qgrid, 32, 0, s>>>(reinterpret_cast<const __half*>(h16), ldh, nrows, n_ff,
                                                 st->pf_q8, st->pf_meta);
    return launch_qgemm_single_expert(*st, wf, qv, qgf, wblob + tr[2], nrows, n_embd, n_ff, y, s);
}

// ============================================================================
// Task 14b: Opt-In MXFP4 FP4-TC Prefill (`mxfp4_sm120.cuh`, `DS4_SM120_PREFILL_MXFP4=1`)
// ============================================================================

template <const sm::models::Op& kOp>
static bool launch_mxfp4_single(DevState& st, const sm::mxfp4::ExpertProduct<kOp>& prod,
                                const std::uint8_t* raw_blocks, int nrows, float* y_out, cudaStream_t s) {
    constexpr int N = kOp.N;
    constexpr int K = kOp.K;
    const size_t pw = sm::gemm::progress_words(nrows, N, 1);
    if (!ensure_mxfp4_scratch(st, nrows, pw)) return false;

    const int n_pad = (N + sm::gemm::MXFP4::kRowGroup - 1) / sm::gemm::MXFP4::kRowGroup * sm::gemm::MXFP4::kRowGroup;
    const int per_row = K / 32;
    const dim3 rgrid((unsigned) ((per_row + 63) / 64), (unsigned) n_pad);
    repack_mxfp4_gpu_kernel<<<rgrid, 64, 0, s>>>(raw_blocks, N, K, st.mx_wval, st.mx_wsc);

    sm::gemm::FpGemm fp{};
    fp.x = {st.mx_xval, st.mx_xsc};
    fp.ids = st.mx_ids;
    fp.experts = 1;
    fp.y = y_out;
    fp.M = nrows;
    fp.shared_x = true;
    fp.sum = false;
    fp.progress = st.mx_prog;

    sm::mxfp4::Plan pl = prod.plan(st.dev, fp, false);
    if (pl.status != cudaSuccess) return false;
    const sm::TuningResultV2 hit = find_tier_tuning_cached(
        st, 4, "tma_fp_gemm", sm::QuantV2::MXFP4, nrows, N, K, false, 1, 0, "act=mxfp4,shared_x=1,sum=0");
    pl.config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_fp_gemm_v2<sm::gemm::FpConfig>(r); }, pl.config);

    CUtensorMap h_maps[2]{};
    if (sm::mxfp4::describe(pl, {st.mx_wval, st.mx_wsc}, N, K, h_maps) != cudaSuccess) return false;
    if (cudaMemcpyAsync(st.mx_maps, h_maps, sizeof(h_maps), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    fp.expert_maps = st.mx_maps;
    return prod(st.dev, fp, pl, s, false) == cudaSuccess;
}

bool prefill_mxfp4_gate_up(const uint8_t* wblob, const size_t tr[3], const float* x, int ldx, const int* row_idx,
                           int nrows, int n_embd, int n_ff, float limit, uint16_t* h16, int ldh, cudaStream_t s,
                           bool force) {
    if (!force && !env_prefill_mxfp4_enabled()) return false;
    if (!wblob || !tr || !x || !h16 || nrows < 16 || n_embd != kDs4Dim || n_ff != kDs4Ff) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const size_t pw = sm::gemm::progress_words(nrows, 2 * n_ff, 1);
    if (!ensure_mxfp4_scratch(*st, nrows, pw)) return false;

    const int m_pad = (nrows + sm::gemm::MXFP4::kRowGroup - 1) / sm::gemm::MXFP4::kRowGroup * sm::gemm::MXFP4::kRowGroup;
    const dim3 qgrid((unsigned) (n_embd / 32), (unsigned) m_pad);
    quant_act_mxfp4_kernel<false><<<qgrid, 32, 0, s>>>(x, ldx, row_idx, nrows, n_embd, st->mx_xval, st->mx_xsc);

    const size_t rb = (size_t) (n_embd / 32) * 17u;
    const dim3 sw_grid((unsigned) ((n_ff + 255) / 256), (unsigned) nrows);
    if (w1_w3_contiguous(tr[0], tr[1], (size_t) n_ff, rb)) {
        if (!launch_mxfp4_single(*st, sm::dsv41::moe_routed_gate_up_mxfp4, wblob + tr[0], nrows, st->pf_gu, s))
            return false;
        prefill_swiglu_f16_kernel<<<sw_grid, 256, 0, s>>>(st->pf_gu, nullptr, true, nrows, n_ff, limit,
                                                          reinterpret_cast<__half*>(h16), ldh);
    } else {
        float* g_buf = st->pf_gu;
        float* u_buf = st->pf_gu + (size_t) nrows * (size_t) n_ff;
        if (!launch_mxfp4_single(*st, sm::dsv41::moe_routed_gate_mxfp4, wblob + tr[0], nrows, g_buf, s)) return false;
        if (!launch_mxfp4_single(*st, sm::dsv41::moe_routed_up_mxfp4, wblob + tr[1], nrows, u_buf, s)) return false;
        prefill_swiglu_f16_kernel<<<sw_grid, 256, 0, s>>>(g_buf, u_buf, false, nrows, n_ff, limit,
                                                          reinterpret_cast<__half*>(h16), ldh);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool prefill_mxfp4_down(const uint8_t* wblob, const size_t tr[3], const uint16_t* h16, int ldh, int nrows, int n_embd,
                        int n_ff, float* y, int ldy, cudaStream_t s, bool force) {
    if (!force && !env_prefill_mxfp4_enabled()) return false;
    if (!wblob || !tr || !h16 || !y || nrows < 16 || n_embd != kDs4Dim || n_ff != kDs4Ff || ldy != n_embd)
        return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const size_t pw = sm::gemm::progress_words(nrows, n_embd, 1);
    if (!ensure_mxfp4_scratch(*st, nrows, pw)) return false;

    const int m_pad = (nrows + sm::gemm::MXFP4::kRowGroup - 1) / sm::gemm::MXFP4::kRowGroup * sm::gemm::MXFP4::kRowGroup;
    const dim3 qgrid((unsigned) (n_ff / 32), (unsigned) m_pad);
    quant_act_mxfp4_kernel<true><<<qgrid, 32, 0, s>>>(h16, ldh, nullptr, nrows, n_ff, st->mx_xval, st->mx_xsc);
    return launch_mxfp4_single(*st, sm::dsv41::moe_routed_down_mxfp4, wblob + tr[2], nrows, y, s);
}

}  // namespace strata::ds4::sm120

#endif  // DS4_HAS_SM120_WAVE2
