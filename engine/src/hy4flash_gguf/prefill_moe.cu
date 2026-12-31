// src/hy4flash_gguf/prefill_moe.cu - see include/strata/hy4flash_gguf/prefill_moe.hpp.
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"
#include "strata/hy4flash_gguf/prefill_moe.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/ampere_sm86_moe_v2.hpp"
#include "strata/hy4flash_gguf/fused_moe_legacy_v2.hpp"
#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"
#endif

#include "pgemm/fused_moe_v2.cuh"
#include "pgemm/pgemm_tc_legacy.cuh"
#include "pgemm/prompt_gemm.hpp"
#include "own/host_alloc.hpp"
#include "own/sm120_backend.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <cstring>
#include <numeric>

namespace MMQ = strata::hy4_flash::pgemm;
namespace FM2 = strata::hy4_flash::fused_moe_v2;

namespace strata::hy4_flash {
namespace {

constexpr int kBlock = 256;

}  // namespace

/// The chunk at which batching starts to pay. Below it an expert sees 16 * n_tok / n_expert tokens on
/// average, so the batched path reads the same weights the same number of times and pays the sort and the
/// staging on top; the scratch is also zero below it, so the two cannot disagree.
const int kMoeBatchMin = 8;

namespace {

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

// Sort routed rows by expert before grouped MMQ.

/// Count assigned rows by slot because a partial tier can remap expert IDs.
__device__ inline int moe_slot_of(const int32_t* slot_of, int expert, int n_expert) {
    if (slot_of == nullptr) return expert;
    if (expert < 0 || expert >= n_expert) return -1;
    return slot_of[expert];
}

__global__ void route_count_k(const int32_t* __restrict__ ids, int n_ent, int n_expert, int n_slot,
                              const int32_t* __restrict__ slot_of, int32_t* __restrict__ cnt) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    const int s = moe_slot_of(slot_of, ids[e], n_expert);
    if (s >= 0 && s < n_slot) atomicAdd(&cnt[s], 1);
}

/// The prefix sum, the write cursors and the maximum, in one thread. `n_expert` is 512 here, so a parallel
/// scan would cost more in launch than it saves - and it must agree with the cursors exactly.
__global__ void route_scan_k(const int32_t* __restrict__ cnt, int n_slot, int32_t* __restrict__ bounds,
                             int32_t* __restrict__ cur, int32_t* __restrict__ max_rows) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_slot; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = cnt[x] > mx ? cnt[x] : mx;
    }
    bounds[n_slot] = pos;
    max_rows[0] = mx;
    // Count only rows assigned to this tier.
    max_rows[1] = pos;
}

/// Entry e (= token e/k, pick e%k) takes the next row of its expert's range. `src[r]` is row r's TOKEN,
/// which `mmq::quantize` reads as its gather map; `inv[e]` is entry e's ROW, which the combine reads to
/// find that entry's product.
__global__ void route_scatter_range_k(const int32_t* __restrict__ ids, int n_ent, int k,
                                      int e_start, int n_slice, int32_t* __restrict__ cur,
                                      int32_t* __restrict__ src, int32_t* __restrict__ row_entry) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    const int s = ids[e] - e_start;
    if (s < 0 || s >= n_slice) return;
    const int r = atomicAdd(&cur[s], 1);
    src[r] = e / k;
    row_entry[r] = e;
}

__global__ __launch_bounds__(kBlock) void moe_combine_parts_exact_k(
    const float* __restrict__ parts, const float* __restrict__ rw,
    int k, int width, int n_tok, float* __restrict__ latent) {
    const long long n = (long long) width * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        const int t = (int) (i / width);
        const float* w = rw + (long long) t * k;
        const float* pr = parts + (long long) t * k * width + c;
        float sum = pr[0] * w[0];
        for (int j = 1; j < k; ++j) {
            sum = __fadd_rn(sum, __fmul_rn(pr[(long long) j * width], w[j]));
        }
        latent[(long long) t * width + c] = sum;
    }
}

__global__ void route_scatter_k(const int32_t* __restrict__ ids, int n_ent, int k, int n_expert, int n_slot,
                                const int32_t* __restrict__ slot_of, int32_t* __restrict__ cur,
                                int32_t* __restrict__ src, int32_t* __restrict__ inv,
                                int32_t* __restrict__ row_entry) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    // Skip invalid expert IDs and experts absent from this tier.
    const int s = moe_slot_of(slot_of, ids[e], n_expert);
    if (s < 0 || s >= n_slot) {
        inv[e] = -1;
        return;
    }
    const int r = atomicAdd(&cur[s], 1);
    src[r] = e / k;
    inv[e] = r;
    if (row_entry != nullptr) row_entry[r] = e;
}

/// Apply clamped SwiGLU to the separate gate and up projection buffers.
__global__ __launch_bounds__(kBlock) void swiglu_clamp_rows_k(const float* g,
                                                              const float* __restrict__ u,
                                                              float* h, long long n,
                                                              float limit) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        float gi = g[i], ui = u[i];
        gi = gi < limit ? gi : limit;
        ui = ui < -limit ? -limit : (ui > limit ? limit : ui);
        h[i] = __fdividef(gi, 1.f + __expf(-gi)) * ui;
    }
}

/// Combine the expert outputs in routing-rank order.
__global__ __launch_bounds__(kBlock) void moe_scatter_parts_k(const float* __restrict__ d,
                                                              const int32_t* __restrict__ inv, int width,
                                                              int n_ent, float* __restrict__ parts) {
    const long long n = (long long) width * n_ent;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        const int e = (int) (i / width);
        const int32_t r = inv[e];
        if (r < 0) continue;
        parts[(long long) e * width + c] = d[(long long) r * width + c];
    }
}

// Scatter only rows produced by this batch. The destination remains the original (token, pick),
// so all batches are combined once in exactly the existing top-k order.
__global__ void moe_scatter_active_k(const float* d, const int32_t* row_entry,
                                      int width, int n_rows, float* parts) {
    const long long n = (long long) width * n_rows;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int row = (int) (i / width), col = (int) (i % width);
        parts[(long long) row_entry[row] * width + col] = d[i];
    }
}

__global__ __launch_bounds__(kBlock) void moe_combine_rows_k(const float* __restrict__ d,
                                                             const int32_t* __restrict__ inv,
                                                             const float* __restrict__ rw, int k, int width,
                                                             int n_tok, float* __restrict__ latent,
                                                             int accumulate) {
    const long long n = (long long) width * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        const int t = (int) (i / width);
        const int32_t* iv = inv + (long long) t * k;
        const float* w = rw + (long long) t * k;
        // Negative inverse-map entries have no product in the current batch.
        float sum = 0.f;
        bool first = true;
        for (int j = 0; j < k; ++j) {
            if (iv[j] < 0) continue;
            const float v = d[(long long) iv[j] * width + c];
            if (first) {
                sum = v * w[j];
                first = false;
            } else {
                sum = __fadd_rn(sum, __fmul_rn(v, w[j]));
            }
        }
        // Accumulate partial-tier batches by their original token and rank.
        if (accumulate) latent[i] += sum;
        else latent[i] = sum;
    }
}

/// One per thread. `MMQ::Context` is stateless today (it once held a fixup pool), and the pinned word is the only
/// thing the host reads back.
struct PlanStorage {
    void* dev = nullptr;
    void* host = nullptr;
    void* xq = nullptr;
    std::size_t bytes = 0, qbytes = 0;
    cudaEvent_t consumed = nullptr;
    bool live = false;
    ~PlanStorage() {
        if (live) cudaEventSynchronize(consumed);
        if (dev) cudaFree(dev);
        if (host) cudaFreeHost(host);
        if (xq) cudaFree(xq);
        if (consumed) cudaEventDestroy(consumed);
    }
};

struct MoeCtx {
    PlanStorage plan;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t* pinned = nullptr;
    int32_t* pinned_cnt = nullptr;
    int pinned_cnt_cap = 0;
    int last_cnt_n = 0;
    cudaEvent_t cnt_ready = nullptr;
    cudaStream_t cnt_stream = nullptr;
    bool cnt_pending = false;
    // Rewrite #2: 8-slot event-synchronized async ring of [gate_ptrs, up_ptrs, down_ptrs, mask] tables
    static constexpr int kPtrRing = 8;
    void* ptr_host[kPtrRing] = {};
    void* ptr_dev[kPtrRing] = {};
    cudaEvent_t ptr_ev[kPtrRing] = {};
    bool ptr_pending[kPtrRing] = {};
    std::size_t ptr_cap = 0;
    int ptr_next = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t cublas_stream = nullptr;
    void* bf16_w_tmp = nullptr;
    std::size_t bf16_w_cap = 0;
    ~MoeCtx() {
        if (cnt_ready != nullptr) {
            if (cnt_pending) (void) cudaEventSynchronize(cnt_ready);
            cudaEventDestroy(cnt_ready);
        }
        for (int i = 0; i < kPtrRing; ++i) {
            if (ptr_ev[i] != nullptr) {
                if (ptr_pending[i]) (void) cudaEventSynchronize(ptr_ev[i]);
                cudaEventDestroy(ptr_ev[i]);
            }
            if (ptr_dev[i] != nullptr) cudaFree(ptr_dev[i]);
            if (ptr_host[i] != nullptr) cudaFreeHost(ptr_host[i]);
        }
        if (bf16_w_tmp != nullptr) cudaFree(bf16_w_tmp);
        if (cublas != nullptr) cublasDestroy(cublas);
        if (pinned != nullptr) cudaFreeHost(pinned);
        if (pinned_cnt != nullptr) cudaFreeHost(pinned_cnt);
    }
};

__device__ __forceinline__ uint16_t pm_f32_to_bf16_u16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#else
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

__global__ __launch_bounds__(kBlock) void f32_to_bf16_k(const float* __restrict__ src,
                                                        uint16_t* __restrict__ dst,
                                                        long long n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        dst[i] = pm_f32_to_bf16_u16(src[i]);
    }
}

__global__ __launch_bounds__(kBlock) void bf16_to_f16_clamped_k(const uint16_t* __restrict__ src,
                                                                __half* __restrict__ dst,
                                                                long long n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        float v = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
        v = fminf(65504.0f, fmaxf(-65504.0f, v));
        dst[i] = __float2half_rn(v);
    }
}

__global__ __launch_bounds__(kBlock) void f32_to_f16_clamped_k(const float* __restrict__ src,
                                                               __half* __restrict__ dst,
                                                               long long n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        float v = fminf(65504.0f, fmaxf(-65504.0f, src[i]));
        dst[i] = __float2half_rn(v);
    }
}

__global__ __launch_bounds__(kBlock) void bf16_to_f32_k(const uint16_t* __restrict__ src,
                                                        float* __restrict__ dst,
                                                        long long n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
    }
}

// 0 = none, 1 = native CUDA_R_16BF (sm_80+), 2 = bf16->f16 batched HMMA/FP16x2 (sm_60/70/75), 3 = bf16->f32 cublasSgemm (sm_61)
int grouped_bf16_mode(int ggml_type, int n_tok) {
    if (ggml_type != 30 || n_tok <= kMoeBatchMin) return 0;
    const ArchTuning at = detect_arch_tuning();
    if (at.cc >= 80) return 1;
    if (at.allow_bf16_batched_f16) return 2;
    if (at.allow_bf16_f32_sgemm) return 3;
    return 0;
}

bool grouped_bf16_usable(int ggml_type, int n_tok) {
    return grouped_bf16_mode(ggml_type, n_tok) != 0;
}

std::unique_ptr<MoeCtx>& ctx_slot() {
    static thread_local std::unique_ptr<MoeCtx> c;
    return c;
}

MoeCtx* moe_ctx() {
    std::unique_ptr<MoeCtx>& s = ctx_slot();
    if (s == nullptr) {
        s.reset(new MoeCtx());
        s->mctx = std::make_unique<MMQ::Context>();
        if (cudaHostAlloc((void**) &s->pinned, 64, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
            s.reset();
            return nullptr;
        }
    }
    return s.get();
}

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_MOE_MMQ");
        return v == nullptr || *v != '0';
    }();
    return on;
}

bool fused_v2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_MOE_V2");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// 46-3: sm_86 64x128 2-stage MoE dispatch policy:
//   1 (default): Q3_K / Q2_K on sm_86 (Stage-1 silicon: 1.24-1.28x faster on 3060/3090, cos=1.0000000!)
//   2: force all 4 supported types (IQ2_XXS, IQ2_S, Q2_K, Q3_K) on sm_86 for A/B
//   0: disable
int sm86_moe_v2_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM86_MOE_V2");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    return m;
}

bool sm86_moe_v2_selected(int gate_type, int up_type, int down_type, int n_tok, int k, int n_slot, int dev = -1) {
    const int mode = sm86_moe_v2_mode();
    if (mode <= 0) return false;
    if (!ampere_sm86::query_device_profile(dev).is_sm86) return false;
    if (!ampere_sm86::supported_moe_triplet(gate_type, up_type, down_type)) return false;
    if (mode >= 2) return true;
    // Default (mode == 1): batched Q3_K Super-MoE (1.23-1.27x on sm_86 3060/3090); keep tiny per-token fetch
    // chunks & Q2_K on fused_moe_v2 to avoid 2-bucket launch overhead on sparse micro-batches.
    const bool has_q3k = (gate_type == ampere_sm86::kTypeQ3_K || up_type == ampere_sm86::kTypeQ3_K ||
                          down_type == ampere_sm86::kTypeQ3_K);
    return has_q3k && n_tok >= 256 && (std::int64_t) n_tok * (std::int64_t) k >= 2048 && n_slot >= 64;
}

bool fused_moe_legacy_v2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_MOE_LEGACY_V2");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void record_cnt_ptr_async(MoeCtx* mc, const int32_t* d_cnt, int n_slot, cudaStream_t st) {
    if (mc == nullptr || d_cnt == nullptr || n_slot <= 0) return;
    if (mc->cnt_pending && mc->cnt_stream != st && mc->cnt_ready != nullptr) {
        (void) cudaEventSynchronize(mc->cnt_ready);
        mc->cnt_pending = false;
    }
    if (mc->pinned_cnt_cap < n_slot) {
        if (mc->cnt_pending && mc->cnt_ready != nullptr) {
            (void) cudaEventSynchronize(mc->cnt_ready);
            mc->cnt_pending = false;
        }
        if (mc->pinned_cnt) { cudaFreeHost(mc->pinned_cnt); mc->pinned_cnt = nullptr; mc->pinned_cnt_cap = 0; }
        if (cudaHostAlloc((void**)&mc->pinned_cnt, (std::size_t) n_slot * sizeof(int32_t),
                          strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess)
            mc->pinned_cnt_cap = n_slot;
        else
            cudaGetLastError();
    }
    if (mc->pinned_cnt == nullptr || mc->pinned_cnt_cap < n_slot) return;
    if (mc->cnt_ready == nullptr) {
        if (cudaEventCreateWithFlags(&mc->cnt_ready, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
    }
    if (cudaMemcpyAsync(mc->pinned_cnt, d_cnt, (std::size_t) n_slot * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st) == cudaSuccess &&
        cudaEventRecord(mc->cnt_ready, st) == cudaSuccess) {
        mc->last_cnt_n = n_slot;
        mc->cnt_stream = st;
        mc->cnt_pending = true;
    } else {
        cudaGetLastError();
    }
}
#endif

bool fused_v2_dm16() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_MOE_DM16");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

FM2::Backend fused_v2_backend() {
    static const FM2::Backend b = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_MOE_BACKEND");
        if (v != nullptr) {
            if (std::strcmp(v, "mxfp8") == 0 || std::strcmp(v, "MXFP8") == 0) return FM2::Backend::Mxfp8Sm120;
            if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return FM2::Backend::Auto;
            if (std::strcmp(v, "int8") == 0 || std::strcmp(v, "INT8") == 0) return FM2::Backend::Int8Tc;
        }
        // Default to bit-exact cos=1.0000000 INT8_TC (with 0-ULP Q3_K/Q2_K folding) pending live MXFP8 KLD gate.
        return FM2::Backend::Int8Tc;
    }();
    return b;
}

void record_fused_v2_counts_async(MoeCtx* mc, void* scratch, std::int64_t n_ent, int n_slot, cudaStream_t st) {
    if (mc == nullptr || scratch == nullptr || n_slot <= 0) return;
    if (mc->cnt_pending && mc->cnt_stream != st && mc->cnt_ready != nullptr) {
        (void) cudaEventSynchronize(mc->cnt_ready);
        mc->cnt_pending = false;
    }
    if (mc->pinned_cnt_cap < n_slot) {
        if (mc->cnt_pending && mc->cnt_ready != nullptr) {
            (void) cudaEventSynchronize(mc->cnt_ready);
            mc->cnt_pending = false;
        }
        if (mc->pinned_cnt) { cudaFreeHost(mc->pinned_cnt); mc->pinned_cnt = nullptr; mc->pinned_cnt_cap = 0; }
        if (cudaHostAlloc((void**)&mc->pinned_cnt, (std::size_t) n_slot * sizeof(int32_t),
                          strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess)
            mc->pinned_cnt_cap = n_slot;
        else
            cudaGetLastError();
    }
    if (mc->pinned_cnt == nullptr || mc->pinned_cnt_cap < n_slot) return;
    if (mc->cnt_ready == nullptr) {
        if (cudaEventCreateWithFlags(&mc->cnt_ready, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
    }
    const FM2::GroupTables tb = FM2::group_tables_view(scratch, n_ent, n_slot);
    if (cudaMemcpyAsync(mc->pinned_cnt, tb.cnt, (std::size_t) n_slot * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st) == cudaSuccess &&
        cudaEventRecord(mc->cnt_ready, st) == cudaSuccess) {
        mc->last_cnt_n = n_slot;
        mc->cnt_stream = st;
        mc->cnt_pending = true;
    } else {
        cudaGetLastError();
    }
}

/// Said once: `pgemm::supported` is false for a weight type the prompt GEMM has no kernel for (or a card below sm_61),
/// and a silent fall back to the per-token loop is an 8x slowdown with no visible cause.
void say_once(const char* why) {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "hy4_flash: the prompt's routed experts stay on the per-token matvecs - %s\n", why);
}

std::size_t align16(std::size_t n) { return (n + 15) & ~(std::size_t) 15; }

/// Choose the MMQ tile width from the typical expert's row count.
std::int64_t tile_opt_rows(std::int64_t total_rows, int n_expert, std::int64_t max_rows) {
    // 0 = off (the tile follows `max_rows`, the old behaviour); 1 = the average expert's rows; a value
    // above 1 is used as the row count directly, which is what the sweep below was run with.
    static const int mode = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_MOE_TILE_OPT");
        return v != nullptr ? std::atoi(v) : -1;   // -1: the measured rule below
    }();
    if (mode == 0 || n_expert <= 0 || total_rows <= 0) return 0;
    std::int64_t want;
    if (mode > 1) {
        want = mode;
    } else if (mode == 1) {
        want = (total_rows + n_expert - 1) / n_expert;
    } else {
        // Match the tile width to the average active rows per expert so small chunks avoid
        // wasted BN=64 MMA work (using 64x16 / 64x32) and large chunks unlock 128x128.
        want = (total_rows + n_expert - 1) / n_expert;
    }
    if (want < 8) want = 8;
    return want < max_rows ? want : 0;
}

}  // namespace

bool moe_fused_v2_usable(int gate_type, int up_type, int down_type, int expert_dim, int expert_ff, int n_tok) {
    if (!enabled() || !fused_v2_enabled() || n_tok <= kMoeBatchMin) return false;
    if (expert_dim <= 0 || expert_ff <= 0 || (expert_dim % 256) != 0 || (expert_ff % 256) != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // 46-2: Volta (sm_70) & Turing TC (sm_75) zero-sync fused MoE pipeline!
    if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available(dev) &&
        fused_moe_legacy_v2::supported_triplet(gate_type, up_type, down_type)) {
        return true;
    }
#endif
    if (!FM2::supported_triplet(gate_type, up_type, down_type)) return false;
    const FM2::Backend req = fused_v2_backend();
    if (req == FM2::Backend::Mxfp8Sm120) return FM2::mxfp8_available(dev);
    if (req == FM2::Backend::Int8Tc) return FM2::int8_available(dev);
    return FM2::mxfp8_recommended(dev) || FM2::int8_available(dev);
}

std::size_t latent_moe_fused_v2_scratch_bytes(int expert_dim, int expert_ff, int n_slot, int k, int n_tok) {
    if (expert_dim <= 0 || expert_ff <= 0 || n_slot <= 0 || k <= 0 || n_tok <= kMoeBatchMin) return 0;
    std::size_t b = FM2::scratch_bytes(expert_dim, expert_ff, n_slot, k, n_tok, fused_v2_dm16());
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available(dev)) {
            return fused_moe_legacy_v2::scratch_bytes(expert_dim, expert_ff, n_slot, k, n_tok,
                                                      /*fused_scatter_add=*/false, /*dm16=*/fused_v2_dm16());
        }
        if (ampere_sm86::query_device_profile(dev).is_sm86) {
            b = std::max(b, ampere_sm86::moe_scratch_bytes(expert_dim, expert_ff, n_slot, k, n_tok, fused_v2_dm16()));
        }
    } else {
        cudaGetLastError();
    }
#endif
    return b;
}

PrefillMoeV2Stats prefill_moe_v2_stats() {
    const auto f = FM2::stats();
    const auto l = MMQ::legacy_tc_stats();
    return PrefillMoeV2Stats{
        f.group_launches,
        f.int8_gu_launches,
        f.int8_down_launches,
        f.q3k_folded_launches,
        f.q2k_folded_launches,
        f.mxfp8_gu_launches,
        f.mxfp8_down_launches,
        f.combine_dm16_launches,
        f.combine_dm32_launches,
        l.sm75_launches,
        l.sm70_launches,
    };
}

const char* prefill_moe_v2_backend_name() {
    if (!fused_v2_enabled()) return "disabled";
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available()) {
        return fused_moe_legacy_v2::active_arch_name();
    }
#endif
    return FM2::active_backend_name(fused_v2_backend());
}

bool moe_mmq_usable(int gate_type, int up_type, int down_type, int expert_dim, int expert_ff, int n_tok) {
    if (!enabled()) return false;
    // Below this there is nothing to batch: an expert sees 16 * n_tok / n_expert tokens on average, so at a
    // small chunk the batched path reads the same weights the same number of times and pays the sort and
    // the staging on top.
    if (n_tok <= kMoeBatchMin) return false;
    if (!MMQ::built()) { say_once("this build has no prompt GEMM kernels"); return false; }
    if (!MMQ::supported(gate_type) || !MMQ::supported(up_type) || !MMQ::supported(down_type)) {
        say_once("the prompt GEMM does not cover these expert types here");
        return false;
    }
    if (!MMQ::fits(gate_type, expert_ff) || !MMQ::fits(up_type, expert_ff) ||
        !MMQ::fits(down_type, expert_dim)) {
        say_once("no prompt-GEMM tile for these shapes fits this card's shared memory");
        return false;
    }
    return true;
}

std::size_t latent_moe_mmq_scratch_bytes(int expert_dim, int expert_ff, int n_expert, int k, int n_tok, int row_cap) {
    if (expert_dim <= 0 || expert_ff <= 0 || n_expert <= 0 || k <= 0 || n_tok <= 0) return 0;
    // Match the execution threshold when reserving scratch.
    if (n_tok <= kMoeBatchMin) return 0;
    const std::size_t ent = (std::size_t) n_tok * (std::size_t) k;
    const std::size_t work = row_cap > 0 ? std::min(ent, (std::size_t) row_cap) : ent;
    std::size_t b = 0;
    b += align16((std::size_t) n_expert * 4);        // cnt
    b += align16((std::size_t) n_expert * 4);        // cur
    b += align16((std::size_t) (n_expert + 1) * 4);  // bounds
    b += align16(16);                                // max_rows
    b += align16(ent * 4);                           // src: row -> token
    b += align16(ent * 4);                           // inv: entry -> row
    b += align16(ent * 4);                           // the active row -> (token, pick) map
    b += align16(ent * 4);                           // the identity row map MMQ writes through
    b += align16(MMQ::q8_bytes((std::int64_t) work, expert_dim));   // the activation rows
    b += align16(MMQ::q8_bytes((std::int64_t) work, expert_ff));    // the SwiGLU rows
    // d_out runs after SwiGLU+quantize(hq), so it safely aliases (g_out, u_out) (-27.6% MMQ scratch, 0-ULP).
    const std::size_t gu_bytes = align16(work * (std::size_t) expert_ff * 4) * 2u;
    const std::size_t d_bytes = align16(work * (std::size_t) expert_dim * 4);
    b += std::max(gu_bytes, d_bytes);
    return b + 256;
}

int moe_group_rows(int k, int n_tok) {
    static const int cap = [] {
        const char* p = std::getenv("STRATA_HY4_FLASH_PREFILL_ROW_PLAN");
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_GROUP_ROWS");
        const bool plan_on = (p == nullptr || std::atoi(p) != 0);
        return plan_on ? (v != nullptr ? std::max(0, std::atoi(v)) : 1024) : 0;
    }();
    // At least a complete expert's rows fit; the router chooses each expert at most once per token.
    return cap > 0 && n_tok > kMoeBatchMin ? std::min(k * n_tok, std::max(cap, n_tok)) : 0;
}

std::vector<MoeBatchPlan> moe_prepare_batches(const std::vector<int32_t>& ids,
    const std::vector<MoeBatchSpec>& specs, int n_expert, int k, int n_tok,
    const float* routed_in, int gate_type, int expert_dim, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const int ent = n_tok * k;
    if (n_tok <= 0 || k <= 0 || n_expert <= 0 || (int) ids.size() != ent)
        throw std::runtime_error("MoE plan: invalid routing shape");
    MoeCtx* mc = moe_ctx();
    if (!mc) throw std::runtime_error("MoE plan: no context");
    PlanStorage& store = mc->plan;
    if (store.live && cudaEventSynchronize(store.consumed) != cudaSuccess)
        throw std::runtime_error("MoE plan: previous consumer failed");
    store.live = false;
    if (!store.consumed && cudaEventCreateWithFlags(&store.consumed, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("MoE plan: no completion event");
    std::vector<std::vector<int32_t>> by_expert((std::size_t) n_expert);
    for (int i = 0; i < ent; ++i) {
        if (ids[i] < 0 || ids[i] >= n_expert) throw std::runtime_error("MoE plan: expert ID out of range");
        by_expert[(std::size_t) ids[i]].push_back(i);
    }
    std::vector<int32_t> metadata, row_entry, row_src, inverse((std::size_t) ent, -1);
    std::vector<std::size_t> offsets, absolute_offsets, starts;
    std::vector<int32_t> global_to_local;
    std::vector<MoeBatchPlan> plans;
    for (const auto& spec : specs) {
        if (spec.n_slots <= 0 || (int) spec.slot_of.size() != n_expert)
            throw std::runtime_error("MoE plan: invalid slot map");
        std::vector<int32_t> expert_at((std::size_t) spec.n_slots, -1);
        for (int e = 0; e < n_expert; ++e) if (spec.slot_of[e] >= 0) {
            const int slot = spec.slot_of[e];
            if (slot >= spec.n_slots || expert_at[(std::size_t) slot] >= 0)
                throw std::runtime_error("MoE plan: invalid or duplicate slot");
            expert_at[(std::size_t) slot] = e;
        }
        while (metadata.size() % 4) metadata.push_back(0);
        offsets.push_back(metadata.size()); starts.push_back(row_entry.size());
        MoeBatchPlan plan; plan.n_slots = spec.n_slots;
        plan.host_counts.assign((std::size_t) spec.n_slots, 0);
        for (int slot = 0; slot < spec.n_slots; ++slot) {
            metadata.push_back(plan.n_rows);
            const int e = expert_at[(std::size_t) slot];
            if (e < 0) continue;
            const auto& entries = by_expert[(std::size_t) e];
            plan.host_counts[(std::size_t) slot] = (int32_t) entries.size();
            plan.max_rows = std::max(plan.max_rows, (int) entries.size());
            for (int entry : entries) {
                if (inverse[(std::size_t) entry] >= 0) throw std::runtime_error("MoE plan: duplicate route entry");
                inverse[(std::size_t) entry] = (int32_t) row_entry.size();
                row_entry.push_back(entry); row_src.push_back(entry / k);
                global_to_local.push_back(plan.n_rows); ++plan.n_rows;
            }
        }
        metadata.push_back(plan.n_rows);
        while (metadata.size() % 4) metadata.push_back(0);
        absolute_offsets.push_back(metadata.size());
        for (int slot = 0; slot <= spec.n_slots; ++slot)
            metadata.push_back(metadata[offsets.back() + (std::size_t) slot] + (int32_t) starts.back());
        plan.total_rows = ent; plans.push_back(plan);
    }
    struct ChildView { std::size_t bounds, absolute, row; };
    std::vector<std::vector<ChildView>> child_views(plans.size());
    const int capacity = moe_group_rows(k, n_tok);
    for (std::size_t pi = 0; pi < plans.size(); ++pi) {
        auto& plan = plans[pi]; plan.workspace_rows = capacity;
        if (capacity <= 0 || plan.n_rows <= capacity) continue;
        const std::size_t bo = offsets[pi];
        for (int first = 0; first < plan.n_slots;) {
            while (first < plan.n_slots && metadata[bo + first] == metadata[bo + first + 1]) ++first;
            if (first == plan.n_slots) break;
            const int row0 = metadata[bo + first];
            int end = first + 1;
            if (metadata[bo + end] - row0 > capacity)
                throw std::runtime_error("MoE group: a single expert exceeds row capacity");
            while (end < plan.n_slots && metadata[bo + end + 1] - row0 <= capacity) ++end;
            int last = end;
            while (last > first + 1 && metadata[bo + last] == metadata[bo + last - 1]) --last;
            MoeBatchPlan child;
            child.n_slots = plan.n_slots; child.n_rows = metadata[bo + last] - row0;
            child.weight_base = 0; child.workspace_rows = capacity; child.total_rows = ent;
            // Preserve the parent's MMQ launch geometry. Shrinking n_slots/max_rows changes stream-K
            // partitions and therefore FP32 accumulation order even when each expert is computed whole.
            child.max_rows = plan.max_rows;
            child.tile_rows_hint = tile_opt_rows(plan.n_rows, plan.n_slots, plan.max_rows);
            child.host_counts.assign((std::size_t) plan.n_slots, 0);
            while (metadata.size() % 4) metadata.push_back(0);
            ChildView view{metadata.size(), 0, starts[pi] + (std::size_t) row0};
            for (int slot = 0; slot <= plan.n_slots; ++slot)
                metadata.push_back(std::clamp(metadata[bo + slot] - row0, 0, child.n_rows));
            for (int slot = 0; slot < plan.n_slots; ++slot)
                child.host_counts[(std::size_t) slot] = metadata[view.bounds + (std::size_t) slot + 1] -
                                                        metadata[view.bounds + (std::size_t) slot];
            while (metadata.size() % 4) metadata.push_back(0);
            view.absolute = metadata.size();
            for (int slot = 0; slot <= plan.n_slots; ++slot)
                metadata.push_back(std::clamp(metadata[bo + slot] - row0, 0, child.n_rows) +
                                   row0 + (int32_t) starts[pi]);
            for (int row = 0; row < child.n_rows; ++row) global_to_local[view.row + (std::size_t) row] = row;
            plan.children.push_back(child); child_views[pi].push_back(view);
            first = end;
        }
    }
    if ((int) row_entry.size() != ent || std::find(inverse.begin(), inverse.end(), -1) != inverse.end())
        throw std::runtime_error("MoE plan: routed entries not fully covered");
    while (metadata.size() % 4) metadata.push_back(0);
    const auto entry_offset = metadata.size(); metadata.insert(metadata.end(), row_entry.begin(), row_entry.end());
    const auto src_offset = metadata.size(); metadata.insert(metadata.end(), row_src.begin(), row_src.end());
    const auto inv_offset = metadata.size(); metadata.insert(metadata.end(), inverse.begin(), inverse.end());
    const auto quant_ids_offset = metadata.size();
    metadata.insert(metadata.end(), global_to_local.begin(), global_to_local.end());
    const auto ident_offset = metadata.size();
    for (int i = 0; i < ent; ++i) metadata.push_back(i);
    const std::size_t need = metadata.size() * sizeof(int32_t);
    if (need > store.bytes) {
        if (store.dev) cudaFree(store.dev);
        if (store.host) cudaFreeHost(store.host);
        store.dev = store.host = nullptr; store.bytes = 0;
        if (cudaMalloc(&store.dev, need) != cudaSuccess ||
            cudaHostAlloc(&store.host, need, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess)
            throw std::runtime_error("MoE plan: metadata allocation failed");
        store.bytes = need;
    }
    std::memcpy(store.host, metadata.data(), need);
    if (cudaMemcpyAsync(store.dev, store.host, need, cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("MoE plan: metadata upload failed");
    // Always record a retirement point, including the exceptional path before MMQ is launched.
    if (cudaEventRecord(store.consumed, st) != cudaSuccess)
        throw std::runtime_error("MoE plan: metadata retirement failed");
    store.live = true;
    auto* data = static_cast<int32_t*>(store.dev);
    static const bool reuse = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_QUANT_REUSE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (reuse) {
        const std::size_t qb = MMQ::q8_bytes(ent, expert_dim);
        if (qb > store.qbytes) {
            if (store.xq) cudaFree(store.xq);
            store.xq = nullptr; store.qbytes = 0;
            if (cudaMalloc(&store.xq, qb) != cudaSuccess) throw std::runtime_error("MoE plan: quant allocation failed");
            store.qbytes = qb;
        }
        MMQ::quantize_scatter(routed_in, data + inv_offset, data + src_offset, store.xq,
                             gate_type, expert_dim, expert_dim, n_tok, k, st);
    }
    for (std::size_t i = 0; i < plans.size(); ++i) {
        plans[i].bounds = data + offsets[i]; plans[i].entries = data + entry_offset + starts[i];
        plans[i].src = data + src_offset + starts[i]; plans[i].identity = data + ident_offset;
        plans[i].absolute_bounds = data + absolute_offsets[i];
        plans[i].quant_ids = data + quant_ids_offset;
        if (reuse) plans[i].xq = store.xq; // MMQ Q8 rows are K-block-major, not independently sliceable rows.
        for (std::size_t j = 0; j < plans[i].children.size(); ++j) {
            auto& child = plans[i].children[j]; const auto& view = child_views[i][j];
            child.bounds = data + view.bounds; child.absolute_bounds = data + view.absolute;
            child.entries = data + entry_offset + view.row; child.src = data + src_offset + view.row;
            child.identity = data + ident_offset; child.quant_ids = data + quant_ids_offset;
            if (reuse) child.xq = store.xq;
        }
    }
    return plans;
}

void moe_finish_batches(void* stream) {
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr || cudaEventRecord(mc->plan.consumed, static_cast<cudaStream_t>(stream)) != cudaSuccess)
        throw std::runtime_error("MoE plan: cannot retire batch consumers");
    mc->plan.live = true;
}

bool latent_moe_experts_mmq(const float* routed_in, const ExpertGroup& grp, int resident_base,
                            int gate_type, int up_type, int down_type, int expert_dim, int expert_ff,
                            int n_expert, int k, int n_tok, const int32_t* ids, const float* rw,
                            float swiglu_clamp, float* latent, void* scratch, std::size_t scratch_bytes,
                            void* stream, const int32_t* slot_of, int n_slot, bool accumulate,
                            float* parts_out, const MoeBatchPlan* plan) {
    if (!moe_mmq_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok)) return false;
    // Use contiguous layer weights for full residency and indexed slots for a partial tier.
    if (plan != nullptr && !plan->children.empty()) {
        for (const auto& child : plan->children) {
            ExpertGroup group = grp;
            group.gate = static_cast<const char*>(group.gate) + (std::size_t) child.weight_base * group.gate_stride;
            group.up = static_cast<const char*>(group.up) + (std::size_t) child.weight_base * group.up_stride;
            group.down = static_cast<const char*>(group.down) + (std::size_t) child.weight_base * group.down_stride;
            if (!latent_moe_experts_mmq(routed_in, group, 0, gate_type, up_type, down_type,
                expert_dim, expert_ff, n_expert, k, n_tok, ids, rw, swiglu_clamp, latent,
                scratch, scratch_bytes, stream, slot_of, child.n_slots, accumulate, parts_out, &child)) return false;
        }
        return true;
    }
    const bool by_slot = slot_of != nullptr;
    if (routed_in == nullptr || ids == nullptr || rw == nullptr || latent == nullptr || scratch == nullptr ||
        stream == nullptr || resident_base < 0 || grp.gate == nullptr || grp.up == nullptr ||
        grp.down == nullptr)
        return false;
    const int n_idx = by_slot ? n_slot : n_expert;
    // The ring may hold fewer slots than there are experts. Every mapped slot in
    // the current batch must be within the launch bounds.
    if (n_idx <= 0) return false;

    // C9: Opt-in/A/B Blackwell sm_120a warp-specialized cp.async.bulk + mbarrier MoE prefill
    // (evaluated head-to-head against fused_moe_v2 on PRO 6000 / 5090 before Rule-2 promotion).
    static const bool sm120_ws_moe_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM120_WS_MOE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (sm120_ws_moe_on && plan == nullptr && parts_out == nullptr && !by_slot &&
        gate_type == up_type && sm120_moe::sm120_available() &&
        sm120_moe::ws_type_supported(gate_type) && sm120_moe::ws_type_supported(down_type) &&
        (expert_dim % 256) == 0 && (expert_ff % 256) == 0 && n_tok >= 32) {
        const std::size_t ent_ws = (std::size_t) n_tok * (std::size_t) k;
        const std::size_t need_ws =
            align16((std::size_t) n_idx * 4) + align16((std::size_t) n_idx * 4) +
            align16((std::size_t) (n_idx + 1) * 4) + align16(16) +
            align16(ent_ws * 4) + align16(ent_ws * 4) +
            align16((std::size_t) n_tok * (std::size_t) (expert_dim / 64) * sm120_moe::kWsActBlockBytes) +
            align16(ent_ws * (std::size_t) (expert_ff / 64) * sm120_moe::kWsActBlockBytes) +
            align16(ent_ws * (std::size_t) expert_dim * sizeof(float)) + 256u;
        if (scratch_bytes >= need_ws) {
            const auto st_ws = static_cast<cudaStream_t>(stream);
            char* pw = static_cast<char*>(scratch);
            auto take_ws = [&pw](std::size_t bytes) { void* at = pw; pw += align16(bytes); return at; };
            auto* cnt_w = (int32_t*) take_ws((std::size_t) n_idx * 4);
            auto* cur_w = (int32_t*) take_ws((std::size_t) n_idx * 4);
            auto* bnd_w = (int32_t*) take_ws((std::size_t) (n_idx + 1) * 4);
            auto* dmx_w = (int32_t*) take_ws(16);
            auto* src_w = (int32_t*) take_ws(ent_ws * 4);
            auto* inv_w = (int32_t*) take_ws(ent_ws * 4);
            void* xq_w  = take_ws((std::size_t) n_tok * (std::size_t) (expert_dim / 64) * sm120_moe::kWsActBlockBytes);
            void* hq_w  = take_ws(ent_ws * (std::size_t) (expert_ff / 64) * sm120_moe::kWsActBlockBytes);
            auto* do_w  = (float*) take_ws(ent_ws * (std::size_t) expert_dim * sizeof(float));
            if (cudaMemsetAsync(cnt_w, 0, (std::size_t) n_idx * 4, st_ws) == cudaSuccess) {
                route_count_k<<<grid_for((long long) ent_ws), kBlock, 0, st_ws>>>(ids, (int) ent_ws, n_expert, n_idx, nullptr, cnt_w);
                route_scan_k<<<1, 32, 0, st_ws>>>(cnt_w, n_idx, bnd_w, cur_w, dmx_w);
                route_scatter_k<<<grid_for((long long) ent_ws), kBlock, 0, st_ws>>>(ids, (int) ent_ws, k, n_expert, n_idx, nullptr, cur_w, src_w, inv_w, nullptr);
                if (sm120_moe::quantize_act_ws_q8(routed_in, n_tok, expert_dim, xq_w, stream)) {
                    const std::size_t base_g = (std::size_t) resident_base * grp.gate_stride;
                    const std::size_t base_u = (std::size_t) resident_base * grp.up_stride;
                    const std::size_t base_d = (std::size_t) resident_base * grp.down_stride;
                    sm120_moe::WsMoePrefillParams wp{};
                    wp.act_q8 = xq_w;
                    wp.gate_base = static_cast<const char*>(grp.gate) + base_g;
                    wp.up_base   = static_cast<const char*>(grp.up)   + base_u;
                    wp.down_base = static_cast<const char*>(grp.down) + base_d;
                    wp.gate_stride = grp.gate_stride;
                    wp.up_stride   = grp.up_stride;
                    wp.down_stride = grp.down_stride;
                    wp.gate_type = gate_type;
                    wp.up_type   = up_type;
                    wp.down_type = down_type;
                    wp.n_experts = n_idx;
                    wp.expert_off = bnd_w;
                    wp.row_src = src_w;
                    wp.total_rows = (int) ent_ws;
                    wp.dim = expert_dim;
                    wp.hidden = expert_ff;
                    wp.swiglu_clamp = swiglu_clamp;
                    wp.inter_q8 = hq_w;
                    wp.down_out = do_w;
                    if (sm120_moe::run_ws_moe_gu_swiglu(wp, stream) && sm120_moe::run_ws_moe_down(wp, stream)) {
                        moe_combine_rows_k<<<grid_for((long long) expert_dim * n_tok), kBlock, 0, st_ws>>>(
                            do_w, inv_w, rw, k, expert_dim, n_tok, latent, accumulate ? 1 : 0);
                        if (cudaGetLastError() == cudaSuccess) return true;
                    }
                }
            }
        }
    }

    // Rewrite #1 + #3 + Phase B (46-2 Volta/Turing & 46-3 Ampere sm_86):
    // Zero-sync GPU-grouped fused Gate+Up+Clamped-SwiGLU+Q8 MoE prefill.
    if (fused_v2_enabled() && plan == nullptr && parts_out == nullptr) {
        const std::size_t base_g = by_slot ? 0 : (std::size_t) resident_base * grp.gate_stride;
        const std::size_t base_u = by_slot ? 0 : (std::size_t) resident_base * grp.up_stride;
        const std::size_t base_d = by_slot ? 0 : (std::size_t) resident_base * grp.down_stride;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // 46-2: Volta (sm_70) & Turing TC (sm_75) zero-sync fused MoE v2!
        if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available() &&
            fused_moe_legacy_v2::supported_triplet(gate_type, up_type, down_type)) {
            fused_moe_legacy_v2::LaunchParams lpl{};
            lpl.routed_in = routed_in;
            lpl.weights.gate_base = static_cast<const char*>(grp.gate) + base_g;
            lpl.weights.up_base   = static_cast<const char*>(grp.up)   + base_u;
            lpl.weights.down_base = static_cast<const char*>(grp.down) + base_d;
            lpl.weights.gate_stride = grp.gate_stride;
            lpl.weights.up_stride   = grp.up_stride;
            lpl.weights.down_stride = grp.down_stride;
            lpl.gate_type = gate_type;
            lpl.up_type   = up_type;
            lpl.down_type = down_type;
            lpl.dim       = expert_dim;
            lpl.hidden    = expert_ff;
            lpl.n_expert  = n_expert;
            lpl.n_slot    = n_idx;
            lpl.slot_of   = slot_of;
            lpl.top_k     = k;
            lpl.n_tok     = n_tok;
            lpl.ids       = ids;
            lpl.rw        = rw;
            lpl.swiglu_clamp = swiglu_clamp;
            lpl.latent_out = latent;
            lpl.accumulate = accumulate;
            lpl.fused_scatter_add = false;
            lpl.dm16 = fused_v2_dm16();
            lpl.scratch = scratch;
            lpl.scratch_bytes = scratch_bytes;
            if (fused_moe_legacy_v2::can_run(lpl) && fused_moe_legacy_v2::run_fused_moe_legacy(lpl, stream)) {
                if (!by_slot || n_idx == n_expert) {
                    const auto tb = fused_moe_legacy_v2::group_tables_view(scratch, (std::int64_t) n_tok * k, n_idx);
                    record_cnt_ptr_async(moe_ctx(), tb.cnt, n_idx, static_cast<cudaStream_t>(stream));
                }
                return true;
            }
        }
        // 46-3: Ampere sm_86 high-occupancy 64x128 2-stage L2-swizzled MoE (batched Q3_K Super-MoE default)!
        if (sm86_moe_v2_selected(gate_type, up_type, down_type, n_tok, k, n_idx)) {
            ampere_sm86::MoeLaunchParams mp{};
            mp.routed_in = routed_in;
            mp.weights.gate_base = static_cast<const char*>(grp.gate) + base_g;
            mp.weights.up_base   = static_cast<const char*>(grp.up)   + base_u;
            mp.weights.down_base = static_cast<const char*>(grp.down) + base_d;
            mp.weights.gate_stride = grp.gate_stride;
            mp.weights.up_stride   = grp.up_stride;
            mp.weights.down_stride = grp.down_stride;
            mp.gate_type = gate_type;
            mp.up_type   = up_type;
            mp.down_type = down_type;
            mp.dim       = expert_dim;
            mp.hidden    = expert_ff;
            mp.n_expert  = n_expert;
            mp.n_slot    = n_idx;
            mp.slot_of   = slot_of;
            mp.top_k     = k;
            mp.n_tok     = n_tok;
            mp.ids       = ids;
            mp.rw        = rw;
            mp.swiglu_clamp = swiglu_clamp;
            mp.latent_out = latent;
            mp.accumulate = accumulate;
            mp.dm16 = fused_v2_dm16();
            mp.scratch = scratch;
            mp.scratch_bytes = scratch_bytes;
            if (ampere_sm86::can_run_moe(mp) && ampere_sm86::run_sm86_moe(mp, stream)) {
                if (!by_slot || n_idx == n_expert) {
                    const auto tb = ampere_sm86::moe_group_tables_view(scratch, (std::int64_t) n_tok * k, n_idx);
                    record_cnt_ptr_async(moe_ctx(), tb.cnt, n_idx, static_cast<cudaStream_t>(stream));
                }
                return true;
            }
        }
#endif
        FM2::LaunchParams lp{};
        lp.routed_in = routed_in;
        lp.weights.gate_base = static_cast<const char*>(grp.gate) + base_g;
        lp.weights.up_base = static_cast<const char*>(grp.up) + base_u;
        lp.weights.down_base = static_cast<const char*>(grp.down) + base_d;
        lp.weights.gate_stride = grp.gate_stride;
        lp.weights.up_stride = grp.up_stride;
        lp.weights.down_stride = grp.down_stride;
        lp.gate_type = gate_type;
        lp.up_type = up_type;
        lp.down_type = down_type;
        lp.dim = expert_dim;
        lp.hidden = expert_ff;
        lp.n_expert = n_expert;
        lp.n_slot = n_idx;
        lp.slot_of = slot_of;
        lp.top_k = k;
        lp.n_tok = n_tok;
        lp.ids = ids;
        lp.rw = rw;
        lp.swiglu_clamp = swiglu_clamp;
        lp.latent_out = latent;
        lp.accumulate = accumulate;
        lp.dm16 = fused_v2_dm16();
        lp.backend = fused_v2_backend();
        lp.scratch = scratch;
        lp.scratch_bytes = scratch_bytes;
        if (FM2::can_run(lp) && FM2::run_fused_moe(lp, stream)) {
            if (!by_slot || n_idx == n_expert) {
                record_fused_v2_counts_async(moe_ctx(), scratch, (std::int64_t) n_tok * k, n_idx,
                                             static_cast<cudaStream_t>(stream));
            }
            return true;
        }
    }

    const int row_cap = plan != nullptr ? plan->workspace_rows : 0;
    if (scratch_bytes < latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_idx, k, n_tok, row_cap))
        return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t ent = (std::size_t) n_tok * (std::size_t) k;
    const std::size_t work = row_cap > 0 ? std::min(ent, (std::size_t) row_cap) : ent;
    char* p = static_cast<char*>(scratch);
    const auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += align16(bytes);
        return at;
    };
    auto* cnt = (int32_t*) take((std::size_t) n_idx * 4);
    auto* cur = (int32_t*) take((std::size_t) n_idx * 4);
    auto* bounds = (int32_t*) take((std::size_t) (n_idx + 1) * 4);
    auto* d_max = (int32_t*) take(16);
    auto* src = (int32_t*) take(ent * 4);
    auto* inv = (int32_t*) take(ent * 4);
    auto* row_entry = (int32_t*) take(ent * 4);
    auto* ident = (int32_t*) take(ent * 4);
    void* xq = take(MMQ::q8_bytes((std::int64_t) work, expert_dim));
    void* hq = take(MMQ::q8_bytes((std::int64_t) work, expert_ff));
    const std::size_t g_bytes = align16(work * (std::size_t) expert_ff * 4);
    const std::size_t mat_bytes = std::max(g_bytes * 2u, align16(work * (std::size_t) expert_dim * 4));
    auto* mat_buf = (char*) take(mat_bytes);
    auto* g_out = (float*) mat_buf;
    auto* u_out = (float*) (mat_buf + g_bytes);
    // SwiGLU overwrites gate in place; down projection writes d_out after quantize(h_out -> hq).
    float* h_out = g_out;
    float* d_out = g_out;

    static const bool active_scatter = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_ROW_SCATTER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    std::int64_t max_rows = 0, n_row = 0;
    const int32_t* host_counts_ptr = nullptr;
    if (plan != nullptr) {
        if (plan->n_slots != n_idx || parts_out == nullptr)
            throw std::runtime_error("MoE plan: batch extent mismatch");
        bounds = plan->bounds; src = plan->src; ident = plan->identity; row_entry = plan->entries;
        max_rows = plan->max_rows; n_row = plan->n_rows;
        if (plan->xq) xq = plan->xq;
        if ((int) plan->host_counts.size() == n_idx) host_counts_ptr = plan->host_counts.data();
    } else {
    // ---- sort the (token, pick) entries by expert, on the device
    if (cudaMemsetAsync(cnt, 0, (std::size_t) n_idx * 4, st) != cudaSuccess) return false;
    route_count_k<<<grid_for((long long) ent), kBlock, 0, st>>>(ids, (int) ent, n_expert, n_idx, slot_of, cnt);
    route_scan_k<<<1, 32, 0, st>>>(cnt, n_idx, bounds, cur, d_max);
    route_scatter_k<<<grid_for((long long) ent), kBlock, 0, st>>>(ids, (int) ent, k, n_expert, n_idx, slot_of,
                                                                 cur, src, inv, active_scatter ? row_entry : nullptr);
    MMQ::iota(ident, (std::int64_t) ent, st);

    // Read back per-expert row counts in the same single sync to size the grid and enable
    // zero-empty-CTA multi-bucket tile dispatch (0 extra host syncs).
    if (mc->pinned_cnt_cap < n_idx) {
        if (mc->pinned_cnt) { cudaFreeHost(mc->pinned_cnt); mc->pinned_cnt = nullptr; mc->pinned_cnt_cap = 0; }
        if (cudaHostAlloc((void**)&mc->pinned_cnt, (std::size_t) n_idx * sizeof(int32_t),
                          strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess)
            mc->pinned_cnt_cap = n_idx;
        else
            cudaGetLastError();
    }
    if (mc->pinned_cnt != nullptr && mc->pinned_cnt_cap >= n_idx) {
        if (cudaMemcpyAsync(mc->pinned_cnt, cnt, (std::size_t) n_idx * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        for (int ei = 0; ei < n_idx; ++ei) {
            const int32_t c = mc->pinned_cnt[ei];
            n_row += c;
            if (c > max_rows) max_rows = c;
        }
        mc->last_cnt_n = n_idx;
        host_counts_ptr = mc->pinned_cnt;
    } else {
        if (cudaMemcpyAsync(mc->pinned, d_max, 8, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        max_rows = (std::int64_t) mc->pinned[0];
        n_row = (std::int64_t) mc->pinned[1];
    }
    if (max_rows <= 0 || n_row <= 0) return false;  // nothing landed: let the caller take the known-good path

    // ---- the activation rows, gathered by `src` as they are quantised


    }
    if (n_row <= 0 || max_rows <= 0 || (std::size_t) n_row > work) return false;
    if (plan == nullptr || plan->xq == nullptr)
        MMQ::quantize(routed_in, src, xq, gate_type, expert_dim, expert_dim, n_row, st);

    // ---- gate and up: two Products over the tier IN PLACE, one per plane. `resident_base` makes the
    // router's own expert id the plane offset (prefill_moe.hpp).
    const auto product = [&](const void* w, int type, std::int64_t rows, std::int64_t cols,
                             std::size_t stride, const void* x, float* dst) {
        MMQ::Product pr;
        pr.w = w;
        pr.type = type;
        pr.w_rows = rows;
        pr.w_cols = cols;
        pr.expert_bytes = stride;
        pr.n = n_idx;
        pr.xq = x;
        pr.bounds = bounds;
        pr.ids = ident;
        pr.total_rows = n_row;
        if (plan != nullptr && plan->xq != nullptr && x == plan->xq) {
            // Shared quantization uses the complete chunk's K-block-major row stride. Absolute bounds
            // select this group's rows, while ids write its gate/up outputs into local scratch rows.
            pr.bounds = plan->absolute_bounds;
            pr.ids = plan->quant_ids;
            pr.total_rows = plan->total_rows;
        }
        pr.max_rows = max_rows;
        // Size the grid for the busiest expert but choose tile width for typical occupancy.
        pr.opt_rows = plan != nullptr && plan->tile_rows_hint >= 0 ? plan->tile_rows_hint
                      : tile_opt_rows(n_row, n_idx, max_rows);
        pr.host_counts = host_counts_ptr;
        pr.dst = dst;
        pr.ld_dst = rows;
        mc->mctx->run(pr, st);
    };
    // BY SLOT: the plane base is the pool's, not the block's - `slot_of` already returns a pool-local slot,
    // so adding `resident_base` again would shift every address by a block.
    const std::size_t base_g = by_slot ? 0 : (std::size_t) resident_base * grp.gate_stride;
    const std::size_t base_u = by_slot ? 0 : (std::size_t) resident_base * grp.up_stride;
    const std::size_t base_d = by_slot ? 0 : (std::size_t) resident_base * grp.down_stride;
    product(static_cast<const char*>(grp.gate) + base_g, gate_type,
            expert_ff, expert_dim, grp.gate_stride, xq, g_out);
    product(static_cast<const char*>(grp.up) + base_u, up_type,
            expert_ff, expert_dim, grp.up_stride, xq, u_out);

    // Run SwiGLU and the down projection only for rows present in this batch.
    swiglu_clamp_rows_k<<<grid_for((long long) (n_row * (std::size_t) expert_ff)), kBlock, 0, st>>>(
        g_out, u_out, h_out, (long long) (n_row * (std::size_t) expert_ff), swiglu_clamp);
    // Task 14b (opt-in STRATA_HY4_FLASH_SM120_PREFILL=1): route busy Hy4.1 experts (M_e >= 32)
    // through Blackwell TMA INT8 prefill_sm120.cuh on the down projection [1536, 1536] when all
    // active experts qualify, falling back seamlessly to pgemm for sparse/small-M batches.
    bool sm120_down_done = false;
    if (own::sm120_prefill_enabled() && expert_dim == 1536 && expert_ff == 1536 &&
        plan == nullptr && !by_slot && max_rows >= 32 && max_rows <= 2048) {
        if (mc->pinned_cnt_cap < n_idx) {
            if (mc->pinned_cnt) { cudaFreeHost(mc->pinned_cnt); mc->pinned_cnt = nullptr; mc->pinned_cnt_cap = 0; }
            if (cudaHostAlloc((void**)&mc->pinned_cnt, (std::size_t) n_idx * sizeof(int32_t),
                              strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess)
                mc->pinned_cnt_cap = n_idx;
        }
        if (mc->pinned_cnt != nullptr &&
            cudaMemcpyAsync(mc->pinned_cnt, cnt, (std::size_t) n_idx * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) == cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess) {
            bool all_big = true;
            int n_active = 0;
            for (int e = 0; e < n_idx; ++e) {
                const int ce = mc->pinned_cnt[e];
                if (ce > 0) {
                    ++n_active;
                    if (ce < 32 || ce > 2048) { all_big = false; break; }
                }
            }
            if (all_big && n_active > 0) {
                bool ok14b = true;
                int pos = 0;
                const char* d_base = static_cast<const char*>(grp.down) + base_d;
                for (int e = 0; e < n_idx && ok14b; ++e) {
                    const int ce = mc->pinned_cnt[e];
                    if (ce <= 0) continue;
                    ok14b = own::sm120_prefill_single_expert(
                        down_type, /*is_gate_up=*/false,
                        d_base + static_cast<std::size_t>(e) * grp.down_stride,
                        h_out + static_cast<std::size_t>(pos) * expert_ff,
                        d_out + static_cast<std::size_t>(pos) * expert_dim,
                        ce, st);
                    pos += ce;
                }
                sm120_down_done = ok14b;
            }
        }
    }
    if (!sm120_down_done) {
        MMQ::quantize(h_out, nullptr, hq, down_type, expert_ff, expert_ff, n_row, st);
        product(static_cast<const char*>(grp.down) + base_d, down_type,
                expert_dim, expert_ff, grp.down_stride, hq, d_out);
    }

    // ---- back to token order. `parts_out` means the caller will run the original combine itself once
    // every batch has scattered; see `moe_scatter_parts_k` on why that is not optional.
    if (parts_out != nullptr) {
        if (active_scatter || plan != nullptr)
            moe_scatter_active_k<<<grid_for((long long) expert_dim * n_row), kBlock, 0, st>>>(
                d_out, row_entry, expert_dim, (int) n_row, parts_out);
        else
            moe_scatter_parts_k<<<grid_for((long long) expert_dim * (std::size_t) ent), kBlock, 0, st>>>(
                d_out, inv, expert_dim, (int) ent, parts_out);
    } else {
        moe_combine_rows_k<<<grid_for((long long) expert_dim * n_tok), kBlock, 0, st>>>(
            d_out, inv, rw, k, expert_dim, n_tok, latent, accumulate ? 1 : 0);
    }

    if (plan != nullptr) moe_finish_batches(stream);
    return cudaGetLastError() == cudaSuccess;
}

bool latent_moe_experts_fused_v2_ptrs(const float* routed_in, const ExpertGroup& grp,
                                      const int32_t* host_slot_of,
                                      int gate_type, int up_type, int down_type, int expert_dim, int expert_ff,
                                      int n_expert, int k, int n_tok, const int32_t* ids, const float* rw,
                                      float swiglu_clamp, float* latent, void* scratch, std::size_t scratch_bytes,
                                      void* stream, bool accumulate) {
    if (!fused_v2_enabled() || !moe_fused_v2_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok))
        return false;
    if (routed_in == nullptr || host_slot_of == nullptr || ids == nullptr || rw == nullptr ||
        latent == nullptr || scratch == nullptr || stream == nullptr || n_expert <= 0 || n_expert > 4096 ||
        grp.gate == nullptr || grp.up == nullptr || grp.down == nullptr)
        return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const std::size_t ptr_arr_b = align16((std::size_t) n_expert * sizeof(const void*));
    const std::size_t mask_arr_b = align16((std::size_t) n_expert * sizeof(int32_t));
    const std::size_t total_b = 3u * ptr_arr_b + mask_arr_b;
    if (mc->ptr_cap < total_b) {
        for (int i = 0; i < MoeCtx::kPtrRing; ++i) {
            if (mc->ptr_pending[i] && mc->ptr_ev[i] != nullptr) {
                (void) cudaEventSynchronize(mc->ptr_ev[i]);
                mc->ptr_pending[i] = false;
            }
            if (mc->ptr_dev[i]) { cudaFree(mc->ptr_dev[i]); mc->ptr_dev[i] = nullptr; }
            if (mc->ptr_host[i]) { cudaFreeHost(mc->ptr_host[i]); mc->ptr_host[i] = nullptr; }
        }
        mc->ptr_cap = 0;
        for (int i = 0; i < MoeCtx::kPtrRing; ++i) {
            if (cudaMalloc(&mc->ptr_dev[i], total_b) != cudaSuccess ||
                cudaHostAlloc(&mc->ptr_host[i], total_b,
                              strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        mc->ptr_cap = total_b;
    }

    const int ring = mc->ptr_next;
    mc->ptr_next = (mc->ptr_next + 1) % MoeCtx::kPtrRing;
    if (mc->ptr_pending[ring] && mc->ptr_ev[ring] != nullptr) {
        (void) cudaEventSynchronize(mc->ptr_ev[ring]);
        mc->ptr_pending[ring] = false;
    }
    auto* hb = static_cast<char*>(mc->ptr_host[ring]);
    auto* db = static_cast<char*>(mc->ptr_dev[ring]);
    auto* h_g = reinterpret_cast<const void**>(hb);
    auto* h_u = reinterpret_cast<const void**>(hb + ptr_arr_b);
    auto* h_d = reinterpret_cast<const void**>(hb + 2u * ptr_arr_b);
    auto* h_m = reinterpret_cast<int32_t*>(hb + 3u * ptr_arr_b);
    const auto* gb = static_cast<const char*>(grp.gate);
    const auto* ub = static_cast<const char*>(grp.up);
    const auto* dbase = static_cast<const char*>(grp.down);
    for (int e = 0; e < n_expert; ++e) {
        const int32_t sl = host_slot_of[e];
        if (sl >= 0) {
            h_m[e] = e;
            h_g[e] = gb + (std::size_t) sl * grp.gate_stride;
            h_u[e] = ub + (std::size_t) sl * grp.up_stride;
            h_d[e] = dbase + (std::size_t) sl * grp.down_stride;
        } else {
            h_m[e] = -1;
            h_g[e] = gb;
            h_u[e] = ub;
            h_d[e] = dbase;
        }
    }
    const auto st = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(db, hb, total_b, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    auto record_ring_ev = [&]() {
        if (mc->ptr_ev[ring] == nullptr) (void) cudaEventCreateWithFlags(&mc->ptr_ev[ring], cudaEventDisableTiming);
        if (mc->ptr_ev[ring] != nullptr && cudaEventRecord(mc->ptr_ev[ring], st) == cudaSuccess)
            mc->ptr_pending[ring] = true;
    };
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available() &&
        fused_moe_legacy_v2::supported_triplet(gate_type, up_type, down_type)) {
        fused_moe_legacy_v2::LaunchParams lpl{};
        lpl.routed_in = routed_in;
        lpl.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
        lpl.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
        lpl.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
        lpl.gate_type = gate_type; lpl.up_type = up_type; lpl.down_type = down_type;
        lpl.dim = expert_dim; lpl.hidden = expert_ff;
        lpl.n_expert = n_expert; lpl.n_slot = n_expert;
        lpl.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
        lpl.top_k = k; lpl.n_tok = n_tok; lpl.ids = ids; lpl.rw = rw;
        lpl.swiglu_clamp = swiglu_clamp; lpl.latent_out = latent; lpl.accumulate = accumulate;
        lpl.fused_scatter_add = false; lpl.dm16 = fused_v2_dm16();
        lpl.scratch = scratch; lpl.scratch_bytes = scratch_bytes;
        if (fused_moe_legacy_v2::can_run(lpl) && fused_moe_legacy_v2::run_fused_moe_legacy(lpl, stream)) {
            record_ring_ev();
            return true;
        }
    }
    if (sm86_moe_v2_selected(gate_type, up_type, down_type, n_tok, k, n_expert)) {
        ampere_sm86::MoeLaunchParams mp{};
        mp.routed_in = routed_in;
        mp.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
        mp.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
        mp.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
        mp.gate_type = gate_type; mp.up_type = up_type; mp.down_type = down_type;
        mp.dim = expert_dim; mp.hidden = expert_ff;
        mp.n_expert = n_expert; mp.n_slot = n_expert;
        mp.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
        mp.top_k = k; mp.n_tok = n_tok; mp.ids = ids; mp.rw = rw;
        mp.swiglu_clamp = swiglu_clamp; mp.latent_out = latent; mp.accumulate = accumulate;
        mp.dm16 = fused_v2_dm16();
        mp.scratch = scratch; mp.scratch_bytes = scratch_bytes;
        if (ampere_sm86::can_run_moe(mp) && ampere_sm86::run_sm86_moe(mp, stream)) {
            record_ring_ev();
            return true;
        }
    }
#endif

    FM2::LaunchParams lp{};
    lp.routed_in = routed_in;
    lp.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
    lp.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
    lp.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
    lp.gate_type = gate_type;
    lp.up_type = up_type;
    lp.down_type = down_type;
    lp.dim = expert_dim;
    lp.hidden = expert_ff;
    lp.n_expert = n_expert;
    lp.n_slot = n_expert;
    lp.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
    lp.top_k = k;
    lp.n_tok = n_tok;
    lp.ids = ids;
    lp.rw = rw;
    lp.swiglu_clamp = swiglu_clamp;
    lp.latent_out = latent;
    lp.accumulate = accumulate;
    lp.dm16 = fused_v2_dm16();
    lp.backend = fused_v2_backend();
    lp.scratch = scratch;
    lp.scratch_bytes = scratch_bytes;
    const bool ok = FM2::can_run(lp) && FM2::run_fused_moe(lp, stream);
    record_ring_ev();
    return ok;
}

bool latent_moe_experts_fused_v2_mixed(const float* routed_in,
                                       const void* const* h_gate_ptrs,
                                       const void* const* h_up_ptrs,
                                       const void* const* h_down_ptrs,
                                       const int32_t* h_slot_mask,
                                       int gate_type, int up_type, int down_type, int expert_dim, int expert_ff,
                                       int n_expert, int k, int n_tok, const int32_t* ids, const float* rw,
                                       float swiglu_clamp, float* latent, void* scratch, std::size_t scratch_bytes,
                                       void* stream, bool accumulate) {
    if (!fused_v2_enabled() || !moe_fused_v2_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok))
        return false;
    if (routed_in == nullptr || h_gate_ptrs == nullptr || h_up_ptrs == nullptr || h_down_ptrs == nullptr ||
        h_slot_mask == nullptr || ids == nullptr || rw == nullptr || latent == nullptr ||
        scratch == nullptr || stream == nullptr || n_expert <= 0 || n_expert > 4096)
        return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const std::size_t ptr_arr_b = align16((std::size_t) n_expert * sizeof(const void*));
    const std::size_t mask_arr_b = align16((std::size_t) n_expert * sizeof(int32_t));
    const std::size_t total_b = 3u * ptr_arr_b + mask_arr_b;
    if (mc->ptr_cap < total_b) {
        for (int i = 0; i < MoeCtx::kPtrRing; ++i) {
            if (mc->ptr_pending[i] && mc->ptr_ev[i] != nullptr) {
                (void) cudaEventSynchronize(mc->ptr_ev[i]);
                mc->ptr_pending[i] = false;
            }
            if (mc->ptr_dev[i]) { cudaFree(mc->ptr_dev[i]); mc->ptr_dev[i] = nullptr; }
            if (mc->ptr_host[i]) { cudaFreeHost(mc->ptr_host[i]); mc->ptr_host[i] = nullptr; }
        }
        mc->ptr_cap = 0;
        for (int i = 0; i < MoeCtx::kPtrRing; ++i) {
            if (cudaMalloc(&mc->ptr_dev[i], total_b) != cudaSuccess ||
                cudaHostAlloc(&mc->ptr_host[i], total_b,
                              strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        mc->ptr_cap = total_b;
    }

    const int ring = mc->ptr_next;
    mc->ptr_next = (mc->ptr_next + 1) % MoeCtx::kPtrRing;
    if (mc->ptr_pending[ring] && mc->ptr_ev[ring] != nullptr) {
        (void) cudaEventSynchronize(mc->ptr_ev[ring]);
        mc->ptr_pending[ring] = false;
    }
    auto* hb = static_cast<char*>(mc->ptr_host[ring]);
    auto* db = static_cast<char*>(mc->ptr_dev[ring]);
    std::memcpy(hb,                  h_gate_ptrs, (std::size_t) n_expert * sizeof(const void*));
    std::memcpy(hb + ptr_arr_b,      h_up_ptrs,   (std::size_t) n_expert * sizeof(const void*));
    std::memcpy(hb + 2u * ptr_arr_b, h_down_ptrs, (std::size_t) n_expert * sizeof(const void*));
    std::memcpy(hb + 3u * ptr_arr_b, h_slot_mask, (std::size_t) n_expert * sizeof(int32_t));

    const auto st = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(db, hb, total_b, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    auto record_ring_ev = [&]() {
        if (mc->ptr_ev[ring] == nullptr) (void) cudaEventCreateWithFlags(&mc->ptr_ev[ring], cudaEventDisableTiming);
        if (mc->ptr_ev[ring] != nullptr && cudaEventRecord(mc->ptr_ev[ring], st) == cudaSuccess)
            mc->ptr_pending[ring] = true;
    };

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available() &&
        fused_moe_legacy_v2::supported_triplet(gate_type, up_type, down_type)) {
        fused_moe_legacy_v2::LaunchParams lpl{};
        lpl.routed_in = routed_in;
        lpl.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
        lpl.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
        lpl.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
        lpl.gate_type = gate_type; lpl.up_type = up_type; lpl.down_type = down_type;
        lpl.dim = expert_dim; lpl.hidden = expert_ff;
        lpl.n_expert = n_expert; lpl.n_slot = n_expert;
        lpl.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
        lpl.top_k = k; lpl.n_tok = n_tok; lpl.ids = ids; lpl.rw = rw;
        lpl.swiglu_clamp = swiglu_clamp; lpl.latent_out = latent; lpl.accumulate = accumulate;
        lpl.fused_scatter_add = false; lpl.dm16 = fused_v2_dm16();
        lpl.scratch = scratch; lpl.scratch_bytes = scratch_bytes;
        if (fused_moe_legacy_v2::can_run(lpl) && fused_moe_legacy_v2::run_fused_moe_legacy(lpl, stream)) {
            record_ring_ev();
            return true;
        }
    }
    if (sm86_moe_v2_selected(gate_type, up_type, down_type, n_tok, k, n_expert)) {
        ampere_sm86::MoeLaunchParams mp{};
        mp.routed_in = routed_in;
        mp.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
        mp.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
        mp.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
        mp.gate_type = gate_type; mp.up_type = up_type; mp.down_type = down_type;
        mp.dim = expert_dim; mp.hidden = expert_ff;
        mp.n_expert = n_expert; mp.n_slot = n_expert;
        mp.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
        mp.top_k = k; mp.n_tok = n_tok; mp.ids = ids; mp.rw = rw;
        mp.swiglu_clamp = swiglu_clamp; mp.latent_out = latent; mp.accumulate = accumulate;
        mp.dm16 = fused_v2_dm16();
        mp.scratch = scratch; mp.scratch_bytes = scratch_bytes;
        if (ampere_sm86::can_run_moe(mp) && ampere_sm86::run_sm86_moe(mp, stream)) {
            record_ring_ev();
            return true;
        }
    }
#endif

    FM2::LaunchParams lp{};
    lp.routed_in = routed_in;
    lp.weights.gate_ptrs = reinterpret_cast<const void* const*>(db);
    lp.weights.up_ptrs   = reinterpret_cast<const void* const*>(db + ptr_arr_b);
    lp.weights.down_ptrs = reinterpret_cast<const void* const*>(db + 2u * ptr_arr_b);
    lp.gate_type = gate_type;
    lp.up_type = up_type;
    lp.down_type = down_type;
    lp.dim = expert_dim;
    lp.hidden = expert_ff;
    lp.n_expert = n_expert;
    lp.n_slot = n_expert;
    lp.slot_of = reinterpret_cast<const int32_t*>(db + 3u * ptr_arr_b);
    lp.top_k = k;
    lp.n_tok = n_tok;
    lp.ids = ids;
    lp.rw = rw;
    lp.swiglu_clamp = swiglu_clamp;
    lp.latent_out = latent;
    lp.accumulate = accumulate;
    lp.dm16 = fused_v2_dm16();
    lp.backend = fused_v2_backend();
    lp.scratch = scratch;
    lp.scratch_bytes = scratch_bytes;
    const bool ok = FM2::can_run(lp) && FM2::run_fused_moe(lp, stream);
    record_ring_ev();
    return ok;
}

bool latent_moe_experts_mmq_sliced(const float* routed_in, const ExpertGroup& grp,
                                   int gate_type, int up_type, int down_type, int expert_dim, int expert_ff,
                                   int n_expert, int k, int n_tok, const int32_t* ids, const float* rw,
                                   float swiglu_clamp, float* latent, float* parts_buf, int row_cap,
                                   void* scratch, std::size_t scratch_bytes, void* stream) {
    if (!moe_mmq_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok)) return false;
    if (routed_in == nullptr || ids == nullptr || rw == nullptr || latent == nullptr || scratch == nullptr ||
        stream == nullptr || grp.gate == nullptr || grp.up == nullptr || grp.down == nullptr)
        return false;
    // Rewrite #1 + #3 + Phase B (46-2 / 46-3): fused MoE handles the full super-MoE batch in ONE unsliced,
    // zero-host-sync pass using only 320 MiB scratch (0 parts_buf needed!).
    if (fused_v2_enabled()) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (fused_moe_legacy_v2_enabled() && fused_moe_legacy_v2::available() &&
            fused_moe_legacy_v2::supported_triplet(gate_type, up_type, down_type)) {
            fused_moe_legacy_v2::LaunchParams lpl{};
            lpl.routed_in = routed_in;
            lpl.weights.gate_base = grp.gate; lpl.weights.up_base = grp.up; lpl.weights.down_base = grp.down;
            lpl.weights.gate_stride = grp.gate_stride; lpl.weights.up_stride = grp.up_stride; lpl.weights.down_stride = grp.down_stride;
            lpl.gate_type = gate_type; lpl.up_type = up_type; lpl.down_type = down_type;
            lpl.dim = expert_dim; lpl.hidden = expert_ff;
            lpl.n_expert = n_expert; lpl.n_slot = n_expert;
            lpl.top_k = k; lpl.n_tok = n_tok; lpl.ids = ids; lpl.rw = rw;
            lpl.swiglu_clamp = swiglu_clamp; lpl.latent_out = latent; lpl.accumulate = false;
            lpl.fused_scatter_add = false; lpl.dm16 = fused_v2_dm16();
            lpl.scratch = scratch; lpl.scratch_bytes = scratch_bytes;
            if (fused_moe_legacy_v2::can_run(lpl) && fused_moe_legacy_v2::run_fused_moe_legacy(lpl, stream)) {
                const auto tb = fused_moe_legacy_v2::group_tables_view(scratch, (std::int64_t) n_tok * k, n_expert);
                record_cnt_ptr_async(moe_ctx(), tb.cnt, n_expert, static_cast<cudaStream_t>(stream));
                return true;
            }
        }
        if (sm86_moe_v2_selected(gate_type, up_type, down_type, n_tok, k, n_expert)) {
            ampere_sm86::MoeLaunchParams mp{};
            mp.routed_in = routed_in;
            mp.weights.gate_base = grp.gate; mp.weights.up_base = grp.up; mp.weights.down_base = grp.down;
            mp.weights.gate_stride = grp.gate_stride; mp.weights.up_stride = grp.up_stride; mp.weights.down_stride = grp.down_stride;
            mp.gate_type = gate_type; mp.up_type = up_type; mp.down_type = down_type;
            mp.dim = expert_dim; mp.hidden = expert_ff;
            mp.n_expert = n_expert; mp.n_slot = n_expert;
            mp.top_k = k; mp.n_tok = n_tok; mp.ids = ids; mp.rw = rw;
            mp.swiglu_clamp = swiglu_clamp; mp.latent_out = latent; mp.accumulate = false;
            mp.dm16 = fused_v2_dm16();
            mp.scratch = scratch; mp.scratch_bytes = scratch_bytes;
            if (ampere_sm86::can_run_moe(mp) && ampere_sm86::run_sm86_moe(mp, stream)) {
                const auto tb = ampere_sm86::moe_group_tables_view(scratch, (std::int64_t) n_tok * k, n_expert);
                record_cnt_ptr_async(moe_ctx(), tb.cnt, n_expert, static_cast<cudaStream_t>(stream));
                return true;
            }
        }
#endif
        FM2::LaunchParams lp{};
        lp.routed_in = routed_in;
        lp.weights.gate_base = grp.gate;
        lp.weights.up_base = grp.up;
        lp.weights.down_base = grp.down;
        lp.weights.gate_stride = grp.gate_stride;
        lp.weights.up_stride = grp.up_stride;
        lp.weights.down_stride = grp.down_stride;
        lp.gate_type = gate_type;
        lp.up_type = up_type;
        lp.down_type = down_type;
        lp.dim = expert_dim;
        lp.hidden = expert_ff;
        lp.n_expert = n_expert;
        lp.n_slot = n_expert;
        lp.top_k = k;
        lp.n_tok = n_tok;
        lp.ids = ids;
        lp.rw = rw;
        lp.swiglu_clamp = swiglu_clamp;
        lp.latent_out = latent;
        lp.accumulate = false;
        lp.dm16 = fused_v2_dm16();
        lp.backend = fused_v2_backend();
        lp.scratch = scratch;
        lp.scratch_bytes = scratch_bytes;
        if (FM2::can_run(lp) && FM2::run_fused_moe(lp, stream)) {
            record_fused_v2_counts_async(moe_ctx(), scratch, (std::int64_t) n_tok * k, n_expert,
                                         static_cast<cudaStream_t>(stream));
            return true;
        }
    }
    const std::size_t ent = (std::size_t) n_tok * (std::size_t) k;
    if ((row_cap <= 0 || ent <= (std::size_t) row_cap) &&
        scratch_bytes >= latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok, 0)) {
        return latent_moe_experts_mmq(routed_in, grp, 0, gate_type, up_type, down_type, expert_dim, expert_ff,
                                      n_expert, k, n_tok, ids, rw, swiglu_clamp, latent,
                                      scratch, scratch_bytes, stream);
    }
    if (parts_buf == nullptr || row_cap <= 0) return false;
    if (scratch_bytes < latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok, row_cap))
        return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;
    if (mc->pinned_cnt_cap < n_expert) {
        if (mc->pinned_cnt) { cudaFreeHost(mc->pinned_cnt); mc->pinned_cnt = nullptr; mc->pinned_cnt_cap = 0; }
        if (cudaHostAlloc((void**)&mc->pinned_cnt, (std::size_t) n_expert * sizeof(int32_t),
                          strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess)
            return false;
        mc->pinned_cnt_cap = n_expert;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t work = std::min(ent, (std::size_t) row_cap);
    char* p = static_cast<char*>(scratch);
    const auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += align16(bytes);
        return at;
    };
    auto* cnt = (int32_t*) take((std::size_t) n_expert * 4);
    auto* cur = (int32_t*) take((std::size_t) n_expert * 4);
    auto* bounds = (int32_t*) take((std::size_t) (n_expert + 1) * 4);
    auto* d_max = (int32_t*) take(16);
    auto* src = (int32_t*) take(ent * 4);
    (void) take(ent * 4);
    auto* row_entry = (int32_t*) take(ent * 4);
    auto* ident = (int32_t*) take(ent * 4);
    void* xq = take(MMQ::q8_bytes((std::int64_t) work, expert_dim));
    void* hq = take(MMQ::q8_bytes((std::int64_t) work, expert_ff));
    const std::size_t g_bytes = align16(work * (std::size_t) expert_ff * 4);
    const std::size_t mat_bytes = std::max(g_bytes * 2u, align16(work * (std::size_t) expert_dim * 4));
    auto* mat_buf = (char*) take(mat_bytes);
    auto* g_out = (float*) mat_buf;
    auto* u_out = (float*) (mat_buf + g_bytes);
    float* h_out = g_out;
    float* d_out = g_out;

    if (cudaMemsetAsync(cnt, 0, (std::size_t) n_expert * 4, st) != cudaSuccess) return false;
    route_count_k<<<grid_for((long long) ent), kBlock, 0, st>>>(ids, (int) ent, n_expert, n_expert, nullptr, cnt);
    MMQ::iota(ident, (std::int64_t) work, st);
    if (cudaMemcpyAsync(mc->pinned_cnt, cnt, (std::size_t) n_expert * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess)
        return false;
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    mc->last_cnt_n = n_expert;

    struct Slice { int e0, n_s; std::int64_t n_row, max_rows; };
    std::vector<Slice> slices;
    slices.reserve(8);
    int e = 0;
    while (e < n_expert) {
        while (e < n_expert && mc->pinned_cnt[e] == 0) ++e;
        if (e >= n_expert) break;
        if ((std::size_t) mc->pinned_cnt[e] > work) return false;
        const int e0 = e;
        std::int64_t sum = 0, mx = 0;
        while (e < n_expert && sum + mc->pinned_cnt[e] <= (std::int64_t) work) {
            const int c = mc->pinned_cnt[e];
            sum += c;
            if (c > mx) mx = c;
            ++e;
        }
        int e1 = e;
        while (e1 > e0 + 1 && mc->pinned_cnt[e1 - 1] == 0) --e1;
        slices.push_back({e0, e1 - e0, sum, mx});
    }
    if (slices.empty()) return false;
    const std::int64_t global_opt = tile_opt_rows((std::int64_t) ent, n_expert, (std::int64_t) work);

    for (const Slice& sl : slices) {
        route_scan_k<<<1, 32, 0, st>>>(cnt + sl.e0, sl.n_s, bounds, cur, d_max);
        route_scatter_range_k<<<grid_for((long long) ent), kBlock, 0, st>>>(
            ids, (int) ent, k, sl.e0, sl.n_s, cur, src, row_entry);
        MMQ::quantize(routed_in, src, xq, gate_type, expert_dim, expert_dim, sl.n_row, st);
        const auto product = [&](const void* w, int type, std::int64_t rows, std::int64_t cols,
                                 std::size_t stride, const void* x, float* dst) {
            MMQ::Product pr;
            pr.w = w;
            pr.type = type;
            pr.w_rows = rows;
            pr.w_cols = cols;
            pr.expert_bytes = stride;
            pr.n = sl.n_s;
            pr.xq = x;
            pr.bounds = bounds;
            pr.ids = ident;
            pr.total_rows = sl.n_row;
            pr.max_rows = sl.max_rows;
            pr.opt_rows = global_opt > 0 && global_opt < sl.max_rows ? global_opt : 0;
            pr.host_counts = mc->pinned_cnt + sl.e0;
            pr.dst = dst;
            pr.ld_dst = rows;
            mc->mctx->run(pr, st);
        };
        product(static_cast<const char*>(grp.gate) + (std::size_t) sl.e0 * grp.gate_stride, gate_type,
                expert_ff, expert_dim, grp.gate_stride, xq, g_out);
        product(static_cast<const char*>(grp.up) + (std::size_t) sl.e0 * grp.up_stride, up_type,
                expert_ff, expert_dim, grp.up_stride, xq, u_out);
        swiglu_clamp_rows_k<<<grid_for((long long) (sl.n_row * (std::size_t) expert_ff)), kBlock, 0, st>>>(
            g_out, u_out, h_out, (long long) (sl.n_row * (std::size_t) expert_ff), swiglu_clamp);
        MMQ::quantize(h_out, nullptr, hq, down_type, expert_ff, expert_ff, sl.n_row, st);
        product(static_cast<const char*>(grp.down) + (std::size_t) sl.e0 * grp.down_stride, down_type,
                expert_dim, expert_ff, grp.down_stride, hq, d_out);
        moe_scatter_active_k<<<grid_for((long long) expert_dim * sl.n_row), kBlock, 0, st>>>(
            d_out, row_entry, expert_dim, (int) sl.n_row, parts_buf);
    }
    moe_combine_parts_exact_k<<<grid_for((long long) expert_dim * n_tok), kBlock, 0, st>>>(
        parts_buf, rw, k, expert_dim, n_tok, latent);
    return cudaGetLastError() == cudaSuccess;
}

// ---- the attention's per-head projections

namespace {

/// `bounds[g] = g * n_tok`, the group ranges of a batch where every group has the same row count.
__global__ void fill_bounds_k(int32_t* __restrict__ bounds, int n, int n_tok) {
    const int g = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (g < n) bounds[g] = g * n_tok;
}

}  // namespace

namespace {

/// STRATA_HY4_FLASH_GROUPED_MMQ: the per-head batched product, separately from the experts', so the two can be
/// A/B'd apart. They are different shapes and nothing says they have to win or lose together.
bool grouped_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_GROUPED_MMQ");
        return v == nullptr || *v != '0';
    }();
    return on;
}

}  // namespace

bool grouped_mmq_usable(int ggml_type, int n_out, int n_tok) {
    if (!grouped_enabled() || n_tok <= kMoeBatchMin) return false;
    if (grouped_bf16_usable(ggml_type, n_tok)) return n_out > 0;
    if (!MMQ::built()) { say_once("the per-head products: this build has no prompt GEMM"); return false; }
    if (!MMQ::supported(ggml_type)) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: the per-head products stay on the matvecs - the prompt GEMM does not cover "
                                 "ggml type %d here\n", ggml_type);
        return false;
    }
    if (!MMQ::fits(ggml_type, n_out)) {
        static int said2 = 0;
        if (said2++ == 0)
            std::fprintf(stderr, "hy4_flash: the per-head products stay on the matvecs - no prompt-GEMM tile for "
                                 "type %d x %d rows fits this card\n", ggml_type, n_out);
        return false;
    }
    return true;
}

std::size_t grouped_mmq_scratch_bytes(int ggml_type, int n_in, int n_group, int n_tok) {
    if (n_in <= 0 || n_group <= 0 || n_tok <= 0) return 0;
    if (!grouped_enabled() || n_tok <= kMoeBatchMin) return 0;
    if (grouped_bf16_usable(ggml_type, n_tok)) {
        const std::size_t elems = (std::size_t) n_group * (std::size_t) n_tok * (std::size_t) n_in;
        return align16(elems * sizeof(__nv_bfloat16)) + 128;
    }
    // `n_out` is not known here, so the sizing checks what IS - the switch, the token count, the build and
    // the type - and a shape whose tile does not fit is refused at the launch, which then costs only the
    // scratch. Sizing on `grouped_mmq_usable` would need n_out and would make the two disagree.
    if (!MMQ::built()) return 0;
    if (!MMQ::supported(ggml_type)) {
        // Report an unsupported projection when routing diagnostics are enabled.
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: a per-head product stays on the matvecs - the prompt GEMM has no kernel "
                                 "for ggml type %d in this build (only Q4_K, Q6_K and Q8_0 have prompt kernels)\n",
                         ggml_type);
        return 0;
    }
    const std::size_t rows = (std::size_t) n_group * (std::size_t) n_tok;
    std::size_t b = 0;
    b += align16((std::size_t) (n_group + 1) * 4);   // bounds
    b += align16(rows * 4);                          // the identity row map
    b += align16(MMQ::q8_bytes((std::int64_t) rows, n_in));
    return b + 128;
}

bool grouped_product_mmq(const void* w, int ggml_type, std::size_t head_stride, const float* x, int n_in,
                         int n_out, int n_group, int n_tok, float* y, void* scratch,
                         std::size_t scratch_bytes, void* stream) {
    if (!grouped_mmq_usable(ggml_type, n_out, n_tok)) return false;
    if (w == nullptr || x == nullptr || y == nullptr || scratch == nullptr || stream == nullptr) return false;
    const std::size_t need = grouped_mmq_scratch_bytes(ggml_type, n_in, n_group, n_tok);
    if (need == 0 || scratch_bytes < need) return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const int bf16_mode = grouped_bf16_mode(ggml_type, n_tok);
    if (bf16_mode != 0) {
        if (head_stride != (std::size_t) n_in * (std::size_t) n_out * sizeof(uint16_t)) return false;
        if (mc->cublas == nullptr && cublasCreate(&mc->cublas) != CUBLAS_STATUS_SUCCESS) return false;
        if (mc->cublas_stream != st) {
            if (cublasSetStream(mc->cublas, st) != CUBLAS_STATUS_SUCCESS) return false;
            mc->cublas_stream = st;
        }
        const long long total_x = (long long) n_group * n_tok * n_in;
        const long long total_w = (long long) n_group * n_in * n_out;
        const float alpha = 1.f, beta = 0.f;
        if (bf16_mode == 1) {
            auto* x_bf16 = static_cast<uint16_t*>(scratch);
            f32_to_bf16_k<<<grid_for(total_x), kBlock, 0, st>>>(x, x_bf16, total_x);
            const cublasStatus_t cst = cublasGemmStridedBatchedEx(
                mc->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                n_out, n_tok, n_in,
                &alpha,
                w, CUDA_R_16BF, n_in, (long long) n_in * n_out,
                x_bf16, CUDA_R_16BF, n_in, (long long) n_in * n_tok,
                &beta,
                y, CUDA_R_32F, n_out, (long long) n_out * n_tok,
                n_group, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return cst == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
        }
        if (bf16_mode == 2) {
            // A2 / 46-2: Volta (sm_70) / Turing (sm_75) / Pascal P100 (sm_60): BF16 -> FP16 batched HMMA/FP16x2!
            const std::size_t w_bytes = (std::size_t) total_w * sizeof(__half);
            if (mc->bf16_w_cap < w_bytes) {
                if (mc->bf16_w_tmp) { cudaFree(mc->bf16_w_tmp); mc->bf16_w_tmp = nullptr; mc->bf16_w_cap = 0; }
                if (cudaMalloc(&mc->bf16_w_tmp, w_bytes) != cudaSuccess) { cudaGetLastError(); return false; }
                mc->bf16_w_cap = w_bytes;
            }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (fused_moe_legacy_v2::available()) {
                fused_moe_legacy_v2::bf16_to_f16_clamped(w, mc->bf16_w_tmp, total_w, stream);
                return fused_moe_legacy_v2::grouped_bf16_legacy_fp16_run(
                    mc->bf16_w_tmp, /*w_is_f16=*/true, x, n_in, n_out, n_group, n_tok,
                    y, scratch, scratch_bytes, mc->cublas, stream);
            }
#endif
            auto* w_f16 = static_cast<__half*>(mc->bf16_w_tmp);
            auto* x_f16 = static_cast<__half*>(scratch);
            bf16_to_f16_clamped_k<<<grid_for(total_w), kBlock, 0, st>>>(static_cast<const uint16_t*>(w), w_f16, total_w);
            f32_to_f16_clamped_k<<<grid_for(total_x), kBlock, 0, st>>>(x, x_f16, total_x);
            const cublasStatus_t cst = cublasGemmStridedBatchedEx(
                mc->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                n_out, n_tok, n_in,
                &alpha,
                w_f16, CUDA_R_16F, n_in, (long long) n_in * n_out,
                x_f16, CUDA_R_16F, n_in, (long long) n_in * n_tok,
                &beta,
                y, CUDA_R_32F, n_out, (long long) n_out * n_tok,
                n_group, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return cst == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
        }
        // A2 / 46-7: Pascal GP102/104/106 (sm_61): BF16 -> F32 + cublasSgemmStridedBatched (avoids 1/64x FP16!).
        const std::size_t w_bytes = (std::size_t) total_w * sizeof(float);
        if (mc->bf16_w_cap < w_bytes) {
            if (mc->bf16_w_tmp) { cudaFree(mc->bf16_w_tmp); mc->bf16_w_tmp = nullptr; mc->bf16_w_cap = 0; }
            if (cudaMalloc(&mc->bf16_w_tmp, w_bytes) != cudaSuccess) { cudaGetLastError(); return false; }
            mc->bf16_w_cap = w_bytes;
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (MMQ::pascal_bf16_batched_sgemm(
                mc->cublas, static_cast<const std::uint16_t*>(w), (std::int64_t) n_in * n_out,
                x, (std::int64_t) n_in * n_tok, y, (std::int64_t) n_out * n_tok,
                n_in, n_out, n_tok, n_group, static_cast<float*>(mc->bf16_w_tmp), total_w, stream)) {
            return true;
        }
#endif
        auto* w_f32 = static_cast<float*>(mc->bf16_w_tmp);
        bf16_to_f32_k<<<grid_for(total_w), kBlock, 0, st>>>(static_cast<const uint16_t*>(w), w_f32, total_w);
        const cublasStatus_t cst = cublasSgemmStridedBatched(
            mc->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            n_out, n_tok, n_in,
            &alpha,
            w_f32, n_in, (long long) n_in * n_out,
            x, n_in, (long long) n_in * n_tok,
            &beta,
            y, n_out, (long long) n_out * n_tok,
            n_group);
        return cst == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
    }
    const std::size_t rows = (std::size_t) n_group * (std::size_t) n_tok;
    char* p = static_cast<char*>(scratch);
    const auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += align16(bytes);
        return at;
    };
    auto* bounds = (int32_t*) take((std::size_t) (n_group + 1) * 4);
    auto* ident = (int32_t*) take(rows * 4);
    void* xq = take(MMQ::q8_bytes((std::int64_t) rows, n_in));

    fill_bounds_k<<<grid_for(n_group + 1), kBlock, 0, st>>>(bounds, n_group + 1, n_tok);
    MMQ::iota(ident, (std::int64_t) rows, st);
    // The activation is ALREADY the rows MMQ wants: `[n_in, n_tok, n_group]` head-major means row
    // (g, t) sits at `x + (g * n_tok + t) * n_in`, so no gather map and no reordering.
    MMQ::quantize(x, nullptr, xq, ggml_type, n_in, n_in, (std::int64_t) rows, st);

    MMQ::Product pr;
    pr.w = w;
    pr.type = ggml_type;
    pr.w_rows = n_out;
    pr.w_cols = n_in;
    pr.expert_bytes = head_stride;
    pr.n = n_group;
    pr.xq = xq;
    pr.bounds = bounds;
    pr.ids = ident;
    pr.total_rows = (std::int64_t) rows;
    pr.max_rows = n_tok;   // every group has the same count, so this is exact and needs no readback
    pr.dst = y;
    pr.ld_dst = n_out;
    mc->mctx->run(pr, st);
    return cudaGetLastError() == cudaSuccess;
}

void prefill_moe_release() { ctx_slot().reset(); }

void prefill_moe_last_counts(int n_expert, std::vector<int32_t>& out) {
    out.clear();
    MoeCtx* mc = ctx_slot().get();
    if (mc == nullptr || mc->pinned_cnt == nullptr || n_expert <= 0) return;
    if (mc->cnt_pending && mc->cnt_ready != nullptr) {
        (void) cudaEventSynchronize(mc->cnt_ready);
        mc->cnt_pending = false;
    }
    const int n = std::min(n_expert, mc->last_cnt_n);
    if (n <= 0) return;
    out.assign(mc->pinned_cnt, mc->pinned_cnt + n);
}

}  // namespace strata::hy4_flash
