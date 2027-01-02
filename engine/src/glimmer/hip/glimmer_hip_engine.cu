// engine/src/glimmer/glimmer_engine.cu - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU CUDA engine

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_flash_attn.cuh"
#include "glimmer_hip_kernels.cuh"
#include "glimmer_hip_prompt_attn_rdna2.cuh"
#include "glimmer_hip_quant.cuh"
#include "glimmer_hip_wmma.cuh"
#include "glimmer_rdna2_i8.cuh"
#include "nc_elastic_hip.hpp"

#include "../glimmer_cpu_ffn.hpp"
#include "../glimmer_cpu_selector.hpp"
#include "../glimmer_engine.hpp"
#include "../glimmer_host_pool.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_planner.hpp"
#include "../glimmer_protocol.hpp"
#include "../glimmer_slot_cache.hpp"
#include "../glimmer_suffix.hpp"
#include "../glimmer_vision.hpp"
#include "../glimmer_vision_cuda.hpp"
#include "../nc_image_ids.hpp"
#include "hip/glimmer_conversation_spill.hpp"

#ifndef GLIMMER_VERSION
#define GLIMMER_VERSION "0.1.90"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// #12523: Honor empty/random seed (0) when temperature > 0 using true entropy + SplitMix64,
// while preserving 100% deterministic reproduction whenever an explicit non-zero seed is provided.
inline uint64_t resolve_sample_seed(uint64_t user_seed, float temperature) noexcept {
    if (user_seed != 0ULL) return user_seed;
    if (temperature <= 0.0f) return 42ULL;
    static std::atomic<uint64_t> s_seq{1ULL};
    uint64_t z = 0x9E3779B97F4A7C15ULL * s_seq.fetch_add(1ULL, std::memory_order_relaxed);
    try {
        std::random_device rd;
        z ^= (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
    }
    z ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    z ^= static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) << 13;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return z ? z : 0xA0761D6478BD642FULL;
}

// ---- HIP Elastic VMM wrapper (uses hip/nc_elastic_hip.hpp with safe static fallback) ----

struct VmmBuffer {
    strata::nemochonk::NcVmmRange range;
    uintptr_t base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    int dev = 0;

    bool init(int device, size_t total_bytes, size_t init_bytes) {
        release();
        dev = device;
        if (hipSetDevice(dev) != hipSuccess) return false;
        const uint64_t g = strata::nemochonk::nc_vmm_granularity(dev);
        if (g == 0) return false;
        gran = static_cast<size_t>(g);
        if (!range.reserve(dev, static_cast<uint64_t>(total_bytes))) return false;
        base = reinterpret_cast<uintptr_t>(range.base());
        reserved_bytes = static_cast<size_t>(range.chunks()) * gran;
        mapped_bytes = 0;
        if (init_bytes > 0 && !ensure_mapped(init_bytes)) {
            release();
            return false;
        }
        return true;
    }

    bool ensure_mapped(size_t need_bytes) {
        if (need_bytes <= mapped_bytes) return true;
        if (base == 0 || gran == 0) return false;
        const size_t clamped = std::min(need_bytes, reserved_bytes);
        const int64_t want_chunks = static_cast<int64_t>((clamped + gran - 1) / gran);
        const int64_t cur_chunks = range.mapped_prefix();
        if (want_chunks <= cur_chunks) {
            mapped_bytes = static_cast<size_t>(cur_chunks) * gran;
            return true;
        }
        if (hipSetDevice(dev) != hipSuccess) return false;
        if (!range.map_range(cur_chunks, want_chunks, []() -> uint64_t { return 0; })) {
            return false;
        }
        mapped_bytes = static_cast<size_t>(range.mapped_bytes());
        return true;
    }

    void release() {
        range.release();
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
        gran = 0;
    }

    ~VmmBuffer() { release(); }
    VmmBuffer() = default;
    VmmBuffer(const VmmBuffer&) = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;
    VmmBuffer(VmmBuffer&& o) noexcept
        : range(std::move(o.range)), base(o.base), reserved_bytes(o.reserved_bytes),
          mapped_bytes(o.mapped_bytes), gran(o.gran), dev(o.dev) {
        o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0;
    }
    VmmBuffer& operator=(VmmBuffer&& o) noexcept {
        if (this != &o) {
            release();
            range = std::move(o.range);
            base = o.base; reserved_bytes = o.reserved_bytes;
            mapped_bytes = o.mapped_bytes; gran = o.gran; dev = o.dev;
            o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0;
        }
        return *this;
    }
};

// ---- Small RAII CUDA Helpers ----

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count_ = 0;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable) {
        reset();
        if (count == 0) return;
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
        count_ = count;
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr; }
    size_t count() const { return count_; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

// ---- Cleanroom Type & KV Format Converters ----

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline kernels::KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return kernels::KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return kernels::KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return kernels::KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return kernels::KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return kernels::KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return kernels::KvCacheFmt::NvFp4;
        default:            return kernels::KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(__half);
    }
}

inline int width_to_graph_idx(int W) noexcept {
    switch (W) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

inline int batch_bucket_idx(int B_pad) noexcept {
    switch (B_pad) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

// ---- Small Device Utility Kernels ----

__global__ void k_scale_f32(float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void k_scale_f32_dev(float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
}

__global__ void k_interleave_kv_rows(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kv_out, int T, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || c >= kv_dim) return;
    const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
    const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
    kv_out[dst_row + c] = k[src_off];
    kv_out[dst_row + kv_dim + c] = v[src_off];
}

__global__ void __launch_bounds__(256) k_fp8_amax_reduce(
    const float* __restrict__ x, int64_t n, uint32_t* __restrict__ d_amax_u32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            // IEEE-754 non-negative floats are strictly monotonic under uint32 atomicMax.
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

enum class ActBufFormat { Invalid, Fp16, Bf16, Fp8, NvFp4, MxFp8, NvFp4Lt };
enum class LogitMode { None, LastRaw, AllRaw, LastGreedyArgmax, AllGreedyArgmax };

struct DeviceWorkspace {
    static constexpr size_t kTileDeqPanelBytes = 16ull * 1024ull * 1024ull; // baseline 16 MiB x 2 = 32 MiB
    static constexpr size_t kLtWsBytes = 8ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 64;

    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool is_uma = false;
    bool has_wmma = false;
    GlimmerArchClass arch_class = GlimmerArchClass::Unknown;
    bool rdna2_prefill = false;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    CudaEventGuard ev_tok_h2d;
    // Zero-BLAS cleanroom HIP backend (native Wave32 WMMA + tiled dense GEMMs).

    // Dynamic tile dequantization pool (32 MiB double-buffered)
    uint8_t* tile_deq_buf = nullptr;
    size_t tile_deq_pool_bytes = 2ull * kTileDeqPanelBytes;
    size_t tile_deq_panel_bytes = kTileDeqPanelBytes;
    uint32_t* d_amax_u32 = nullptr;
    float* d_act_scale = nullptr;
    int32_t* d_tok_ids = nullptr; // [max(kMaxChunk, 64)] token IDs for zero-copy GPU embedding gather

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (holds stacked K+V [max_t, 512] or draft K [max_t, 1024])
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    void*  ffn_q8_1 = nullptr;  // [3, (I+31)/32] dedicated non-aliasing Q8_1 buffer for T=1..3 fused SwiGLU->down
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr; // [max_logit_rows]
    kernels::DraftCand* topk_part = nullptr; // 2-stage argmax & topk16 scratch
    uint8_t* topk_part_cnt = nullptr;        // [rows * splits] valid candidate counts
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // shared activation scratch: Q8_1 / FP16 / BF16 / FP8
    __half* x_f16 = nullptr;
    bool q8_1_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool nvfp4_act_has_dyn_scale = false;

    // Hybrid CPU+GPU FFN overlapped execution resources (allocated only if any layer on this device is split)
    bool has_hybrid_ffn = false;
    cudaStream_t copy_out_stream = nullptr;
    cudaStream_t copy_in_stream = nullptr;
    CudaEventGuard ev_x_ready;
    CudaEventGuard ev_d2h_done;
    CudaEventGuard ev_h2d_done;
    CudaEventGuard ev_h2d_slot_done[2];
    CudaEventGuard ev_cpu_y_consumed[2];
    bool slot_h2d_pending[2] = {false, false};
    bool slot_y_consumed_pending[2] = {false, false};
    float* d_y_cpu[2] = {nullptr, nullptr}; // 2 private non-aliased [kMaxChunk, H] device slots
    PinnedBuf<float> h_ffn_x[2];
    PinnedBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;

    // DFlash-2 tap & scratch buffers (only on draft / tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // aliases Arena B
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, selector_rank]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15]
    float* df_cand_q = nullptr; // [15, 16]
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16]
    int32_t* df_anchor = nullptr; // [1]
    kernels::DFlashSampleParam* df_sample_param = nullptr; // [1] (#11602 GPU sampled DFlash)
    int* df_d_kv_len = nullptr; // [1]
    int* df_d_min_pos = nullptr; // [1] lower bound on valid draft KV positions (#11186)

    // Solo KV caches per layer on this device (when !paged_batch_active)
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;

    // Paged batching KV pools (single GPU, when paged_batch_active)
    std::vector<void*> batch_swa_k;      // [n_layers] non-null for SWA layers: [parallel_slots * batch_swa_cap]
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;   // [n_global_layers] [total_phys_pages * 64]
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;    // [parallel_slots * max_pages_per_slot]
    int32_t* d_slot_ids = nullptr;       // [64] fixed decode batch slot ids
    int32_t* d_slot_pos = nullptr;       // [64] fixed decode batch slot positions
    int32_t* d_prefill_slot_ids = nullptr; // [kMaxChunk] paged prefill slot ids
    int32_t* d_prefill_slot_pos = nullptr; // [kMaxChunk] paged prefill positions
    int32_t* d_batch_argmax = nullptr;   // [64] fixed decode argmax output

    // Split-KV + TC16 Split-K scratch
    float* kv_part_o = nullptr;
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;
    void* pa_scratch = nullptr;          // STRATA_GLIMMER_PA_RDNA2: q of one chunk, rounded

    // Draft KV ring buffers
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        const bool any_gpu = (stream || copy_out_stream || copy_in_stream ||
                              ev_emb_h2d || ev_tok_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty());
        if (any_gpu) cudaSetDevice(dev);

        ev_emb_h2d.reset();
        ev_tok_h2d.reset();
        ev_x_ready.reset();
        ev_d2h_done.reset();
        ev_h2d_done.reset();
        ev_h2d_slot_done[0].reset();
        ev_h2d_slot_done[1].reset();
        ev_cpu_y_consumed[0].reset();
        ev_cpu_y_consumed[1].reset();
        h_ffn_x[0].reset();
        h_ffn_x[1].reset();
        h_ffn_y[0].reset();
        h_ffn_y[1].reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (copy_out_stream) { cudaStreamDestroy(copy_out_stream); copy_out_stream = nullptr; }
        if (copy_in_stream) { cudaStreamDestroy(copy_in_stream); copy_in_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(vocab));

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Pre-scan GGUF tensor byte counts so plan_glimmer_placement() gets exact per-layer sizes before GPU upload.
void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float); // norm vectors
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

struct BatchSlotRuntime {
    bool active = false;
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    uint64_t ze_seed = 42ULL;
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens; // prompt + generated tokens held in this slot
    int64_t swa_oldest = 0;          // earliest token still intact in this slot's SWA ring
};

} // namespace

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;   // Wide-64 linear suffix max verify width
    static constexpr int kGraphWidthCount = 7;  // W in {1, 2, 4, 8, 16, 32, 64}
    static constexpr int kBatchBucketCount = 7; // B in {1, 2, 4, 8, 16, 32, 64}

    GlimmerEngineOptions options;
    GlimmerModelData model;
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    kernels::KvCacheFmt global_kv_fmt = kernels::KvCacheFmt::Fp16;
    kernels::KvCacheFmt swa_kv_fmt = kernels::KvCacheFmt::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;

    int kMaxChunk = 256;
    int kv_splits_t1 = 64;
    int kv_splits_t16 = 32;
    bool use_fast_exp2 = false;
    bool disable_tc16 = false;
    bool use_gpu_sample = true;
    uint32_t gpu_sample_step = 0;
    int attn_wmma_split_mode = 2;
    bool use_wmma_ffn_q81 = true;
    bool use_wmma_multi3 = true;
    bool use_fp8_prefill = false;
    bool use_nvfp4_prefill = true;
    bool use_suffix = true;
    bool use_ze_spec = false;
    int draft_offer_k = 15;
    // Fixed before graph capture. Zero keeps the full 15-row selector.
    int short_host_rows = 0;
    bool fast_draft_taps = false;
    int tc16_bm_mode = 0;
    bool prof_ops = false;
    bool prof_rounds = false;
    const bool tap_pinned = (std::getenv("GLIMMER_TAP_PINNED") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_TAP_PINNED")) != 0);
    const bool enable_kv_flash_fp32 = (std::getenv("GLIMMER_KV_FLASH_FP32") != nullptr &&
                                       std::atoi(std::getenv("GLIMMER_KV_FLASH_FP32")) != 0);
    const bool enable_sm61_dp4a = (std::getenv("GLIMMER_SM61_DP4A") != nullptr &&
                                   std::atoi(std::getenv("GLIMMER_SM61_DP4A")) != 0);
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }

    SuffixDrafter suffix;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching state
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> 0..n_global_layers-1 or -1 for SWA
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    SharedKvPageCore kv_pool;
    TieredKvTracker tiered_kv;
    uint64_t batch_fence = 1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    PinnedBuf<int32_t> h_slot_ids;
    PinnedBuf<int32_t> h_slot_pos;
    PinnedBuf<int32_t> h_batch_tokens;
    std::vector<int32_t> h_prefill_slot_ids;
    std::vector<int32_t> h_prefill_slot_pos;

    // Host selector pinned staging (~17 KiB D2H + ~1 KiB H2D)
    PinnedBuf<kernels::DraftCand> h_df_cands;
    PinnedBuf<uint8_t> h_df_cand_cnt;
    PinnedBuf<float> h_df_gate;
    PinnedBuf<int32_t> h_df_ids_sel;
    PinnedBuf<float> h_df_cand_q_sel;

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];          // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft
    OpStat qtype_stats[64];      // indexed by qtype (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;

    // Compact modulo ring capacities (no power-of-2 4096 rounding)
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;

    // Universal exact 2-stage bit-plane LM head (on tail device model.num_gpus - 1)
    bool use_bitplane_head = false;

    // Zero-copy host-mapped token_embd table for GPU batched embedding gather
    void* d_emb_table = nullptr;
    bool emb_table_registered = false;
    PinnedBuf<int32_t> h_tok_ids;
    bool h_tok_busy = false;

    DeviceWorkspace ws[2];
    PinnedBuf<float> h_emb;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    size_t pen_cap = 0;
    kernels::BatchSampleParam* d_sample_params = nullptr;
    int sample_param_cap = 0;
    PinnedBuf<kernels::BatchSampleParam> h_sample_params;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;

    // Solo prompt prefix cache state
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0;
    bool kv_corrupted = false;

    // Priority-ordered lossless VRAM-headroom IQ* -> zero-LUT repacking registry (with dynamic KV-growth eviction)
    std::string target_gguf_path;
    struct RepackEntry {
        GpuMatrix* mat = nullptr;
        std::string tensor_name;
        int device = 0;
        int orig_qtype = 0;
        int repacked_qtype = 0;
        size_t orig_bytes = 0;
        size_t repacked_bytes = 0;
        int priority = 0;
    };
    std::vector<RepackEntry> repacked_entries;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    // #11615: 2-slot host-RAM SWA tail checkpoints (0 B VRAM) so rollbacks past target_swa_ring_cap
    // restore the live SWA window instead of wiping the entire prefix cache to 0.
    struct SwaHostCheckpoint {
        SwaCheckpointRange range{};
        size_t row_bytes = 0;
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
        void clear() { range = {}; row_bytes = 0; k_data.clear(); v_data.clear(); }
        bool covers(int matched, int sw_win) const noexcept {
            return !k_data.empty() && !v_data.empty() && range.covers(matched, sw_win);
        }
    };
    SwaHostCheckpoint swa_ckpt[2];
    bool swa_ckpt_allowed = false;

    // --conversation-spill-persist (HIP only): solo KV cache saved to disk on a
    // graceful shutdown and adopted at start (hip/glimmer_conversation_spill.hpp).
    std::string spill_root_;       // --conversation-spill-dir, or the temp default
    std::string spill_dir_;       // <root>/fp-<model fingerprint>
    std::string spill_file_;      // <spill_dir_>/conv.bin
    int spill_lock_fd_ = -1;
    bool spill_enabled_ = false;  // persist requested, identity computed, lock held (or Windows)
    std::optional<strata::core::SessionFileIdentity> spill_identity_;
    bool spill_restored_ = false;

    void clear_swa_checkpoints() {
        swa_ckpt[0].clear();
        swa_ckpt[1].clear();
    }

    bool can_restore_swa_checkpoint(int raw_matched) const noexcept {
        if (!swa_ckpt_allowed || paged_batch_active || raw_matched <= 0) return false;
        return swa_ckpt[1].covers(raw_matched, target_sw_win) ||
               swa_ckpt[0].covers(raw_matched, target_sw_win);
    }

    void save_swa_checkpoint(int slot, int anchor_pos) {
        if (!swa_ckpt_allowed || paged_batch_active || slot < 0 || slot > 1) return;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx || target_sw_win <= 0 || anchor_pos < target_sw_win) return;
        const int rows = std::min(anchor_pos, ring_cap);
        const int oldest = anchor_pos - rows;
        if (oldest < static_cast<int>(target_swa_oldest)) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        int n_swa = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) ++n_swa;
        }
        if (n_swa <= 0 || rb == 0) return;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        auto& ck = swa_ckpt[slot];
        const size_t layer_bytes = static_cast<size_t>(rows) * rb;
        const size_t total_bytes = static_cast<size_t>(n_swa) * layer_bytes;
        try {
            ck.k_data.resize(total_bytes);
            ck.v_data.resize(total_bytes);
        } catch (...) {
            ck.clear();
            return;
        }
        const int s0 = oldest % ring_cap;
        const int n1 = std::min(rows, ring_cap - s0);
        const int n2 = rows - n1;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
            const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
            uint8_t* hk = ck.k_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            uint8_t* hv = ck.v_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * rb, dk,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * rb, dv,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
            }
            ++sw_i;
        }
        ck.row_bytes = rb;
        ck.range = SwaCheckpointRange{anchor_pos, oldest};
    }

    bool restore_swa_checkpoint_for(int matched) {
        if (!swa_ckpt_allowed || paged_batch_active || matched <= 0) return false;
        const SwaHostCheckpoint* ck = nullptr;
        if (swa_ckpt[1].covers(matched, target_sw_win)) ck = &swa_ckpt[1];
        else if (swa_ckpt[0].covers(matched, target_sw_win)) ck = &swa_ckpt[0];
        if (!ck) return false;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx) return false;
        const int earliest = std::max(0, matched + 1 - target_sw_win);
        const int rows = matched - earliest;
        if (rows <= 0) return true;
        const int ck_rows = ck->range.anchor_pos - ck->range.oldest_pos;
        const int src_off = earliest - ck->range.oldest_pos;
        const size_t rb = ck->row_bytes;
        const size_t layer_bytes = static_cast<size_t>(ck_rows) * rb;
        const int d0 = earliest % ring_cap;
        const int n1 = std::min(rows, ring_cap - d0);
        const int n2 = rows - n1;
        const auto& cfg = model.cfg;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                              : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
            uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                              : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
            const uint8_t* hk = ck->k_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            const uint8_t* hv = ck->v_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * rb, hk,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * rb, hv,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
            }
            ++sw_i;
        }
        target_swa_oldest = earliest;
        return true;
    }

    // #12605: Host-RAM multi-conversation slot cache (--slot-cache-mib) for HIP 1-GPU & 2-GPU.
    HostSlotCache slot_cache;

    ParkedSlotKey make_slot_cache_key() const noexcept {
        ParkedSlotKey k{};
        k.global_kv_mode = static_cast<int>(global_kv_mode);
        k.swa_kv_mode = static_cast<int>(swa_kv_mode);
        k.sw_win = target_sw_win;
        k.kv_headmajor = false;
        k.tp_active = false;
        k.n_global_layers = n_global_layers;
        k.n_swa_layers = model.cfg.n_layers - n_global_layers;
        k.max_ctx = max_ctx;
        k.n_kv_local = model.cfg.n_kv;
        return k;
    }

    void park_live_solo_slot(const ParkedSlotEntry* restoring = nullptr) {
        if (!slot_cache.enabled() || paged_batch_active || kv_corrupted) return;
        const int kv_len = std::min(kv_valid_end, static_cast<int>(cached_prompt.size()));
        if (kv_len <= 0) return;

        const auto& cfg = model.cfg;
        const int ring_cap = target_swa_ring_cap;
        const int swa_old = std::min<int>(kv_len, static_cast<int>(std::max<int64_t>(0, target_swa_oldest)));
        const int swa_rows = std::max(0, kv_len - swa_old);
        const size_t g_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t s_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const int n_swa = cfg.n_layers - n_global_layers;

        const size_t g_layer_bytes = static_cast<size_t>(kv_len) * g_rb;
        const size_t s_layer_bytes = static_cast<size_t>(swa_rows) * s_rb;
        const size_t g_total = static_cast<size_t>(n_global_layers) * g_layer_bytes;
        const size_t s_total = static_cast<size_t>(n_swa) * s_layer_bytes;

        auto snapshot = [&](ParkedSlotEntry& e) {
            e.swa_oldest = swa_old;
            e.swa_rows = swa_rows;
            e.global_row_bytes = g_rb;
            e.swa_row_bytes = s_rb;
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
            int gi = 0, si = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int d = model.layers[l].device;
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cfg.sw_pattern[l] == 0) {
                    const uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                    const uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                    uint8_t* hk = e.global_k.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    uint8_t* hv = e.global_v.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk, g_layer_bytes, cudaMemcpyDeviceToHost));
                    GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv, g_layer_bytes, cudaMemcpyDeviceToHost));
                    ++gi;
                } else {
                    if (swa_rows > 0) {
                        const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                        const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                        uint8_t* hk = e.swa_k.data() + static_cast<size_t>(si) * s_layer_bytes;
                        uint8_t* hv = e.swa_v.data() + static_cast<size_t>(si) * s_layer_bytes;
                        if (ring_cap > 0 && ring_cap < max_ctx) {
                            const int s0 = swa_old % ring_cap;
                            const int n1 = std::min(swa_rows, ring_cap - s0);
                            const int n2 = swa_rows - n1;
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            if (n2 > 0) {
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * s_rb, dk,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * s_rb, dv,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                            }
                        } else {
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                        }
                    }
                    ++si;
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        };
        const std::span<const int32_t> ids(cached_prompt.data(), static_cast<size_t>(kv_len));
        if (slot_cache.park(make_slot_cache_key(), ids, g_total, s_total, restoring, snapshot)) {
            std::fprintf(stderr, "[glimmer] slot_cache parked %d tokens (%.1f MiB used / %.1f MiB budget, entries=%zu)\n",
                         kv_len,
                         static_cast<double>(slot_cache.used_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(slot_cache.budget_bytes()) / (1024.0 * 1024.0),
                         slot_cache.entry_count());
        }
    }

    bool restore_parked_solo_slot(const ParkedSlotEntry& e, int matched) {
        if (paged_batch_active || matched <= 0 || matched > e.kv_len) return false;
        const auto& cfg = model.cfg;
        const int ring_cap = target_swa_ring_cap;
        const int earliest = (target_sw_win > 0)
                                 ? std::max(e.swa_oldest, std::max(0, matched + 1 - target_sw_win))
                                 : e.swa_oldest;
        if (earliest < e.swa_oldest || earliest > matched) return false;
        const int restore_swa_rows = matched - earliest;
        const int src_swa_off = earliest - e.swa_oldest;
        if (src_swa_off + restore_swa_rows > e.swa_rows) return false;

        ensure_kv_mapped(matched);

        const size_t g_rb = e.global_row_bytes;
        const size_t s_rb = e.swa_row_bytes;
        const size_t g_src_layer_b = static_cast<size_t>(e.kv_len) * g_rb;
        const size_t g_copy_b = static_cast<size_t>(matched) * g_rb;
        const size_t s_src_layer_b = static_cast<size_t>(e.swa_rows) * s_rb;

        int gi = 0, si = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            if (cfg.sw_pattern[l] == 0) {
                uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                  ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                  : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                  ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                  : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                const uint8_t* hk = e.global_k.data() + static_cast<size_t>(gi) * g_src_layer_b;
                const uint8_t* hv = e.global_v.data() + static_cast<size_t>(gi) * g_src_layer_b;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                ++gi;
            } else {
                if (restore_swa_rows > 0) {
                    uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                    uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                    const uint8_t* hk = e.swa_k.data() + static_cast<size_t>(si) * s_src_layer_b +
                                        static_cast<size_t>(src_swa_off) * s_rb;
                    const uint8_t* hv = e.swa_v.data() + static_cast<size_t>(si) * s_src_layer_b +
                                        static_cast<size_t>(src_swa_off) * s_rb;
                    if (ring_cap > 0 && ring_cap < max_ctx) {
                        const int d0 = earliest % ring_cap;
                        const int n1 = std::min(restore_swa_rows, ring_cap - d0);
                        const int n2 = restore_swa_rows - n1;
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * s_rb, hk,
                                                           static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * s_rb, hv,
                                                           static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                        if (n2 > 0) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * s_rb,
                                                               static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * s_rb,
                                                               static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                        }
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(earliest) * s_rb, hk,
                                                           static_cast<size_t>(restore_swa_rows) * s_rb,
                                                           cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(earliest) * s_rb, hv,
                                                           static_cast<size_t>(restore_swa_rows) * s_rb,
                                                           cudaMemcpyHostToDevice, w.stream));
                    }
                }
                ++si;
            }
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        clear_swa_checkpoints();
        cached_prompt.assign(e.tokens.begin(), e.tokens.begin() + matched);
        kv_valid_end = matched;
        target_swa_oldest = earliest;
        draft_kv_oldest = matched;
        draft_kv_valid_from = matched;
        kv_corrupted = false;
        hip_wmma::dispatch_stats().slot_cache_restores.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[glimmer] slot_cache restored %d/%d tokens from host RAM (swa_oldest=%d)\n",
                     matched, e.kv_len, earliest);
        return true;
    }

    // --conversation-spill-persist (HIP only): see hip/glimmer_conversation_spill.hpp.
    spill::Geometry spill_geometry() const {
        spill::Geometry g;
        const auto& cfg = model.cfg;
        g.n_layers = cfg.n_layers;
        g.n_kv = cfg.n_kv;
        g.head_dim = cfg.head_dim;
        g.max_ctx = max_ctx;
        g.global_mode = (int64_t) global_kv_mode;
        g.swa_mode = (int64_t) swa_kv_mode;
        g.sw_win = target_sw_win;
        g.ring_cap = target_swa_ring_cap;
        g.global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        g.swa_row_bytes = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        g.sw_pattern.assign((size_t) cfg.n_layers, 0);
        for (int l = 0; l < cfg.n_layers; ++l) g.sw_pattern[(size_t) l] = cfg.sw_pattern[l] != 0 ? 1 : 0;
        return g;
    }

    std::vector<strata::core::SessionModelFile> spill_model_files() const {
        std::vector<strata::core::SessionModelFile> files;
        files.push_back({"target gguf", options.target_gguf});
        if (!options.draft_gguf.empty()) files.push_back({"draft gguf", options.draft_gguf, true});
        if (!options.mmproj_path.empty()) files.push_back({"mmproj", options.mmproj_path, true});
        return files;
    }

    std::string spill_root_for() const {
        return options.conversation_spill_dir.empty()
            ? (std::filesystem::temp_directory_path() / "strata-glimmer-conversation-spill").string()
            : options.conversation_spill_dir;
    }

    // Pre-planner pin: a saved file's KV modes are the ones that actually fit this
    // card, while the planner re-picks from free VRAM on every start.  Pin the
    // Auto modes from the file's header so the geometry the restore checks against
    // is the one that was saved.  Explicit --kv / --kv-swa choices still win.
    void pin_spill_kv_modes() {
        if (!options.conversation_spill_persist) return;
        if (options.kv_mode != KvMode::Auto && options.swa_kv_mode != KvMode::Auto) return;
        uint64_t model_fp = 0;
        std::string err;
        if (!spill::model_fingerprint(spill_model_files(), model_fp, err)) return;
        const std::string file = (std::filesystem::path(spill_root_for()) /
                                 spill::persist_name(model_fp) / "conv.bin").string();
        spill::Geometry geo;
        if (!spill::peek_header(file, geo, err)) return;
        if (geo.max_ctx != (int64_t) max_ctx) {
            std::fprintf(stderr, "[glimmer] conversation-spill: saved file is for ctx %lld, not %d; modes left Auto\n",
                         (long long) geo.max_ctx, max_ctx);
            return;
        }
        if (options.kv_mode == KvMode::Auto && geo.global_mode >= 0 && geo.global_mode <= 5) {
            options.kv_mode = static_cast<KvMode>(geo.global_mode);
            std::fprintf(stderr, "[glimmer] conversation-spill: pinned global KV mode %lld from the saved file\n",
                         (long long) geo.global_mode);
        }
        if (options.swa_kv_mode == KvMode::Auto && geo.swa_mode >= 0 && geo.swa_mode <= 5) {
            options.swa_kv_mode = static_cast<KvMode>(geo.swa_mode);
            std::fprintf(stderr, "[glimmer] conversation-spill: pinned SWA KV mode %lld from the saved file\n",
                         (long long) geo.swa_mode);
        }
    }

    bool compute_spill_identity() {
        if (spill_identity_) return true;
        std::vector<strata::core::SessionModelFile> files = spill_model_files();
        uint64_t model_fp = 0;
        std::string err;
        if (!spill::model_fingerprint(files, model_fp, err)) {
            std::fprintf(stderr, "[glimmer] conversation-spill: model cannot be fingerprinted (%s); spill off\n", err.c_str());
            return false;
        }
        spill_identity_ = strata::core::SessionFileIdentity{model_fp, spill::config_fingerprint(GLIMMER_VERSION, spill_geometry())};
        return true;
    }

    uint8_t* spill_layer_ptr(int l, bool is_swa) const {
        const auto& w = ws[model.layers[l].device];
        const KvMode mode = is_swa ? swa_kv_mode : global_kv_mode;
        return (mode == KvMode::Fp16) ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
    }
    uint8_t* spill_layer_v_ptr(int l, bool is_swa) const {
        const auto& w = ws[model.layers[l].device];
        const KvMode mode = is_swa ? swa_kv_mode : global_kv_mode;
        return (mode == KvMode::Fp16) ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
    }

    // Adopt a saved file at start: verify (header + identity + bounded parse + payload
    // hash) before any byte touches the KV cache; a file that fails is deleted by the
    // caller, like adopt_locked in the main engine's conversation_spill.hpp.
    bool restore_spill_snapshot() {
        spill::Snapshot snap;
        std::string err;
        if (!spill::read_file(spill_file_, *spill_identity_, spill_geometry(), snap, err)) {
            std::fprintf(stderr, "[glimmer] conversation-spill: saved file refused (%s)\n", err.c_str());
            return false;
        }
        kv_corrupted = true;  // until the H2D below completes
        try {
            for (int l = 0; l < model.cfg.n_layers; ++l) {
                const bool is_swa = model.cfg.sw_pattern[l] != 0;
                const auto& layer = snap.layers[(size_t) l];
                const size_t rb = is_swa ? spill_geometry().swa_row_bytes : spill_geometry().global_row_bytes;
                const auto& w = ws[model.layers[l].device];
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.layers[l].device));
                if (!is_swa) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_ptr(l, false), layer.k.data(),
                                                       (size_t) layer.rows * rb, cudaMemcpyHostToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_v_ptr(l, false), layer.v.data(),
                                                       (size_t) layer.rows * rb, cudaMemcpyHostToDevice, w.stream));
                } else {
                    const int ring_cap = target_swa_ring_cap;
                    const int d0 = (int)(snap.swa_oldest % ring_cap);
                    const int n1 = std::min<int>((int) layer.rows, ring_cap - d0);
                    const int n2 = (int) layer.rows - n1;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_ptr(l, true) + (size_t) d0 * rb,
                                                       layer.k.data(), (size_t) n1 * rb, cudaMemcpyHostToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_v_ptr(l, true) + (size_t) d0 * rb,
                                                       layer.v.data(), (size_t) n1 * rb, cudaMemcpyHostToDevice, w.stream));
                    if (n2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_ptr(l, true), layer.k.data() + (size_t) n1 * rb,
                                                           (size_t) n2 * rb, cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(spill_layer_v_ptr(l, true), layer.v.data() + (size_t) n1 * rb,
                                                           (size_t) n2 * rb, cudaMemcpyHostToDevice, w.stream));
                    }
                }
            }
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
        } catch (...) {
            kv_corrupted = true;
            return false;
        }
        cached_prompt = snap.tokens;
        kv_valid_end = (int) snap.token_count;
        target_swa_oldest = snap.swa_oldest;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        clear_swa_checkpoints();
        kv_corrupted = false;
        spill_restored_ = true;
        std::fprintf(stderr, "[glimmer] conversation-spill: restored %d tokens from %s\n",
                     kv_valid_end, spill_file_.c_str());
        return true;
    }

    void open_conversation_spill() {
        if (!options.conversation_spill_persist) return;
        spill_root_ = spill_root_for();
        std::error_code ec;
        std::filesystem::create_directories(spill_root_, ec);
        if (ec || !std::filesystem::is_directory(spill_root_, ec)) {
            std::fprintf(stderr, "[glimmer] conversation-spill: root %s cannot be used; spill off\n", spill_root_.c_str());
            return;
        }
        if (!compute_spill_identity()) return;
        const std::string keep = spill::persist_name(spill_identity_->model);
        const size_t cleaned = spill::clean_dead_fp_folders(spill_root_, keep);
        spill_dir_ = (std::filesystem::path(spill_root_) / keep).string();
        if (!std::filesystem::is_directory(spill_dir_, ec) && !std::filesystem::create_directory(spill_dir_, ec)) {
            std::fprintf(stderr, "[glimmer] conversation-spill: folder %s cannot be made; spill off\n", spill_dir_.c_str());
            spill_dir_.clear();
            return;
        }
        spill_lock_fd_ = spill::try_lock_folder(spill_dir_);
#if !defined(_WIN32)
        if (spill_lock_fd_ < 0) {
            std::fprintf(stderr, "[glimmer] conversation-spill: %s held by another engine; spill off\n", spill_dir_.c_str());
            spill_dir_.clear();
            return;
        }
#endif
        spill_enabled_ = true;
        spill_file_ = (std::filesystem::path(spill_dir_) / "conv.bin").string();
        if (std::filesystem::exists(spill_file_)) {
            if (!restore_spill_snapshot()) {
                std::error_code e2;
                std::filesystem::remove(spill_file_, e2);
                std::fprintf(stderr, "[glimmer] conversation-spill: removed invalid saved file %s\n", spill_file_.c_str());
            }
        }
        rt_info.conversation_spill_persist = spill_enabled_;
        rt_info.conversation_spill_dir = spill_enabled_ ? spill_dir_ : std::string();
        rt_info.conversation_spill_restored = spill_restored_;
        if (cleaned) std::fprintf(stderr, "[glimmer] conversation-spill: %zu folder(s) of other models or ended engines removed\n", cleaned);
        std::fprintf(stderr, "[glimmer] conversation-spill: persistent folder %s%s\n", spill_dir_.c_str(),
                     spill_restored_ ? " (restored)" : "");
    }

    // Graceful shutdown only: write the live solo KV cache.  A refusal leaves any
    // previous file untouched (write_file publishes atomically).
    bool save_spill_on_shutdown() {
        if (!spill_enabled_) {
            std::fprintf(stderr, "[glimmer] conversation-spill: save refused (persist off, lock not held, or no identity)\n");
            return false;
        }
        if (paged_batch_active || kv_corrupted || kv_valid_end <= 0 ||
            cached_prompt.size() != (size_t) kv_valid_end || target_swa_ring_cap <= 0) {
            std::fprintf(stderr, "[glimmer] conversation-spill: save refused (paged batch, corrupted KV, or no live conversation)\n");
            return false;
        }
        const double t0 = now_sec();
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        spill::Snapshot snap;
        snap.geo = spill_geometry();
        snap.token_count = (uint64_t) kv_valid_end;
        snap.tokens = cached_prompt;
        const uint64_t swa_rows = std::min<uint64_t>((uint64_t) kv_valid_end, (uint64_t) target_swa_ring_cap);
        snap.swa_oldest = (int64_t) kv_valid_end - (int64_t) swa_rows;
        try {
            for (int l = 0; l < model.cfg.n_layers; ++l) {
                const bool is_swa = model.cfg.sw_pattern[l] != 0;
                const size_t rb = is_swa ? snap.geo.swa_row_bytes : snap.geo.global_row_bytes;
                spill::Layer layer;
                layer.kind = is_swa ? 1 : 0;
                layer.rows = is_swa ? swa_rows : (uint64_t) kv_valid_end;
                layer.k.resize((size_t)(layer.rows * rb));
                layer.v.resize((size_t)(layer.rows * rb));
                if (!is_swa) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy(layer.k.data(), spill_layer_ptr(l, false),
                                                  (size_t) layer.rows * rb, cudaMemcpyDeviceToHost));
                    GLIMMER_CUDA_CHECK(cudaMemcpy(layer.v.data(), spill_layer_v_ptr(l, false),
                                                  (size_t) layer.rows * rb, cudaMemcpyDeviceToHost));
                } else {
                    const int d0 = (int)(snap.swa_oldest % target_swa_ring_cap);
                    const int n1 = std::min<int>((int) swa_rows, target_swa_ring_cap - d0);
                    const int n2 = (int) swa_rows - n1;
                    GLIMMER_CUDA_CHECK(cudaMemcpy(layer.k.data(), spill_layer_ptr(l, true) + (size_t) d0 * rb,
                                                  (size_t) n1 * rb, cudaMemcpyDeviceToHost));
                    GLIMMER_CUDA_CHECK(cudaMemcpy(layer.v.data(), spill_layer_v_ptr(l, true) + (size_t) d0 * rb,
                                                  (size_t) n1 * rb, cudaMemcpyDeviceToHost));
                    if (n2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpy(layer.k.data() + (size_t) n1 * rb, spill_layer_ptr(l, true),
                                                      (size_t) n2 * rb, cudaMemcpyDeviceToHost));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(layer.v.data() + (size_t) n1 * rb, spill_layer_v_ptr(l, true),
                                                      (size_t) n2 * rb, cudaMemcpyDeviceToHost));
                    }
                }
                snap.layers.push_back(std::move(layer));
            }
        } catch (...) {
            std::fprintf(stderr, "[glimmer] conversation-spill: save failed copying KV to host\n");
            return false;
        }
        std::string err;
        if (!spill::write_file(spill_file_, snap, *spill_identity_, err)) {
            std::fprintf(stderr, "[glimmer] conversation-spill: save failed (%s)\n", err.c_str());
            return false;
        }
        std::fprintf(stderr, "[glimmer] conversation-spill: saved %d tokens (%zu bytes) to %s in %.1f ms\n",
                     kv_valid_end, spill::payload_bytes_of(snap) + 80, spill_file_.c_str(),
                     (now_sec() - t0) * 1000.0);
        return true;
    }

    // Dual-GPU synchronization & staging
    PinnedBuf<float> h_stage_res;
    bool p2p_ok = false;
    CudaEventGuard ev_tap[2];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;
    CudaEventGuard ev_stage_h2d[2];
    int stage_h2d_dev = -1;
    bool stage_h2d_pending = false;

    // CUDA Graphs: solo per-width W in {1, 2, 4, 8, 16, 32, 64}, draft, and batched decode B in {1, 2, 4, 8, 16, 32, 64}
    // State: 0 = cold (eager warmup to populate cuBLASLt caches), 1 = warm (capture+launch), 2 = captured/attempted.
    cudaGraphExec_t graph_greedy_no_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_taps_state[kGraphWidthCount] = {};
    cudaGraph_t graph_verify16_raw = nullptr;
    cudaGraphExec_t graph_raw_no_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraph_t graph_draft_raw = nullptr;
    uint8_t graph_draft_state = 0;
    cudaGraph_t graph_tap_ingest16_raw = nullptr;
    bool graph_tap_ingest16_tried = false;
    bool cond_loop_tried = false;
    cudaGraphExec_t graph_batch_greedy[kBatchBucketCount] = {};
    uint8_t graph_batch_greedy_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_raw[kBatchBucketCount] = {};
    uint8_t graph_batch_raw_state[kBatchBucketCount] = {};
    PinnedBuf<int32_t> h_df_anchor;
    PinnedBuf<kernels::DFlashSampleParam> h_df_sample_param;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) impl->invalidate_cache();
        }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        clear_swa_checkpoints();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const noexcept {
        return w.has_wmma && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace&) const noexcept {
        return false;
    }

    bool can_gpu_embed() const noexcept {
        const int qt = model.tok_embd.qtype;
        return d_emb_table != nullptr && (qt == 0 || qt == 1 || qt == 8 || qt == 30) &&
               (qt != 8 || (model.cfg.n_embd >= 32 && (model.cfg.n_embd & 31) == 0));
    }

    bool will_use_nvfp4_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_mxfp8_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_fp4_tc(const DeviceWorkspace&, const GpuMatrix&, int) const noexcept {
        return false;
    }

    bool will_use_q8_1_proj(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                            bool is_batched_decode) const noexcept {
        if (is_float_qtype(mat.qtype) || ((mat.n_in & 31) != 0)) return false;
        if (mat.nvfp4_prepacked) return T <= 7;
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_fp4_tc(w, mat, T)) return false;
        return (T <= 16) || use_wide_dp4a(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)));
    }

    // Wide DP4A covers verify and short tails. T>64 stays on the tiled INT8 prefill kernel.
    static bool use_wide_dp4a(const DeviceWorkspace& w, int T) noexcept {
        return w.rdna2_prefill && T <= 64;
    }

    static bool tiled_i8(const DeviceWorkspace& w, const GpuMatrix& m, int T, bool batched) {
        return w.rdna2_prefill && !batched && T > 64 &&
               rdna2::prompt::supported(m.qtype, m.n_in, m.n_out);
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        h_emb_busy = false;
    }

    void wait_h_tok() {
        if (!h_tok_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_tok_h2d.get()));
        h_tok_busy = false;
    }

    int active_target_swa_ring_cap() const noexcept {
        return paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
    }

    void note_target_kv_write(int pos0, int T) {
        const int cap = active_target_swa_ring_cap();
        if (cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, uint8_t& state, Fn&& body,
                              cudaGraph_t* out_raw_graph = nullptr,
                              bool warmup_first = false) {
        if (state == 0 && warmup_first) {
            // Run 1 eager pass first so cuBLASLt heuristic caches & lazy modules initialize outside capture.
            state = 1;
            body();
            return true;
        }
        if (state < 2) {
            state = 2;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    if (inst_err != cudaSuccess) {
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d instantiate failed err=%d\n", dev, int(inst_err));
                        }
                        cudaGetLastError();
                        cudaGraphDestroy(g);
                        exec = nullptr;
                    } else if (exec) {
                        // On Windows WDDM HIP, hipGraphUpload may return hipErrorNotSupported;
                        // hipGraphLaunch uploads lazily on first launch, so NEVER destroy exec if upload fails!
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                        }
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d CAPTURED ok (upload=%d)\n", dev, int(up_err));
                        }
                        if (out_raw_graph != nullptr) {
                            if (*out_raw_graph) cudaGraphDestroy(*out_raw_graph);
                            *out_raw_graph = g;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    } else {
                        cudaGraphDestroy(g);
                    }
                } else {
                    const auto end_err = cudaGetLastError();
                    if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                        std::fprintf(stderr, "[glimmer][graph] dev=%d endCapture failed err=%d\n", dev, int(end_err));
                    }
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    explicit Impl(const GlimmerEngineOptions& opts)
        : options(opts),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          use_kv_split(std::getenv("GLIMMER_KV_SPLIT") == nullptr ||
                       std::atoi(std::getenv("GLIMMER_KV_SPLIT")) != 0),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          use_fast_exp2(opts.fast_exp2 ||
                        (std::getenv("GLIMMER_FAST_EXP2") != nullptr &&
                         std::atoi(std::getenv("GLIMMER_FAST_EXP2")) != 0)),
          disable_tc16(opts.disable_tc16 ||
                       (std::getenv("GLIMMER_NO_TC16") != nullptr &&
                        std::atoi(std::getenv("GLIMMER_NO_TC16")) != 0)),
          use_gpu_sample(std::getenv("GLIMMER_GPU_SAMPLE") == nullptr ||
                         std::atoi(std::getenv("GLIMMER_GPU_SAMPLE")) != 0),
          attn_wmma_split_mode((std::getenv("GLIMMER_HIP_WMMA_SPLIT") != nullptr &&
                                std::getenv("GLIMMER_HIP_WMMA_SPLIT")[0] != '\0')
                                   ? std::atoi(std::getenv("GLIMMER_HIP_WMMA_SPLIT"))
                                   : 2),
          use_wmma_ffn_q81(std::getenv("GLIMMER_HIP_FFN_Q81") == nullptr ||
                           std::atoi(std::getenv("GLIMMER_HIP_FFN_Q81")) != 0),
          use_wmma_multi3(std::getenv("GLIMMER_HIP_MULTI3") == nullptr ||
                          std::atoi(std::getenv("GLIMMER_HIP_MULTI3")) != 0),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 7 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          prof_ops(opts.profile_ops ||
                   (std::getenv("GLIMMER_PROFILE_OPS") != nullptr &&
                    std::atoi(std::getenv("GLIMMER_PROFILE_OPS")) != 0)),
          prof_rounds(opts.profile_rounds || (std::getenv("GLIMMER_PROFILE") != nullptr)) {

        if (opts.gpus != 1 && opts.gpus != 2) {
            throw std::runtime_error("strata-glimmer supports --gpus 1 or 2");
        }
        if (parallel_slots > 1 && opts.gpus > 1) {
            throw std::runtime_error("Multi-request continuous batching (--parallel > 1) requires --gpus 1");
        }
        // Match T=1 and T=16 Global KV split count (32) on <= 32K contexts for tighter greedy parity.
        kv_splits_t1 = (max_ctx <= 32768) ? 32 : 64;
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T1"); e && *e) {
            kv_splits_t1 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T16"); e && *e) {
            kv_splits_t16 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_SPEC_MODE");
            e && (std::strcmp(e, "ze") == 0 || std::strcmp(e, "ZE") == 0)) {
            use_ze_spec = true;
        }
        if (const char* e = std::getenv("GLIMMER_TC16_BM"); e && *e) {
            const int v = std::atoi(e);
            if (v == 16 || v == 32 || v == 64) tc16_bm_mode = v;
        }

        // --conversation-spill-persist: pin Auto KV modes from a saved file before planning.
        pin_spill_kv_modes();

        // 1. Probe CUDA devices & Host RAM for whole-PC placement planning.
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " CUDA device(s) available");
        }

        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;

        std::string dev0_gcn;
        for (int d = 0; d < opts.gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            size_t free_b = 0, total_b = 0;
            GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const bool is_uma_dev = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            if (d == 0) {
                dev0_gcn = prop.gcnArchName;
                preq.sm_major = prop.major;
                preq.sm_minor = prop.minor;
                preq.sm_count = prop.multiProcessorCount;
                preq.is_uma = is_uma_dev;
                preq.arch_override = classify_hip_arch(prop.gcnArchName, is_uma_dev);
            }
            const uint64_t res_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), is_uma_dev, preq.is_windows);
            const uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + res_b);
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        const GlimmerPlacementPlan plan = plan_glimmer_placement(preq);

        // 2. Resolve final runtime options (honoring explicit user overrides over Auto).
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        if (opts.swa_kv_mode != KvMode::Auto) {
            swa_kv_mode = opts.swa_kv_mode;
        } else {
            // Honor planner auto SWA KV format (Q8_0 automatically at C >= 32 or high-C VRAM pressure).
            swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        }
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        // Prefill chunk size (#11276: allow up to 8192; #11929: cap smaller Windows RDNA4 gfx1200 to 512).
        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 8192);
        } else if (const char* e = std::getenv("GLIMMER_PREFILL_CHUNK"); e && *e) {
            kMaxChunk = std::clamp(std::atoi(e), 64, 8192);
        } else {
            const int min_auto_chunk = (parallel_slots > 1 && parallel_slots < 16) ? 256 : 64;
            kMaxChunk = std::clamp(plan.prefill_chunk, min_auto_chunk, 8192);
#ifdef _WIN32
            // #11929: Smaller RDNA4 (gfx1200, e.g. RX 9060 XT) on Windows WDDM: cap auto chunk to 512
            // (paired with mid-pass stream sync) to prevent 2s WDDM TDR hangs at 16K-18K tokens.
            // Note: Windows HIP reports WGP count (32 on 64-CU gfx1201 R9700), so match gfx1200 explicitly.
            if (hip_compat::gcn_starts_with(dev0_gcn.c_str(), "gfx1200")) {
                kMaxChunk = std::min(kMaxChunk, 512);
            }
#endif
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));

        // Suffix Lookahead policy (default ON standalone & chained unless explicitly disabled).
        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            const char* es = std::getenv("GLIMMER_SUFFIX");
            use_suffix = (es == nullptr || std::atoi(es) != 0);
        }

        use_fp8_prefill = false;
        use_nvfp4_prefill = false;

        // Host-RAM DFlash-2 selector & CPU FFN load options.
        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            for (int l = 0; l < kGlimmerLayers; ++l) load_opts.cpu_ffn_groups[l] = g;
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }

        const int split_override = (opts.split_layer > 0)
                                       ? opts.split_layer
                                       : ((opts.gpus == 2) ? plan.split_layer : 0);

        // 3. Load optional CPU vision encoder & image caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            // Gate #10 Universal ALL-GPU Dynamic Elastic Vision: GPU vision active on ALL GPUs regardless of VRAM
            // unless user explicitly requested --vision-mode cpu; VRAM is released immediately post-encode (0 MiB idle).
            const bool vision_gpu = (opts.vision_mode != VisionDeviceMode::Cpu);
            vision->set_use_gpu(vision_gpu);
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on %s: %s (image_size=%d, proj_dim=%d)\n",
                         vision_gpu ? "GPU (Universal Elastic HIP, 0 MiB idle, CPU fallback)" : "CPU/RAM (0 VRAM)",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }

        // 4. Load target (+ optional DFlash-2 draft) weights with placement options.
        // #11065: Direct-on-load lossless IQ* -> RP_Q* repacking through ONE reusable GPU staging buffer:
        // avoids hundreds of post-load hipMalloc+hipFree cycles and WDDM suballocator heap retention.
        void* d_direct_stage = nullptr;
        size_t d_direct_stage_cap = 0;
        int direct_repack_count = 0;
        size_t direct_repack_delta_total = 0;
        const double direct_repack_t0 = now_sec();
        struct DirectRepackRec {
            std::string name;
            int device = 0;
            int orig_qt = 0;
            int dst_qt = 0;
            size_t orig_bytes = 0;
            size_t new_bytes = 0;
        };
        std::vector<DirectRepackRec> direct_repack_recs;
        struct DirectStageCleanup {
            void*& ptr;
            ~DirectStageCleanup() {
                if (ptr) {
                    (void)cudaSetDevice(0);
                    (void)cudaFree(ptr);
                    ptr = nullptr;
                }
            }
        } direct_stage_cleanup{d_direct_stage};

        const char* env_iq_off = std::getenv("GLIMMER_IQ_REPACK");
        const bool want_direct_repack = !(env_iq_off && env_iq_off[0] == '0') && opts.gpus == 1;
        size_t direct_repack_budget = 0;
        size_t direct_repack_min_free = 512ull << 20;
        if (want_direct_repack) {
            size_t free0 = 0, tot0 = 0;
            if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free0, &tot0) == cudaSuccess) {
                const size_t global_row_b = kv_row_bytes_for_mode(global_kv_mode, 2, 128);
                const int64_t ctx_pages = (max_ctx + 63) / 64;
                const uint64_t kv_min_b = static_cast<uint64_t>(13) * 2ull * 64ull *
                                          static_cast<uint64_t>(global_row_b) * static_cast<uint64_t>(ctx_pages);
                const uint64_t swa_kv_b = plan.swa_kv_bytes;
                const uint64_t scratch_b = estimate_prefill_scratch_bytes(kMaxChunk);
                const uint64_t pa_scratch_b =
                    (plan.arch == GlimmerArchClass::Rdna2)
                        ? static_cast<uint64_t>(hip_pa::scratch_bytes(std::max(kMaxChunk, kMaxDraft), 2))
                        : 0ull;
#ifdef _WIN32
                const uint64_t min_res_b = paged_batch_active ? (2048ull << 20) : (1280ull << 20);
#else
                const uint64_t min_res_b = 512ull << 20;
#endif
                const uint64_t reserve_b = std::max<uint64_t>(plan.vram_safety_reserve_bytes, min_res_b);
                const uint64_t post_load_need = kv_min_b + swa_kv_b + scratch_b + pa_scratch_b;
                const uint64_t base_need =
                    preq.total_active_bytes + preq.draft_bytes +
                    (load_opts.host_selector ? 0ull : preq.selector_bytes) +
                    post_load_need + reserve_b;
                direct_repack_min_free = std::max<size_t>(512ull << 20, static_cast<size_t>(post_load_need + (256ull << 20)));
                if (free0 > base_need) {
                    direct_repack_budget = free0 - static_cast<size_t>(base_need);
                }
                uint64_t wddm_b = 0, wddm_u = 0;
                if (!preq.is_uma && hip_compat::query_wddm_local_vram(tot0, wddm_b, wddm_u)) {
                    const uint64_t wddm_free = (wddm_b > wddm_u) ? (wddm_b - wddm_u) : 0ull;
                    const size_t wddm_budget = (wddm_free > base_need) ? static_cast<size_t>(wddm_free - base_need) : 0u;
                    if (wddm_budget < direct_repack_budget) direct_repack_budget = wddm_budget;
                }
            }
        }
        if (want_direct_repack && direct_repack_budget >= (64ull << 20)) {
            load_opts.direct_repack_fn = [&](int dev, const std::string& name, int src_qt,
                                             int n_in, int n_out, const uint8_t* raw_data, size_t raw_bytes,
                                             void*& out_d_ptr, int& out_qt, size_t& out_bytes) -> bool {
                if (dev != 0 || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return false;
                const int dst_qt = glimmer_repack_target_qtype(src_qt);
                if (dst_qt == 0) return false;
                const size_t rb = glimmer_repack_row_bytes(dst_qt, n_in);
                if (rb == 0) return false;
                const size_t new_b = rb * static_cast<size_t>(n_out);
                const size_t delta_b = (new_b > raw_bytes) ? (new_b - raw_bytes) : 0u;
                if (delta_b > direct_repack_budget) return false;

                GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
                size_t cur_free = 0, cur_tot = 0;
                if (cudaMemGetInfo(&cur_free, &cur_tot) != cudaSuccess ||
                    cur_free < new_b + direct_repack_min_free) {
                    (void)cudaGetLastError();
                    return false;
                }
                if (raw_bytes > d_direct_stage_cap) {
                    if (d_direct_stage) {
                        GLIMMER_CUDA_CHECK(cudaFree(d_direct_stage));
                        d_direct_stage = nullptr;
                        d_direct_stage_cap = 0;
                    }
                    const size_t alloc_cap = std::max(raw_bytes, static_cast<size_t>(96ull << 20));
                    if (cudaMalloc(&d_direct_stage, alloc_cap) != cudaSuccess || !d_direct_stage) {
                        (void)cudaGetLastError();
                        return false;
                    }
                    d_direct_stage_cap = alloc_cap;
                }
                void* dst_ptr = nullptr;
                if (cudaMalloc(&dst_ptr, new_b) != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    return false;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(d_direct_stage, raw_data, raw_bytes, cudaMemcpyHostToDevice));
                if (!glimmer_repack_iq_gpu(src_qt, d_direct_stage, dst_qt, dst_ptr, n_in, n_out, nullptr)) {
                    (void)cudaGetLastError();
                    (void)cudaFree(dst_ptr);
                    return false;
                }
                direct_repack_budget = (direct_repack_budget >= delta_b) ? (direct_repack_budget - delta_b) : 0u;
                direct_repack_delta_total += delta_b;
                ++direct_repack_count;
                direct_repack_recs.push_back(DirectRepackRec{name, dev, src_qt, dst_qt, raw_bytes, new_b});
                out_d_ptr = dst_ptr;
                out_qt = dst_qt;
                out_bytes = new_b;
                return true;
            };
        }

        model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);
        if (d_direct_stage) {
            (void)cudaSetDevice(0);
            (void)cudaDeviceSynchronize();
            (void)cudaFree(d_direct_stage);
            d_direct_stage = nullptr;
            d_direct_stage_cap = 0;
        }
        if (direct_repack_count > 0) {
            hip_wmma::dispatch_stats().direct_iq_repack.fetch_add(
                static_cast<uint64_t>(direct_repack_count), std::memory_order_relaxed);
            size_t f_now = 0, t_now = 0;
            (void)cudaMemGetInfo(&f_now, &t_now);
            std::fprintf(stderr,
                         "[glimmer] direct_iq_repack: repacked=%d mats (+%.2fGiB, %.3fs, free=%.2fGiB)\n",
                         direct_repack_count,
                         static_cast<double>(direct_repack_delta_total) / (1024.0 * 1024.0 * 1024.0),
                         now_sec() - direct_repack_t0,
                         static_cast<double>(f_now) / (1024.0 * 1024.0 * 1024.0));
        }

        // 5. Validate loaded model dimensions & contracts.
        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.qtype >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.qtype), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }

        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0 || dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer invalid draft sliding_window or target_layers");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16 ||
                dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer invalid draft selector/mask parameters");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
            if (model.df_sel_pred.qtype != 30 || model.df_sel_succ.qtype != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (qtype=30) draft selector tables");
            }
            if (model.selector_on_host) {
                if (!model.h_sel_pred || !model.h_sel_succ) {
                    throw std::runtime_error("strata-glimmer host_selector active but pinned selector tables null");
                }
                host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                h_df_cands.alloc(15u * 16u);
                h_df_cand_cnt.alloc(15u);
                h_df_gate.alloc(15u * static_cast<size_t>(dc.selector_rank));
                h_df_ids_sel.alloc(static_cast<size_t>(kMaxDraft));
                h_df_cand_q_sel.alloc(15u * 16u);
            }
        }

        // 6. Inspect CPU FFN splits & spin up HostFfnPool if any layer is split.
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[2] = {0, 0};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr,
                         "[glimmer] hybrid CPU+GPU FFN active: %d layers split (%d groups, %.1f MiB RAM, %d CPU workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / (1024.0 * 1024.0), n_workers);
        }

        // 7. Compute compact modulo SWA & draft KV ring capacities (NO power-of-2 4096 rounding!).
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        const bool ample_swa_headroom = (!has_cpu_ffn && kMaxChunk >= 256 && target_sw_win >= 256);
        swa_ckpt_allowed = (parallel_slots == 1 && host_ram.usable_budget_bytes >= 8ull * kGiB);
        const int swa_slack = (ample_swa_headroom && parallel_slots == 1) ? std::max(max_write_t, 2048) : max_write_t;
        compute_compact_ring_caps(max_ctx, target_sw_win, swa_slack,
                                  target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            const bool ample_draft_headroom = (opts.prefill_chunk == 0 && !has_cpu_ffn && kMaxChunk >= 512 && draft_sw_win >= 256);
            const int df_slack = (ample_draft_headroom && parallel_slots == 1)
                                     ? std::max(2 * kMaxDraft, std::min(2048, swa_slack))
                                     : (2 * kMaxDraft);
            compute_compact_ring_caps(max_ctx, draft_sw_win, df_slack,
                                      draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        // Classify global vs SWA layers.
        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) {
                global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
            }
        }

        paged_batch_active = (parallel_slots > 1 && model.num_gpus == 1);
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            // #11809: Use full kMaxChunk for 2..15 slots (keep 64 for >=16 slots).
            batch_prefill_chunk = (parallel_slots >= 16) ? std::min(kMaxChunk, 64) : kMaxChunk;
            const int batch_swa_slack = batch_prefill_chunk;
            batch_swa_cap = (target_sw_win > 0 && target_sw_win + batch_swa_slack < max_ctx)
                                ? (target_sw_win + batch_swa_slack)
                                : max_ctx;
            max_pages_per_slot = (max_ctx + 63) / 64;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) throw std::runtime_error("strata-glimmer max_k overflow");
        max_k = (max_k + 31) & ~31;

        // 8. Dual-GPU peer access & events.
        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            ev_tap[0].create(0, cudaEventDisableTiming);
            ev_tap[1].create(1, cudaEventDisableTiming);
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            ev_stage_h2d[0].create(0, cudaEventDisableTiming);
            ev_stage_h2d[1].create(1, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_stage_res.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        }

        // 9. Allocate per-device workspaces, 32 MiB double-buffered tile unpack pool, and KV caches.
        const int tail_dev = model.num_gpus - 1;
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        max_logit_rows = std::max(solo_logit_cap, paged_batch_active ? batch_bucket(parallel_slots) : 0);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            w.sm_major = prop.major;
            w.sm_minor = prop.minor;
            w.sm_count = prop.multiProcessorCount;
            w.has_wmma = hip_compat::gcn_has_wmma(prop.gcnArchName);
            const bool is_uma_w = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            w.arch_class = classify_hip_arch(prop.gcnArchName, is_uma_w);
            // #12399: Honor gcn_is_rdna35 (Strix Halo gfx1151) UMA awareness even when prop.integrated==0.
            w.is_uma = is_uma_w;
            // #11909/#11183: On RDNA2 (no WMMA), default draft_offer_k=4 unless explicitly overridden via --draft-k.
            if (d == 0 && !w.has_wmma && model.df_cfg.enabled && !opts.draft_offer_k_explicit) {
                draft_offer_k = 4;
                std::fprintf(stderr, "[glimmer] rdna2 (%s): defaulting draft_offer_k=4 (use --draft-k to override)\n",
                             prop.gcnArchName);
            }
            const bool is_rdna2_gfx103 =
                (prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0);
            const char* fast = std::getenv("GLIMMER_RDNA2_PREFILL");
            const bool rdna2_opt_out = (fast && (std::strcmp(fast, "0") == 0 || std::strcmp(fast, "off") == 0));
            const bool rdna2_opt_in = (fast && std::strcmp(fast, "1") == 0);
            w.rdna2_prefill = (is_rdna2_gfx103 && !rdna2_opt_out) || (rdna2_opt_in && is_rdna2_gfx103);
            if (w.rdna2_prefill && model.df_cfg.enabled && model.num_gpus == 1 && parallel_slots == 1 &&
                model.selector_on_host && (draft_offer_k == 4 || draft_offer_k == 7 || draft_offer_k == 8)) {
                short_host_rows = draft_offer_k;
            }
            const char* taps = std::getenv("GLIMMER_FAST_TAPS");
            const bool taps_opt_out = (taps && (std::strcmp(taps, "0") == 0 || std::strcmp(taps, "off") == 0));
            if (w.rdna2_prefill && !taps_opt_out && model.num_gpus == 1 &&
                model.df_cfg.enabled && model.df_fc.qtype == 12 && model.df_fc.n_in % 256 == 0 &&
                model.df_fc.n_out % 64 == 0) {
                fast_draft_taps = true;
                std::fprintf(stderr, "[glimmer] rdna2 (%s): tiled Q4_K DFlash prefill active\n", prop.gcnArchName);
            }
            if (w.rdna2_prefill) {
                std::fprintf(stderr, "[glimmer] GLIMMER_RDNA2_PREFILL: device %d (%s) uses tiled INT8 prompt projections (default-ON)\n", d, prop.gcnArchName);
                std::fprintf(stderr, "[glimmer] rdna2 (%s): wide DP4A for T<=64 on device %d\n", prop.gcnArchName, d);
            }
            if (short_host_rows) {
                std::fprintf(stderr, "[glimmer] rdna2 (%s): short host draft rows=%d\n", prop.gcnArchName, short_host_rows);
            }

            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            w.ev_tok_h2d.create(d, cudaEventDisableTiming);
            // Cleanroom AMD HIP backend uses native Wave32 WMMA + tiled dense GEMMs (0 rocBLAS/hipBLAS/hipBLASLt!).


            // Dynamic tile dequantization pool (32 MiB baseline; 128 MiB on >= 20 GiB RDNA3/3.5/4 GPUs & Strix Halo UMA for 4x fewer prefill tile launches)
            const size_t hip_default_tile_pool =
                (prop.totalGlobalMem >= (19ull << 30))
                    ? (128ull << 20)
                    : (2ull * DeviceWorkspace::kTileDeqPanelBytes);
            w.tile_deq_pool_bytes = std::max<size_t>(
                hip_default_tile_pool,
                static_cast<size_t>(plan.tile_deq_pool_bytes));
            w.tile_deq_panel_bytes = w.tile_deq_pool_bytes / 2u;
            w.tile_deq_buf = w.alloc<uint8_t>(w.tile_deq_pool_bytes);
            w.d_amax_u32   = w.alloc<uint32_t>(1);
            w.d_act_scale  = w.alloc<float>(1);
            if (d == 0) {
                w.d_tok_ids = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
            }

            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            // Lifetime-aliased activation arenas (Arena A: Q/K/V/gate/attn_out & FFN gate/act; Arena B: branch & FFN up)
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;

            if (model.num_gpus == 2 && d != model.draft_device && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            }

            // Shared activation quant buffer (Q8_1 / FP16 / BF16)
            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const size_t act_scratch = std::max<size_t>(
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(__half));
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            w.q8_1  = shared_act;
            w.x_f16 = reinterpret_cast<__half*>(shared_act);
            // Sized for full kMaxDraft (16) tokens so Wave 2 fused WMMA FFN->Q8_1 writes directly without aliasing w.q8_1!
            w.ffn_q8_1 = w.alloc<uint8_t>(static_cast<size_t>(kMaxDraft) * ((static_cast<size_t>(I) + 31u) / 32u) * 36u);

            // Hybrid CPU+GPU FFN per-device double-buffered copy streams & private d_y_cpu[2]
            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_out_stream, cudaStreamNonBlocking));
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_in_stream, cudaStreamNonBlocking));
                w.ev_x_ready.create(d, cudaEventDisableTiming);
                w.ev_d2h_done.create(d, cudaEventDisableTiming);
                w.ev_h2d_done.create(d, cudaEventDisableTiming);
                for (int s = 0; s < 2; ++s) {
                    w.ev_h2d_slot_done[s].create(d, cudaEventDisableTiming);
                    w.ev_cpu_y_consumed[s].create(d, cudaEventDisableTiming);
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV + TC16 Split-K scratch
            if (use_kv_split && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.n_head) *
                                    static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                w.kv_part_o_floats = n_ml * static_cast<size_t>(cfg.head_dim);
                w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
                // #11690: RDNA2 dot2 one-wave attention promoted default-ON on gfx103x (opt-out STRATA_GLIMMER_PA_RDNA2=0).
                const char* pa_env = std::getenv("STRATA_GLIMMER_PA_RDNA2");
                const bool pa_opt_out = (pa_env && (std::strcmp(pa_env, "0") == 0 || std::strcmp(pa_env, "off") == 0));
                if (!pa_opt_out && hip_pa::device_ok()) {
                    w.pa_scratch = w.alloc<char>(hip_pa::scratch_bytes(std::max(kMaxChunk, kMaxDraft), cfg.n_kv));
                    std::fprintf(stderr, "[glimmer] STRATA_GLIMMER_PA_RDNA2: device %d uses RDNA2 dot2 attention default-ON (global K/V %s, window K/V %s)\n",
                                 d, kv_mode_name(global_kv_mode), kv_mode_name(swa_kv_mode));
                }
            }

            // Logits, argmax, topk16, and DFlash-2 scratch
            const bool is_tail  = (d == model.num_gpus - 1);
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            if (is_tail || is_draft) {
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size));
                const size_t topk_elems = std::max<size_t>(
                    short_host_rows ? size_t(short_host_rows) * 32u * 16u : 15u * 16u * 16u,
                    static_cast<size_t>(max_arg_rows) * 32u);
                w.topk_part = w.alloc<kernels::DraftCand>(topk_elems);
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                if (model.df_cfg.enabled && !is_draft) {
                    w.df_cands  = w.alloc<kernels::DraftCand>(15u * 16u);
                    w.df_cand_q = w.alloc<float>(15u * 16u);
                    w.df_ids    = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                    w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                }
            }
            if (is_draft) {
                w.topk_part_cnt = w.alloc<uint8_t>(short_host_rows ? size_t(short_host_rows) * 32u : 15u * 16u);
                const auto& dc = model.df_cfg;
                w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch; // aliases Arena B
                w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(15u * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<kernels::DraftCand>(15u * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(15u);
                w.df_cand_q = w.alloc<float>(15u * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(1);
                w.df_sample_param = w.alloc<kernels::DFlashSampleParam>(1);
                w.df_d_kv_len = w.alloc<int>(1);
                w.df_d_min_pos = w.alloc<int>(1);
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_min_pos, 0);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                         static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                }
            }

            // Allocate KV caches: either Paged Multi-Request pools (parallel_slots > 1) or Solo pools (C1).
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t swa_row_bytes    = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);

            if (paged_batch_active) {
                const uint64_t bytes_per_page_all =
                    static_cast<uint64_t>(std::max(1, n_global_layers)) * 2ull * 64ull *
                    static_cast<uint64_t>(global_row_bytes);
                int n_swa_layers = 0;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) ++n_swa_layers;
                }
                const uint64_t swa_bytes_per_slot =
                    static_cast<uint64_t>(n_swa_layers) * 2ull *
                    static_cast<uint64_t>(batch_swa_cap) * static_cast<uint64_t>(swa_row_bytes);
                // Windows WDDM shared spill guard: cap parallel_slots & paged_pages strictly below
                // dedicated DXGI local VRAM budget so high --parallel/--ctx never spills to shared RAM.
                {
                    size_t pre_free_b = 0, pre_total_b = 0;
                    GLIMMER_CUDA_CHECK(cudaMemGetInfo(&pre_free_b, &pre_total_b));
                    uint64_t wddm_budget = 0, wddm_usage = 0;
                    if (!w.is_uma && hip_compat::query_wddm_local_vram(pre_total_b, wddm_budget, wddm_usage)) {
                        const uint64_t wddm_guard = std::max<uint64_t>(
                            plan.vram_safety_reserve_bytes,
                            std::max<uint64_t>(2048ull << 20, static_cast<uint64_t>(pre_total_b) / 12u));
                        const uint64_t wddm_avail =
                            (wddm_budget > wddm_usage + wddm_guard) ? (wddm_budget - wddm_usage - wddm_guard) : 0ull;
                        const uint64_t min_per_slot = swa_bytes_per_slot + bytes_per_page_all * 4ull;
                        if (min_per_slot > 0 && static_cast<uint64_t>(parallel_slots) * min_per_slot > wddm_avail) {
                            const int capped = std::max(1, static_cast<int>(wddm_avail / min_per_slot));
                            if (capped < parallel_slots) {
                                std::fprintf(stderr,
                                             "[glimmer] WDDM spill guard: capping parallel_slots %d -> %d "
                                             "(dedicated local budget %.2f GiB, usage %.2f GiB, guard %.2f GiB)\n",
                                             parallel_slots, capped,
                                             static_cast<double>(wddm_budget) / (1024.0 * 1024.0 * 1024.0),
                                             static_cast<double>(wddm_usage) / (1024.0 * 1024.0 * 1024.0),
                                             static_cast<double>(wddm_guard) / (1024.0 * 1024.0 * 1024.0));
                                parallel_slots = capped;
                                batch_slots_state.resize(static_cast<size_t>(parallel_slots));
                            }
                        }
                    }
                }
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_row_bytes;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) {
                        w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                        w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    }
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) *
                                                   static_cast<size_t>(max_pages_per_slot));
                GLIMMER_CUDA_CHECK(cudaMemset(
                    w.d_page_tables, 0xFF,
                    static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
                w.d_slot_ids         = w.alloc<int32_t>(64);
                w.d_slot_pos         = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax     = w.alloc<int32_t>(64);

                // Size global physical page pool to fill remaining safe VRAM cleanly
                // (strictly capped below Windows WDDM dedicated budget so VidMm never spills to system RAM).
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                uint64_t reserve_b = std::min<uint64_t>(
                    plan.vram_safety_reserve_bytes,
                    (free_b > 256ull * kMiB) ? (free_b - 256ull * kMiB) : 0ull);
                uint64_t avail_for_pages = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
                {
                    uint64_t wddm_budget = 0, wddm_usage = 0;
                    if (!w.is_uma && hip_compat::query_wddm_local_vram(total_b, wddm_budget, wddm_usage)) {
                        const uint64_t wddm_guard = std::max<uint64_t>(
                            plan.vram_safety_reserve_bytes,
                            std::max<uint64_t>(2048ull << 20, static_cast<uint64_t>(total_b) / 12u));
                        const uint64_t wddm_avail =
                            (wddm_budget > wddm_usage + wddm_guard) ? (wddm_budget - wddm_usage - wddm_guard) : 0ull;
                        if (wddm_avail < avail_for_pages) {
                            avail_for_pages = wddm_avail;
                        }
                    }
                }
                const int64_t max_needed_pages =
                    static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
                const int64_t avail_pages = static_cast<int64_t>(avail_for_pages / bytes_per_page_all);
                total_phys_pages = std::min(max_needed_pages, avail_pages);
                if (total_phys_pages < parallel_slots) {
                    throw std::runtime_error(
                        "Insufficient free VRAM for paged global KV pool (need at least " +
                        std::to_string(parallel_slots) + " pages, available " +
                        std::to_string(avail_pages) + "; try --kv nvfp4 or --kv q4_1 or --kv-swa q8_0)");
                }
                kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot, 64);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
                const size_t pool_layer_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_row_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                    w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                }
                const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                    opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                tiered_kv.configure(
                    static_cast<uint64_t>(total_phys_pages) * bytes_per_page_all,
                    plan.global_kv_ram_tier1_bytes,
                    plan.global_kv_ssd_tier2_bytes,
                    resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
            } else {
                if (d == 0) {
                    const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                        opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                    tiered_kv.configure(
                        plan.global_kv_vram_bytes,
                        plan.global_kv_ram_tier1_bytes,
                        plan.global_kv_ssd_tier2_bytes,
                        resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
                }
                w.cache_k.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_k8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));

                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    const bool is_full = (cfg.sw_pattern[l] == 0);
                    const KvMode lkv = is_full ? global_kv_mode : swa_kv_mode;
                    const size_t rb = is_full ? global_row_bytes : swa_row_bytes;
                    const int cap = is_full ? max_ctx : target_swa_alloc_cap;
                    const size_t total_bytes = static_cast<size_t>(cap) * rb;
                    if (elastic && is_full && strata::nemochonk::nc_vmm_granularity(d) > 0) {
                        const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * rb;
                        if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                            !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                            throw std::runtime_error("HIP VMM elastic KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                        void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                        void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (lkv == KvMode::Fp16) {
                        const size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(cfg.n_kv) *
                                             static_cast<size_t>(cfg.head_dim);
                        w.cache_k[l] = w.alloc<__half>(elems);
                        w.cache_v[l] = w.alloc<__half>(elems);
                    } else {
                        w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                        w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                    }
                }
                if (elastic && strata::nemochonk::nc_vmm_granularity(d) > 0) kv_mapped_tokens = std::min(max_ctx, kv_init_tokens); else if (elastic) { elastic = false; std::fprintf(stderr, "[glimmer] HIP VMM unsupported on device %d; using static KV pool\n", d); }
            }
        }

        // 10. Host pinned I/O buffers & zero-copy host-mapped embedding registration.
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_tok_ids.alloc(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
        h_out_ids.alloc(static_cast<size_t>(std::max(kMaxSoloVerify, 64)));
        h_out_acc.alloc(static_cast<size_t>(kMaxSoloVerify));
        {
            const int emb_qt = model.tok_embd.qtype;
            const bool emb_qt_ok = (emb_qt == 0 || emb_qt == 1 || emb_qt == 8 || emb_qt == 30) &&
                                   (emb_qt != 8 || (cfg.n_embd >= 32 && (cfg.n_embd & 31) == 0));
            if (emb_qt_ok && !model.tok_embd.data.empty()) {
                int can_map = 0;
                if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && can_map) {
                    void* host_ptr = const_cast<uint8_t*>(model.tok_embd.data.data());
                    const size_t host_bytes = model.tok_embd.data.size();
                    cudaError_t reg_err = cudaHostRegister(
                        host_ptr, host_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                    if (reg_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        reg_err = cudaHostRegister(host_ptr, host_bytes, cudaHostRegisterMapped);
                    }
                    if (reg_err == cudaSuccess) {
                        void* dev_ptr = nullptr;
                        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr != nullptr) {
                            d_emb_table = dev_ptr;
                            emb_table_registered = true;
                        } else {
                            (void)cudaGetLastError();
                            (void)cudaHostUnregister(host_ptr);
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (paged_batch_active) {
            h_slot_ids.alloc(64);
            h_slot_pos.alloc(64);
            h_batch_tokens.alloc(64);
            h_prefill_slot_ids.resize(static_cast<size_t>(kMaxChunk));
            h_prefill_slot_pos.resize(static_cast<size_t>(kMaxChunk));
        }
        if (model.df_cfg.enabled) {
            h_df_anchor.alloc(1);
            h_df_sample_param.alloc(1);
            h_df_sample_param.get()[0] = kernels::DFlashSampleParam{0.0f, 1.0f, 0ull};
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        h_ids.resize(static_cast<size_t>(kMaxSoloVerify));
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
        }

        // Enable PDL (Programmatic Dependent Launch) on Hopper / Blackwell (sm_90+).
        {
            bool all_sm90 = true;
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].sm_major < 9) all_sm90 = false;
            }
            strata::glimmer::pdl::set_enabled(all_sm90);
        }

        // 10b. Register direct-repacked matrices for dynamic KV/Vision eviction, then repack any remaining IQ* weights.
        target_gguf_path = opts.target_gguf;
        if (!direct_repack_recs.empty()) {
            std::unordered_map<std::string, std::pair<GpuMatrix*, int>> mat_by_name;
            for (int l = 0; l < model.cfg.n_layers; ++l) {
                auto& lw = model.layers[static_cast<size_t>(l)];
                const std::string p = "blk." + std::to_string(l) + ".";
                if (!lw.host_ffn.active()) {
                    mat_by_name[p + "ffn_gate.weight"] = {&lw.wffn_gate, 1000};
                    mat_by_name[p + "ffn_up.weight"]   = {&lw.wffn_up,   1000};
                    mat_by_name[p + "ffn_down.weight"] = {&lw.wffn_down, 1000};
                }
                mat_by_name[p + "attn_q.weight"]      = {&lw.wq,    200};
                mat_by_name[p + "attn_gate.weight"]   = {&lw.wgate, 200};
                mat_by_name[p + "attn_output.weight"] = {&lw.wo,    200};
            }
            mat_by_name["output.weight"] = {&model.output_weight, 100};
            for (const auto& rec : direct_repack_recs) {
                auto it = mat_by_name.find(rec.name);
                if (it != mat_by_name.end() && it->second.first->d_ptr != nullptr &&
                    it->second.first->qtype == rec.dst_qt) {
                    repacked_entries.push_back(RepackEntry{
                        it->second.first, rec.name, rec.device, rec.orig_qt, rec.dst_qt,
                        rec.orig_bytes, rec.new_bytes, it->second.second + iq_repack_qtype_prio(rec.orig_qt)});
                }
            }
            std::stable_sort(repacked_entries.begin(), repacked_entries.end(),
                             [](const RepackEntry& a, const RepackEntry& b) { return a.priority > b.priority; });
        }
        repack_iq_weights_on_gpu();

        // #12605: Configure Host-RAM multi-conversation slot cache (--slot-cache-mib).
        if (opts.slot_cache_mib > 0 && !paged_batch_active) {
            slot_cache.set_budget_mib(opts.slot_cache_mib);
        }

        // 11. Populate EngineRuntimeInfo diagnostic summary.
        rt_info.arch_class = glimmer_arch_name(plan.arch);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
        rt_info.draft_ring_cap = draft_kv_ring_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.df_cfg.enabled && model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = use_fp8_prefill;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.kv_tier2_ssd_bytes = tiered_kv.budget(KvTier::Tier2Ssd);
        rt_info.kv_spill_dir = tiered_kv.spill_dir();
        rt_info.host_ffn_bytes = host_ffn_bytes;
        rt_info.slot_cache_mib = slot_cache.enabled() ? opts.slot_cache_mib : 0;
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        // --conversation-spill-persist: adopt a previous shutdown save (verified first).
        open_conversation_spill();
        std::fprintf(stderr,
                     "[glimmer] ready: arch=%s kv_global=%s(ssd_tier2_mib=%.1f,spill=%d) kv_swa=%s ctx=%d parallel=%d chunk=%d swa_ring=%d "
                     "draft=%d(host_sel=%d,ring=%d) suffix=%d fp8_pf=%d nvfp4_pf=%d tile_mib=%zu bp_head=%d gpu_emb=%d cpu_ffn=%d/%d paged_pages=%lld\n",
                     rt_info.arch_class.c_str(), rt_info.global_kv_name.c_str(),
                     static_cast<double>(rt_info.kv_tier2_ssd_bytes) / (1024.0 * 1024.0),
                     tiered_kv.ssd_spill_active() ? 1 : 0,
                     rt_info.swa_kv_name.c_str(),
                     rt_info.max_context, rt_info.batch_slots, kMaxChunk, rt_info.swa_ring_cap,
                     rt_info.dflash_loaded ? 1 : 0, rt_info.host_selector_active ? 1 : 0,
                     rt_info.draft_ring_cap, rt_info.suffix_enabled ? 1 : 0,
                     rt_info.fp8_prefill_active ? 1 : 0, use_nvfp4_prefill ? 1 : 0,
                     ws[0].tile_deq_pool_bytes / (1024u * 1024u), use_bitplane_head ? 1 : 0,
                     can_gpu_embed() ? 1 : 0, rt_info.cpu_ffn_layers_split,
                     rt_info.total_cpu_ffn_groups, static_cast<long long>(total_phys_pages));
        std::fprintf(stderr,
                     "[glimmer] hip_features: wmma_split=%d wmma_q4k_reg=%d wmma_q16_pf=%d wmma_128=%d "
                     "wmma_ffn_q81=%d wmma_multi3=%d rdna2_i8=%d rdna2_pa=%d gpu_sample=%d direct_repack=%d "
                     "draft_k=%d slot_cache_mib=%d vision_elastic=%d uma=%d\n",
                     (ws[0].has_wmma && attn_wmma_split_mode > 0) ? attn_wmma_split_mode : 0,
                     (ws[0].has_wmma && !hip_wmma::device_is_rdna4(0)) ? 1 : 0,
                     (ws[0].has_wmma && hip_wmma::device_is_rdna4(0)) ? 1 : 0,
                     ws[0].has_wmma ? 1 : 0,
                     (allow_tc16(ws[0]) && use_wmma_ffn_q81) ? 1 : 0,
                     (allow_tc16(ws[0]) && use_wmma_multi3) ? 1 : 0,
                     ws[0].rdna2_prefill ? 1 : 0,
                     (ws[0].pa_scratch != nullptr) ? 1 : 0,
                     use_gpu_sample ? 1 : 0,
                     direct_repack_count,
                     draft_offer_k,
                     rt_info.slot_cache_mib,
                     (vision && opts.vision_mode != VisionDeviceMode::Cpu) ? 1 : 0,
                     ws[0].is_uma ? 1 : 0);
    }

    void destroy_captured_graphs() {
        cudaSetDevice(0);
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
        }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
        }
        cudaSetDevice(0);
    }

    static int iq_repack_qtype_prio(int qt) noexcept {
        switch (qt) {
            case 29: return 70; // IQ1_M (slowest -> 2.3x gain)
            case 16: return 60; // IQ2_XXS
            case 19: return 55; // IQ1_S
            case 17: return 45; // IQ2_XS
            case 18: return 40; // IQ3_XXS
            case 22: return 30; // IQ2_S
            case 21: return 20; // IQ3_S
            default: return 0;
        }
    }

    void repack_iq_weights_on_gpu() {
        const char* env_off = std::getenv("GLIMMER_IQ_REPACK");
        if (env_off && env_off[0] == '0') return;

        struct Cand {
            GpuMatrix* mat = nullptr;
            std::string name;
            int device = 0;
            int dst_qt = 0;
            size_t new_bytes = 0;
            size_t delta_bytes = 0;
            int priority = 0;
        };
        std::vector<Cand> cands;
        auto consider = [&](GpuMatrix& m, const std::string& name, int cat_prio) {
            if (!m.d_ptr || !m.owns_mem || m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 255) != 0) return;
            const int dst_qt = glimmer_repack_target_qtype(m.qtype);
            if (dst_qt == 0) return;
            const size_t rb = glimmer_repack_row_bytes(dst_qt, m.n_in);
            if (rb == 0) return;
            const size_t nb = rb * static_cast<size_t>(m.n_out);
            const size_t delta = (nb > m.bytes) ? (nb - m.bytes) : 0u;
            cands.push_back(Cand{&m, name, m.device, dst_qt, nb, delta, cat_prio + iq_repack_qtype_prio(m.qtype)});
        };

        for (int l = 0; l < model.cfg.n_layers; ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!lw.host_ffn.active()) {
                consider(lw.wffn_gate, p + "ffn_gate.weight", 1000);
                consider(lw.wffn_up,   p + "ffn_up.weight",   1000);
                consider(lw.wffn_down, p + "ffn_down.weight", 1000);
            }
            consider(lw.wq,    p + "attn_q.weight",      200);
            consider(lw.wgate, p + "attn_gate.weight",   200);
            consider(lw.wo,    p + "attn_output.weight", 200);
        }
        consider(model.output_weight, "output.weight", 100);

        if (cands.empty()) return;

        // Sort highest priority first (FFN before attention, slowest IQ* first).
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.priority > b.priority;
        });

        const double t0 = now_sec();
        int total_repacked = 0;
        size_t total_delta_bytes = 0;
        size_t free_after_min = 0;

        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            size_t reserve = ws[d].is_uma
                ? std::max<size_t>(4ull << 30, total_b / 8u)
                : std::max<size_t>(768ull << 20, total_b / 16u);
#ifdef _WIN32
            if (!ws[d].is_uma) {
                // Keep generous dedicated WDDM headroom (especially under paged batching) so IQ repack never spills.
                const size_t wddm_res = paged_batch_active
                    ? std::max<size_t>(3072ull << 20, total_b / 8u)
                    : std::max<size_t>(2048ull << 20, total_b / 10u);
                reserve = std::max(reserve, wddm_res);
            }
#endif
            size_t budget = (free_b > reserve) ? (free_b - reserve) : 0u;
            {
                uint64_t wddm_b = 0, wddm_u = 0;
                if (!ws[d].is_uma && hip_compat::query_wddm_local_vram(total_b, wddm_b, wddm_u)) {
                    const uint64_t wddm_avail = (wddm_b > wddm_u + reserve) ? (wddm_b - wddm_u - reserve) : 0ull;
                    if (wddm_avail < budget) budget = static_cast<size_t>(wddm_avail);
                }
            }

            for (auto& c : cands) {
                if (c.device != d) continue;
                // Need transient headroom for new_bytes before freeing old buffer, and net delta within budget.
                if (c.delta_bytes > budget) continue;
                size_t cur_free = 0, cur_tot = 0;
                if (cudaMemGetInfo(&cur_free, &cur_tot) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                const size_t transient_floor = ws[d].is_uma ? (2ull << 30) : (256ull << 20);
                if (cur_free < c.new_bytes + transient_floor) continue;

                void* dst_ptr = nullptr;
                const cudaError_t merr = cudaMalloc(&dst_ptr, c.new_bytes);
                if (merr != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                if (!glimmer_repack_iq_gpu(c.mat->qtype, c.mat->d_ptr, c.dst_qt, dst_ptr,
                                           c.mat->n_in, c.mat->n_out, ws[d].stream)) {
                    (void)cudaGetLastError();
                    cudaFree(dst_ptr);
                    continue;
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));

                void* old_ptr = c.mat->d_ptr;
                const int old_qt = c.mat->qtype;
                const size_t old_bytes = c.mat->bytes;
                model.replace_gpu_alloc(d, old_ptr, dst_ptr, old_bytes, c.new_bytes);
                c.mat->d_ptr = dst_ptr;
                c.mat->qtype = c.dst_qt;
                c.mat->bytes = c.new_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = dst_ptr;
                    model.output_weight_draft.qtype = c.dst_qt;
                    model.output_weight_draft.bytes = c.new_bytes;
                }

                budget = (budget >= c.delta_bytes) ? (budget - c.delta_bytes) : 0u;
                total_delta_bytes += c.delta_bytes;
                ++total_repacked;
                repacked_entries.push_back(RepackEntry{
                    c.mat, c.name, d, old_qt, c.dst_qt, old_bytes, c.new_bytes, c.priority});
            }
            size_t f_end = 0, t_end = 0;
            if (cudaMemGetInfo(&f_end, &t_end) == cudaSuccess) {
                free_after_min = (d == 0) ? f_end : std::min(free_after_min, f_end);
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        const double dt = now_sec() - t0;
        std::fprintf(stderr,
                     "[glimmer] iq_repack: repacked=%d/%zu mats (+%.2fGiB, %.3fs, free=%.2fGiB)\n",
                     total_repacked, cands.size(),
                     static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0 * 1024.0),
                     dt,
                     static_cast<double>(free_after_min) / (1024.0 * 1024.0 * 1024.0));
    }

    size_t evict_repacked_for_vram(int dev, size_t need_bytes) {
        if (repacked_entries.empty() || target_gguf_path.empty()) return 0u;
        size_t freed = 0u;
        int evicted = 0;
        try {
            auto gm = GgufReader::open(target_gguf_path);
            GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dev].stream));
            std::vector<uint8_t> raw;
            // Evict lowest-priority entries first (from back of priority-sorted vector).
            for (auto it = repacked_entries.end(); it != repacked_entries.begin() && freed < need_bytes; ) {
                --it;
                if (it->device != dev) continue;
                size_t shard_idx = 0;
                const GgufTensorInfo* ti = gm.find_tensor(it->tensor_name, &shard_idx);
                if (!ti) continue;
                raw.resize(it->orig_bytes);
                gm.read_tensor_slice(shard_idx, *ti, 0, raw.data(), it->orig_bytes);

                void* compact_ptr = nullptr;
                if (cudaMalloc(&compact_ptr, it->orig_bytes) != cudaSuccess || !compact_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(compact_ptr, raw.data(), it->orig_bytes, cudaMemcpyHostToDevice));
                void* old_ptr = it->mat->d_ptr;
                model.replace_gpu_alloc(dev, old_ptr, compact_ptr, it->repacked_bytes, it->orig_bytes);
                it->mat->d_ptr = compact_ptr;
                it->mat->qtype = it->orig_qtype;
                it->mat->bytes = it->orig_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = compact_ptr;
                    model.output_weight_draft.qtype = it->orig_qtype;
                    model.output_weight_draft.bytes = it->orig_bytes;
                }
                if (it->repacked_bytes > it->orig_bytes) freed += (it->repacked_bytes - it->orig_bytes);
                ++evicted;
                it = repacked_entries.erase(it);
            }
        } catch (...) {
            // Best-effort eviction; do not mask caller errors.
        }
        if (evicted > 0) {
            destroy_captured_graphs();
            rt_info.vram_bytes[dev] = model.vram_bytes[dev] + ws[dev].alloc_bytes;
            std::fprintf(stderr, "[glimmer] iq_repack: evicted %d mats on dev %d (freed %.1fMiB for KV)\n",
                         evicted, dev, static_cast<double>(freed) / (1024.0 * 1024.0));
        }
        return freed;
    }

    ~Impl() {
        const auto& ds = hip_wmma::dispatch_stats();
        std::fprintf(stderr,
                     "[glimmer] hip_dispatch: wmma_split_kv=%llu wmma_q16_pf=%llu wmma_128=%llu "
                     "wmma_q4k_reg=%llu wmma_ffn_q81=%llu wmma_multi3=%llu wmma_nvfp4=%llu wmma_iq_lds=%llu "
                     "rdna2_i8=%llu rdna2_pa=%llu gpu_sample=%llu sampled_dflash=%llu "
                     "direct_repack=%llu slot_restores=%llu vision_elastic=%llu\n",
                     static_cast<unsigned long long>(ds.wmma_split_kv.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_q16_prefill.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_dense_128x128.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_q4k_reg.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_ffn_q81.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_qkvg_multi3.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_nvfp4_q64.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.wmma_iq_lds_lut.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.rdna2_i8_prefill.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.rdna2_pa_dot2.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.gpu_sample.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.sampled_dflash.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.direct_iq_repack.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.slot_cache_restores.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ds.vision_elastic_gpu.load(std::memory_order_relaxed)));
        if (vision) {
            vision_cuda::clear_cache();
        }
        if (spill_lock_fd_ >= 0) { spill::unlock_folder(spill_lock_fd_); spill_lock_fd_ = -1; }
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
            if (ws[d].copy_out_stream) cudaStreamSynchronize(ws[d].copy_out_stream);
            if (ws[d].copy_in_stream) cudaStreamSynchronize(ws[d].copy_in_stream);
        }
        destroy_captured_graphs();
        h_df_anchor.reset();
        h_df_sample_param.reset();
        if (d_pen_rows || d_pen_ids || d_pen_cnts || d_sample_params) {
            cudaSetDevice(model.num_gpus - 1);
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids)  { cudaFree(d_pen_ids);  d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            if (d_sample_params) { cudaFree(d_sample_params); d_sample_params = nullptr; }
            pen_cap = 0;
            sample_param_cap = 0;
        }
        h_sample_params.reset();
        host_ffn_pool.reset();
        ev_op0.reset();
        ev_op1.reset();
        ev_tap[0].reset();
        ev_tap[1].reset();
        ev_tap_done.reset();
        ev_draft_out.reset();
        ev_stage_h2d[0].reset();
        ev_stage_h2d[1].reset();
        stage_h2d_dev = -1;
        stage_h2d_pending = false;
        if (emb_table_registered && !model.tok_embd.data.empty()) {
            cudaHostUnregister(const_cast<uint8_t*>(model.tok_embd.data.data()));
            emb_table_registered = false;
            d_emb_table = nullptr;
        }
        h_tok_ids.reset();
        h_emb.reset();
        h_out_ids.reset();
        h_out_acc.reset();
        h_stage_res.reset();
        h_slot_ids.reset();
        h_slot_pos.reset();
        h_batch_tokens.reset();
        h_df_cands.reset();
        h_df_cand_cnt.reset();
        h_df_gate.reset();
        h_df_ids_sel.reset();
        h_df_cand_q_sel.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    // ---- Unified Cleanroom Matrix Projection (Float / Q8_1 GEMV / Wide TC16 / 32 MiB Tiled TC Prefill) ----

    void maybe_apply_nvfp4_scale(DeviceWorkspace& w, const GpuMatrix& mat, float* y_f32, int T) {
        if (mat.qtype == 40 && mat.nvfp4_scale != 1.0f) {
            const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(mat.n_out);
            const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            k_scale_f32<<<blocks, 256, 0, w.stream>>>(y_f32, total, mat.nvfp4_scale);
        }
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 8 && T == prof_op_t_filter;
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1, is_batched_decode);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.qtype >= 0 && mat.qtype < 64 && prof_op_cat != 7) {
                qtype_stats[mat.qtype].ms += ms;
                qtype_stats[mat.qtype].calls += 1;
                qtype_stats[mat.qtype].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        const int qt = mat.qtype;

        // 1. Float matrices: F32 (0), F16 (1), BF16 (30) — with safe pre-SM80 tiled widening for BF16!
        if (is_float_qtype(qt)) {
            if (qt == 0) {
                if (!hip_wmma::gemm_f32(x_f32, static_cast<const float*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream)) {
                    throw CudaError("hip_wmma::gemm_f32 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            if (qt == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                if (!hip_wmma::gemm_f16(w.x_f16, static_cast<const __half*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                    throw CudaError("hip_wmma::gemm_f16 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            // qt == 30 (BF16)
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                    x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            if (!hip_wmma::gemm_bf16(reinterpret_cast<const __nv_bfloat16*>(w.x_f16),
                                     static_cast<const __nv_bfloat16*>(mat.d_ptr), y_f32,
                                     T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                throw CudaError("hip_wmma::gemm_bf16 failed N=" + std::to_string(N) +
                                " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        // 2b. Quantized decode T = 1..3 (all 22 quantized formats via direct Q8_1 DP4A GEMV).
        if (T <= 3) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, w.rdna2_prefill)) {
                throw std::runtime_error("glimmer_gemv_q8_1 failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 3. Quantized verify (T = 4..16), Wide-32/64 suffix, and batched decode (T = 4..64):
        //    Native AMD Wave32 INT8 WMMA (gfx12 RDNA4 & gfx11 RDNA3/3.5; Wave32 DP4A fallback on RDNA2).
        if (T <= 16 || use_wide_dp4a(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (allow_tc16(w) &&
                hip_wmma::dispatch_int8(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream,
                                        w.kv_part_o, w.kv_part_o_floats,
                                        (qt == 40) ? mat.nvfp4_scale : 1.0f)) {
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, w.rdna2_prefill)) {
                throw std::runtime_error("glimmer_gemv_q8_1 fallback failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        if (tiled_i8(w, mat, T, is_batched_decode)) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            rdna2::prompt::launch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 4. Prefill T > 16: 32 MiB (2 x 16 MiB) Double-Buffered Tiled Unpack + GEMM!
        const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;

        // 4a. RDNA3 / RDNA3.5 / RDNA4 BF16 Wave32 WMMA tiled prefill (zero rocBLAS!).
        if (w.has_wmma) {
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 128) max_tile_rows &= ~127;
            else if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("BF16 tile unpack pool too small for K=" + std::to_string(K));
            }
            const float alpha = nvfp4_s;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__nv_bfloat16*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                if (!glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                    throw std::runtime_error("glimmer_dequant_tile_bf16 failed for qtype=" + std::to_string(qt));
                }
                if (!hip_wmma::gemm_bf16(x_bf16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, true)) {
                    throw CudaError("hip_wmma::gemm_bf16 tiled prefill failed qtype=" + std::to_string(qt));
                }
            }
            return;
        }

        // 4b. RDNA2 (gfx103x) FP16 tiled prefill (zero rocBLAS!).
        if (w.x_f16_fmt != ActBufFormat::Fp16) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.x_f16_fmt = ActBufFormat::Fp16;
            w.q8_1_valid = false;
        }
        int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__half)) /
                                             static_cast<size_t>(K));
        if (max_tile_rows >= 64) max_tile_rows &= ~63;
        else if (max_tile_rows >= 16) max_tile_rows &= ~15;
        if (max_tile_rows < 1) {
            throw std::runtime_error("FP16 tile unpack pool too small for K=" + std::to_string(K));
        }
        const float alpha = nvfp4_s;
        for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
            const int tile_n = std::min(max_tile_rows, N - row0);
            auto* panel = reinterpret_cast<__half*>(
                w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
            if (!glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                throw std::runtime_error("glimmer_dequant_tile_fp16 failed for qtype=" + std::to_string(qt));
            }
            if (!hip_wmma::gemm_f16(w.x_f16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, false)) {
                throw CudaError("hip_wmma::gemm_f16 tiled prefill failed qtype=" + std::to_string(qt));
            }
        }
    }

    // ---- Shared FFN Layer Helper (Hybrid CPU+GPU Overlap, Fused T=1..3 SwiGLU, TC16, and Prefill) ----

    void run_gpu_ffn_slice(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                           int T, int ff_dim, bool is_batched_decode) {
        const int H = model.cfg.n_embd;
        const bool can_fused_swiglu_gemv =
            (T >= 1 && T <= 3 &&
             !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
             !lw.wffn_down.nvfp4_prepacked &&
             !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
             lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f);

        prof_op_cat = 3;
        if (can_fused_swiglu_gemv) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (direct_q8_dn) {
                if (!glimmer_gemv_ffn_swiglu_to_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_to_q8_1 failed on layer " + std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_ffn_swiglu_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_q8_1 failed on layer " + std::to_string(l));
                }
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms;
                op_stats[3].calls += 2;
                op_stats[3].bytes += btot;
                if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                    lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                    qtype_stats[lw.wffn_gate.qtype].ms += ms;
                    qtype_stats[lw.wffn_gate.qtype].calls += 2;
                    qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                }
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                       w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream, w.rdna2_prefill)) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_q8 = w.q8_1_valid;
        static const bool fuse_q8_epi_ffn =
            (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
             std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
        const bool can_fuse_dn = fuse_q8_epi_ffn &&
                                 ((ff_dim & 31) == 0) &&
                                 (will_use_q8_1_proj(w, lw.wffn_down, T, is_batched_decode) ||
                                  tiled_i8(w, lw.wffn_down, T, is_batched_decode));
        // Wave 2/4 Fused WMMA FFN Gate+Up+SwiGLU -> Direct Q8_1 (T=4..16, same-quant & mixed GSQ-RCO/UD pairs!):
        // reads X_q8_1 once, skips F32 roundtrip & 3 separate launches!
        if (allow_tc16(w) && use_wmma_ffn_q81 && !prof_ops_active &&
            T >= 4 && T <= kMaxDraft && can_fuse_dn && w.ffn_q8_1 != nullptr &&
            lw.wffn_gate.qtype != 40 && lw.wffn_up.qtype != 40 &&
            !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
            !lw.wffn_down.nvfp4_prepacked &&
            hip_wmma::supports_int8_qtype(lw.wffn_gate.qtype) &&
            hip_wmma::supports_int8_qtype(lw.wffn_up.qtype) &&
            hip_wmma::supports_int8_qtype(lw.wffn_down.qtype)) {
            if (!reuse_ffn_q8) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (hip_wmma::dispatch_ffn_swiglu_q8_1_mixed(
                    lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                    lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_q8_1, H, ff_dim, T, w.stream,
                    lw.wffn_gate.nvfp4_scale, lw.wffn_up.nvfp4_scale)) {
                prof_op_cat = 4;
                if (!hip_wmma::dispatch_int8(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, H, T, w.stream, w.kv_part_o, w.kv_part_o_floats,
                        (lw.wffn_down.qtype == 40) ? lw.wffn_down.nvfp4_scale : 1.0f)) {
                    throw std::runtime_error("hip_wmma::dispatch_int8 down failed on layer " + std::to_string(l));
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        bool reuse_dn = false;
        project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, is_batched_decode);
        project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, is_batched_decode);
        if (can_fuse_dn) {
            kernels::launch_swiglu_quant_q8_1(
                w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * ff_dim, false, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            reuse_dn = true;
        } else {
            kernels::k_swiglu_inplace<<<(((T * ff_dim + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                w.ffn_g, w.ffn_u, T * ff_dim);
        }
        prof_op_cat = 4;
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, reuse_dn, is_batched_decode);
        prof_op_cat = -1;
    }

    void run_ffn_and_post_norm(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool is_batched_decode,
                               bool emit_next_q8 = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, l, lw, T, cfg.n_ff, is_batched_decode);
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            return;
        }

        // Hybrid CPU+GPU overlapped FFN execution (2 private non-aliased slots!).
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;
        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        // 1. Kick off async D2H of normalized X on copy_out_stream.
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_x_ready.get(), w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_out_stream, w.ev_x_ready.get(), 0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.h_ffn_x[slot].get(), w.x_norm, x_bytes, cudaMemcpyDeviceToHost, w.copy_out_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_d2h_done.get(), w.copy_out_stream));

        // 2. Submit GPU FFN slice concurrently on w.stream while D2H + CPU FFN execute!
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }

        // 3. Wait for D2H X (and ensure previous H2D from h_ffn_y[slot] finished), then compute CPU FFN slice.
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_d2h_done.get()));
        if (w.slot_h2d_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_h2d_slot_done[slot].get()));
            w.slot_h2d_pending[slot] = false;
        }

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride, hf.gate_nvfp4_scale};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride,   hf.up_nvfp4_scale};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride, hf.down_nvfp4_scale};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        p.a_act = nullptr; // Phase 2 quantizes act_mid safely per worker after barrier
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) {
            cpu_ffn_slice_worker(p, wid, nw);
        });

        // 4. Async H2D of Y_cpu into private d_y_cpu[slot] on copy_in_stream (after previous GPU read finished).
        if (w.slot_y_consumed_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_cpu_y_consumed[slot].get(), 0));
            w.slot_y_consumed_pending[slot] = false;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_done.get(), w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_slot_done[slot].get(), w.copy_in_stream));
        w.slot_h2d_pending[slot] = true;

        // 5. Sum Y_gpu + Y_cpu BEFORE post_ffw_norm (post_norm_eps = 1e-8f).
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_h2d_done.get(), 0));
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        if (emit_next_q8) {
            kernels::launch_residual_rmsnorm_q8_1(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_residual_rmsnorm(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_cpu_y_consumed[slot].get(), w.stream));
        w.slot_y_consumed_pending[slot] = true;
    }

    // ---- Solo Attention Helper (All 6 KV Formats + Stacked wkv + Split-KV + TC Flash Prefill) ----

    void write_solo_kv_only(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int kv_cap, KvMode lkv, kernels::KvCacheFmt lfmt,
                            bool kv_stacked) {
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, nullptr, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream);
            return;
        }
        const dim3 g(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>(T));
        const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
        switch (lkv) {
            case KvMode::Q8_0:
                kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q5_0:
                kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_0:
                kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_1:
                kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::NvFp4:
                kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Fp16:
            default:
                kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
        }
    }

    void run_solo_attention(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int sw_win, int kv_cap,
                            KvMode lkv, kernels::KvCacheFmt lfmt, bool kv_stacked, float attn_scale) {
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);

        // 1. QK-norm + RoPE + KV write.
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, w.q, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream);
        } else {
            const dim3 g(static_cast<unsigned>(cfg.n_head + cfg.n_kv), static_cast<unsigned>(T));
            const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
            switch (lkv) {
                case KvMode::Q8_0:
                    kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q5_0:
                    kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_0:
                    kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_1:
                    kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::NvFp4:
                    kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Fp16:
                default:
                    kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
            }
        }

        // 2. Attention compute (419-TFLOPS FA2 TC prefill / 16:1 GQA TC Split-K / fallbacks).
        const bool gqa16_std = (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128);
        const bool do_split = use_kv_split && w.kv_part_o != nullptr && T >= 1 && T <= kMaxDraft && gqa16_std;
        const int splits = (T == 1)
                               ? ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t1, 8) : kv_splits_t1)
                               : ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t16, 8) : kv_splits_t16);
        const dim3 g1(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(splits));

        // 2a. RDNA3 / RDNA3.5 / RDNA4 Wave32 FP16 WMMA FlashAttention-2 (Prefill T > 16, 13.6 KiB LDS).
        if (T > 16 && gqa16_std && w.has_wmma &&
            hip_fa::launch_flash_prefill_wmma(
                static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, kv_cap, attn_scale, w.stream)) {
            return;
        }

        // 2b. #11277: RDNA3 / RDNA3.5 / RDNA4 Wave32 FP16 WMMA Split-KV Decode/Verify for GQA16!
        if (do_split && w.has_wmma && attn_wmma_split_mode > 0 &&
            (attn_wmma_split_mode >= 2 || T > 1) &&
            hip_fa::launch_flash_split_wmma(
                static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr,
                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, kv_cap, attn_scale, splits, w.stream)) {
            kernels::launch_gqa_split_reduce(
                w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
            return;
        }

        if (w.pa_scratch != nullptr && gqa16_std && (lkv == KvMode::Fp16 || lkv == KvMode::Q8_0)) {
            const int fmt = static_cast<int>(lfmt);
            const bool pa_ok =
                do_split ? hip_pa::launch_split(fmt, w.q, ck_ptr, cv_ptr, w.attn_out, w.d_pos, T, cfg.n_kv, sw_win, kv_cap, attn_scale, w.pa_scratch,
                                                w.kv_part_o, w.kv_part_m, w.kv_part_l, hip_pa::splits(T, sw_win), 0, cfg.n_kv, w.stream)
                         : (T > 16 && T <= kMaxChunk &&
                            hip_pa::launch(fmt, w.q, ck_ptr, cv_ptr, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap,
                                           attn_scale, w.pa_scratch, w.stream));
            if (pa_ok) {
                hip_wmma::dispatch_stats().rdna2_pa_dot2.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        // Wave32 can keep the four query fragments per lane in registers. Preserve
        // the existing K/V staging, causal and sliding-window masks and FP32 softmax.
        if (w.rdna2_prefill && T > 64 && gqa16_std) {
            const dim3 grid((T + 3) / 4, 2 * cfg.n_kv);
            if (lkv == KvMode::Fp16) {
                kernels::k_gqa_flash_prefill<true><<<grid, 256, 0, w.stream>>>(
                    w.q, w.cache_k[l], w.cache_v[l], w.attn_out, w.d_pos, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                return;
            }
            if (lkv == KvMode::NvFp4) {
                kernels::k_gqa_flash_prefill_qad<true, true><<<grid, 256, 0, w.stream>>>(
                    w.q, reinterpret_cast<const uint8_t*>(w.cache_k8[l]),
                    reinterpret_cast<const uint8_t*>(w.cache_v8[l]), w.attn_out, w.d_pos, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                return;
            }
        }

        switch (lkv) {
            case KvMode::Q8_0: {
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q5_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_1: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_q4_1(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q4_1_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::NvFp4: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_nvfp4(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Fp16:
            default: {
                if (T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill<><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
        }
    }

    // ---- Emit Logits (Fused Softcap+Argmax vs Raw Softcapped) ----

    void emit_target_logits(DeviceWorkspace& w, int T, LogitMode logit_mode, bool is_batched_decode = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        const int logit_rows = all_rows ? T : 1;
        const float* logit_x = w.x_norm + (all_rows ? 0 : static_cast<size_t>(T - 1) * static_cast<size_t>(H));

        const bool reuse_lm_q8 = (all_rows || T == 1) && w.q8_1_valid;
        prof_op_cat = 5;
        project(w, model.output_weight, logit_x, w.logits, logit_rows, reuse_lm_q8, is_batched_decode);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            kernels::launch_logits_epilogue_argmax(
                w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap, w.stream);
        } else {
            const int total = logit_rows * cfg.vocab_size;
            kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                w.logits, total, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    bool next_lm_wants_q8_1(const DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? T : 1;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return false;
        }
        return will_use_q8_1_proj(w, model.output_weight, logit_rows, is_batched_decode);
    }

    // ---- Solo Forward Pass ----

    void forward_target_body(int T, LogitMode logit_mode, bool capture_taps) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(ws[0], model.layers[0].wq, T, false)) {
            kernels::launch_rmsnorm_q8_1(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(ws[0].q8_1), T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_rmsnorm(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                if (stage_h2d_pending) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                    stage_h2d_pending = false;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes,
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                stage_h2d_dev = 1;
                stage_h2d_pending = true;
                if (will_use_q8_1_proj(ws[1], lw.wq, T, false)) {
                    kernels::launch_rmsnorm_q8_1(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(ws[1].q8_1), T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            // Skip unread final-layer attention output & FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                break;
            }

            // Q, K+V (stacked Q8_0 or split), Gate projections.
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            bool qkvg_multi_done = false;
            if (allow_tc16(w) && use_wmma_multi3 && T >= 4 && T <= kMaxDraft && !prof_ops_active &&
                lw.wq.qtype == lw.wgate.qtype &&
                lw.wq.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f &&
                !is_float_qtype(lw.wq.qtype) &&
                lw.wq.qtype != 8 && lw.wq.qtype != 40 && lw.wq.qtype != 42) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked && lw.wkv.qtype == lw.wq.qtype && lw.wkv.nvfp4_scale == 1.0f) {
                    qkvg_multi_done = hip_wmma::dispatch_qkvg_multi3(
                        lw.wq.qtype,
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                } else {
                    qkvg_multi_done = hip_wmma::dispatch_qkvg_multi3(
                        lw.wq.qtype,
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                    if (qkvg_multi_done) {
                        if (kv_stacked) {
                            project(w, lw.wkv, w.x_norm, w.k, T, true);
                        } else {
                            project(w, lw.wk, w.x_norm, w.k, T, true);
                            project(w, lw.wv, w.x_norm, w.v, T, true);
                        }
                    }
                }
            }
            if (qkvg_multi_done) {
                // Already emitted Q, Gate, and K/V via fused Wave32 WMMA multi-matrix launch.
            } else if (kv_stacked && T >= 1 && T <= 3 && !prof_ops_active &&
                       !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                       !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                       lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, T, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wkv, w.x_norm, w.k, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            } else {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);

            static const bool fuse_q8_epi =
                (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
                 std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
                        const bool can_fuse_wo = fuse_q8_epi && ((q_dim & 31) == 0) &&
                                     will_use_q8_1_proj(w, lw.wo, T, false);
            bool reuse_wo = false;
            if (can_fuse_wo) {
                kernels::launch_attn_gate_quant_q8_1(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);

            // Post-attention norm (post_norm_eps = 1e-8f) + FFN pre-norm (rms_eps = 1e-5f) + fused Q8_1!
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, T, false);
            if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN (hybrid CPU+GPU overlap or fused SwiGLU GEMV or TC16/prefill) + post-FFN norm (1e-8f) + fused Q8_1!
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, T, logit_mode, false)
                           : (!cross && will_use_q8_1_proj(w, model.layers[l + 1].wq, T, false));
            run_ffn_and_post_norm(w, l, lw, T, next_w, /*is_batched_decode=*/false, emit_next_q8);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDeviceToDevice, w.stream));
                } else if (tap_pinned) {
                    // Opt-in pinned-host bounce (#90) avoiding slow/stalling cudaMemcpyDefault on NODE topologies.
                    const size_t t_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_stage_res.get(), w.res, t_bytes, cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                    stage_h2d_dev = model.draft_device;
                    stage_h2d_pending = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
#ifdef _WIN32
            // #11929 / #12821: Periodic mid-pass WDDM yield during prefill chunks so Windows never
            // hits the 2-second GPU TDR watchdog (every 4 layers on RDNA2 >=128t, every 13 layers on RDNA3/4 >=256t).
            const int wddm_min_t = (w.arch_class == GlimmerArchClass::Rdna2) ? 128 : 256;
            const int wddm_stride = (w.arch_class == GlimmerArchClass::Rdna2) ? 4 : 13;
            if (T >= wddm_min_t && !paged_batch_active && l > 0 && (l % wddm_stride) == 0) {
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            }
#endif
        }

        // #11989: Reap ROCclr command nodes on async hybrid-FFN copy streams so Linux host [heap] RSS never leaks.
        if (has_cpu_ffn) {
            for (int dd = 0; dd < model.num_gpus; ++dd) {
                if (!ws[dd].has_hybrid_ffn) continue;
                GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
                if (ws[dd].copy_out_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dd].copy_out_stream));
                if (ws[dd].copy_in_stream)  GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dd].copy_in_stream));
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            emit_target_logits(ws[td], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
            }
            std::string err;
            if (!forward_paged_embeddings_slot(0, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged embedding ingest failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        note_target_kv_write(pos0, T);
        forward_target_body(T, logit_mode, capture_taps);
    }

    void forward_target(const int32_t* token_ids, int T, int pos0,
                        LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target while batch slots are active");
            }
            std::string err;
            if (!forward_paged_tokens_slot(0, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged solo forward failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed() && model.num_gpus == 1 && T <= kMaxSoloVerify;
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                               static_cast<size_t>(T) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                               static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }
        note_target_kv_write(pos0, T);

        auto run_target = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, ws[0].d_tok_ids, ws[0].res,
                    T, H, model.cfg.vocab_size, ws[0].stream, /*rms_norm=*/true, model.cfg.rms_eps);
            }
            forward_target_body(T, logit_mode, capture_taps);
        };

        // Per-width CUDA Graphs for W in {1, 2, 4, 8, 16, 32, 64} (single GPU, no CPU FFN split, not profiling).
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0) {
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool warm_lt = (T >= 16);
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                cudaGraph_t* raw_out = (capture_taps && T == kMaxDraft) ? &graph_verify16_raw : nullptr;
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, raw_out, warm_lt)) {
                    return;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, nullptr, warm_lt)) {
                    return;
                }
            }
        }
        run_target();
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || paged_batch_active || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * rb;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            const size_t add_est = (need_bytes * 2u > prev) ? (need_bytes * 2u - prev) : 0u;
            if (add_est > 0 && !repacked_entries.empty()) {
                size_t cur_free = 0, cur_tot = 0;
                if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&cur_free, &cur_tot) == cudaSuccess) {
                    const size_t floor_b = w.is_uma ? (2ull << 30) : (512ull << 20);
                    if (cur_free < add_est + floor_b) {
                        evict_repacked_for_vram(d, add_est + floor_b - cur_free);
                    }
                }
            }
            bool ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            if (!ok && !repacked_entries.empty()) {
                evict_repacked_for_vram(d, std::max<size_t>(add_est * 2u, 512ull << 20));
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            if (!ok) {
                throw std::runtime_error("HIP VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes += (now - prev);
            rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
        }
        kv_mapped_tokens = target_tokens;
    }

    // ---- Penalties & Verification Helpers ----

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) throw std::overflow_error("penalty entry count exceeds launch range");
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) throw std::overflow_error("penalty buffer capacity exceeds launch range");
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids)  cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids  = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t read_argmax_one() {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return h_out_ids.get()[0];
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.argmax_ids, model.cfg.vocab_size);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return h_out_ids.get()[0];
        }
        // #11067: Zero-D2H GPU sampler (eliminates 808 KB FP32 logit D2H + host sort).
        if (use_gpu_sample) {
            hip_wmma::dispatch_stats().gpu_sample.fetch_add(1, std::memory_order_relaxed);
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            const uint64_t step_seed = rng();
            kernels::k_verify_leviathan<<<1, 256, 0, w.stream>>>(
                w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                nullptr, nullptr, nullptr, w.argmax_ids, nullptr,
                model.cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                step_seed, ++gpu_sample_step);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return h_out_ids.get()[0];
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(),
            w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
            static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<static_cast<unsigned>(count), 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        return read_argmax_ids(count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (h_draft_ids) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    // ---- DFlash-2 Tap Ingest & Proposal (with Fused Conv+Norm+Q8_1, Epilogue TopK16, & Host Selector) ----

    void ingest_draft_taps_body(int T, int skip) {
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;

        const auto& fc = model.df_fc;
        const float* taps = w.taps + static_cast<size_t>(skip) * fc.n_in;
        if (fast_draft_taps && T > 64) {
            glimmer_quantize_q8_1(taps, w.q8_1, fc.n_in, T, w.stream);
            rdna2::prompt::launch(12, fc.d_ptr, w.q8_1, w.df_ctx, fc.n_in, fc.n_out, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
        } else {
            project(w, fc, taps, w.df_ctx, T, false);
        }
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, T, true);
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0, int skip = 0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        ingest_draft_taps_body(T, skip);
    }

    void target_verify16_body_gpu() {
        auto& w = ws[0];
        if (can_gpu_embed() && model.num_gpus == 1) {
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                kMaxDraft, model.cfg.n_embd, model.cfg.vocab_size, w.stream,
                /*rms_norm=*/true, model.cfg.rms_eps);
        }
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
    }

    void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));

        if (gpu_anchor_emb) {
            kernels::launch_gather_embed_one_f32(
                d_emb_table, model.tok_embd.qtype, w.df_anchor, w.df_x, H, cfg.vocab_size, w.stream);
        }
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
            w.df_x, w.df_mask_emb, M, H);
        // Layer 0 initial RMSNorm
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            // Pre-attention conv_proj + fused conv(side=0) + Q8_1 quantization
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, M) && !will_use_fp4_tc(w, dl.wk, M) &&
                                   !will_use_fp4_tc(w, dl.wv, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            bool df_qkv_fused = false;
            if (allow_tc16(w) && use_wmma_multi3 && qkv_quant &&
                dl.wq.qtype == dl.wk.qtype && dl.wq.qtype == dl.wv.qtype &&
                dl.wq.nvfp4_scale == 1.0f && dl.wk.nvfp4_scale == 1.0f && dl.wv.nvfp4_scale == 1.0f &&
                !is_float_qtype(dl.wq.qtype) &&
                dl.wq.qtype != 8 && dl.wq.qtype != 40 && dl.wq.qtype != 42) {
                df_qkv_fused = hip_wmma::dispatch_qkvg_multi3(
                    dl.wq.qtype,
                    dl.wq.d_ptr, w.q, dl.wq.n_out,
                    dl.wk.d_ptr, w.k, dl.wk.n_out,
                    dl.wv.d_ptr, w.v, dl.wv.n_out,
                    w.q8_1, H, M, w.stream);
            }
            if (!df_qkv_fused) {
                project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);
            }

            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(M)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

            if (use_kv_split && w.kv_part_o != nullptr &&
                dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                if (false) {} else {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                }
            } else {
                kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)), 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                    w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale, w.df_d_min_pos);
            }

            project(w, dl.wo, w.attn_out, w.branch, M, false);
            // Fused post-attn conv(side=1) + residual add + FFN RMSNorm!
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, w.stream, 0);

            // FFN pre-conv + fused conv(side=0) + Q8_1 quantization
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, M) && !will_use_fp4_tc(w, dl.wffn_up, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, M);
            bool df_ffn_fused = false;
            if (allow_tc16(w) && use_wmma_ffn_q81 && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.qtype != 40 && dl.wffn_up.qtype != 40 &&
                hip_wmma::supports_int8_qtype(dl.wffn_gate.qtype) &&
                hip_wmma::supports_int8_qtype(dl.wffn_up.qtype) &&
                hip_wmma::supports_int8_qtype(dl.wffn_down.qtype)) {
                if (hip_wmma::dispatch_ffn_swiglu_q8_1_mixed(
                        dl.wffn_gate.qtype, dl.wffn_gate.d_ptr,
                        dl.wffn_up.qtype, dl.wffn_up.d_ptr,
                        w.q8_1, w.ffn_q8_1, H, I, M, w.stream,
                        dl.wffn_gate.nvfp4_scale, dl.wffn_up.nvfp4_scale)) {
                    if (!hip_wmma::dispatch_int8(
                            dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                            I, H, M, w.stream, w.kv_part_o, w.kv_part_o_floats,
                            (dl.wffn_down.qtype == 40) ? dl.wffn_down.nvfp4_scale : 1.0f)) {
                        throw std::runtime_error("hip_wmma::dispatch_int8 draft down failed");
                    }
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    df_ffn_fused = true;
                }
            }
            if (!df_ffn_fused) {
                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

                if (dn_quant) {
                    kernels::launch_swiglu_quant_q8_1(
                        w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), M * I, false, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, M * I);
                }
                project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
            }

            // Fused post-FFN conv(side=1) + residual add + next layer attn_norm (or output_norm rows 1..15)!
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const bool lm_q8 = last_df && !is_float_qtype(model.output_weight_draft.qtype) &&
                               !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 1, dc.rms_eps, w.stream, norm_start);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        // Attention, taps and KV still use all 16 rows. Only the final
        // projections and the left-to-right selector can drop the unused tail.
        const int rows = short_host_rows ? short_host_rows : 15;
        const bool reuse_lm_q8 = !is_float_qtype(model.output_weight_draft.qtype) &&
                                 !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
        project(w, model.output_weight_draft, w.df_norm, w.logits, rows, reuse_lm_q8);
        kernels::launch_logits_epilogue_topk16(
            w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
            rows, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream, short_host_rows != 0);
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, rows, false);
        if (gpu_sel_in_graph) {
            kernels::launch_dflash_selector_chain15(
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.stream,
                w.df_sample_param);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos, bool need_q,
                                       const SampleOptions* sample = nullptr,
                                       std::mt19937_64* rng = nullptr) {
        const auto& dc = model.df_cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        if (gpu_anchor_emb) {
            h_df_anchor.get()[0] = anchor_id;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                               static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
            if (gpu_sel_in_graph) {
                h_df_anchor.get()[0] = anchor_id;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
        }

        if (gpu_sel_in_graph && w.df_sample_param && h_df_sample_param.get()) {
            const float draft_temperature =
                (need_q && sample != nullptr && rng != nullptr && sample->temperature > 0.0f)
                    ? (sample->temperature * 0.85f)
                    : 0.0f;
            h_df_sample_param.get()[0] = kernels::DFlashSampleParam{
                (draft_temperature > 0.0f) ? (1.0f / std::max(1e-5f, draft_temperature)) : 0.0f,
                sample ? sample->top_p : 1.0f,
                (draft_temperature > 0.0f && rng) ? (*rng)() : 0ull,
            };
            if (draft_temperature > 0.0f) {
                hip_wmma::dispatch_stats().sampled_dflash.fetch_add(1, std::memory_order_relaxed);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_sample_param, h_df_sample_param.get(),
                                               sizeof(kernels::DFlashSampleParam),
                                               cudaMemcpyHostToDevice, w.stream));
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, gpu_anchor_emb, gpu_sel_in_graph);
        };

        cudaGraph_t* raw_draft_out = (gpu_anchor_emb && gpu_sel_in_graph) ? &graph_draft_raw : nullptr;
        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }

        if (model.selector_on_host && host_selector.ready()) {
            const int rows = short_host_rows ? short_host_rows : M - 1;
            const size_t count = static_cast<size_t>(rows);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, count * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, count * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, count * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));

            // #11602: Sampled DFlash draft with sharpened temperature (0.85x) + top_p for Leviathan verification.
            const float draft_temperature =
                (need_q && sample != nullptr && rng != nullptr && sample->temperature > 0.0f)
                    ? (sample->temperature * 0.85f)
                    : 0.0f;
            if (draft_temperature > 0.0f) {
                hip_wmma::dispatch_stats().sampled_dflash.fetch_add(1, std::memory_order_relaxed);
            }
            host_selector.select_chain(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), (short_host_rows && !need_q) ? nullptr : h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get(), rows,
                draft_temperature, rng, sample ? sample->top_p : 1.0f);

            // Greedy compares host IDs. Exp-race uploads its own verified
            // prefix. Only rejection sampling consumes the proposal rows.
            if (short_host_rows && !need_q)
                return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + count + 1);

            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_ids, h_df_ids_sel.get(), (count + 1) * sizeof(int32_t),
                cudaMemcpyHostToDevice, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_cand_q, h_df_cand_q_sel.get(), count * 16u * sizeof(float),
                cudaMemcpyHostToDevice, tw.stream));
            if (model.num_gpus == 2 && model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    tw.df_cands, h_df_cands.get(), count * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + count + 1);
        }

        // GPU-resident selector already executed inside draft_propose_body / graph_draft!

        if (model.num_gpus == 2 && model.draft_device != model.num_gpus - 1) {
            auto& tw = ws[model.num_gpus - 1];
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, 15u * 16u * sizeof(float),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64) Helpers ----

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        auto& w = ws[0];
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, model.cfg.n_kv, model.cfg.head_dim);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (const auto& c : copies) {
            const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
            const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
            for (int g = 0; g < n_global_layers; ++g) {
                auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + dst_off, pk + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + dst_off, pv + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
            }
        }
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        auto& w = ws[0];
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
        const size_t n_elems = static_cast<size_t>(hi - lo + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, src, n_elems * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            // Reclaim deferred releases after GPU sync, then evict idle Radix cache pages.
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) kv_pool.evict_idle_cached(need, 0);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            if (!prep.ok && slot != 0 && !batch_slots_state.empty() &&
                !batch_slots_state[0].active && kv_pool.active_pages[0] > 0) {
                release_solo_paged_slot0();
                invalidate_cache();
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok) {
                err = prep.err;
                return false;
            }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const size_t copy_tokens = static_cast<size_t>(std::min(n_tokens, batch_swa_cap));
        const size_t copy_bytes = copy_tokens * swa_rb;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
            auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pk + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pk + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pv + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pv + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
        }
    }

    // Core single-GPU paged forward body used for BOTH paged prefill (T tokens of 1 slot) and batched decode (B slots).
    void forward_paged_body(int B, const int32_t* d_sids, const int32_t* d_spos,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode) {
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(w, model.layers[0].wq, B, is_batched_decode)) {
            kernels::launch_rmsnorm_q8_1(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_rmsnorm(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                    project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                break;
            }

            // Q, K+V, Gate projections.
            const bool reuse_in_q8 = w.q8_1_valid;
            const float* kv_buf = w.k;
            if (kv_stacked && B >= 1 && B <= 3 &&
                !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, B, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
            } else {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                       256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }

            // QK-norm + RoPE + paged/per-slot-ring KV write.
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

            // Paged/SWA batched GQA attention WITH fused attn_gate sigmoid multiplication!
            kernels::launch_gqa_paged_batched_decode(
                lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);

            // Output projection + post-attn residual norm (1e-8f) + FFN pre-norm (1e-5f) + fused Q8_1!
            project(w, lw.wo, w.attn_out, w.branch, B, false, is_batched_decode);
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
            if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN + post-FFN residual norm (1e-8f) + fused Q8_1!
            const float* next_w = last_layer ? model.output_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr;
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                           : will_use_q8_1_proj(w, model.layers[l + 1].wq, B, is_batched_decode);
            run_ffn_and_post_norm(w, l, lw, B, next_w, is_batched_decode, emit_next_q8);

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    w.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    w.res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                    cudaMemcpyDeviceToDevice, w.stream));
                ++tap_idx;
            }
#ifdef _WIN32
            // #11929 / #12821: Periodic mid-pass WDDM yield during prefill chunks.
            const int wddm_min_b = (w.arch_class == GlimmerArchClass::Rdna2) ? 128 : 256;
            const int wddm_stride = (w.arch_class == GlimmerArchClass::Rdna2) ? 4 : 13;
            if (B >= wddm_min_b && !is_batched_decode && l > 0 && (l % wddm_stride) == 0) {
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            }
#endif
        }

        // #11989: Reap ROCclr command nodes on async hybrid-FFN copy streams so Linux host [heap] RSS never leaks.
        if (has_cpu_ffn) {
            for (int dd = 0; dd < model.num_gpus; ++dd) {
                if (!ws[dd].has_hybrid_ffn) continue;
                GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
                if (ws[dd].copy_out_stream) GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dd].copy_out_stream));
                if (ws[dd].copy_in_stream)  GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dd].copy_in_stream));
            }
        }

        if (compute_logits) {
            emit_target_logits(w, B, logit_mode, is_batched_decode);
        }
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        wait_h_emb();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
        h_emb_busy = true;
        h_emb_busy_dev = 0;

        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        return true;
    }

    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        return true;
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        kv_pool.release_from(0, 0, batch_fence);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        kv_pool.complete_release(batch_fence);
        if (!batch_slots_state.empty()) {
            batch_slots_state[0].all_tokens.clear();
            batch_slots_state[0].pos = 0;
            batch_slots_state[0].swa_oldest = 0;
            batch_slots_state[0].active = false;
        }
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    // ---- Batching Public API Implementations ----

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) {
            if (s.active) ++n;
        }
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.pen_hist.clear();
        if (paged_batch_active) {
            if (slot == 0) invalidate_cache();
            // Defer physical page release until post-sync fence so in-flight GPU ops never race.
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
            st.swa_oldest = 0;
            st.pos = 0;
            st.generated = 0;
        } else {
            invalidate_cache();
            st.all_tokens.clear();
            st.pos = 0;
            st.generated = 0;
        }
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err,
                          const std::function<void(int done, int total)>& on_prefill_chunk = nullptr) {
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) {
            out_err = "slot out of range";
            return false;
        }
        if (prompt_ids.empty() || max_tokens < 1) {
            out_err = "empty prompt or invalid max_tokens";
            return false;
        }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) {
            out_err = "prompt exceeds max_context";
            return false;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) {
                out_err = "prompt token id out of vocab range";
                return false;
            }
        }
        if (opts.penalties_active()) {
            validate_penalties(opts);
        }

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);
        if (slot == 0) invalidate_cache();
        // Windows WDDM pressure guard: auto-evict IQ repack first if local usage approaches DXGI budget.
        if (!ws[0].is_uma && !repacked_entries.empty()) {
            uint64_t wddm_b = 0, wddm_u = 0;
            if (hip_compat::query_wddm_local_vram(0, wddm_b, wddm_u) && wddm_b > 0) {
                const uint64_t guard = 1536ull << 20;
                if (wddm_u + guard > wddm_b) {
                    evict_repacked_for_vram(0, static_cast<size_t>((wddm_u + (2048ull << 20)) - wddm_b));
                }
            }
        }

        // Solo C1 fallback when paged_batch_active == false (parallel_slots == 1).
        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            ensure_kv_mapped(std::min(max_ctx, n_prompt + max_tokens));

            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
            for (int off = 0; off < n_prompt; off += kMaxChunk) {
                const int chunk = std::min(kMaxChunk, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                             : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
            }
            st.opts = opts;
            const uint64_t solo_seed = resolve_sample_seed(opts.seed, opts.temperature);
            st.rng.seed(solo_seed);
            st.ze_seed = solo_seed;
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());

            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
            }
            if (pen_on) st.pen_hist.push_back(tok);

            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        // Paged multi-request C2..C64 admission with CoW prefix sharing + intact-SWA verification!
        if (kv_pool.pending_release_pages > 0) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        int reused = 0;
        int best_src_slot = -1;
        // Search active/retained slots for longest prefix with BOTH valid global pages and intact SWA ring.
        const int max_share_lim = n_prompt - 1; // Always run at least the final prompt token to emit exact logits.
        for (int s = 0; s < parallel_slots; ++s) {
            if (s == slot) continue;
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim <= reused) continue;
            // Verify source SWA ring still holds [0..cand_lim-1] un-evicted (safe for exact SWA attention!).
            if (cand.swa_oldest > 0) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= reused || m > batch_swa_cap) continue;
            // Verify source slot has mapped global pages for the matched prefix.
            const int64_t need_pages = (m + 63) / 64;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < need_pages) continue;
            reused = m;
            best_src_slot = s;
        }

        if (reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                if (best_src_slot != slot) {
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                }
                out_reused_tokens = reused;
            } else {
                reused = 0;
            }
        }
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
        // Split [reused .. n_prompt-2] (prefill chunks) and [n_prompt-1] (T=1) so Slot 0 and
        // prefix-reusing Slots 1..N evaluate the final prompt token through the exact same T=1 path.
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        for (int off = reused; off < prefix_end; ) {
            const bool interleave_now = (on_prefill_chunk && batch_active_count_impl() > 0);
            const int step_cap = interleave_now ? std::min(batch_prefill_chunk, 512) : batch_prefill_chunk;
            const int chunk = std::min(step_cap, prefix_end - off);
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
            off += chunk;
            if (interleave_now && off < prefix_end) {
                on_prefill_chunk(off, n_prompt);
            }
        }
        {
            const LogitMode lm = greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw;
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1, lm, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
        }

        st.opts = opts;
        const uint64_t paged_seed = resolve_sample_seed(opts.seed, opts.temperature);
        st.rng.seed(paged_seed);
        st.ze_seed = paged_seed;
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) {
            tok = read_argmax_one();
        } else {
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        // Publish immutable full prompt pages into Radix prefix cache.
        if (n_prompt >= 64) {
            kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);
        }

        st.all_tokens = prompt_ids;
        st.swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap);
        out_first_token = tok;
        out_prompt_ms = (now_sec() - t0) * 1000.0;

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        if (!out_done) {
            st.active = true;
            st.pos = n_prompt;
            st.generated = 1;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
        } else {
            st.active = false;
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
        }
        return true;
    }

    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        // Solo C1 fallback when !paged_batch_active.
        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos,
                           greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        // Single-GPU multi-request batched decode (B in 1..64) with Bucketed CUDA Graphs {1, 2, 4, 8, 16, 32, 64}!
        auto& w = ws[0];
        const int B_actual = static_cast<int>(active.size());
        const int B_pad = batch_bucket(B_actual);
        const int bidx = batch_bucket_idx(B_pad);

        // 1. Prepare 1 new token page per active slot + stage token IDs (GPU gather) or embeddings & slot metadata.
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();
        bool all_greedy_no_pen = true;
        std::vector<int> step_slots;
        step_slots.reserve(static_cast<size_t>(B_actual));
        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            std::string perr;
            if (!prepare_slot_pages(s, st.pos, 1, perr)) {
                // Out of pages: gracefully terminate this slot so others continue safely.
                BatchSlotStep step;
                step.slot = s;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(s);
                continue;
            }
            const int lane = static_cast<int>(step_slots.size());
            step_slots.push_back(s);
            h_slot_ids.get()[lane] = s;
            h_slot_pos.get()[lane] = st.pos;
            if (gpu_emb) {
                h_tok_ids.get()[lane] = st.last_token;
            } else {
                model.dequant_embeddings_to_f32(&st.last_token, 1,
                                                h_emb.get() + static_cast<size_t>(lane) * static_cast<size_t>(H));
            }
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
        }
        const int B_run = static_cast<int>(step_slots.size());
        if (B_run == 0) return !out_steps.empty();

        const int B_exec = batch_bucket(B_run);
        const int exec_bidx = batch_bucket_idx(B_exec);
        for (int i = B_run; i < B_exec; ++i) {
            h_slot_ids.get()[i] = -1;
            h_slot_pos.get()[i] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[i] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(i) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        (void)bidx;

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (gpu_emb) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(B_exec) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        // 2. Execute bucketed CUDA graph (or eager if CPU FFN split / profiling active).
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        auto run_body = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                    B_exec, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
            }
            forward_paged_body(B_exec, w.d_slot_ids, w.d_slot_pos, lm, false, /*is_batched_decode=*/true);
        };
        if (!prof_ops_active && !has_cpu_ffn && exec_bidx >= 0) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_greedy[exec_bidx] : graph_batch_raw[exec_bidx];
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_greedy_state[exec_bidx] : graph_batch_raw_state[exec_bidx];
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/(B_exec >= 16))) {
                run_body();
            }
        } else {
            run_body();
        }

        // 3. Harvest emitted tokens per active slot.
        if (all_greedy_no_pen) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.d_batch_argmax,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        } else if (use_gpu_sample) {
            // #11067: Zero-D2H batched GPU sampler across heterogeneous per-slot sampling configs.
            hip_wmma::dispatch_stats().gpu_sample.fetch_add(1, std::memory_order_relaxed);
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                }
            }
            if (B_run > sample_param_cap) {
                if (d_sample_params) { cudaFree(d_sample_params); d_sample_params = nullptr; }
                const int cap = std::max(B_run, std::max(parallel_slots, 16));
                GLIMMER_CUDA_CHECK(cudaMalloc(&d_sample_params, static_cast<size_t>(cap) * sizeof(kernels::BatchSampleParam)));
                h_sample_params.alloc(static_cast<size_t>(cap));
                sample_param_cap = cap;
            }
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                auto& p = h_sample_params.get()[i];
                p.inv_temp = (st.opts.temperature > 0.0f) ? (1.0f / std::max(1e-5f, st.opts.temperature)) : 0.0f;
                p.top_p = st.opts.top_p;
                p.min_p = st.opts.min_p;
                p.top_k = st.opts.top_k;
                p.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_params, h_sample_params.get(),
                static_cast<size_t>(B_run) * sizeof(kernels::BatchSampleParam),
                cudaMemcpyHostToDevice, tw.stream));
            kernels::k_sample_batch_gpu<<<static_cast<unsigned>(B_run), 256, 0, tw.stream>>>(
                tw.logits, d_sample_params, tw.argmax_ids, cfg.vocab_size, ++gpu_sample_step);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), tw.argmax_ids,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, tw.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
        } else {
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                }
                h_batch_tokens.get()[i] = next_token(i, st.opts, st.rng);
            }
        }

        // 4. Advance slot state, emit BatchSlotStep, and defer-release finished slots.
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);

        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int32_t tok = h_batch_tokens.get()[i];
            st.pos += 1;
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
                kv_pool.release_from(s, 0, batch_fence);
                st.all_tokens.clear();
                st.pen_hist.clear();
            }
            out_steps.push_back(std::move(step));
        }
        return true;
    }

    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = 0.0;
        out_decode_s = 0.0;
        out_agg_tok_s = 0.0;
        out_p95_step_ms = 0.0;

        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        // Clear any leftover active slots.
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }

        out_generations.resize(static_cast<size_t>(C));
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer] run_batch_benchmark admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_times_ms;
        step_times_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const double t_dec0 = now_sec();
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            const double ts1 = now_sec();
            step_times_ms.push_back((ts1 - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        out_decode_s = now_sec() - t_dec0;
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0)
                            ? (static_cast<double>(decode_toks) / out_decode_s)
                            : 0.0;
        if (!step_times_ms.empty()) {
            std::sort(step_times_ms.begin(), step_times_ms.end());
            const size_t idx = std::min(step_times_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_times_ms.size()))) - 1);
            out_p95_step_ms = step_times_ms[idx];
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }
};

// ============================================================================
// Public GlimmerEngine API Definitions
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
}

bool GlimmerEngine::save_conversation_spill_on_shutdown() {
    return impl_->save_spill_on_shutdown();
}

int GlimmerEngine::match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                       const std::function<int(int)>& clamp_fn) const {
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted && reuse_prefix, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && reuse_prefix && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->can_restore_swa_checkpoint(raw)) {
            matched = raw;
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    return matched;
}

int GlimmerEngine::prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                         const std::function<int(int)>& clamp_fn) {
    if (!reuse_prefix) return 0;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
            matched = raw;
        }
    }
    // #12605/#12445: Check & restore from HostSlotCache (and park live slot before cold prefill overwrites it).
    if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
        int parked_matched = 0;
        const auto* parked = impl_->slot_cache.find_best_match(
            expanded_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched, clamp_fn);
        if (parked != nullptr && parked_matched > matched) {
            if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
                impl_->park_live_solo_slot(parked);
            }
            if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                matched = parked_matched;
            }
        } else if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0 &&
                   impl_->kv_valid_end > matched + 16) {
            impl_->park_live_solo_slot();
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    return matched;
}

bool GlimmerEngine::prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                                  std::vector<uint16_t>* out_bf16, std::string& err,
                                  const std::function<bool()>& should_cancel) {
    out_hash = 0;
    out_tokens = 0;
    if (out_bf16) out_bf16->clear();
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::vector<uint8_t> file_bytes;
    if (!read_file_bytes(image_path, file_bytes, err)) return false;
    const uint64_t raw_hash = hash_image_bytes(file_bytes.data(), file_bytes.size());
    const uint64_t cfg_hash = mix_vision_config_hash(
        raw_hash, impl_->vision->image_size(), impl_->vision->patch_size(),
        impl_->vision->merge_size(), impl_->vision->proj_dim());
    const int dim = impl_->vision->proj_dim();
    const int dh0 = impl_->image_cache.disk_hits;
    if (const auto* hit = impl_->image_cache.get(raw_hash)) {
        if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
            hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
            const bool from_disk = (impl_->image_cache.disk_hits > dh0);
            std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                         from_disk ? "disk" : "ram",
                         static_cast<unsigned long long>(raw_hash), hit->tokens);
            out_hash = cfg_hash;
            out_tokens = hit->tokens;
            if (out_bf16) *out_bf16 = hit->bf16;
            return true;
        }
    }
    // Gate #10 Universal ALL-GPU Dynamic Elastic Vision:
    // Shed repacked IQ tail if VRAM is tight before GPU ViT encode, release 100% of vision VRAM immediately
    // on encode finish (0 MiB idle VRAM), and restore any evicted repacked IQ weights back to VRAM.
    const bool elastic_gpu_vis = (impl_->options.vision_mode != VisionDeviceMode::Cpu);
    size_t evicted_for_vis = 0;
    if (elastic_gpu_vis) {
        vision_cuda::set_allow_warm_keep(false);
        size_t free0 = 0, tot0 = 0;
        if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free0, &tot0) == cudaSuccess) {
            const size_t want_vis_headroom = 768ull << 20;
            if (free0 < want_vis_headroom && !impl_->repacked_entries.empty()) {
                evicted_for_vis = impl_->evict_repacked_for_vram(0, want_vis_headroom - free0);
            }
        }
    }
    VisionImageResult res;
    const bool enc_ok = impl_->vision->encode_image_bytes(
        file_bytes.data(), file_bytes.size(), res, err, should_cancel);
    if (elastic_gpu_vis) {
        vision_cuda::end_image_encode();
        int restored_repack = 0;
        if (evicted_for_vis > 0) {
            const size_t before_cnt = impl_->repacked_entries.size();
            impl_->repack_iq_weights_on_gpu();
            restored_repack = static_cast<int>(
                impl_->repacked_entries.size() > before_cnt ? (impl_->repacked_entries.size() - before_cnt) : 0u);
        }
        size_t peak_b = 0, idle_b = 0;
        bool warm_k = false;
        vision_cuda::last_elastic_stats(peak_b, idle_b, warm_k);
        if (peak_b > 0) {
            hip_wmma::dispatch_stats().vision_elastic_gpu.fetch_add(1, std::memory_order_relaxed);
        }
        std::fprintf(stderr,
                     "[glimmer] vision_elastic: gpu=%d peak_mib=%.1f idle_mib=%.1f warm_keep=%d evicted_repack_mib=%.1f restored=%d\n",
                     (peak_b > 0) ? 1 : 0,
                     static_cast<double>(peak_b) / (1024.0 * 1024.0),
                     static_cast<double>(idle_b) / (1024.0 * 1024.0),
                     warm_k ? 1 : 0,
                     static_cast<double>(evicted_for_vis) / (1024.0 * 1024.0),
                     restored_repack);
    }
    if (!enc_ok) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (res.n_tokens <= 0 || res.emb.size() != static_cast<size_t>(res.n_tokens) * static_cast<size_t>(res.proj_dim)) {
        err = "vision encoder produced empty embeddings";
        return false;
    }
    std::vector<uint16_t> bf16 = pack_f32_to_bf16_rne(res.emb);
    impl_->image_cache.put(raw_hash, bf16, res.n_tokens, true);
    out_hash = cfg_hash;
    out_tokens = res.n_tokens;
    if (out_bf16) *out_bf16 = std::move(bf16);
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (const char* ce = validate_explicit_continuation(
            pos0, pos0, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    uint64_t hash = 0;
    std::vector<uint16_t> bf16;
    if (!prepare_image(image_path, hash, out_tokens, &bf16, err, should_cancel)) return false;
    std::vector<float> emb = unpack_bf16_to_f32(bf16);
    ingest_embeddings(emb.data(), out_tokens, pos0, on_chunk);
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off + chunk, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off + chunk, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

// ---- Golden-36 Exact Teacher-Forcing Evaluator ----

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->model.num_gpus - 1;
    auto& tw = impl_->ws[td];

    // Min-heap comparator: worst candidate (smaller logit, or equal logit & larger id) at top.
    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(), tw.logits,
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    // Position 0: prefill prompt_ids, compute raw softcapped logits on the final prompt token (row L-1).
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
    }
    record_pos(0);

    // Positions 1..tf_count-1: teacher-forced 1-token decode steps with cont_ids[0..tf_count-2].
    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }

    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

// ---- Solo Generation (DFlash-2 + Decoupled Standalone Adaptive Suffix Lookahead + Hybrid CPU/GPU FFN) ----

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    return generate_with_prefix_cache(
        prompt_ids, max_tokens, opts, reuse_prefix, stats, on_delta,
        pos0_override, on_prefill, penalty_prompt_override, nullptr);
}

std::vector<int32_t> GlimmerEngine::generate_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override,
    const std::vector<int32_t>* cache_prefix_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 ||
        static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_prompt) + static_cast<int64_t>(max_tokens) > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (pos0_override > 0) {
        // #12445: If live SWA ring moved past pos0_override, attempt host-RAM SWA checkpoint restore before failing.
        if (validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest) != nullptr) {
            (void)impl_->restore_swa_checkpoint_for(pos0_override);
        }
        if (const char* ce = validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
            throw std::runtime_error(ce);
        }
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }

    const bool use_dflash = impl_->model.df_cfg.enabled;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    // #11629: Map elastic KV on demand (prompt + 64 tokens) instead of pre-mapping full max_tokens up front.
    impl_->ensure_kv_mapped(start_pos + n_prompt + std::min(max_tokens, 64) + (use_dflash ? impl_->model.df_cfg.block_size : 0));

    int cached = 0;
    if (pos0_override < 0 && reuse_prefix) {
        cached = match_target_prefix_ids(
            impl_->cached_prompt, prompt_ids, !impl_->kv_corrupted, nullptr,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
        if (cached == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
                cached = raw;
            }
        }
        // #12605: Host-RAM multi-conversation slot cache (--slot-cache-mib).
        if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
            int parked_matched = 0;
            const auto* parked = impl_->slot_cache.find_best_match(
                prompt_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched);
            if (parked != nullptr && parked_matched > cached) {
                if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
                    impl_->park_live_solo_slot(parked);
                }
                if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                    cached = parked_matched;
                }
            } else if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0 &&
                       impl_->kv_valid_end > cached + 16) {
                impl_->park_live_solo_slot();
            }
        }
    }
    if (cached == 0 && start_pos == 0) {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        const int resume_pos = (pos0_override >= 0) ? pos0_override : cached;
        if (impl_->paged_batch_active && resume_pos > 0) {
            const int64_t keep_pages = (static_cast<int64_t>(resume_pos) + 63) / 64;
            if (impl_->kv_pool.active_pages[0] > keep_pages) {
                impl_->kv_pool.release_from(0, keep_pages, impl_->batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[0].stream));
                impl_->kv_pool.complete_release(impl_->batch_fence);
            }
        }
        if (use_dflash && resume_pos > 0) {
            const int64_t df_resume = compute_draft_resume_floor(
                resume_pos, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    // Prefill remaining prompt tokens in chunks of kMaxChunk (always computing logits only on final token!).
    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win)
        : 0;

    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) {
            // Drop only the prefix outside the draft window. The target
            // keeps all its KV entries and still verifies every proposal.
            const int skip = impl_->fast_draft_taps ? std::max(0, tap_start_pos - pos) : 0;
            if (skip > 0) impl_->draft_kv_valid_from = std::max<int64_t>(impl_->draft_kv_valid_from, pos + skip);
            impl_->ingest_draft_taps(chunk - skip, pos + skip, skip);
        }
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
#ifdef _WIN32
        if (!is_last || on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_prefill) {
                const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
        }
#else
        if (on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
            if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {};
            }
        }
#endif
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
    // #11615: Capture host-RAM SWA tail checkpoints at prompt end (before generation can overwrite the SWA ring).
    // #11615/#12314: Capture & roll host-RAM SWA tail checkpoints at prompt end.
    if (impl_->swa_ckpt_allowed && !impl_->paged_batch_active && pos >= impl_->target_sw_win && impl_->target_sw_win > 0) {
        if ((cached == 0 && start_pos == 0) || !impl_->swa_ckpt[0].range.valid()) {
            impl_->save_swa_checkpoint(0, pos);
            impl_->swa_ckpt[1].clear();
        } else {
            if (impl_->swa_ckpt[1].range.valid() &&
                pos - impl_->swa_ckpt[0].range.anchor_pos >= impl_->target_sw_win) {
                impl_->swa_ckpt[0] = std::move(impl_->swa_ckpt[1]);
                impl_->swa_ckpt[1].clear();
            }
            if (!impl_->swa_ckpt[0].covers(pos, impl_->target_sw_win) || pos != impl_->swa_ckpt[0].range.anchor_pos) {
                impl_->save_swa_checkpoint(1, pos);
            }
        }
    }
    if (use_dflash) {
        const int dd = impl_->model.draft_device;
        const int df_min = static_cast<int>(std::max<int64_t>(
            0, std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from)));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
        kernels::k_set_int<<<1, 1, 0, impl_->ws[dd].stream>>>(impl_->ws[dd].df_d_min_pos, df_min);
    }

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
            pen_hist = *penalty_prompt_override;
        } else if (!prompt_ids.empty()) {
            pen_hist.push_back(prompt_ids.back());
        }
    }

    const uint64_t resolved_seed = resolve_sample_seed(opts.seed, opts.temperature);
    if (opts.seed != 0ULL) impl_->gpu_sample_step = 0;
    std::mt19937_64 rng(resolved_seed);
    const uint64_t ze_seed = resolved_seed;
    int32_t tok = 0;
    if (greedy_fast) {
        tok = impl_->read_argmax_one();
    } else {
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        if (impl_->use_ze_spec && opts.temperature > 0.0f) {
            const int td = impl_->model.num_gpus - 1;
            auto& w = impl_->ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                w.logits, nullptr, w.argmax_ids, nullptr,
                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                ze_seed, static_cast<uint64_t>(pos - 1));
            tok = impl_->read_argmax_one();
        } else {
            tok = impl_->next_token(0, opts, rng);
        }
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (cache_prefix_override != nullptr) {
            impl_->cached_prompt = *cache_prefix_override;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else {
            impl_->release_solo_paged_slot0();
            impl_->cached_prompt.clear();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
            impl_->kv_valid_end = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    // Decoupled Suffix Lookahead: runs cleanly standalone (NO DFlash-2 required) AND chained ahead of DFlash-2!
    const bool suffix_active = impl_->use_suffix && (opts.temperature <= 0.0f || impl_->use_ze_spec);
    if (suffix_active) {
        const auto& suf_seed = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                                   ? *penalty_prompt_override
                                   : prompt_ids;
        impl_->suffix.reset(suf_seed, tok);
    }

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos,
                              greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                              capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = impl_->read_argmax_one();
        } else {
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            if (impl_->use_ze_spec && opts.temperature > 0.0f) {
                const int td = impl_->model.num_gpus - 1;
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos));
                next_tok = impl_->read_argmax_one();
            } else {
                next_tok = impl_->next_token(0, opts, rng);
            }
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);
    // #11007: a card with no WMMA (RDNA2) runs a solo pass wider than 16 tokens on the tiled FP16 prefill path in project_inner(), which
    // unpacks the weights again for that pass (RX 6800, 30B IQ3_XXS: 3.55 s at 17 tokens, 0.17 s at 16).  Keep suffix rounds at 16 there.
    for (int d = 0; d < impl_->model.num_gpus; ++d)
        if (!impl_->ws[d].has_wmma) max_wide_w = std::min(max_wide_w, Impl::kMaxDraft);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        const bool can_cond_loop = false; (void)can_cond_loop;
        const bool rdna2_adaptive_check = (!impl_->ws[0].has_wmma && opts.temperature > 0.0f);
        int rdna2_df_rounds = 0;
        int rdna2_df_accepted = 0;
        bool rdna2_backed_off = false;

        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            // Clean width-1 tail when fewer than df_verify_w slots remain before max_ctx (or 1 token left),
            // or when adaptive RDNA2 acceptance backoff triggered at high temperature (#11909).
            if (rdna2_backed_off || rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(/*capture_taps=*/!rdna2_backed_off)) break;
                continue;
            }

            /* CUDA-13 CondLoop disabled on HIP; uses standard HIP Graph DFlash-2 loop. */
            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            if (suffix_active && max_allowed_width >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int copy_n = std::min(63, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                // Wide-32 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int copy_n = std::min(31, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                // E9: Wide-24 lossless suffix verify burst alongside DFlash-2.
                draft_ids.resize(24u);
                draft_ids[0] = tok;
                const int copy_n = std::min(23, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 23; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(
                    1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                if (w_suf >= 4) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) {
                        draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    }
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos, opts.temperature > 0.0f && !impl_->use_ze_spec, &opts, &rng);
                if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                    draft_ids.resize(static_cast<size_t>(df_verify_w));
                }
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = prof ? now_sec() : 0.0;

            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/true);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else if (impl_->use_ze_spec) {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                } else {
                    verified = impl_->verify_tokens_leviathan(W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (rdna2_adaptive_check && !from_suffix) {
                ++rdna2_df_rounds;
                rdna2_df_accepted += accepted;
                if (rdna2_df_rounds >= 4 && rdna2_df_accepted * 5 < rdna2_df_rounds * 6) {
                    rdna2_backed_off = true;
                }
            }
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (W in {1, 2, 4, 8, 16, 32, 64}, ZERO DFlash-2 required!).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            SuffixPeekResult sp{};
            if (max_allowed_width >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                W = 64;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                W = 32;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                W = 24;
            } else if (sp.has_draft()) {
                W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_width, 16));
            }
            if (W < 2) {
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int copy_n = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < copy_n; ++i) {
                draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            }
            const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
            for (int i = copy_n; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                }
            }

            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0)
                                     ? (sp.tentative_cursor + commit_n)
                                     : -1;
            if (!step_tokens.empty()) {
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        // Plain autoregressive T=1 decode (with fused logits epilogue + CUDA Graph).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(/*capture_taps=*/false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_qt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.qtype);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    if (cache_prefix_override != nullptr) {
        impl_->cached_prompt = *cache_prefix_override;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else {
        impl_->release_solo_paged_slot0();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens,
                                   out_err, on_prefill_chunk);
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::batch_cancel(int slot) {
    impl_->batch_cancel_impl(slot);
}

int GlimmerEngine::batch_active_count() const {
    return impl_->batch_active_count_impl();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

} // namespace strata::glimmer
