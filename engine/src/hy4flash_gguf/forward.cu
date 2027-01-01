#include "pgemm/prompt_gemm.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <set>
#include "strata/hy4flash_gguf/expert_heat.hpp"
#include "strata/hy4flash_gguf/ssd_store.hpp"
#include "strata/hy4flash_gguf/remote_peer.hpp"
#include "strata/hy4flash_gguf/own.hpp"

// NVTX range markers for profiling: only where the toolkit ships the header (CUDA 13 without the nvtx package does not).
#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define STRATA_HY4_HAVE_NVTX 1
#endif
#endif
#if defined(STRATA_HY4_HAVE_NVTX)
namespace { struct OffloadNvtx { explicit OffloadNvtx(const char* n){nvtxRangePushA(n);} ~OffloadNvtx(){nvtxRangePop();} }; }
#else
namespace { struct OffloadNvtx { explicit OffloadNvtx(const char*){} }; }
#endif
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"

#include "strata/hy4flash_gguf/engram_io.hpp"
#include "strata/hy4flash_gguf/engram_prefetch_v2.hpp"
#include "strata/ngram/ple_reader.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/hy4flash_gguf/host_memory.hpp"
#include "cpu_split_fit.hpp"
#include "strata/core/host_graph_launch.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/peer_tier.hpp"
#include "strata/hy4flash_gguf/window.hpp"
#include "strata/hy4flash_gguf/round_state.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#if defined(STRATA_HY4_FLASH_GPU_SAMPLER)
#include "strata/hy4flash_gguf/gpu_sampler.hpp"
#endif
#include "strata/hy4flash_gguf/prefill_moe.hpp"
#include "own/mla_hmma_legacy.cuh"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"
#include "strata/hy4flash_gguf/engram.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/ihc.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/cache_complement.hpp"
#include "strata/hy4flash_gguf/cost_learner.hpp"
#include "strata/core/async_promo.hpp"
#include "own/device.hpp"
#include "own/host_alloc.hpp"
#include "own/peer_experts.cuh"
#include "own/peer_tier.hpp"
#include "own/sm120_backend.hpp"
#include "own/sm120_v3_backend.hpp"
#include "own/dense_packed_hc_v2.cuh"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/layer_major_8k_pipe.hpp"
#include "strata/hy4flash_gguf/selective_dense_pp.hpp"
#endif
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"
#include "strata/hy4flash_gguf/overlapped_moe_v2.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/ada_fp8_prefill.hpp"
#include "strata/hy4flash_gguf/slab_tierpool_v2.hpp"
#include "strata/hy4flash_gguf/vhead_bitplane.hpp"
#endif
#include "own/expert_mask_ops.cuh"
#include "strata/hy4flash_gguf/expert_mask.hpp"
#include "strata/hy4flash_gguf/expert_stats.hpp"
#include "strata/hy4flash_gguf/zipf_profile.hpp"
#include "strata/kernels/pdl.hpp"
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#include <xmmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <new>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <limits>
#include <stdexcept>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif



namespace strata::hy4_flash {

namespace {
std::atomic<uint64_t> g_v3_t1_submitted{0};
std::atomic<uint64_t> g_v3_t1_published{0};
std::atomic<uint64_t> g_v3_t1_skipped{0};
std::atomic<uint64_t> g_v3_dev_hits_skip{0};
std::atomic<uint64_t> g_v3_smoe_16k{0};
std::atomic<uint64_t> g_v3_smoe_mixed{0};
std::atomic<uint64_t> g_v3_smoe_cpu_tail{0};
std::atomic<uint64_t> g_v3_c4_l3_pf{0};
std::atomic<uint64_t> g_v3_pcie_gbps_x10{0};
std::atomic<uint64_t> g_v3_l2_persist_mib{0};
std::atomic<uint64_t> g_v3_host_pin_embd{0};
std::atomic<uint64_t> g_v3_output_q8{0};
std::atomic<uint64_t> g_v3_q8_packed_tensors{0};
std::atomic<uint64_t> g_v3_bf16_lm_saved_mib{0};
std::atomic<uint64_t> g_v3_resident_pdl{0};
std::atomic<uint64_t> g_v3_dfly_async_rw{0};
std::atomic<uint64_t> g_v3_entropy_quota{0};
std::atomic<uint64_t> g_v3_zipf_warm{0};

__global__ void lm_count_expert_hits_k(const int32_t* __restrict__ ids, int n_entries,
                                       int n_expert, int32_t* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_entries) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(&cnt[e], 1);
    }
}

__global__ void lm_add_f32_inplace_k(float* __restrict__ dst, const float* __restrict__ src, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

inline void c4_prefetch_line(const void* p) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#else
    (void)p;
#endif
}
}  // namespace

ForwardV3Stats forward_v3_telemetry() noexcept {
    return ForwardV3Stats{
        g_v3_t1_submitted.load(std::memory_order_relaxed),
        g_v3_t1_published.load(std::memory_order_relaxed),
        g_v3_t1_skipped.load(std::memory_order_relaxed),
        g_v3_dev_hits_skip.load(std::memory_order_relaxed),
        engram_norm_skip_count(),
        g_v3_smoe_16k.load(std::memory_order_relaxed),
        g_v3_smoe_mixed.load(std::memory_order_relaxed),
        g_v3_smoe_cpu_tail.load(std::memory_order_relaxed),
        g_v3_c4_l3_pf.load(std::memory_order_relaxed),
        g_v3_pcie_gbps_x10.load(std::memory_order_relaxed),
        g_v3_l2_persist_mib.load(std::memory_order_relaxed),
        g_v3_host_pin_embd.load(std::memory_order_relaxed),
        g_v3_output_q8.load(std::memory_order_relaxed),
        g_v3_q8_packed_tensors.load(std::memory_order_relaxed),
        g_v3_bf16_lm_saved_mib.load(std::memory_order_relaxed),
        g_v3_resident_pdl.load(std::memory_order_relaxed),
        g_v3_dfly_async_rw.load(std::memory_order_relaxed),
        g_v3_entropy_quota.load(std::memory_order_relaxed),
        g_v3_zipf_warm.load(std::memory_order_relaxed)
    };
}

namespace forward_t4_fallback {
template <typename... Args> inline bool fused_norm_quant_enabled(Args...) noexcept { return false; }
inline void rms_norm_quantize_act(...) {}
template <typename... Args> inline bool fused_gu_swiglu_enabled(Args...) noexcept { return false; }
inline bool mmvq_pair_swiglu_quant(...) { return false; }
} // namespace forward_t4_fallback
namespace forward_t4_call {
using namespace forward_t4_fallback;
using namespace strata::hy4_flash::own;
inline bool try_rms_norm_quantize_act(float* x, const float* w, void* out_q8,
                                      std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    if (!fused_norm_quant_enabled() || (cols % 32) != 0) return false;
    rms_norm_quantize_act(x, w, x, out_q8, rows, cols, eps, stream);
    return true;
}
inline bool try_pair_swiglu_quant(int type, const void* w_gate, const void* w_up, const void* x,
                                  void* y_q8, int n_in, int n_out, int ncols, float clamp, void* stream) {
    return fused_gu_swiglu_enabled() &&
           mmvq_pair_swiglu_quant(type, w_gate, w_up, x, y_q8, n_in, n_out, ncols, clamp, stream);
}
} // namespace forward_t4_call

// Collect row-read statistics separately from the synchronization used in phase timing.
double g_engram_secs = 0.0;      ///< wall inside the row read
long g_engram_steps = 0;         ///< calls that read rows
long g_engram_requests = 0;      ///< rows asked for, with repeats
long g_engram_recur = 0;         ///< of those, ones whose id had been asked for before in this process
std::unordered_set<uint64_t> g_engram_seen;   ///< STRATA_HY4_FLASH_ENGRAM_STATS=1 only

/// The recurrence set is unbounded, so it is opt-in: 660,006,416 possible rows and a long run would grow
/// it without limit. The timing above is always on, because two `steady_clock` reads a step are free.
bool engram_stats_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ENGRAM_STATS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

void engram_read_cost(double& secs, long& steps, long& requests, long& recur, long& distinct) {
    secs = g_engram_secs;
    steps = g_engram_steps;
    requests = g_engram_requests;
    recur = g_engram_recur;
    distinct = (long) g_engram_seen.size();
}

namespace {

/// Set from ForwardOptions for the duration of one call; read by Buf.
bool g_poison = false;

struct Buf {
    void* p = nullptr;
    bool owns = true;
    static Buf borrowed(void* p) { Buf b; b.p=p; b.owns=false; return b; }
    Buf() = default;
    /// Fill fresh scratch with NaNs when checking for uninitialized reads.
    explicit Buf(std::size_t bytes) {
        if (bytes != 0 && cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
        if (p == nullptr) return;
        if (!g_poison) {
            cudaMemset(p, 0, bytes);
            cudaStreamSynchronize(0);
            return;
        }
        // 0x7fc00000 is a quiet NaN as float32; written byte-wise so it covers any element type.
        static const std::vector<uint8_t> pat = [] {
            const uint32_t nan_bits = 0x7fc00000u;
            std::vector<uint8_t> v(4u << 20);
            for (std::size_t i = 0; i + 4 <= v.size(); i += 4) std::memcpy(v.data() + i, &nan_bits, 4);
            return v;
        }();
        std::size_t at = 0;
        while (at < bytes) {
            const std::size_t n = std::min(pat.size(), bytes - at);
            cudaMemcpy(static_cast<char*>(p) + at, pat.data(), n, cudaMemcpyHostToDevice);
            at += n;
        }
        cudaStreamSynchronize(0);
    }
    ~Buf() { reset(); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p(o.p), owns(o.owns) { o.p = nullptr; o.owns=true; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            reset();
            p = o.p; owns = o.owns;
            o.p = nullptr; o.owns = true;
        }
        return *this;
    }
    void reset() {
        if (p && owns) cudaFree(p);
        p = nullptr; owns = true;
    }
    /// Hand the allocation to someone else - the residency, which outlives this pass.
    void* release() {
        void* q = p;
        p = nullptr;
        return q;
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

struct LayerMajorCall {
    int layer = 0, loaded = -1;
    Buf weights, identity;
    std::size_t weight_capacity = 0;
    Buf owned_slots[2];
    std::size_t owned_slot_bytes = 0;
    int owned_n_slots = 0;
    int max_weight_slots = 0;
    Buf super_parts;
    std::size_t super_parts_bytes = 0;
    int super_moe_layers = 0;
    int super_moe_cap = 0;
    int prefetch_hits = 0;
    std::size_t dense_est_bytes = 0;
    std::size_t draft_reserve_bytes = 0;
    std::size_t indexer_reserve_bytes = 0;
    const std::size_t* dense_loaded_bytes = nullptr;
    // Plan 3 S5: track active S4 read-ahead buffer for zero-extra-read SSD RAM admission after final superchunk.
    const uint8_t* s4_ra_planes[3] = {nullptr, nullptr, nullptr};
    int s4_ra_block = -1;
    std::size_t n_prompt_tokens = 0;
    std::vector<uint32_t> s5_counts;
    int identity_count = 0;
    bool stream_experts = false;
    int streamed_layers = 0;
    int streamed_block = -1;
    bool borrow_eligible = false;
    // Own the super-chunk residual outside reusable/borrowed scratch. It stays live across every
    // layer and is released by the outer call before decode can start.
    Buf state_storage;
    float* host_state = nullptr;
    uint16_t* host_state_bf16 = nullptr;
    bool host_state_is_bf16 = false;
    Buf bf16_stage;
    std::size_t bf16_stage_bytes = 0;
    bool state_device = false;
    float* state = nullptr;
    std::size_t state_bytes = 0, state_offset = 0;
    Buf smoe_cnt_dev;
    int32_t* smoe_cnt_host = nullptr;
    int smoe_cnt_cap = 0;
    Buf smoe_cpu_lat_dev;
    std::size_t smoe_cpu_lat_bytes = 0;
    // P3: Block-ahead AsyncSsd Engram prefetch for all 4 tables across the entire superchunk!
    bool lm_engram_active = false;
    std::unique_ptr<EngramPrefetchScheduler> lm_engram_sched;
    std::array<std::vector<float>, EngramSegmentPlan::kMaxEngramSlots> lm_engram_valid{};
    std::array<int, EngramSegmentPlan::kMaxEngramSlots> lm_engram_blocks{{-1, -1, -1, -1}};
    int lm_engram_row_bytes = 0;
    int lm_engram_type = 0;
    const uint8_t* lm_engram_cur_raw = nullptr;
    std::size_t lm_engram_cur_rows = 0;
    // P6: Per-layer GPU KV staging on 12/16 GB --kv-resident when length exceeds resident_cells!
    Buf kv_stage_lat, kv_stage_pe;
    int kv_stage_cap = 0;
    int kv_stage_layer = -1;
    int kv_stage_stride = 0;
    std::size_t kv_stage_lat_rb = 0;
    std::size_t kv_stage_pe_rb = 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    own::SlabTierPoolStreamer slab_streamer;
#endif
    ExpertGroup group{};
    std::size_t h2d = 0, d2d = 0;

    // Double-buffered async layer prefetcher (overlaps next layer H2D on copy_stream with current layer compute!)
    int dev = 0;
    int active_slot = 0;
    int prefetched_layer = -1;
    int prefetched_slot = 0;
    bool prefetch_ok = true;
    std::string prefetch_err;
    std::size_t prefetched_off[3] = {0, 0, 0};
    std::size_t prefetched_per[3] = {0, 0, 0};
    std::size_t prefetched_h2d = 0;
    std::size_t prefetched_d2d = 0;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t slot_done_ev[2] = {nullptr, nullptr};
    bool slot_done_rec[2] = {false, false};
    void* pin_buf[2] = {nullptr, nullptr};
    cudaEvent_t pin_ev[2] = {nullptr, nullptr};
    std::thread prefetch_thread;

    static constexpr std::size_t kPinChunk = 16u << 20;

    bool ensure_prefetch_hw() {
        if (copy_stream && ready_ev[0] && pin_buf[0]) return true;
        cudaGetDevice(&dev);
        if (!copy_stream && cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (int i = 0; i < 2; ++i) {
            if (!ready_ev[i] && cudaEventCreateWithFlags(&ready_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (!slot_done_ev[i] && cudaEventCreateWithFlags(&slot_done_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (!pin_ev[i] && cudaEventCreateWithFlags(&pin_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (!pin_buf[i] && cudaHostAlloc(&pin_buf[i], kPinChunk, cudaHostAllocDefault) != cudaSuccess) return false;
        }
        return true;
    }

    enum class MoePhase { Full, Prepare };
    MoePhase moe_phase = MoePhase::Full;
    bool skip_dead_ffn = false;
    struct MoeBufSet {
        Buf routed_in;  // [cap_tok, expert_dim] F32
        Buf ids;        // [cap_tok, top_k] int32
        Buf rw;         // [cap_tok, top_k] F32
        Buf post;       // [cap_tok, hc] F32
        Buf shexp;      // [cap_tok, n_embd] F32
        Buf latent;     // [cap_tok, expert_dim] F32
    };
    MoeBufSet moe_buf[2];
    int moe_cap_tok = 0;
    int moe_buf_count = 0;
    int moe_active_buf = 0;
    std::size_t moe_local_off = 0;

    bool ensure_moe_buffers(int cap_tok, int n_embd, int expert_dim, int top_k, int hc, int n_sets = 1) {
        if (moe_cap_tok >= cap_tok && moe_buf_count >= n_sets) return true;
        for (int s = 0; s < n_sets; ++s) {
            if (s < moe_buf_count && moe_cap_tok >= cap_tok) continue;
            auto& b = moe_buf[s];
            b.routed_in = Buf((std::size_t) cap_tok * (std::size_t) expert_dim * sizeof(float));
            b.ids       = Buf((std::size_t) cap_tok * (std::size_t) top_k * sizeof(int32_t));
            b.rw        = Buf((std::size_t) cap_tok * (std::size_t) top_k * sizeof(float));
            b.post      = Buf((std::size_t) cap_tok * (std::size_t) hc * sizeof(float));
            b.shexp     = Buf((std::size_t) cap_tok * (std::size_t) n_embd * sizeof(float));
            b.latent    = Buf((std::size_t) cap_tok * (std::size_t) expert_dim * sizeof(float));
            if (!b.routed_in.p || !b.ids.p || !b.rw.p || !b.post.p || !b.shexp.p || !b.latent.p) {
                cudaGetLastError();
                for (int k = 0; k < 2; ++k) moe_buf[k] = MoeBufSet{};
                moe_cap_tok = 0;
                moe_buf_count = 0;
                return false;
            }
        }
        moe_cap_tok = std::max(moe_cap_tok, cap_tok);
        moe_buf_count = std::max(moe_buf_count, n_sets);
        return true;
    }

    void join_prefetch() {
        if (prefetch_thread.joinable()) prefetch_thread.join();
    }

    void release_weights() {
        join_prefetch();
        if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        if (compute_stream) (void) cudaStreamSynchronize(compute_stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        slab_streamer.destroy();
#endif
        weights.reset();
        weight_capacity = 0;
        owned_slots[0].reset();
        owned_slots[1].reset();
        owned_slot_bytes = 0;
        owned_n_slots = 0;
        super_parts.reset();
        super_parts_bytes = 0;
        for (int k = 0; k < 2; ++k) moe_buf[k] = MoeBufSet{};
        moe_cap_tok = 0;
        moe_buf_count = 0;
        slot_done_rec[0] = slot_done_rec[1] = false;
        loaded = -1;
        prefetched_layer = -1;
    }

    ~LayerMajorCall() {
        join_prefetch();
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        slab_streamer.destroy();
#endif
        if (compute_stream) { cudaStreamSynchronize(compute_stream); cudaStreamDestroy(compute_stream); compute_stream = nullptr; }
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (int i = 0; i < 2; ++i) {
            if (ready_ev[i]) { cudaEventDestroy(ready_ev[i]); ready_ev[i] = nullptr; }
            if (slot_done_ev[i]) { cudaEventDestroy(slot_done_ev[i]); slot_done_ev[i] = nullptr; }
            if (pin_ev[i]) { cudaEventDestroy(pin_ev[i]); pin_ev[i] = nullptr; }
            if (pin_buf[i]) { cudaFreeHost(pin_buf[i]); pin_buf[i] = nullptr; }
        }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        weights.reset();
        owned_slots[0].reset();
        owned_slots[1].reset();
        super_parts.reset();
        identity.reset();
        state_storage.reset();
        bf16_stage.reset();
        smoe_cnt_dev.reset();
        smoe_cpu_lat_dev.reset();
        if (smoe_cnt_host) { cudaFreeHost(smoe_cnt_host); smoe_cnt_host = nullptr; }
        if (host_state) { cudaFreeHost(host_state); host_state = nullptr; }
        if (host_state_bf16) { cudaFreeHost(host_state_bf16); host_state_bf16 = nullptr; }
    }
};

static bool lm_ensure_bf16_stage(LayerMajorCall& lm, std::size_t bytes) {
    if (lm.bf16_stage.p && lm.bf16_stage_bytes >= bytes) return true;
    lm.bf16_stage.reset();
    lm.bf16_stage = Buf(bytes);
    lm.bf16_stage_bytes = lm.bf16_stage.p ? bytes : 0;
    return lm.bf16_stage.p != nullptr;
}

static bool lm_state_load_to_dev(LayerMajorCall& lm, float* dst_dev_f32, std::size_t elem_off,
                                 std::size_t n_elems, cudaStream_t stream) {
    if (lm.state_device) {
        if (!lm.state_storage.p) return false;
        return cudaMemcpyAsync(dst_dev_f32, lm.state_storage.as<float>() + elem_off,
                               n_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }
    if (lm.host_state_is_bf16 && lm.host_state_bf16 != nullptr) {
        const std::size_t bf16_b = n_elems * sizeof(uint16_t);
        if (!lm_ensure_bf16_stage(lm, bf16_b)) return false;
        if (cudaMemcpyAsync(lm.bf16_stage.p, lm.host_state_bf16 + elem_off, bf16_b,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        return own::hc_state_bf16_to_f32(lm.bf16_stage.as<uint16_t>(), dst_dev_f32, n_elems, stream);
    }
    if (!lm.host_state) return false;
    return cudaMemcpyAsync(dst_dev_f32, lm.host_state + elem_off, n_elems * sizeof(float),
                           cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

static bool lm_state_store_from_dev(LayerMajorCall& lm, const float* src_dev_f32, std::size_t elem_off,
                                    std::size_t n_elems, cudaStream_t stream) {
    if (lm.state_device) {
        if (!lm.state_storage.p) return false;
        return cudaMemcpyAsync(lm.state_storage.as<float>() + elem_off, src_dev_f32,
                               n_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }
    if (lm.host_state_is_bf16 && lm.host_state_bf16 != nullptr) {
        const std::size_t bf16_b = n_elems * sizeof(uint16_t);
        if (!lm_ensure_bf16_stage(lm, bf16_b)) return false;
        if (!own::hc_state_f32_to_bf16(src_dev_f32, lm.bf16_stage.as<uint16_t>(), n_elems, stream))
            return false;
        return cudaMemcpyAsync(lm.host_state_bf16 + elem_off, lm.bf16_stage.p, bf16_b,
                               cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    }
    if (!lm.host_state) return false;
    return cudaMemcpyAsync(lm.host_state + elem_off, src_dev_f32, n_elems * sizeof(float),
                           cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}
thread_local LayerMajorCall* g_layer_major=nullptr;
static std::atomic<bool> g_partial_expert_tier{false};
static std::atomic<bool> g_ssd_store_active{false};
static std::atomic<std::size_t> g_ssd_max_layer_bytes{0};
static std::atomic<std::size_t> g_ssd_missing_bytes{0};
static std::atomic<int> g_ssd_num_layers{0};
static std::atomic<int> g_prefill_chunk_cap{0};
static std::atomic<std::uint64_t> g_ssd_prefill_ram_skipped{0};

/// M2: Windows WDDM silently pages GPU VRAM to shared host RAM when free VRAM drops below ~1 GiB.
/// Enforce 960 MiB floor on 10-12 GB cards and 1,280 MiB floor on >= 16 GB cards on Windows.
static std::size_t windows_vram_floor_bytes(std::size_t total_b) noexcept {
#ifdef _WIN32
    if (total_b == 0) return std::size_t(960) << 20;
    return total_b <= (std::size_t(13) << 30) ? (std::size_t(960) << 20) : (std::size_t(1280) << 20);
#else
    (void) total_b;
    return 0;
#endif
}

bool layer_major_state_device(std::size_t state_bytes = 0, std::size_t unloaded_bytes = 0,
                              std::size_t lm_layer_bytes = 0, std::size_t own_scratch_bytes = 0){
    if (const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_LM_R")) {
        if (std::string(v) == "vram") return true;
        if (std::string(v) == "host") return false;
    }
    if (state_bytes == 0) return false;
    std::size_t free_b = 0, total_b = 0;
    if (strata::hy4_flash::own::mem_info(&free_b, &total_b) != cudaSuccess) return false;
    // Leave guaranteed headroom for one whole-layer expert buffer (~1.05 GiB IQ2_CH, ~2.1 GiB Q4_K_M)
    // plus working scratch (and Windows free-VRAM floor M2) so device_state never forces OOM/paging.
    std::size_t kHeadroom = total_b >= (std::size_t(20) << 30)
        ? (std::size_t(2048) << 20)
        : (std::size_t(1920) << 20);
    if (lm_layer_bytes > 0) {
        const std::size_t pad = total_b >= (std::size_t(20) << 30)
            ? (std::size_t(768) << 20)
            : (std::size_t(768) << 20);
        kHeadroom = std::max(kHeadroom, lm_layer_bytes + std::max(pad, windows_vram_floor_bytes(total_b)));
    } else {
        kHeadroom = std::max(kHeadroom, windows_vram_floor_bytes(total_b) + (std::size_t(512) << 20));
    }
    // P4: Reusable persistent scratch already allocated in Superchunk 0 is reused in place on Superchunk 1+;
    // credit it (while always keeping >= lm_layer_bytes + 512 MiB of real free VRAM) so Superchunk 1+ never
    // double-counts scratch and spills device_state to host_state!
    const std::size_t min_real_free = std::max(lm_layer_bytes + (std::size_t(512) << 20),
                                               windows_vram_floor_bytes(total_b) + (std::size_t(512) << 20));
    const std::size_t max_credit = (kHeadroom > min_real_free) ? (kHeadroom - min_real_free) : 0u;
    const std::size_t sc_credit = std::min(own_scratch_bytes, max_credit);
    return (free_b + sc_credit) > (state_bytes + unloaded_bytes + kHeadroom);
}
bool prefill_borrow_on(){static const bool on=[]{const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_BORROW");return v&&std::atoi(v)!=0;}();return on;}
int prefill_borrow_min_tokens(){
    static const int n=[]{
        const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_BORROW_MIN_TOKENS");
        const int parsed=v?std::atoi(v):1024;
        return parsed>0?parsed:1024;
    }();
    return n;
}
thread_local bool g_auto_dispatch=false;
thread_local int g_auto_chunk=0;
bool auto_chunk_on(){
    static const bool on=[] {
        const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_CHUNK");
        return v && std::strcmp(v,"auto")==0;
    }();return on;
}
int auto_chunk_cap(){
    static const int cap=[] {
        const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_AUTO_MAX");
        return v?std::max(128,std::min(8192,std::atoi(v))):8192;
    }();return cap;
}

bool layer_major_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR"))
            return std::atoi(v) != 0;
        // P12: Out-of-the-box whole-PC default: enable layer-major prefill on partial-VRAM
        // discrete GPUs (< 45.5 GiB so 48 GB cards reporting 46-47.5 GiB don't misclassify).
        std::size_t free_b = 0, total_b = 0;
        const ArchTuning at = detect_arch_tuning();
        return !at.unified_memory &&
               strata::hy4_flash::own::mem_info(&free_b, &total_b) == cudaSuccess &&
               total_b > 0 && total_b < (std::size_t(45500) << 20);
    }();
    return on;
}

/// A tensor of the GGUF, uploaded to the device. Reads in chunks so a 1 GB expert tensor never needs a 1 GB
/// host buffer of its own.
struct DenseArenaError : std::runtime_error { using std::runtime_error::runtime_error; };

/// Fast GPU kernel: convert BF16 [n_blocks * 32] weights to GGUF Q8_0 [n_blocks * 34] blocks.
/// Runs ~1000x faster than single-threaded CPU quantization during load-time dense trunk compression.
__global__ void quantize_bf16_to_q8_0_k(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                        std::size_t n_blocks) {
    const std::size_t b = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* in = src + b * 32;
    float fv[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __uint_as_float(((uint32_t) in[i]) << 16);
        fv[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const __half dh = __float2half_rn(amax / 127.0f);
    const uint16_t d16 = __half_as_ushort(dh);
    const float d32 = __half2float(dh);
    const float inv = d32 > 0.f ? (1.0f / d32) : 0.f;
    uint8_t* out = dst + b * 34;
    out[0] = (uint8_t) (d16 & 0xffu);
    out[1] = (uint8_t) (d16 >> 8);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(fv[i] * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out[2 + i] = (uint8_t) (int8_t) q;
    }
}

class Gguf {
public:
    /// Keep the read-only GGUF mapping alive for all tensor views into it.
    explicit Gguf(const std::string& path, const std::string& engram_path = "", bool no_engram = false)
        : meta_(path, engram_path, no_engram) {}
    const std::string& engram_path() const noexcept { return meta_.engram_path(); }
    ~Gguf() {
        // DenseResidency tears down Work, workers and captured graphs before its Open/Gguf.
        if (dense_arena_.p != nullptr) {
            const cudaError_t rc = cudaFree(dense_arena_.release());
            std::fprintf(stderr, "HY4_FLASH_DENSE_ARENA free bytes=%zu rc=%d\n", dense_arena_bytes_, (int) rc);
        }
        if (host_embd_ptr_ != nullptr) {
            (void) cudaFreeHost(host_embd_ptr_);
            host_embd_ptr_ = nullptr;
            host_embd_dev_ = nullptr;
        }
        // DenseResidency destroys its Work (and joins the copy/CPU workers) before this mapping.
        for (const auto& range : registered_expert_ranges_)
            (void) cudaHostUnregister(reinterpret_cast<void*>(range.first));
#ifndef _WIN32
        if (anon_pinned_base_ != nullptr && anon_pinned_bytes_ > 0) {
            ::munmap(anon_pinned_base_, anon_pinned_bytes_);
            anon_pinned_base_ = nullptr;
            anon_pinned_bytes_ = 0;
        }
#else
        for (void* p : win_pinned_allocs_) {
            if (p != nullptr) (void) VirtualFree(p, 0, MEM_RELEASE);
        }
        win_pinned_allocs_.clear();
#endif
    }
    bool ok() const { return true; } // ModelFile construction either maps all shards or throws.
    bool mapped() const { return !meta_.any_shard_unmapped(); }
    /// Plan 3 S1 P0: unmap the physical expert shards once Direct-IO SSD store engages so Linux/OS
    /// mmap cache-coherency flushes stop throttling O_DIRECT from 10.4 GB/s down to 3.2 GB/s.
    bool unmap_expert_shards(const std::vector<std::string>& paths) {
        return meta_.unmap_shards_for_paths(paths);
    }

    /// A stable pointer to `bytes` at `file_offset`, or nullptr when there is no mapping or it would run off
    /// the end. Stable is the point: a device copy may read it after this returns.
    const void* at(uint64_t file_offset, std::size_t bytes) const {
        if (!pinned_shadows_.empty() && bytes > 0) {
            const auto it = std::upper_bound(
                pinned_shadows_.begin(), pinned_shadows_.end(), file_offset,
                [](uint64_t off, const ShadowRange& r) { return off < r.file_end; });
            if (it != pinned_shadows_.end() && file_offset >= it->file_begin &&
                file_offset + bytes <= it->file_end) {
                return reinterpret_cast<const void*>(it->host_ptr + (file_offset - it->file_begin));
            }
        }
        return meta_.at(file_offset, bytes);
    }

    bool is_shadow_pinned(uint64_t file_offset, std::size_t bytes) const {
        if (pinned_shadows_.empty() || bytes == 0) return false;
        const auto it = std::upper_bound(
            pinned_shadows_.begin(), pinned_shadows_.end(), file_offset,
            [](uint64_t off, const ShadowRange& r) { return off < r.file_end; });
        return it != pinned_shadows_.end() && file_offset >= it->file_begin &&
               file_offset + bytes <= it->file_end;
    }

    // Opt-in decode supply: pin only expert tensor pages, not the Engram/dense portions of the
    // GGUF. Coalesce page-rounded ranges before registration: neighbouring tensors may share a
    // boundary page. Preserve original quantized bytes and the GPU's three-plane layout.
    bool pin_expert_ranges(const std::vector<std::pair<uint64_t, std::size_t>>& tensors,
                           std::size_t max_pin_bytes = ~std::size_t(0)) {
        expert_pin_attempted_ = true;
#ifndef _WIN32
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0 || tensors.empty()) return false;
        const uintptr_t mask = static_cast<uintptr_t>(page - 1);
        if ((static_cast<uintptr_t>(page) & mask) != 0) return false;
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        for (const auto& tensor : tensors) {
            const void* p = at(tensor.first, tensor.second);
            if (!p || !tensor.second) return false;
            const uintptr_t begin = reinterpret_cast<uintptr_t>(p);
            const uintptr_t end = begin + tensor.second;
            if (end < begin || end + mask < end) return false;
            ranges.emplace_back(begin & ~mask, (end + mask) & ~mask);
        }
        std::sort(ranges.begin(), ranges.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (const auto& range : ranges) {
            if (!merged.empty() && range.first <= merged.back().second)
                merged.back().second = std::max(merged.back().second, range.second);
            else merged.push_back(range);
        }
        // Register large host ranges in chunks to bound the kernel's page-registration allocations.
        constexpr std::size_t max_register_bytes = 32u << 20;
        std::vector<std::pair<uintptr_t, uintptr_t>> chunks;
        for (const auto& [begin, end] : merged) {
            for (uintptr_t pos = begin; pos < end;) {
                const uintptr_t next = pos + std::min<uintptr_t>(end - pos, max_register_bytes);
                chunks.emplace_back(pos, next);
                pos = next;
            }
        }
        if (!registered_expert_ranges_.empty()) return registered_expert_ranges_ == chunks;
        registered_expert_ranges_.reserve(chunks.size());
        const auto start = std::chrono::steady_clock::now();
        std::size_t bytes = 0;
        for (const auto& range : chunks) {
            const auto status = cudaHostRegister(reinterpret_cast<void*>(range.first),
                range.second - range.first, cudaHostRegisterReadOnly | cudaHostRegisterPortable);   // already Portable
            if (status != cudaSuccess) {
                (void) cudaGetLastError();
                for (const auto& live : registered_expert_ranges_)
                    (void) cudaHostUnregister(reinterpret_cast<void*>(live.first));
                registered_expert_ranges_.clear();
                (void) cudaGetLastError();
                // Linux nvidia.ko rejects cudaHostRegister on file-backed mmap (cudaErrorNotSupported).
                // Fall back to anonymous THP mmap + cudaHostRegister when ample host RAM is free
                // (26+ GB/s direct PCIe Gen4 DMA, zero CPU staging copies & zero DDR4 contention with CPU experts!).
                const char* anon_env = std::getenv("STRATA_HY4_FLASH_PIN_ANON_SHADOW");
                const bool allow_anon = !anon_env || std::atoi(anon_env) != 0;
                if (status == cudaErrorNotSupported && allow_anon) {
                    std::vector<std::pair<uint64_t, std::size_t>> sorted_t = tensors;
                    std::sort(sorted_t.begin(), sorted_t.end());
                    // Respect BOTH host free RAM (-12 GiB headroom) AND Linux RLIMIT_MEMLOCK (-1.5 GiB headroom
                    // for CUDA streams/mailboxes/staging) so partial pinning succeeds cleanly on stock 16 GiB ulimit!
                    HostMemory hm{};
                    uint64_t avail_ram = 0;
                    if (host_available_memory(hm) && hm.available > 0) {
                        avail_ram = hm.available;
                    } else {
                        // Fallback when systemd cgroup v2 lacks readable memory.max: read MemAvailable directly.
                        if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                            char line[256];
                            while (std::fgets(line, sizeof(line), mf)) {
                                unsigned long long kb = 0;
                                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                                    avail_ram = kb * 1024ull;
                                    break;
                                }
                            }
                            std::fclose(mf);
                        }
                    }
                    std::size_t cap_bytes = avail_ram > (14ull << 30) ? static_cast<std::size_t>(avail_ram - (12ull << 30)) : 0u;
                    if (max_pin_bytes < cap_bytes) cap_bytes = max_pin_bytes;
                    struct rlimit rl{};
                    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
                        const std::size_t lock_lim = static_cast<std::size_t>(rl.rlim_cur);
                        if (lock_lim > (std::size_t(3) << 30)) {
                            cap_bytes = std::min<std::size_t>(cap_bytes, lock_lim - (std::size_t(2200) << 20));
                        } else if (cap_bytes > 0) {
                            // Containers & standard Linux desktops often set RLIMIT_MEMLOCK=8 MiB even when
                            // nvidia.ko cudaHostRegister pins pages via kernel pin_user_pages / CAP_IPC_LOCK.
                            // Probe a 64 MiB anonymous mapping before surrendering direct PCIe DMA.
                            constexpr std::size_t kProbeBytes = 64u << 20;
                            bool can_exceed_rlimit = false;
                            void* probe = ::mmap(nullptr, kProbeBytes, PROT_READ | PROT_WRITE,
                                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                            if (probe != MAP_FAILED) {
                                std::memset(probe, 0, 4096);
                                if (cudaHostRegister(probe, kProbeBytes, cudaHostRegisterPortable) == cudaSuccess) {
                                    can_exceed_rlimit = true;
                                    (void) cudaHostUnregister(probe);
                                } else {
                                    (void) cudaGetLastError();
                                }
                                ::munmap(probe, kProbeBytes);
                            }
                            if (!can_exceed_rlimit) cap_bytes = 0u;
                        }
                    }
                    // Keep as many complete 3-tensor layers as fit inside cap_bytes (no half-pinned layers).
                    std::vector<std::pair<uint64_t, std::size_t>> chosen_t;
                    chosen_t.reserve(sorted_t.size());
                    std::size_t total_need = 0;
                    if (tensors.size() % 3 == 0) {
                        for (std::size_t i = 0; i + 2 < tensors.size(); i += 3) {
                            const std::size_t al0 = (tensors[i].second + 4095u) & ~std::size_t(4095u);
                            const std::size_t al1 = (tensors[i + 1].second + 4095u) & ~std::size_t(4095u);
                            const std::size_t al2 = (tensors[i + 2].second + 4095u) & ~std::size_t(4095u);
                            if (total_need + al0 + al1 + al2 + (2u << 20) > cap_bytes) break;
                            chosen_t.push_back(tensors[i]);
                            chosen_t.push_back(tensors[i + 1]);
                            chosen_t.push_back(tensors[i + 2]);
                            total_need += al0 + al1 + al2;
                        }
                        std::sort(chosen_t.begin(), chosen_t.end());
                    } else {
                        for (const auto& t : sorted_t) {
                            const std::size_t al = (t.second + 4095u) & ~std::size_t(4095u);
                            if (total_need + al + (2u << 20) > cap_bytes) break;
                            chosen_t.push_back(t);
                            total_need += al;
                        }
                    }
                    total_need = (total_need + (2u << 20) - 1u) & ~(std::size_t(2u << 20) - 1u);
                    if (!chosen_t.empty() && total_need > 0) {
                        sorted_t.swap(chosen_t);
                        void* anon = ::mmap(nullptr, total_need, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (anon != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
                            // Avoid MADV_HUGEPAGE by default: Linux defaults transparent_hugepage/defrag=[madvise],
                            // which triggers synchronous multi-minute direct compaction on large multi-tenant Xeon hosts.
                            const char* thp_env = std::getenv("STRATA_HY4_FLASH_PIN_THP");
                            if (thp_env && std::atoi(thp_env) != 0) {
                                (void) ::madvise(anon, total_need, MADV_HUGEPAGE);
                            }
#endif
                            std::vector<ShadowRange> shadows;
                            shadows.reserve(sorted_t.size());
                            std::size_t dst_off = 0;
                            bool src_ok = true;
                            for (const auto& t : sorted_t) {
                                if (!meta_.at(t.first, t.second)) { src_ok = false; break; }
                                shadows.push_back({t.first, t.first + t.second,
                                                   reinterpret_cast<uintptr_t>(anon) + dst_off});
                                dst_off += (t.second + 4095u) & ~std::size_t(4095u);
                            }
                            if (src_ok) {
                                const auto t_anon = std::chrono::steady_clock::now();
                                const double pin_timeout_ms = []() -> double {
                                    if (const char* v = std::getenv("STRATA_HY4_FLASH_PIN_TIMEOUT_MS")) {
                                        const double d = std::atof(v);
                                        if (d > 0.0) return d;
                                    }
                                    return 30000.0;
                                }();
                                const unsigned nthr = std::max(1u, std::min<unsigned>(12u, std::thread::hardware_concurrency()));
                                // Plan 3 R4 + ARCH-19c: interleaved copy + stepped page-lock probing
                                // (512 MiB -> 256 MiB) with total wall-time cap (15s default) and no MADV_HUGEPAGE
                                // compaction stall, preserving fast 100% pinned prefix on workstation & dual-socket hosts.
                                std::size_t step = 512u << 20;
                                std::size_t pinned_end = 0;
                                std::size_t sh_copied = 0;
                                while (pinned_end < total_need) {
                                    const std::size_t len = std::min<std::size_t>(step, total_need - pinned_end);
                                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(anon) + pinned_end;
                                    const uintptr_t p1 = p0 + len;
                                    const auto t_step0 = std::chrono::steady_clock::now();
                                    // Copy only the shadows whose bytes overlap [p0, p1) before registering this chunk!
                                    std::size_t batch_end = sh_copied;
                                    while (batch_end < shadows.size()) {
                                        const auto& sh = shadows[batch_end];
                                        const std::size_t sz = static_cast<std::size_t>(sh.file_end - sh.file_begin);
                                        if (sh.host_ptr >= p1) break;
                                        (void) sz;
                                        ++batch_end;
                                    }
                                    if (batch_end > sh_copied) {
                                        const std::size_t b0 = sh_copied;
                                        const std::size_t b_cnt = batch_end - b0;
                                        const unsigned use_thr = std::min<unsigned>(nthr, static_cast<unsigned>(b_cnt));
                                        std::atomic<std::size_t> next_idx{b0};
                                        std::vector<std::thread> workers;
                                        workers.reserve(use_thr);
                                        for (unsigned wi = 0; wi < use_thr; ++wi) {
                                            workers.emplace_back([&]() {
                                                for (;;) {
                                                    const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                                    if (idx >= batch_end) break;
                                                    const auto& sh = shadows[idx];
                                                    const std::size_t sz = static_cast<std::size_t>(sh.file_end - sh.file_begin);
                                                    const void* src = meta_.at(sh.file_begin, sz);
                                                    std::memcpy(reinterpret_cast<void*>(sh.host_ptr), src, sz);
#if defined(MADV_DONTNEED)
                                                    if (avail_ram < total_need * 2u + (32ull << 30)) {
                                                        const uintptr_t s0 = (reinterpret_cast<uintptr_t>(src) + mask) & ~mask;
                                                        const uintptr_t s1 = (reinterpret_cast<uintptr_t>(src) + sz) & ~mask;
                                                        if (s1 > s0) (void) ::madvise(reinterpret_cast<void*>(s0), s1 - s0, MADV_DONTNEED);
                                                    }
#endif
                                                }
                                            });
                                        }
                                        for (auto& th : workers) th.join();
                                        sh_copied = batch_end;
                                    }
                                    const double pre_reg_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_anon).count();
                                    if (pre_reg_ms >= pin_timeout_ms && pinned_end > 0) {
                                        std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP time-cap stop at %zu/%zu MiB after %.0f ms\n",
                                                     pinned_end >> 20, total_need >> 20, pre_reg_ms);
                                        break;
                                    }
                                    const auto rc = cudaHostRegister(reinterpret_cast<void*>(p0), len, cudaHostRegisterPortable);
                                    if (rc == cudaSuccess) {
                                        registered_expert_ranges_.emplace_back(p0, p1);
                                        pinned_end += len;
                                        const auto now = std::chrono::steady_clock::now();
                                        const double step_ms = std::chrono::duration<double, std::milli>(now - t_step0).count();
                                        const double total_ms = std::chrono::duration<double, std::milli>(now - t_anon).count();
                                        if (step_ms > 2000.0 && step > (256u << 20)) step >>= 1;
                                        if (total_ms >= pin_timeout_ms && pinned_end < total_need) {
                                            std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP time-cap stop at %zu/%zu MiB after %.0f ms\n",
                                                         pinned_end >> 20, total_need >> 20, total_ms);
                                            break;
                                        }
                                    } else {
                                        (void) cudaGetLastError();
                                        if (step > (256u << 20)) {
                                            step >>= 1;
                                        } else {
                                            std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP stepped stop at %zu/%zu MiB: %s\n",
                                                         pinned_end >> 20, total_need >> 20, cudaGetErrorString(rc));
                                            break;
                                        }
                                    }
                                }
                                if (pinned_end > 0) {
                                    const uintptr_t limit_addr = reinterpret_cast<uintptr_t>(anon) + pinned_end;
                                    std::vector<ShadowRange> kept;
                                    kept.reserve(shadows.size());
                                    for (const auto& sh : shadows) {
                                        const std::size_t sz = static_cast<std::size_t>(sh.file_end - sh.file_begin);
                                        if (sh.host_ptr + sz <= limit_addr) kept.push_back(sh);
                                    }
                                    anon_pinned_base_ = anon;
                                    anon_pinned_bytes_ = total_need;
                                    total_pin_tensors_ = tensors.size();
                                    pinned_shadows_.swap(kept);
                                    const double ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_anon).count();
                                    std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP anon_shadow stepped ranges=%zu tensors=%zu/%zu pinned_mib=%zu ms=%.1f\n",
                                                 registered_expert_ranges_.size(), pinned_shadows_.size(),
                                                 tensors.size(), pinned_end >> 20, ms);
                                    return true;
                                }
                            }
                            ::munmap(anon, total_need);
                        }
                    }
                }
                std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP failed: %s; bytes=%zu registered=%zu; falling back to staged copies\n",
                             cudaGetErrorString(status), std::size_t(range.second - range.first), registered_expert_ranges_.size());
                return false;
            }
            registered_expert_ranges_.push_back(range);
            bytes += range.second - range.first;
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP registered ranges=%zu bytes=%zu ms=%.3f readonly=1\n",
            registered_expert_ranges_.size(), bytes, ms);
        return true;
#elif defined(_WIN32)
        // D2: Windows stepped page-locking (VirtualAlloc + cudaHostRegister), layer-interleaved /
        // hottest-first and bounded by Windows pin ceiling (~min(avail - 12 GiB, 29 GiB)) so
        // Windows avoids staged-fallback triple RAM copy without starving the OS!
        if (tensors.empty()) return false;
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return false;
        const uint64_t avail_ram = static_cast<uint64_t>(ms.ullAvailPhys);
        const uint64_t win_floor = (12ull << 30);
        if (avail_ram <= win_floor + (512ull << 20)) return false;
        uint64_t win_max_pin = (29ull << 30);
        if (const char* wpe = std::getenv("STRATA_HY4_FLASH_WIN_PIN_MAX_GIB")) {
            const double gv = std::atof(wpe);
            if (gv <= 0.0) return false;
            win_max_pin = static_cast<uint64_t>(gv * double(1ull << 30));
        }
        const std::size_t cap_bytes = static_cast<std::size_t>(
            std::min<uint64_t>({avail_ram - win_floor, win_max_pin, static_cast<uint64_t>(max_pin_bytes)}));
        if (cap_bytes < (128u << 20)) return false;

        std::vector<std::pair<uint64_t, std::size_t>> ordered = tensors;
        // Spread tensors evenly across layers when partial pinning is required (round-robin stride 3 for gate/up/down).
        const auto t_win0 = std::chrono::steady_clock::now();
        const double pin_timeout_ms = []() -> double {
            const char* v = std::getenv("STRATA_HY4_FLASH_PIN_TIMEOUT_MS");
            return v ? std::max(1000.0, std::atof(v)) : 20000.0;
        }();
        std::size_t step = 512u << 20;
        std::size_t total_pinned = 0;
        std::size_t t_idx = 0;
        std::vector<ShadowRange> kept;
        kept.reserve(ordered.size());
        constexpr std::size_t kAlign = 4096u;
        while (t_idx < ordered.size() && total_pinned < cap_bytes) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_win0).count();
            if (elapsed_ms >= pin_timeout_ms && total_pinned > 0) break;
            const std::size_t rem_cap = cap_bytes - total_pinned;
            std::size_t chunk_lim = std::min(step, rem_cap);
            if (chunk_lim < (128u << 20) && total_pinned > 0) break;
            // Pack as many whole tensors as fit into this stepped VirtualAlloc chunk.
            std::size_t pack_bytes = 0;
            std::size_t end_idx = t_idx;
            while (end_idx < ordered.size()) {
                const std::size_t sz = (ordered[end_idx].second + kAlign - 1u) & ~(kAlign - 1u);
                if (sz == 0) { ++end_idx; continue; }
                if (pack_bytes > 0 && pack_bytes + sz > chunk_lim) break;
                if (pack_bytes == 0 && sz > rem_cap) break;
                pack_bytes += sz;
                ++end_idx;
            }
            if (pack_bytes == 0) break;
            void* blk_mem = VirtualAlloc(nullptr, pack_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (blk_mem == nullptr) {
                if (step > (128u << 20)) { step >>= 1; continue; }
                break;
            }
            std::size_t off = 0;
            std::vector<ShadowRange> batch;
            batch.reserve(end_idx - t_idx);
            for (std::size_t i = t_idx; i < end_idx; ++i) {
                const std::size_t raw_sz = ordered[i].second;
                if (raw_sz == 0) continue;
                const void* src = meta_.at(ordered[i].first, raw_sz);
                if (src != nullptr) {
                    std::memcpy(static_cast<char*>(blk_mem) + off, src, raw_sz);
                } else {
                    (void) meta_.read_at(ordered[i].first, static_cast<char*>(blk_mem) + off, raw_sz);
                }
                batch.push_back(ShadowRange{ordered[i].first, ordered[i].first + raw_sz,
                                            reinterpret_cast<uintptr_t>(blk_mem) + off});
                off += (raw_sz + kAlign - 1u) & ~(kAlign - 1u);
            }
            const cudaError_t rc = cudaHostRegister(blk_mem, pack_bytes, cudaHostRegisterPortable);
            if (rc != cudaSuccess) {
                (void) cudaGetLastError();
                (void) VirtualFree(blk_mem, 0, MEM_RELEASE);
                if (step > (128u << 20)) { step >>= 1; continue; }
                std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP win_stepped stop at %zu MiB: %s\n",
                             total_pinned >> 20, cudaGetErrorString(rc));
                break;
            }
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(blk_mem);
            registered_expert_ranges_.emplace_back(p0, p0 + pack_bytes);
            win_pinned_allocs_.push_back(blk_mem);
            kept.insert(kept.end(), batch.begin(), batch.end());
            total_pinned += pack_bytes;
            t_idx = end_idx;
        }
        if (total_pinned > 0) {
            std::sort(kept.begin(), kept.end(), [](const ShadowRange& a, const ShadowRange& b) {
                return a.file_begin < b.file_begin;
            });
            std::sort(registered_expert_ranges_.begin(), registered_expert_ranges_.end());
            pinned_shadows_.swap(kept);
            total_pin_tensors_ = tensors.size();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_win0).count();
            std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP win_stepped ranges=%zu tensors=%zu/%zu pinned_mib=%zu ms=%.1f\n",
                         registered_expert_ranges_.size(), pinned_shadows_.size(),
                         tensors.size(), total_pinned >> 20, ms);
            return true;
        }
        return false;
#else
        (void) tensors;
        (void) max_pin_bytes;
        return false;
#endif
    }
    bool expert_pin_attempted() const { return expert_pin_attempted_; }
    bool expert_pin_ready() const { return !registered_expert_ranges_.empty(); }
    bool expert_pin_partial() const {
        return !pinned_shadows_.empty() && total_pin_tensors_ > 0 && pinned_shadows_.size() < total_pin_tensors_;
    }
    bool is_pinned_ptr(const void* src, std::size_t bytes) const {
        if (registered_expert_ranges_.empty() || !src || !bytes) return false;
        const auto addr = reinterpret_cast<uintptr_t>(src);
        const auto end = addr + bytes;
        if (end < addr) return false;
        auto it = std::upper_bound(registered_expert_ranges_.begin(), registered_expert_ranges_.end(),
            addr, [](uintptr_t p, const auto& range) { return p < range.second; });
        if (it == registered_expert_ranges_.end() || addr < it->first) return false;
        uintptr_t covered = it->second;
        while (covered < end) {
            ++it;
            if (it == registered_expert_ranges_.end() || it->first > covered) return false;
            covered = std::max(covered, it->second);
        }
        return true;
    }

    // CUDA validates the source extent against one registration per copy.
    size_t expert_copy_span(const void* src, size_t bytes) const {
        const auto addr = reinterpret_cast<uintptr_t>(src);
        const auto it = std::upper_bound(registered_expert_ranges_.begin(), registered_expert_ranges_.end(),
            addr, [](uintptr_t p, const auto& range) { return p < range.second; });
        if (it == registered_expert_ranges_.end()) return bytes;
        const auto boundary = addr < it->first ? it->first : it->second;
        return std::min<size_t>(bytes, boundary - addr);
    }

    cudaError_t copy_expert_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) const {
        auto* to = static_cast<char*>(dst);
        const auto* from = static_cast<const char*>(src);
        while (bytes) {
            const auto n = expert_copy_span(from, bytes);
            const auto rc = cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) return rc;
            to += n; from += n; bytes -= n;
        }
        return cudaSuccess;
    }

    cudaError_t copy_expert_rows_async(char* dst, size_t pitch, const char* src,
                                      size_t width, size_t rows, cudaStream_t stream) const {
        if (pitch == width) return copy_expert_async(dst, src, width * rows, stream);
        while (rows) {
            const size_t whole = expert_copy_span(src, width * rows) / width;
            const size_t n = std::max<size_t>(1, whole);
            const auto rc = whole ? cudaMemcpy2DAsync(dst, pitch, src, width, width, n, cudaMemcpyHostToDevice, stream)
                                  : copy_expert_async(dst, src, width, stream);
            if (rc != cudaSuccess) return rc;
            dst += pitch * n; src += width * n; rows -= n;
        }
        return cudaSuccess;
    }

    const strata::TensorInfo* info(const std::string& name) const { return meta_.info(name); }

    /// Enable load-time BF16 -> Q8_0 dense trunk compression (saves ~2.6 GiB VRAM on IQ2_CH/IQ2_AH
    /// while strictly preserving FP32/BF16-critical modules per Transformers PR #50903).
    void set_dense_q8(bool on) { dense_q8_ = on; }
    /// C2: Optional load-time BF16 -> Q8_0 quantization of `output.weight` on <= 16.5 GiB GPUs.
    void set_dense_output_q8(bool on) { dense_output_q8_ = on; }
    /// C2: Optional host-pinned zero-copy `token_embd.weight` on partial-VRAM <= 32.5 GiB GPUs.
    void set_host_pin_embd(bool on) { host_pin_embd_ = on; }
    bool host_pin_embd_active() const noexcept { return host_embd_dev_ != nullptr; }

    bool should_quantize_dense_bf16(const std::string& name, const strata::TensorInfo& t) const {
        if ((int) t.type != 30) return false;
        if (t.shape.size() < 2 || t.shape[0] < 32 || (t.shape[0] % 32) != 0) return false;
        // Strict FP32/BF16 preservation list: Engram table, router, iHC, sinks, key_compressor, MTP.
        // C2: output.weight allowed ONLY when explicitly enabled for tight <= 16.5 GiB GPUs and not --lm-head-bf16.
        if (name == "output.weight") return dense_output_q8_;
        if (name == "per_layer_token_embd.weight")
            return false;
        if (name.rfind("blk.42.", 0) == 0) return false;
        if (name.find("ffn_gate_inp") != std::string::npos || name.find("exp_probs_b") != std::string::npos ||
            name.find("hc_") != std::string::npos || name.find("sinks") != std::string::npos ||
            name.find("indexer_compressor_") != std::string::npos || name.find("indexer.proj") != std::string::npos ||
            name.find("_exps.weight") != std::string::npos)
            return false;
        return true;
    }

    static bool is_q8_pack_candidate(const std::string& name, const strata::TensorInfo& t, int etype) {
        if (etype != 8 || t.shape.size() < 2 || (t.shape[0] % 256) != 0) return false;
        // Pack only trunk linear projections dispatched through mat_apply / own::mmvq (never token_embd,
        // output.weight, attn_k_b/v_b, hc_*_fn, or indexer weights which may use direct dequant_f32).
        return name.find("attn_q_a.weight") != std::string::npos ||
               name.find("attn_q_b.weight") != std::string::npos ||
               name.find("attn_kv_a_mqa.weight") != std::string::npos ||
               name.find("attn_gate.weight") != std::string::npos ||
               name.find("attn_output.weight") != std::string::npos ||
               name.find("ffn_gate.weight") != std::string::npos ||
               name.find("ffn_up.weight") != std::string::npos ||
               name.find("ffn_down.weight") != std::string::npos ||
               name.find("ffn_gate_shexp.weight") != std::string::npos ||
               name.find("ffn_up_shexp.weight") != std::string::npos ||
               name.find("ffn_down_shexp.weight") != std::string::npos ||
               name.find("ffn_routed_down.weight") != std::string::npos ||
               name.find("ffn_routed_up.weight") != std::string::npos;
    }

    static bool upload_bf16_as_q8_0_gpu(Gguf& self, uint64_t file_offset, std::size_t src_bytes, uint8_t* dst_dev,
                                        std::vector<uint8_t>& host_buf, Buf& dev_stage,
                                        bool dst_is_host_mapped = false) {
        constexpr std::size_t kStage = (16u << 20);
        const std::size_t chunk_bf16 = (kStage / 64) * 64;
        if (host_buf.size() < chunk_bf16) host_buf.resize(chunk_bf16);
        if (dev_stage.p == nullptr) dev_stage = Buf(chunk_bf16);
        if (dev_stage.p == nullptr) return false;
        Buf dev_q8_out;
        if (dst_is_host_mapped) {
            dev_q8_out = Buf((chunk_bf16 / 64) * 34);
            if (dev_q8_out.p == nullptr) return false;
        }
        std::size_t off = 0, dst_off = 0;
        while (off < src_bytes) {
            const std::size_t n = std::min(chunk_bf16, src_bytes - off);
            if (!self.read_at(file_offset + off, host_buf.data(), n)) return false;
            if (cudaMemcpy(dev_stage.p, host_buf.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            const std::size_t nb = n / 64;
            const unsigned grid = (unsigned) ((nb + 255) / 256);
            if (dst_is_host_mapped) {
                quantize_bf16_to_q8_0_k<<<grid, 256>>>(static_cast<const uint16_t*>(dev_stage.p),
                                                       static_cast<uint8_t*>(dev_q8_out.p), nb);
                if (cudaGetLastError() != cudaSuccess) return false;
                if (cudaMemcpy(dst_dev + dst_off, dev_q8_out.p, nb * 34, cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
            } else {
                quantize_bf16_to_q8_0_k<<<grid, 256>>>(static_cast<const uint16_t*>(dev_stage.p), dst_dev + dst_off, nb);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            off += n;
            dst_off += nb * 34;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    std::size_t dense_effective_bytes(const std::string& name, const strata::TensorInfo& t, int* eff_type = nullptr) const {
        if (dense_q8_ && should_quantize_dense_bf16(name, t)) {
            if (eff_type) *eff_type = 8;
            const std::size_t elems = (std::size_t) (hy4_tensor_payload_bytes(t) / 2);
            return (elems / 32) * 34;
        }
        if (eff_type) *eff_type = (int) t.type;
        return (std::size_t) hy4_tensor_payload_bytes(t);
    }

    int dense_type(const std::string& name) const {
        const auto it = dense_types_.find(name);
        if (it != dense_types_.end()) return it->second;
        const TensorInfo* t = info(name);
        return t ? (int) t->type : 0;
    }

    /// Estimate total device bytes needed for GPU 0 dense trunk weights (respecting dense_q8_ and PeerDenseTP offload).
    std::size_t estimate_dense_bytes(int n_blocks, bool skip_lm_w = false, bool skip_attn_w = false) const {
        static const char* const top[] = {
            "output.weight", "output_hc_base.weight", "output_hc_fn.weight",
            "output_hc_scale.weight", "output_norm.weight", "token_embd.weight"
        };
        static const char* const suffixes[] = {
            "attn_gate.weight", "attn_k_b.weight", "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight", "attn_norm.weight", "attn_output.weight",
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_sinks.weight", "attn_v_b.weight", "engram_gate.weight",
            "engram_hc_scale.weight", "engram_kv.weight", "engram_kv_b.weight",
            "engram_lookup_norm.weight", "engram_pre_gamma.weight",
            "exp_probs_b.bias", "ffn_down.weight", "ffn_down_shexp.weight",
            "ffn_gate.weight", "ffn_gate_inp.weight", "ffn_gate_shexp.weight",
            "ffn_norm.weight", "ffn_routed_down.weight", "ffn_routed_up.weight",
            "ffn_up.weight", "ffn_up_shexp.weight", "hc_attn_base.weight",
            "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_ffn_base.weight",
            "hc_ffn_fn.weight", "hc_ffn_scale.weight", "indexer.attn_k.weight",
            "indexer.attn_q_b.weight", "indexer.k_norm.weight", "indexer.proj.weight",
            "indexer_compressor_ape.weight", "indexer_compressor_gate.weight",
            "indexer_compressor_norm.weight", "indexer_compressor_value.weight",
            "post_attention_norm.weight", "post_ffw_norm.weight"
        };
        std::size_t bytes = 0;
        for (const char* name : top) {
            if (skip_lm_w && std::strcmp(name, "output.weight") == 0) continue;
            if (host_pin_embd_ && std::strcmp(name, "token_embd.weight") == 0) continue;
            if (const TensorInfo* t = info(name)) bytes += dense_effective_bytes(name, *t);
        }
        for (int il = 0; il < n_blocks; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            for (const char* sfx : suffixes) {
                if (skip_attn_w && (std::strcmp(sfx, "attn_gate.weight") == 0 ||
                                    std::strcmp(sfx, "attn_output.weight") == 0))
                    continue;
                const std::string nm = pfx + sfx;
                if (const TensorInfo* t = info(nm)) bytes += dense_effective_bytes(nm, *t);
            }
        }
        // Dense arena packs every tensor contiguously (no per-tensor allocator fragmentation); keep a
        // compact 64 MiB alignment cushion when dense_arena is active, falling back to +10% if disabled.
        const char* da_est = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA");
        const bool da_est_on = (da_est == nullptr || std::atoi(da_est) != 0);
        return da_est_on ? (bytes + (std::size_t(64) << 20)) : (bytes + (bytes / 10));
    }

    // Default-off owner for the exact native tensor bytes, never a dequantized copy.
    bool dense_arena_ready() const { return dense_arena_.p != nullptr; }
    const void* dense_arena_ptr() const { return dense_arena_.p; }
    std::size_t dense_arena_bytes() const { return dense_arena_bytes_; }
    bool dense_arena_failed() const { return dense_arena_failed_; }
    void dense_take_check(const std::string& name) {
        static const int fail_at = [] {
            const char* v=std::getenv("STRATA_HY4_FLASH_DENSE_ARENA_FAIL_TAKE");
            return v ? std::atoi(v) : 0;
        }();
        if (fail_at > 0 && name == "blk.20.ffn_routed_up.weight" && ++dense_take_count_ == fail_at) {
            dense_arena_failed_=true;
            throw DenseArenaError("dense arena injected take failure");
        }
    }
    bool prepare_dense_arena(const std::vector<std::string>& names, std::string& err) {
        if (dense_arena_ready()) return true;
        const auto start = std::chrono::steady_clock::now();
        std::unordered_map<std::string, std::size_t> offsets;
        std::unordered_map<std::string, std::size_t> guards;
        std::unordered_map<std::string, int> types;
        std::size_t total = 0, payload = 0, guard_total = 0;
        std::size_t q8_count = 0, q8_bf16_bytes = 0, q8_out_bytes = 0;
        bool pin_embd_selected = false;
        int pin_embd_type = 0;
        std::size_t pin_embd_bytes = 0;
        for (const auto& name : names) {
            if (offsets.find(name) != offsets.end()) continue;
            const TensorInfo* t = info(name);
            if (!t) continue; // Preserve the existing absent-name negative cache.
            int etype = (int) t->type;
            const uint64_t raw = dense_effective_bytes(name, *t, &etype);
            if (host_pin_embd_ && name == "token_embd.weight" && raw > 0) {
                pin_embd_selected = true;
                pin_embd_type = etype;
                pin_embd_bytes = static_cast<std::size_t>(raw);
                types.emplace(name, etype);
                continue;
            }
            const std::size_t max = std::numeric_limits<std::size_t>::max();
            if (raw > max || total > max - 255 || payload > max - (std::size_t) raw) {
                err = "dense arena size overflow"; return false;
            }
            total = (total + 255) & ~(std::size_t) 255;
            if ((std::size_t) raw > max - total) { err = "dense arena size overflow"; return false; }
            offsets.emplace(name, total); types.emplace(name, etype);
            total += (std::size_t) raw; payload += (std::size_t) raw;
            if (etype == 8 && (int) t->type == 30) {
                ++q8_count;
                q8_bf16_bytes += (std::size_t) hy4_tensor_payload_bytes(*t);
                q8_out_bytes += (std::size_t) raw;
            }
            // MMQ may load the final partial K tile beyond the last tensor row. Its padded
            // activation is zero, but a neighbouring tensor's NaN scale is NOT safe (NaN*0).
            // Match the existing MMQ allocator contract for every supported tensor/type.
            std::size_t guard = 0;
            if (!t->shape.empty() && t->shape[0] <= (uint64_t)std::numeric_limits<int64_t>::max())
                guard = strata::hy4_flash::pgemm::overread_bytes(etype,(int64_t)t->shape[0]);
            if (guard > max-total || guard > max-guard_total) {
                err="dense arena MMQ guard overflow";return false;
            }
            guards.emplace(name,guard);total+=guard;guard_total+=guard;
        }
        if (total == 0) { err = "dense arena: no tensors"; return false; }
        if (total > std::numeric_limits<std::size_t>::max() - 255) {
            err = "dense arena final alignment overflow"; return false;
        }
        total = (total + 255) & ~(std::size_t) 255;
        std::size_t before=0, device_total=0, after=0;
        strata::hy4_flash::own::mem_info(&before, &device_total);
        Buf candidate(total);
        if (!candidate.p) { err = "dense arena allocation failed: " + std::to_string(total); return false; }
        strata::hy4_flash::own::mem_info(&after, &device_total);
        const char* inject = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA_FAIL_STAGE");
        const int fail_stage = inject ? std::atoi(inject) : 0;
        auto fail = [&](const char* why) {
            err = why;
            const cudaError_t rc = cudaFree(candidate.release());
            std::fprintf(stderr, "HY4_FLASH_DENSE_ARENA rollback bytes=%zu rc=%d\n", total, (int)rc);
            return false;
        };
        if (fail_stage == 1) return fail("dense arena injected failure after allocation");
        // Plan 3 S6: 8-thread parallel dense-first upload so startup hits NVMe QD=8 instead of 1-thread serial reads.
        // Pre-read plain (non-BF16->Q8) dense tensors in 8-tensor concurrent batches into host buffers, then H2D copy.
        std::vector<std::string> valid_names;
        valid_names.reserve(offsets.size());
        for (const auto& name : names) {
            if (offsets.find(name) != offsets.end()) valid_names.push_back(name);
        }
        const int dense_threads = [&]() {
            if (const char* v = std::getenv("STRATA_HY4_FLASH_DENSE_THREADS")) {
                const int n = std::atoi(v);
                return n >= 1 && n <= 16 ? n : 8;
            }
            return 8;
        }();
        std::vector<uint8_t> read_buffer;
        Buf gpu_q8_stage;
        std::size_t copied = 0;
        const std::size_t kParCap = 32u << 20;  // per-tensor cap for parallel pre-read (larger tensors stream chunked)
        for (std::size_t idx = 0; idx < valid_names.size();) {
            // Collect a batch of up to `dense_threads` plain <=32 MiB tensors to pre-read concurrently.
            std::vector<std::size_t> batch;
            batch.reserve(static_cast<std::size_t>(dense_threads));
            while (idx < valid_names.size() && (int)batch.size() < dense_threads) {
                const std::string& nm = valid_names[idx];
                const TensorInfo* t = info(nm);
                const int etype = types.at(nm);
                const std::size_t src_bytes = (std::size_t) hy4_tensor_payload_bytes(*t);
                if ((etype == 8 && (int) t->type == 30) || src_bytes > kParCap || dense_threads <= 1) {
                    if (batch.empty()) { batch.push_back(idx++); }
                    break;
                }
                batch.push_back(idx++);
            }
            if (batch.size() > 1) {
                std::vector<std::vector<uint8_t>> bufs(batch.size());
                std::atomic<bool> read_bad{false};
                std::vector<std::thread> workers;
                workers.reserve(batch.size());
                for (std::size_t bi = 0; bi < batch.size(); ++bi) {
                    const std::string& nm = valid_names[batch[bi]];
                    const TensorInfo* t = info(nm);
                    const std::size_t src_bytes = (std::size_t) hy4_tensor_payload_bytes(*t);
                    const uint64_t file_offset = data_start() + t->offset;
                    bufs[bi].resize(src_bytes);
                    workers.emplace_back([&, bi, file_offset, src_bytes]() {
                        if (!read_at(file_offset, bufs[bi].data(), src_bytes))
                            read_bad.store(true, std::memory_order_relaxed);
                    });
                }
                for (auto& wth : workers) wth.join();
                if (read_bad.load(std::memory_order_relaxed)) return fail("dense arena parallel tensor read failed");
                for (std::size_t bi = 0; bi < batch.size(); ++bi) {
                    const std::string& name = valid_names[batch[bi]];
                    const TensorInfo* t = info(name);
                    const std::size_t dst_bytes = dense_effective_bytes(name, *t);
                    auto* dst = static_cast<uint8_t*>(candidate.p) + offsets.at(name);
                    const cudaError_t rc = cudaMemcpy(dst, bufs[bi].data(), bufs[bi].size(), cudaMemcpyHostToDevice);
                    if (rc != cudaSuccess) {
                        std::fprintf(stderr,"HY4_FLASH_DENSE_ARENA upload_error tensor=%s offset=0 bytes=%zu error=%s\n",
                                     name.c_str(), bufs[bi].size(), cudaGetErrorString(rc));
                        return fail("dense arena tensor upload failed");
                    }
                    const std::size_t guard = guards.at(name);
                    if (guard != 0) {
                        const cudaError_t grc = cudaMemset(dst + dst_bytes, 0, guard);
                        if (grc != cudaSuccess) return fail("dense arena MMQ guard initialization failed");
                    }
                    if (++copied == 1 && fail_stage == 2) return fail("dense arena injected failure after first tensor");
                }
            } else {
                const std::string& name = valid_names[batch[0]];
                const TensorInfo* t = info(name);
                const int etype = types.at(name);
                const std::size_t src_bytes = (std::size_t) hy4_tensor_payload_bytes(*t);
                const std::size_t dst_bytes = dense_effective_bytes(name, *t);
                const uint64_t file_offset = data_start() + t->offset;
                if (file_offset < data_start()) return fail("dense arena GGUF offset overflow");
                auto* dst = static_cast<uint8_t*>(candidate.p) + offsets.at(name);
                if (read_buffer.empty()) read_buffer.resize(16u << 20);
                if (etype == 8 && (int) t->type == 30) {
                    if (!upload_bf16_as_q8_0_gpu(*this, file_offset, src_bytes, dst, read_buffer, gpu_q8_stage))
                        return fail("dense arena Q8_0 tensor upload failed");
                } else {
                    for (std::size_t off = 0; off < src_bytes;) {
                        const std::size_t n = std::min(read_buffer.size(), src_bytes - off);
                        if (!read_at(file_offset + off, read_buffer.data(), n))
                            return fail("dense arena tensor read failed");
                        const cudaError_t rc = cudaMemcpy(dst + off, read_buffer.data(), n, cudaMemcpyHostToDevice);
                        if (rc != cudaSuccess) {
                            std::fprintf(stderr,"HY4_FLASH_DENSE_ARENA upload_error tensor=%s offset=%zu bytes=%zu error=%s\n",
                                         name.c_str(),off,n,cudaGetErrorString(rc));
                            return fail("dense arena tensor upload failed");
                        }
                        off += n;
                    }
                }
                const std::size_t guard = guards.at(name);
                if (guard != 0) {
                    const cudaError_t rc = cudaMemset(dst+dst_bytes,0,guard);
                    if (rc != cudaSuccess) {
                        std::fprintf(stderr,"HY4_FLASH_DENSE_ARENA guard_error tensor=%s bytes=%zu error=%s\n",
                                     name.c_str(),guard,cudaGetErrorString(rc));
                        return fail("dense arena MMQ guard initialization failed");
                    }
                    std::fprintf(stderr,"HY4_FLASH_DENSE_ARENA_GUARD tensor=%s bytes=%zu\n",name.c_str(),guard);
                }
                if (++copied == 1 && fail_stage == 2) return fail("dense arena injected failure after first tensor");
            }
        }
        if (fail_stage == 3) return fail("dense arena injected failure before publication");
        // C2: Host-pinned zero-copy token_embd.weight (reclaims +375..708 MiB VRAM on <= 32.5 GiB GPUs,
        // 100% CUDA-graph safe via cudaHostGetDevicePointer!).
        if (pin_embd_selected) {
            const TensorInfo* te_info = info("token_embd.weight");
            void* hp = nullptr;
            void* dp = nullptr;
            const unsigned flags = strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped);
            bool ok_pin = te_info && cudaHostAlloc(&hp, pin_embd_bytes, flags) == cudaSuccess &&
                          cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess;
            if (ok_pin) {
                const uint64_t foff = data_start() + te_info->offset;
                const std::size_t src_b = (std::size_t) hy4_tensor_payload_bytes(*te_info);
                if (pin_embd_type == 8 && (int) te_info->type == 30) {
                    // Quantize on GPU into fast VRAM staging + burst D2H DMA (~18 ms vs 16.5 s uncoalesced PCIe writes!).
                    ok_pin = upload_bf16_as_q8_0_gpu(*this, foff, src_b, static_cast<uint8_t*>(hp),
                                                    read_buffer, gpu_q8_stage, /*dst_is_host_mapped=*/true);
                } else {
                    ok_pin = read_at(foff, hp, src_b);
                }
            }
            if (ok_pin) {
                host_embd_ptr_ = hp;
                host_embd_dev_ = dp;
                g_v3_host_pin_embd.store(1, std::memory_order_relaxed);
                std::fprintf(stderr, "HY4_FLASH_HOST_PIN_EMBD active=1 type=%d saved_mib=%.1f\n",
                             pin_embd_type, pin_embd_bytes / 1048576.0);
            } else {
                if (hp) cudaFreeHost(hp);
                cudaGetLastError();
                return fail("dense arena host-pinned token_embd failed");
            }
        }
        // ARCH-5: Load-time 16-byte aligned DenseQ8Packed (co-located DenseQ8Block256, 0 B extra VRAM!)
        // Enabled on architectures where prompt_gemm does not need raw type-8 INT8 TC (e.g. Blackwell sm_120).
        const ArchTuning at_pack = detect_arch_tuning(own::engine_device());
        const bool want_q8_pack = [&]() {
            if (const char* v = std::getenv("STRATA_HY4_FLASH_DENSE_Q8_PACKED")) return std::atoi(v) != 0;
            return !at_pack.allow_dense_q8_int8_tc && at_pack.cc >= 80;
        }();
        std::size_t q8_packed_cnt = 0;
        if (want_q8_pack) {
            Buf pack_tmp;
            std::size_t pack_tmp_cap = 0;
            for (const auto& name : valid_names) {
                const TensorInfo* t = info(name);
                if (!t) continue;
                auto it_ty = types.find(name);
                if (it_ty == types.end() || !is_q8_pack_candidate(name, *t, it_ty->second)) continue;
                const int n_in = static_cast<int>(t->shape[0]);
                const int n_out = static_cast<int>(t->shape[1]);
                const std::size_t b = own::dense_q8_packed_total_bytes(n_in, n_out);
                if (b != dense_effective_bytes(name, *t)) continue;
                if (pack_tmp_cap < b) {
                    pack_tmp.reset();
                    pack_tmp = Buf(b);
                    pack_tmp_cap = pack_tmp.p ? b : 0;
                }
                if (!pack_tmp.p) break;
                void* dst_p = static_cast<uint8_t*>(candidate.p) + offsets.at(name);
                if (cudaMemcpy(pack_tmp.p, dst_p, b, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                    own::dense_pack_q8_0_gpu(pack_tmp.p, own::make_dense_q8_packed(dst_p, n_in, n_out), nullptr)) {
                    it_ty->second = own::kTypeQ8_0_Packed;
                    ++q8_packed_cnt;
                }
            }
            if (q8_packed_cnt > 0) {
                g_v3_q8_packed_tensors.store(q8_packed_cnt, std::memory_order_relaxed);
                std::fprintf(stderr, "HY4_FLASH_DENSE_Q8_PACKED tensors=%zu (16B LDG.128, 0 B extra VRAM)\n",
                             q8_packed_cnt);
            }
        }
        if (auto it_out = types.find("output.weight");
            it_out != types.end() && it_out->second == 8) {
            const TensorInfo* ot = info("output.weight");
            if (ot && (int)ot->type == 30) g_v3_output_q8.store(1, std::memory_order_relaxed);
        }
        if (cudaStreamSynchronize(0) != cudaSuccess) return fail("dense arena sync failed");
        // Publish only after every synchronous upload succeeded. No Slot yet contains an arena pointer.
        dense_offsets_.swap(offsets);
        dense_types_.swap(types);
        dense_arena_bytes_ = total;
        dense_arena_ = std::move(candidate);
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr, "HY4_FLASH_DENSE_ARENA tensors=%zu payload=%zu allocated=%zu guard_bytes=%zu physical_delta=%zu init_ms=%.3f\n",
                     dense_offsets_.size(), payload, total, guard_total, before >= after ? before-after : 0, ms);
        if (q8_count > 0)
            std::fprintf(stderr, "HY4_FLASH_DENSE_Q8 enabled=1 tensors=%zu bf16_mib=%.1f q8_mib=%.1f saved_mib=%.1f\n",
                         q8_count, q8_bf16_bytes / 1048576.0, q8_out_bytes / 1048576.0,
                         (q8_bf16_bytes - q8_out_bytes) / 1048576.0);
        return true;
    }
    void* dense_pointer(const std::string& name) const {
        if (host_embd_dev_ != nullptr && name == "token_embd.weight") return host_embd_dev_;
        const auto it = dense_offsets_.find(name);
        if (it == dense_offsets_.end()) {
            if (info(name)) {
                dense_arena_failed_=true;
                throw DenseArenaError("dense arena enumeration missed existing tensor: " + name);
            }
            return nullptr;
        }
        return static_cast<uint8_t*>(dense_arena_.p) + it->second;
    }

    /// Upload `name`; an empty Buf when it is absent or does not fit.
    Buf upload(const std::string& name, int* type = nullptr, std::vector<int64_t>* shape = nullptr, std::size_t* uploaded_bytes = nullptr) {
        const strata::TensorInfo* t = info(name);
        if (t == nullptr) return Buf();
        int etype = (int) t->type;
        const std::size_t src_bytes = (std::size_t) hy4_tensor_payload_bytes(*t);
        const std::size_t dst_bytes = dense_effective_bytes(name, *t, &etype);
        Buf b(dst_bytes);
        if (b.p == nullptr) return Buf();
        if (chunk_.empty()) chunk_.resize(16u << 20);
        if (etype == 8 && (int) t->type == 30) {
            if (!upload_bf16_as_q8_0_gpu(*this, data_start() + t->offset, src_bytes,
                                         static_cast<uint8_t*>(b.p), chunk_, q8_dev_stage_))
                return Buf();
            ++dense_q8_uploaded_;
            dense_q8_bf16_bytes_ += src_bytes;
            dense_q8_bytes_ += dst_bytes;
        } else {
            std::size_t at = 0;
            while (at < src_bytes) {
                const std::size_t want = std::min(chunk_.size(), src_bytes - at);
                if (!read_at(data_start() + t->offset + at, chunk_.data(), want)) return Buf();
                if (cudaMemcpy(static_cast<char*>(b.p) + at, chunk_.data(), want, cudaMemcpyHostToDevice) !=
                    cudaSuccess)
                    return Buf();
                at += want;
            }
        }
        if (cudaStreamSynchronize(0) != cudaSuccess) return Buf();
        if (type) *type = etype;
        if (uploaded_bytes) *uploaded_bytes = dst_bytes;
        if (shape) {
            shape->clear();
            for (uint64_t d : t->shape) shape->push_back((int64_t) d);
        }
        return b;
    }

    void report_dense_q8_summary() {
        q8_dev_stage_.reset();
        if (!dense_q8_reported_ && dense_q8_uploaded_ > 0) {
            dense_q8_reported_ = true;
            std::fprintf(stderr, "HY4_FLASH_DENSE_Q8 enabled=1 tensors=%zu bf16_mib=%.1f q8_mib=%.1f saved_mib=%.1f\n",
                         dense_q8_uploaded_, dense_q8_bf16_bytes_ / 1048576.0, dense_q8_bytes_ / 1048576.0,
                         (dense_q8_bf16_bytes_ - dense_q8_bytes_) / 1048576.0);
        }
    }

    /// Raw bytes at an offset, usable from several threads at once - which `read_at` is not, because the
    /// seek and the read are two calls on one shared descriptor.
    bool pread_at(uint64_t file_offset, void* dst, std::size_t bytes) const {
        return meta_.pread_at(file_offset, dst, bytes);
    }

    /// Raw bytes of a slice, for the Engram table's rows.
    bool read_at(uint64_t file_offset, void* dst, std::size_t bytes) {
        return meta_.read_at(file_offset, dst, bytes);
    }
    uint64_t data_start() const { return meta_.data_start(); }
    bool physical(uint64_t offset, std::size_t bytes, std::string& path, uint64_t& file_offset) const {
        return meta_.physical(offset, bytes, path, file_offset);
    }

private:
    mutable bool dense_arena_failed_ = false;
    bool dense_q8_ = false;
    bool dense_output_q8_ = false;
    bool host_pin_embd_ = false;
    void* host_embd_ptr_ = nullptr;
    void* host_embd_dev_ = nullptr;
    bool dense_q8_reported_ = false;
    std::size_t dense_q8_uploaded_ = 0, dense_q8_bf16_bytes_ = 0, dense_q8_bytes_ = 0;
    int dense_take_count_ = 0;
    Buf dense_arena_;
    std::size_t dense_arena_bytes_ = 0;
    std::unordered_map<std::string, std::size_t> dense_offsets_;
    std::unordered_map<std::string, int> dense_types_;
    ModelFile meta_;
    std::vector<uint8_t> chunk_;
    Buf q8_dev_stage_;
    struct ShadowRange { uint64_t file_begin; uint64_t file_end; uintptr_t host_ptr; };
    std::vector<ShadowRange> pinned_shadows_;
    void* anon_pinned_base_ = nullptr;
    std::size_t anon_pinned_bytes_ = 0;
#ifdef _WIN32
    std::vector<void*> win_pinned_allocs_;
#endif
    std::vector<std::pair<uintptr_t, uintptr_t>> registered_expert_ranges_;
    std::size_t total_pin_tensors_ = 0;
    bool expert_pin_attempted_ = false;
};

/// One Q8_0 row of `n` values -> float.
void dequant_q8_0_row(const uint8_t* src, int n, float* out) {
    for (int b = 0; b * 32 < n; ++b) {
        uint16_t h;
        std::memcpy(&h, src + (std::size_t) b * 34, 2);
        const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
        const int exp = (h >> 10) & 0x1f;
        const uint32_t man = h & 0x3ffu;
        float d;
        if (exp == 0) {
            d = (float) man * 5.9604645e-8f;
            if (sign) d = -d;
        } else {
            const uint32_t bits = sign | (uint32_t) ((exp - 15 + 127) << 23) | (man << 13);
            std::memcpy(&d, &bits, 4);
        }
        for (int i = 0; i < 32 && b * 32 + i < n; ++i)
            out[b * 32 + i] = d * (float) (int8_t) src[(std::size_t) b * 34 + 2 + (std::size_t) i];
    }
}


std::string blk(int l) { return "blk." + std::to_string(l) + "."; }

/// STRATA_HY4_FLASH_GRAPHS=0 turns graph capture off, for telling what it is worth and for a card or driver
/// where capture misbehaves. On by default.
bool graphs_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_GRAPHS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

/// Keep reader threads alive across batches to avoid per-token thread creation.
class Pool {
public:
    explicit Pool(int n) {
        if (n < 1) n = 1;
        for (int i = 0; i < n; ++i) worker_.emplace_back([this] { loop(); });
    }
    ~Pool() {
        {
            std::unique_lock<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : worker_) t.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    /// Run `fn(i)` for i in [0, n), on these threads, and return when all of them have.
    void run(int n, const std::function<void(int)>& fn) {
        if (n <= 0) return;
        if (n == 1 || worker_.empty()) {
            fn(0);
            return;
        }
        {
            std::unique_lock<std::mutex> lk(m_);
            fn_ = &fn;
            total_ = n;
            next_ = 0;
            done_ = 0;
        }
        cv_.notify_all();
        // This thread takes a share too, so a batch of 2 does not idle the caller.
        for (;;) {
            int i;
            {
                std::unique_lock<std::mutex> lk(m_);
                if (next_ >= total_) break;
                i = next_++;
            }
            fn(i);
            std::unique_lock<std::mutex> lk(m_);
            ++done_;
            if (done_ == total_) cv_done_.notify_all();
        }
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [this] { return done_ == total_; });
        fn_ = nullptr;
        total_ = 0;
    }

private:
    void loop() {
        for (;;) {
            int i = -1;
            const std::function<void(int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return stop_ || (fn_ != nullptr && next_ < total_); });
                if (stop_) return;
                i = next_++;
                fn = fn_;
            }
            (*fn)(i);
            std::unique_lock<std::mutex> lk(m_);
            ++done_;
            if (done_ == total_) cv_done_.notify_all();
        }
    }
    std::vector<std::thread> worker_;
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    const std::function<void(int)>* fn_ = nullptr;
    int total_ = 0, next_ = 0, done_ = 0;
    bool stop_ = false;
};

/// Leave enough device memory for forward scratch (and any still-unloaded dense weights)
/// when admitting weights to the expert cache.
bool room_for(std::size_t bytes, std::size_t extra_reserve = 0, std::size_t headroom_override = 0) {
    std::size_t free_b = 0, total_b = 0;
    strata::hy4_flash::own::mem_info(&free_b, &total_b);
    const std::size_t headroom = headroom_override > 0
        ? headroom_override
        : (extra_reserve > 0
            ? (total_b <= (std::size_t(13) << 30)
                   ? (std::size_t(2560) << 20)
                   : std::min<std::size_t>((std::size_t) 3584 << 20,
                                           std::max<std::size_t>((std::size_t) 3072 << 20, total_b / 8)))
            : ((std::size_t) 5 << 30));
    const auto budget = strata::hy4_flash::own::device_budget(strata::hy4_flash::own::engine_device(), headroom);
    return budget.free_b > bytes + extra_reserve + budget.reserve_b;   // a failed query leaves free_b at 0: no room, as before
}

/// Read only the selected expert's gate, up and down matrices.
struct ExpertSlices {
    /// Allocate pinned staging per position so concurrent expert transfers do not overwrite inputs.
    static constexpr int kWays = 16;
    struct Miss { int expert, slot, pin_slot; int outgoing_key = -1; };

    Gguf* gg = nullptr;
    uint64_t base[3] = {0, 0, 0};      ///< file offset of the gate / up / down expert tensor
    std::size_t stride[3] = {0, 0, 0}; ///< bytes per expert in each
    void* pin[kWays][3] = {};          ///< the staging; the destination is the caller's arena
    std::size_t pin_bytes[kWays][3] = {};
    cudaStream_t copy{};               ///< so a fetch never queues behind, or in front of, the arithmetic
    cudaEvent_t ev_copy[1] = {};       ///< the previous group's staging has been read out of the pinned
                                       ///< buffers, so this group may overwrite them
    cudaEvent_t ev_arena{};            ///< the compute stream has finished with the previous group's slots
    cudaEvent_t ev_group{};            ///< this group's staging and its index have landed
    Buf idx_dev;                       ///< the device index list the matvecs read
    std::vector<int32_t> idx_host;
    std::vector<Miss> miss;            ///< this group's, reused so the plan costs no allocation
    std::unique_ptr<Pool> pool;
    std::unique_ptr<own::PeerExpertPool> peer_pool;
    std::size_t host_stride = 0;       ///< per-position slice of `host`, for the no-mapping fallback
    std::size_t plane_h[3] = {0, 0, 0};
    bool ev_copy_set[1] = {};
    std::vector<uint8_t> host;         ///< the fallback when there is no mapping
    bool ok = false;

    // Cache individual experts in VRAM so different layers can share the capacity.
    Buf tier;
    own::PeerDev peer;
    std::vector<int8_t> peer_resident;     // key -> 1 if admitted to CUDA1 peer arena
    std::vector<uint8_t*> peer_ptr;        // key -> CUDA1 device ptr for [gate|up|down] (legacy fallback)
    std::vector<int32_t> peer_slot;        // key -> pool-local uniform slot on CUDA1 (Plan 3 X1 grouped launch)
    std::vector<uint16_t> peer_hit_count;  // key -> consecutive CUDA1 hits since last CUDA0 residency
    std::vector<uint8_t> peer_stage;       // reusable host staging buffer for peer upload
    std::size_t peer_used_bytes = 0;
    uint64_t peer_hits = 0;
    uint64_t peer_evals = 0;
    uint64_t peer_promotions = 0;
    int peer_promoted_tok = 0;             // Plan 3 X1: cap <= 2 promotions per token
    std::atomic<uint64_t> peer_compute_experts{0};
    std::atomic<bool> peer_failed{false};  // Plan 3 X1: graceful fallback to CPU on peer error
    // Plan 3 X2/X3: out-of-process IPC or remote-PC TCP peer expert worker
    std::unique_ptr<RemotePeerClient> remote_peer;
    bool remote_peer_active = false;
    // Plan 3 S1+S2-SSD+S3+S4: unified Direct-IO SSD expert store & layer-order prompt read-ahead
    std::unique_ptr<SsdExpertStore> ssd_store;
    std::unique_ptr<SsdPrefillReadAhead> ssd_prefill;
    bool ssd_active = false;
    std::size_t ram_pinned_bytes = 0;      // Plan 3 R4: bytes of ram_pool actually page-locked
    std::size_t ram_total_bytes = 0;
    std::size_t tier_capacity = 0;
    static constexpr int kMaxPools = 32;
    struct TierPool {
        std::size_t bytes_r[3] = {0, 0, 0};    ///< per-expert payload bytes per role (aligned)
        std::size_t stride_r[3] = {0, 0, 0};   ///< bytes between one expert and the next, per role
        std::size_t plane[3] = {0, 0, 0};      ///< absolute byte offset of each role's plane in `tier`
        std::size_t slot_bytes = 0;
        bool packed_gu = false;                ///< true when [gate; up] are contiguous per slot (sm120_moe_gu)
        int landing_slots = 0;                 ///< Plan 3 T1: reserved background-copy landing slots at end of permanent range
        int landing_hand = 0;
        int g0 = 0;          ///< this pool's first slot in the GLOBAL slot id space (key_of/used/claimed)
        int n = 0;           ///< slots in this pool
        size_t ram_spare = 0; // empty pinned host slot for a direct GPU eviction in this pool
        int next_free = 0;   ///< compulsory-miss fill, pool-local
        int hand = 0;        ///< CLOCK hand, pool-local
        int hot_hand = 0;    ///< bounded frequency candidate cursor, pool-local
        int overflow = 0;    ///< rotating slots at the pool's end, for misses the pool cannot keep
        unsigned overflow_at = 0;
        /// Region 0 `[0, permanent_alloc())`: demand-owned slots (`next_free`, `heat.victim`, CLOCK, prefill admit).
        int permanent_alloc() const noexcept { return n - overflow - landing_slots; }
        /// Region 0+1 `[0, usable_slots())`: ALL resident slots (demand + T1 landing), accepted as GPU hits.
        /// Region 2 `[usable_slots(), n)`: transient overflow / window staging ONLY (disjoint from landing_slots).
        int usable_slots() const noexcept { return n - overflow; }
    };
    TierPool pools[kMaxPools];
    int n_pools = 0;
    std::vector<int> pool_of;              ///< [n_block] -> pool index, -1 for a block with no experts
    std::vector<int> block_base;           ///< [n_block] -> this block's first POOL-LOCAL slot, -1 if none
    bool pools_full = false;               ///< every pool got a slot for every expert of its blocks
    int pool_i = -1;                       ///< the pool of the block `open_block` last opened
    std::size_t slot_bytes = 0;            ///< the widest pool's, and the "tier is open" sentinel
    int n_slots = 0;                       ///< summed over the pools
    int n_expert = 0;
    int block = -1;                        ///< whose experts `fetch` is being asked for
    std::vector<int32_t> slot_of;          ///< [n_block * n_expert] -> POOL-LOCAL slot, -1 = not resident
    bool exclusive = false;
    std::vector<uint64_t> ram_offset; // keyed by block and expert; offsets into the compact host pool
    std::unique_ptr<uint8_t[]> ram_pool; // pageable fallback (or backing for registered_ram_base)
    uint8_t* pinned_ram = nullptr;
    uint8_t* registered_ram_base = nullptr;
    std::vector<std::pair<uintptr_t, uintptr_t>> registered_ram_ranges;
    uint8_t* exchange = nullptr; // two pinned expert blobs, reused after the copy stream completes
    uint64_t exchanges = 0;
    cudaStream_t plane_streams[2]{};
    cudaEvent_t planes_ready{};

    static bool direct_swap_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_DIRECT_SWAP");
            return v == nullptr || std::atoi(v) != 0;
        }();
        return on;
    }

    uint8_t* direct_ram_base() const { return pinned_ram ? pinned_ram : registered_ram_base; }

    size_t ram_copy_span(const void* host_ptr, size_t bytes) const {
        if (registered_ram_ranges.empty()) return bytes;
        const auto addr = reinterpret_cast<uintptr_t>(host_ptr);
        const auto it = std::upper_bound(registered_ram_ranges.begin(), registered_ram_ranges.end(),
            addr, [](uintptr_t p, const auto& range) { return p < range.second; });
        if (it == registered_ram_ranges.end()) return bytes;
        const auto boundary = addr < it->first ? it->first : it->second;
        return std::min<size_t>(bytes, boundary - addr);
    }

    cudaError_t copy_ram_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) const {
        if (registered_ram_ranges.empty()) return cudaMemcpyAsync(dst, src, bytes, kind, s);
        auto* to = static_cast<char*>(dst);
        const auto* from = static_cast<const char*>(src);
        while (bytes) {
            const void* host_ptr = (kind == cudaMemcpyHostToDevice) ? static_cast<const void*>(from) : static_cast<const void*>(to);
            const size_t n = ram_copy_span(host_ptr, bytes);
            const auto rc = cudaMemcpyAsync(to, from, n, kind, s);
            if (rc != cudaSuccess) return rc;
            to += n; from += n; bytes -= n;
        }
        return cudaSuccess;
    }

    bool register_ram_pool(size_t total, size_t max_pin_bytes = std::numeric_limits<size_t>::max()) {
#ifndef _WIN32
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0 || total == 0) return false;
        const size_t pmask = static_cast<size_t>(page - 1);
        if ((static_cast<size_t>(page) & pmask) != 0) return false;
        const size_t aligned_total = (total + pmask) & ~pmask;
        if (aligned_total < total || aligned_total > std::numeric_limits<size_t>::max() - static_cast<size_t>(page))
            return false;
        ram_pool.reset(new uint8_t[aligned_total + static_cast<size_t>(page)]);
        const uintptr_t base = (reinterpret_cast<uintptr_t>(ram_pool.get()) + pmask) & ~static_cast<uintptr_t>(pmask);
        const size_t pin_cap = std::min(aligned_total, max_pin_bytes & ~pmask);
        // Plan 3 R4: stepped page-lock probing (512 MiB -> 256 MiB -> 64 MiB -> 32 MiB).
        // Keep whatever prefix locked cleanly so partial page-locking still works under tight ulimit!
        size_t step = 512u << 20;
        size_t off = 0;
        bool hit_limit = false;
        std::vector<std::pair<uintptr_t, uintptr_t>> done;
        while (off < pin_cap) {
            const size_t n = std::min(step, pin_cap - off);
            const auto st = cudaHostRegister(reinterpret_cast<void*>(base + off), n, cudaHostRegisterPortable);
            if (st == cudaSuccess) {
                done.emplace_back(base + off, base + off + n);
                off += n;
            } else {
                hit_limit = true;
                (void) cudaGetLastError();
                if (step > (32u << 20)) {
                    step >>= 1;
                } else {
                    std::fprintf(stderr, "HY4_FLASH_DIRECT_SWAP stepped pin stopped at %zu/%zu MiB: %s\n",
                                 off >> 20, aligned_total >> 20, cudaGetErrorString(st));
                    break;
                }
            }
        }
        // If we bumped against the OS pin limit, release up to 1.5 GiB of tail chunks so host-pinned
        // token_embd (~740 MiB), exchange staging, and CUDA graphs always have guaranteed pin headroom.
        if (hit_limit) {
            size_t released = 0;
            constexpr size_t kReservePinBytes = 1536u << 20;
            while (!done.empty() && released < kReservePinBytes) {
                const auto back = done.back();
                (void) cudaHostUnregister(reinterpret_cast<void*>(back.first));
                const size_t len = static_cast<size_t>(back.second - back.first);
                off = off >= len ? (off - len) : 0;
                released += len;
                done.pop_back();
            }
        }
        if (done.empty()) {
            ram_pool.reset();
            return false;
        }
        registered_ram_ranges = std::move(done);
        registered_ram_base = reinterpret_cast<uint8_t*>(base);
        ram_pinned_bytes = off;
        ram_total_bytes = aligned_total;
        return true;
#else
        // Plan 3 R4 Windows: stepped VirtualLock/cudaHostRegister probe (2 GiB -> 512 MiB -> 128 MiB),
        // bounded by `max_pin_bytes` and reserving >= 1.5 GiB pinned headroom when WDDM pin limit is hit
        // so host-pinned token_embd (~740 MiB) and exchange staging never fail dense arena init.
        if (total == 0) return false;
        ram_pool.reset(new uint8_t[total + 4096]);
        const uintptr_t base = (reinterpret_cast<uintptr_t>(ram_pool.get()) + 4095u) & ~uintptr_t(4095u);
        const size_t pin_cap = std::min(total, max_pin_bytes & ~size_t(4095u));
        size_t step = 2048u << 20;
        size_t off = 0;
        bool hit_limit = false;
        std::vector<std::pair<uintptr_t, uintptr_t>> done;
        while (off < pin_cap) {
            const size_t n = std::min(step, pin_cap - off);
            const auto st = cudaHostRegister(reinterpret_cast<void*>(base + off), n, cudaHostRegisterPortable);
            if (st == cudaSuccess) {
                done.emplace_back(base + off, base + off + n);
                off += n;
            } else {
                hit_limit = true;
                (void) cudaGetLastError();
                if (step > (128u << 20)) step >>= 1;
                else break;
            }
        }
        if (hit_limit) {
            size_t released = 0;
            constexpr size_t kReservePinBytes = 1536u << 20;
            while (!done.empty() && released < kReservePinBytes) {
                const auto back = done.back();
                (void) cudaHostUnregister(reinterpret_cast<void*>(back.first));
                const size_t len = static_cast<size_t>(back.second - back.first);
                off = off >= len ? (off - len) : 0;
                released += len;
                done.pop_back();
            }
        }
        if (done.empty()) {
            ram_pool.reset();
            return false;
        }
        registered_ram_ranges = std::move(done);
        registered_ram_base = reinterpret_cast<uint8_t*>(base);
        ram_pinned_bytes = off;
        ram_total_bytes = total;
        return true;
#endif
    }

    // Plan 3 R4: helpers for unpinned-first CPU routing when RAM is partially page-locked.
    bool has_partial_host_pin(const Gguf* file) const noexcept {
        if (exclusive) {
            if (pinned_ram != nullptr) return false; // 100% pinned
            return ram_pinned_bytes > 0 && ram_pinned_bytes < ram_total_bytes;
        }
        return file != nullptr && file->expert_pin_partial();
    }
    bool is_expert_pinned_host(const Gguf* file, int block_id, int expert_id,
                               uint64_t base0, std::size_t stride0) const noexcept {
        if (exclusive) {
            if (pinned_ram != nullptr) return true;
            if (ram_pinned_bytes == 0) return false;
            const std::size_t key = (std::size_t)block_id * n_expert + (std::size_t)expert_id;
            if (key >= ram_offset.size()) return false;
            const uint64_t off = ram_offset[key];
            return off != core::detail::kNoCacheComplement && off + stride0 <= ram_pinned_bytes;
        }
        return file != nullptr && file->is_shadow_pinned(base0 + (uint64_t)expert_id * stride0, stride0);
    }

    // Plan 3 S1+S2-SSD+S3+S4+S9: open Direct-IO SSD expert store over physical GGUF shards.
    // Unmaps expert shards when active so OS cache-coherency flushes stop throttling Direct-IO (~3x win!).
    bool open_ssd_store(Gguf& file, int n_blocks, int experts, std::size_t ram_budget_bytes,
                        std::string& err, const std::string& mirror_spec = {}) {
        if (ssd_store && ssd_store->active()) return true;
        const char* roles[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        std::vector<std::string> shard_paths;
        auto add_shard = [&](const std::string& sp) -> int {
            for (std::size_t i = 0; i < shard_paths.size(); ++i)
                if (shard_paths[i] == sp) return (int)i;
            shard_paths.push_back(sp);
            return (int)shard_paths.size() - 1;
        };
        std::vector<SsdExpertStore::LayerSpec> specs;
        std::size_t max_layer_bytes = 0;
        for (int il = 0; il < n_blocks; ++il) {
            if (il >= (int)pool_of.size() || pool_of[il] < 0) continue;
            SsdExpertStore::LayerSpec ls{};
            ls.block = il;
            ls.n_expert = experts;
            ls.size_class = pool_of[il];
            std::size_t lbytes = 0;
            bool ok_layer = true;
            for (int r = 0; r < 3; ++r) {
                const TensorInfo* ti = file.info(blk(il) + roles[r]);
                if (!ti) { ok_layer = false; break; }
                const std::size_t tbytes = (std::size_t)hy4_tensor_payload_bytes(*ti);
                const std::size_t per = tbytes / (std::size_t)experts;
                std::string sp;
                uint64_t foff = 0;
                if (!file.physical(file.data_start() + ti->offset, tbytes, sp, foff)) {
                    ok_layer = false; break;
                }
                ls.file_idx[r] = add_shard(sp);
                ls.file_off[r] = foff;
                ls.stride[r] = per;
                lbytes += tbytes;
            }
            if (!ok_layer) {
                err = "ssd_store: physical shard lookup failed at block " + std::to_string(il);
                return false;
            }
            max_layer_bytes = std::max(max_layer_bytes, lbytes);
            specs.push_back(ls);
        }
        if (specs.empty()) { err = "ssd_store: no MoE layers found"; return false; }

        SsdExpertStore::Config cfg{};
        cfg.budget_bytes = ram_budget_bytes;
        if (const char* v = std::getenv("STRATA_HY4_FLASH_SSD_RAM_GIB")) {
            const double gib = std::atof(v);
            if (gib > 0.25) cfg.budget_bytes = (std::size_t)(gib * double(1ull << 30));
        }
        if (const char* v = std::getenv("STRATA_HY4_FLASH_SSD_THREADS")) {
            const int nt = std::atoi(v);
            if (nt >= 1 && nt <= 32) cfg.io_threads = nt;
        }
        if (const char* v = std::getenv("STRATA_HY4_FLASH_SSD_URING")) {
            cfg.allow_uring = std::atoi(v) != 0;
        }
        if (const char* v = std::getenv("STRATA_HY4_FLASH_SSD_DIRECT")) {
            cfg.allow_direct = std::atoi(v) != 0;
        }
        // Plan 3 S9: parse comma/semicolon-separated mirror shard paths (--ssd-mirror or STRATA_HY4_FLASH_SSD_MIRROR).
        std::string mspec = mirror_spec;
        if (mspec.empty()) {
            if (const char* mv = std::getenv("STRATA_HY4_FLASH_SSD_MIRROR")) mspec = mv;
        }
        if (!mspec.empty()) {
            std::size_t pos = 0;
            while (pos < mspec.size()) {
                std::size_t sep = mspec.find_first_of(",;", pos);
                if (sep == std::string::npos) sep = mspec.size();
                std::string tok = mspec.substr(pos, sep - pos);
                if (!tok.empty()) cfg.mirror_paths.push_back(std::move(tok));
                pos = sep + 1;
            }
        }
        auto store = std::make_unique<SsdExpertStore>();
        if (!store->init(cfg, shard_paths, specs, err)) return false;
        ssd_store = std::move(store);
        ssd_active = true;
        ssd_max_layer_bytes = max_layer_bytes;
        // Plan 3 S1 P0 CRITICAL: unmap the GGUF expert shards so Linux/Windows cache-coherency flush
        // stops throttling Direct-IO reads from 10.4 GB/s down to 3.2 GB/s!
        bool unmapped = false;
        const char* unmap_env = std::getenv("STRATA_HY4_FLASH_SSD_UNMAP");
        const bool do_unmap = (unmap_env == nullptr || std::atoi(unmap_env) != 0);
        if (do_unmap && ssd_store->any_direct()) {
            unmapped = file.unmap_expert_shards(shard_paths);
        }
        // Initialize S4 double-buffered layer-order prompt read-ahead if requested/affordable.
        auto ra = std::make_unique<SsdPrefillReadAhead>();
        if (max_layer_bytes > 0 && ra->init(max_layer_bytes)) {
            ssd_prefill = std::move(ra);
        }
        std::fprintf(stderr, "HY4_FLASH_SSD_STORE active=1 backend=%s direct=%d unmapped=%d shards=%zu mirrors=%d layers=%zu ram_budget_gib=%.2f s4_readahead=%d\n",
                     ssd_store->io_backend(), (int)ssd_store->any_direct(), (int)unmapped,
                     shard_paths.size(), (int)ssd_store->has_mirror(), specs.size(),
                     double(cfg.budget_bytes) / double(1ull << 30), ssd_prefill ? 1 : 0);
        g_ssd_store_active.store(true, std::memory_order_relaxed);
        g_ssd_max_layer_bytes.store(max_layer_bytes, std::memory_order_relaxed);
        g_ssd_num_layers.store(static_cast<int>(specs.size()), std::memory_order_relaxed);
        std::size_t total_exp_b = 0;
        for (const auto& sp : specs)
            total_exp_b += (sp.stride[0] + sp.stride[1] + sp.stride[2]) * static_cast<std::size_t>(sp.n_expert);
        const std::size_t covered_b = tier_capacity + cfg.budget_bytes;
        const std::size_t missing_b = total_exp_b > covered_b ? (total_exp_b - covered_b)
                                                              : (max_layer_bytes > 0 ? max_layer_bytes * 4 : (std::size_t(4) << 30));
        g_ssd_missing_bytes.store(missing_b, std::memory_order_relaxed);
        return true;
    }
    std::size_t ssd_max_layer_bytes = 0;
    int configured_cpu_workers = 0;

    // Plan 3 T1 + ARCH-12: Real SupplyPlanner — dedicated background copy lane + reserved landing slots +
    // non-blocking bg_copy CUDA stream + heat-density hysteresis + cooldown + strict zero-race publication!
    struct SupplyPlanner {
        static constexpr int kQueueCap = 64;
        // D4: Raise smooth background promotion budget 4 -> 8 per round (2x faster cold-pool warmup
        // without PCIe contention during short decode bursts on 24 GB cards).
        static constexpr int kMaxPerRound = 8;
        bool enabled = false;
        bool verify_bytes = false;
        std::atomic<bool> paused{false};
        cudaStream_t bg_stream = nullptr;
        cudaEvent_t bg_done = nullptr;
        void* bg_pin[3] = {nullptr, nullptr, nullptr};
        std::size_t bg_pin_cap[3] = {0, 0, 0};
        strata::core::async_promo::CooldownTracker cooldown;
        int round_submitted = 0;
        // Pending forecast queue (FIFO ring of keys = block * n_expert + expert)
        int32_t q_keys[kQueueCap] = {};
        int q_head = 0, q_tail = 0, q_count = 0;
        // Single in-flight background transfer
        bool in_flight = false;
        int inflight_key = -1;
        int inflight_pool = -1;
        int inflight_slot = -1;
        int inflight_old_key = -1;
        std::size_t inflight_bytes[3] = {0, 0, 0};
        uint64_t submitted = 0, published = 0, hit_landed = 0, skipped_resident = 0, verified = 0;

        bool init(const TierPool* pools, int n_pools) {
            static const bool env_on = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_T1_PLANNER");
                return v == nullptr || std::atoi(v) != 0; // ARCH-12: promoted to C++ default-ON!
            }();
            if (!env_on || n_pools <= 0) return false;
            bool any_landing = false;
            for (int p = 0; p < n_pools; ++p)
                if (pools[p].landing_slots > 0) any_landing = true;
            if (!any_landing) return false;
            const char* ver = std::getenv("STRATA_HY4_FLASH_T1_VERIFY");
            verify_bytes = (ver != nullptr && std::atoi(ver) != 0);
            if (!bg_stream && cudaStreamCreateWithFlags(&bg_stream, cudaStreamNonBlocking) != cudaSuccess)
                return false;
            if (!bg_done && cudaEventCreateWithFlags(&bg_done, cudaEventDisableTiming) != cudaSuccess)
                return false;
            std::size_t max_b[3] = {0, 0, 0};
            for (int p = 0; p < n_pools; ++p) {
                for (int r = 0; r < 3; ++r) {
                    const std::size_t nb = pools[p].bytes_r[r] ? pools[p].bytes_r[r] : pools[p].stride_r[r];
                    if (nb > max_b[r]) max_b[r] = nb;
                }
            }
            for (int r = 0; r < 3; ++r) {
                if (max_b[r] > bg_pin_cap[r]) {
                    if (bg_pin[r]) { cudaFreeHost(bg_pin[r]); bg_pin[r] = nullptr; bg_pin_cap[r] = 0; }
                    if (cudaHostAlloc(&bg_pin[r], max_b[r],
                                      strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess)
                        return false;
                    bg_pin_cap[r] = max_b[r];
                }
            }
            enabled = true;
            paused.store(false, std::memory_order_release);
            return true;
        }
        void want(int32_t key) {
            if (!enabled || paused.load(std::memory_order_acquire) || key < 0 || q_count >= kQueueCap) return;
            for (int i = 0; i < q_count; ++i) {
                if (q_keys[(q_head + i) & (kQueueCap - 1)] == key) return;
            }
            q_keys[q_tail] = key;
            q_tail = (q_tail + 1) & (kQueueCap - 1);
            ++q_count;
        }
        void pause() { paused.store(true, std::memory_order_release); q_head = q_tail = q_count = 0; }
        void resume() { paused.store(false, std::memory_order_release); }
        void shutdown() {
            if (bg_stream) { cudaStreamSynchronize(bg_stream); cudaStreamDestroy(bg_stream); bg_stream = nullptr; }
            if (bg_done) { cudaEventDestroy(bg_done); bg_done = nullptr; }
            for (int r = 0; r < 3; ++r) {
                if (bg_pin[r]) { cudaFreeHost(bg_pin[r]); bg_pin[r] = nullptr; bg_pin_cap[r] = 0; }
            }
            if (enabled) {
                std::fprintf(stderr, "HY4_FLASH_T1_PLANNER submitted=%llu published=%llu skipped=%llu verified=%llu\n",
                             (unsigned long long)submitted, (unsigned long long)published,
                             (unsigned long long)skipped_resident, (unsigned long long)verified);
            }
            enabled = false;
            in_flight = false;
            q_head = q_tail = q_count = 0;
        }
    } t1;

    /// Publish any completed T1 background copy in strict order: DMA done -> slot_of/key_of -> cooldown.
    void t1_join(bool blocking = false) {
        if (!t1.enabled || !t1.in_flight) return;
        const cudaError_t qrc = blocking ? cudaEventSynchronize(t1.bg_done) : cudaEventQuery(t1.bg_done);
        if (qrc == cudaErrorNotReady) return;
        const bool ok = (qrc == cudaSuccess);
        const int key = t1.inflight_key;
        const int pi = t1.inflight_pool;
        const int slot = t1.inflight_slot;
        t1.in_flight = false;
        t1.inflight_key = -1;
        if (!ok || pi < 0 || pi >= n_pools || slot < 0) return;
        TierPool& q = pools[pi];
        if (slot < q.permanent_alloc() || slot >= q.usable_slots()) return;
        if (t1.verify_bytes) {
            bool match = true;
            std::vector<uint8_t> tmp;
            for (int r = 0; r < 3 && match; ++r) {
                tmp.resize(t1.inflight_bytes[r]);
                const void* gptr = static_cast<const char*>(tier.p) + q.plane[r] + (std::size_t)slot * q.stride_r[r];
                if (cudaMemcpy(tmp.data(), gptr, tmp.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(tmp.data(), t1.bg_pin[r], tmp.size()) != 0)
                    match = false;
            }
            if (!match) {
                std::fprintf(stderr, "HY4_FLASH_T1_VERIFY MISMATCH key=%d slot=%d\n", key, slot);
                return;
            }
            ++t1.verified;
        }
        const int gslot = q.g0 + slot;
        // Only publish if key didn't get loaded elsewhere while in flight, and landing slot wasn't claimed.
        if ((std::size_t)key < slot_of.size() && slot_of[(std::size_t)key] < 0 &&
            claimed[(std::size_t)gslot] != group_mark) {
            const int live_old = key_of[(std::size_t)gslot];
            if (live_old >= 0 && (std::size_t)live_old < slot_of.size() && slot_of[(std::size_t)live_old] == slot) {
                slot_of[(std::size_t)live_old] = -1;
            }
            slot_of[(std::size_t)key] = slot;
            key_of[(std::size_t)gslot] = key;
            used[(std::size_t)gslot] = 1;
            t1.cooldown.resize((std::size_t)n_slots);
            t1.cooldown.mark_promoted(gslot);
            ++t1.published;
            g_v3_t1_published.fetch_add(1, std::memory_order_relaxed);
        }
    }
    void t1_fence() { t1_join(/*blocking=*/true); }
    void t1_pause() { t1.pause(); t1_fence(); }
    void t1_resume() { t1.resume(); }

    /// Issue at most one background copy from T1's queue into a reserved landing slot on bg_stream.
    /// Supports both `async_layers` (W=1 async decode) and `window_exec.layers` (DFly2.1 verify decode).
    void t1_tick() {
        if (!t1.enabled || t1.paused.load(std::memory_order_acquire) || t1.in_flight ||
            t1.q_count == 0 || t1.round_submitted >= SupplyPlanner::kMaxPerRound || !tier.p || exclusive) return;
        t1.cooldown.resize((std::size_t)n_slots);
        constexpr int kCooldownRounds = strata::core::async_promo::Config{}.cooldown_rounds;
        while (t1.q_count > 0) {
            const int32_t key = t1.q_keys[t1.q_head];
            t1.q_head = (t1.q_head + 1) & (SupplyPlanner::kQueueCap - 1);
            --t1.q_count;
            if (key < 0 || (std::size_t)key >= slot_of.size()) continue;
            if (slot_of[(std::size_t)key] >= 0) {
                ++t1.skipped_resident;
                g_v3_t1_skipped.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const int blk_id = key / n_expert;
            const int exp_id = key % n_expert;
            int pi = -1;
            const Gguf* src_file = nullptr;
            uint64_t l_base[3] = {0, 0, 0};
            std::size_t l_stride[3] = {0, 0, 0};
            if (blk_id >= 0 && (std::size_t)blk_id < async_layers.size() && async_layers[(std::size_t)blk_id]) {
                const AsyncLayer& al = *async_layers[(std::size_t)blk_id];
                pi = al.pool;
                src_file = al.file;
                for (int r = 0; r < 3; ++r) { l_base[r] = al.base[r]; l_stride[r] = al.stride[r]; }
            } else if (blk_id >= 0 && (std::size_t)blk_id < window_exec.layers.size() &&
                       window_exec.layers[(std::size_t)blk_id] && gg != nullptr) {
                const WindowLayer& wl = *window_exec.layers[(std::size_t)blk_id];
                pi = wl.pool;
                src_file = gg;
                for (int r = 0; r < 3; ++r) { l_base[r] = wl.base[r]; l_stride[r] = wl.stride[r]; }
            }
            if (pi < 0 || pi >= n_pools || pools[pi].landing_slots <= 0 || src_file == nullptr) continue;
            TierPool& q = pools[pi];
            const int land_base = q.permanent_alloc();
            if (land_base < 0) continue;
            const float cand_heat = hot_cache ? heat.score_f((std::size_t)key) : 1.0f;
            if (cand_heat < 0.50f) continue;
            // Pick a landing slot not claimed, outside cooldown, and beaten by candidate heat-density (1.25x).
            int chosen = -1;
            for (int tries = 0; tries < q.landing_slots; ++tries) {
                const int cand = land_base + ((q.landing_hand + tries) % q.landing_slots);
                const int gslot = q.g0 + cand;
                if (claimed[(std::size_t)gslot] == group_mark) continue;
                if (t1.cooldown.protected_slot(gslot, kCooldownRounds)) continue;
                const int occ_key = key_of[(std::size_t)gslot];
                if (occ_key >= 0 && hot_cache) {
                    const float vict_heat = heat.score_f((std::size_t)occ_key);
                    if (!strata::core::async_promo::beats_victim(
                            cand_heat, (uint64_t)q.slot_bytes, vict_heat, (uint64_t)q.slot_bytes, 0.5f, 1.25f))
                        continue;
                }
                chosen = cand;
                q.landing_hand = (cand - land_base + 1) % q.landing_slots;
                break;
            }
            if (chosen < 0) continue;
            // Read weights: zero-copy direct DMA from pinned mmap when available (0 B host memcpy, ~2 us!),
            // falling back to dedicated pinned staging buffers for unpinned or SSD-RAM hits.
            const void* dma_src[3] = {nullptr, nullptr, nullptr};
            bool direct_pinned[3] = {false, false, false};
            bool got_src = true;
            if (ssd_active && ssd_store && ssd_store->active()) {
                SsdExpertStore::LayerHandle lh;
                ssd_store->begin_layer(blk_id, &exp_id, 1, lh);
                if (lh.ready_now[0]) {
                    for (int r = 0; r < 3; ++r) {
                        std::memcpy(t1.bg_pin[r], ssd_store->plane_ptr(lh, 0, r), l_stride[r]);
                        dma_src[r] = t1.bg_pin[r];
                        t1.inflight_bytes[r] = l_stride[r];
                    }
                } else {
                    got_src = false;
                }
                ssd_store->release_layer(lh);
            } else {
                for (int r = 0; r < 3; ++r) {
                    const uint64_t off = l_base[r] + (uint64_t)exp_id * l_stride[r];
                    if (const void* sp = src_file->at(off, l_stride[r])) {
                        if (!t1.verify_bytes && src_file->is_pinned_ptr(sp, l_stride[r])) {
                            dma_src[r] = sp;
                            direct_pinned[r] = true;
                        } else {
                            std::memcpy(t1.bg_pin[r], sp, l_stride[r]);
                            dma_src[r] = t1.bg_pin[r];
                        }
                    } else if (src_file->pread_at(off, t1.bg_pin[r], l_stride[r])) {
                        dma_src[r] = t1.bg_pin[r];
                    } else {
                        got_src = false; break;
                    }
                    t1.inflight_bytes[r] = l_stride[r];
                }
            }
            if (!got_src) continue;
            // ZERO-RACE INVARIANT: unpublish any previous resident of `chosen` BEFORE starting async DMA,
            // so no active or upcoming layer can ever hit stale weights while bg_stream overwrites `chosen`!
            const int gslot = q.g0 + chosen;
            const int live_old = key_of[(std::size_t)gslot];
            if (live_old >= 0 && (std::size_t)live_old < slot_of.size() && slot_of[(std::size_t)live_old] == chosen) {
                slot_of[(std::size_t)live_old] = -1;
            }
            key_of[(std::size_t)gslot] = -1;
            used[(std::size_t)gslot] = 0;
            // Launch async H2D on bg_stream into the reserved landing slot.
            bool dma_ok = true;
            for (int r = 0; r < 3; ++r) {
                void* dst = static_cast<char*>(tier.p) + q.plane[r] + (std::size_t)chosen * q.stride_r[r];
                const cudaError_t rc = direct_pinned[r]
                    ? src_file->copy_expert_async(dst, dma_src[r], l_stride[r], t1.bg_stream)
                    : cudaMemcpyAsync(dst, dma_src[r], l_stride[r], cudaMemcpyHostToDevice, t1.bg_stream);
                if (rc != cudaSuccess) { dma_ok = false; break; }
            }
            if (!dma_ok || cudaEventRecord(t1.bg_done, t1.bg_stream) != cudaSuccess) continue;
            t1.in_flight = true;
            t1.inflight_key = key;
            t1.inflight_pool = pi;
            t1.inflight_slot = chosen;
            t1.inflight_old_key = live_old;
            ++t1.round_submitted;
            ++t1.submitted;
            g_v3_t1_submitted.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // Plan 3 S2 Rule 3: VRAM -> RAM put-back when evicting a permanent GPU expert slot under ssd_active.
    void ssd_stage_evict(int old_key, int old_pi, int old_slot) {
        if (!ssd_active || !ssd_store || !ssd_store->active() || old_key < 0 || old_pi < 0 || old_slot < 0) return;
        const int old_blk = old_key / n_expert;
        const int old_exp = old_key % n_expert;
        uint8_t* dst_planes[3] = {nullptr, nullptr, nullptr};
        if (!ssd_store->put_begin(old_blk, old_exp, dst_planes)) return;
        const auto& q = pools[old_pi];
        bool ok = true;
        for (int r = 0; r < 3; ++r) {
            const char* gpu_src = static_cast<const char*>(tier.p) + q.plane[r] + (std::size_t)old_slot * q.stride_r[r];
            const std::size_t nb = q.bytes_r[r] ? q.bytes_r[r] : q.stride_r[r];
            if (cudaMemcpyAsync(dst_planes[r], gpu_src, nb, cudaMemcpyDeviceToHost, copy) != cudaSuccess) {
                ok = false; break;
            }
        }
        if (ok && cudaStreamSynchronize(copy) != cudaSuccess) ok = false;
        ssd_store->put_done(old_blk, old_exp, ok);
    }

    // Plan 3 X2/X3: connect to local IPC (ipc://) or remote TCP (tcp://) peer expert worker.
    bool init_remote_peer(const std::string& spec) {
        if (spec.empty()) return true;
        auto client = std::make_unique<RemotePeerClient>();
        std::string rerr;
        if (!client->connect(spec, rerr, 2500)) {
            std::fprintf(stderr, "HY4_FLASH_REMOTE_PEER connect failed (%s): %s; continuing locally\n",
                         spec.c_str(), rerr.c_str());
            return false;
        }
        double rtt_ms = 0.0;
        if (!client->probe_rtt_ms(11, rtt_ms)) {
            std::fprintf(stderr, "HY4_FLASH_REMOTE_PEER RTT probe failed on %s; continuing locally\n", spec.c_str());
            return false;
        }
        const bool is_ipc = spec.rfind("ipc://", 0) == 0;
        const double max_rtt = [&] {
            if (const char* v = std::getenv("STRATA_HY4_FLASH_REMOTE_PEER_MAX_RTT_MS")) return std::atof(v);
            return is_ipc ? 1.50 : 0.25; // Plan 3 X3 gate: <= 0.25 ms median RTT for TCP
        }();
        if (rtt_ms > max_rtt) {
            std::fprintf(stderr, "HY4_FLASH_REMOTE_PEER RTT=%.3f ms > gate %.3f ms on %s; falling back to local CPU\n",
                         rtt_ms, max_rtt, spec.c_str());
            return false;
        }
        remote_peer = std::move(client);
        remote_peer_active = true;
        std::fprintf(stderr, "HY4_FLASH_REMOTE_PEER active=1 endpoint=%s median_rtt_ms=%.3f gate_ms=%.3f\n",
                     spec.c_str(), rtt_ms, max_rtt);
        return true;
    }

    uint8_t* ram_plane(int key, int role) const {
        const uint64_t offset = ram_offset[key];
        if (offset == core::detail::kNoCacheComplement) return nullptr;
        const auto& layout = pools[pool_of[key / n_expert]];
        size_t plane = 0;
        for (int r = 0; r < role; ++r) plane += layout.bytes_r[r] ? layout.bytes_r[r] : layout.stride_r[r];
        uint8_t* base = direct_ram_base();
        return (base ? base : ram_pool.get()) + offset + plane;
    }

    bool read_plane(const Gguf& file, int key, int role, uint64_t offset, void* dst, size_t bytes) const {
        if (exclusive) {
            if (const auto* src = ram_plane(key, role)) {
                std::memcpy(dst, src, bytes);
                return true;
            }
            return false;
        }
        if (const auto* src = file.at(offset, bytes)) {
            std::memcpy(dst, src, bytes);
            return true;
        }
        return file.pread_at(offset, dst, bytes);
    }

    // Reuse the group's copy stream and one spare RAM slot per quantization layout.
    // The first victim lands in the spare, then each upload frees its source for
    // the next victim. Stream ordering protects the source even across layers.
    bool transfer_pinned_group(int layer,
                               const size_t sizes[3], const std::vector<Miss>& missing) {
        auto& q = pools[pool_of[layer]];
        size_t spare = q.ram_spare;
        const auto absent = core::detail::kNoCacheComplement;
        uint8_t* const ram = direct_ram_base();
        if (!ram) return false;
        // Each expert plane owns disjoint RAM and VRAM bytes. Keep each plane's
        // eviction/upload chain ordered, but let the PCIe copy engines overlap
        // opposite directions on different planes, without adding a host slot.
        const bool overlap = planes_ready && std::any_of(missing.begin(),missing.end(),
            [](const Miss& m){return m.outgoing_key>=0;});
        if (overlap) {
            if (cudaEventRecord(planes_ready,copy)!=cudaSuccess) return false;
            for (auto stream : plane_streams)
                if (cudaStreamWaitEvent(stream,planes_ready,0)!=cudaSuccess) return false;
        }
        for (const Miss& m : missing) {
            const int key = layer * n_expert + m.expert;
            const auto incoming = ram_offset[key];
            if (incoming == absent) return false;
            const bool swap = m.outgoing_key >= 0;
            if (swap && ram_offset[m.outgoing_key] != absent) return false;
            size_t plane = 0;
            for (int r = 0; r < 3; ++r) {
                cudaStream_t dma = overlap && r ? plane_streams[r-1] : copy;
                auto* gpu = static_cast<uint8_t*>(tier.p) + q.plane[r] + size_t(m.slot) * q.stride_r[r];
                const void* src = ram + incoming + plane;
                const std::size_t nb = q.bytes_r[r] ? q.bytes_r[r] : q.stride_r[r];
                if (swap && copy_ram_async(ram + spare + plane, gpu, nb,
                                           cudaMemcpyDeviceToHost, dma) != cudaSuccess) return false;
                if (copy_ram_async(gpu, src, sizes[r], cudaMemcpyHostToDevice, dma) != cudaSuccess)
                    return false;
                plane += nb;
            }
            if (swap) spare = incoming;
        }
        if (cudaStreamSynchronize(copy) != cudaSuccess) return false;
        if (overlap) for (auto stream : plane_streams)
            if (cudaStreamSynchronize(stream)!=cudaSuccess) return false;

        // All workers that consume the owner map see the group only after DMA.
        for (const Miss& m : missing) {
            if (m.outgoing_key < 0) continue; // transient overflow does not change permanent ownership
            auto& incoming = ram_offset[layer * n_expert + m.expert];
            ram_offset[m.outgoing_key] = q.ram_spare;
            q.ram_spare = incoming;
            incoming = absent;
            ++exchanges;
        }
        h2d_bytes += missing.size() * (sizes[0] + sizes[1] + sizes[2]);
        n_fetch += (long) missing.size();
        return true;
    }

    // CPU-selected experts and protected GPU hits are disjoint from this list. The device
    // owner map is published by the caller only after the copy stream has completed.
    bool transfer_exclusive(int layer,
                            const size_t sizes[3], const std::vector<Miss>& missing) {
        if (direct_ram_base()) return transfer_pinned_group(layer, sizes, missing);
        const auto& q = pools[pool_of[layer]];
        for (const Miss& m : missing) {
            const int key = layer * n_expert + m.expert;
            if (ram_offset[key] == core::detail::kNoCacheComplement) return false;
            const bool swap = m.outgoing_key >= 0;
            size_t pos = 0;
            for (int r = 0; r < 3; ++r) {
                auto* gpu = static_cast<uint8_t*>(tier.p) + q.plane[r] + size_t(m.slot) * q.stride_r[r];
                const std::size_t nb = q.bytes_r[r] ? q.bytes_r[r] : q.stride_r[r];
                std::memcpy(exchange + pos, ram_plane(key, r), sizes[r]);
                if (swap && cudaMemcpyAsync(exchange + slot_bytes + pos, gpu, nb,
                                            cudaMemcpyDeviceToHost, copy) != cudaSuccess) return false;
                if (cudaMemcpyAsync(gpu, exchange + pos, sizes[r], cudaMemcpyHostToDevice, copy) != cudaSuccess)
                    return false;
                pos += nb;
            }
            if (cudaStreamSynchronize(copy) != cudaSuccess) return false;
            if (swap) {
                std::memcpy(ram_pool.get() + ram_offset[key], exchange + slot_bytes, q.slot_bytes);
                if (!core::detail::exchange_cache_complement(ram_offset, key, m.outgoing_key)) return false;
                ++exchanges;
            }
            h2d_bytes += sizes[0] + sizes[1] + sizes[2];
            ++n_fetch;
        }
        return true;
    }
    /// Every (block, expert) of every routing block is in a slot, so no token needs a host decision at all
    /// and `latent_moe` can take the router's device ids as its index. Set by `prefill_all`.
    bool complete = false;
    Buf slot_dev;                          ///< device copy of `slot_of`, uploaded once when `complete`
    std::size_t tier_bytes() const {
        std::size_t b = 0;
        for (int p = 0; p < n_pools; ++p) b += (std::size_t) pools[p].n * pools[p].slot_bytes;
        return b;
    }
    /// Slots holding an expert, summed over the pools.
    int filled() const {
        int n = 0;
        for (int p = 0; p < n_pools; ++p) n += pools[p].next_free;
        return n;
    }
    // CLOCK gives recently used entries a second chance before eviction.
    std::vector<int32_t> key_of;           ///< [n_slots], which (block, expert) a slot holds, -1 = free
    std::vector<uint8_t> used;             ///< [n_slots], the second chance
    long evictions = 0;
    bool hot_cache = false, hot_cpu_cold_first = false;
    ExpertHeat heat;
    unsigned long long hot_rejected = 0, hot_admitted = 0;
    std::vector<uint32_t> claimed;         ///< the group that last took a slot, so CLOCK cannot evict one
    uint32_t group_mark = 0;               ///< this group's stamp
    long hits = 0, misses = 0;
    unsigned long long h2d_bytes = 0, d2d_bytes = 0;
    // Where a fetch's own time goes, so "the expert loop is slow" can be attributed instead of guessed at.
    double t_wait = 0.0;   ///< blocked on this way's previous copy
    double t_read = 0.0;   ///< the memcpy out of the mapping, which is where a cold page shows up
    double t_post = 0.0;   ///< enqueueing the three copies and the events
    long n_fetch = 0;


    struct AsyncLayer {
        Gguf* file=nullptr; int block=-1,pool=-1;
        uint64_t base[3]={}; std::size_t stride[3]={};
        char* destination[3]={}; std::size_t destination_stride[3]={};
        std::size_t host_stride=0,host_plane[3]={};
        ExpertAsyncMailbox* host=nullptr; ExpertAsyncGroup group{};
        std::atomic<uint32_t> served{0};
        cpu::NativeFmt cpu_fmt{};
        float* cpu_input_host=nullptr;
        float* cpu_output_host=nullptr;
        float* cpu_output_device=nullptr;
        int cpu_dim=0;
        std::atomic<int> offload_rem{0};   ///< Plan 3 X1: joins concurrent cpu_thread + peer_thread before cpu_ready
        unsigned long long* split_stats_host=nullptr;   ///< mapped [ta, tw]; null unless a split mode asked
        ~AsyncLayer(){
            // stop_async has joined supply workers and drained all GPU work before descriptors retire.
            if(group.shared_stream)cudaStreamSynchronize(static_cast<cudaStream_t>(group.shared_stream));
            if(group.shared_fork_event)cudaEventDestroy(static_cast<cudaEvent_t>(group.shared_fork_event));
            if(group.shared_join_event)cudaEventDestroy(static_cast<cudaEvent_t>(group.shared_join_event));
            if(group.shared_stream)cudaStreamDestroy(static_cast<cudaStream_t>(group.shared_stream));
            if(group.shared_q8)cudaFree(group.shared_q8);
            if(split_stats_host)cudaFreeHost(split_stats_host);
            if(cpu_output_device)cudaFree(cpu_output_device);
            if(cpu_output_host)cudaFreeHost(cpu_output_host);
            if(cpu_input_host)cudaFreeHost(cpu_input_host);
            if(group.hit_index)cudaFree(group.hit_index);if(group.miss_index)cudaFree(group.miss_index);if(host)cudaFreeHost(host);
        }
    };
    std::vector<std::unique_ptr<AsyncLayer>> async_layers;
    std::thread async_thread;
    struct alignas(64) ReadyPlane { std::atomic<uint32_t> value{0}; };
    ReadyPlane producer_ready[kWays*3];
    std::thread async_producer;
    std::mutex producer_mutex;
    std::condition_variable producer_cv;
    bool producer_stop=false,producer_pending=false,async_parallel_pipeline=false;
    AsyncLayer* producer_layer=nullptr;
    std::vector<Miss> producer_misses;
    const void* producer_sources[kWays][3]={};
    std::atomic<bool> producer_done{true},producer_bad{false};
    long producer_groups=0,producer_experts=0;
    int producer_abort_plane=-1;
    std::atomic<bool> async_stop{false},async_started{false},async_active{false};
    std::atomic<uint32_t> async_failed{0};
    bool async_initialized=false,async_direct=false;
    int async_device=0,async_k=16,async_abort_layer=-1;
    uint32_t async_abort_epoch=1;
    // The CPU pool belongs to its own coordinator, never to the staging Pool.
    // Plan 3 T3: 2-deep CPU job ring queue eliminates "CPU queue busy" during overlapped layers/groups.
    struct CpuJobItem {
        AsyncLayer* layer=nullptr;
        uint32_t epoch=0, mask=0;
        int ids[kWays]={};
        std::chrono::steady_clock::time_point submitted{};
    };
    std::unique_ptr<CpuExperts> cpu_experts;
    std::thread cpu_thread;
    std::mutex cpu_mutex;
    std::condition_variable cpu_cv;
    bool cpu_stop=false;
    CpuJobItem cpu_queue[2];
    int cpu_q_head=0, cpu_q_tail=0, cpu_q_count=0;
    // Plan 3 X1+X2+X3: dedicated peer compute thread so CUDA1 / RemotePeer overlaps CPU math 100%!
    std::thread peer_thread;
    std::mutex peer_mutex;
    std::condition_variable peer_cv;
    bool peer_stop=false;
    CpuJobItem peer_queue[2];
    int peer_q_head=0, peer_q_tail=0, peer_q_count=0;
    cudaStream_t peer_copy=nullptr;
    int cpu_max=0;
    bool cpu_cache_first=true;
    // Split cache misses between CPU execution and GPU uploads using measured branch costs.
    enum class CpuSplit { Fixed, Ratio, Auto };
    CpuSplit cpu_split=CpuSplit::Fixed;
    double cpu_gpu_frac=0.55;     ///< the GPU's share of the misses for `ratio`, and `auto`'s cold start
    strata::hy4_flash::PcieModel cpu_cost{};   ///< owned by async_loop: it alone picks, samples and solves
    CpuSplitFit cpu_fit{};
    CpuSplitProbe cpu_probe{};
    // The last decision, written by `choose_cpu` and read by `async_loop` when it samples. Both run on the
    // async thread, in that order, within one layer - no synchronisation and no staleness across layers.
    int split_nmiss=0;            ///< misses this layer had
    int split_cpu_n=0;            ///< experts actually given to the CPU, after every clamp
    // Measure CPU work through publication of the resulting rows to device memory.
    std::chrono::steady_clock::time_point cpu_submit_at{};
    std::atomic<unsigned long long> cpu_branch_us{0};   ///< published by the worker, read after `done`
    std::atomic<uint32_t> cpu_branch_epoch{0};          ///< which epoch `cpu_branch_us` belongs to
    unsigned long long split_samples=0,split_solves=0,split_fallbacks=0;
    bool cpu_gpu_quant=true; // CPU rows always use the GPU activation block (rule E)
    cudaStream_t cpu_copy=nullptr;
    std::atomic<unsigned long long> cpu_jobs{0}, cpu_result_bytes{0};
    std::atomic<unsigned long long> cpu_compute_us{0};
    bool async_device_plan=false,async_map_dirty=true;
    uint64_t async_dirty_mask=0;
    int32_t* async_device_slots=nullptr;
    int32_t* async_map_pinned=nullptr;
    std::size_t async_map_count=0;
    uint32_t* async_epoch_arena=nullptr; // one allocation; descriptor epochs never reset between requests
    bool async_device_epoch=false;
    unsigned long long async_fast_groups=0,async_fallback_groups=0,async_false_negative_groups=0;
    unsigned long long async_map_bytes=0,async_map_uploads=0,async_map_reentries=0;

    bool enqueue_device_map() {
        if(!async_device_plan)return true;
        if(!async_map_dirty && async_dirty_mask==0)return true;
        if(!async_device_slots || !async_map_pinned || async_map_count!=slot_of.size())return false;
        OffloadNvtx mark("hy4-flash.async_map_h2d");
        if(async_map_dirty || n_expert<=0) {
            const std::size_t bytes=async_map_count*sizeof(int32_t);
            std::memcpy(async_map_pinned,slot_of.data(),bytes);
            if(cudaMemcpyAsync(async_device_slots,async_map_pinned,bytes,cudaMemcpyHostToDevice,copy)!=cudaSuccess)return false;
            async_map_dirty=false;
            async_dirty_mask=0;
            async_map_bytes+=bytes;++async_map_uploads;
            return true;
        }
        uint64_t mask=async_dirty_mask;
        const std::size_t row_bytes=(std::size_t)n_expert*sizeof(int32_t);
        while(mask) {
            int blk=0;
            while(((mask>>blk)&1ULL)==0)++blk;
            mask&=~(1ULL<<blk);
            const std::size_t off=(std::size_t)blk*(std::size_t)n_expert;
            if(off+(std::size_t)n_expert>async_map_count)continue;
            std::memcpy(async_map_pinned+off,slot_of.data()+off,row_bytes);
            if(cudaMemcpyAsync(async_device_slots+off,async_map_pinned+off,row_bytes,cudaMemcpyHostToDevice,copy)!=cudaSuccess)return false;
            async_map_bytes+=row_bytes;++async_map_uploads;
        }
        async_dirty_mask=0;
        return true;
    }
    bool upload_device_map() {
        if(!async_device_plan)return true;
        if(!enqueue_device_map())return false;
        return cudaStreamSynchronize(copy)==cudaSuccess;
    }
    void report_device_plan() const {
        std::fprintf(stderr,"HY4_FLASH_DEVICE_PLAN_COUNTERS fast=%llu fallback=%llu false_negative=%llu map_uploads=%llu map_bytes=%llu reentries=%llu\n",
                     async_fast_groups,async_fallback_groups,async_false_negative_groups,async_map_uploads,async_map_bytes,async_map_reentries);
    }


    static uint32_t flag_load(const volatile uint32_t* p) { return own::load_acquire(p); }
    static void flag_store(volatile uint32_t* p, uint32_t x) { std::atomic_thread_fence(std::memory_order_seq_cst); own::store_release(p, x); }

    // CPU metadata has exactly one owner during decode. Claim every existing reader before CLOCK
    // chooses any write destination; router rank order must not make a later hit evictable.
    bool plan_slots(int block_id, int pi, const int32_t* ids, int k,
                    std::vector<int32_t>& indices, std::vector<uint8_t>& is_hit,
                    std::vector<Miss>& missing, uint32_t on_cpu=0, bool hot_admission=false,
                    uint32_t force_admit=0) {
        if (pi < 0 || pi >= n_pools || k <= 0 || k > kWays) return false;
        TierPool& q = pools[pi];
        const int permanent_alloc = q.permanent_alloc();
        const int usable = q.usable_slots();
        if (++group_mark == 0) { std::fill(claimed.begin(), claimed.end(), 0); group_mark = 1; }
        indices.assign(k, -1); is_hit.assign(k, 0); missing.clear();
        if (hot_cache) {
            for (int j = 0; j < k; ++j) {
                if (ids[j] < 0 || ids[j] >= n_expert) return false;
                const std::size_t key = (std::size_t)block_id * n_expert + ids[j];
                if (key >= slot_of.size()) return false;
                heat.observe(key); // include CPU-selected misses, before any admission decision
            }
        }
        for (int j = 0; j < k; ++j) {
            if (ids[j] < 0 || ids[j] >= n_expert) return false;
            const std::size_t key = (std::size_t)block_id * n_expert + ids[j];
            if (key >= slot_of.size()) return false;
            const int slot = slot_of[key];
            if (slot < 0) continue;
            if (slot >= usable || key_of[(std::size_t)(q.g0 + slot)] != (int32_t)key) return false;
            indices[j] = slot; is_hit[j] = 1;
            claimed[(std::size_t)(q.g0 + slot)] = group_mark;
            used[(std::size_t)(q.g0 + slot)] = 1;
        }
        for (int j = 0; j < k; ++j) {
            if (is_hit[j]) { ++hits; continue; }
            ++misses;
            if (peer.ready()) {
                const std::size_t pkey = (std::size_t)block_id * n_expert + ids[j];
                if (peer_resident.size() <= pkey) peer_resident.resize(slot_of.size(), 0);
                ++peer_evals;
                if (pkey < peer_resident.size() && peer_resident[pkey]) {
                    ++peer_hits;
                } else if (!hot_admission && pkey < peer_resident.size()) {
                    // Record prefill misses so prefill_peer_arena() can preload them once before decode.
                    peer_resident[pkey] = 1;
                }
            }
            if (on_cpu & (1u << j)) continue; // no victim, slot or resident-map entry for CPU work
            int slot = -1, outgoing_key = -1;
            if (q.next_free < permanent_alloc) slot = q.next_free++;
            else {
                if (hot_cache && hot_admission) {
                    const std::size_t key = (std::size_t)block_id * n_expert + ids[j];
                    slot = heat.victim(key, q.g0, permanent_alloc, q.hot_hand, key_of, claimed, group_mark);
                    if (slot < 0 && (force_admit & (1u << j))) {
                        for (int scan = 0; scan < 2 * permanent_alloc; ++scan) {
                            const int cand = q.hand; q.hand = (q.hand + 1) % permanent_alloc;
                            if (claimed[(std::size_t)(q.g0+cand)] == group_mark) continue;
                            if (used[(std::size_t)(q.g0+cand)]) { used[(std::size_t)(q.g0+cand)] = 0; continue; }
                            slot = cand; break;
                        }
                    }
                    if (slot < 0) ++hot_rejected; else ++hot_admitted;
                } else for (int scan = 0; scan < 2 * permanent_alloc; ++scan) {
                    const int cand = q.hand; q.hand = (q.hand + 1) % permanent_alloc;
                    if (claimed[(std::size_t)(q.g0+cand)] == group_mark) continue;
                    if (used[(std::size_t)(q.g0+cand)]) { used[(std::size_t)(q.g0+cand)] = 0; continue; }
                    slot = cand; break;
                }
                if (slot >= 0) {
                    const int32_t old = key_of[(std::size_t)(q.g0+slot)];
                    outgoing_key = old;
                    if (old >= 0 && (std::size_t)old < slot_of.size()) {
                        slot_of[(std::size_t)old] = -1;
                        // D6: Delta-only slot table upload (2 KB per dirty block instead of 84 KB full table!).
                        const int old_blk = (n_expert > 0) ? (old / n_expert) : -1;
                        if (old_blk >= 0 && old_blk < 64) async_dirty_mask |= (1ULL << old_blk);
                        else async_map_dirty = true;
                        ++evictions;
                    }
                }
            }
            if (slot < 0) {
                if (q.overflow <= 0) return false;
                slot = usable + (int)(q.overflow_at++ % (unsigned)q.overflow);
            } else {
                const std::size_t key = (std::size_t)block_id * n_expert + ids[j];
                slot_of[key] = slot; key_of[(std::size_t)(q.g0+slot)] = (int32_t)key;
                if (block_id >= 0 && block_id < 64) async_dirty_mask |= (1ULL << block_id);
                else async_map_dirty = true;
                used[(std::size_t)(q.g0+slot)] = 1; claimed[(std::size_t)(q.g0+slot)] = group_mark;
            }
            indices[j] = slot; missing.push_back({ids[j],slot,(int)missing.size(),outgoing_key});
        }
        for (int j=0;j<k;++j) {
            if (on_cpu & (1u << j)) {
                if (is_hit[j] || indices[j] != -1) return false;
                continue;
            }
            const int slot=indices[j]; bool valid=slot>=0 && slot<q.n;
            if (valid && slot<usable) valid=key_of[(std::size_t)(q.g0+slot)]==block_id*n_expert+ids[j];
            else if(valid) { valid=false; for(const Miss& m:missing) if(m.slot==slot && m.expert==ids[j]) valid=true; }
            if(!valid) { std::fprintf(stderr,"CAUSAL_WRONG_SLOT block=%d rank=%d slot=%d\n",block_id,j,slot); return false; }
        }
        return true;
    }

    void async_fail(uint32_t code, const char* why) {
        uint32_t zero=0;
        if (async_failed.compare_exchange_strong(zero,code))
            std::fprintf(stderr,"HY4_FLASH_ASYNC_ERROR code=%u %s\n",code,why);
        for (auto& p:async_layers) if(p && p->host) flag_store(&p->host->error,code);
    }
    bool async_error() const { return async_failed.load(std::memory_order_acquire)!=0; }

    void producer_loop() {
        std::vector<Miss> job;job.reserve(kWays);
        for(;;) {
            AsyncLayer* a=nullptr;const void* sources[kWays][3]={};
            {
                std::unique_lock<std::mutex> lock(producer_mutex);
                producer_cv.wait(lock,[this]{return producer_stop||producer_pending;});
                if(producer_stop)return;
                a=producer_layer;job=producer_misses;
                std::memcpy(sources,producer_sources,sizeof(sources));
                producer_pending=false;
            }
            {
                OffloadNvtx producer_mark("hy4-flash.async_parallel_producer");
                pool->run((int)job.size(),[&](int i){
                    const Miss& m=job[(std::size_t)i];
                    for(int r=0;r<3;++r) {
                        if(producer_bad.load(std::memory_order_acquire))return;
                        const void* src=sources[m.pin_slot][r];
                        if(!src) {
                            auto* tmp=host.data()+(std::size_t)m.pin_slot*a->host_stride+a->host_plane[r];
                            if(!a->file->pread_at(a->base[r]+(uint64_t)m.expert*a->stride[r],tmp,a->stride[r])){
                                producer_bad.store(true,std::memory_order_release);return;
                            }
                            src=tmp;
                        }
                        {
                            OffloadNvtx mark("hy4-flash.async_parallel_plane_memcpy");
                            std::memcpy(pin[m.pin_slot][r],src,a->stride[r]);
                        }
                        producer_ready[m.pin_slot*3+r].value.store(1,std::memory_order_release);
                        if(a->block==1 && m.pin_slot*3+r==producer_abort_plane){
                            std::fprintf(stderr,"HY4_FLASH_ASYNC_PRODUCER_ABORT block=%d plane=%d\n",a->block,producer_abort_plane);
                            producer_bad.store(true,std::memory_order_release);return;
                        }
                    }
                });
            }
            // All pool callbacks have returned, not merely published their last plane. No callback
            // retains references to the immutable command when service is allowed to reuse it.
            producer_done.store(true,std::memory_order_release);
        }
    }
    bool stage_parallel_planes(AsyncLayer& a,const std::vector<Miss>& missing,const void* sources[kWays][3]) {
        if(!async_producer.joinable() || !producer_done.load(std::memory_order_acquire))return false;
        for(auto& ready:producer_ready)ready.value.store(0,std::memory_order_relaxed);
        producer_bad.store(false,std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(producer_mutex);
            producer_layer=&a;producer_misses=missing;
            std::memcpy(producer_sources,sources,sizeof(producer_sources));
            producer_done.store(false,std::memory_order_release);
            producer_pending=true;
        }
        producer_cv.notify_one();
        bool submitted[kWays*3]={};int left=(int)missing.size()*3;bool failed=false;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        {
            OffloadNvtx supply_mark("hy4-flash.async_parallel_supply");
            while(left && !failed) {
                if(producer_bad.load(std::memory_order_acquire)){failed=true;break;}
                bool progress=false;
                for(const Miss& m:missing)for(int r=0;r<3;++r) {
                    const int index=m.pin_slot*3+r;
                    if(failed || submitted[index] || !producer_ready[index].value.load(std::memory_order_acquire))continue;
                    OffloadNvtx mark("hy4-flash.async_parallel_plane_h2d");
                    if(cudaMemcpyAsync(a.destination[r]+(std::size_t)m.slot*a.destination_stride[r],
                                       pin[m.pin_slot][r],a.stride[r],cudaMemcpyHostToDevice,copy)!=cudaSuccess){failed=true;break;}
                    submitted[index]=true;--left;progress=true;h2d_bytes+=a.stride[r];
                }
                if(std::chrono::steady_clock::now()>deadline){producer_bad.store(true,std::memory_order_release);failed=true;}
                if(!progress)std::this_thread::yield();
            }
        }
        // Even an enqueue error cannot retire or destroy the command while the producer/pool reads it.
        while(!producer_done.load(std::memory_order_acquire))std::this_thread::yield();
        if(failed || producer_bad.load(std::memory_order_acquire))return false;
        ++producer_groups;producer_experts+=(long)missing.size();n_fetch+=(long)missing.size();
        if (async_device_plan && !enqueue_device_map()) return false;
        OffloadNvtx finish_mark("hy4-flash.async_parallel_copy_finish");
        return cudaStreamSynchronize(copy)==cudaSuccess;
    }

    bool stage_async(AsyncLayer& a, const std::vector<Miss>& missing) {
        if (missing.empty()) return true;
        if (exclusive) return transfer_exclusive(a.block, a.stride, missing);
        if (ssd_active && ssd_store && ssd_store->active()) {
            // Plan 3 S2-SSD: stage GPU misses from Direct-IO SSD store + VRAM->RAM put-back on eviction.
            int eids[kWays];
            const int cnt = (int)missing.size();
            for (int i = 0; i < cnt; ++i) eids[i] = missing[(std::size_t)i].expert;
            SsdExpertStore::LayerHandle lh;
            ssd_store->begin_layer(a.block, eids, cnt, lh);
            for (int i = 0; i < cnt; ++i) {
                const Miss& m = missing[(std::size_t)i];
                if (m.outgoing_key >= 0) ssd_stage_evict(m.outgoing_key, a.pool, m.slot);
                if (!ssd_store->wait_item(lh, i)) { ssd_store->release_layer(lh); return false; }
                for (int r = 0; r < 3; ++r) {
                    const uint8_t* src = ssd_store->plane_ptr(lh, i, r);
                    std::memcpy(pin[m.pin_slot][r], src, a.stride[r]);
                    if (cudaMemcpyAsync(a.destination[r] + (std::size_t)m.slot * a.destination_stride[r],
                                        pin[m.pin_slot][r], a.stride[r], cudaMemcpyHostToDevice, copy) != cudaSuccess) {
                        ssd_store->release_layer(lh);
                        return false;
                    }
                    h2d_bytes += a.stride[r];
                }
            }
            n_fetch += (long)cnt;
            if (async_device_plan && !enqueue_device_map()) { ssd_store->release_layer(lh); return false; }
            const bool ok = (cudaStreamSynchronize(copy) == cudaSuccess);
            ssd_store->release_layer(lh);
            return ok;
        }
        const void* sources[kWays][3] = {};
        bool all_direct = async_direct;
        bool any_direct = false;
        bool plane_direct[kWays][3] = {};
        for(const Miss& m:missing) for(int r=0;r<3;++r) {
            const void* s = a.file->at(a.base[r]+(uint64_t)m.expert*a.stride[r],a.stride[r]);
            sources[m.pin_slot][r] = s;
            const bool pd = async_direct && s != nullptr && a.file->is_pinned_ptr(s, a.stride[r]);
            plane_direct[m.pin_slot][r] = pd;
            if (pd) any_direct = true; else all_direct = false;
        }
        if(!all_direct && !any_direct && async_parallel_pipeline)return stage_parallel_planes(a,missing,sources);
        // 1. Submit ALL pinned-direct planes IMMEDIATELY (26+ GB/s zero-copy DMA, zero CPU staging wait!)
        if (any_direct) {
            OffloadNvtx mark("hy4-flash.async_h2d_direct");
            for (const Miss& m : missing) for (int r = 0; r < 3; ++r) {
                if (!plane_direct[m.pin_slot][r]) continue;
                if (a.file->copy_expert_async(a.destination[r]+(std::size_t)m.slot*a.destination_stride[r],
                                              sources[m.pin_slot][r], a.stride[r], copy) != cudaSuccess) return false;
                h2d_bytes += a.stride[r];
            }
        }
        // 2. For any remaining unpinned misses, overlap staging + H2D (Plan 3 R3 when async_parallel_pipeline
        //    is active, or parallel pool->run memcpy + H2D).
        if (!all_direct) {
            if (async_parallel_pipeline) {
                std::vector<Miss> unpinned_m;
                unpinned_m.reserve(missing.size());
                for (const Miss& m : missing)
                    if (!plane_direct[m.pin_slot][0] || !plane_direct[m.pin_slot][1] || !plane_direct[m.pin_slot][2])
                        unpinned_m.push_back(m);
                if (!unpinned_m.empty()) {
                    if (!stage_parallel_planes(a, unpinned_m, sources)) return false;
                    return true;
                }
            }
            OffloadNvtx mark("hy4-flash.async_mmap_to_pinned");
            std::atomic<bool> bad{false};
            pool->run((int)missing.size(), [&](int i) {
                const Miss& m = missing[(std::size_t)i];
                for (int r = 0; r < 3; ++r) {
                    if (plane_direct[m.pin_slot][r]) continue;
                    const void* src = sources[m.pin_slot][r];
                    if (!src) {
                        auto* tmp = host.data()+(std::size_t)m.pin_slot*a.host_stride+a.host_plane[r];
                        if (!a.file->pread_at(a.base[r]+(uint64_t)m.expert*a.stride[r], tmp, a.stride[r])) {
                            bad.store(true); return;
                        }
                        src = tmp;
                    }
                    std::memcpy(pin[m.pin_slot][r], src, a.stride[r]);
                }
            });
            if (bad.load()) return false;
            OffloadNvtx mark2("hy4-flash.async_h2d_staged");
            for (const Miss& m : missing) for (int r = 0; r < 3; ++r) {
                if (plane_direct[m.pin_slot][r]) continue;
                if (cudaMemcpyAsync(a.destination[r]+(std::size_t)m.slot*a.destination_stride[r],
                                    pin[m.pin_slot][r], a.stride[r], cudaMemcpyHostToDevice, copy) != cudaSuccess)
                    return false;
                h2d_bytes += a.stride[r];
            }
        }
        n_fetch+=(long)missing.size();
        if (async_device_plan && !enqueue_device_map()) return false;
        // B is completion, not submission. This CPU worker may block while GPU resident work runs.
        return cudaStreamSynchronize(copy)==cudaSuccess;
    }

    uint32_t choose_cpu(const AsyncLayer& a, const int32_t* ids) {
        if (!cpu_max) return 0;
        int limit=cpu_max;
        int missing=0;
        for(int j=0;j<async_k;++j) {
            const int id=ids[j];
            if(id>=0 && id<n_expert && slot_of[(std::size_t)a.block*n_expert+id]<0)++missing;
        }
        if(cpu_split!=CpuSplit::Fixed && missing>0) {
            const int gpu_ratio=(int)((double)missing*cpu_gpu_frac);
            int gpu=gpu_ratio;
            if(cpu_split==CpuSplit::Auto) {
                gpu=cpu_cost.pick(missing,gpu_ratio);
                if(gpu<0)gpu=0; else if(gpu>missing)gpu=missing;
            }
            limit=std::min(limit,missing-gpu);
            if(limit<0)limit=0;
        }
        int cpu_capacity=std::min(cpu_max,missing);
        if(cpu_cache_first) {
            const TierPool& q=pools[a.pool];
            const int free=std::max(0,q.permanent_alloc()-q.next_free);
            cpu_capacity=std::min(cpu_capacity,std::max(0,missing-free));
            limit=std::min(limit,cpu_capacity);
        }
        if(cpu_probe.enabled) limit=cpu_probe.choose(limit,cpu_capacity,cpu_cost);
        split_nmiss=missing;
        // Plan 3 R4: route unpinned misses to CPU first when host RAM is partially page-locked.
        static const bool prefer_unpinned_env = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_CPU_PREFER_UNPINNED");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const bool prefer_unpinned = !ssd_active && prefer_unpinned_env && has_partial_host_pin(a.file);
        uint32_t mask=0; int n=0;
        if (hot_cache && hot_cpu_cold_first) {
            for (; n < limit; ++n) {
                int best = -1; uint16_t least = 0; bool best_unpinned = false;
                for (int j = async_k - 1; j >= 0; --j) {
                    if (mask & (1u << j)) continue;
                    const int id = ids[j];
                    if (id < 0 || id >= n_expert) continue;
                    const std::size_t key = (std::size_t)a.block * n_expert + id;
                    if (slot_of[key] >= 0) continue;
                    const bool unp = prefer_unpinned && !is_expert_pinned_host(a.file, a.block, id, a.base[0], a.stride[0]);
                    const uint16_t score = heat.score(key);
                    if (best < 0 || (unp && !best_unpinned) || (unp == best_unpinned && score < least)) {
                        best = j; least = score; best_unpinned = unp;
                    }
                }
                if (best < 0) break;
                mask |= 1u << best;
            }
            split_cpu_n=n;
            return mask;
        }
        const int n_passes = prefer_unpinned ? 2 : 1;
        for (int pass = 0; pass < n_passes && n < limit; ++pass) {
            for(int j=async_k-1;j>=0 && n<limit;--j) {
                if (mask & (1u << j)) continue;
                const int id=ids[j];
                if(id<0 || id>=n_expert) continue;
                if(slot_of[(std::size_t)a.block*n_expert+id]>=0) continue;
                if (prefer_unpinned && pass == 0 && is_expert_pinned_host(a.file, a.block, id, a.base[0], a.stride[0]))
                    continue;
                mask|=1u<<j;++n;
            }
        }
        split_cpu_n=n;
        return mask;
    }
    bool submit_cpu(AsyncLayer& a,uint32_t epoch,uint32_t mask,const int32_t* ids) {
        std::unique_lock<std::mutex> lock(cpu_mutex);
        cpu_cv.wait(lock,[this]{return cpu_stop || cpu_q_count < 2;});
        if(cpu_stop)return false;
        auto& item=cpu_queue[cpu_q_tail];
        item.layer=&a; item.epoch=epoch; item.mask=mask;
        std::copy(ids,ids+async_k,item.ids);
        item.submitted=std::chrono::steady_clock::now();
        cpu_q_tail=(cpu_q_tail+1)&1;
        ++cpu_q_count;
        cpu_cv.notify_one();
        return true;
    }
    bool submit_peer(AsyncLayer& a,uint32_t epoch,uint32_t mask,const int32_t* ids) {
        std::unique_lock<std::mutex> lock(peer_mutex);
        peer_cv.wait(lock,[this]{return peer_stop || peer_q_count < 2;});
        if(peer_stop)return false;
        auto& item=peer_queue[peer_q_tail];
        item.layer=&a; item.epoch=epoch; item.mask=mask;
        std::copy(ids,ids+async_k,item.ids);
        item.submitted=std::chrono::steady_clock::now();
        peer_q_tail=(peer_q_tail+1)&1;
        ++peer_q_count;
        peer_cv.notify_one();
        return true;
    }
    uint32_t choose_peer_and_upload(const AsyncLayer& a, const int32_t* ids, uint32_t on_cpu, uint32_t* promoted_mask = nullptr) {
        if (promoted_mask) *promoted_mask = 0;
        if (peer_failed.load(std::memory_order_acquire)) return 0;
        if ((!peer.ready() && !remote_peer_active) || !a.cpu_input_host || !a.cpu_output_host || !a.cpu_output_device) return 0;
        if (!remote_peer_active && peer_ptr.empty() && peer_slot.empty()) return 0;
        static const int promote_hits = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_PROMOTE_HITS");
            return v ? std::atoi(v) : 4;
        }();
        static const int max_promote_tok = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_MAX_PROMOTE_PER_TOK");
            return v ? std::max(0, std::atoi(v)) : 2;
        }();
        if (peer_hit_count.size() < slot_of.size()) peer_hit_count.resize(slot_of.size(), 0);
        uint32_t pmask = 0;
        for (int j = 0; j < async_k; ++j) {
            if (on_cpu & (1u << j)) continue;
            const int id = ids[j];
            if (id < 0 || id >= n_expert) continue;
            const std::size_t pkey = (std::size_t)a.block * n_expert + id;
            if (pkey >= slot_of.size()) continue;
            if (slot_of[pkey] >= 0) {
                peer_hit_count[pkey] = 0;
                continue;
            }
            if (remote_peer_active && remote_peer && remote_peer->connected()) {
                pmask |= 1u << j;
                continue;
            }
            const bool has_peer = (pkey < peer_slot.size() && peer_slot[pkey] >= 0) ||
                                  (pkey < peer_ptr.size() && peer_ptr[pkey] != nullptr);
            if (has_peer) {
                if (promote_hits > 0 && peer_promoted_tok < max_promote_tok) {
                    if (peer_hit_count[pkey] < 65535u) ++peer_hit_count[pkey];
                    if (peer_hit_count[pkey] >= (uint16_t)promote_hits) {
                        peer_hit_count[pkey] = 0;
                        ++peer_promotions;
                        ++peer_promoted_tok;
                        // Plan 3 X1 strict 1-owner eviction: release CUDA1 peer slot on promotion to CUDA0.
                        if (pkey < peer_slot.size() && peer_slot[pkey] >= 0) {
                            peer.release_pool_slot(a.pool, peer_slot[pkey]);
                            peer_slot[pkey] = -1;
                        }
                        if (pkey < peer_ptr.size()) peer_ptr[pkey] = nullptr;
                        if (promoted_mask) *promoted_mask |= (1u << j);
                        continue;
                    }
                }
                pmask |= 1u << j;
            }
        }
        return pmask;
    }
    void prefill_peer_arena_common(const std::vector<std::tuple<int, int, const Gguf*, uint64_t, uint64_t, uint64_t, std::size_t, std::size_t, std::size_t>>& layers_meta) {
        if (!peer.ready() || (!peer_slot.empty() && peer_slot.size() >= slot_of.size())) return;
        peer_ptr.assign(slot_of.size(), nullptr);
        peer_slot.assign(slot_of.size(), -1);
        if (peer_resident.size() < slot_of.size()) peer_resident.resize(slot_of.size(), 0);
        // Plan 3 X1 step 1: partition CUDA1 arena into per-format uniform 3-plane slot pools
        // so one grouped launch computes all peer experts in a layer!
        std::size_t p_strides[own::PeerDev::kMaxPeerPools][3] = {};
        int p_weights[own::PeerDev::kMaxPeerPools] = {};
        for (int p = 0; p < n_pools && p < own::PeerDev::kMaxPeerPools; ++p) {
            for (int r = 0; r < 3; ++r) p_strides[p][r] = pools[p].bytes_r[r] ? pools[p].bytes_r[r] : pools[p].stride_r[r];
            p_weights[p] = std::max(1, pools[p].n);
        }
        const bool use_pools = peer.init_pools(p_strides, p_weights, std::min(n_pools, own::PeerDev::kMaxPeerPools));
        int uploaded = 0, hot_uploaded = 0;
        auto try_upload = [&](int block_id, int pool_idx, const Gguf* file,
                              uint64_t b0, uint64_t b1, uint64_t b2,
                              std::size_t s0, std::size_t s1, std::size_t s2, int id) -> bool {
            const std::size_t pkey = (std::size_t)block_id * n_expert + id;
            if (pkey >= slot_of.size() || slot_of[pkey] >= 0 || peer_slot[pkey] >= 0 || peer_ptr[pkey] != nullptr)
                return true;
            const std::size_t total_bytes = s0 + s1 + s2;
            if (total_bytes == 0 || !file) return true;
            const uint8_t* g_src = static_cast<const uint8_t*>(file->at(b0 + (uint64_t)id * s0, s0));
            const uint8_t* u_src = static_cast<const uint8_t*>(file->at(b1 + (uint64_t)id * s1, s1));
            const uint8_t* d_src = static_cast<const uint8_t*>(file->at(b2 + (uint64_t)id * s2, s2));
            if (!g_src || !u_src || !d_src) return true;
            if (use_pools && pool_idx >= 0 && pool_idx < peer.n_peer_pools) {
                const int ps = peer.upload_to_pool(pool_idx, g_src, u_src, d_src);
                if (ps >= 0) {
                    peer_slot[pkey] = ps;
                    peer_resident[pkey] = 1;
                    peer_used_bytes += total_bytes;
                    ++uploaded;
                    return true;
                }
                return false;
            }
            if (!peer.can_fit(total_bytes)) return false;
            peer_stage.resize(total_bytes);
            std::memcpy(peer_stage.data(), g_src, s0);
            std::memcpy(peer_stage.data() + s0, u_src, s1);
            std::memcpy(peer_stage.data() + s0 + s1, d_src, s2);
            uint8_t* dst = peer.upload_expert(peer_stage.data(), total_bytes);
            if (dst != nullptr) {
                peer_ptr[pkey] = dst;
                peer_resident[pkey] = 1;
                peer_used_bytes += total_bytes;
                ++uploaded;
                return true;
            }
            return false;
        };
        std::vector<std::pair<std::size_t, int>> cands;
        for (std::size_t li = 0; li < layers_meta.size(); ++li) {
            const int blk_id = std::get<0>(layers_meta[li]);
            for (int id = 0; id < n_expert; ++id) {
                const std::size_t pkey = (std::size_t)blk_id * n_expert + id;
                if (pkey < slot_of.size() && slot_of[pkey] < 0 &&
                    ((pkey < peer_resident.size() && peer_resident[pkey]) || (hot_cache && heat.score(pkey) > 0)))
                    cands.push_back({li, id});
            }
        }
        if (hot_cache && !cands.empty()) {
            std::stable_sort(cands.begin(), cands.end(), [&](const auto& x, const auto& y) {
                const std::size_t ka = (std::size_t)std::get<0>(layers_meta[x.first]) * n_expert + x.second;
                const std::size_t kb = (std::size_t)std::get<0>(layers_meta[y.first]) * n_expert + y.second;
                return heat.score(ka) > heat.score(kb);
            });
        }
        for (const auto& c : cands) {
            const auto& lm = layers_meta[c.first];
            if (try_upload(std::get<0>(lm), std::get<1>(lm), std::get<2>(lm),
                           std::get<3>(lm), std::get<4>(lm), std::get<5>(lm),
                           std::get<6>(lm), std::get<7>(lm), std::get<8>(lm), c.second))
                ++hot_uploaded;
        }
        for (int id = 0; id < n_expert; ++id) {
            bool any_room = false;
            for (const auto& lm : layers_meta) {
                if (try_upload(std::get<0>(lm), std::get<1>(lm), std::get<2>(lm),
                               std::get<3>(lm), std::get<4>(lm), std::get<5>(lm),
                               std::get<6>(lm), std::get<7>(lm), std::get<8>(lm), id))
                    any_room = true;
            }
            if (!any_room) break;
        }
        std::fprintf(stderr, "hy4_flash: CUDA1 (peer %s) prefilled %d experts (%d hot, %.2f / %.2f GiB)\n",
                     use_pools ? "grouped-pools" : "flat", uploaded, hot_uploaded,
                     double(peer_used_bytes) / double(1ull << 30), double(peer.exp_bytes) / double(1ull << 30));
    }
    void prefill_peer_arena() {
        std::vector<std::tuple<int, int, const Gguf*, uint64_t, uint64_t, uint64_t, std::size_t, std::size_t, std::size_t>> meta;
        for (const auto& lp : async_layers) {
            if (!lp) continue;
            meta.emplace_back(lp->block, lp->pool, lp->file, lp->base[0], lp->base[1], lp->base[2],
                              lp->stride[0], lp->stride[1], lp->stride[2]);
        }
        prefill_peer_arena_common(meta);
    }
    void prefill_peer_arena_from_window() {
        std::vector<std::tuple<int, int, const Gguf*, uint64_t, uint64_t, uint64_t, std::size_t, std::size_t, std::size_t>> meta;
        for (const auto& lp : window_exec.layers) {
            if (!lp) continue;
            meta.emplace_back(lp->block, lp->pool, gg, lp->base[0], lp->base[1], lp->base[2],
                              lp->stride[0], lp->stride[1], lp->stride[2]);
        }
        prefill_peer_arena_common(meta);
    }
    void peer_loop() {
        struct ScopedPeerPin {
            cpu::ThreadAffinity prev;
            explicit ScopedPeerPin(int core) : prev(core >= 0 ? cpu::pin_current_thread(core) : cpu::ThreadAffinity{}) {}
            ~ScopedPeerPin() { cpu::restore_thread_affinity(prev); }
        } pin_guard(cpu::service_thread_core(2));
        if (cudaSetDevice(async_device) != cudaSuccess) { async_fail(24, "peer worker cudaSetDevice"); return; }
        for (;;) {
            CpuJobItem job;
            {
                std::unique_lock<std::mutex> lock(peer_mutex);
                peer_cv.wait(lock, [&] { return peer_stop || peer_q_count > 0; });
                if (peer_stop && peer_q_count == 0) return;
                job = peer_queue[peer_q_head];
                peer_q_head = (peer_q_head + 1) & 1;
                --peer_q_count;
                peer_cv.notify_all();
            }
            AsyncLayer* a = job.layer;
            const uint32_t epoch = job.epoch, mask = job.mask;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (flag_load(&a->host->input_ready) < epoch && !async_error() && !async_stop.load()) {
                if (std::chrono::steady_clock::now() > deadline) { async_fail(25, "peer input timeout"); break; }
                std::this_thread::yield();
            }
            if (async_error() || async_stop.load()) continue;
            try {
                int peer_ranks[kWays], peer_eids[kWays];
                int32_t g_slots[kWays];
                const uint8_t* peer_blobs[kWays] = {};
                int np = 0;
                bool all_pooled = peer.grouped_ready && a->pool >= 0 && a->pool < peer.n_peer_pools && !peer_slot.empty();
                for (int j = 0; j < async_k; ++j) {
                    if (!(mask & (1u << j))) continue;
                    peer_ranks[np] = j;
                    peer_eids[np] = job.ids[j];
                    const std::size_t pkey = (std::size_t)a->block * n_expert + job.ids[j];
                    g_slots[np] = (pkey < peer_slot.size()) ? peer_slot[pkey] : -1;
                    peer_blobs[np] = (pkey < peer_ptr.size()) ? peer_ptr[pkey] : nullptr;
                    if (g_slots[np] < 0) all_pooled = false;
                    ++np;
                }
                const int dim = a->cpu_dim;
                bool peer_ok = false;
                if (np > 0 && !peer_failed.load(std::memory_order_acquire)) {
                    if (remote_peer_active && remote_peer && remote_peer->connected()) {
                        std::vector<float> tmp_out((std::size_t)np * dim);
                        peer_ok = remote_peer->compute_experts(a->block, peer_eids, np, dim,
                                                               a->cpu_input_host, tmp_out.data());
                        if (peer_ok) {
                            for (int i = 0; i < np; ++i)
                                std::memcpy(a->cpu_output_host + (std::size_t)peer_ranks[i] * dim,
                                            tmp_out.data() + (std::size_t)i * dim, (std::size_t)dim * sizeof(float));
                            peer_compute_experts.fetch_add((uint64_t)np, std::memory_order_relaxed);
                        }
                    } else if (peer.ready()) {
                        const int n_ff = (int)a->cpu_fmt.n_ff;
                        const int gu_type = a->cpu_fmt.gu_type;
                        const int up_type = a->cpu_fmt.effective_up_type();
                        const int d_type = a->cpu_fmt.d_type;
                        const float clamp = a->cpu_fmt.swiglu_clamp;
                        if (all_pooled && peer.h_ed_bytes >= (std::size_t)np * (std::size_t)dim * sizeof(float)) {
                            peer_ok = peer.run_grouped(a->pool, gu_type, up_type, d_type, dim, n_ff, clamp,
                                                       g_slots, np, a->cpu_input_host, 1, nullptr, peer.h_ed);
                            if (peer_ok) {
                                for (int i = 0; i < np; ++i)
                                    std::memcpy(a->cpu_output_host + (std::size_t)peer_ranks[i] * dim,
                                                peer.h_ed + (std::size_t)i * dim, (std::size_t)dim * sizeof(float));
                                peer_compute_experts.fetch_add((uint64_t)np, std::memory_order_relaxed);
                            }
                        } else {
                            own::DeviceGuard guard(peer.id);
                            peer_ok = (cudaMemcpyAsync(peer.d_out, a->cpu_input_host, (std::size_t)dim * sizeof(float),
                                                       cudaMemcpyHostToDevice, peer.st) == cudaSuccess);
                            if (peer_ok) {
                                own::quantize_act(peer.d_out, peer.d_x_q8, dim, 1, peer.st);
                                for (int i = 0; i < np && peer_ok; ++i) {
                                    const uint8_t* w_gate = peer_blobs[i];
                                    if (!w_gate) { peer_ok = false; break; }
                                    const uint8_t* w_up = w_gate + a->stride[0];
                                    const uint8_t* w_down = w_up + a->stride[1];
                                    const bool fused_gu = gu_type == up_type &&
                                        forward_t4_call::try_pair_swiglu_quant(gu_type, w_gate, w_up, peer.d_x_q8,
                                                                               peer.d_ff_q8, dim, n_ff, 1, clamp, peer.st);
                                    if (!fused_gu) {
                                        own::mmvq(gu_type, w_gate, peer.d_x_q8, peer.d_gate, dim, n_ff, 1, peer.st);
                                        own::mmvq(up_type, w_up, peer.d_x_q8, peer.d_up, dim, n_ff, 1, peer.st);
                                        if (clamp > 0.0f)
                                            own::swiglu_clamp_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, clamp, peer.st);
                                        else
                                            own::swiglu_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, peer.st);
                                    }
                                    own::mmvq(d_type, w_down, peer.d_ff_q8, peer.d_out, n_ff, dim, 1, peer.st);
                                    const std::size_t off = (std::size_t)peer_ranks[i] * dim;
                                    if (cudaMemcpyAsync(a->cpu_output_host + off, peer.d_out, (std::size_t)dim * sizeof(float),
                                                        cudaMemcpyDeviceToHost, peer.st) != cudaSuccess)
                                        peer_ok = false;
                                }
                                if (peer_ok && cudaStreamSynchronize(peer.st) != cudaSuccess) peer_ok = false;
                                if (peer_ok) peer_compute_experts.fetch_add((uint64_t)np, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                // Plan 3 X1/X2/X3: graceful CPU fallback if local CUDA1 or remote IPC/TCP peer fails!
                if (np > 0 && !peer_ok) {
                    if (!peer_failed.exchange(true, std::memory_order_acq_rel))
                        std::fprintf(stderr, "HY4_FLASH_PEER_WARN peer execution failed; falling back to local CPU\n");
                    if (!cpu_experts) {
                        const int hw = std::max(4, (int)std::thread::hardware_concurrency() / 2);
                        cpu_experts = std::make_unique<CpuExperts>(hw);
                    }
                    const uint8_t* gates[kWays] = {};
                    const uint8_t* ups[kWays] = {};
                    const uint8_t* downs[kWays] = {};
                    for (int i = 0; i < np; ++i) {
                        gates[i] = static_cast<const uint8_t*>(a->file->at(a->base[0] + (uint64_t)peer_eids[i] * a->stride[0], a->stride[0]));
                        ups[i]   = static_cast<const uint8_t*>(a->file->at(a->base[1] + (uint64_t)peer_eids[i] * a->stride[1], a->stride[1]));
                        downs[i] = static_cast<const uint8_t*>(a->file->at(a->base[2] + (uint64_t)peer_eids[i] * a->stride[2], a->stride[2]));
                        if (!gates[i] || !ups[i] || !downs[i]) throw std::runtime_error("peer CPU fallback weights unavailable");
                    }
                    std::string err;
                    if (!cpu_experts->compute(a->cpu_fmt, gates, ups, downs, peer_ranks, np, a->cpu_input_host, a->cpu_output_host, err))
                        throw std::runtime_error(err);
                }
                cudaStream_t pcopy = peer_copy ? peer_copy : cpu_copy;
                for (int i = 0; i < np; ++i) {
                    const std::size_t off = (std::size_t)peer_ranks[i] * dim;
                    if (cudaMemcpyAsync(a->cpu_output_device + off, a->cpu_output_host + off,
                                        (std::size_t)dim * sizeof(float), cudaMemcpyHostToDevice, pcopy) != cudaSuccess)
                        throw std::runtime_error("peer result upload failed");
                }
                if (cudaStreamSynchronize(pcopy) != cudaSuccess) throw std::runtime_error("peer result DMA failed");
                if (a->offload_rem.fetch_sub(1, std::memory_order_acq_rel) == 1 && !async_error())
                    flag_store(&a->host->cpu_ready, epoch);
            } catch (const std::exception& e) { async_fail(26, e.what()); }
            catch (...) { async_fail(26, "peer worker exception"); }
        }
    }
    void cpu_loop() {
        struct ScopedPin {
            cpu::ThreadAffinity prev;
            explicit ScopedPin(int core) : prev(core >= 0 ? cpu::pin_current_thread(core) : cpu::ThreadAffinity{}) {}
            ~ScopedPin() { cpu::restore_thread_affinity(prev); }
        } pin_guard(cpu::service_thread_core(0));
        if(cudaSetDevice(async_device)!=cudaSuccess){async_fail(20,"CPU worker cudaSetDevice");return;}
        for(;;) {
            CpuJobItem job;
            {
                std::unique_lock<std::mutex> lock(cpu_mutex);
                cpu_cv.wait(lock,[&]{return cpu_stop || cpu_q_count > 0;});
                if(cpu_stop && cpu_q_count == 0)return;
                job = cpu_queue[cpu_q_head];
                cpu_q_head = (cpu_q_head + 1) & 1;
                --cpu_q_count;
                cpu_cv.notify_all();
            }
            AsyncLayer* a = job.layer;
            const uint32_t epoch = job.epoch, mask = job.mask;
            const int* ids = job.ids;
            const auto submitted = job.submitted;
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(flag_load(&a->host->input_ready)<epoch && !async_error() && !async_stop.load()) {
                if(std::chrono::steady_clock::now()>deadline){async_fail(21,"CPU input timeout");break;}
                std::this_thread::yield();
            }
            if(async_error() || async_stop.load())continue;
            try {
                const uint8_t* gates[kWays]={};const uint8_t* ups[kWays]={};const uint8_t* downs[kWays]={};
                int ranks[kWays], eids[kWays], n=0;
                for(int j=0;j<async_k;++j)if(mask&(1u<<j)) {
                    const int slot_i=n++;
                    ranks[slot_i]=j;
                    eids[slot_i]=ids[j];
                    if (!ssd_active) {
                        if (exclusive) {
                            const int key = a->block * n_expert + ids[j];
                            gates[slot_i] = ram_plane(key, 0);
                            ups[slot_i] = ram_plane(key, 1);
                            downs[slot_i] = ram_plane(key, 2);
                        } else {
                            gates[slot_i]=static_cast<const uint8_t*>(a->file->at(a->base[0]+(uint64_t)ids[j]*a->stride[0],a->stride[0]));
                            ups[slot_i]=static_cast<const uint8_t*>(a->file->at(a->base[1]+(uint64_t)ids[j]*a->stride[1],a->stride[1]));
                            downs[slot_i]=static_cast<const uint8_t*>(a->file->at(a->base[2]+(uint64_t)ids[j]*a->stride[2],a->stride[2]));
                        }
                        if(!gates[slot_i] || !ups[slot_i] || !downs[slot_i])throw std::runtime_error("CPU expert weights are unavailable");
                    }
                }
                std::string err;
                const auto begin=std::chrono::steady_clock::now();
                uint64_t ssd_wait_us = 0;
                if (n > 0 && ssd_active && ssd_store && ssd_store->active()) {
                    // Plan 3 S3: kick all SSD misses at once, compute RAM-resident experts FIRST while
                    // NVMe DMA lands, then compute each SSD miss as it lands!
                    SsdExpertStore::LayerHandle lh;
                    ssd_store->begin_layer(a->block, eids, n, lh);
                    const uint8_t* rg[kWays]={}; const uint8_t* ru[kWays]={}; const uint8_t* rd[kWays]={};
                    int rr[kWays]; int n_ram = 0, pending_ssd = 0;
                    for (int i = 0; i < n; ++i) {
                        if (lh.ready_now[i]) {
                            rg[n_ram] = ssd_store->plane_ptr(lh, i, 0);
                            ru[n_ram] = ssd_store->plane_ptr(lh, i, 1);
                            rd[n_ram] = ssd_store->plane_ptr(lh, i, 2);
                            rr[n_ram] = ranks[i];
                            ++n_ram;
                        } else if (lh.slots[i] >= 0) {
                            ++pending_ssd;
                        } else {
                            ssd_store->release_layer(lh);
                            throw std::runtime_error("SSD store slot exhaustion in cpu_loop");
                        }
                    }
                    if (n_ram > 0 && !cpu_experts->compute(a->cpu_fmt, rg, ru, rd, rr, n_ram, a->cpu_input_host, a->cpu_output_host, err)) {
                        ssd_store->release_layer(lh);
                        throw std::runtime_error(err);
                    }
                    while (pending_ssd > 0) {
                        int ready_idx[kWays];
                        const int got = ssd_store->wait_next_ready(lh, ready_idx, kWays, &ssd_wait_us);
                        if (got <= 0) {
                            ssd_store->release_layer(lh);
                            throw std::runtime_error("SSD direct-IO read failed in cpu_loop");
                        }
                        for (int k = 0; k < got; ++k) {
                            const int idx = ready_idx[k];
                            rg[k] = ssd_store->plane_ptr(lh, idx, 0);
                            ru[k] = ssd_store->plane_ptr(lh, idx, 1);
                            rd[k] = ssd_store->plane_ptr(lh, idx, 2);
                            rr[k] = ranks[idx];
                        }
                        pending_ssd -= got;
                        if (!cpu_experts->compute(a->cpu_fmt, rg, ru, rd, rr, got, a->cpu_input_host, a->cpu_output_host, err)) {
                            ssd_store->release_layer(lh);
                            throw std::runtime_error(err);
                        }
                    }
                    ssd_store->release_layer(lh);
                } else if(n>0 && !cpu_experts->compute(a->cpu_fmt,gates,ups,downs,ranks,n,a->cpu_input_host,a->cpu_output_host,err)) {
                    throw std::runtime_error(err);
                }
                const auto compute_wall_us = (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now()-begin).count();
                // Plan 3 S3: exclude NVMe wait from CPU compute accounting so CpuSplitModel sees true CPU math speed.
                const unsigned long long pure_compute_us = compute_wall_us > ssd_wait_us ? (compute_wall_us - ssd_wait_us) : 0ull;
                cpu_compute_us.fetch_add(pure_compute_us,std::memory_order_relaxed);
                static const char* diag_dir=std::getenv("HY4_FLASH_CPU_DIAG_DIR");
                if(diag_dir && a->block==1 && epoch==1) {
                    const auto dump=[&](const char* name,const void* data,std::size_t bytes) {
                        const std::string path=std::string(diag_dir)+"/"+name;
                        std::FILE* f=std::fopen(path.c_str(),"wb");
                        if(!f)throw std::runtime_error("CPU diagnostic open failed");
                        const bool ok=std::fwrite(data,1,bytes,f)==bytes;
                        std::fclose(f);if(!ok)throw std::runtime_error("CPU diagnostic write failed");
                    };
                    dump("input.f32",a->cpu_input_host,a->cpu_dim*sizeof(float));
                    dump("parts.f32",a->cpu_output_host,kWays*a->cpu_dim*sizeof(float));
                    dump("ids.i32",ids,kWays*sizeof(int));
                    dump("ranks.i32",ranks,n*sizeof(int));
                    const std::string path=std::string(diag_dir)+"/meta.txt";
                    std::FILE* f=std::fopen(path.c_str(),"w");
                    if(!f)throw std::runtime_error("CPU diagnostic metadata open failed");
                    std::fprintf(f,"block %d epoch %u dim %d ff %lld gu_type %d d_type %d clamp %.9g count %d\n",
                        a->block,epoch,a->cpu_dim,(long long)a->cpu_fmt.n_ff,a->cpu_fmt.gu_type,
                        a->cpu_fmt.d_type,(double)a->cpu_fmt.swiglu_clamp,n);
                    for(int r=0;r<3;++r)std::fprintf(f,"plane %d base %llu stride %zu\n",r,(unsigned long long)a->base[r],a->stride[r]);
                    std::fclose(f);
                }
                for(int j=0;j<async_k;++j)if(mask&(1u<<j)) {
                    const std::size_t off=(std::size_t)j*a->cpu_dim;
                    if(cudaMemcpyAsync(a->cpu_output_device+off,a->cpu_output_host+off,
                        a->cpu_dim*sizeof(float),cudaMemcpyHostToDevice,cpu_copy)!=cudaSuccess)
                        throw std::runtime_error("CPU result upload failed");
                }
                if(cudaStreamSynchronize(cpu_copy)!=cudaSuccess)throw std::runtime_error("CPU result DMA failed");
                cpu_jobs.fetch_add(n,std::memory_order_relaxed);
                cpu_result_bytes.fetch_add((unsigned long long)n*a->cpu_dim*sizeof(float),std::memory_order_relaxed);
                const auto branch_wall_us = (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now()-submitted).count();
                const unsigned long long pure_branch_us = branch_wall_us > ssd_wait_us ? (branch_wall_us - ssd_wait_us) : 0ull;
                cpu_branch_us.store(pure_branch_us,std::memory_order_relaxed);
                cpu_branch_epoch.store(epoch,std::memory_order_release);
                if(a->offload_rem.fetch_sub(1,std::memory_order_acq_rel)==1 && !async_error())
                    flag_store(&a->host->cpu_ready,epoch);
            } catch(const std::exception& e) {async_fail(22,e.what());}
            catch(...) {async_fail(22,"CPU expert worker exception");}
        }
    }

    void async_loop() {
        struct ScopedPin {
            cpu::ThreadAffinity prev;
            explicit ScopedPin(int core) : prev(core >= 0 ? cpu::pin_current_thread(core) : cpu::ThreadAffinity{}) {}
            ~ScopedPin() { cpu::restore_thread_affinity(prev); }
        } pin_guard(cpu::service_thread_core(1));
        if(cudaSetDevice(async_device)!=cudaSuccess) {async_fail(1,"worker cudaSetDevice");async_started.store(true);return;}
        async_started.store(true,std::memory_order_release);
        std::vector<int32_t> indices;std::vector<uint8_t> hit;std::vector<Miss> missing;
        indices.reserve(kWays);hit.reserve(kWays);missing.reserve(kWays);
        std::size_t cursor=0;
        while(cursor<async_layers.size() && !async_layers[cursor])++cursor;
        if(cursor==async_layers.size()){async_fail(10,"no async layers");return;}
        const std::size_t first=cursor;
        // Plan 3 S1: auto-enable prefetch_cold_ranges() when RAM < expert file size (keep =0 override!).
        const bool prefetch_cold_on = [&]() {
            if (const char* e = std::getenv("STRATA_HY4_FLASH_PREFETCH_COLD")) return std::atoi(e) != 0;
            if (ssd_active || exclusive) return false;
            HostMemory hm{};
            if (!host_available_memory(hm) || hm.available == 0) return false;
            uint64_t total_exp_bytes = 0;
            for (const auto& al : async_layers) {
                if (al) total_exp_bytes += (uint64_t)(al->stride[0] + al->stride[1] + al->stride[2]) * (uint64_t)n_expert;
            }
            return total_exp_bytes > hm.available;
        }();
        // Plan 3 T1: last token's routed expert ids per layer to drive next-layer background copy hints.
        std::vector<std::array<int32_t, kWays>> prev_ids(async_layers.size());
        std::vector<uint8_t> have_prev(async_layers.size(), 0);
        auto last_work = std::chrono::steady_clock::now();
        while(!async_stop.load(std::memory_order_acquire)) {
            if(async_error()){async_active.store(false,std::memory_order_release);std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
            AsyncLayer& a=*async_layers[cursor];
            const uint32_t request=flag_load(&a.host->request);
            if(request==a.served.load(std::memory_order_acquire)){
                // D13: Sleep idle helper thread after 20 ms without work instead of burning 100% CPU.
                if (std::chrono::steady_clock::now() - last_work >= std::chrono::milliseconds(20)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                } else {
                    std::this_thread::yield();
                }
                continue;
            }
            last_work = std::chrono::steady_clock::now();
            async_active.store(true,std::memory_order_release);
            t1_join(false);
            if(cursor == first) {
                peer_promoted_tok = 0;
                t1.cooldown.advance_round();
                t1.round_submitted = 0;
                // M5: Tick SSD store LRU/heat clock once per decoded token (not 41x per layer!).
                if (ssd_active && ssd_store && ssd_store->active()) ssd_store->advance_token(1);
            }
            if(request!=a.served.load()+1 || request==0){async_fail(2,"non-monotonic request epoch");break;}
            int32_t ids[kWays],snapshot[kWays];
            const bool fast=async_device_plan && flag_load(&a.host->fast_epoch)==request;
            const volatile int32_t* published_ids=a.host->ids;
            const volatile int32_t* published_hits=a.host->hit;
            for(int j=0;j<async_k;++j){ids[j]=published_ids[j];snapshot[j]=fast?published_hits[j]:-1;}
            if(fast) {
                const TierPool& q=pools[a.pool];const int permanent=q.permanent_alloc();
                bool valid=true;
                for(int j=0;j<async_k;++j) {
                    const int id=ids[j],slot=snapshot[j];
                    if(id<0 || id>=n_expert || slot<0 || slot>=permanent){valid=false;break;}
                    const std::size_t key=(std::size_t)a.block*n_expert+id;
                    if(key>=slot_of.size() || slot_of[key]!=slot || key_of[(std::size_t)(q.g0+slot)]!=(int32_t)key){valid=false;break;}
                }
                if(!valid){async_fail(11,"GPU all-hit owner snapshot mismatch");break;}
            }
            const uint32_t on_cpu=fast?0:choose_cpu(a,ids);
            uint32_t peer_promoted=0;
            const uint32_t on_peer=(fast||(!peer.ready() && !remote_peer_active))?0:choose_peer_and_upload(a,ids,on_cpu,&peer_promoted);
            const uint32_t off_mask=on_cpu|on_peer;
            { OffloadNvtx mark("hy4-flash.async_cache_plan");
              if(!plan_slots(a.block,a.pool,ids,async_k,indices,hit,missing,off_mask,true,peer_promoted)){async_fail(3,"slot plan invariant");break;} }
            if (!fast && prefetch_cold_on && !ssd_active && !exclusive && (!missing.empty() || off_mask != 0)) {
                // Plan 3 S1 Wave-1 OS batch page-in hint for mapped files when RAM < file size.
                std::pair<const void*, std::size_t> cr[kWays * 3];
                std::size_t ncr = 0;
                for (int j = 0; j < async_k; ++j) {
                    if (hit[j]) continue;
                    for (int r = 0; r < 3; ++r)
                        if (const void* p = a.file->at(a.base[r] + (uint64_t)ids[j] * a.stride[r], a.stride[r]))
                            cr[ncr++] = {p, a.stride[r]};
                }
                if (ncr > 0) prefetch_cold_ranges(cr, ncr);
            }
            if(fast) {
                bool valid=missing.empty();
                for(int j=0;j<async_k;++j)valid=valid && hit[j] && indices[j]==snapshot[j];
                if(!valid){async_fail(12,"GPU all-hit differs from CPU policy");break;}
                ++async_fast_groups;
            } else {
                ++async_fallback_groups;
                if(async_device_plan && missing.empty() && !off_mask)++async_false_negative_groups;
                for(int j=0;j<async_k;++j){a.host->hit[j]=hit[j]?indices[j]:-1;a.host->miss[j]=hit[j]?-1:indices[j];}
            }
            static const bool skip_idle_miss = [] {
                const char* e = std::getenv("STRATA_HY4_FLASH_SKIP_IDLE_MISS");
                return !e || std::atoi(e) != 0;
            }();
            const bool inject=async_abort_layer==a.block && request==async_abort_epoch;
            const bool idle_miss_pub = skip_idle_miss && !fast && !inject && missing.empty();
            a.host->cpu_mask=off_mask;
            flag_store(&a.host->plan_ready,request);
            if(idle_miss_pub) flag_store(&a.host->miss_ready,request);
            // Plan 3 X1: dispatch CPU thread and dedicated Peer thread CONCURRENTLY!
            const int branches = (on_cpu ? 1 : 0) + (on_peer ? 1 : 0);
            if (branches > 0) {
                a.offload_rem.store(branches, std::memory_order_release);
                if (on_peer && !submit_peer(a, request, on_peer, ids)) { async_fail(27, "peer queue busy"); break; }
                if (on_cpu && !submit_cpu(a, request, on_cpu, ids)) { async_fail(23, "CPU queue busy"); break; }
            }
            if(inject || (!fast && !stage_async(a,missing))){async_fail(4,inject?"injected supply abort":"staging or DMA failed");break;}
            if(exclusive && async_device_plan && !missing.empty() && !upload_device_map()){
                async_fail(13,"device residency map upload failed");break;
            }
            if(!idle_miss_pub) flag_store(&a.host->miss_ready,request);
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(flag_load(&a.host->done)!=request && !async_stop.load() && !async_error()) {
                if(std::chrono::steady_clock::now()>deadline){async_fail(7,"GPU done timeout");break;}
                std::this_thread::yield();
            }
            if(async_error())break;
            if(cpu_split!=CpuSplit::Fixed && a.split_stats_host!=nullptr && !fast && split_nmiss>0) {
                const unsigned long long ta=a.split_stats_host[0],tw=a.split_stats_host[1];
                const int gpu_n=split_nmiss-split_cpu_n;
                double cpu_ms=0.0;
                bool have_cpu=split_cpu_n==0;
                if(split_cpu_n>0 && cpu_branch_epoch.load(std::memory_order_acquire)==request) {
                    cpu_ms=(double)cpu_branch_us.load(std::memory_order_relaxed)*1e-3;
                    have_cpu=true;
                }
                const bool gpu_ok=ta!=0 && tw>=ta && (tw-ta)<=1000000000ull;
                if(gpu_ok && have_cpu) {
                    if(cpu_probe.enabled) cpu_probe.observe(cpu_cost,split_cpu_n,gpu_n,cpu_ms);
                    cpu_fit.sample(cpu_cost,split_cpu_n,gpu_n,cpu_ms,(double)(tw-ta)*1e-6);
                    ++split_samples;
                    if((split_samples&15u)==0){cpu_fit.solve(cpu_cost);++split_solves;}
                } else ++split_fallbacks;
                a.split_stats_host[0]=a.split_stats_host[1]=0;
            }
            a.served.store(request,std::memory_order_release);
            for (int j = 0; j < async_k; ++j) prev_ids[cursor][(std::size_t)j] = ids[j];
            have_prev[cursor] = 1;
            do {++cursor;} while(cursor<async_layers.size() && !async_layers[cursor]);
            if(cursor==async_layers.size())cursor=first;
            // Plan 3 T1 + ARCH-12: queue next+1 layer's hottest NON-RESIDENT experts into background landing slots.
            if (t1.enabled && !t1.paused.load(std::memory_order_acquire) && hot_cache && async_layers[cursor]) {
                std::size_t look = cursor;
                do { ++look; if (look == async_layers.size()) look = first; }
                while (look != cursor && !async_layers[look]);
                const int next_blk = async_layers[look] ? async_layers[look]->block : async_layers[cursor]->block;
                const std::size_t base_k = (std::size_t) next_blk * (std::size_t) n_expert;
                int best_e[4] = {-1, -1, -1, -1};
                float best_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int e = 0; e < n_expert; ++e) {
                    const std::size_t key = base_k + (std::size_t) e;
                    if (slot_of[key] >= 0) continue;
                    const float sc = heat.score_f(key);
                    if (sc <= best_s[3]) continue;
                    int pos = 3;
                    while (pos > 0 && sc > best_s[pos - 1]) {
                        best_s[pos] = best_s[pos - 1];
                        best_e[pos] = best_e[pos - 1];
                        --pos;
                    }
                    best_s[pos] = sc;
                    best_e[pos] = e;
                }
                for (int j = 0; j < 4; ++j)
                    if (best_e[j] >= 0 && best_s[j] > 0.0f) t1.want((int32_t)(base_k + (std::size_t) best_e[j]));
                t1_tick();
            }
            async_active.store(false,std::memory_order_release);
        }
        async_active.store(false,std::memory_order_release);
    }

    bool configure_cpu_experts() {
        if (cpu_experts) return true;
        const ArchTuning at = detect_arch_tuning();
        const char* cap = std::getenv("STRATA_HY4_FLASH_CPU_MISS_MAX");
        const bool peer_compute_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_COMPUTE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool peer_will_compute = peer.ready() || (strata::hy4_flash::own::peer_device() >= 0 && peer_compute_on);
        // Out-of-the-box whole-PC default: enable concurrent CPU misses on discrete GPUs with partial
        // expert residency (disabled automatically on UMA / GB10 or when active CUDA1 peer compute is active).
        cpu_max = cap ? std::atoi(cap) : ((at.unified_memory || peer_will_compute) ? 0 : 12);
        if (cpu_max < 0 || cpu_max > kWays) return false;
        if (!cpu_max) return true;

        const char* cache_first = std::getenv("STRATA_HY4_FLASH_CPU_CACHE_FIRST");
        cpu_cache_first = !cache_first || std::atoi(cache_first) != 0;
        cpu_split = CpuSplit::Auto;
        if (const char* split = std::getenv("STRATA_HY4_FLASH_CPU_SPLIT")) {
            const std::string policy(split);
            if (policy == "fixed") cpu_split = CpuSplit::Fixed;
            else if (policy == "ratio") cpu_split = CpuSplit::Ratio;
            else if (policy == "auto") cpu_split = CpuSplit::Auto;
            else return false;
        }
        if (const char* fraction = std::getenv("STRATA_HY4_FLASH_GPU_MISS_FRAC")) {
            cpu_gpu_frac = std::atof(fraction);
            if (!(cpu_gpu_frac >= 0.0 && cpu_gpu_frac <= 1.0)) return false;
        }
        if (cpu_split == CpuSplit::Auto) {
            if (const char* probe = std::getenv("STRATA_HY4_FLASH_CPU_EXPLORE")) {
                if (std::strcmp(probe,"adaptive")==0) cpu_probe.enabled=true;
                else if (std::strcmp(probe,"default")!=0) return false;
            }
            if (!cpu_fit.configure_auto(std::getenv("STRATA_HY4_FLASH_CPU_FIT"))) return false;
        }
        const char* cw = std::getenv("STRATA_HY4_FLASH_CPU_WORKERS");
        const int parsed_cw = cw ? std::atoi(cw) : 0;
        if (cw && parsed_cw < 0) return false;
        // D11/F11: Use plan_pool_workers() on real detected physical topology so non-HT CPUs
        // (and 1-thread-per-core VMs) aren't artificially halved by `hw / 2`, while honoring
        // explicit `--pool-workers` and `STRATA_HY4_FLASH_CPU_WORKERS` overrides!
        const cpu::CpuTopology ctopo = cpu::detect_cpu_topology(/*skip_first=*/true, cpu::PoolAffinity::All);
        const auto wplan = ::strata::kernels::cpu::plan_pool_workers(cpu::pool_plan_input(ctopo));
        const int planned_w = std::max(1, std::min(wplan.workers, std::max(4, at.cpu_miss_worker_cap)));
        const int workers = configured_cpu_workers > 0 ? configured_cpu_workers
                          : (parsed_cw > 0 ? parsed_cw : planned_w);
        cpu_experts = std::make_unique<CpuExperts>(workers);
        cpu_cost.on = cpu_split == CpuSplit::Auto;
        std::fprintf(stderr,"HY4_FLASH_CPU_EXPERTS max_miss=%d workers=%d (planned=%d phys=%d limit=%s) activation=%s cache_first=%d split=%s arch=%s\n",
                     cpu_max,workers,wplan.workers,wplan.cores,wplan.limit,"rule-E",(int)cpu_cache_first,
                     cpu_split==CpuSplit::Fixed?"fixed":cpu_split==CpuSplit::Ratio?"ratio":"auto", at.name);
        if (cpu_split != CpuSplit::Fixed)
            std::fprintf(stderr,"HY4_FLASH_CPU_SPLIT mode=%s gpu_frac=%.2f cpu_range=0..%d\n",
                         cpu_split==CpuSplit::Ratio?"ratio":"auto",cpu_gpu_frac,cpu_max);
        return true;
    }
    bool prepare_async(Gguf& file,const std::string&,int il,int hidden_dim,int,int k,float clamp,ExpertAsyncGroup* out,cudaStream_t) {
        if(complete || k!=kWays || il<0 || (std::size_t)il>=pool_of.size())return false;
        if(!async_initialized) {
            if(!ensure_copy() || cudaStreamSynchronize(copy)!=cudaSuccess)return false;
            cudaStreamDestroy(copy); copy=nullptr;
            int lo_p=0, hi_p=0; cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
if(cudaStreamCreateWithPriority(&copy,cudaStreamNonBlocking,hi_p)!=cudaSuccess)return false;
            async_k=k;
            if (!configure_cpu_experts()) return false;
            const bool need_cpu_chan = (cpu_max > 0) || peer.ready() || remote_peer_active;
            if (need_cpu_chan && cudaStreamCreateWithFlags(&cpu_copy,cudaStreamNonBlocking)!=cudaSuccess)
                return false;
            if ((peer.ready() || remote_peer_active) && cudaStreamCreateWithFlags(&peer_copy,cudaStreamNonBlocking)!=cudaSuccess)
                return false;
            const char* dp=std::getenv("STRATA_HY4_FLASH_ASYNC_DEVICE_PLAN");
            async_device_plan = dp ? (std::atoi(dp) != 0) : true;
            if(async_device_plan && !async_device_slots) {
                async_map_count=slot_of.size();
                if(!async_map_count || cudaMalloc((void**)&async_device_slots,async_map_count*sizeof(int32_t))!=cudaSuccess ||
                   cudaHostAlloc((void**)&async_map_pinned,async_map_count*sizeof(int32_t),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess)return false;
            }
            const char* de=std::getenv("STRATA_HY4_FLASH_DEVICE_EPOCH");
            const bool epoch_requested = (de == nullptr) || (std::atoi(de) != 0);
            const char* rp=std::getenv("STRATA_HY4_FLASH_ASYNC_ROUTER_PUBLISH");
            const bool rp_on = (rp == nullptr) || (std::atoi(rp) != 0);
            async_device_epoch=epoch_requested && async_device_plan && rp_on &&
                               own::router_sigmoid_supported(n_expert,k);
            for(int pi=0;pi<n_pools && async_device_epoch;++pi)
                if(pools[pi].n<=pools[pi].overflow)async_device_epoch=false;
            // Report whether all prerequisites for the timing epoch were satisfied.
            if(epoch_requested)
                std::fprintf(stderr,"HY4_FLASH_DEVICE_EPOCH requested=1 resolved=%d\n",async_device_epoch?1:0);
            if(async_device_epoch) {
                const std::size_t bytes=pool_of.size()*2*sizeof(uint32_t);
                if(!bytes || cudaMalloc((void**)&async_epoch_arena,bytes)!=cudaSuccess ||
                   cudaMemset(async_epoch_arena,0,bytes)!=cudaSuccess ||
                   strata::hy4_flash::own::device_sync()!=cudaSuccess)return false;
                std::fprintf(stderr,"HY4_FLASH_DEVICE_EPOCH active=1 layers=%zu bytes=%zu\n",pool_of.size(),bytes);
            } else if(epoch_requested) {
                std::fprintf(stderr,"HY4_FLASH_DEVICE_EPOCH active=0 fallback=legacy requires-device-plan-fused-router-permanent-slots\n");
            }
            const char* abort_epoch=std::getenv("HY4_FLASH_ASYNC_ABORT_EPOCH");
            async_abort_epoch=abort_epoch?(uint32_t)std::strtoul(abort_epoch,nullptr,10):1;
            if(!async_abort_epoch)return false;

            const char* direct=std::getenv("HY4_FLASH_CAUSAL_DIRECT_MMAP");async_direct=direct&&std::atoi(direct)!=0;
            const char* abort=std::getenv("HY4_FLASH_ASYNC_ABORT_LAYER");async_abort_layer=abort?std::atoi(abort):-1;
            async_device=strata::hy4_flash::own::engine_device();
            std::size_t max_stride[3]={};
            for(int pi=0;pi<n_pools;++pi)for(int r=0;r<3;++r){const std::size_t nb=pools[pi].bytes_r[r]?pools[pi].bytes_r[r]:pools[pi].stride_r[r];max_stride[r]=std::max(max_stride[r],nb);}
            for(int w=0;w<kWays;++w)for(int r=0;r<3;++r)if(pin_bytes[w][r]<max_stride[r]) {
                if(pin[w][r])cudaFreeHost(pin[w][r]);pin[w][r]=nullptr;
                if(cudaHostAlloc(&pin[w][r],max_stride[r],strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess)return false;
                pin_bytes[w][r]=max_stride[r];
            }
            const std::size_t max_host=(max_stride[0]+max_stride[1]+max_stride[2])*kWays;
            if(host.size()<max_host)host.resize(max_host);
            async_layers.resize(pool_of.size());
            size_t shared_layers=0,shared_bytes=0;
            // Allocate ALL descriptors/index storage before any graph can wait for a service response.
            for(std::size_t block_id=0;block_id<pool_of.size();++block_id) {
                const int pi=pool_of[block_id];if(pi<0)continue;
                auto a=std::make_unique<AsyncLayer>();a->file=&file;a->block=(int)block_id;a->pool=pi;
                const char* roles[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
                for(int r=0;r<3;++r) {
                    const TensorInfo* ti=file.info("blk."+std::to_string(block_id)+"."+roles[r]);
                    if(!ti || ti->shape.size()<3 || ti->shape[2]!=(uint64_t)n_expert)return false;
                    a->base[r]=file.data_start()+ti->offset;a->stride[r]=(std::size_t)hy4_tensor_payload_bytes(*ti)/n_expert;
                    a->destination[r]=static_cast<char*>(tier.p)+pools[pi].plane[r];a->destination_stride[r]=pools[pi].stride_r[r];
                    a->host_plane[r]=a->host_stride;a->host_stride+=a->stride[r];
                }
                if(cudaHostAlloc((void**)&a->host,sizeof(ExpertAsyncMailbox),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess)return false;
                std::memset(a->host,0,sizeof(ExpertAsyncMailbox));
                // The GPU branch's two stamps, mapped like the mailbox so the device writes them where the
                // host reads them. Allocated per layer and kept for the engine's life, so the address the
                // graph captured stays valid; `fixed` allocates nothing and launches no stamp node.
                if(cpu_max && cpu_split!=CpuSplit::Fixed) {
                    if(cudaHostAlloc((void**)&a->split_stats_host,2*sizeof(unsigned long long),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess)return false;
                    a->split_stats_host[0]=a->split_stats_host[1]=0;
                    if(cudaHostGetDevicePointer((void**)&a->group.split_stats,a->split_stats_host,0)!=cudaSuccess)return false;
                }
                if(cudaHostGetDevicePointer((void**)&a->group.mailbox,a->host,0)!=cudaSuccess ||
                   cudaMalloc((void**)&a->group.hit_index,k*sizeof(int32_t))!=cudaSuccess ||
                   cudaMalloc((void**)&a->group.miss_index,k*sizeof(int32_t))!=cudaSuccess)return false;
                cudaMemset(a->group.hit_index,0xff,k*sizeof(int32_t));cudaMemset(a->group.miss_index,0xff,k*sizeof(int32_t));
                a->group.planes={a->destination[0],a->destination_stride[0],a->destination[1],a->destination_stride[1],
                                 pools[pi].packed_gu ? a->destination[0] : nullptr,
                                 pools[pi].packed_gu ? a->destination_stride[0] : 0,
                                 a->destination[2],a->destination_stride[2],nullptr};
                const char* fork_env=std::getenv("STRATA_HY4_FLASH_ASYNC_SHARED_STREAM");
                // Turing (sm_75) deadlocks when forking shared_stream via events inside captured ASYNC_GRAPH
                // while the main stream polls mapped-host mailbox->miss_ready (verified on 2x RTX 2080 Ti).
                const auto at_fork=detect_arch_tuning(own::engine_device());
                const bool fork_on=fork_env ? (std::atoi(fork_env)!=0) : (at_fork.arch != GpuArch::Turing);
                if(fork_on) {
                    cudaStream_t fork_stream=nullptr;cudaEvent_t fork_event=nullptr,join_event=nullptr;
                    if(cudaStreamCreateWithFlags(&fork_stream,cudaStreamNonBlocking)!=cudaSuccess)return false;
                    a->group.shared_stream=static_cast<void*>(fork_stream);
                    if(cudaEventCreateWithFlags(&fork_event,cudaEventDisableTiming)!=cudaSuccess)return false;
                    a->group.shared_fork_event=static_cast<void*>(fork_event);
                    if(cudaEventCreateWithFlags(&join_event,cudaEventDisableTiming)!=cudaSuccess)return false;
                    a->group.shared_join_event=static_cast<void*>(join_event);
                    const TensorInfo* shared_gate=file.info("blk."+std::to_string(block_id)+".ffn_gate_shexp.weight");
                    const TensorInfo* routed_gate=file.info("blk."+std::to_string(block_id)+".ffn_gate_exps.weight");
                    if(!shared_gate || shared_gate->shape.size()<2 || !routed_gate || routed_gate->shape.size()<2)return false;
                    const int width=std::max(hidden_dim,std::max((int)shared_gate->shape[1],(int)routed_gate->shape[1]));
                    const std::size_t qbytes=own::act_size(width,1);
                    if(cudaMalloc(&a->group.shared_q8,qbytes)!=cudaSuccess)return false;
                    ++shared_layers;shared_bytes+=qbytes;
                }

                if(cpu_max || peer.ready() || remote_peer_active) {
                    const TensorInfo* gate=file.info("blk."+std::to_string(block_id)+".ffn_gate_exps.weight");
                    const TensorInfo* up=file.info("blk."+std::to_string(block_id)+".ffn_up_exps.weight");
                    const TensorInfo* down=file.info("blk."+std::to_string(block_id)+".ffn_down_exps.weight");
                    std::string why;
                    if(!gate || !up || !down ||
                        !CpuExperts::make_format(gate->type,up->type,down->type,gate->shape[0],gate->shape[1],clamp,a->cpu_fmt,why,cpu_gpu_quant)) {
                        std::fprintf(stderr,"HY4_FLASH_CPU_ERROR unsupported format: %s\n",why.c_str());return false;
                    }
                    a->cpu_dim=(int)gate->shape[0];
                    const std::size_t input_bytes=(std::size_t)a->cpu_dim*sizeof(float);
                    const std::size_t result_bytes=input_bytes*kWays;
                    if(cudaHostAlloc((void**)&a->cpu_input_host,input_bytes,strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess ||
                        cudaHostGetDevicePointer((void**)&a->group.cpu_input,a->cpu_input_host,0)!=cudaSuccess ||
                        cudaHostAlloc((void**)&a->cpu_output_host,result_bytes,strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess ||
                        cudaMalloc((void**)&a->cpu_output_device,result_bytes)!=cudaSuccess)return false;
                    std::memset(a->cpu_output_host,0,result_bytes);
                    a->group.cpu_parts=a->cpu_output_device;
                }

                if(async_device_plan) {
                    const std::size_t start=block_id*(std::size_t)n_expert;
                    if(start+(std::size_t)n_expert>async_map_count)return false;
                    a->group.device_slot_of=async_device_slots+start;
                    a->group.n_expert=n_expert;
                    a->group.permanent_slots=pools[pi].permanent_alloc();
                }
                if(async_device_epoch)a->group.device_epoch=async_epoch_arena+block_id*2;
                async_layers[block_id]=std::move(a);
            }
            if(cudaStreamSynchronize(0)!=cudaSuccess)return false;
            const char* pin_experts = std::getenv("STRATA_HY4_FLASH_PIN_EXPERT_MMAP");
            const auto at_async_pin = detect_arch_tuning(own::engine_device());
            const bool pin_experts_on = pin_experts ? (std::atoi(pin_experts) != 0) : (!at_async_pin.unified_memory && !ssd_active);
            if (!exclusive && pin_experts_on) {
                // The first forward registered the source during initialization, before prefill.
                // Never defer multi-GiB host registration into a decode step or graph capture.
                async_direct = file.expert_pin_ready();
                std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP supply=%s\n",
                    async_direct ? "registered-direct-three-plane" : "staged-fallback");
            }
            if(shared_layers)std::fprintf(stderr,"HY4_FLASH_ASYNC_SHARED_RESOURCES layers=%zu q8_bytes=%zu\n",shared_layers,shared_bytes);
            const char* pipeline_env=std::getenv("HY4_FLASH_ASYNC_PARALLEL_PIPELINE");
#ifdef _WIN32
            // Plan 3 R3: default overlapped staging+H2D ON on Windows when unpinned.
            async_parallel_pipeline = pipeline_env ? (std::atoi(pipeline_env) != 0) : (!exclusive && !async_direct && !ssd_active);
#else
            async_parallel_pipeline = pipeline_env ? (std::atoi(pipeline_env) != 0) : (!exclusive && !ssd_active);
#endif
            const char* producer_abort_env=std::getenv("HY4_FLASH_ASYNC_PRODUCER_ABORT_PLANE");producer_abort_plane=producer_abort_env?std::atoi(producer_abort_env):-1;
            if(async_parallel_pipeline){producer_misses.reserve(kWays);async_producer=std::thread([this]{producer_loop();});}
            // Plan 3 T1 + ARCH-12: initialize SupplyPlanner background copy lane (C++ default-ON on partial tiers).
            if (!exclusive && !pools_full && !t1.enabled) (void) t1.init(pools, n_pools);

            async_initialized=true;
            if(peer.ready())prefill_peer_arena();
            if(cpu_max)cpu_thread=std::thread([this]{cpu_loop();});
            if(peer.ready() || remote_peer_active)peer_thread=std::thread([this]{peer_loop();});
            async_thread=std::thread([this]{async_loop();});
            while(!async_started.load(std::memory_order_acquire))std::this_thread::yield();
        }
        t1_resume();

        // Legacy prefill/first-T1 warmup updates CLOCK after an earlier request. Refresh once before
        // any graph for this forward is queued; pointers and descriptor epochs stay unchanged.
        if(async_device_plan && (async_map_dirty || async_dirty_mask)) {
            if(!drain_async() || !upload_device_map())return false;
            async_map_dirty=false;async_dirty_mask=0;++async_map_reentries;
        }
        if(async_error() || !async_layers[(std::size_t)il])return false;
        *out=async_layers[(std::size_t)il]->group;return true;
    }
    bool drain_async() {
        if(!async_initialized)return true;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        for(;;) {
            if(async_error())return false;
            if(std::chrono::steady_clock::now()>deadline){async_fail(8,"service drain timeout");return false;}
            bool pending=async_active.load(std::memory_order_acquire);
            for(auto& a:async_layers)if(a && flag_load(&a->host->request)!=a->served.load(std::memory_order_acquire))pending=true;
            if(!pending)return cudaStreamSynchronize(copy)==cudaSuccess;
            std::this_thread::yield();
        }
    }
    void stop_async() {
        if(async_thread.joinable()) {
            if(!drain_async())async_fail(5,"async drain failed");
            async_stop.store(true,std::memory_order_release);
            // Wake GPU waiters on error/destruction before any mapped memory is released.
            for(auto& a:async_layers)if(a && a->host)flag_store(&a->host->error,async_failed.load()?async_failed.load():6);
            async_thread.join();
            cudaStreamSynchronize(copy);strata::hy4_flash::own::device_sync();
        }
        if(async_producer.joinable()) {
            {std::lock_guard<std::mutex> lock(producer_mutex);producer_stop=true;}
            producer_cv.notify_all();async_producer.join();
            std::fprintf(stderr,"HY4_FLASH_ASYNC_PARALLEL_STATS groups=%ld experts=%ld\n",producer_groups,producer_experts);
        }
        if(cpu_thread.joinable()) {
            async_stop.store(true,std::memory_order_release);
            {std::lock_guard<std::mutex> lock(cpu_mutex);cpu_stop=true;}
            cpu_cv.notify_all();cpu_thread.join();
        }
        if(peer_thread.joinable()) {
            async_stop.store(true,std::memory_order_release);
            {std::lock_guard<std::mutex> lock(peer_mutex);peer_stop=true;}
            peer_cv.notify_all();peer_thread.join();
        }
        if(peer_copy){cudaStreamSynchronize(peer_copy);cudaStreamDestroy(peer_copy);peer_copy=nullptr;}
        if(cpu_copy){cudaStreamSynchronize(cpu_copy);cudaStreamDestroy(cpu_copy);cpu_copy=nullptr;}
        t1.shutdown();
        if (ssd_active && ssd_store && ssd_store->active()) {
            const auto& st = ssd_store->stats();
            std::fprintf(stderr, "HY4_FLASH_SSD_STORE_STATS backend=%s ram_hits=%llu ssd_misses=%llu "
                         "evictions=%llu put_backs=%llu read_mib=%.1f wait_ms=%.1f alloc_mib=%.1f\n",
                         ssd_store->io_backend(),
                         (unsigned long long)st.ram_hits.load(), (unsigned long long)st.ssd_misses.load(),
                         (unsigned long long)st.evictions.load(), (unsigned long long)st.put_backs.load(),
                         double(st.ssd_bytes_read.load()) / 1048576.0,
                         double(st.ssd_wait_ns.load()) * 1e-6,
                         double(ssd_store->allocated_bytes()) / 1048576.0);
            ssd_store->shutdown();
        }
        if(cpu_experts) {
            std::fprintf(stderr,"HY4_FLASH_CPU_STATS experts=%llu result_h2d_bytes=%llu compute_us=%llu\n",
                cpu_jobs.load(),cpu_result_bytes.load(),cpu_compute_us.load());
            // Report fixed and marginal CPU and GPU costs used by the split decision.
            if(cpu_split!=CpuSplit::Fixed)
                std::fprintf(stderr,"HY4_FLASH_CPU_SPLIT mode=%s samples=%llu solves=%llu dropped=%llu"
                    " ready=%d fit a=%.4f c=%.4f d=%.4f g0=%.4f g=%.4f p0=%.4f\n",
                    cpu_split==CpuSplit::Ratio?"ratio":"auto",split_samples,split_solves,split_fallbacks,
                    (int)cpu_cost.ready(),cpu_cost.a,cpu_cost.c,cpu_cost.d,cpu_cost.g0,cpu_cost.g,cpu_cost.p0);
            if(cpu_split==CpuSplit::Auto)
                std::fprintf(stderr,"HY4_FLASH_CPU_FIT mode=%s observed=%llu fitted=%d downweighted=%llu first_ms=%.3f first_weight=%.5f\n",
                    cpu_fit.name(),(unsigned long long)cpu_fit.observed,cpu_cost.ncpu,(unsigned long long)cpu_fit.downweighted,
                    cpu_fit.first_ms,cpu_fit.first_weight);
            if(cpu_probe.enabled)
                std::fprintf(stderr,"HY4_FLASH_CPU_EXPLORE mode=adaptive probes=%llu overpredicted=%llu\n",
                    (unsigned long long)cpu_probe.trials,(unsigned long long)cpu_probe.overpredicted);
            cpu_experts.reset();
        }
        // Descriptors outlive graph executables; release in ExpertSlices destructor.
    }

    bool wait_async_layer(int il,uint32_t expected) {
        if(il<0 || (std::size_t)il>=async_layers.size() || !async_layers[il])return false;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        while(flag_load(&async_layers[il]->host->done)<expected) {
            if(async_error())return false;
            if(std::chrono::steady_clock::now()>deadline){async_fail(9,"host layer completion timeout");return false;}
            std::this_thread::yield();
        }
        return !async_error();
    }

    #include "window_supply.inc"

    ~ExpertSlices() {
        stop_window();
        stop_async();
        if (exclusive && copy) cudaStreamSynchronize(copy); // also drains partial groups on failure
        for (auto stream : plane_streams) if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (planes_ready) cudaEventDestroy(planes_ready);
        if (pinned_ram) cudaFreeHost(pinned_ram);
        for (const auto& range : registered_ram_ranges)
            (void) cudaHostUnregister(reinterpret_cast<void*>(range.first));
        registered_ram_ranges.clear();
        registered_ram_base = nullptr;
        if (exchange) {
            cudaFreeHost(exchange);
            std::fprintf(stderr, "HY4_FLASH_RESIDENT swaps=%llu\n", (unsigned long long)exchanges);
        }
        // The prompt ring: device plane, three pinned buffers, an event and the slot map. Several hundred
        // MiB at a 64-slot ring, so leaking it once a session is not a rounding error.
        prefill_ring_close();
        async_layers.clear();
        if(async_device_slots)cudaFree(async_device_slots);
        if (async_map_pinned) { cudaFreeHost(async_map_pinned); async_map_pinned = nullptr; }
        if(async_epoch_arena)cudaFree(async_epoch_arena);
        if(async_device_plan)report_device_plan();
        if(prefill_admitted>0)std::fprintf(stderr,"HY4_FLASH_PREFILL_ADMITTED experts=%ld\n",prefill_admitted);
        if(hot_cache)std::fprintf(stderr,"HY4_FLASH_HOT_CACHE_COUNTERS admitted=%llu rejected=%llu hits=%ld misses=%ld evictions=%ld\n",
            hot_admitted,hot_rejected,hits,misses,evictions);
        for (int w = 0; w < kWays; ++w) {
            for (int r = 0; r < 3; ++r)
                if (pin[w][r] != nullptr) cudaFreeHost(pin[w][r]);
        }
        if (ev_copy[0]) cudaEventDestroy(ev_copy[0]);
        if (ev_arena) cudaEventDestroy(ev_arena);
        if (ev_group) cudaEventDestroy(ev_group);
        if (copy) cudaStreamDestroy(copy);
    }

    /// One routing block's three per-expert sizes, as the file gives them. `open_tier` groups blocks whose
    /// three agree into one pool, so a slot is sized for its own block.
    struct BlockSizes { int block; std::size_t per[3]; };

    /// Cap the expert tier at the available device budget. Zero disables caching.
    void open_tier(std::size_t budget, int n_block, int experts, int k,
                   const std::vector<BlockSizes>& sizes, std::size_t reserve_bytes = 0, Buf reuse = {},
                   std::size_t extra_reserve = 0, const std::vector<TierPool>* exact_pools = nullptr) {
        n_expert = experts;
        pool_of.assign((std::size_t) (n_block > 0 ? n_block : 0), -1);
        block_base.assign((std::size_t) (n_block > 0 ? n_block : 0), -1);
        if (n_block <= 0 || experts <= 0 || k <= 0 || sizes.empty()) return;
        // Store gate, up and down separately so plane strides are whole quantization blocks.
        const auto round_up = [](std::size_t n, std::size_t m) { return m == 0 ? n : (n + m - 1) / m * m; };
        // 144 covers Q4_K and 210 Q6_K; a size that is a whole number of neither rounds to the 5040 both
        // divide, which is the old behaviour and still correct, only wasteful.
        const auto align_for = [&](std::size_t bytes) -> std::size_t {
            if (bytes % 144 == 0) return 144;
            if (bytes % 210 == 0) return 210;
            if (bytes % 98 == 0) return 98;
            if (bytes % 66 == 0) return 66;
            if (bytes % 110 == 0) return 110;
            return 256;
        };
        // ---- group the routing blocks into pools by their three sizes
        for (const BlockSizes& b : sizes) {
            if (b.block < 0 || b.block >= n_block) continue;
            int at = -1;
            for (int p = 0; p < n_pools; ++p) {
                const TierPool& q = pools[p];
                if (q.stride_r[0] == round_up(b.per[0], align_for(b.per[0])) &&
                    q.stride_r[1] == round_up(b.per[1], align_for(b.per[1])) &&
                    q.stride_r[2] == round_up(b.per[2], align_for(b.per[2]))) {
                    at = p;
                    break;
                }
            }
            if (at < 0) {
                if (n_pools == kMaxPools) {
                    // More distinct shapes than pools. Fold this block into the widest pool: its slots are
                    // large enough for anything narrower, so this is the old padding behaviour for that
                    // block alone rather than a refusal.
                    int widest = 0;
                    for (int p = 1; p < n_pools; ++p)
                        if (pools[p].slot_bytes > pools[widest].slot_bytes) widest = p;
                    bool fits = true;
                    for (int r = 0; r < 3; ++r)
                        if (pools[widest].stride_r[r] < b.per[r]) fits = false;
                    if (!fits) continue;   // cannot hold it; that block keeps streaming
                    at = widest;
                } else {
                    at = n_pools++;
                    TierPool& q = pools[at];
                    for (int r = 0; r < 3; ++r) {
                        q.bytes_r[r] = round_up(b.per[r], align_for(b.per[r]));
                        q.stride_r[r] = q.bytes_r[r];
                    }
                    q.slot_bytes = q.bytes_r[0] + q.bytes_r[1] + q.bytes_r[2];
                }
            }
            pool_of[(std::size_t) b.block] = at;
            // Each block gets a contiguous run of its pool's slots, so a full pool needs no plan at all:
            // block `il`'s expert `e` is always at `block_base[il] + e`.
            block_base[(std::size_t) b.block] = pools[at].n;
            pools[at].n += experts;   // every one of this block's experts may want a slot
        }
        if (n_pools == 0) return;
        // Even with a zero cache budget, the active group needs device staging slots.
        for (int p = 0; p < n_pools; ++p) pools[p].overflow = 2 * k;
        // What each pool would take to hold every expert of its blocks, kept so a rescale is always
        // computed from the full figure rather than from the last attempt.
        std::vector<int> full((std::size_t) n_pools);
        std::size_t want = 0;
        for (int p = 0; p < n_pools; ++p) {
            full[(std::size_t) p] = pools[p].n;
            want += (std::size_t) pools[p].n * pools[p].slot_bytes;
        }
        // Scale every pool by the same fraction of what it wanted, so a budget short of the whole trunk
        // still spreads across blocks instead of filling the first pool and starving the second.
        const auto rescale = [&](double frac) {
            for (int p = 0; p < n_pools; ++p) {
                TierPool& q = pools[p];
                int s = (int) ((double) full[(std::size_t) p] * frac);
                if (s > full[(std::size_t) p]) s = full[(std::size_t) p];
                if (s < q.overflow) s = q.overflow;
                q.n = s;
            }
        };
        const auto total = [&] {
            std::size_t b = 0;
            for (int p = 0; p < n_pools; ++p) b += (std::size_t) pools[p].n * pools[p].slot_bytes;
            return b;
        };
        const auto at_minimum = [&] {
            for (int p = 0; p < n_pools; ++p)
                if (pools[p].n > pools[p].overflow) return false;
            return true;
        };
        double f = want == 0 ? 0.0 : (double) budget / (double) want;
        if (f > 1.0) f = 1.0;
        rescale(f);
        // Ask for what is there rather than what was asked for; `room_for` keeps the pass its scratch.
        // Step down by a tenth, not by half: the full tier for this model is 85.5 GiB on a 95.6 GiB card,
        // so halving on the first refusal throws away 42 GiB that was there.
        const std::size_t orig_reserve = reserve_bytes;
        reserve_bytes = std::min(reserve_bytes, want);
        bool restored_exact = false;
        if (reuse.p && exact_pools != nullptr && (int) exact_pools->size() == n_pools) {
            bool ok_exact = true;
            std::size_t exact_total = 0;
            for (int p = 0; p < n_pools; ++p) {
                const int en = (*exact_pools)[(std::size_t) p].n;
                if (en < pools[p].overflow || en > full[(std::size_t) p]) { ok_exact = false; break; }
                exact_total += (std::size_t) en * pools[p].slot_bytes;
            }
            // #12199: When restoring into the existing arena `reuse`, compare against `std::max(reserve_bytes, orig_reserve)`
            // so rounding/clamping never discards an exact pool layout that already fits in `reuse`.
            const std::size_t arena_cap = std::max(reserve_bytes, orig_reserve);
            if (ok_exact && exact_total <= arena_cap) {
                for (int p = 0; p < n_pools; ++p) pools[p].n = (*exact_pools)[(std::size_t) p].n;
                restored_exact = true;
            }
        }
        const char* pt_env_r = std::getenv("STRATA_HY4_FLASH_PEER_TIER");
        const char* pdtp_env_r = std::getenv("STRATA_HY4_FLASH_PEER_DENSE_TP");
        const bool peer_dense_offloaded = (own::peer_device() >= 0) &&
                                          (!pt_env_r || std::atoi(pt_env_r) != 0) &&
                                          (!pdtp_env_r || std::atoi(pdtp_env_r) != 0);
        const std::size_t peer_extra = (extra_reserve == 0 && !peer_dense_offloaded) ? (std::size_t(2048) << 20) : std::size_t(0);
        const std::size_t eff_extra = extra_reserve + peer_extra;
        std::size_t tier_hr = 0;
        if (!reuse.p && want > 0) {
            std::size_t free_b = 0, total_b = 0;
            if (strata::hy4_flash::own::mem_info(&free_b, &total_b) == cudaSuccess) {
                // When extra_reserve > 0, unloaded_dense already covers GPU 0 dense weights + indexer + draft reserve,
                // so headroom only needs scratch + CUDA graphs (avoid double-counting the dense trunk).
                const char* da_env_t = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA");
                const bool da_on_t = (da_env_t == nullptr || std::atoi(da_env_t) != 0);
                const auto at_hr = detect_arch_tuning(strata::hy4_flash::own::engine_device());
                const std::size_t compact_hr = at_hr.prefer_compact_tier_hr
                    ? (std::size_t(1152) << 20)
                    : (std::size_t(1536) << 20);
                tier_hr = peer_dense_offloaded
                    ? (extra_reserve > 0 ? (da_on_t ? compact_hr : (std::size_t(2560) << 20))
                                         : (std::size_t(3950) << 20))
                    : (eff_extra > 0
                           ? (total_b <= (std::size_t(13) << 30)
                                  ? (da_on_t ? compact_hr : (std::size_t(2560) << 20))
                                  : ((prefill_borrow_on() && da_on_t)
                                         ? (std::size_t(1536) << 20)
                                         : (da_on_t
                                                ? std::min<std::size_t>((std::size_t) 2048 << 20,
                                                                        std::max<std::size_t>((std::size_t) 1792 << 20, total_b / 12))
                                                : std::min<std::size_t>((std::size_t) 3584 << 20,
                                                                        std::max<std::size_t>((std::size_t) 3072 << 20, total_b / 8)))))
                           : ((std::size_t) 5 << 30));
                const std::size_t win_floor = windows_vram_floor_bytes(total_b);
                if (win_floor > 0 && tier_hr < win_floor + (std::size_t(512) << 20)) {
                    tier_hr = win_floor + (std::size_t(512) << 20);
                }
                const auto db = strata::hy4_flash::own::device_budget(strata::hy4_flash::own::engine_device(), tier_hr);
                const std::size_t keep = eff_extra + db.reserve_b;
                if (db.free_b > keep) {
                    const std::size_t avail = db.free_b - keep;
                    if (std::max(total(), reserve_bytes) > avail) {
                        const double fit_f = (double) avail / (double) want;
                        if (fit_f < f) {
                            f = fit_f;
                            rescale(f);
                        }
                    }
                }
            }
        }
        if (!restored_exact) {
            const std::size_t reuse_limit = (budget > 65536u && budget < reserve_bytes) ? (budget - 65536u) : reserve_bytes;
            while ((reuse.p ? total() > reuse_limit : !room_for(std::max(total(), reserve_bytes), eff_extra, tier_hr)) && !at_minimum()) {
                f *= 0.97;
                rescale(f);
            }
        }
        tier_capacity = std::max(total(), reserve_bytes);
        tier = reuse.p ? std::move(reuse) : Buf(tier_capacity);
        if (tier.p == nullptr) return;
        // A full tier needs no eviction or overflow slots.
        pools_full = true;
        for (int p = 0; p < n_pools; ++p)
            if (pools[p].n < full[(std::size_t) p]) pools_full = false;
        g_partial_expert_tier.store(!pools_full && !complete, std::memory_order_relaxed);
        if (pools_full)
            for (int p = 0; p < n_pools; ++p) pools[p].overflow = 0;
        // ---- lay the planes out: pool by pool, role by role, each role's plane contiguous in its pool.
        // When Blackwell sm120_moe_gu is active and gate/up share identical 16-B-aligned payload sizes,
        // interleave [gate; up] per slot in place (zero extra VRAM, contiguous [2*ff, dim] plane!).
        const bool want_packed_gu = own::sm120_moe_gu_enabled();
        const bool want_t1_land = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_T1_PLANNER");
            return v == nullptr || std::atoi(v) != 0; // ARCH-12: default-ON on partial tiers!
        }();
        std::size_t at = 0;
        int g = 0;
        n_slots = 0;
        slot_bytes = 0;
        for (int p = 0; p < n_pools; ++p) {
            TierPool& q = pools[p];
            if (want_t1_land && !pools_full && !exclusive && (q.n - q.overflow) >= 64) {
                const int avail_p = q.n - q.overflow;
                q.landing_slots = (avail_p >= 256) ? std::min(8, avail_p / 32) : std::min(4, avail_p / 16);
            } else {
                q.landing_slots = 0;
            }
            const bool can_pack_gu = want_packed_gu && !exclusive &&
                                     q.bytes_r[0] > 0 && q.bytes_r[0] == q.bytes_r[1] &&
                                     ((q.bytes_r[0] & 15u) == 0);
            if (can_pack_gu) {
                q.packed_gu = true;
                const std::size_t gu_s = q.bytes_r[0] + q.bytes_r[1];
                q.stride_r[0] = gu_s;
                q.stride_r[1] = gu_s;
                q.stride_r[2] = q.bytes_r[2];
                q.plane[0] = at;
                q.plane[1] = at + q.bytes_r[0];
                at += (std::size_t) q.n * gu_s;
                q.plane[2] = at;
                at += (std::size_t) q.n * q.bytes_r[2];
            } else {
                q.packed_gu = false;
                for (int r = 0; r < 3; ++r) {
                    q.stride_r[r] = q.bytes_r[r];
                    q.plane[r] = at;
                    at += (std::size_t) q.n * q.stride_r[r];
                }
            }
            q.g0 = g;
            g += q.n;
            n_slots += q.n;
            if (q.slot_bytes > slot_bytes) slot_bytes = q.slot_bytes;
        }
        slot_of.assign((std::size_t) n_block * (std::size_t) experts, -1);
        key_of.assign((std::size_t) n_slots, -1);
        used.assign((std::size_t) n_slots, 0);
        claimed.assign((std::size_t) n_slots, 0);
        const char* hot = std::getenv("STRATA_HY4_FLASH_HOT_CACHE");
        // Hot expert LRU / heat cache is ON by default out-of-the-box (set =0 to disable).
        hot_cache = hot == nullptr || std::atoi(hot) != 0;
        const char* cold_cpu = std::getenv("STRATA_HY4_FLASH_HOT_CPU_COLD_FIRST");
        hot_cpu_cold_first = hot_cache && (cold_cpu == nullptr || std::atoi(cold_cpu) != 0);
        if (hot_cache) {
            heat.reset(slot_of.size());
            std::fprintf(stderr,"HY4_FLASH_HOT_CPU_COLD_FIRST enabled=%d\n",(int)hot_cpu_cold_first);
            std::fprintf(stderr,"HY4_FLASH_HOT_CACHE enabled=1 sample_slots=%d decay_tokens=%llu online_only=1 decode_admission_only=1\n",
                ExpertHeat::sample_slots,(unsigned long long)ExpertHeat::decay_tokens);
        }
        idx_host.assign((std::size_t) k, 0);
        idx_dev = Buf((std::size_t) k * sizeof(int32_t));
        miss.reserve((std::size_t) k);
        // One thread per position in a group is the most parallelism a group can use; fewer when the
        // machine has fewer. 384 cores here, so this is about the group, not the machine.
        if (!pool) {
            const unsigned hw = std::thread::hardware_concurrency();
            const int n = (int) std::min<unsigned>(hw == 0 ? 8u : hw, (unsigned) kWays);
            pool.reset(new Pool(n));
        }
        // A3 + C9 Blackwell L2 persistence: configure cudaLimitPersistingL2CacheSize (60 MiB BW_BIG,
        // 40 MiB BW_MID, 30 MiB BW_SMALL, 48 MiB AdaHigh) — actual cudaAccessPolicyWindow pinning is
        // bound onto the compute stream once dense_arena is resident!
        {
            const auto at_tier = detect_arch_tuning(strata::hy4_flash::own::engine_device());
            int want_l2_mib = at_tier.l2_persist_mib;
            if (const char* l2e = std::getenv("STRATA_HY4_FLASH_L2_PERSIST_MIB")) {
                want_l2_mib = std::max(0, std::atoi(l2e));
            }
            if (want_l2_mib > 0 && at_tier.cc >= 80) {
                cudaDeviceProp prop{};
                int dev_cur = 0;
                if (cudaGetDevice(&dev_cur) == cudaSuccess &&
                    cudaGetDeviceProperties(&prop, dev_cur) == cudaSuccess &&
                    prop.persistingL2CacheMaxSize > 0) {
                    const std::size_t want_b = static_cast<std::size_t>(want_l2_mib) << 20;
                    const std::size_t clamped = std::min<std::size_t>(want_b, static_cast<std::size_t>(prop.persistingL2CacheMaxSize));
                    if (clamped > 0 && cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped) == cudaSuccess) {
                        g_v3_l2_persist_mib.store(clamped >> 20, std::memory_order_relaxed);
                        std::fprintf(stderr, "HY4_FLASH_L2_PERSIST active_mib=%zu max_mib=%zu arch=%s\n",
                                     clamped >> 20, static_cast<std::size_t>(prop.persistingL2CacheMaxSize) >> 20,
                                     at_tier.name);
                    } else {
                        cudaGetLastError();
                    }
                }
            }
            // C3: 2 MiB pinned H2D PCIe link-bandwidth probe (x8 vs x16 detection on partial-VRAM cards).
            if (!pools_full && !at_tier.unified_memory && at_tier.pcie_bw_probe_mib > 0 &&
                g_v3_pcie_gbps_x10.load(std::memory_order_relaxed) == 0 && tier.p != nullptr) {
                const std::size_t probe_b = std::min<std::size_t>(
                    static_cast<std::size_t>(at_tier.pcie_bw_probe_mib) << 20, tier_capacity);
                void* h_probe = nullptr;
                if (probe_b >= (1u << 20) &&
                    cudaHostAlloc(&h_probe, probe_b, cudaHostAllocDefault) == cudaSuccess) {
                    std::memset(h_probe, 0, probe_b);
                    (void) cudaMemcpy(tier.p, h_probe, probe_b, cudaMemcpyHostToDevice);
                    const auto tp0 = std::chrono::steady_clock::now();
                    constexpr int kProbeIters = 4;
                    bool ok_p = true;
                    for (int it = 0; it < kProbeIters; ++it) {
                        if (cudaMemcpy(tier.p, h_probe, probe_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                            ok_p = false;
                            break;
                        }
                    }
                    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                    cudaFreeHost(h_probe);
                    if (ok_p && secs > 1e-6) {
                        const double gbps = (static_cast<double>(probe_b) * kProbeIters) / (secs * 1e9);
                        g_v3_pcie_gbps_x10.store(static_cast<uint64_t>(gbps * 10.0 + 0.5), std::memory_order_relaxed);
                        std::fprintf(stderr, "HY4_FLASH_PCIE_PROBE gbps=%.1f tier=%s probe_mib=%zu\n",
                                     gbps, gbps < 18.0 ? "x8_or_gen3" : "x16_gen4_5", probe_b >> 20);
                    }
                } else {
                    cudaGetLastError();
                }
            }
        }
        // Multi-GPU peer VRAM expert pool / active CUDA1 compute (--gpu-mode peer / --hy4-peer-device N)
        const char* pt_env_own = std::getenv("STRATA_HY4_FLASH_PEER_TIER");
        const bool peer_tier_owns_gpu1 = (!pt_env_own || std::atoi(pt_env_own) != 0);
        const int peer_dev = own::peer_device();
        static const bool peer_compute_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_COMPUTE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (peer_dev >= 0 && !peer_tier_owns_gpu1 && !complete && n_pools > 0 && peer_compute_on) {
            if (!peer.ready()) {
                const std::size_t max_h_ed = std::size_t(8) * std::size_t(16) * std::size_t(3072) * sizeof(float);
                peer.init(peer_dev, 600, max_h_ed);
                if (peer.ready()) {
                    const int n_embd_p = 3072, n_ff_p = 1536, max_tok_p = 8;
                    const std::size_t x_q8 = own::act_size(n_embd_p, max_tok_p);
                    const std::size_t ff_q8 = own::act_size(n_ff_p, max_tok_p);
                    if (!peer.alloc_scratch(x_q8, ff_q8, max_tok_p, n_embd_p, n_ff_p)) {
                        std::fprintf(stderr, "hy4_flash: CUDA%d (peer) scratch alloc failed; disabling active peer compute\n",
                                     peer_dev);
                        peer.reset();
                    }
                }
            }
        } else if (peer_dev >= 0 && !peer_tier_owns_gpu1 && !complete && n_pools > 0) {
            std::size_t max_slot = 0;
            for (int p = 0; p < n_pools; ++p) max_slot = std::max(max_slot, pools[p].slot_bytes);
            int primary_dev = 0;
            cudaGetDevice(&primary_dev);
            std::vector<int> peers;
            int ndev = 0;
            if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 1) {
                peers.push_back(peer_dev);
                for (int d = 0; d < ndev; ++d)
                    if (d != primary_dev && d != peer_dev) peers.push_back(d);
            }
            if (!peers.empty()) {
                std::string perr;
                if (!peer_pool) peer_pool = std::make_unique<own::PeerExpertPool>();
                if (!peer_pool->init(primary_dev, peers, max_slot, (1536ull << 20), perr)) {
                    std::fprintf(stderr, "hy4_flash: peer pool unavailable (%s); continuing with primary GPU + RAM\n",
                                 perr.c_str());
                    peer_pool.reset();
                }
            }
        }
    }

    /// Initialize the copy stream and its events together.
    bool ensure_copy() {
        if (copy != nullptr) return true;
        if (cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (cudaEvent_t* e : {&ev_arena, &ev_group, &ev_copy[0]})
            if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return false;
        return true;
    }

    // Stage a prompt chunk's nonresident experts in a separate ring. Its capacity
    // bounds each MMQ batch without evicting experts from the decode cache.
    struct PrefillRing {
        void* dev = nullptr;              ///< [slots] x 3 planes of expert weights, device
        std::size_t plane[3] = {0, 0, 0}; ///< byte offset of each role's plane inside `dev`
        std::size_t stride_r[3] = {0, 0, 0};
        int slots = 0;
        void* pin[3] = {};                ///< one pinned staging buffer a role, `slots` experts wide
        std::size_t pin_bytes[3] = {0, 0, 0};
        cudaEvent_t filled{};             ///< the batch's H2D has landed
        bool have_event = false;
        cudaEvent_t used_event{};
        bool used_recorded = false;
        bool uploaded = false;
        std::vector<int32_t> slot_of_host; ///< [n_expert], ring slot or -1, rebuilt per batch
        Buf slot_dev;                      ///< its device copy
        /// Use the tier's device slot map for this block.
        Buf tier_slot_dev;
        int tier_slot_base = 0;
        int tier_slot_count = 0;
        int tier_slot_block = -1;          ///< which block `tier_slot_dev` holds
        bool tier_slot_dirty = true;
    };
    PrefillRing pring;
    PrefillRing pring_ahead;
    bool pring_pipelined = false;
    bool auto_pring = false;
    std::vector<int32_t> prefill_plan;
    std::size_t prefill_cursor = 0;
    int prefill_plan_block = -1;
    PrefillRing* prefill_current = nullptr;
    std::thread prefill_issuer;
    std::mutex prefill_issue_mutex;
    std::condition_variable prefill_issue_cv;
    std::function<void()> prefill_issue_job;
    std::exception_ptr prefill_issue_error;
    bool prefill_issue_stop = false, prefill_issue_pending = false;
    static bool prefill_host_async() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_HOST_ASYNC");
            return v == nullptr || std::atoi(v) != 0;
        }();
        return on;
    }
    void prefill_issue_wait() {
        if (!prefill_host_async()) return;
        std::unique_lock<std::mutex> lock(prefill_issue_mutex);
        prefill_issue_cv.wait(lock, [&] { return !prefill_issue_pending; });
        if (prefill_issue_error) std::rethrow_exception(prefill_issue_error);
    }
    void prefill_issue_shutdown() {
        if (!prefill_issuer.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(prefill_issue_mutex);
            prefill_issue_stop = true;
        }
        prefill_issue_cv.notify_all(); prefill_issuer.join();
    }
    void prefill_schedule(std::size_t at, cudaStream_t stream) {
        if (!prefill_host_async()) { prefill_prepare(at, stream); return; }
        if (!prefill_issuer.joinable()) {
            const int device = strata::hy4_flash::own::engine_device();
            prefill_issue_stop = false;
            prefill_issuer = std::thread([this, device] {
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock<std::mutex> lock(prefill_issue_mutex);
                        prefill_issue_cv.wait(lock, [&] { return prefill_issue_stop || (bool) prefill_issue_job; });
                        if (!prefill_issue_job && prefill_issue_stop) return;
                        job = std::move(prefill_issue_job); prefill_issue_job = nullptr;
                    }
                    std::exception_ptr failure;
                    try {
                        if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("prefill issuer: set device failed");
                        job();
                    } catch (...) { failure = std::current_exception(); }
                    {
                        std::lock_guard<std::mutex> lock(prefill_issue_mutex);
                        prefill_issue_error = failure;
                        prefill_issue_pending = false;
                    }
                    prefill_issue_cv.notify_all();
                }
            });
        }
        {
            std::lock_guard<std::mutex> lock(prefill_issue_mutex);
            if (prefill_issue_pending) throw std::runtime_error("prefill issuer: outstanding supply job");
            if (prefill_issue_error) std::rethrow_exception(prefill_issue_error);
            prefill_issue_pending = true;
            prefill_issue_job = [this, at, stream] { prefill_prepare(at, stream); };
        }
        prefill_issue_cv.notify_all();
    }
    static bool prefill_pipeline_on() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_PIPELINE");
            if (v != nullptr) return std::atoi(v) != 0;
            // Discrete GPUs benefit from double-buffered ring overlap; GB10 UMA regresses -11% TG.
            const auto at = detect_arch_tuning(own::engine_device());
            return !at.unified_memory;
        }();
        return on;
    }
    PrefillRing& prefill_bank(std::size_t at) {
        return ((at / (std::size_t) pring.slots) & 1) ? pring_ahead : pring;
    }

    /// Build the ring once. `slots` is the batch width; see the note above on what it costs and does not buy.
    bool prefill_ring_open_one(PrefillRing& pring, int slots, int n_expert_in, std::string& err) {
        if (pring.dev != nullptr) return true;
        if (slots <= 0 || n_expert_in <= 0 || pool_i < 0 || n_pools <= 0) {
            err = "prefill ring: no pool to size against";
            return false;
        }
        std::size_t max_stride[3] = {0, 0, 0};
        for (int pi = 0; pi < n_pools; ++pi) {
            for (int r = 0; r < 3; ++r) {
                const std::size_t nb = pools[pi].bytes_r[r] ? pools[pi].bytes_r[r] : pools[pi].stride_r[r];
                if (nb > max_stride[r]) max_stride[r] = nb;
            }
        }
        std::size_t total = 0;
        for (int r = 0; r < 3; ++r) {
            pring.stride_r[r] = max_stride[r];
            pring.plane[r] = total;
            total += (std::size_t) slots * max_stride[r];
        }
        // The MMQ tail guard, as everywhere else a sized slot is read by MMQ.
        total += strata::hy4_flash::pgemm::kSlotGuard;
        if (cudaMalloc(&pring.dev, total) != cudaSuccess) {
            cudaGetLastError();
            err = "prefill ring: no room for " + std::to_string(total >> 20) + " MiB";
            return false;
        }
        if (cudaMemset(pring.dev, 0, total) != cudaSuccess ||
            cudaStreamSynchronize(0) != cudaSuccess) {   // the guard, and any slot never written
            cudaGetLastError();
            err = "prefill ring: cannot clear";
            return false;
        }
        for (int r = 0; r < 3; ++r) {
            pring.pin_bytes[r] = (std::size_t) slots * max_stride[r];
            if (cudaHostAlloc(&pring.pin[r], pring.pin_bytes[r], strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
                cudaGetLastError();
                err = "prefill ring: no pinned staging";
                return false;
            }
        }
        if (cudaEventCreateWithFlags(&pring.filled, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "prefill ring: no event";
            return false;
        }
        pring.have_event = true;
        if (cudaEventCreateWithFlags(&pring.used_event, cudaEventDisableTiming) != cudaSuccess) {
            err = "prefill ring: no used event";
            return false;
        }
        pring.slots = slots;
        pring.slot_of_host.assign((std::size_t) n_expert_in, -1);
        pring.tier_slot_dev = Buf((std::size_t) n_expert_in * sizeof(int32_t));
        pring.slot_dev = Buf((std::size_t) n_expert_in * sizeof(int32_t));
        if (pring.slot_dev.p == nullptr || pring.tier_slot_dev.p == nullptr) {
            err = "prefill ring: no room for the slot map";
            return false;
        }
        return true;
    }

    bool prefill_ring_open(int total_slots, int n_expert_in, std::string& err, int pipeline_override = -1) {
        // Two banks share the original slot budget; pipeline mode does not silently double VRAM.
        const bool pipe = pipeline_override >= 0 ? (pipeline_override != 0) : prefill_pipeline_on();
        const int width = pipe ? total_slots / 2 : total_slots;
        if (width <= 0) { err = "prefill pipeline needs at least two total slots"; return false; }
        if (!prefill_ring_open_one(pring, width, n_expert_in, err) ||
            (pipe && !prefill_ring_open_one(pring_ahead, width, n_expert_in, err))) {
            prefill_ring_close(); // rollback partial allocation; never publish a half-built bank
            return false;
        }
        pring_pipelined = pipe;
        return true;
    }

    /// Stage a batch and publish its expert-to-ring-slot map after the copy completes.
    bool prefill_ring_stage(PrefillRing& pring, int block_id, const std::vector<int32_t>& want, const int32_t** slot_map_dev,
                            cudaStream_t compute, std::string& err, bool async = false) {
        if (pring.dev == nullptr || pring.slots <= 0) { err = "prefill ring: not open"; return false; }
        // Host staging cannot be reused until its previous DMA is complete. Device weights and map
        // cannot be overwritten until the last MMQ/admission consumer has released this bank.
        if (async) {
            if (pring.uploaded && cudaEventSynchronize(pring.filled) != cudaSuccess) {
                err = "prefill ring: previous DMA failed"; return false;
            }
            if (pring.used_recorded && cudaStreamWaitEvent(copy, pring.used_event, 0) != cudaSuccess) {
                err = "prefill ring: cannot wait for consumer"; return false;
            }
        } else if (cudaStreamSynchronize(compute) != cudaSuccess) {
            err = "prefill ring: cannot drain compute before reuse"; return false;
        }
        if ((int) want.size() > pring.slots) { err = "prefill ring: batch wider than the ring"; return false; }
        if (gg == nullptr || !pool) { err = "prefill ring: no file or pool"; return false; }
        for (int r = 0; r < 3; ++r) if (stride[r] > pring.stride_r[r]) {
            err = "prefill ring: later pool exceeds allocated plane stride"; return false;
        }

        // The map: -1 everywhere, then this batch's experts at their ring slot. Rebuilt rather than patched,
        // because a stale entry from the previous batch would silently read another expert's weights.
        std::fill(pring.slot_of_host.begin(), pring.slot_of_host.end(), -1);
        for (std::size_t i = 0; i < want.size(); ++i) {
            const int e = want[i];
            if (e < 0 || (std::size_t) e >= pring.slot_of_host.size()) {
                err = "prefill ring: expert id out of range";
                return false;
            }
            pring.slot_of_host[(std::size_t) e] = (int32_t) i;
        }

        const int n = (int) want.size();
        static const bool direct_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_DIRECT_DMA");
            return v == nullptr || std::atoi(v) != 0;
        }();
        bool direct = !exclusive && direct_on && gg->expert_pin_ready();
        std::vector<const char*> sources((std::size_t) n * 3);
        if (direct) for (int r = 0; r < 3; ++r) for (int i = 0; i < n; ++i) {
            const void* src = gg->at(base[r] + (uint64_t) want[(std::size_t) i] * stride[r], stride[r]);
            sources[(std::size_t) r * n + i] = static_cast<const char*>(src);
            direct = direct && src != nullptr && gg->is_pinned_ptr(src, stride[r]);
        }
        if (exclusive && ((direct_swap_enabled() && direct_ram_base() != nullptr) ||
            std::any_of(want.begin(), want.end(), [&](int e) {
                return slot_of[block_id * n_expert + e] >= 0;
            }))) {
            const auto& q = pools[pool_of[block_id]];
            const bool direct_ram = direct_ram_base() != nullptr;
            if (!direct_ram) {
                std::atomic<bool> ram_missing{false};
                for (int r = 0; r < 3; ++r) {
                    const std::size_t per = stride[r];
                    pool->run(n, [&](int i) {
                        if (ram_missing.load(std::memory_order_relaxed)) return;
                        const int key = block_id * n_expert + want[i];
                        if (slot_of[key] >= 0) return;
                        const void* src = ram_plane(key, r);
                        if (!src) { ram_missing.store(true, std::memory_order_relaxed); return; }
                        auto* stage = static_cast<char*>(pring.pin[r]) + size_t(i) * pring.stride_r[r];
                        std::memcpy(stage, src, per);
                    });
                    if (ram_missing.load(std::memory_order_relaxed)) {
                        err = "prefill ring: missing RAM expert"; return false;
                    }
                }
            }
            for (int r = 0; r < 3; ++r) for (int i = 0; i < n; ++i) {
                const int key = block_id * n_expert + want[i];
                const int slot = slot_of[key];
                const void* src = nullptr;
                if (slot >= 0) {
                    src = static_cast<const char*>(tier.p) + q.plane[r] + size_t(slot) * q.stride_r[r];
                } else if (direct_ram) {
                    src = ram_plane(key, r);
                    if (!src) { err = "prefill ring: missing RAM expert"; return false; }
                } else {
                    src = static_cast<char*>(pring.pin[r]) + size_t(i) * pring.stride_r[r];
                }
                auto* dst = static_cast<char*>(pring.dev) + pring.plane[r] + size_t(i) * pring.stride_r[r];
                const cudaError_t copy_rc = (slot >= 0)
                    ? cudaMemcpyAsync(dst, src, stride[r], cudaMemcpyDeviceToDevice, copy)
                    : (direct_ram ? copy_ram_async(dst, src, stride[r], cudaMemcpyHostToDevice, copy)
                                  : cudaMemcpyAsync(dst, src, stride[r], cudaMemcpyHostToDevice, copy));
                if (copy_rc != cudaSuccess) {
                    err = "prefill ring: resident expert copy failed"; return false;
                }
            }
        } else if (direct) {
            OffloadNvtx mark("hy4-flash.prefill_direct_dma");
            for (int r = 0; r < 3; ++r) for (int i = 0; i < n;) {
                int end = i + 1;
                while (end < n && want[(std::size_t) end] == want[(std::size_t) end - 1] + 1 &&
                       sources[(std::size_t) r * n + end] == sources[(std::size_t) r * n + i] +
                           (std::size_t) (end - i) * stride[r]) ++end;
                char* dst = static_cast<char*>(pring.dev) + pring.plane[r] + (std::size_t) i * pring.stride_r[r];
                if (gg->copy_expert_rows_async(dst, pring.stride_r[r], sources[(std::size_t) r * n + i],
                                               stride[r], end - i, copy) != cudaSuccess) {
                    err = "prefill ring: direct H2D failed"; return false;
                }
                i = end;
            }
        } else if (ssd_active && ssd_store && ssd_store->active()) {
        // Plan 3 S4 Version 2: ring-based Direct-IO group read-ahead (for 16 GB cards / short turns
        // where a 2.2 GB whole-layer buffer doesn't fit or isn't worthwhile).
        OffloadNvtx mark("hy4-flash.prefill_ssd_group");
        void* dst_planes[3] = {
            pring.pin[0],
            pring.pin[1],
            pring.pin[2]
        };
        std::size_t ram_skipped = 0;
        if (!SsdPrefillReadAhead::read_group(*ssd_store->queue(), *ssd_store, block_id,
                                             want.data(), n, dst_planes, pring.stride_r, &ram_skipped)) {
            err = "prefill ring(S4 v2): Direct-IO group read failed";
            return false;
        }
        if (ram_skipped > 0) g_ssd_prefill_ram_skipped.fetch_add(ram_skipped, std::memory_order_relaxed);
        for (int r = 0; r < 3; ++r) {
            char* to = static_cast<char*>(pring.dev) + pring.plane[r];
            if (cudaMemcpyAsync(to, pring.pin[r], (std::size_t) n * pring.stride_r[r],
                                cudaMemcpyHostToDevice, copy) != cudaSuccess) {
                cudaGetLastError();
                err = "prefill ring(S4 v2): H2D failed";
                return false;
            }
        }
        } else {
        // Unregistered or transient sources retain bounded pinned staging.
        OffloadNvtx mark("hy4-flash.prefill_host_prepare");
        std::atomic<bool> failed{false};
        for (int r = 0; r < 3; ++r) {
            char* into = static_cast<char*>(pring.pin[r]);
            const std::size_t per = stride[r];
            pool->run(n, [&](int i) {
                if (failed.load()) return;
                // Compute source addresses from the plane's base and per-expert byte stride.
                const uint64_t from = base[r] + (uint64_t) want[(std::size_t) i] * per;
                char* dst = into + (std::size_t) i * pring.stride_r[r];
                if (!read_plane(*gg, block_id*n_expert + want[i], r, from, dst, per)) failed.store(true);
            });
            if (failed.load()) { err = "prefill ring: cannot read the expert weights"; return false; }
        }

        // ---- one H2D a role. The plane strides match the tier's, so MMQ reads the ring exactly as it
        // reads the tier: `w + slot * stride_r[r]`.
        for (int r = 0; r < 3; ++r) {
            char* to = static_cast<char*>(pring.dev) + pring.plane[r];
            if (cudaMemcpyAsync(to, pring.pin[r], (std::size_t) n * pring.stride_r[r],
                                cudaMemcpyHostToDevice, copy) != cudaSuccess) {
                cudaGetLastError();
                err = "prefill ring: H2D failed";
                return false;
            }
        }
        } // staged source
        if (cudaMemcpyAsync(pring.slot_dev.p, pring.slot_of_host.data(),
                            pring.slot_of_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                            copy) != cudaSuccess) {
            cudaGetLastError();
            err = "prefill ring: slot map H2D failed";
            return false;
        }
        if (cudaEventRecord(pring.filled, copy) != cudaSuccess ||
            (!async && cudaEventSynchronize(pring.filled) != cudaSuccess)) {
            cudaGetLastError();
            err = "prefill ring: cannot wait for the batch";
            return false;
        }
        pring.uploaded = true;
        prefill_weight_bytes.fetch_add((uint64_t)n*(stride[0]+stride[1]+stride[2]),std::memory_order_relaxed);
        prefill_weight_transfers.fetch_add(n,std::memory_order_relaxed);
        *slot_map_dev = static_cast<const int32_t*>(pring.slot_dev.p);
        return true;
    }

    /// Admit staged prompt experts into available permanent slots for subsequent chunks and decode.
    /// When `identity_indexed` is true (whole-layer staging bank), expert `e` lives at bank slot `e`
    /// rather than `want`'s position `i`, so `want` may be heat-sorted without mis-indexing `bank`.
    bool prefill_ring_admit(PrefillRing& bank, int block_id, const std::vector<int32_t>& want, cudaStream_t copy_on,
                            bool identity_indexed = false, int max_admit = -1) {
        if (bank.dev == nullptr || pool_i < 0 || n_expert <= 0) return false;
        TierPool& q = pools[pool_i];
        const int permanent = q.permanent_alloc();
        if (q.next_free >= permanent) return false;
        const bool same_stride = (bank.stride_r[0] == q.stride_r[0] &&
                                  bank.stride_r[1] == q.stride_r[1] &&
                                  bank.stride_r[2] == q.stride_r[2]);
        bool any = false;
        int admitted_here = 0;
        for (std::size_t i = 0; i < want.size();) {
            if (max_admit >= 0 && admitted_here >= max_admit) break;
            const int e0 = want[i];
            if (e0 < 0 || e0 >= n_expert) { ++i; continue; }
            const std::size_t key0 = (std::size_t) block_id * (std::size_t) n_expert + (std::size_t) e0;
            if (key0 >= slot_of.size() || slot_of[key0] >= 0) { ++i; continue; }
            if (q.next_free >= permanent) {
                if (peer.ready()) {
                    if (peer_resident.size() < slot_of.size()) peer_resident.resize(slot_of.size(), 0);
                    const bool all_experts = (want.size() >= (std::size_t) n_expert);
                    for (std::size_t j = i; j < want.size(); ++j) {
                        const int ej = want[j];
                        if (ej < 0 || ej >= n_expert) continue;
                        const std::size_t kj = (std::size_t) block_id * (std::size_t) n_expert + (std::size_t) ej;
                        if (kj < slot_of.size() && slot_of[kj] < 0) {
                            if (!all_experts || !hot_cache || heat.score(kj) > 0) peer_resident[kj] = 1;
                        }
                    }
                }
                break;
            }
            const int slot0 = q.next_free;
            std::size_t run = 1;
            const int cap_left = (max_admit >= 0) ? (max_admit - admitted_here) : permanent;
            if (same_stride) {
                while (i + run < want.size() && slot0 + (int) run < permanent && (int) run < cap_left) {
                    const int en = want[i + run];
                    if (en < 0 || en >= n_expert) break;
                    if (identity_indexed && en != e0 + (int) run) break;
                    const std::size_t kn = (std::size_t) block_id * (std::size_t) n_expert + (std::size_t) en;
                    if (kn >= slot_of.size() || slot_of[kn] >= 0) break;
                    ++run;
                }
            }
            const std::size_t bank_slot0 = identity_indexed ? (std::size_t) e0 : i;
            bool copy_ok = true;
            for (int r = 0; r < 3; ++r) {
                const char* src = static_cast<const char*>(bank.dev) + bank.plane[r] +
                                  bank_slot0 * bank.stride_r[r];
                char* dst = static_cast<char*>(tier.p) + q.plane[r] + (std::size_t) slot0 * q.stride_r[r];
                const std::size_t copy_bytes = run * (same_stride ? q.stride_r[r] : (q.bytes_r[r] ? q.bytes_r[r] : bank.stride_r[r]));
                if (cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToDevice, copy_on) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    copy_ok = false;
                    break;
                }
            }
            if (!copy_ok) return any;
            for (std::size_t j = 0; j < run; ++j) {
                const int ej = want[i + j];
                const std::size_t kj = (std::size_t) block_id * (std::size_t) n_expert + (std::size_t) ej;
                const int slot = slot0 + (int) j;
                slot_of[kj] = slot;
                key_of[(std::size_t) (q.g0 + slot)] = (int32_t) kj;
                used[(std::size_t) (q.g0 + slot)] = 1;
            }
            q.next_free = slot0 + (int) run;
            async_map_dirty = true;
            pring.tier_slot_dirty = true;
            any = true;
            prefill_admitted += (long) run;
            admitted_here += (int) run;
            i += run;
        }
        return any;
    }

    long prefill_admitted = 0;   ///< experts the prompt put into free tier slots, cumulative
    std::atomic<uint64_t> prefill_weight_bytes{0},prefill_weight_transfers{0};

    /// The tier's `slot_of` row for one block, on the device. Re-uploaded when admission moved it or when
    /// the block changed; the row is `n_expert` ints and a chunk has 41 of them, so this is a few KB.
    const int32_t* prefill_tier_slots(int block_id, cudaStream_t on) {
        if (pring.tier_slot_dev.p == nullptr || n_expert <= 0) return nullptr;
        const std::size_t at = (std::size_t) block_id * (std::size_t) n_expert;
        if (at + (std::size_t) n_expert > slot_of.size()) return nullptr;
        if (pring.tier_slot_block != block_id || pring.tier_slot_dirty) {
            static const bool compact = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_RESIDENT_MMQ");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const int32_t* upload = slot_of.data() + at;
            std::vector<int32_t> relative;
            pring.tier_slot_base = 0;
            pring.tier_slot_count = pools[pool_i].n;
            if (compact) {
                int lo = pools[pool_i].n, hi = -1;
                for (int e = 0; e < n_expert; ++e) if (upload[e] >= 0) {
                    lo = std::min(lo, upload[e]); hi = std::max(hi, upload[e]);
                }
                pring.tier_slot_base = hi >= 0 ? lo : 0;
                pring.tier_slot_count = hi >= 0 ? hi - lo + 1 : 0;
                // Match the staged MMQ grid to preserve its accumulation order.
                if (pring.tier_slot_count && pring.slots > 0) {
                    const int width = pring.slots;
                    const int rounded = ((pring.tier_slot_count + width - 1) / width) * width;
                    if (rounded <= pools[pool_i].n) {
                        pring.tier_slot_base = std::min(lo, pools[pool_i].n - rounded);
                        pring.tier_slot_count = rounded;
                    } else {
                        // The pool cannot supply a full grid; the staging ring can.
                        pring.tier_slot_count = 0;
                    }
                }
                relative.assign(upload, upload + n_expert);
                for (int32_t& v : relative) if (v >= 0) v -= pring.tier_slot_base;
                upload = relative.data();
            }
            // Restrict MMQ to this block's live physical span; otherwise most of its expert grid is
            // empty (the pool includes all layers). This also keeps the tile heuristic meaningful.
            if (cudaMemcpyAsync(pring.tier_slot_dev.p, upload,
                                (std::size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice,
                                on) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            if (cudaStreamSynchronize(on) != cudaSuccess) { cudaGetLastError(); return nullptr; }
            pring.tier_slot_block = block_id;
            pring.tier_slot_dirty = false;
        }
        return static_cast<const int32_t*>(pring.tier_slot_dev.p);
    }

    /// The ring as an `ExpertGroup`, so the batched MMQ addresses it the way it addresses the tier.
    void prefill_ring_group(const PrefillRing& pring, ExpertGroup* out) const {
        out->gate = static_cast<const char*>(pring.dev) + pring.plane[0];
        out->gate_stride = pring.stride_r[0];
        out->up = static_cast<const char*>(pring.dev) + pring.plane[1];
        out->up_stride = pring.stride_r[1];
        out->down = static_cast<const char*>(pring.dev) + pring.plane[2];
        out->down_stride = pring.stride_r[2];
        out->index = nullptr;
    }

    void prefill_ring_close_one(PrefillRing& pring) {
        if (pring.dev != nullptr) { cudaFree(pring.dev); pring.dev = nullptr; }
        for (int r = 0; r < 3; ++r)
            if (pring.pin[r] != nullptr) { cudaFreeHost(pring.pin[r]); pring.pin[r] = nullptr; }
        if (pring.have_event) { cudaEventDestroy(pring.filled); pring.have_event = false; }
        if (pring.used_event) { cudaEventDestroy(pring.used_event); pring.used_event = nullptr; }
        pring.used_recorded = false;
        pring.uploaded = false;
        pring.slot_dev = Buf();
        pring.tier_slot_dev = Buf();
        pring.tier_slot_block = -1;
        pring.slots = 0;
    }

    void prefill_ring_close() {
        prefill_issue_shutdown();
        // cudaFree waits for device users; host staging must also outlive outstanding H2D copies.
        if (copy != nullptr) cudaStreamSynchronize(copy);
        prefill_ring_close_one(pring);
        prefill_ring_close_one(pring_ahead);
        pring_pipelined = false;
        prefill_plan.clear();
        prefill_current = nullptr;
    }

    void prefill_plan_begin(int block_id, const int32_t* ids, int n, cudaStream_t stream) {
        if (n <= 0 || ids == nullptr) throw std::runtime_error("prefill pipeline: empty plan");
        prefill_issue_wait(); // previous plan/source metadata must not be changed under the issuer
        prefill_plan.assign(ids, ids + n);
        prefill_cursor = 0;
        prefill_plan_block = block_id;
        prefill_current = nullptr;
        prefill_schedule(0, stream);
    }

    void prefill_prepare(std::size_t at, cudaStream_t stream) {
        const std::size_t end = std::min(at + (std::size_t) pring.slots, prefill_plan.size());
        std::vector<int32_t> want(prefill_plan.begin() + at, prefill_plan.begin() + end);
        const int32_t* ignored = nullptr;
        std::string err;
        if (!prefill_ring_stage(prefill_bank(at), prefill_plan_block, want, &ignored, stream, err, true))
            throw std::runtime_error("prefill pipeline supply: " + err);
    }

    PrefillRing& prefill_acquire(int block_id, const std::vector<int32_t>& want, cudaStream_t stream) {
        if (block_id != prefill_plan_block || prefill_cursor + want.size() > prefill_plan.size() ||
            !std::equal(want.begin(), want.end(), prefill_plan.begin() + prefill_cursor))
            throw std::runtime_error("prefill pipeline: batch does not match published plan");
        prefill_issue_wait(); // ready event must have been RECORDED before the device wait is enqueued
        PrefillRing& bank = prefill_bank(prefill_cursor);
        if (cudaStreamWaitEvent(stream, bank.filled, 0) != cudaSuccess)
            throw std::runtime_error("prefill pipeline: cannot wait for ready bank");
        prefill_current = &bank;
        prefill_cursor += want.size();
        // The next bank is independent of this batch. Its used event was recorded after its previous
        // scatter/admission, so uploading it can overlap the current batch's three MMQ products.
        if (prefill_cursor < prefill_plan.size()) prefill_schedule(prefill_cursor, stream);
        return bank;
    }

    void prefill_release(cudaStream_t stream) {
        if (prefill_current == nullptr ||
            cudaEventRecord(prefill_current->used_event, stream) != cudaSuccess)
            throw std::runtime_error("prefill pipeline: cannot release consumed bank");
        prefill_current->used_recorded = true;
        prefill_current = nullptr;
    }

    bool prefill_all(Gguf& g, const std::vector<std::string>& prefix) {
        if (complete) return true;
        if (!pools_full || tier.p == nullptr || n_expert <= 0 || !pool) return false;
        if (prefix.size() < pool_of.size()) return false;
        if (!ensure_copy()) return false;
        // Use a pinned ring for asynchronous transfers from pageable model storage.
        static constexpr std::size_t kChunk = (std::size_t) 64 << 20;
        static constexpr int kRing = 2;
        void* stage[kRing] = {};
        cudaEvent_t done[kRing] = {};
        bool in_flight[kRing] = {};
        bool bad = false;
        for (int i = 0; i < kRing && !bad; ++i) {
            if (cudaHostAlloc(&stage[i], kChunk, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) bad = true;
            else if (cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess) bad = true;
        }
        const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        char* tbase = static_cast<char*>(tier.p);
        int ring = 0;
        for (int il = 0; il < (int) pool_of.size() && !bad; ++il) {
            const int p = pool_of[(std::size_t) il];
            if (p < 0 || block_base[(std::size_t) il] < 0) continue;
            const TierPool& q = pools[p];
            for (int r = 0; r < 3 && !bad; ++r) {
                const TensorInfo* t = g.info(prefix[(std::size_t) il] + names[r]);
                if (t == nullptr) { bad = true; break; }
                const uint64_t ne = t->shape.size() > 2 ? t->shape[2] : 1;
                if (ne == 0 || (int) ne != n_expert) { bad = true; break; }
                const std::size_t per = (std::size_t) (hy4_tensor_payload_bytes(*t) / ne);
                if (per == 0 || per > q.stride_r[r]) { bad = true; break; }
                const uint64_t src0 = g.data_start() + t->offset;
                char* dst0 = tbase + q.plane[r] +
                             (std::size_t) block_base[(std::size_t) il] * q.stride_r[r];
                // One run for the whole tensor when the plane's stride matches the file's - which is what
                // zero padding means - and expert by expert when it does not.
                const bool packed = per == q.stride_r[r];
                const int runs = packed ? 1 : n_expert;
                const std::size_t run = packed ? per * (std::size_t) n_expert : per;
                for (int u = 0; u < runs && !bad; ++u) {
                    for (std::size_t off = 0; off < run && !bad;) {
                        const std::size_t n = run - off < kChunk ? run - off : kChunk;
                        if (in_flight[ring] && cudaEventSynchronize(done[ring]) != cudaSuccess) {
                            bad = true;
                            break;
                        }
                        const uint64_t from = src0 + (uint64_t) u * per + off;
                        char* to = dst0 + (std::size_t) u * q.stride_r[r] + off;
                        const int parts =
                            (int) (n >> 20 == 0 ? 1 : (n >> 20 < kWays ? n >> 20 : (std::size_t) kWays));
                        std::atomic<bool> failed{false};
                        char* into = static_cast<char*>(stage[ring]);
                        pool->run(parts, [&](int i) {
                            const std::size_t lo = n * (std::size_t) i / (std::size_t) parts;
                            const std::size_t hi = n * (std::size_t) (i + 1) / (std::size_t) parts;
                            if (hi <= lo) return;
                            if (const void* src = exclusive ? nullptr : g.at(from + lo, hi - lo))
                                std::memcpy(into + lo, src, hi - lo);
                            else if (!g.pread_at(from + lo, into + lo, hi - lo))
                                failed.store(true);
                        });
                        if (failed.load()) { bad = true; break; }
                        if (cudaMemcpyAsync(to, stage[ring], n, cudaMemcpyHostToDevice, copy) !=
                            cudaSuccess) {
                            bad = true;
                            break;
                        }
                        cudaEventRecord(done[ring], copy);
                        in_flight[ring] = true;
                        ring = (ring + 1) % kRing;
                        h2d_bytes += n;
                        off += n;
                    }
                }
            }
        }
        if (!bad && cudaStreamSynchronize(copy) != cudaSuccess) bad = true;
        for (int i = 0; i < kRing; ++i) {
            if (done[i] != nullptr) cudaEventDestroy(done[i]);
            if (stage[i] != nullptr) cudaFreeHost(stage[i]);
        }
        if (bad) return false;
        // The residency table every block now satisfies, and its device copy. Both are constant from here:
        // nothing is evicted, because nothing has to be.
        for (int il = 0; il < (int) pool_of.size(); ++il) {
            if (pool_of[(std::size_t) il] < 0) continue;
            const std::size_t at = (std::size_t) il * (std::size_t) n_expert;
            for (int e = 0; e < n_expert; ++e)
                slot_of[at + (std::size_t) e] = block_base[(std::size_t) il] + e;
        }
        slot_dev = Buf(slot_of.size() * sizeof(int32_t));
        if (slot_dev.p == nullptr) return false;
        if (cudaMemcpy(slot_dev.p, slot_of.data(), slot_of.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(0) != cudaSuccess)
            return false;
        for (int p = 0; p < n_pools; ++p) pools[p].next_free = pools[p].n;
        complete = true;
        return true;
    }

    /// Locate this block's three resident expert planes and their strides.
    bool resident_group_raw(int il, ExpertGroup* out) const {
        if (il < 0 || (std::size_t) il >= pool_of.size()) return false;
        const int p = pool_of[(std::size_t) il];
        if (p < 0 || tier.p == nullptr) return false;
        const TierPool& q = pools[p];
        out->gate = static_cast<const char*>(tier.p) + q.plane[0];
        out->gate_stride = q.stride_r[0];
        out->up = static_cast<const char*>(tier.p) + q.plane[1];
        out->up_stride = q.stride_r[1];
        out->gate_up = q.packed_gu ? (static_cast<const char*>(tier.p) + q.plane[0]) : nullptr;
        out->gate_up_stride = q.packed_gu ? q.stride_r[0] : 0;
        out->down = static_cast<const char*>(tier.p) + q.plane[2];
        out->down_stride = q.stride_r[2];
        out->index = nullptr;
        return true;
    }

    bool resident_group(int il, ExpertGroup* out) const {
        if (!complete || il < 0 || (std::size_t) il >= pool_of.size()) return false;
        const int p = pool_of[(std::size_t) il];
        if (p < 0) return false;
        const TierPool& q = pools[p];
        out->gate = static_cast<const char*>(tier.p) + q.plane[0];
        out->gate_stride = q.stride_r[0];
        out->up = static_cast<const char*>(tier.p) + q.plane[1];
        out->up_stride = q.stride_r[1];
        out->gate_up = q.packed_gu ? (static_cast<const char*>(tier.p) + q.plane[0]) : nullptr;
        out->gate_up_stride = q.packed_gu ? q.stride_r[0] : 0;
        out->down = static_cast<const char*>(tier.p) + q.plane[2];
        out->down_stride = q.stride_r[2];
        out->index = nullptr;   // the caller maps the router's ids through `slot_dev`
        return true;
    }

    /// Point at one block's three expert tensors. False when any is missing or will not fit.
    bool open_block(Gguf& g, const std::string& prefix, int block_index, int expert_dim, int expert_ff,
                    cudaStream_t compute) {
        gg = &g;
        ok = false;
        block = block_index;
        // Which pool this block's slots come from, decided once in `open_tier` from the file's own sizes.
        pool_i = block_index >= 0 && (std::size_t) block_index < pool_of.size()
                     ? pool_of[(std::size_t) block_index] : -1;
        if (pool_i < 0) return false;
        if (!ensure_copy()) return false;
        (void) compute;   // the arena barrier is per token, in `begin`
        const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int r = 0; r < 3; ++r) {
            const TensorInfo* t = g.info(prefix + names[r]);
            if (t == nullptr) return false;
            base[r] = g.data_start() + t->offset;
            // ne2 is the expert count, so one expert is the payload divided by it.
            const uint64_t n_expert = t->shape.size() > 2 ? t->shape[2] : 1;
            if (n_expert == 0) return false;
            stride[r] = (std::size_t) (hy4_tensor_payload_bytes(*t) / n_expert);
            for (int w = 0; w < kWays; ++w) {
                // Size slots by bytes because expert quantization can vary by layer.
                if (pin_bytes[w][r] < stride[r]) {
                    // Nothing may be reading it. The copy stream is the only other user of this way and
                    // its last operation on it is `ev_copy[w]`.
                    if (ev_copy_set[0]) cudaEventSynchronize(ev_copy[0]);
                    if (pin[w][r] != nullptr) cudaFreeHost(pin[w][r]);
                    pin[w][r] = nullptr;
                    pin_bytes[w][r] = 0;
                    if (cudaHostAlloc(&pin[w][r], stride[r], strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) return false;
                    pin_bytes[w][r] = stride[r];
                }
            }
        }
        (void) expert_dim;
        (void) expert_ff;
        // The no-mapping fallback needs its own slice per position, since the positions read at once.
        plane_h[0] = 0;
        plane_h[1] = stride[0];
        plane_h[2] = stride[0] + stride[1];
        host_stride = stride[0] + stride[1] + stride[2];
        if (!g.mapped() && host.size() < (std::size_t) kWays * host_stride)
            host.resize((std::size_t) kWays * host_stride);
        ok = true;
        return true;
    }

    /// Resolve cache hits and stage misses before exposing the group's slot indices.
    bool fetch_group(const int32_t* ids, int k, ExpertGroup* out, cudaStream_t compute) {
        async_map_dirty=true; // legacy CPU planner; next async entry must refresh the stable GPU map.
        if (!ok || pool_i < 0 || pools[pool_i].n <= 0 || k > (int) idx_host.size()) return false;
        cudaEventRecord(ev_arena, compute);
        cudaStreamWaitEvent(copy, ev_arena, 0);

        OffloadNvtx fetch_nvtx("hy4-flash.fetch_group");
        // Plan all hits and staging destinations using pool-local indices.
        TierPool& q = pools[pool_i];
        const int g0 = q.g0;
        const int permanent = q.n - q.overflow;
        { OffloadNvtx plan_nvtx("hy4-flash.cache_plan");
        std::vector<uint8_t> hit_mask;
        if(!plan_slots(block,pool_i,ids,k,idx_host,hit_mask,miss))return false;

        } // cache plan
        static const bool guard_slots = std::getenv("HY4_FLASH_CAUSAL_SLOT_GUARD") != nullptr && std::string(std::getenv("HY4_FLASH_CAUSAL_SLOT_GUARD")) == "1";
        if (guard_slots) {
            OffloadNvtx guard_nvtx("hy4-flash.slot_guard");
            for (int j = 0; j < k; ++j) {
                const int s = idx_host[(std::size_t)j];
                const int key = block * n_expert + ids[j];
                bool valid = s >= 0 && s < q.n;
                if (valid && s < permanent) valid = key_of[(std::size_t)(g0+s)] == key;
                else if (valid) {
                    valid = false;
                    for (const Miss& m : miss) if (m.slot == s && m.expert == ids[j]) valid = true;
                }
                if (!valid) {
                    std::fprintf(stderr, "CAUSAL_WRONG_SLOT block=%d selected=%d expert=%d slot=%d\n",block,j,ids[j],s);
                    return false;
                }
            }
        }

        // Wait for the previous copies before reusing their pinned buffers.
        if (exclusive && !miss.empty()) {
            if (!transfer_exclusive(block, stride, miss)) return false;
        } else if (!miss.empty()) {
            static const bool direct_option=[] {
                const char* v=std::getenv("STRATA_HY4_FLASH_VERIFY_DIRECT_DMA");return v==nullptr||std::atoi(v)!=0;
            }();
            bool direct=direct_option && gg->expert_pin_ready();
            if (direct) {
                for (const Miss& m : miss) for (int r = 0; r < 3; ++r) {
                    const void* src = gg->at(base[r] + (uint64_t) m.expert * stride[r], stride[r]);
                    if (!src || !gg->is_pinned_ptr(src, stride[r])) { direct = false; break; }
                }
            }
            { OffloadNvtx wait_nvtx("hy4-flash.previous_copy_wait");
            if (ev_copy_set[0]) cudaEventSynchronize(ev_copy[0]); }
            const auto t0 = std::chrono::steady_clock::now();
            bool bad = false;
            { OffloadNvtx stage_nvtx("hy4-flash.mmap_to_pinned");
            if (!direct) pool->run((int) miss.size(), [&](int i) {
                const Miss& m = miss[(std::size_t) i];
                for (int r = 0; r < 3; ++r) {
                    const std::size_t n = stride[r];
                    const uint64_t off = base[r] + (uint64_t) m.expert * n;
                    const void* src = gg->at(off, n);
                    if (src == nullptr) {
                        uint8_t* mine = host.data() + (std::size_t) m.pin_slot * host_stride + plane_h[r];
                        if (!gg->pread_at(off, mine, n)) {
                            bad = true;
                            return;
                        }
                        src = mine;
                    }
                    std::memcpy(static_cast<char*>(pin[m.pin_slot][r]), src, n);
                }
            });
            } // pinned staging
            if (bad) return false;
            t_read += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            OffloadNvtx upload_nvtx("hy4-flash.enqueue_expert_h2d");
            char* tbase = static_cast<char*>(tier.p);
            for (const Miss& m : miss) {
                for (int r = 0; r < 3; ++r) {
                    const std::size_t n = stride[r];
                    if (gg->copy_expert_async(tbase + q.plane[r] + (std::size_t) m.slot * q.stride_r[r],
                                              direct ? gg->at(base[r]+(uint64_t)m.expert*n,n) : pin[m.pin_slot][r],
                                              n, copy) != cudaSuccess)
                        return false;
                    h2d_bytes += n;
                }
            }
            cudaEventRecord(ev_copy[0], copy);
            ev_copy_set[0] = true;
            n_fetch += (long) miss.size();
        }

        // The index itself, and the one wait the arithmetic needs: everything staged above is on the copy
        // stream, so one event covers all of it.
        OffloadNvtx idx_nvtx("hy4-flash.index_h2d_and_compute_wait");
        if (cudaMemcpyAsync(idx_dev.p, idx_host.data(), (std::size_t) k * sizeof(int32_t),
                            cudaMemcpyHostToDevice, copy) != cudaSuccess)
            return false;
        cudaEventRecord(ev_group, copy);
        cudaStreamWaitEvent(compute, ev_group, 0);

        out->gate = static_cast<const char*>(tier.p) + q.plane[0];
        out->gate_stride = q.stride_r[0];
        out->up = static_cast<const char*>(tier.p) + q.plane[1];
        out->up_stride = q.stride_r[1];
        out->down = static_cast<const char*>(tier.p) + q.plane[2];
        out->down_stride = q.stride_r[2];
        out->index = idx_dev.as<int32_t>();
        return true;
    }
};

/// A scratch slot for this pass: a raw pointer into an allocation that outlives the call.
struct S {
    void* p = nullptr;
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

/// Reuse device scratch by slot and grow it only when a pass needs more capacity.
struct Scratch {
    enum Slot {
        kPos, kKvPos, kState, kNext, kEmbedSc, kHeadSc, kHcSc, kMixes, kPre, kPost, kReduced,
        kAttnOut, kFfnOut, kLogits, kEngramRows, kEngramValid, kEngramSc, kLen,
        kProjSc, kAbsorbSc, kAbsorbed, kAttnSc, kKqv, kOutSc, kFfnSc, kCurQ8,
        kIndexerSc, kIndexerSel, kExactMeta, kCount
    };
    Buf buf[kCount];
    std::size_t cap[kCount] = {};
    uint64_t generation = 0;   // changes whenever an address can change
    bool borrowed_layout = false;
    std::size_t borrowed_used[kCount] = {};
    cudaStream_t active_stream = nullptr;
    void clear() {
        for (int i=0;i<kCount;++i) { buf[i].reset(); cap[i]=0; borrowed_used[i]=0; }
        borrowed_layout=false; ++generation;
    }
    /// P4: Total bytes currently held by owned reusable scratch allocations (reused in place across turns).
    std::size_t owned_bytes() const noexcept {
        std::size_t sum = 0;
        for (int i = 0; i < kCount; ++i)
            if (buf[i].p && buf[i].owns) sum += cap[i];
        return sum;
    }
    void lend(void* base, std::size_t bytes, const std::array<std::size_t,kCount>& sizes) {
        clear(); std::size_t at=0;
        for (int i=0;i<kCount;++i) {
            const std::size_t n=(sizes[i]+255)&~std::size_t(255);
            if (n > bytes-at) throw std::runtime_error("prefill loan: scratch layout exceeds borrowed region");
            if (n) {buf[i]=Buf::borrowed(static_cast<char*>(base)+at);cap[i]=sizes[i];}
            at+=n;
        }
        borrowed_layout=true;
    }

    /// `bytes` of slot `slot`. Empty on failure, which every caller already checks for.
    S get(int slot, std::size_t bytes) {
        if (slot < 0 || slot >= kCount) return S{};
        if (bytes == 0) return S{};
        if(borrowed_layout && bytes<=cap[slot] && bytes>borrowed_used[slot]){
            // Ordinary growth allocates a zeroed Buf. A preplanned maximum capacity must not skip
            // that initialization when a later layer first requests a larger logical shape.
            // Must run on active_stream: cudaStreamNonBlocking does not synchronize with stream 0.
            const cudaError_t mrc = active_stream
                ? cudaMemsetAsync(buf[slot].p, 0, bytes, active_stream)
                : cudaMemset(buf[slot].p, 0, bytes);
            if(mrc!=cudaSuccess || (!active_stream && cudaStreamSynchronize(0)!=cudaSuccess))
                throw std::runtime_error("prefill loan: scratch initialization failed");
            borrowed_used[slot]=bytes;
        }
        // Re-made when it is too small, and also when poisoning is on - or the NaN diagnostic would only
        // ever have covered a slot's first pass.
        if (borrowed_layout && cap[slot] < bytes)
            throw std::runtime_error("prefill loan: scratch slot "+std::to_string(slot)+" needs "+
                std::to_string(bytes)+" but planned "+std::to_string(cap[slot]));
        // Release the old scratch before allocating a larger replacement to avoid a transient double
        // allocation.
        if (cap[slot] < bytes || (g_poison && !borrowed_layout)) {
            ++generation;
            buf[slot].reset();
            cap[slot] = 0;
            buf[slot] = Buf(bytes);
            cap[slot] = buf[slot].p != nullptr ? bytes : 0;
        }
        S s;
        s.p = buf[slot].p;
        return s;
    }
};

// Visible-window KV extent for mla_attention_scratch_bytes (F4):
// - Sliding-window (SWA) ring blocks only ever present at most max(swa_window + kSwaVerifyMargin, swa_window + nt) keys.
// - Sparse blocks with compressed indexer + gathered fused tensor-core attention attend at most idx_top_k + idx_kpool keys.
int attention_visible_kv(const Geometry& g, bool sliding, bool swa_ring, bool sparse_compact,
                         int nt, int kv_stride) {
    if (sliding) {
        if (swa_ring && g.sliding_window > 0) {
            const int swa_cap = std::max(g.sliding_window + KvCache::kSwaVerifyMargin,
                                         g.sliding_window + nt);
            return std::min(kv_stride, swa_cap);
        }
        return kv_stride;
    }
    static const bool gather_fused_ok = [] {
        const char* fused = std::getenv("STRATA_HY4_FLASH_FUSED_ATTN");
        const char* fchk = std::getenv("STRATA_HY4_FLASH_FUSED_CHECK");
        const char* gather = std::getenv("STRATA_HY4_FLASH_ATTN_GATHER");
        const bool fused_on = fused == nullptr || std::atoi(fused) != 0;
        const bool fused_check = fchk != nullptr && std::atoi(fchk) != 0;
        const bool gather_on = gather == nullptr || std::atoi(gather) != 0;
        return fused_on && !fused_check && gather_on;
    }();
    if (sparse_compact && gather_fused_ok && g.idx_top_k > 0 && g.idx_kpool > 0) {
        return std::min(kv_stride, g.idx_top_k + g.idx_kpool);
    }
    return kv_stride;
}

std::array<std::size_t,Scratch::kCount> prefill_workspace_plan(Gguf& gg, const Geometry& g,
        int nt, int kv_stride, int base_pos, int head_rows, int mmq_slots, bool full_rows, int logit_rows,
        const KvCache* cache = nullptr) {
    std::array<std::size_t,Scratch::kCount> z{};
    const auto take=[&](int id,std::size_t n){z[id]=std::max(z[id],n);};
    const int d=g.hidden_dim,hc=g.hc_mult,kr=g.kv_lora_rank,qr=g.q_lora_rank,rot=g.rope_dim;
    take(Scratch::kPos,nt*4ull); take(Scratch::kKvPos,kv_stride*4ull);take(Scratch::kLen,8);
    for(int id:{Scratch::kState,Scratch::kNext})take(id,4ull*d*hc*nt);
    take(Scratch::kEmbedSc,embed_tokens_scratch_bytes(d,nt));
    take(Scratch::kHcSc,hc_scratch_bytes(d*hc,nt));take(Scratch::kMixes,8ull*hc*nt);
    take(Scratch::kPre,4ull*hc*nt);take(Scratch::kPost,4ull*hc*nt);
    for(int id:{Scratch::kReduced,Scratch::kAttnOut,Scratch::kFfnOut})take(id,4ull*d*nt);
    take(Scratch::kCurQ8,own::act_size(d,nt));
    take(Scratch::kEngramRows,4ull*g.engram_heads*g.engram_head_dim*nt);
    take(Scratch::kEngramValid,4ull*g.engram_heads*nt);
    take(Scratch::kEngramSc,engram_layer_scratch_bytes(d,hc,g.engram_head_dim,g.engram_heads,nt));
    take(Scratch::kLogits,4ull*g.vocab_size*logit_rows);
    take(Scratch::kHeadSc,output_head_scratch_bytes(d,hc,g.vocab_size,head_rows));
    const auto info=[&](int il,const char* suffix){const auto* t=gg.info(blk(il)+suffix);
        if(!t)throw std::runtime_error("prefill loan: missing tensor "+blk(il)+suffix);return t;};
    static const bool idx_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_INDEXER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool sparse_compact = idx_on && cache != nullptr && kv_format(*cache) != kKvF32 &&
                                strata::hy4_flash::own::compute_major() >= 8;
    const int nb=(int)g.layers.size()-g.n_mtp_blocks;
    for(int il=0;il<nb;++il){
        const auto& l=g.layers[il];const int h=l.n_heads;
        const int qh=(int)info(il,"attn_q_b.weight")->shape[1]/h;
        const int vh=(int)info(il,"attn_v_b.weight")->shape[1];
        const bool sliding = l.attention == Attention::Sliding;
        const int sel=sliding?0:g.idx_top_k+g.idx_kpool;
        const bool swa_ring = cache ? cache->block_is_ring(il)
                                    : (sliding && g.sliding_window > 0 && kv_stride > g.sliding_window + KvCache::kSwaVerifyMargin);
        const int attn_kv = attention_visible_kv(g, sliding, swa_ring, sparse_compact, nt, kv_stride);
        take(Scratch::kProjSc,mla_project_scratch_bytes(d,qr,kr,qh,rot,h,nt));
        take(Scratch::kAbsorbSc,mla_absorb_scratch_bytes(qh-rot,nt,h));
        take(Scratch::kAbsorbed,4ull*kr*nt*h);
        take(Scratch::kAttnSc,mla_attention_scratch_bytes(kr,vh,h,nt,attn_kv,sel));
        take(Scratch::kKqv,4ull*vh*h*nt);take(Scratch::kOutSc,mla_output_scratch_bytes(d,vh*h,nt));
        if(sel>0 && g.idx_kpool>0){
            const int max_nsel=g.idx_top_k+g.idx_kpool;
            const int mp=(kv_stride+g.idx_kpool-1)/g.idx_kpool+1;
            take(Scratch::kIndexerSc,indexer_scratch_bytes(g.idx_heads,g.idx_key_dim,g.idx_kpool,nt,mp,max_nsel));
            take(Scratch::kIndexerSel,4ull*std::max(max_nsel,1)*nt);
        }
        if(l.expert_ordinal<0)take(Scratch::kFfnSc,dense_ffn_scratch_bytes(d,(int)info(il,"ffn_gate.weight")->shape[1],nt));
        else {
            const auto* ge=info(il,"ffn_gate_exps.weight");const auto* ue=info(il,"ffn_up_exps.weight");
            const auto* de=info(il,"ffn_down_exps.weight");
            const int ed=(int)info(il,"ffn_routed_down.weight")->shape[1],ef=(int)ge->shape[0];
            const int ne=(int)info(il,"ffn_gate_inp.weight")->shape[1];
            take(Scratch::kFfnSc,latent_moe_scratch_bytes(d,ed,ef,ne,g.top_k,nt,(int)ge->type,
                (int)ue->type,(int)de->type,std::max(ne,mmq_slots),(full_rows?0:moe_group_rows(g.top_k,nt))));
        }
    }
    return z;
}

bool fetch_experts_cb(const int32_t* ids, int k, ExpertGroup* out, void* stream, void* user) {
    return static_cast<ExpertSlices*>(user)->fetch_group(ids, k, out, static_cast<cudaStream_t>(stream));
}

/// Supply missing experts from the prompt ring, preserving the decode tier.
bool stage_experts_cb(int block_id, const int32_t* ids, int n, ExpertGroup* out,
                      const int32_t** slot_of_dev, void* stream, void* user) {
    auto* s = static_cast<ExpertSlices*>(user);
    std::string err;
    std::vector<int32_t> want(ids, ids + n);
    ExpertSlices::PrefillRing* bank = &s->pring;
    if (s->pring_pipelined) {
        bank = &s->prefill_acquire(block_id, want, static_cast<cudaStream_t>(stream));
        *slot_of_dev = static_cast<const int32_t*>(bank->slot_dev.p);
    } else if (!s->prefill_ring_stage(*bank, block_id, want, slot_of_dev,
                                     static_cast<cudaStream_t>(stream), err)) {
        throw std::runtime_error("prefill supply: " + err);
    }
    s->prefill_ring_group(*bank, out);
    // Fill free tier slots from what we just staged, so the next chunk and the first decode steps find
    // these experts resident. Opt-out with STRATA_HY4_FLASH_PREFILL_ADMIT=0 to measure what it is worth.
    static const bool admit = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (admit) s->prefill_ring_admit(*bank, block_id, want, static_cast<cudaStream_t>(stream));
    return true;
}

void stage_plan_cb(int block, const int32_t* ids, int n, void* stream, void* user) {
    static_cast<ExpertSlices*>(user)->prefill_plan_begin(block, ids, n, static_cast<cudaStream_t>(stream));
}
void stage_release_cb(void* stream, void* user) {
    static_cast<ExpertSlices*>(user)->prefill_release(static_cast<cudaStream_t>(stream));
}


}  // namespace

/// What the residency holds for one block (or, in the last slot, for the embedding and head): the device
/// copy of each tensor, by name, with the type and shape the file gave so a later pass need not re-read the
/// directory either.
struct DenseResidency::Slot {
    struct Entry {
        void* p = nullptr;   ///< nullptr both for "absent from the file" and "would not fit"; the callers
                             ///< already treat a null weight as absent, so the two need not be told apart
        bool owns_pointer = true; // packed entries borrow their Gguf owner
        int type = 0;
        std::vector<int64_t> shape;
    };
    std::unordered_map<std::string, Entry> by_name;
    ~Slot() {
        for (auto& kv : by_name)
            if (kv.second.p != nullptr && kv.second.owns_pointer) cudaFree(kv.second.p);
    }
};

/// The file, kept open and mapped for the residency's life. See DenseResidency::Open in the header for why
/// that is not an optimisation but a correctness condition for the warm page cache.
struct DenseResidency::Open {
    Gguf gg;
    bool no_engram = false;
    explicit Open(const std::string& path, const std::string& engram_path = "", bool no_eg = false)
        : gg(path, engram_path, no_eg), no_engram(no_eg) {}
};

/// What a pass needs that is neither a weight nor the file: its device scratch and its expert fetcher.
/// Held across calls for the same reason as everything else here - allocating it per token was the cost.
struct alignas(64) EngramMailbox {
    volatile uint32_t expected = 0, error = 0, ready[EngramRows::kMaxPrioritySlots] = {};
};
struct DenseResidency::Work {
    bool async_primed=false;
    bool single_phase=false;
    std::vector<Buf> async_engram_rows,async_engram_valid;
    std::vector<std::size_t> async_engram_rows_cap,async_engram_valid_cap,async_engram_h_rows_cap,async_engram_h_valid_cap;
    std::vector<float*> async_engram_h_rows,async_engram_h_valid,async_engram_d_rows_mapped,async_engram_d_valid_mapped;
    EngramMailbox* engram_mb_host = nullptr; EngramMailbox* engram_mb_dev = nullptr;
    uint32_t engram_mb_epoch = 0;
    std::array<std::vector<uint8_t>, EngramRows::kMaxPrioritySlots> engram_slot_raw{};
    bool window_engram_mb_active = false, token_engram_mb_active = false;
    Scratch sc;
    ExpertSlices slices;
    std::unique_ptr<PeerExpertTier> peer;
    int borrow_phase = -1;  // -1: never configured, 0: decode, 1: prefill
    int borrow_tokens = 0;
    bool borrow_failed = false;
    Buf prefill_device_logits;  // GPU sampler consumes these after returning the loan
    int auto_prompt_chunk = 0; // fixed until this prompt commits its final logits
    std::vector<int32_t> decode_slot_of; // pre-prompt permanent residency, including original slot numbers
    std::vector<ExpertSlices::TierPool> decode_pools;
    std::vector<uint8_t> decode_used; // CLOCK second-chance bits for original permanent slots
    std::vector<uint8_t> borrowed_observed;
    void* borrowed_layer = nullptr;
    std::size_t borrowed_layer_bytes = 0;
    bool kv_res_window_active = false;
    std::size_t borrowed_layer_slot_bytes = 0;

    /// The Engram row reader, when `--engram-io direct` asked for one. HERE and not in the pass, because it
    /// owns a file handle, an I/O worker and a row cache and none of them pay for themselves inside a call.
    std::unique_ptr<EngramRows> engram;
    std::vector<uint8_t> engram_raw;   ///< the reader's destination, one step's rows, reused
    /// Keep row-reader threads alive across decode steps.
    std::unique_ptr<Pool> engram_pool;
    /// One captured attention half per trunk block, built on the first decode step and replayed after.
    std::vector<cudaGraphExec_t> attn_graph;
    /// Graphs embed scratch addresses. Invalidate them when the captured layout changes.
    int graph_nt = 0;
    int captured_nt() const { return graph_nt > 0 ? graph_nt : 1; }
    /// Warm each verification width before capturing its graph.
    int spec_warm_nt = 0;
    /// Keep pooled sparse-indexer keys for the lifetime of the matching KV cache.
    std::unique_ptr<IndexerCache> idx;
    bool idx_engaged = false;   ///< last pass's `plan.engaged`; a flip rebuilds every graph
    // Opt-in T1 trunk/Engram/head graph. Embedding and all host input preparation remain outside.
    cudaGraphExec_t token_graph = nullptr;
    struct WindowGraph { cudaGraphExec_t exec=nullptr; cudaGraph_t source=nullptr; bool warm=false; };
    WindowGraph window_graph[9];
    Buf window_hidden;
    uint64_t window_generation=0;
    int window_kv_stride=0;
    int window_kv_format=-1;
    int window_stagger_mid=0;
    int window_vhead_active=0;
    std::vector<void*> window_kv,window_pe;
    std::vector<const void*> window_dfly_addresses;
    std::vector<int> window_dfly_shape;
    void invalidate_window_graphs() {
        for(auto& graph:window_graph) {
            if(graph.exec)cudaGraphExecDestroy(graph.exec);
            if(graph.source)cudaGraphDestroy(graph.source);
            graph.exec=nullptr;graph.source=nullptr;graph.warm=false;
        }
    }
    bool token_warm = false;
    uint64_t token_scratch_generation = 0;
    int token_kv_stride = 0;
    int token_kv_format = -1;
    int token_vhead_active = 0;
    std::vector<void*> token_kv, token_pe;
    void invalidate_token_graph() {
        if (token_graph) { cudaGraphExecDestroy(token_graph); token_graph = nullptr; }
        token_warm = false;
    }
    // One entry per (width, engaged). All entries use the persistent scratch and are invalidated
    // together when any captured allocation changes. A real eager pass warms each new width first.
    struct VerifyGraph { cudaGraphExec_t exec = nullptr; bool warm = false, replay_reported = false; };
    std::array<VerifyGraph, (DflyDrafter::kMaxK + 1) * 2> verify_graphs{};
    uint64_t verify_scratch_generation = 0;
    std::vector<const void*> verify_addresses;
    std::vector<int> verify_shape;
    void invalidate_verify_graphs() {
        for (auto& g : verify_graphs) {
            if (g.exec) cudaGraphExecDestroy(g.exec);
            g = {};
        }
    }
    /// Capture only after dense uploads finish and device pointers are stable.
    bool warm = false;
    /// True only after a real multi-token prefill chunk (>= 64 tok) has populated persistent scratch
    /// (never flipped by a 1-token M1 warmup; cleared whenever wk.sc.clear() runs).
    bool prefill_ws_live = false;
    /// Track whether `--kv-resident` is currently serving from VRAM (vs switched to pinned host RAM).
    bool kv_resident_vram_mode = true;
    /// 17I: Opt-in non-destructive MoE expert mask & router profiler (nullptr / inactive = 0-ULP stock).
    ExpertMask expert_mask;
    Buf d_expert_mask;
    bool expert_mask_tried = false;
    ExpertStats expert_stats;
    Buf d_stats_prefill;
    Buf d_stats_decode;
    uint64_t stats_pf_tokens = 0;
    uint64_t stats_dec_tokens = 0;
    bool expert_stats_active = false;
    bool l2_window_applied = false;
    /// Task 15: Blackwell OverlappedMoe partial-residency handle (opt-in STRATA_HY4_FLASH_SM120_OVERLAP=1).
    own::Sm120OverlapMoe sm120_overlap;
    bool sm120_overlap_ready = false;
    bool sm120_overlap_tried = false;
    void* sm120_overlap_host_arena = nullptr;
    Buf sm120_overlap_dev_arena;
    Buf sm120_overlap_bias;
    std::vector<const uint8_t*> sm120_overlap_res;
    std::vector<const uint8_t*> sm120_overlap_host;
    // Reusable pinned host staging for per-chunk position and KV-length metadata so H2D stays async.
    int32_t* pos_pin = nullptr;
    int pos_pin_cap = 0;
    int32_t* meta_pin = nullptr;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // Phase B (46-5): 4-bit exact-greedy bitplane LM head (`>= 22 GiB`, `T = 1..16`, CUDA-Graph safe).
    own::VheadBitplaneHandle* vhead = nullptr;
    bool vhead_tried = false;
    int32_t* d_vhead_tokens = nullptr;
    float* d_vhead_scores = nullptr;
#endif
    ~Work() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (vhead != nullptr) { own::vhead_bitplane_destroy(vhead); vhead = nullptr; }
        if (d_vhead_tokens != nullptr) { cudaFree(d_vhead_tokens); d_vhead_tokens = nullptr; }
        if (d_vhead_scores != nullptr) { cudaFree(d_vhead_scores); d_vhead_scores = nullptr; }
#endif
        sm120_overlap.destroy();
        if (sm120_overlap_host_arena) { cudaFreeHost(sm120_overlap_host_arena); sm120_overlap_host_arena = nullptr; }
        if (peer) { peer->report_stats(); peer->shutdown(); }
        slices.stop_window();
        slices.stop_async();
        invalidate_window_graphs();
        invalidate_token_graph();
        invalidate_verify_graphs();
        for (cudaGraphExec_t g : attn_graph)
            if (g != nullptr) cudaGraphExecDestroy(g);
        if (pos_pin != nullptr) cudaFreeHost(pos_pin);
        if (meta_pin != nullptr) cudaFreeHost(meta_pin);
        if (engram) { engram->close(); engram.reset(); }
        if (engram_mb_host) { cudaFreeHost(engram_mb_host); engram_mb_host = nullptr; engram_mb_dev = nullptr; }
        for (float* p : async_engram_h_rows) if (p) cudaFreeHost(p);
        for (float* p : async_engram_h_valid) if (p) cudaFreeHost(p);
    }
};

DenseResidency::~DenseResidency() {
    delete work;
    delete file;
    for (Slot* s : slots) delete s;
}

namespace {

/// One weight for the duration of a block: the residency's device copy when there is one, otherwise a
/// buffer owned here and freed at the end of the pass, as before.
struct W {
    Buf own;             ///< non-empty only when there is no residency to hold this
    void* p = nullptr;
    int type = 0;
    std::vector<int64_t> shape;   ///< copied, not pointed at: four int64s, and a pointer into the
                                  ///< residency would be one more thing to keep valid
    template <class T>
    T* as() const { return static_cast<T*>(p); }
    int64_t dim(int i) const { return (int) shape.size() > i ? shape[(std::size_t) i] : 0; }
    /// Frees only what this pass owns. A resident weight is not ours to free - the point of it is that the
    /// next step finds it still there.
    void reset() {
        if (own.p != nullptr) {
            own.reset();
            p = nullptr;
        }
    }
};

/// Reuse the resident tensor when available, otherwise upload it from the model.
W take(Gguf& gg, DenseResidency::Slot* r, std::size_t* bytes, const std::string& name) {
    W w;
    if (gg.dense_arena_ready()) gg.dense_take_check(name);
    if (r == nullptr) {
        w.own = gg.upload(name, &w.type, &w.shape);
        w.p = w.own.p;
        return w;
    }
    auto it = r->by_name.find(name);
    if (it == r->by_name.end()) {
        DenseResidency::Slot::Entry e;
        if (gg.dense_arena_ready()) {
            e.p = gg.dense_pointer(name);
            e.owns_pointer = false;
            if (const TensorInfo* t = gg.info(name)) {
                e.type = gg.dense_type(name);
                for (uint64_t d : t->shape) e.shape.push_back((int64_t)d);
                if (e.p != nullptr && bytes != nullptr) *bytes += gg.dense_effective_bytes(name, *t);
            }
        } else {
            std::size_t up_bytes = 0;
            Buf b = gg.upload(name, &e.type, &e.shape, &up_bytes);
            if (b.p != nullptr && bytes != nullptr) *bytes += up_bytes;
            e.p = b.release();
        }
        it = r->by_name.emplace(name, std::move(e)).first;
    }
    w.p = it->second.p;
    w.type = it->second.type;
    w.shape = it->second.shape;
    return w;
}

/// Touch mapped pages sequentially to warm the file cache without allocating a second copy.
std::size_t warm_range(const void* p, std::size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
#ifndef _WIN32
    (void) ::madvise(const_cast<void*>(p), bytes, MADV_WILLNEED);
#endif
    const volatile uint8_t* q = static_cast<const volatile uint8_t*>(p);
    std::size_t page = 4096;
    uint8_t sink = 0;
    for (std::size_t at = 0; at < bytes; at += page) sink ^= q[at];
    sink ^= q[bytes - 1]; // an unaligned tensor can end on one more page
    (void) sink;
    return bytes;
}


}  // namespace

void forward_set_prefill_chunk_cap(int chunk) noexcept {
    g_prefill_chunk_cap.store(chunk > 0 ? chunk : 0, std::memory_order_relaxed);
}

void forward_release_temp_scratch(DenseResidency& dense) {
    prefill_moe_release();
    mat_ctx_release();
    if (!dense.work) return;
    auto& wk = *dense.work;
    wk.invalidate_token_graph();
    wk.invalidate_window_graphs();
    wk.invalidate_verify_graphs();
    for (auto& graph : wk.attn_graph) {
        if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
    }
    wk.sc.clear();
    wk.prefill_ws_live = false;
    wk.slices.prefill_ring_close();
    wk.slices.auto_pring = false;
    wk.auto_prompt_chunk = 0;
}

void forward_prewarm_expert_pool(DenseResidency& dense, const Geometry& g, const ForwardOptions& opt) {
    // D4: Pre-warm hot/initial expert cache slots BEFORE READY so decode never starts with a 0%-full cache!
    static const bool prewarm_on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_PRE_READY_EXPERT_WARM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!prewarm_on || !dense.work || !dense.file) return;
    auto& wk = *dense.work;
    auto& slices = wk.slices;
    auto& gg = dense.file->gg;
    if (slices.complete || slices.pools_full || slices.ssd_active || slices.exclusive || !slices.tier.p ||
        slices.n_expert <= 0 || slices.slot_of.empty()) return;
    if (!slices.ensure_copy()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int nb = (int) g.layers.size() - g.n_mtp_blocks;
    const int E = slices.n_expert;
    const char* role_names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    // Collect candidate (score, block, expert) triples: if --expert-profile heat scores exist, sort hottest first;
    // otherwise round-robin across layers so every MoE layer gets balanced initial resident coverage!
    struct Cand { float score; int il; int e; };
    std::vector<Cand> cands;
    int total_free = 0;
    for (int p = 0; p < slices.n_pools; ++p)
        total_free += std::max(0, slices.pools[p].permanent_alloc() - slices.pools[p].next_free);
    if (total_free <= 0) return;
    bool has_profile_scores = false;
    if (slices.hot_cache) {
        for (int il = 0; il < nb && !has_profile_scores; ++il) {
            if (slices.pool_of[(std::size_t)il] < 0) continue;
            for (int e = 0; e < E; ++e) {
                if (slices.heat.score_f((std::size_t)il * (std::size_t)E + (std::size_t)e) > 0.01f) {
                    has_profile_scores = true;
                    break;
                }
            }
        }
    }
    if (has_profile_scores) {
        cands.reserve((std::size_t)total_free * 2);
        for (int il = 0; il < nb; ++il) {
            if (slices.pool_of[(std::size_t)il] < 0) continue;
            for (int e = 0; e < E; ++e) {
                const std::size_t key = (std::size_t)il * (std::size_t)E + (std::size_t)e;
                if (slices.slot_of[key] >= 0) continue;
                const float sc = slices.heat.score_f(key);
                if (sc > 0.0f) cands.push_back({sc, il, e});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    } else {
        // Balanced round-robin across all MoE layers (first experts of each layer interleaved) up to pool capacity.
        const int target_cap = std::min(total_free, 2048);
        cands.reserve((std::size_t)target_cap);
        for (int e = 0; e < E && (int)cands.size() < target_cap; ++e) {
            for (int il = 0; il < nb && (int)cands.size() < target_cap; ++il) {
                if (slices.pool_of[(std::size_t)il] < 0) continue;
                const std::size_t key = (std::size_t)il * (std::size_t)E + (std::size_t)e;
                if (slices.slot_of[key] >= 0) continue;
                cands.push_back({1.0f, il, e});
            }
        }
    }
    if (cands.empty()) return;
    // Cache tensor pointers per layer to avoid repeated map lookups.
    struct LayerMeta {
        const TensorInfo* ti[3] = {nullptr, nullptr, nullptr};
        std::size_t per[3] = {0, 0, 0};
    };
    std::vector<LayerMeta> lmeta((std::size_t)nb);
    for (int il = 0; il < nb; ++il) {
        if (slices.pool_of[(std::size_t)il] < 0) continue;
        for (int r = 0; r < 3; ++r) {
            lmeta[(std::size_t)il].ti[r] = gg.info(blk(il) + role_names[r]);
            if (lmeta[(std::size_t)il].ti[r])
                lmeta[(std::size_t)il].per[r] = hy4_tensor_payload_bytes(*lmeta[(std::size_t)il].ti[r]) / (std::size_t)E;
        }
    }
    const double max_ms = has_profile_scores ? 800.0 : 250.0;
    int warmed = 0;
    for (const Cand& c : cands) {
        if ((warmed & 31) == 31) {
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_ms) break;
        }
        const int pi = slices.pool_of[(std::size_t)c.il];
        auto& q = slices.pools[pi];
        if (q.next_free >= q.permanent_alloc()) continue;
        const std::size_t key = (std::size_t)c.il * (std::size_t)E + (std::size_t)c.e;
        if (slices.slot_of[key] >= 0) continue;
        const auto& lm_i = lmeta[(std::size_t)c.il];
        if (!lm_i.ti[0] || !lm_i.ti[1] || !lm_i.ti[2]) continue;
        const int sl = q.next_free;
        bool ok = true;
        for (int r = 0; r < 3; ++r) {
            const void* src = gg.at(gg.data_start() + lm_i.ti[r]->offset + (uint64_t)c.e * lm_i.per[r], lm_i.per[r]);
            if (!src) { ok = false; break; }
            void* dst = static_cast<char*>(slices.tier.p) + q.plane[r] + (std::size_t)sl * q.stride_r[r];
            if (gg.copy_expert_async(dst, src, lm_i.per[r], slices.copy) != cudaSuccess) { ok = false; break; }
        }
        if (!ok) break;
        q.next_free = sl + 1;
        slices.slot_of[key] = sl;
        slices.key_of[(std::size_t)(q.g0 + sl)] = (int32_t)key;
        slices.used[(std::size_t)(q.g0 + sl)] = 1;
        ++warmed;
    }
    if (warmed > 0) {
        slices.async_map_dirty = true;
        (void) cudaStreamSynchronize(slices.copy);
        // D5: Once warmup & pool prewarm succeed, prime async_primed so Token 1 hits fast-path immediately!
        if (wk.warm && slices.slot_bytes > 0) wk.async_primed = true;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "HY4_FLASH_EXPERT_PREWARM filled=%d/%d profile=%d ms=%.1f\n",
                     slices.filled(), slices.n_slots, has_profile_scores ? 1 : 0, ms);
    }
    (void) opt;
}

/// Limit prefill width independently of the single-launch matvec limit.
int prefill_compute_chunk() {
    if(g_auto_chunk>0)return g_auto_chunk;
    static const int n = [] {
        int chunk = 512;
        if (const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_CHUNK")) {
            const int want = std::atoi(v);
            if (want >= 1) chunk = want;
        } else {
            const auto at_ch = detect_arch_tuning(own::engine_device());
            std::size_t free_b = 0, total_b = 0;
            if (strata::hy4_flash::own::mem_info(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                if (at_ch.unified_memory && free_b >= (std::size_t(40) << 30)) {
                    chunk = 4096;  // GB10 125 GB UMA: 2.05x PP verified (244 -> 500 tok/s, 128/128 exact)
                } else if (total_b >= (std::size_t(80) << 30)) {
                    chunk = 4096;  // 80-96 GB discrete (PRO 6000 / H100 / A100): 2.23x PP verified (1185 -> 2641 tok/s, 64/64 exact)
                } else if (total_b >= (std::size_t(45500) << 20)) {
                    chunk = 2048;  // P12: 48 GB discrete (A6000 / 48G 4090 reporting 46-47.5 GiB)
                } else if (total_b >= (std::size_t(20) << 30)) {
                    chunk = 1024;  // 24-32 GB discrete (5090 / 4090 / 3090 / V100 / P40)
                } else if (total_b >= (std::size_t(11700) << 20)) {
                    chunk = 512;   // 12-16 GB discrete (5070 / 3060 / 4070 / 5080 / 4080): -1.45s @ 8K verified, 0 OOM
                } else {
                    chunk = 256;   // <=11 GB discrete (2080 Ti / 1080 Ti / 8 GB)
                }
            }
        }
        return chunk;
    }();
    const int cap_ov = g_prefill_chunk_cap.load(std::memory_order_relaxed);
    return (cap_ov > 0 && cap_ov < n) ? cap_ov : n;
}

int prefill_chunk_max() {
    if(auto_chunk_on())return auto_chunk_cap();
    const int chunk=prefill_compute_chunk();
    if(!layer_major_on() && !g_partial_expert_tier.load(std::memory_order_relaxed))return chunk;
    const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_SUPERCHUNK");
    int cap = 16384;
    if (v) {
        cap = std::atoi(v);
    } else if (g_ssd_store_active.load(std::memory_order_relaxed)) {
        // F5 / Plan 3 S4: pass the EXACT expected units (gpu_prompt_tps, missing_gb, drive_gbps)
        // instead of raw bytes so SSD superchunk scales up to 32,768 instead of clamping to 2,048!
        const uint64_t avail = ssd_available_ram_bytes();
        const std::size_t lb = g_ssd_max_layer_bytes.load(std::memory_order_relaxed);
        const int n_ly = std::max(1, g_ssd_num_layers.load(std::memory_order_relaxed));
        const std::size_t miss_b = g_ssd_missing_bytes.load(std::memory_order_relaxed);
        const double missing_gb = miss_b > 0
            ? (static_cast<double>(miss_b) / 1e9)
            : (static_cast<double>(lb > 0 ? lb : (std::size_t(1100) << 20)) * static_cast<double>(n_ly) / 1e9);
        std::size_t fb_ssd = 0, tb_ssd = 0;
        double gpu_tps = 1000.0;
        if (strata::hy4_flash::own::mem_info(&fb_ssd, &tb_ssd) == cudaSuccess && tb_ssd > 0) {
            if (tb_ssd >= (std::size_t(30) << 30)) gpu_tps = 2200.0;
            else if (tb_ssd >= (std::size_t(20) << 30)) gpu_tps = 1400.0;
            else if (tb_ssd >= (std::size_t(15) << 30)) gpu_tps = 1000.0;
            else gpu_tps = 700.0;
        }
        const double drive_gbps = [] {
            if (const char* dv = std::getenv("STRATA_HY4_FLASH_SSD_GBPS")) {
                const double g = std::atof(dv);
                if (g > 0.1) return g;
            }
            return 4.5;  // conservative NVMe sequential Direct-IO throughput (GB/s)
        }();
        // Cap superchunk residual host state (48 KiB/tok FP32) safely within available RAM.
        int max_cap = 32768;
        if (avail != ~uint64_t{0}) {
            if (avail < (4ull << 30)) max_cap = 8192;
            else if (avail < (8ull << 30)) max_cap = 16384;
        }
        cap = SsdPrefillReadAhead::recommended_superchunk(gpu_tps, missing_gb, drive_gbps, max_cap);
        static std::atomic<int> last_logged_ssd_cap{0};
        if (last_logged_ssd_cap.exchange(cap, std::memory_order_relaxed) != cap) {
            std::fprintf(stderr, "HY4_FLASH_SSD_SUPERCHUNK tokens=%d gpu_tps=%.0f missing_gb=%.1f drive_gbps=%.1f max_cap=%d\n",
                         cap, gpu_tps, missing_gb, drive_gbps, max_cap);
        }
    } else {
        std::size_t free_b = 0, total_b = 0;
        if (strata::hy4_flash::own::mem_info(&free_b, &total_b) == cudaSuccess) {
            // P12 silicon-verified: 32K superchunk requires >= 26 GiB (RTX 5090 32G / 48G). On 24 GB
            // cards (RTX 4090 24,564 MiB), 16K == super_moe_cap runs 1-pass in VRAM (2,310 tok/s) whereas
            // 32K doubles state_bytes to 1.6 GiB & forces 2 passes / streamed_layers=36 (763-1,444 tok/s).
            if (total_b >= (std::size_t(26) << 30)) cap = 32768;
            else if (total_b > 0 && total_b <= (std::size_t(13) << 30)) {
                // Super-chunk residual is 48 KiB/token (768 MiB for 16K, in host RAM when VRAM is tight).
                // Raising 12 GB superchunk from 4K -> 16K cuts PCIe expert H2D by 4x at 16K-128K with 0 extra VRAM.
                HostMemory hm{};
                const bool plenty_ram = host_available_memory(hm) && hm.available >= (std::size_t(8) << 30);
                cap = plenty_ram ? 16384 : 4096;
            }
        }
    }
    return std::max(chunk,cap);
}


PeerExpertTier::BorrowedHostSource make_peer_host_source(Gguf* gg_ptr) {
    PeerExpertTier::BorrowedHostSource src{};
    src.map_at = [gg_ptr](uint64_t off, std::size_t bytes) -> const void* {
        return gg_ptr->at(off, bytes);
    };
    src.is_pinned = [gg_ptr](const void* ptr, std::size_t bytes) -> bool {
        return gg_ptr->is_pinned_ptr(ptr, bytes);
    };
    src.copy_pinned_async = [gg_ptr](void* dst, const void* ptr, std::size_t bytes, void* st) -> int {
        return gg_ptr->copy_expert_async(dst, ptr, bytes, static_cast<cudaStream_t>(st)) == cudaSuccess ? 0 : -1;
    };
    src.pread_at = [gg_ptr](uint64_t off, void* dst, std::size_t bytes) -> bool {
        return gg_ptr->pread_at(off, dst, bytes);
    };
    return src;
}

bool prefill_phase_transition(DenseResidency* res,const Geometry& g,const ForwardOptions& opt,
                              bool phase,int nt,cudaStream_t stream,std::string& err){
    if(!res||!res->work||!res->file){err="prefill borrow: no initialized residency";return false;}
    auto& wk=*res->work;auto& sc_pool=wk.sc;auto& gg=res->file->gg;
    const int n_blocks=(int)g.layers.size()-g.n_mtp_blocks;
    const int base_pos=opt.cache?opt.cache->len:0;
    if(wk.slices.pools_full && wk.borrow_phase<0)return true;

        if(!res || !opt.cache || !opt.expert_vram_bytes || opt.poison_scratch) {
            err="prefill borrow requires residency, KV cache, positive expert budget and no poison";return false;
        }
        if(wk.borrow_failed){err="prefill borrow: previous transition failed; restart session";return false;}

        if(wk.borrow_phase!=phase || (phase && nt>wk.borrow_tokens)) {
            const auto began=std::chrono::steady_clock::now();
            if(!wk.slices.drain_window()){err="prefill borrow: verify window drain failed";return false;}
            wk.slices.stop_window();
            if(!wk.slices.drain_async()){err="prefill borrow: async drain failed";return false;}
            wk.slices.t1_pause();
            wk.slices.stop_async();wk.slices.prefill_ring_close();
            if(strata::hy4_flash::own::device_sync()!=cudaSuccess){err="prefill borrow: GPU consumers failed";return false;}
            const auto graph_start=std::chrono::steady_clock::now();
            wk.invalidate_token_graph();for(auto& graph:wk.attn_graph)if(graph){cudaGraphExecDestroy(graph);graph=nullptr;}
            wk.invalidate_window_graphs();
            wk.invalidate_verify_graphs();
            const auto graph_end=std::chrono::steady_clock::now();
            wk.spec_warm_nt=0;
            wk.async_primed=false;
            // The KV/indexer contents and conversation history are deliberately not scratch.
            sc_pool.clear();res->kv_pos_filled=false;
            prefill_moe_release();mat_ctx_release();
            for(auto& b:wk.async_engram_rows)b.reset();for(auto& b:wk.async_engram_valid)b.reset();
            std::fill(wk.async_engram_rows_cap.begin(),wk.async_engram_rows_cap.end(),0);
            std::fill(wk.async_engram_valid_cap.begin(),wk.async_engram_valid_cap.end(),0);
            const auto old_slot_of=wk.slices.slot_of;
            const auto old_pool_of=wk.slices.pool_of;
            std::vector<ExpertSlices::TierPool> old_pools(wk.slices.pools,wk.slices.pools+wk.slices.n_pools);
            std::vector<int32_t> live;
            for(std::size_t key=0;key<wk.slices.slot_of.size();++key)
                if(wk.slices.slot_of[key]>=0)live.push_back((int32_t)key);
            if(phase && wk.borrow_phase!=1){
                wk.decode_slot_of=old_slot_of;wk.decode_pools=old_pools;
                wk.decode_used=wk.slices.used;
                wk.borrowed_observed.assign(old_slot_of.size(),0);
            }
            auto heat=wk.slices.heat;
            const bool had_heat=!wk.slices.slot_of.empty();
            std::vector<ExpertSlices::BlockSizes> sizes;int experts=0;std::size_t smallest=SIZE_MAX;
            for(int il=0;il<n_blocks;++il)if(g.layers[il].expert_ordinal>=0 && !(wk.peer && wk.peer->has_block(il))){
                const auto* a=gg.info(blk(il)+"ffn_gate_exps.weight");
                const auto* b=gg.info(blk(il)+"ffn_up_exps.weight");
                const auto* c=gg.info(blk(il)+"ffn_down_exps.weight");
                if(!a||!b||!c){err="prefill borrow: expert metadata missing";return false;}
                experts=(int)a->shape[2];ExpertSlices::BlockSizes bs{il,{}};
                bs.per[0]=hy4_tensor_payload_bytes(*a)/experts;bs.per[1]=hy4_tensor_payload_bytes(*b)/experts;
                bs.per[2]=hy4_tensor_payload_bytes(*c)/experts;sizes.push_back(bs);
                smallest=std::min(smallest,bs.per[0]+bs.per[1]+bs.per[2]);
            }
            std::array<std::size_t,Scratch::kCount> plan{};std::size_t need=0,scratch_need=0,layer_need=0;
            if(phase){
                // MTP prefill needs a hidden row per prompt token, including on a later layer.
                const int head_rows=opt.hidden_all_rows?std::max(nt,kGemmT):kGemmT;
                plan=prefill_workspace_plan(gg,g,nt,opt.cache->max_tokens,base_pos,head_rows,
                    (int)(opt.expert_vram_bytes/smallest),true,kGemmT,opt.cache);
                plan[Scratch::kPos]=std::max(plan[Scratch::kPos],(std::size_t)opt.cache->max_tokens*4);
                for(auto n:plan)scratch_need+=(n+255)&~std::size_t(255);
                for(const auto& b:sizes)layer_need=std::max(layer_need,(b.per[0]+b.per[1]+b.per[2])*experts);
                layer_need=(layer_need+255)&~std::size_t(255);
                need=scratch_need+layer_need;
            }
            std::size_t layer_slot = layer_need;
            std::size_t full_bytes=0;for(const auto& b:sizes)for(auto per:b.per)full_bytes+=per*experts;
            std::size_t reserve=wk.slices.tier_capacity?wk.slices.tier_capacity:std::min(full_bytes,opt.expert_vram_bytes);
            if (!wk.slices.tier_capacity && reserve > 0) {
                std::size_t free_b = 0, total_b = 0;
                if (strata::hy4_flash::own::mem_info(&free_b, &total_b) == cudaSuccess) {
                    const std::size_t head_reserve = (wk.peer && (wk.peer->has_lm_head_tp() || wk.peer->has_attn_tp()))
                        ? (std::size_t(1024) << 20)
                        : (total_b >= (std::size_t(20) << 30) ? (std::size_t(2176) << 20) : (std::size_t(1536) << 20));
                    const std::size_t safe = free_b > head_reserve ? (free_b - head_reserve) : 0;
                    if (reserve > safe) {
                        std::fprintf(stderr, "hy4_flash: clamping expert tier reserve %.2f GiB -> %.2f GiB (free %.2f GiB)\n",
                                     double(reserve) / double(1ull << 30),
                                     double(safe) / double(1ull << 30),
                                     double(free_b) / double(1ull << 30));
                        reserve = safe;
                    }
                }
            }
            const char* pct_env=std::getenv("STRATA_HY4_FLASH_PREFILL_LEND_PCT");
            const int pct=pct_env?std::atoi(pct_env):90;
            // Mixed-quant GSQ-RCO guard: open_tier enforces q.n >= 2*top_k overflow slots per distinct
            // size-class pool. Compute exact minimum prefix BEFORE modifying wk.slices or borrow_failed.
            std::size_t min_prefix = 0;
            if (phase) {
                const auto round_up_p = [](std::size_t n, std::size_t m) { return m == 0 ? n : (n + m - 1) / m * m; };
                const auto align_for_p = [](std::size_t b) -> std::size_t {
                    if (b % 144 == 0) return 144;
                    if (b % 210 == 0) return 210;
                    if (b % 98 == 0) return 98;
                    if (b % 66 == 0) return 66;
                    if (b % 110 == 0) return 110;
                    return 256;
                };
                struct MinPool { std::size_t s[3]; };
                std::vector<MinPool> mpools;
                for (const auto& b : sizes) {
                    const std::size_t al[3] = {
                        round_up_p(b.per[0], align_for_p(b.per[0])),
                        round_up_p(b.per[1], align_for_p(b.per[1])),
                        round_up_p(b.per[2], align_for_p(b.per[2]))
                    };
                    bool seen = false;
                    for (const auto& mp : mpools)
                        if (mp.s[0] == al[0] && mp.s[1] == al[1] && mp.s[2] == al[2]) { seen = true; break; }
                    if (!seen && (int) mpools.size() < ExpertSlices::kMaxPools) mpools.push_back({{al[0], al[1], al[2]}});
                }
                for (const auto& mp : mpools) {
                    for (int r = 0; r < 3; ++r)
                        min_prefix += ((std::size_t(2 * g.top_k) * mp.s[r]) + 255u) & ~std::size_t(255u);
                }
            }
            const std::size_t min_keep = std::max(128 * smallest, min_prefix + (min_prefix > 0 ? (std::size_t(8) << 20) : 0u));
            // Lend 2 layer slots when budget permits so layer-major prefill overlaps next-layer H2D with compute!
            if (phase && layer_slot > 0) {
                static const bool lm_async_on = [] {
                    const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_LM_ASYNC");
                    return !v || std::atoi(v) != 0;
                }();
                const std::size_t need2 = scratch_need + 2 * layer_slot;
                if (lm_async_on && need2 < reserve && need2 <= reserve / 100 * pct && reserve - need2 >= min_keep) {
                    layer_need = 2 * layer_slot;
                    need = need2;
                }
            }
            if(pct<1||pct>100){
                err="prefill borrow: invalid lend percent";return false;
            }
            if(phase && (need>=reserve || need>reserve/100*pct || reserve-need<min_keep)){
                // Graceful non-fatal fallback: when tight expert VRAM (e.g. 12-16 GB mixed-quant GSQ-RCO)
                // cannot safely lend scratch + layer slot while preserving open_tier's per-pool minimum
                // overflow prefix, skip the loan and let normal owned-slot layer-major prefill run!
                if (wk.borrow_phase != 1) {
                    std::fprintf(stderr,
                        "HY4_FLASH_PREFILL_LOAN skipped=capacity tokens=%d need=%zu reserve=%zu min_keep=%zu pct=%d\n",
                        nt, need, reserve, min_keep, pct);
                    wk.borrowed_layer = nullptr;
                    wk.borrowed_layer_bytes = 0;
                    wk.borrowed_layer_slot_bytes = 0;
                    wk.borrow_phase = 0;
                    wk.borrow_tokens = 0;
                    wk.borrow_failed = false;
                    return true;
                }
                err="prefill borrow: scratch "+std::to_string(need)+" exceeds loan capacity; lower prefill chunk";return false;
            }
            Buf arena=std::move(wk.slices.tier);
            wk.borrow_failed=true; // a failed refill must never submit logits on the next call
            wk.slices.~ExpertSlices();new (&wk.slices) ExpertSlices();
            const std::size_t restore_budget = (!phase && !wk.decode_pools.empty()) ? reserve : std::min(opt.expert_vram_bytes, reserve);
            wk.slices.open_tier(phase ? (reserve - need) : restore_budget,
                                n_blocks, experts, g.top_k, sizes, reserve, std::move(arena), 0,
                                (!phase && !wk.decode_pools.empty()) ? &wk.decode_pools : nullptr);
            if(!phase && !wk.decode_pools.empty()){
                if(wk.slices.n_pools!=(int)wk.decode_pools.size()){err="prefill borrow: decode pool count changed";return false;}
                for(int pi=0;pi<wk.slices.n_pools;++pi)if(wk.slices.pools[pi].n!=wk.decode_pools[pi].n){
                    err="prefill borrow: original decode capacity was not restored";return false;
                }
            }
            if(!wk.slices.tier.p){err="prefill borrow: tier allocation failed";return false;}
            if(had_heat)wk.slices.heat=std::move(heat);
            // Kept slot numbers do not change. Move the retained prefixes between planar layouts,
            // using a bounded temporary because cudaMemcpy does not permit overlapping ranges.
            auto& es=wk.slices;std::size_t restored=0,moved=0;int count=0,kept=0;
            if (!phase && wk.peer && wk.peer->has_borrowed_dirty()) {
                if (!wk.peer->restore_borrowed_layers_async(make_peer_host_source(&gg))) {
                    err = "prefill borrow: peer borrowed layer async restore failed";
                    return false;
                }
            }
            const auto relayout_start=std::chrono::steady_clock::now();
            if(!old_pools.empty() && !es.pools_full){
                struct Move {std::size_t from,to,bytes;};std::vector<Move> moves;
                for(int pi=0;pi<es.n_pools;++pi){
                    if(pi>=(int)old_pools.size()){err="prefill borrow: pool topology changed";return false;}
                    const auto& old=old_pools[pi];const auto& now=es.pools[pi];
                    const int rows=std::min(old.n-old.overflow,now.n-now.overflow);
                    for(int r=0;r<3;++r){
                        if(now.packed_gu && r==1) continue; // plane[0..1] moved together at stride_r[0]
                        if(old.stride_r[r]!=now.stride_r[r]){err="prefill borrow: stride changed";return false;}
                        if(rows>0 && old.plane[r]!=now.plane[r])moves.push_back({old.plane[r],now.plane[r],(std::size_t)rows*now.stride_r[r]});
                    }
                }
                const bool grows=!moves.empty() && moves.front().to>moves.front().from;
                if(grows)std::reverse(moves.begin(),moves.end());
                constexpr std::size_t tile=4ull<<20;Buf temp(moves.empty()?0:tile);
                if(!moves.empty() && !temp.p){err="prefill borrow: relayout temporary failed";return false;}
                for(const auto& mv:moves){
                    if((mv.to>mv.from)!=grows){err="prefill borrow: non-monotonic planar move";return false;}
                    for(std::size_t done=0;done<mv.bytes;){
                        const std::size_t bytes=std::min(tile,mv.bytes-done);
                        const std::size_t off=grows?mv.bytes-done-bytes:done;
                        char* base=static_cast<char*>(es.tier.p);
                        if(cudaMemcpyAsync(temp.p,base+mv.from+off,bytes,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess ||
                           cudaMemcpyAsync(base+mv.to+off,temp.p,bytes,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess){
                            err="prefill borrow: relayout copy failed";return false;}
                        done+=bytes;moved+=bytes;
                    }
                }
                if(cudaStreamSynchronize(stream)!=cudaSuccess){err="prefill borrow: relayout completion failed";return false;}
                for(std::size_t key=0;key<old_slot_of.size();++key){
                    const int il=(int)key/experts,slot=old_slot_of[key];if(slot<0 || old_pool_of[il]<0)continue;
                    auto& q=es.pools[es.pool_of[il]];const auto& old=old_pools[old_pool_of[il]];
                    if(slot>=std::min(old.usable_slots(),q.usable_slots()))continue;
                    es.slot_of[key]=slot;es.key_of[q.g0+slot]=(int32_t)key;es.used[q.g0+slot]=1;
                    if(slot<q.permanent_alloc())q.next_free=std::max(q.next_free,slot+1);
                    ++kept;
                }
            }
            const char* names[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
            const auto refill_start=std::chrono::steady_clock::now();
            if(!es.pools_full){
                if(!es.ensure_copy()){err="prefill borrow: copy stream failed";return false;}

                // Restore the original permanent keys to their original slots. New prompt admissions
                // may use previously empty slots, but cannot displace the saved decode working set.
                const auto& desired=phase?old_slot_of:wk.decode_slot_of;
                for(std::size_t key=0;key<desired.size();++key){
                    const int il=(int)key/experts,e=(int)key%experts;
                    if(desired[key]<0||il<0||il>=n_blocks||es.pool_of[il]<0)continue;
                    auto& q=es.pools[es.pool_of[il]];const int slot=desired[key];
                    const auto& original=phase?old_pools[old_pool_of[il]]:wk.decode_pools[es.pool_of[il]];
                    if(slot>=original.usable_slots()||slot>=q.usable_slots())continue;
                    if(es.slot_of[key]==slot)continue;
                    const int displaced=es.key_of[q.g0+slot];
                    if(displaced>=0)es.slot_of[displaced]=-1;
                    const int prior=es.slot_of[key];
                    if(prior>=0){es.key_of[q.g0+prior]=-1;es.used[q.g0+prior]=0;}
                    for(int r=0;r<3;++r){
                        const auto* ti=gg.info(blk(il)+names[r]);const std::size_t per=hy4_tensor_payload_bytes(*ti)/experts;
                        const void* src=gg.at(gg.data_start()+ti->offset+(uint64_t)e*per,per);
                        void* dst=static_cast<char*>(es.tier.p)+q.plane[r]+(std::size_t)slot*q.stride_r[r];
                        if(!src||gg.copy_expert_async(dst,src,per,es.copy)!=cudaSuccess){
                            err="prefill borrow: original expert restore failed";return false;}
                        restored+=per;
                    }
                    es.slot_of[key]=slot;es.key_of[q.g0+slot]=(int32_t)key;es.used[q.g0+slot]=1;
                    if(slot<q.permanent_alloc())q.next_free=std::max(q.next_free,slot+1);
                    ++count;
                }
                if(!phase){
                    // Do not return a mostly empty cold decode cache merely because prefill borrowed
                    // its capacity. Admit prompt-observed experts into FREE slots after restoring all
                    // original keys. This uses the same no-eviction policy as prefill_ring_admit.
                    int free_at[ExpertSlices::kMaxPools]={};
                    for(std::size_t key=0;key<wk.borrowed_observed.size();++key){
                        if(!wk.borrowed_observed[key]||es.slot_of[key]>=0)continue;
                        const int il=(int)key/experts,e=(int)key%experts,pi=es.pool_of[il];if(pi<0)continue;
                        auto& q=es.pools[pi];int& slot=free_at[pi];
                        while(slot<q.permanent_alloc() && es.key_of[q.g0+slot]>=0)++slot;
                        if(slot>=q.permanent_alloc())continue;
                        for(int r=0;r<3;++r){const auto* ti=gg.info(blk(il)+names[r]);const auto per=hy4_tensor_payload_bytes(*ti)/experts;
                            const void* src=gg.at(gg.data_start()+ti->offset+(uint64_t)e*per,per);
                            void* dst=static_cast<char*>(es.tier.p)+q.plane[r]+(std::size_t)slot*q.stride_r[r];
                            if(!src||gg.copy_expert_async(dst,src,per,es.copy)!=cudaSuccess){err="prefill borrow: return admission failed";return false;}
                            restored+=per;
                        }
                        es.slot_of[key]=slot;es.key_of[q.g0+slot]=(int32_t)key;es.used[q.g0+slot]=1;
                        q.next_free=std::max(q.next_free,slot+1);++count;++es.prefill_admitted;++slot;
                    }
                }
                if(cudaStreamSynchronize(es.copy)!=cudaSuccess){err="prefill borrow: restore DMA failed";return false;}
            }
            if (!phase && wk.peer && wk.peer->has_borrowed_dirty()) {
                if (!wk.peer->wait_restore_borrowed_layers()) {
                    err = "prefill borrow: peer borrowed layer restore failed";
                    return false;
                }
            }
            if (!phase) wk.slices.t1_resume();
            const auto refill_end=std::chrono::steady_clock::now();

            if(!phase && !wk.decode_pools.empty()){
                // Restoring weights alone is insufficient: resetting these cursors changes the next
                // victims and therefore which experts run on CPU vs GPU. Restore the original policy
                // state while retaining new admissions into slots that were previously empty.
                for(int pi=0;pi<es.n_pools;++pi){
                    auto& q=es.pools[pi];const auto& original=wk.decode_pools[pi];
                    q.hand=original.hand;q.hot_hand=original.hot_hand;q.overflow_at=original.overflow_at;
                }
                for(std::size_t key=0;key<wk.decode_slot_of.size();++key){
                    const int slot=wk.decode_slot_of[key],il=(int)key/experts;
                    if(slot<0 || es.pool_of[il]<0)continue;
                    const auto& q=es.pools[es.pool_of[il]];const auto& original=wk.decode_pools[es.pool_of[il]];
                    if(slot>=original.n-original.overflow)continue;
                    if(es.slot_of[key]!=slot || es.key_of[q.g0+slot]!=(int)key){err="prefill borrow: original permanent slot was not restored";return false;}
                    es.used[q.g0+slot]=wk.decode_used[original.g0+slot];
                }
            }

            const char* verify=std::getenv("STRATA_HY4_FLASH_PREFILL_VERIFY_RESTORE");
            if(verify && std::atoi(verify)!=0){
                std::size_t checked=0;int keys=0;std::vector<unsigned char> image;
                for(std::size_t key=0;key<es.slot_of.size();++key){
                    const int slot=es.slot_of[key],il=(int)key/experts,e=(int)key%experts;
                    if(slot<0||es.pool_of[il]<0)continue;const auto& q=es.pools[es.pool_of[il]];
                    if(slot>=q.n-q.overflow)continue;
                    if(es.key_of[q.g0+slot]!=(int)key){err="prefill borrow: inverse map mismatch";return false;}
                    for(int r=0;r<3;++r){
                        const auto* ti=gg.info(blk(il)+names[r]);const auto per=hy4_tensor_payload_bytes(*ti)/experts;
                        const void* expected=gg.at(gg.data_start()+ti->offset+(uint64_t)e*per,per);
                        const void* actual=static_cast<const char*>(es.tier.p)+q.plane[r]+(std::size_t)slot*q.stride_r[r];
                        image.resize(per);
                        if(!expected||cudaMemcpy(image.data(),actual,per,cudaMemcpyDeviceToHost)!=cudaSuccess||std::memcmp(image.data(),expected,per)){
                            err="prefill borrow: expert weight mismatch block="+std::to_string(il)+" expert="+std::to_string(e)+" role="+std::to_string(r);return false;
                        }
                        checked+=per;
                    }++keys;
                }
                std::fprintf(stderr,"HY4_FLASH_PREFILL_RESTORE_VERIFIED phase=%s keys=%d bytes=%zu\n",phase?"prefill":"decode",keys,checked);
            }
            if(!phase){wk.decode_slot_of.clear();wk.decode_pools.clear();wk.decode_used.clear();wk.borrowed_observed.clear();}
            if(phase){
                const std::size_t prefix=es.tier_bytes();
                if(prefix+need>es.tier_capacity){err="prefill borrow: prefix overlaps scratch";return false;}
                sc_pool.lend(static_cast<char*>(es.tier.p)+prefix,scratch_need,plan);
                wk.borrowed_layer=static_cast<char*>(es.tier.p)+prefix+scratch_need;
                wk.borrowed_layer_bytes=layer_need;
                wk.borrowed_layer_slot_bytes=layer_slot;
            } else {
                wk.borrowed_layer=nullptr;wk.borrowed_layer_bytes=0;wk.borrowed_layer_slot_bytes=0;
            }
            wk.borrow_phase=phase;wk.borrow_tokens=phase?nt:0;wk.borrow_failed=false;
            if (opt.on_expert_tier) opt.on_expert_tier(es.n_slots, es.tier_bytes());
            std::fprintf(stderr,"HY4_FLASH_PREFILL_LOAN phase=%s tokens=%d arena=%zu expert_bytes=%zu scratch=%zu kept=%d moved_bytes=%zu restored=%d restore_bytes=%zu graph_destroy_ms=%.3f relayout_ms=%.3f refill_ms=%.3f transition_ms=%.3f\n",
                phase?"prefill":"decode",nt,es.tier_capacity,es.tier_bytes(),need,kept,moved,count,restored,
                std::chrono::duration<double,std::milli>(graph_end-graph_start).count(),
                std::chrono::duration<double,std::milli>(refill_start-relayout_start).count(),
                std::chrono::duration<double,std::milli>(refill_end-refill_start).count(),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count());
        }

    return true;
}

static std::size_t clamp_expert_budget(std::size_t budget, bool peer_dense_tp = false) {
    if (budget == 0) return 0;
    std::size_t free_b = 0, total_b = 0;
    if (strata::hy4_flash::own::mem_info(&free_b, &total_b) != cudaSuccess) return budget;
    const std::size_t head_reserve = peer_dense_tp
        ? (std::size_t(1024) << 20)
        : (total_b >= (std::size_t(20) << 30) ? (std::size_t(2176) << 20) : (std::size_t(1536) << 20));
    const std::size_t safe = free_b > head_reserve ? (free_b - head_reserve) : 0;
    if (budget > safe) {
        std::fprintf(stderr, "hy4_flash: clamping expert tier reserve %.2f GiB -> %.2f GiB (free %.2f GiB)\n",
                     double(budget) / double(1ull << 30),
                     double(safe) / double(1ull << 30),
                     double(free_b) / double(1ull << 30));
        return safe;
    }
    return budget;
}

static bool init_peer_tier(std::unique_ptr<PeerExpertTier>& peer, const std::string& path, Gguf& gg,
                           const Geometry& g, std::string& err) {
    (void) path;
    if (peer) return true;
    const char* pt_env = std::getenv("STRATA_HY4_FLASH_PEER_TIER");
    if (pt_env && std::atoi(pt_env) == 0) return true;
    const int pdev = own::peer_device();
    if (pdev < 0) return true;
    int primary = 0;
    cudaGetDevice(&primary);
    if (pdev == primary) return true;
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;
    std::vector<PeerLayerSpec> cands;
    int experts = g.n_experts;
    for (int il = 0; il < n_blocks; ++il) {
        if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
        const TensorInfo* tg = gg.info(blk(il) + "ffn_gate_exps.weight");
        const TensorInfo* tu = gg.info(blk(il) + "ffn_up_exps.weight");
        const TensorInfo* td = gg.info(blk(il) + "ffn_down_exps.weight");
        if (!tg || !tu || !td) continue;
        const uint64_t ne = tg->shape.size() > 2 ? tg->shape[2] : 1;
        if (ne == 0) continue;
        experts = (int) ne;
        PeerLayerSpec sp{};
        sp.block = il;
        sp.gate_type = (int) tg->type; sp.up_type = (int) tu->type; sp.down_type = (int) td->type;
        sp.gate_off = gg.data_start() + tg->offset;
        sp.up_off = gg.data_start() + tu->offset;
        sp.down_off = gg.data_start() + td->offset;
        sp.gate_per = (std::size_t) (hy4_tensor_payload_bytes(*tg) / ne);
        sp.up_per = (std::size_t) (hy4_tensor_payload_bytes(*tu) / ne);
        sp.down_per = (std::size_t) (hy4_tensor_payload_bytes(*td) / ne);
        cands.push_back(sp);
    }
    PeerLmHeadSpec lm_spec{};
    bool has_lm = false;
    if (const TensorInfo* ow = gg.info("output.weight"); ow != nullptr && ow->shape.size() >= 2) {
        lm_spec.n_embd = (int) ow->shape[0];
        lm_spec.vocab = (int) ow->shape[1];
        lm_spec.type = (int) ow->type;
        lm_spec.off = gg.data_start() + ow->offset;
        lm_spec.bytes = (std::size_t) hy4_tensor_payload_bytes(*ow);
        has_lm = true;
    }
    std::vector<PeerDenseBlockSpec> attn_specs;
    attn_specs.reserve((std::size_t) n_blocks);
    for (int il = 0; il < n_blocks; ++il) {
        const TensorInfo* ag = gg.info(blk(il) + "attn_gate.weight");
        const TensorInfo* wo = gg.info(blk(il) + "attn_output.weight");
        if (!ag || !wo || ag->shape.size() < 2 || wo->shape.size() < 2) break;
        PeerDenseBlockSpec ds{};
        ds.block = il;
        ds.attn_width = (int) ag->shape[1];
        ds.gate_type = (int) ag->type;
        ds.gate_off = gg.data_start() + ag->offset;
        ds.gate_bytes = (std::size_t) hy4_tensor_payload_bytes(*ag);
        ds.wo_type = (int) wo->type;
        ds.wo_off = gg.data_start() + wo->offset;
        ds.wo_bytes = (std::size_t) hy4_tensor_payload_bytes(*wo);
        attn_specs.push_back(ds);
    }
    std::vector<PeerShexpSpec> shexp_specs;
    for (int il = 0; il < n_blocks; ++il) {
        if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
        const TensorInfo* gs = gg.info(blk(il) + "ffn_gate_shexp.weight");
        const TensorInfo* us = gg.info(blk(il) + "ffn_up_shexp.weight");
        const TensorInfo* ds = gg.info(blk(il) + "ffn_down_shexp.weight");
        if (!gs || !us || !ds) continue;
        PeerShexpSpec sp{};
        sp.block = il;
        sp.gate_type = (int) gs->type; sp.up_type = (int) us->type; sp.down_type = (int) ds->type;
        sp.gate_off = gg.data_start() + gs->offset;
        sp.up_off = gg.data_start() + us->offset;
        sp.down_off = gg.data_start() + ds->offset;
        sp.gate_bytes = (std::size_t) hy4_tensor_payload_bytes(*gs);
        sp.up_bytes = (std::size_t) hy4_tensor_payload_bytes(*us);
        sp.down_bytes = (std::size_t) hy4_tensor_payload_bytes(*ds);
        shexp_specs.push_back(sp);
    }
    PeerReadFn reader = [&gg](uint64_t off, void* dst, std::size_t bytes) {
        return gg.pread_at(off, dst, bytes);
    };
    auto p = std::make_unique<PeerExpertTier>();
    if (!p->init(pdev, primary, reader, cands,
                 has_lm ? &lm_spec : nullptr,
                 (int) attn_specs.size() == n_blocks ? &attn_specs : nullptr,
                 n_blocks, g.hidden_dim, experts, g.top_k, g.expert_dim, g.expert_ff,
                 g.swiglu_clamp, err,
                 shexp_specs.empty() ? nullptr : &shexp_specs))
        return false;
    if (p->active()) peer = std::move(p);
    return true;
}

static void open_expert_tier(ExpertSlices& slices, Gguf& gg, const Geometry& g, const ForwardOptions& opt,
                             const PeerExpertTier* peer = nullptr) {
    const int n_blocks = (int)g.layers.size() - g.n_mtp_blocks;
    std::vector<ExpertSlices::BlockSizes> sizes;
    int experts = 0;
    for (int il = 0; il < n_blocks; ++il) {
        if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
        if (peer && peer->has_block(il)) continue;
        const TensorInfo* tg = gg.info(blk(il) + "ffn_gate_exps.weight");
        const TensorInfo* tu = gg.info(blk(il) + "ffn_up_exps.weight");
        const TensorInfo* td = gg.info(blk(il) + "ffn_down_exps.weight");
        if (tg == nullptr || tu == nullptr || td == nullptr) continue;
        const uint64_t ne = tg->shape.size() > 2 ? tg->shape[2] : 1;
        if (ne == 0) continue;
        experts = (int) ne;
        const auto per = [ne](const TensorInfo* t) {
            return (std::size_t) (hy4_tensor_payload_bytes(*t) / ne);
        };
        // Size each block's pool for its own expert geometry.
        sizes.push_back({il, {per(tg), per(tu), per(td)}});
    }
    // Account for dense trunk weights that have not yet been uploaded to GPU so auto-sizing
    // leaves guaranteed headroom for dense weights + prefill scratch + indexer + CUDA graphs.
    const bool skip_lm_w = (peer != nullptr && peer->has_lm_head_tp());
    const bool skip_attn_w = (peer != nullptr && peer->has_attn_tp());
    const bool peer_dense_tp = skip_lm_w || skip_attn_w;
    std::size_t unloaded_dense = 0;
    if (!gg.dense_arena_ready()) {
        const std::size_t est = gg.estimate_dense_bytes(n_blocks, skip_lm_w, skip_attn_w);
        const std::size_t loaded = opt.dense ? opt.dense->bytes : 0;
        unloaded_dense = est > loaded ? est - loaded : 0;
    }
    // Subtract unloaded sparse indexer cache (~1.54 GiB at 1M ctx) from available expert VRAM headroom.
    const char* idx_env = std::getenv("STRATA_HY4_FLASH_INDEXER");
    const bool idx_enabled = idx_env == nullptr || std::atoi(idx_env) != 0;
    if (idx_enabled && g.idx_kpool > 0 && opt.cache != nullptr &&
        (!opt.dense || !opt.dense->work || !opt.dense->work->idx)) {
        int n_sparse = 0;
        for (int il = 0; il < n_blocks; ++il)
            if (g.layers[(std::size_t) il].attention != Attention::Sliding) ++n_sparse;
        unloaded_dense += indexer_cache_bytes(n_sparse, g.idx_key_dim, g.idx_kpool, opt.cache->max_tokens);
    }
    unloaded_dense += opt.draft_vram_reserve;
    // C7 Elastic VMM safety guard:
    // - On <= 14 GiB cards (8 GB / 12 GB), allow TierPool to reclaim up to 512 MiB of unmapped sparse KV
    //   VRAM (+36.3% TG at 64K on RTX 5070 12 GB and enables standalone 8 GB fit!).
    // - On > 14 GiB cards (16 GB+ where layer-major super-MoE relies on steady scratch headroom), reserve
    //   the full unmapped KV growth budget in TierPool sizing while ElasticVmmKvArena still saves physical
    //   OS/GPU VRAM at startup (72-1728 MiB reclaimed with 0 base-pointer invalidation).
    if (opt.cache != nullptr && opt.cache->elastic) {
        const std::size_t unmapped_kv = kv_cache_unmapped_bytes(*opt.cache);
        std::size_t fb_el = 0, tb_el = 0;
        const bool tight_card = (strata::hy4_flash::own::mem_info(&fb_el, &tb_el) == cudaSuccess &&
                                 tb_el > 0 && tb_el <= (std::size_t(14) << 30));
        const std::size_t max_reclaim = (tight_card && opt.cache->max_tokens >= 32768) ? (std::size_t(512) << 20) : 0;
        if (unmapped_kv > max_reclaim) {
            unloaded_dense += (unmapped_kv - max_reclaim);
        }
    }
    // On partial-VRAM GPUs (>= 20 GiB) under auto expert sizing (engine sets expert_vram_bytes = total_vram),
    // ensure headroom covers one full layer-major staging buffer (e.g. ~2.1 GiB for Q4_K_M so Q4_K_M stays
    // on full layer-major instead of falling back to streamed_experts=1) and, for 20-46 GiB IQ2_CH runs,
    // a second ping-pong bank (~1.03 GiB) so next-layer H2D overlaps compute.
    // Under PREFILL_BORROW or dual-GPU PeerDenseTP, layer-major prefill borrows staging from the tier/peer arena
    // instead of needing a separate external layer bank reserved out of decode expert VRAM.
    if (!sizes.empty() && experts > 0 && !prefill_borrow_on() && !peer_dense_tp) {
        std::size_t fb = 0, tb = 0;
        if (strata::hy4_flash::own::mem_info(&fb, &tb) == cudaSuccess &&
            (opt.expert_vram_bytes == 0 || opt.expert_vram_bytes >= tb)) {
            std::size_t max_layer_bytes = 0, total_expert_bytes = 0;
            for (const auto& bs : sizes) {
                const std::size_t lb = (bs.per[0] + bs.per[1] + bs.per[2]) * (std::size_t) experts;
                max_layer_bytes = std::max(max_layer_bytes, lb);
                total_expert_bytes += lb;
            }
            if (tb >= (std::size_t(20) << 30)) {
                if (fb < total_expert_bytes + unloaded_dense + (std::size_t(4) << 30)) {
                    // F3: Now that dense_q8 & host_pin_embd (~1.6 GiB) are resolved before open_expert_tier(),
                    // reserve explicit prefill scratch/lm8k headroom (~2.0 GiB for BOTH plain and dfly) so
                    // 24-32 GB cards preserve full slab_e=512, chunk=1024, device_state, and 0 OOM at 8K-128K
                    // (identical under SSD_STORE=1).
                    const std::size_t f3_prefill_pad = (std::size_t(2048) << 20);
                    if (max_layer_bytes > (std::size_t(1280) << 20)) {
                        unloaded_dense += max_layer_bytes + f3_prefill_pad;
                    } else if (tb < (std::size_t(46) << 30) &&
                               std::getenv("STRATA_HY4_FLASH_PREFILL_LM_PINGPONG") == nullptr) {
                        unloaded_dense += max_layer_bytes + f3_prefill_pad;
                    }
                }
            } else if (tb >= (std::size_t(11500) << 20)) {
                // F3 + ARCH-19a: With dense_q8 & host_pin_embd accurately decided before open_expert_tier(),
                // reserve explicit 1-pass lm8k slab + prompt scratch headroom (~2.05 GiB on 12-16 GB) so
                // TierPool never crowds out lm8k_pipe, SWA staging, or elastic KV growth at 8K-128K, and
                // SSD-store & non-SSD runs size 100% identically!
                const std::size_t lm8k_pad = std::max<std::size_t>(max_layer_bytes, std::size_t(1024) << 20) +
                                             (std::size_t(1024) << 20);
                unloaded_dense += lm8k_pad;
            }
        }
    }
    // Keyed by (block, expert) over the whole trunk, so a slot taken for block 7's expert 31 is not
    // confused with block 8's.
    slices.open_tier(clamp_expert_budget(opt.expert_vram_bytes, peer && (peer->has_lm_head_tp() || peer->has_attn_tp())),
                     n_blocks, experts, g.top_k, sizes, 0, {}, unloaded_dense);
    if (opt.on_expert_tier && slices.tier.p) opt.on_expert_tier(slices.n_slots, slices.tier_bytes());
}

/// F3: Single authoritative dense-format decision (dense_q8, output_q8, host_pin_embd).
/// Always called FIRST in prepare_experts() BEFORE any open_expert_tier() or dense/SSD load,
/// and as a fallback in forward_prefill_impl() only if dense_arena is not yet ready.
static void resolve_dense_format_flags(Gguf& file, const ForwardOptions& opt) {
    if (file.dense_arena_ready()) return;
    bool want_dense_q8 = false;
    std::size_t free_b = 0, total_b = 0;
    strata::hy4_flash::own::mem_info(&free_b, &total_b);
    const ArchTuning at = detect_arch_tuning(own::engine_device());
    if (opt.dense_q8 >= 0) {
        want_dense_q8 = opt.dense_q8 != 0;
    } else if (const char* v = std::getenv("STRATA_HY4_FLASH_DENSE_Q8")) {
        want_dense_q8 = std::atoi(v) != 0;
    } else {
        constexpr std::size_t kPartialVram = std::size_t(36) << 30;
        constexpr std::size_t kTightBudget = std::size_t(16) << 30;
        want_dense_q8 = (!at.unified_memory && total_b > 0 && total_b < kPartialVram) ||
                        (opt.expert_vram_bytes > 0 && opt.expert_vram_bytes <= kTightBudget);
    }
    file.set_dense_q8(want_dense_q8);
    const bool want_out_q8 = !opt.lm_head_bf16 && want_dense_q8 && [&]() {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT")) return std::atoi(v) != 0;
        return at.quantize_output_q8_tight;
    }();
    file.set_dense_output_q8(want_out_q8);
    const bool partial_vram_card = (!at.unified_memory && total_b > 0 && total_b <= (std::size_t(34) << 30));
    const bool want_pin_embd = [&]() {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_HOST_PIN_EMBD")) return std::atoi(v) != 0;
        return at.host_pin_token_embd || partial_vram_card;
    }();
    file.set_host_pin_embd(want_pin_embd);
}

static bool prepare_dense_first_all(Gguf& file, const Geometry& g, const PeerExpertTier* peer, std::string& err) {
    if (file.dense_arena_ready()) return true;
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;
    static const char* const suffixes[] = {
        "attn_gate.weight", "attn_k_b.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
        "attn_norm.weight", "attn_output.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
        "attn_q_b.weight", "attn_sinks.weight", "attn_v_b.weight",
        "engram_gate.weight", "engram_hc_scale.weight", "engram_kv.weight", "engram_kv_b.weight",
        "engram_lookup_norm.weight", "engram_pre_gamma.weight",
        "exp_probs_b.bias",
        "ffn_down.weight", "ffn_down_shexp.weight", "ffn_gate.weight", "ffn_gate_inp.weight",
        "ffn_gate_shexp.weight", "ffn_norm.weight", "ffn_routed_down.weight", "ffn_routed_up.weight",
        "ffn_up.weight", "ffn_up_shexp.weight",
        "hc_attn_base.weight", "hc_attn_fn.weight", "hc_attn_scale.weight",
        "hc_ffn_base.weight", "hc_ffn_fn.weight", "hc_ffn_scale.weight",
        "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.k_norm.weight", "indexer.proj.weight",
        "indexer_compressor_ape.weight", "indexer_compressor_gate.weight",
        "indexer_compressor_norm.weight", "indexer_compressor_value.weight",
        "post_attention_norm.weight", "post_ffw_norm.weight"
    };
    const bool skip_lm_w = (peer != nullptr && peer->has_lm_head_tp());
    const bool skip_attn_w = (peer != nullptr && peer->has_attn_tp());
    std::vector<std::string> names = {
        "output_hc_base.weight", "output_hc_fn.weight", "output_hc_scale.weight",
        "output_norm.weight", "token_embd.weight"
    };
    if (!skip_lm_w) names.push_back("output.weight");
    for (int il = 0; il < n_blocks; ++il) {
        for (const char* suffix : suffixes) {
            if (skip_attn_w && (std::strcmp(suffix, "attn_gate.weight") == 0 ||
                                std::strcmp(suffix, "attn_output.weight") == 0))
                continue;
            names.push_back(blk(il) + suffix);
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return file.prepare_dense_arena(names, err);
}

static std::atomic<std::uint64_t> g_cache_complement_saved_bytes{0};

std::uint64_t forward_cache_complement_saved_bytes() noexcept {
    return g_cache_complement_saved_bytes.load(std::memory_order_relaxed);
}

bool prepare_experts(const std::string& path, const Geometry& g, const ForwardOptions& opt,
                              std::string& err) try {
    if (!opt.dense || opt.dense->file || opt.dense->work) {
        err = "expert initialization requires a fresh residency";
        return false;
    }
    auto& res = *opt.dense;
    res.file = new DenseResidency::Open(path, opt.engram_path, opt.no_engram);
    auto& file = res.file->gg;
    if (!file.ok()) {
        err = "cannot open the expert GGUF";
        return false;
    }
    const int blocks = int(g.layers.size()) - g.n_mtp_blocks;
    const char* roles[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    res.work = new DenseResidency::Work();
    if (!init_peer_tier(res.work->peer, path, file, g, err)) return false;
    auto& s = res.work->slices;
    s.configured_cpu_workers = opt.cpu_workers;
    // F3: Decide dense compression & host-pin flags FIRST before any dense estimation,
    // open_expert_tier(), or SSD-store dense load so SSD-store & non-SSD paths are 100% identical!
    resolve_dense_format_flags(file, opt);
    // Plan 3 X2/X3: optional remote IPC/TCP peer expert worker.
    {
        std::string rspec = opt.remote_peer_spec;
        if (rspec.empty()) {
            if (const char* v = std::getenv("STRATA_HY4_FLASH_REMOTE_PEER")) rspec = v;
        }
        if (!rspec.empty()) s.init_remote_peer(rspec);
    }
    if (opt.resident_experts) {
        s.exclusive = true;
        open_expert_tier(s, file, g, opt, res.work->peer.get());
        if (!s.tier.p || !s.idx_dev.p || !s.ensure_copy() ||
            (opt.expert_vram_bytes && s.tier_capacity > opt.expert_vram_bytes)) {
            err = "expert VRAM budget cannot hold the routing slots"; return false;
        }
    }
    if (!s.pools_full && !s.configure_cpu_experts()) {
        err = "invalid hy4-flash CPU expert configuration";
        return false;
    }
    // Bucket B (ARCH-5/9): Optional offline Zipf STRP profile warm-heat prior (`--expert-profile`).
    if (!opt.expert_profile_path.empty() && s.hot_cache && !s.slot_of.empty()) {
        ZipfExpertProfile zprof{};
        std::string zerr;
        if (read_strp_profile(opt.expert_profile_path, blocks, g.n_experts, zprof, zerr) && zprof.valid()) {
            std::vector<uint16_t> warm_u16;
            zprof.export_warm_heat_u16(warm_u16, 4.0f);
            s.heat.import_scores(warm_u16);
            uint64_t nz = 0;
            for (uint16_t v : warm_u16) if (v > 0) ++nz;
            g_v3_zipf_warm.store(nz, std::memory_order_relaxed);
            std::fprintf(stderr, "HY4_FLASH_ZIPF_PROFILE loaded=%s version=%u warm_experts=%llu\n",
                         opt.expert_profile_path.c_str(), zprof.version, (unsigned long long)nz);
        } else {
            std::fprintf(stderr, "HY4_FLASH_ZIPF_PROFILE skipped=%s (%s)\n",
                         opt.expert_profile_path.c_str(), zerr.c_str());
        }
    }
    if (!opt.resident_experts) {
        // Collect non-peer trunk expert tensors in block order.
        std::vector<const TensorInfo*> tensors;
        std::vector<std::pair<uint64_t, std::size_t>> pin_ranges;
        for (int il = 0; il < blocks; ++il) {
            if (g.layers[il].expert_ordinal < 0) continue;
            if (res.work->peer && res.work->peer->has_block(il)) continue;
            for (const char* role : roles) {
                const auto* t = file.info(blk(il) + role);
                if (!t) { err = "missing trunk expert tensor: " + blk(il) + role; return false; }
                tensors.push_back(t);
                pin_ranges.emplace_back(file.data_start() + t->offset, (std::size_t) hy4_tensor_payload_bytes(*t));
            }
        }
        // Stage W2 cache_complement: compute VRAM residency vs host OS safety floor BEFORE pinning or warm_range!
        // On 96 GB PRO 6000 where all experts fit in VRAM, pin 0 B of host RAM and skip warm_range completely
        // (saves 35-55 GiB host RAM + cuts startup from 50-150s down to ~10s!).
        std::sort(tensors.begin(), tensors.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
        std::size_t total_expert_bytes = 0;
        for (const auto* t : tensors) total_expert_bytes += (std::size_t) hy4_tensor_payload_bytes(*t);
        bool skip_warm = false;
        bool all_in_vram = s.pools_full;
        uint64_t total_ram = 0;
        uint64_t avail_ram = 0;
        uint64_t commit_avail = ~uint64_t{0};
        {
            HostMemory hm{};
            if (host_available_memory(hm)) {
                avail_ram = hm.available;
                commit_avail = hm.commit;
                if (hm.cgroup_limit != ~uint64_t{0} && hm.cgroup_limit > 0) total_ram = hm.cgroup_limit;
            }
#if !defined(_WIN32)
            if (avail_ram == 0 || total_ram == 0) {
                if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                    char line[256];
                    while (std::fgets(line, sizeof(line), mf)) {
                        unsigned long long kb = 0;
                        if (total_ram == 0 && std::sscanf(line, "MemTotal: %llu kB", &kb) == 1)
                            total_ram = kb * 1024ull;
                        else if (avail_ram == 0 && std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
                            avail_ram = kb * 1024ull;
                    }
                    std::fclose(mf);
                }
            }
#endif
        }
        // M5: Compute exact KV cache footprint (using kv_cache_bytes_swa instead of 10.5 GiB overestimate)
        // AND estimate GPU expert pool bytes so host RAM complement subtracts experts resident on GPU!
        std::size_t est_vram_pool_bytes = s.tier_capacity;
        if (!all_in_vram && total_expert_bytes > 0) {
            std::size_t vfree = 0, vtot = 0;
            if (strata::hy4_flash::own::mem_info(&vfree, &vtot) == cudaSuccess && vfree > 0) {
                const bool has_lm_tp = res.work->peer && res.work->peer->has_lm_head_tp();
                const bool has_attn_tp = res.work->peer && res.work->peer->has_attn_tp();
                const std::size_t est_dense = file.dense_arena_ready() ? 0u
                    : file.estimate_dense_bytes(blocks, has_lm_tp, has_attn_tp);
                std::size_t kv_est = 0;
                if (opt.cache && opt.cache->max_tokens > 0) {
                    if (opt.cache->elastic) {
                        kv_est = kv_cache_unmapped_bytes(*opt.cache);
                    } else {
                        // Already allocated in vfree when non-elastic; only count 0 unloaded.
                        kv_est = 0;
                    }
                } else {
                    int n_swa_cnt = 0;
                    for (int bi = 0; bi < blocks; ++bi)
                        if (g.layers[(std::size_t)bi].attention == Attention::Sliding) ++n_swa_cnt;
                    kv_est = kv_cache_bytes_swa(blocks, n_swa_cnt, g.sliding_window, g.kv_lora_rank,
                                                g.rope_dim, 32768, kKvF16);
                }
                const std::size_t fixed_need = est_dense + kv_est + opt.draft_vram_reserve + (std::size_t(3) << 30);
                const std::size_t vram_need = total_expert_bytes + fixed_need;
                if (vfree >= vram_need && (opt.expert_vram_bytes == 0 || opt.expert_vram_bytes >= total_expert_bytes)) {
                    all_in_vram = true;
                    est_vram_pool_bytes = total_expert_bytes;
                } else if (est_vram_pool_bytes == 0 && vfree > fixed_need) {
                    const std::size_t avail_pool = vfree - fixed_need;
                    est_vram_pool_bytes = opt.expert_vram_bytes > 0
                        ? std::min({avail_pool, opt.expert_vram_bytes, total_expert_bytes})
                        : std::min(avail_pool, total_expert_bytes);
                }
            }
        }
        HostRamLimits ram_lim{};
        ram_lim.total_ram_bytes = total_ram > 0 ? total_ram : avail_ram;
        ram_lim.avail_ram_bytes = avail_ram;
        ram_lim.commit_avail_bytes = commit_avail;
#ifdef _WIN32
        ram_lim.is_windows = true;
#else
        ram_lim.is_windows = false;
#endif
        ram_lim.has_engram_file = !opt.no_engram;
        // M5: Subtract VRAM expert pool from host RAM complement so 64-96 GB PCs never spill needlessly!
        const uint64_t comp_bytes = all_in_vram ? 0ull
            : (total_expert_bytes > est_vram_pool_bytes
                   ? static_cast<uint64_t>(total_expert_bytes - est_vram_pool_bytes) : 0ull);
        const HostComplementBudgetPlan comp_plan = plan_host_complement_budget(comp_bytes, ram_lim);
        if (comp_plan.all_in_vram) {
            skip_warm = true;
            g_cache_complement_saved_bytes.store(static_cast<std::uint64_t>(total_expert_bytes), std::memory_order_relaxed);
            std::fprintf(stderr, "HY4_FLASH_CACHE_COMPLEMENT all_in_vram=1 saved_mib=%zu pinned_mib=0\n",
                         total_expert_bytes >> 20);
        } else {
            const uint64_t saved_pin = total_expert_bytes > comp_plan.pinned_bytes
                ? (static_cast<uint64_t>(total_expert_bytes) - comp_plan.pinned_bytes) : 0ull;
            g_cache_complement_saved_bytes.store(saved_pin, std::memory_order_relaxed);
            const char* fw = std::getenv("STRATA_HY4_FLASH_FORCE_WARM");
            const bool force_warm = fw != nullptr && std::atoi(fw) != 0;
            if (!force_warm && avail_ram > 0 && comp_plan.needs_ssd_spill)
                skip_warm = true;
            std::fprintf(stderr, "HY4_FLASH_CACHE_COMPLEMENT all_in_vram=0 complement_mib=%llu pinned_cap_mib=%llu pageable_mib=%llu ssd_spill_mib=%llu floor_mib=%llu\n",
                         (unsigned long long)(comp_plan.complement_bytes >> 20),
                         (unsigned long long)(comp_plan.pinned_bytes >> 20),
                         (unsigned long long)(comp_plan.pageable_bytes >> 20),
                         (unsigned long long)(comp_plan.ssd_spill_bytes >> 20),
                         (unsigned long long)(comp_plan.safety_floor_bytes >> 20));
        }
        // Pin complement expert tensors during startup ONLY when !all_in_vram and within OS safety floor!
        // Note: In non-exclusive mmap mode, cold experts are scattered across ALL layers (123 tensors), so
        // size the mmap shadow pin cap from total_expert_bytes (bounded by HostRamLimits OS safety floor)
        // rather than comp_bytes (total - vram_pool), which would leave upper layers 26..40 unpinned on
        // 24-32 GB cards even with 300+ GiB free RAM! comp_plan still uses comp_bytes for SSD-spill gating.
        const HostComplementBudgetPlan pin_plan = comp_plan.all_in_vram
            ? comp_plan
            : plan_host_complement_budget(static_cast<uint64_t>(total_expert_bytes), ram_lim);
        const char* pin_env = std::getenv("STRATA_HY4_FLASH_PIN_EXPERT_MMAP");
        const auto at_warm_pin = detect_arch_tuning(own::engine_device());
        const bool pin_warm_on = pin_env ? (std::atoi(pin_env) != 0) : (!at_warm_pin.unified_memory && !s.ssd_active);
        if (!comp_plan.all_in_vram && !skip_warm && pin_warm_on && pin_plan.pinned_bytes > 0 &&
            file.mapped() && !s.pools_full && !file.expert_pin_attempted()) {
            if (!file.pin_expert_ranges(pin_ranges, static_cast<std::size_t>(pin_plan.pinned_bytes)))
                std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP initialization unavailable; using staged copies\n");
        }
        std::size_t unpinned_warm_bytes = 0;
        if (file.mapped()) {
            for (const auto* t : tensors) {
                const uint64_t from = file.data_start() + t->offset;
                const size_t size = hy4_tensor_payload_bytes(*t);
                if (!file.is_shadow_pinned(from, size)) unpinned_warm_bytes += size;
            }
        }
        std::vector<uint8_t> scratch;
        for (const auto* t : tensors) {
            const uint64_t from = file.data_start() + t->offset;
            const size_t size = hy4_tensor_payload_bytes(*t);
            if (file.mapped()) {
                if (file.is_shadow_pinned(from, size) || skip_warm) {
                    res.host_bytes += size;
                    continue;
                }
                if (!size || warm_range(file.at(from, size), size) != size) {
                    err = "invalid expert range: " + t->name; return false;
                }
            } else {
                if (scratch.empty()) scratch.resize(1 << 20);
                for (size_t off = 0; off < size;) {
                    const size_t take = std::min(scratch.size(), size - off);
                    if (!file.read_at(from + off, scratch.data(), take)) {
                        err = "cannot preload expert tensor: " + t->name; return false;
                    }
                    off += take;
                }
            }
            res.host_bytes += size;
        }
        if (skip_warm) {
            std::fprintf(stderr, "HY4_FLASH_EXPERT_HOST mode=full tensors=%zu warmed_bytes=0 "
                         "(skipped S6: unpinned=%.1f GiB, avail=%.1f GiB)\n",
                         tensors.size(), double(unpinned_warm_bytes) / double(1ull << 30),
                         double(avail_ram) / double(1ull << 30));
        } else {
            std::fprintf(stderr, "HY4_FLASH_EXPERT_HOST mode=full tensors=%zu warmed_bytes=%zu\n",
                         tensors.size(), res.host_bytes);
        }
        // ARCH-19a Eager Cold Init: open_expert_tier FIRST (preserving conservative unloaded_dense headroom
        // so draft_vram_reserve==0 never OOMs), then eagerly preload dense_arena + full-resident experts!
        {
            const char* da_env = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA");
            const bool da_on = (da_env == nullptr || std::atoi(da_env) != 0);
            const char* ei_env = std::getenv("STRATA_HY4_FLASH_EAGER_INIT");
            const bool eager_init_on = (ei_env == nullptr || std::atoi(ei_env) != 0);
            if (eager_init_on && s.slot_bytes == 0) {
                open_expert_tier(s, file, g, opt, res.work->peer.get());
            }
            if (da_on && eager_init_on && !file.dense_arena_ready()) {
                std::string derr;
                if (!prepare_dense_first_all(file, g, res.work->peer.get(), derr)) {
                    std::fprintf(stderr, "HY4_FLASH_DENSE_FIRST deferred (%s)\n", derr.c_str());
                }
            }
            if (eager_init_on && s.pools_full && !s.complete) {
                std::vector<std::string> prefixes((std::size_t) blocks);
                for (int il = 0; il < blocks; ++il) prefixes[(std::size_t) il] = blk(il);
                const auto t_pf0 = std::chrono::steady_clock::now();
                if (s.prefill_all(file, prefixes)) {
                    const double pf_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_pf0).count();
                    std::fprintf(stderr, "HY4_FLASH_EAGER_RESIDENT_PREFILL complete=1 slots=%d ms=%.1f\n",
                                 s.n_slots, pf_ms);
                }
            }
        }
        // M5: Single unified RAM floor (`comp_plan.safety_floor_bytes`) and pool-subtracted complement
        // eliminate the dead gap where neither page-locking/warming nor SSD-store engaged!
        const char* ssd_env = std::getenv("STRATA_HY4_FLASH_SSD_STORE");
        const bool ssd_force_on = ssd_env != nullptr && std::atoi(ssd_env) != 0;
        const bool ssd_force_off = ssd_env != nullptr && std::atoi(ssd_env) == 0;
        const uint64_t unified_floor = comp_plan.safety_floor_bytes > 0
            ? comp_plan.safety_floor_bytes
            : (avail_ram > (16ull << 30) ? (10ull << 30) : (avail_ram / 3));
        const uint64_t live_comp_unpinned = unpinned_warm_bytes > s.tier_capacity
            ? static_cast<uint64_t>(unpinned_warm_bytes - s.tier_capacity) : 0ull;
        const bool ssd_auto = !ssd_force_off && avail_ram > 0 &&
                              (comp_plan.needs_ssd_spill || (live_comp_unpinned + unified_floor > avail_ram));
        if ((ssd_force_on || ssd_auto) && !s.pools_full) {
            resolve_dense_format_flags(file, opt);
            std::string derr;
            if (!prepare_dense_first_all(file, g, res.work->peer.get(), derr)) {
                std::fprintf(stderr, "HY4_FLASH_DENSE_FIRST deferred (%s)\n", derr.c_str());
            }
            if (s.slot_bytes == 0) open_expert_tier(s, file, g, opt, res.work->peer.get());
            if (!s.pools_full && s.slot_bytes > 0) {
                const uint64_t live_avail = ssd_available_ram_bytes();
                const std::size_t floor_b = static_cast<std::size_t>(unified_floor);
                const std::size_t ram_budget = (live_avail != ~uint64_t{0} && live_avail > floor_b + (2ull << 30))
                    ? static_cast<std::size_t>(live_avail - floor_b)
                    : (std::size_t(4) << 30);
                std::string serr;
                if (!s.open_ssd_store(file, blocks, g.n_experts, ram_budget, serr, opt.ssd_mirror_spec)) {
                    std::fprintf(stderr, "HY4_FLASH_SSD_STORE unavailable (%s); continuing with mapped host path\n",
                                 serr.c_str());
                }
            }
        }
        return true;
    }

    std::vector<std::string> prefixes(blocks);
    for (int il = 0; il < blocks; ++il) prefixes[il] = blk(il);
    for (int il = 0; il < blocks; ++il) {
        if (g.layers[il].expert_ordinal >= 0 && !(res.work->peer && res.work->peer->has_block(il)) && s.pool_of[il] < 0) {
            err = "expert pool does not cover routing layer " + std::to_string(il);
            return false;
        }
    }
    if (s.pools_full) {
        if (!s.prefill_all(file, prefixes)) { err = "full expert tier upload failed"; return false; }
        std::fprintf(stderr, "HY4_FLASH_EXPERT_HOST mode=resident pool_bytes=0 spare_bytes=0\n");
        std::fprintf(stderr, "HY4_FLASH_RESIDENT gpu_slots=%d ram_bytes=0 file_experts=0\n", s.n_slots);
        return true;
    }

    // Distribute each pool's permanent slots across its layers before choosing the RAM complement.
    std::vector<int> gpu_count(blocks);
    s.ram_offset.assign(s.slot_of.size(), core::detail::kNoCacheComplement);
    const char* direct_env = std::getenv("STRATA_HY4_FLASH_RESIDENT_DIRECT_DMA");
    size_t spare_bytes = 0;
    if (!direct_env || std::atoi(direct_env) != 0) {
        for (int pi = 0; pi < s.n_pools; ++pi) spare_bytes += s.pools[pi].slot_bytes;
    }
    // Distribute permanent GPU slots evenly across layers FIRST, then assign RAM complement in
    // LAYER-MAJOR order (constant stride = q.slot_bytes per layer) so prefill DMA coalesces into
    // 1 single cudaMemcpy2DAsync per slab plane instead of 60,000+ fragmented per-expert copies!
    size_t ram_bytes = 0;
    int ram_count = 0, gpu_count_total = 0;
    for (int e = 0; e < s.n_expert; ++e) {
        for (int il = 0; il < blocks; ++il) {
            if (s.pool_of[il] < 0) continue;
            auto& q = s.pools[s.pool_of[il]];
            if (q.next_free < q.permanent_alloc()) {
                ++q.next_free;
                ++gpu_count[il];
                ++gpu_count_total;
            }
        }
    }
    for (int il = 0; il < blocks; ++il) {
        if (s.pool_of[il] < 0) continue;
        auto& q = s.pools[s.pool_of[il]];
        for (int e = gpu_count[il]; e < s.n_expert; ++e) {
            s.ram_offset[il*s.n_expert + e] = ram_bytes;
            ram_bytes += q.slot_bytes;
            ++ram_count;
        }
    }
    if (ram_bytes) {
        HostMemory memory;
        const bool have_mem = host_available_memory(memory);
        const size_t staging_bytes = 2 * s.slot_bytes;
        const size_t required = ram_bytes + spare_bytes + staging_bytes;
        // Reserve >= 10-12 GiB host RAM for OS + CUDA driver + dense trunk + KV + Engram before
        // allocating/pinning the resident expert pool (prevents Linux OOM-killer SIGKILL on 64 GB RAM PCs).
        const std::size_t host_headroom = have_mem
            ? std::min<std::size_t>(std::size_t(12) << 30,
                                    std::max<std::size_t>(std::size_t(10) << 30,
                                                          static_cast<std::size_t>(memory.available / 6)))
            : std::size_t(0);
        const std::size_t safe_headroom = (have_mem && memory.available > host_headroom + (std::size_t(2) << 30))
            ? host_headroom
            : (have_mem ? static_cast<std::size_t>(memory.available / 3) : std::size_t(0));
        if (have_mem && required + safe_headroom > memory.available) {
            const char* ssd_env = std::getenv("STRATA_HY4_FLASH_SSD_STORE");
            const bool allow_ssd = (ssd_env == nullptr) || (std::atoi(ssd_env) != 0);
            if (allow_ssd) {
                // Plan 3 S2-SSD: instead of triggering OS OOM-killer on 32-64 GB RAM PCs, fall back cleanly
                // to the Direct-IO SSD store preserving >= 10-12 GiB OS + dense + CUDA headroom!
                s.exclusive = false;
                s.ram_offset.clear();
                for (int pi = 0; pi < s.n_pools; ++pi) s.pools[pi].next_free = 0;
                const std::size_t floor_b = safe_headroom;
                const std::size_t budget = memory.available > floor_b + (std::size_t(2) << 30)
                    ? static_cast<std::size_t>(memory.available - floor_b)
                    : std::max<std::size_t>(std::size_t(1) << 30, static_cast<std::size_t>(memory.available / 2));
                std::string derr, ssd_err;
                resolve_dense_format_flags(file, opt);
                (void) prepare_dense_first_all(file, g, res.work->peer.get(), derr);
                if (s.open_ssd_store(file, blocks, s.n_expert, budget, ssd_err, opt.ssd_mirror_spec)) {
                    std::fprintf(stderr, "HY4_FLASH_RESIDENT host RAM insufficient (need %.1f GiB + %.1f GiB floor, avail %.1f GiB); "
                                 "switched cleanly to Direct-IO SSD store (budget %.1f GiB)\n",
                                 double(required) / double(1ull << 30), double(safe_headroom) / double(1ull << 30),
                                 double(memory.available) / double(1ull << 30),
                                 double(budget) / double(1ull << 30));
                    return true;
                }
                err = "resident experts require " + std::to_string(required) +
                      " bytes of host RAM including swap and staging slots, " +
                      std::to_string(memory.available) + " bytes available (SSD fallback failed: " + ssd_err +
                      "); increase --expert-vram or provide more RAM";
                return false;
            }
            err = "resident experts require " + std::to_string(required) +
                  " bytes of host RAM including swap and staging slots, " +
                  std::to_string(memory.available) + " bytes available; increase --expert-vram or provide more RAM";
            return false;
        }
#ifdef _WIN32
        // Respect Windows WDDM/working-set pin ceiling: keep >= 12 GiB free RAM and cap pinned expert
        // pool at <= 50% of available physical RAM so OS + host-pinned token_embd (~740 MiB) stay healthy.
        const size_t pin_budget = (have_mem && memory.available > (12ull << 30))
            ? std::min<size_t>(static_cast<size_t>(memory.available / 2),
                               static_cast<size_t>(memory.available - (12ull << 30)))
            : std::size_t(0);
#else
        const size_t pin_budget = std::numeric_limits<size_t>::max();
#endif
        if (spare_bytes) {
            size_t total = ram_bytes;
            for (int i = 0; i < s.n_pools; ++i) {
                s.pools[i].ram_spare = total;
                total += s.pools[i].slot_bytes;
            }
            const auto status = (total <= pin_budget)
                ? cudaHostAlloc((void**)&s.pinned_ram, total, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))
                : cudaErrorMemoryAllocation;
            if (status == cudaSuccess) {
                const bool overlap = [] {
                    if (const char* v3 = std::getenv("STRATA_HY4_FLASH_3STREAM_DMA"))
                        return std::atoi(v3) != 0;
                    if (const char* value = std::getenv("STRATA_HY4_FLASH_RESIDENT_PLANE_STREAMS"))
                        return std::atoi(value) != 0;
                    return true;
                }();
                if (overlap) {
                    for (auto& stream : s.plane_streams)
                        if (cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess) {
                            err="cannot create expert exchange stream";return false;
                        }
                    if (cudaEventCreateWithFlags(&s.planes_ready,cudaEventDisableTiming)!=cudaSuccess) {
                        err="cannot create expert exchange event";return false;
                    }
                    std::fprintf(stderr,"HY4_FLASH_RESIDENT exchange_plane_streams=3\n");
                }
                std::fprintf(stderr, "HY4_FLASH_RESIDENT transport=direct pinned_bytes=%zu spare_bytes=%zu\n",
                             total, total - ram_bytes);
            } else {
                std::fprintf(stderr, "HY4_FLASH_RESIDENT host pin %s; using pageable pool (pin_budget=%zu MiB)\n",
                             (total <= pin_budget) ? cudaGetErrorString(status) : "capped by Windows pin budget",
                             pin_budget >> 20);
                cudaGetLastError();
            }
        }
        if (!s.pinned_ram) {
            if (ExpertSlices::direct_swap_enabled() && s.register_ram_pool(ram_bytes + spare_bytes, pin_budget)) {
                std::fprintf(stderr, "HY4_FLASH_RESIDENT transport=registered pageable_bytes=%zu pinned_bytes=%zu spare_bytes=%zu\n",
                             ram_bytes, s.ram_pinned_bytes, spare_bytes);
            } else {
                s.ram_pool.reset(new uint8_t[ram_bytes]);
                std::fprintf(stderr, "HY4_FLASH_RESIDENT transport=staged pageable_bytes=%zu\n", ram_bytes);
            }
        }
    }
    if (cudaHostAlloc((void**)&s.exchange, 2*s.slot_bytes, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
        err = "expert exchange staging allocation failed"; return false;
    }
    const bool unified_startup_opt = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_UNIFIED_STARTUP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    std::vector<int> next(s.n_pools);
    bool ran_unified = false;
    if (unified_startup_opt && s.pool != nullptr) {
        std::vector<int> base_slot(blocks, -1);
        for (int il = 0; il < blocks; ++il) {
            const int pi = s.pool_of[il];
            if (pi < 0) continue;
            auto& q = s.pools[pi];
            if (gpu_count[il] > 0) base_slot[il] = next[pi];
            for (int e = 0; e < gpu_count[il]; ++e) {
                const int key = il*s.n_expert + e, slot = next[pi]++;
                s.slot_of[key] = slot;
                s.key_of[q.g0+slot] = key;
            }
        }
        struct StartupTask {
            int il;
            int r;
            uint64_t src0;
            size_t per;
        };
        std::vector<StartupTask> tasks;
        tasks.reserve((size_t)blocks * 3);
        size_t max_per = 0;
        for (int il = 0; il < blocks; ++il) {
            const int pi = s.pool_of[il];
            if (pi < 0) continue;
            const auto& q = s.pools[pi];
            for (int r = 0; r < 3; ++r) {
                const auto* tensor = file.info(prefixes[il] + roles[r]);
                if (!tensor) { err = "missing trunk expert tensor: " + prefixes[il] + roles[r]; return false; }
                const size_t per = hy4_tensor_payload_bytes(*tensor) / s.n_expert;
                if (per == 0 || per > q.stride_r[r]) { err = "invalid expert plane size in unified startup"; return false; }
                if (per > max_per) max_per = per;
                tasks.push_back({il, r, file.data_start() + tensor->offset, per});
            }
        }
        std::sort(tasks.begin(), tasks.end(), [](const StartupTask& a, const StartupTask& b) {
            return a.src0 < b.src0;
        });
        static constexpr int kStartupRing = 2;
        struct StageRing {
            void* stage[kStartupRing] = {};
            cudaEvent_t done[kStartupRing] = {};
            bool in_flight[kStartupRing] = {};
            cudaStream_t stream = nullptr;
            ~StageRing() {
                if (stream) (void) cudaStreamSynchronize(stream);
                for (int i = 0; i < kStartupRing; ++i) {
                    if (done[i]) cudaEventDestroy(done[i]);
                    if (stage[i]) cudaFreeHost(stage[i]);
                }
            }
        } ring_buf;
        ring_buf.stream = s.copy;
        size_t chunk_bytes = 0;
        for (size_t try_bytes : {std::max<size_t>(size_t(32) << 20, max_per),
                                 std::max<size_t>(size_t(8) << 20, max_per)}) {
            bool ok_alloc = true;
            for (int i = 0; i < kStartupRing && ok_alloc; ++i) {
                if (cudaHostAlloc(&ring_buf.stage[i], try_bytes,
                                  strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess)
                    ok_alloc = false;
            }
            if (ok_alloc) { chunk_bytes = try_bytes; break; }
            (void) cudaGetLastError();
            for (int i = 0; i < kStartupRing; ++i) {
                if (ring_buf.stage[i]) { cudaFreeHost(ring_buf.stage[i]); ring_buf.stage[i] = nullptr; }
            }
        }
        bool events_ok = chunk_bytes > 0;
        for (int i = 0; i < kStartupRing && events_ok; ++i) {
            if (cudaEventCreateWithFlags(&ring_buf.done[i], cudaEventDisableTiming) != cudaSuccess)
                events_ok = false;
        }
        if (events_ok) {
            auto* tbase = static_cast<uint8_t*>(s.tier.p);
            int ring = 0;
            for (const StartupTask& tk : tasks) {
                const auto& q = s.pools[s.pool_of[tk.il]];
                const int n_gpu = gpu_count[tk.il];
                if (n_gpu > 0) {
                    uint8_t* dst0 = tbase + q.plane[tk.r] + size_t(base_slot[tk.il]) * q.stride_r[tk.r];
                    const bool packed = tk.per == q.stride_r[tk.r];
                    if (packed) {
                        const size_t gpu_bytes = size_t(n_gpu) * tk.per;
                        for (size_t off = 0; off < gpu_bytes; ) {
                            const size_t n = std::min(chunk_bytes, gpu_bytes - off);
                            if (ring_buf.in_flight[ring] && cudaEventSynchronize(ring_buf.done[ring]) != cudaSuccess) {
                                err = "GPU expert unified startup sync failed"; return false;
                            }
                            const int parts = (int) std::max<size_t>(1, std::min<size_t>(n >> 20, ExpertSlices::kWays));
                            std::atomic<bool> failed{false};
                            auto* into = static_cast<uint8_t*>(ring_buf.stage[ring]);
                            s.pool->run(parts, [&](int wi) {
                                const size_t lo = n * size_t(wi) / size_t(parts);
                                const size_t hi = n * size_t(wi + 1) / size_t(parts);
                                if (hi <= lo || failed.load()) return;
                                if (!file.pread_at(tk.src0 + off + lo, into + lo, hi - lo))
                                    failed.store(true);
                            });
                            if (failed.load()) { err = "GPU expert unified startup read failed"; return false; }
                            if (cudaMemcpyAsync(dst0 + off, into, n, cudaMemcpyHostToDevice, s.copy) != cudaSuccess ||
                                cudaEventRecord(ring_buf.done[ring], s.copy) != cudaSuccess) {
                                err = "GPU expert unified startup H2D failed"; return false;
                            }
                            ring_buf.in_flight[ring] = true;
                            ring = (ring + 1) % kStartupRing;
                            off += n;
                        }
                    } else {
                        const int chunk_exp = std::max(1, (int)(chunk_bytes / tk.per));
                        for (int e0 = 0; e0 < n_gpu; e0 += chunk_exp) {
                            const int count = std::min(chunk_exp, n_gpu - e0);
                            const size_t n = size_t(count) * tk.per;
                            if (ring_buf.in_flight[ring] && cudaEventSynchronize(ring_buf.done[ring]) != cudaSuccess) {
                                err = "GPU expert unified startup sync failed"; return false;
                            }
                            const int parts = (int) std::max<size_t>(1, std::min<size_t>(n >> 20, ExpertSlices::kWays));
                            std::atomic<bool> failed{false};
                            auto* into = static_cast<uint8_t*>(ring_buf.stage[ring]);
                            const uint64_t chunk_src = tk.src0 + uint64_t(e0) * tk.per;
                            s.pool->run(parts, [&](int wi) {
                                const size_t lo = n * size_t(wi) / size_t(parts);
                                const size_t hi = n * size_t(wi + 1) / size_t(parts);
                                if (hi <= lo || failed.load()) return;
                                if (!file.pread_at(chunk_src + lo, into + lo, hi - lo))
                                    failed.store(true);
                            });
                            if (failed.load()) { err = "GPU expert unified startup read failed"; return false; }
                            if (cudaMemcpy2DAsync(dst0 + size_t(e0) * q.stride_r[tk.r], q.stride_r[tk.r],
                                                  into, tk.per, tk.per, size_t(count),
                                                  cudaMemcpyHostToDevice, s.copy) != cudaSuccess ||
                                cudaEventRecord(ring_buf.done[ring], s.copy) != cudaSuccess) {
                                err = "GPU expert unified startup 2D H2D failed"; return false;
                            }
                            ring_buf.in_flight[ring] = true;
                            ring = (ring + 1) % kStartupRing;
                        }
                    }
                }
                const int n_ram = s.n_expert - n_gpu;
                if (n_ram > 0) {
                    const int parts = std::min(ExpertSlices::kWays, n_ram);
                    std::atomic<bool> failed{false};
                    s.pool->run(parts, [&](int wi) {
                        const int e_lo = n_gpu + n_ram * wi / parts;
                        const int e_hi = n_gpu + n_ram * (wi + 1) / parts;
                        for (int e = e_lo; e < e_hi; ++e) {
                            if (failed.load()) return;
                            const int key = tk.il * s.n_expert + e;
                            if (auto* plane = s.ram_plane(key, tk.r)) {
                                if (!file.pread_at(tk.src0 + uint64_t(e) * tk.per, plane, tk.per)) {
                                    failed.store(true);
                                    return;
                                }
                            }
                        }
                    });
                    if (failed.load()) { err = "RAM expert unified startup read failed"; return false; }
                }
            }
            if (cudaStreamSynchronize(s.copy) != cudaSuccess) {
                err = "initial expert unified upload failed";
                return false;
            }
            ring_buf.stream = nullptr;
            std::fprintf(stderr, "HY4_FLASH_RESIDENT unified_startup=1 chunk_bytes=%zu tensors=%zu\n",
                         chunk_bytes, tasks.size());
            ran_unified = true;
        } else {
            (void) cudaGetLastError();
            std::fill(s.slot_of.begin(), s.slot_of.end(), -1);
            std::fill(s.key_of.begin(), s.key_of.end(), -1);
            std::fill(next.begin(), next.end(), 0);
        }
    }
    if (!ran_unified) {
        size_t uploads = 0;
        for (int il = 0; il < blocks; ++il) {
            const int pi = s.pool_of[il];
            if (pi < 0) continue;
            auto& q = s.pools[pi];
            for (int e = 0; e < gpu_count[il]; ++e) {
                const int key = il*s.n_expert + e, slot = next[pi]++;
                s.slot_of[key] = slot;
                s.key_of[q.g0+slot] = key;
            }
            for (int r = 0; r < 3; ++r) {
                const auto* tensor = file.info(prefixes[il] + roles[r]);
                const size_t per = hy4_tensor_payload_bytes(*tensor) / s.n_expert;
                for (int e = 0; e < s.n_expert; ++e) {
                    const uint64_t from = file.data_start() + tensor->offset + uint64_t(e)*per;
                    const int key = il*s.n_expert + e, slot = s.slot_of[key];
                    if (slot >= 0) {
                        auto* dst = static_cast<uint8_t*>(s.tier.p) + q.plane[r] + size_t(slot)*q.stride_r[r];
                        const size_t bank = uploads++ % 2;
                        auto* buffer = s.exchange + bank * s.slot_bytes;
                        if ((bank == 0 && cudaStreamSynchronize(s.copy) != cudaSuccess) ||
                            !file.pread_at(from, buffer, per) ||
                            cudaMemcpyAsync(dst, buffer, per, cudaMemcpyHostToDevice, s.copy) != cudaSuccess) {
                            err = "GPU expert initialization failed"; return false;
                        }
                    } else if (auto* plane = s.ram_plane(key, r)) {
                        if (!file.pread_at(from, plane, per)) {
                            err = "RAM expert initialization failed"; return false;
                        }
                    }
                }
            }
        }
        if (cudaStreamSynchronize(s.copy) != cudaSuccess) {
            err = "initial expert upload failed";
            return false;
        }
    }
    std::fprintf(stderr, "HY4_FLASH_EXPERT_HOST mode=resident pool_bytes=%zu spare_bytes=%zu\n",
                 ram_bytes + (s.direct_ram_base() ? spare_bytes : 0),
                 s.direct_ram_base() ? spare_bytes : 0);
    std::fprintf(stderr, "HY4_FLASH_RESIDENT gpu_slots=%d gpu_bytes=%zu ram_experts=%d ram_bytes=%zu "
                         "file_experts=0 exchange_bytes=%zu\n", gpu_count_total, s.tier_capacity,
                         ram_count, ram_bytes, 2*s.slot_bytes);
    // ARCH-19a Eager Cold Init for mode=resident (12 GB GPUs): preload dense_arena during model load!
    {
        const char* da_env = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA");
        const bool da_on = (da_env == nullptr || std::atoi(da_env) != 0);
        const char* ei_env = std::getenv("STRATA_HY4_FLASH_EAGER_INIT");
        const bool eager_init_on = (ei_env == nullptr || std::atoi(ei_env) != 0);
        resolve_dense_format_flags(file, opt);
        if (da_on && eager_init_on && !file.dense_arena_ready()) {
            std::string derr;
            if (!prepare_dense_first_all(file, g, res.work->peer.get(), derr)) {
                std::fprintf(stderr, "HY4_FLASH_DENSE_FIRST deferred (%s)\n", derr.c_str());
            }
        }
    }
    return true;
} catch (const std::exception& e) {
    err = e.what(); return false;
}

// Cleanly restore KV cache, indexer, Engram, and any lent prefill expert pool after mid-prefill cancel.
static bool cancel_prefill_restore(const Geometry& g, const ForwardOptions& opt, int original_len,
                                   cudaStream_t stream, std::string& err) {
    if (opt.dfly != nullptr) opt.dfly->valid = false;
    if (opt.dense && opt.dense->work && opt.dense->work->engram)
        opt.dense->work->engram->cancel_all();
    if (stream != nullptr) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaGetLastError();
            err = "prefill cancel: stream synchronization failed";
            return false;
        }
    } else if (strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "prefill cancel: device synchronization failed";
        return false;
    }
    if (opt.cache != nullptr) {
        if (opt.cache->has_rings()) {
            if (!kv_cache_reset(*opt.cache, nullptr)) {
                err = "prefill cancel: SWA ring reset failed";
                return false;
            }
        } else {
            opt.cache->len = original_len;
        }
    }
    if (opt.dense && opt.dense->work && opt.dense->work->idx) {
        auto& idx = *opt.dense->work->idx;
        const int target_len = opt.cache ? opt.cache->len : original_len;
        std::string rerr;
        if (target_len == 0) {
            if (!indexer_force_reset(idx, rerr)) {
                err = "prefill cancel: indexer reset failed: " + rerr;
                return false;
            }
        } else if (!indexer_cache_rewind(idx, target_len)) {
            if (!indexer_force_reset(idx, rerr)) {
                err = "prefill cancel: indexer rewind/reset failed: " + rerr;
                return false;
            }
            if (opt.cache) opt.cache->len = 0;
        }
    }
    if (opt.dense && opt.dense->work) {
        auto& wk = *opt.dense->work;
        wk.auto_prompt_chunk = 0;
        if (wk.borrow_phase == 1) {
            cudaStream_t st = stream;
            cudaStream_t tmp = nullptr;
            if (st == nullptr && cudaStreamCreate(&tmp) == cudaSuccess) st = tmp;
            std::string berr;
            const bool ok = prefill_phase_transition(opt.dense, g, opt, false, 1, st, berr);
            if (tmp != nullptr) cudaStreamDestroy(tmp);
            if (!ok) {
                err = "prefill cancel: expert pool restore failed: " + berr;
                return false;
            }
        }
    }
    return true;
}

// Wave 10 Stage 10B: Superchunk-wide (e.g. 4096-tok) 0-ULP bit-exact MoE helpers.
__global__ void fill_chunk_pos_meta_k(int32_t* __restrict__ d_pos, int32_t* __restrict__ d_len,
                                      int32_t base_pos, int32_t cache_len, int32_t nt) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < nt) d_pos[i] = base_pos + i;
    if (d_len != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        d_len[0] = cache_len;
        d_len[1] = cache_len + nt;
    }
}

__global__ void fill_stagger_nkv_k(int32_t* __restrict__ d_nkv, const int32_t* __restrict__ d_pos,
                                   int nt, int cap) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < nt) {
        const int v = d_pos[i] + 1;
        d_nkv[i] = v < cap ? v : cap;
    }
}
static inline void dequant_engram_row_by_type(int type, const uint8_t* src, int head_dim, float* dst) {
    if (type == 43) dequant_f8_e4m3_row(src, head_dim, dst);
    else if (type == 30) dequant_bf16_row(src, head_dim, dst);
    else if (type == 1) dequant_f16_row(src, head_dim, dst);
    else if (type == 20) dequant_iq4_nl_row(src, head_dim, dst);
    else dequant_q8_0_row(src, head_dim, dst);
}
__device__ __forceinline__ uint32_t engram_ld_sys_acq(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
#else
    return *p;
#endif
}
template <typename V> __device__ __forceinline__ V engram_ld_cv(const void* p) {
#if defined(__CUDA_ARCH__)
    return __ldcv(static_cast<const V*>(p));
#else
    return *static_cast<const volatile V*>(p);
#endif
}
__global__ void engram_wait_stage_k(const EngramMailbox* __restrict__ mb, int slot,
                                    const float* __restrict__ hr, float* __restrict__ dr, int nr,
                                    const float* __restrict__ hv, float* __restrict__ dv, int nv) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        const uint32_t want = engram_ld_sys_acq(&mb->expected); uint32_t e = 0u;
        while (engram_ld_sys_acq(&mb->ready[slot]) < want && (e = engram_ld_sys_acq(&mb->error)) == 0u) STRATA_HY4_NAP(128);
        s_err = e;
    }
    __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    __threadfence_system();
#endif
    if (s_err) return;
    if ((nr & 3) == 0) for (int i = threadIdx.x; i < (nr >> 2); i += blockDim.x) reinterpret_cast<float4*>(dr)[i] = engram_ld_cv<float4>(hr + (i << 2));
    else for (int i = threadIdx.x; i < nr; i += blockDim.x) dr[i] = engram_ld_cv<float>(hr + i);
    for (int i = threadIdx.x; i < nv; i += blockDim.x) dv[i] = engram_ld_cv<float>(hv + i);
}

static bool lm_carve_gpu0_mmq_scratch(Scratch& sc_pool, void*& out_ptr, std::size_t& out_bytes) {
    out_ptr = nullptr;
    out_bytes = 0;
    if (!sc_pool.borrowed_layout) return false;
    char* base = nullptr;
    char* end = nullptr;
    for (int s = Scratch::kProjSc; s < Scratch::kCount; ++s) {
        if (!sc_pool.buf[s].p || sc_pool.cap[s] == 0) continue;
        char* sp = static_cast<char*>(sc_pool.buf[s].p);
        const std::size_t aligned = (sc_pool.cap[s] + 255) & ~std::size_t(255);
        char* se = sp + aligned;
        if (!base || sp < base) base = sp;
        if (!end || se > end) end = se;
    }
    if (!base || !end || end <= base) return false;
    for (int s = 0; s < Scratch::kProjSc; ++s) {
        if (!sc_pool.buf[s].p || sc_pool.cap[s] == 0) continue;
        char* se = static_cast<char*>(sc_pool.buf[s].p) + ((sc_pool.cap[s] + 255) & ~std::size_t(255));
        if (se > base) return false;
    }
    out_ptr = base;
    out_bytes = static_cast<std::size_t>(end - base);
    return true;
}

static void* lm_weight_slot_ptr(const LayerMajorCall& lm, const DenseResidency::Work& wk,
                                int slot, std::size_t& out_cap, int& out_nslots) {
    out_cap = 0;
    out_nslots = 0;
    if (wk.borrowed_layer && wk.borrowed_layer_slot_bytes > 0) {
        out_nslots = (wk.borrowed_layer_bytes >= 2 * wk.borrowed_layer_slot_bytes) ? 2 : 1;
        out_cap = wk.borrowed_layer_slot_bytes;
        if (slot < 0 || slot >= out_nslots) return nullptr;
        return static_cast<char*>(wk.borrowed_layer) + (std::size_t) slot * wk.borrowed_layer_slot_bytes;
    }
    if (lm.owned_n_slots > 0 && lm.owned_slot_bytes > 0) {
        out_nslots = lm.owned_n_slots;
        out_cap = lm.owned_slot_bytes;
        if (slot < 0 || slot >= out_nslots || !lm.owned_slots[slot].p) return nullptr;
        return lm.owned_slots[slot].p;
    }
    return nullptr;
}

static std::size_t lm_max_layer_bytes(Gguf& gg, const Geometry& g, int n_blocks, const PeerExpertTier* peer) {
    std::size_t mx = 0;
    for (int il = 0; il < n_blocks; ++il) {
        if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
        if (peer && peer->has_block(il)) continue;
        const TensorInfo* tg = gg.info(blk(il) + "ffn_gate_exps.weight");
        const TensorInfo* tu = gg.info(blk(il) + "ffn_up_exps.weight");
        const TensorInfo* td = gg.info(blk(il) + "ffn_down_exps.weight");
        if (!tg || !tu || !td) continue;
        const std::size_t lb = hy4_tensor_payload_bytes(*tg) + hy4_tensor_payload_bytes(*tu) + hy4_tensor_payload_bytes(*td);
        if (lb > mx) mx = lb;
    }
    return mx;
}

static std::size_t lm_vram_keep_bytes(const LayerMajorCall& lm, Gguf& gg, const DenseResidency::Work& wk, int n_blocks) {
    std::size_t est_dense = lm.dense_est_bytes;
    if (!wk.warm && !gg.dense_arena_ready()) {
        est_dense = gg.estimate_dense_bytes(
            n_blocks, wk.peer && wk.peer->has_lm_head_tp(), wk.peer && wk.peer->has_attn_tp());
    } else if (wk.warm || gg.dense_arena_ready()) {
        est_dense = 0;
    }
    const std::size_t loaded_b = lm.dense_loaded_bytes ? *lm.dense_loaded_bytes : 0;
    const std::size_t rem_dense = est_dense > loaded_b ? (est_dense - loaded_b) : 0;
    const std::size_t rem_idx = (!wk.idx) ? lm.indexer_reserve_bytes : 0;
    // Temporary prefill weight slots & super-MoE buffers are freed in ~LayerMajorCall() BEFORE dfly.bind()
    // allocates drafter weights (and on Turn 2+ dfly is already accounted for in mem_info free_b),
    // so do NOT subtract lm.draft_reserve_bytes here (unlocks 1.1+ GiB on 16-32 GB GPUs for full-layer Super-MoE!).
    std::size_t tb_keep = 0, fb_keep = 0;
    (void) strata::hy4_flash::own::mem_info(&fb_keep, &tb_keep);
    const std::size_t base_pad = wk.warm ? (std::size_t(256) << 20) : (std::size_t(640) << 20);
    // M2: Enforce Windows free-VRAM floor (960 MiB on 10-12 GB, 1,280 MiB on >=16 GB).
    const std::size_t safety_pad = std::max(base_pad, windows_vram_floor_bytes(tb_keep));
    return rem_dense + rem_idx + safety_pad;
}

static bool lm_ensure_owned_slots(LayerMajorCall& lm, Gguf& gg, DenseResidency::Work& wk,
                                  int n_blocks, std::size_t min_layer_b, std::size_t max_layer_b,
                                  std::size_t extra_keep, bool try_two_slots, std::string& err) {
    if (wk.borrowed_layer) return true;
    auto& slices = wk.slices;
    const std::size_t target_b = std::max(min_layer_b, max_layer_b);
    const std::size_t keep = lm_vram_keep_bytes(lm, gg, wk, n_blocks) + extra_keep;
    const auto pring_bytes = [&]() -> std::size_t {
        std::size_t b = 0;
        if (slices.auto_pring) {
            if (slices.pring.dev != nullptr)
                b += slices.pring.pin_bytes[0] + slices.pring.pin_bytes[1] + slices.pring.pin_bytes[2];
            if (slices.pring_ahead.dev != nullptr)
                b += slices.pring_ahead.pin_bytes[0] + slices.pring_ahead.pin_bytes[1] + slices.pring_ahead.pin_bytes[2];
        }
        return b;
    };
    static const bool lm_async_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_LM_ASYNC");
        return !v || std::atoi(v) != 0;
    }();
    const bool want_two = try_two_slots && lm_async_on && !slices.ssd_active;

    // Upgrade 1 -> 2 slots when spare VRAM permits (for double-buffered async H2D/compute overlap).
    if (lm.owned_n_slots == 1 && lm.owned_slot_bytes >= min_layer_b) {
        if (want_two && lm.owned_slot_bytes >= max_layer_b) {
            std::size_t mfree = 0, mtot = 0;
            if (strata::hy4_flash::own::mem_info(&mfree, &mtot) == cudaSuccess &&
                mfree > keep + lm.owned_slot_bytes) {
                void* p2 = nullptr;
                if (cudaMalloc(&p2, lm.owned_slot_bytes) == cudaSuccess) {
                    lm.owned_slots[1] = Buf{};
                    lm.owned_slots[1].p = p2;
                    lm.owned_slots[1].owns = true;
                    lm.owned_n_slots = 2;
                    lm.max_weight_slots = std::max(lm.max_weight_slots, 2);
                } else {
                    cudaGetLastError();
                }
            }
        }
        return true;
    }
    if (lm.owned_n_slots >= 2 && lm.owned_slot_bytes >= min_layer_b) return true;

    std::size_t mfree = 0, mtot = 0;
    const std::size_t pring_b = pring_bytes();
    const std::size_t cur_owned_b = (std::size_t) lm.owned_n_slots * lm.owned_slot_bytes;
    if (strata::hy4_flash::own::mem_info(&mfree, &mtot) == cudaSuccess && mfree > 0) {
        if (mfree + cur_owned_b + pring_b <= keep + min_layer_b) {
            return false;
        }
    }
    if (slices.auto_pring) {
        slices.prefill_ring_close();
        slices.auto_pring = false;
    }
    lm.join_prefetch();
    if (lm.copy_stream) (void) cudaStreamSynchronize(lm.copy_stream);
    if (lm.compute_stream) (void) cudaStreamSynchronize(lm.compute_stream);
    lm.weights.reset();
    lm.weight_capacity = 0;
    lm.owned_slots[0].reset();
    lm.owned_slots[1].reset();
    lm.owned_slot_bytes = 0;
    lm.owned_n_slots = 0;
    lm.loaded = -1;
    lm.prefetched_layer = -1;
    lm.slot_done_rec[0] = lm.slot_done_rec[1] = false;

    std::size_t alloc_b = min_layer_b;
    if (strata::hy4_flash::own::mem_info(&mfree, &mtot) == cudaSuccess && mfree > keep + target_b) {
        alloc_b = target_b;
    }
    void* p0 = nullptr;
    const auto st0 = cudaMalloc(&p0, alloc_b);
    if (st0 == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        if (alloc_b > min_layer_b) {
            alloc_b = min_layer_b;
            if (cudaMalloc(&p0, alloc_b) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        } else {
            return false;
        }
    } else if (st0 != cudaSuccess) {
        err = std::string("layer-major: expert slot allocation failed: ") + cudaGetErrorString(st0);
        return false;
    }
    lm.owned_slots[0].p = p0;
    lm.owned_slots[0].owns = true;
    lm.owned_slot_bytes = alloc_b;
    lm.owned_n_slots = 1;
    lm.max_weight_slots = std::max(lm.max_weight_slots, 1);

    if (want_two && alloc_b >= max_layer_b &&
        strata::hy4_flash::own::mem_info(&mfree, &mtot) == cudaSuccess &&
        mfree > keep + alloc_b) {
        void* p1 = nullptr;
        if (cudaMalloc(&p1, alloc_b) == cudaSuccess) {
            lm.owned_slots[1].p = p1;
            lm.owned_slots[1].owns = true;
            lm.owned_n_slots = 2;
            lm.max_weight_slots = std::max(lm.max_weight_slots, 2);
        } else {
            cudaGetLastError();
        }
    }
    return true;
}

static void lm_start_prefetch(LayerMajorCall& lm, Gguf& gg, DenseResidency::Work& wk,
                              int n_blocks, int n_expert, int next_il, int target_slot,
                              bool allow_single_slot = false) {
    auto& slices = wk.slices;
    if (lm.stream_experts || slices.complete || slices.ssd_active) return;
    static const bool lm_async_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_LM_ASYNC");
        return !v || std::atoi(v) != 0;
    }();
    if (!lm_async_on) return;
    if (lm.prefetched_layer == next_il) return;
    if (next_il < 0 || next_il >= n_blocks) return;
    if (wk.peer && wk.peer->has_block(next_il)) return;
    std::size_t slot_cap = 0;
    int n_slots = 0;
    void* slot_base = lm_weight_slot_ptr(lm, wk, target_slot, slot_cap, n_slots);
    if (!slot_base || slot_cap == 0 || (!allow_single_slot && n_slots < 2)) return;
    if (slices.exclusive && !slices.pinned_ram) return;
    if (next_il >= (int) slices.pool_of.size() || slices.pool_of[(std::size_t) next_il] < 0) return;
    const TensorInfo* nts[3] = {
        gg.info(blk(next_il) + "ffn_gate_exps.weight"),
        gg.info(blk(next_il) + "ffn_up_exps.weight"),
        gg.info(blk(next_il) + "ffn_down_exps.weight")
    };
    if (!nts[0] || !nts[1] || !nts[2]) return;
    std::size_t nper[3], noff[3], nbytes = 0;
    for (int r = 0; r < 3; ++r) {
        nper[r] = hy4_tensor_payload_bytes(*nts[r]) / n_expert;
        noff[r] = nbytes;
        nbytes += nper[r] * n_expert;
    }
    if (nbytes > slot_cap) return;
    if (!lm.ensure_prefetch_hw()) return;

    struct CopyOp { const void* src; void* dst; std::size_t bytes; bool d2d; bool pinned_src; };
    std::vector<CopyOp> ops;
    ops.reserve(64);
    const auto& npool = slices.pools[(std::size_t) slices.pool_of[(std::size_t) next_il]];
    std::size_t ph2d = 0, pd2d = 0;
    for (int r = 0; r < 3; ++r) {
        for (int e = 0; e < n_expert;) {
            const int slot = slices.slot_of[(std::size_t) next_il * n_expert + e];
            int run = 1;
            while (e + run < n_expert) {
                const int next = slices.slot_of[(std::size_t) next_il * n_expert + e + run];
                if (slot < 0 ? next >= 0 : (next != slot + run || npool.stride_r[r] != nper[r])) break;
                ++run;
            }
            if (slices.exclusive && slot < 0) {
                auto* dst = static_cast<char*>(slot_base) + noff[r] + (std::size_t) e * nper[r];
                for (int j = e; j < e + run; ++j) {
                    const void* rsrc = slices.ram_plane(next_il * n_expert + j, r);
                    if (!rsrc) return;
                    ops.push_back({rsrc, dst, nper[r], false, true});
                    dst += nper[r];
                }
                ph2d += (std::size_t) run * nper[r];
                e += run;
                continue;
            }
            const std::size_t b = (std::size_t) run * nper[r];
            const void* src = slot >= 0
                ? static_cast<const char*>(slices.tier.p) + npool.plane[r] + (std::size_t) slot * npool.stride_r[r]
                : gg.at(gg.data_start() + nts[r]->offset + (std::size_t) e * nper[r], b);
            if (!src) return;
            void* dst = static_cast<char*>(slot_base) + noff[r] + (std::size_t) e * nper[r];
            ops.push_back({src, dst, b, slot >= 0, slot < 0 && gg.is_pinned_ptr(src, b)});
            (slot >= 0 ? pd2d : ph2d) += b;
            e += run;
        }
    }
    lm.join_prefetch();
    lm.prefetched_layer = next_il;
    lm.prefetched_slot = target_slot;
    lm.prefetch_ok = true;
    lm.prefetch_err.clear();
    for (int r = 0; r < 3; ++r) { lm.prefetched_off[r] = noff[r]; lm.prefetched_per[r] = nper[r]; }
    lm.prefetched_h2d = ph2d;
    lm.prefetched_d2d = pd2d;
    auto* copy_pool = slices.pool.get();
    const int dev_id = lm.dev;
    const bool wait_slot = lm.slot_done_rec[target_slot];
    const Gguf* gg_ptr = &gg;
    lm.prefetch_thread = std::thread([&lm, ops = std::move(ops), target_slot, copy_pool, dev_id, wait_slot, gg_ptr]() {
        cudaSetDevice(dev_id);
        if (wait_slot && cudaStreamWaitEvent(lm.copy_stream, lm.slot_done_ev[target_slot], 0) != cudaSuccess) {
            lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: slot wait failed"; return;
        }
        int bi = 0;
        bool in_fl[2] = {false, false};
        for (const auto& op : ops) {
            if (op.d2d) {
                if (cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDeviceToDevice, lm.copy_stream) != cudaSuccess) {
                    lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: D2D failed"; return;
                }
            } else if (op.pinned_src || op.bytes < (1u << 20)) {
                const auto rc = op.pinned_src
                    ? gg_ptr->copy_expert_async(op.dst, op.src, op.bytes, lm.copy_stream)
                    : cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyHostToDevice, lm.copy_stream);
                if (rc != cudaSuccess) {
                    lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: H2D failed"; return;
                }
            } else {
                const auto* sb = static_cast<const char*>(op.src);
                auto* db = static_cast<char*>(op.dst);
                for (std::size_t pos = 0; pos < op.bytes; pos += LayerMajorCall::kPinChunk) {
                    const std::size_t take_b = std::min<std::size_t>(LayerMajorCall::kPinChunk, op.bytes - pos);
                    if (in_fl[bi] && cudaEventSynchronize(lm.pin_ev[bi]) != cudaSuccess) {
                        lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: pin sync failed"; return;
                    }
                    if (copy_pool && take_b >= (2u << 20)) {
                        constexpr int kParts = 8;
                        copy_pool->run(kParts, [&](int part) {
                            const std::size_t lo = take_b * (std::size_t) part / kParts;
                            const std::size_t hi = take_b * (std::size_t) (part + 1) / kParts;
                            if (hi > lo) std::memcpy(static_cast<char*>(lm.pin_buf[bi]) + lo, sb + pos + lo, hi - lo);
                        });
                    } else {
                        std::memcpy(lm.pin_buf[bi], sb + pos, take_b);
                    }
                    if (cudaMemcpyAsync(db + pos, lm.pin_buf[bi], take_b, cudaMemcpyHostToDevice, lm.copy_stream) != cudaSuccess ||
                        cudaEventRecord(lm.pin_ev[bi], lm.copy_stream) != cudaSuccess) {
                        lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: ring H2D failed"; return;
                    }
                    in_fl[bi] = true;
                    bi ^= 1;
                }
            }
        }
        if (cudaEventRecord(lm.ready_ev[target_slot], lm.copy_stream) != cudaSuccess) {
            lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: ready event failed"; return;
        }
        for (int i = 0; i < 2; ++i) {
            if (in_fl[i] && cudaEventSynchronize(lm.pin_ev[i]) != cudaSuccess) {
                lm.prefetch_ok = false; lm.prefetch_err = "layer-major prefetch: pin drain failed"; return;
            }
        }
    });
}

static int lm_pool_layer_quota(ExpertSlices& slices, int il) {
    if (slices.pool_i < 0 || slices.pool_i >= slices.n_pools) return -1;
    const auto& q = slices.pools[slices.pool_i];
    const int permanent = q.permanent_alloc();
    if (permanent <= 0) return 0;
    int layers_in_pool = 0;
    for (int p : slices.pool_of) if (p == slices.pool_i) ++layers_in_pool;
    if (layers_in_pool <= 1) return permanent;
    int already_in_layer = 0;
    if (slices.n_expert > 0) {
        const std::size_t base = (std::size_t)il * (std::size_t)slices.n_expert;
        for (int e = 0; e < slices.n_expert && base + (std::size_t)e < slices.slot_of.size(); ++e)
            if (slices.slot_of[base + (std::size_t)e] >= 0) ++already_in_layer;
    }
    int target = std::max(1, (permanent + layers_in_pool - 1) / layers_in_pool);
    // C6: Entropy-weighted per-layer TierPool quota! Layers with lower routing Shannon entropy
    // (higher Zipf concentration) get proportionally more hot VRAM slots [0.65x..1.50x uniform].
    static const bool entropy_quota_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ENTROPY_QUOTA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (entropy_quota_on && slices.hot_cache && slices.n_expert > 0 && slices.heat.size() > 0) {
        const double max_h = std::log(static_cast<double>(slices.n_expert));
        double sum_meas = 0.0;
        double my_conc = 0.0;
        bool my_measured = false;
        int n_measured = 0;
        for (int bi = 0; bi < (int)slices.pool_of.size(); ++bi) {
            if (slices.pool_of[(std::size_t)bi] != slices.pool_i) continue;
            const std::size_t b0 = (std::size_t)bi * (std::size_t)slices.n_expert;
            if (b0 + (std::size_t)slices.n_expert > slices.heat.size()) continue;
            double tot = 0.0;
            for (int e = 0; e < slices.n_expert; ++e) tot += static_cast<double>(slices.heat.score_f(b0 + (std::size_t)e));
            if (tot > 1e-6) {
                double h = 0.0;
                for (int e = 0; e < slices.n_expert; ++e) {
                    const double p = static_cast<double>(slices.heat.score_f(b0 + (std::size_t)e)) / tot;
                    if (p > 1e-12) h -= p * std::log(p);
                }
                const double conc = std::clamp(1.15 - (max_h > 0.0 ? h / max_h : 0.5), 0.25, 1.0);
                sum_meas += conc;
                ++n_measured;
                if (bi == il) { my_conc = conc; my_measured = true; }
            }
        }
        // Assign mean_conc to unmeasured layers so measured layers are weighted around 1.0x uniform
        // (never deflated by unmeasured layers defaulting to 1.0!).
        if (n_measured >= 4 && my_measured && sum_meas > 1e-6) {
            const double mean_conc = sum_meas / static_cast<double>(n_measured);
            const double ratio = std::clamp(my_conc / mean_conc, 0.75, 1.35);
            target = std::max(1, static_cast<int>(static_cast<double>(target) * ratio + 0.5));
            g_v3_entropy_quota.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return std::max(0, target - already_in_layer);
}

static bool lm_load_layer_weights(LayerMajorCall& lm, Gguf& gg, DenseResidency::Work& wk,
                                  int il, int n_blocks, int n_expert, int expert_dim, int expert_ff,
                                  cudaStream_t stream, std::string& err, bool kick_next_prefetch = true,
                                  bool allow_per_layer_stream = false, bool defer_admit = false) {
    auto& slices = wk.slices;
    if (lm.stream_experts || slices.complete) return false;
    if (lm.streamed_block == il) return false;
    if (!slices.open_block(gg, blk(il), il, expert_dim, expert_ff, stream)) {
        err = "layer-major: cannot open block " + std::to_string(il) + " expert tensors";
        return false;
    }
    if (lm.loaded == il) return true;
    const TensorInfo* ti_ge = gg.info(blk(il) + "ffn_gate_exps.weight");
    const TensorInfo* ti_ue = gg.info(blk(il) + "ffn_up_exps.weight");
    const TensorInfo* ti_de = gg.info(blk(il) + "ffn_down_exps.weight");
    if (!ti_ge || !ti_ue || !ti_de) {
        err = "layer-major: block " + std::to_string(il) + " expert tensors missing";
        return false;
    }
    const std::size_t total_b = hy4_tensor_payload_bytes(*ti_ge) + hy4_tensor_payload_bytes(*ti_ue)
                              + hy4_tensor_payload_bytes(*ti_de);
    if (!wk.borrowed_layer) {
        if (lm.owned_n_slots == 0 || lm.owned_slot_bytes < total_b) {
            std::size_t max_lb = total_b;
            for (int bi = 0; bi < n_blocks; ++bi) {
                if (wk.peer && wk.peer->has_block(bi)) continue;
                const TensorInfo* tg = gg.info(blk(bi) + "ffn_gate_exps.weight");
                const TensorInfo* tu = gg.info(blk(bi) + "ffn_up_exps.weight");
                const TensorInfo* td = gg.info(blk(bi) + "ffn_down_exps.weight");
                if (tg && tu && td) {
                    const std::size_t lb = hy4_tensor_payload_bytes(*tg) + hy4_tensor_payload_bytes(*tu) + hy4_tensor_payload_bytes(*td);
                    if (lb > max_lb) max_lb = lb;
                }
            }
            if (!lm_ensure_owned_slots(lm, gg, wk, n_blocks, total_b, max_lb, 0, /*try_two_slots=*/true, err)) {
                if (!err.empty()) return false;
                if (!allow_per_layer_stream) lm.stream_experts = true;
                lm.streamed_block = il;
                ++lm.streamed_layers;
                return false;
            }
        }
    }
    lm.streamed_block = -1;
    std::size_t per[3], off[3], bytes = 0;
    bool used_prefetch = false;
    {
        std::size_t pf_cap = 0;
        int pf_nslots = 0;
        void* pf_base = lm.prefetched_layer == il
            ? lm_weight_slot_ptr(lm, wk, lm.prefetched_slot, pf_cap, pf_nslots)
            : nullptr;
        if (lm.prefetched_layer == il && pf_base != nullptr && pf_cap > 0) {
            lm.join_prefetch();
            if (!lm.prefetch_ok) { err = lm.prefetch_err; return false; }
            if (cudaStreamWaitEvent(stream, lm.ready_ev[lm.prefetched_slot], 0) != cudaSuccess) {
                err = "layer-major: wait prefetch event failed"; return false;
            }
            lm.active_slot = lm.prefetched_slot;
            lm.prefetched_layer = -1;
            lm.weights = Buf::borrowed(pf_base);
            lm.weight_capacity = pf_cap;
            for (int r = 0; r < 3; ++r) { off[r] = lm.prefetched_off[r]; per[r] = lm.prefetched_per[r]; }
            lm.h2d += lm.prefetched_h2d;
            lm.d2d += lm.prefetched_d2d;
            ++lm.prefetch_hits;
            used_prefetch = true;
        }
    }
    if (!used_prefetch) {
        std::size_t s_cap = 0;
        int s_nslots = 0;
        void* s_base = lm_weight_slot_ptr(lm, wk, 0, s_cap, s_nslots);
        if (s_base != nullptr && s_cap >= total_b) {
            lm.join_prefetch();
            if (lm.prefetched_layer >= 0 && lm.prefetched_slot == 0) {
                if (lm.copy_stream) (void) cudaStreamSynchronize(lm.copy_stream);
                lm.prefetched_layer = -1;
            }
            lm.active_slot = 0;
            lm.weights = Buf::borrowed(s_base);
            lm.weight_capacity = s_cap;
        }
    }
    // Plan 3 S8: skip S4 layer read-ahead on very short turns (< 256 tokens).
    if (!used_prefetch && slices.ssd_active && slices.ssd_store && slices.ssd_store->active() && slices.ssd_prefill &&
        (lm.n_prompt_tokens == 0 || lm.n_prompt_tokens >= 256)) {
        // Plan 3 S4: layer-order Direct-IO SSD prompt read-ahead with double-buffered staging!
        const TensorInfo* ts[3] = {ti_ge, ti_ue, ti_de};
        std::size_t plane_bytes[3] = {};
        for (int r = 0; r < 3; ++r) {
            per[r] = hy4_tensor_payload_bytes(*ts[r]) / n_expert;
            plane_bytes[r] = per[r] * (std::size_t)n_expert;
            off[r] = bytes;
            bytes += plane_bytes[r];
        }
        if (wk.borrowed_layer) {
            const std::size_t cap = wk.borrowed_layer_slot_bytes ? wk.borrowed_layer_slot_bytes : wk.borrowed_layer_bytes;
            if (bytes > cap) { err = "layer-major(S4): borrowed layer buffer is too small"; return false; }
            lm.active_slot = 0;
            lm.weights = Buf::borrowed(wk.borrowed_layer);
            lm.weight_capacity = cap;
        }
        auto kick_ra = [&](int blk_i, int ra_slot) -> bool {
            const auto* ls = slices.ssd_store->layer_spec(blk_i);
            if (!ls) return false;
            const DirectIoFile* fs[3] = {
                slices.ssd_store->file_at(ls->file_idx[0]),
                slices.ssd_store->file_at(ls->file_idx[1]),
                slices.ssd_store->file_at(ls->file_idx[2])
            };
            const DirectIoFile* mfs[3] = {
                slices.ssd_store->mirror_at(ls->file_idx[0]),
                slices.ssd_store->mirror_at(ls->file_idx[1]),
                slices.ssd_store->mirror_at(ls->file_idx[2])
            };
            const std::size_t pbs[3] = {
                ls->stride[0] * (std::size_t)ls->n_expert,
                ls->stride[1] * (std::size_t)ls->n_expert,
                ls->stride[2] * (std::size_t)ls->n_expert
            };
            std::size_t ram_skipped = 0;
            const bool ok_ra = slices.ssd_prefill->start_layer(
                *slices.ssd_store->queue(), ra_slot, blk_i, fs, ls->file_off, pbs,
                slices.ssd_store->has_mirror() ? mfs : nullptr, slices.ssd_store.get(), &ram_skipped);
            if (ram_skipped > 0) g_ssd_prefill_ram_skipped.fetch_add(ram_skipped, std::memory_order_relaxed);
            return ok_ra;
        };
        int cur_ra = -1;
        if (slices.ssd_prefill->block_in_slot(0) == il) cur_ra = 0;
        else if (slices.ssd_prefill->block_in_slot(1) == il) cur_ra = 1;
        else {
            cur_ra = 0;
            if (!kick_ra(il, cur_ra)) cur_ra = -1;
        }
        if (cur_ra >= 0) {
            // Overlap next layer's SSD read-ahead into the alternate buffer while this layer uploads/computes!
            if (kick_next_prefetch && il + 1 < n_blocks && slices.pool_of[il + 1] >= 0) {
                (void)kick_ra(il + 1, cur_ra ^ 1);
            }
            const uint8_t* ra_planes[3] = {};
            if (slices.ssd_prefill->wait_layer(*slices.ssd_store->queue(), cur_ra, ra_planes)) {
                // Save read-ahead buffer pointers for S5 zero-extra-SSD-read RAM admission after layer MoE!
                for (int r = 0; r < 3; ++r) lm.s4_ra_planes[r] = ra_planes[r];
                lm.s4_ra_block = il;
                for (int r = 0; r < 3; ++r) {
                    if (cudaMemcpyAsync(static_cast<char*>(lm.weights.p) + off[r], ra_planes[r], plane_bytes[r],
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = "layer-major(S4): H2D from Direct-IO read-ahead failed"; return false;
                    }
                    lm.h2d += plane_bytes[r];
                }
                used_prefetch = true;
            }
        }
    }
    if (!used_prefetch) {
        bytes = 0;
        const TensorInfo* ts[3] = {ti_ge, ti_ue, ti_de};
        for (int r = 0; r < 3; ++r) {
            per[r] = hy4_tensor_payload_bytes(*ts[r]) / n_expert;
            off[r] = bytes;
            bytes += per[r] * n_expert;
        }
        if (wk.borrowed_layer) {
            const std::size_t cap = wk.borrowed_layer_slot_bytes ? wk.borrowed_layer_slot_bytes : wk.borrowed_layer_bytes;
            if (bytes > cap) { err = "layer-major: borrowed layer buffer is too small"; return false; }
            lm.active_slot = 0;
            lm.weights = Buf::borrowed(wk.borrowed_layer);
            lm.weight_capacity = cap;
        }
        if (!lm.weights.p || lm.weight_capacity < bytes) {
            err = "layer-major: weight staging slot missing or too small";
            return false;
        }
        const auto& pool = slices.pools[slices.pool_i];
        for (int r = 0; r < 3; ++r) for (int e = 0; e < n_expert;) {
            const int slot = slices.slot_of[(std::size_t) il * n_expert + e];
            int run = 1;
            while (e + run < n_expert) {
                const int next = slices.slot_of[(std::size_t) il * n_expert + e + run];
                if (slot < 0 ? next >= 0 : (next != slot + run || pool.stride_r[r] != per[r])) break;
                ++run;
            }
            if (slices.exclusive && slot < 0) {
                auto* dst = static_cast<char*>(lm.weights.p) + off[r] + std::size_t(e) * per[r];
                if (slices.pinned_ram) {
                    for (int j = e; j < e + run; ++j) {
                        const void* rsrc = slices.ram_plane(il * n_expert + j, r);
                        if (!rsrc || cudaMemcpyAsync(dst, rsrc, per[r], cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            err = "layer-major: pinned resident expert staging failed"; return false;
                        }
                        dst += per[r];
                    }
                } else {
                    for (int j = e; j < e + run; ++j) {
                        const uint64_t from = gg.data_start() + ts[r]->offset + std::size_t(j) * per[r];
                        if (!slices.read_plane(gg, il * n_expert + j, r, from, slices.exchange, per[r]) ||
                            cudaMemcpyAsync(dst, slices.exchange, per[r], cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            err = "layer-major: resident expert staging failed"; return false;
                        }
                        dst += per[r];
                    }
                }
                lm.h2d += std::size_t(run) * per[r];
                e += run;
                continue;
            }
            const void* src = slot >= 0
                ? static_cast<const char*>(slices.tier.p) + pool.plane[r] + (std::size_t) slot * pool.stride_r[r]
                : gg.at(gg.data_start() + ts[r]->offset + (std::size_t) e * per[r], (std::size_t) run * per[r]);
            void* dst = static_cast<char*>(lm.weights.p) + off[r] + (std::size_t) e * per[r];
            const std::size_t rb = (std::size_t) run * per[r];
            // P0 Bugfix (A1): when slices.ssd_active unmapped expert shards (or !gg.mapped()),
            // gg.at() returns nullptr — fall back to slices.read_plane / pread_at + pinned exchange H2D!
            if (!src && slot < 0) {
                auto* d_ptr = static_cast<char*>(dst);
                for (int j = e; j < e + run; ++j) {
                    const uint64_t from = gg.data_start() + ts[r]->offset + (std::size_t) j * per[r];
                    if (slices.exchange != nullptr &&
                        slices.read_plane(gg, il * n_expert + j, r, from, slices.exchange, per[r])) {
                        if (cudaMemcpyAsync(d_ptr, slices.exchange, per[r], cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                            cudaStreamSynchronize(stream) != cudaSuccess) {
                            err = "layer-major: SSD/pread expert staging H2D failed"; return false;
                        }
                    } else {
                        std::vector<uint8_t> tmp(per[r]);
                        if (!gg.pread_at(from, tmp.data(), per[r]) ||
                            cudaMemcpy(d_ptr, tmp.data(), per[r], cudaMemcpyHostToDevice) != cudaSuccess) {
                            err = "layer-major: expert pread fallback failed"; return false;
                        }
                    }
                    d_ptr += per[r];
                }
                lm.h2d += rb;
                e += run;
                continue;
            }
            if (!src) { err = "layer-major: expert staging null src"; return false; }
            if (slot >= 0) {
                if (cudaMemcpyAsync(dst, src, rb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    err = "layer-major: expert D2D failed"; return false;
                }
            } else if (!gg.is_pinned_ptr(src, rb) && rb >= (1u << 20)) {
                static struct LmPinRing {
                    enum : std::size_t { kBuf = 16u << 20 };
                    void* buf[2] = {nullptr, nullptr};
                    cudaEvent_t ev[2] = {nullptr, nullptr};
                    bool init = false;
                    bool ensure() {
                        if (init) return buf[0] != nullptr;
                        init = true;
                        for (int i = 0; i < 2; ++i) {
                            if (cudaHostAlloc(&buf[i], kBuf, cudaHostAllocDefault) != cudaSuccess ||
                                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                                for (int j = 0; j < 2; ++j) {
                                    if (buf[j]) { cudaFreeHost(buf[j]); buf[j] = nullptr; }
                                    if (ev[j]) { cudaEventDestroy(ev[j]); ev[j] = nullptr; }
                                }
                                return false;
                            }
                        }
                        return true;
                    }
                    ~LmPinRing() {
                        for (int i = 0; i < 2; ++i) {
                            if (ev[i]) cudaEventDestroy(ev[i]);
                            if (buf[i]) cudaFreeHost(buf[i]);
                        }
                    }
                } ring;
                if (ring.ensure()) {
                    const auto* sbytes = static_cast<const char*>(src);
                    auto* dbytes = static_cast<char*>(dst);
                    int bi = 0;
                    bool in_fl[2] = {false, false};
                    for (std::size_t pos = 0; pos < rb; pos += LmPinRing::kBuf) {
                        const std::size_t take_b = std::min<std::size_t>(LmPinRing::kBuf, rb - pos);
                        if (in_fl[bi] && cudaEventSynchronize(ring.ev[bi]) != cudaSuccess) {
                            err = "layer-major: pinned ring sync failed"; return false;
                        }
                        if (slices.pool && take_b >= (2u << 20)) {
                            constexpr int kParts = 8;
                            slices.pool->run(kParts, [&](int p) {
                                const std::size_t lo = take_b * (std::size_t) p / kParts;
                                const std::size_t hi = take_b * (std::size_t) (p + 1) / kParts;
                                if (hi > lo) std::memcpy(static_cast<char*>(ring.buf[bi]) + lo, sbytes + pos + lo, hi - lo);
                            });
                        } else {
                            std::memcpy(ring.buf[bi], sbytes + pos, take_b);
                        }
                        if (cudaMemcpyAsync(dbytes + pos, ring.buf[bi], take_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                            cudaEventRecord(ring.ev[bi], stream) != cudaSuccess) {
                            err = "layer-major: pinned ring H2D failed"; return false;
                        }
                        in_fl[bi] = true;
                        bi ^= 1;
                    }
                    for (int i = 0; i < 2; ++i)
                        if (in_fl[i] && cudaEventSynchronize(ring.ev[i]) != cudaSuccess) {
                            err = "layer-major: pinned ring drain failed"; return false;
                        }
                } else if (gg.copy_expert_async(dst, src, rb, stream) != cudaSuccess) {
                    err = "layer-major: expert staging failed"; return false;
                }
            } else if (gg.copy_expert_async(dst, src, rb, stream) != cudaSuccess) {
                err = "layer-major: expert staging failed"; return false;
            }
            (slot >= 0 ? lm.d2d : lm.h2d) += rb;
            e += run;
        }
    }
    lm.group.gate = static_cast<char*>(lm.weights.p) + off[0]; lm.group.gate_stride = per[0];
    lm.group.up   = static_cast<char*>(lm.weights.p) + off[1]; lm.group.up_stride   = per[1];
    lm.group.down = static_cast<char*>(lm.weights.p) + off[2]; lm.group.down_stride = per[2];
    lm.group.index = nullptr;
    lm.loaded = il;
    if (lm.identity_count != n_expert) {
        lm.identity.reset();
        lm.identity = Buf((std::size_t) n_expert * 4);
        std::vector<int32_t> ident(n_expert);
        for (int e = 0; e < n_expert; ++e) ident[e] = e;
        if (!lm.identity.p || cudaMemcpyAsync(lm.identity.p, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "layer-major: expert identity map failed"; return false;
        }
        lm.identity_count = n_expert;
    }
    ExpertSlices::PrefillRing bank;
    bank.dev = lm.weights.p;
    for (int r = 0; r < 3; ++r) { bank.plane[r] = off[r]; bank.stride_r[r] = per[r]; }
    std::vector<int32_t> all(n_expert);
    for (int e = 0; e < n_expert; ++e) all[e] = e;
    if (slices.hot_cache) {
        std::stable_sort(all.begin(), all.end(), [&](int32_t a, int32_t b) {
            return slices.heat.score((std::size_t) il * (std::size_t) n_expert + (std::size_t) a) >
                   slices.heat.score((std::size_t) il * (std::size_t) n_expert + (std::size_t) b);
        });
    }
    const char* admit = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
    if (!defer_admit && (!admit || std::atoi(admit) != 0)) {
        const int quota = lm_pool_layer_quota(slices, il);
        if (quota != 0)
            slices.prefill_ring_admit(bank, il, all, stream, /*identity_indexed=*/true, quota);
        if (wk.borrow_phase == 1)
            for (int e = 0; e < n_expert; ++e) wk.borrowed_observed[(std::size_t) il * n_expert + e] = 1;
    }
    if (kick_next_prefetch) lm_start_prefetch(lm, gg, wk, n_blocks, n_expert, il + 1, lm.active_slot ^ 1);
    return true;
}

static bool lm_run_super_moe_pass3(LayerMajorCall& lm, Gguf& gg, DenseResidency* res,
                                   const Geometry& g, int il, int buf_idx,
                                   std::size_t b0, std::size_t bN, int chunk,
                                   std::string& err) {
    MatLayerScope mat_layer_scope(il);
    auto& wk = *res->work;
    auto& sc_pool = wk.sc;
    cudaStream_t stream = lm.compute_stream;
    cudaStream_t prev_sc = sc_pool.active_stream;
    sc_pool.active_stream = stream;
    struct ScRestore { Scratch& sc; cudaStream_t prev; ~ScRestore() { sc.active_stream = prev; } } scr{sc_pool, prev_sc};
    const int n_embd = g.hidden_dim, hc = g.hc_mult;
    const std::size_t width = (std::size_t) n_embd * (std::size_t) hc;
    const float rms_eps = g.rms_norm_eps;
    DenseResidency::Slot* rs = res->slots[(std::size_t) il];
    std::size_t* budget = &res->bytes;
    W ru = take(gg, rs, budget, blk(il) + "ffn_routed_up.weight");
    W pfn = take(gg, rs, budget, blk(il) + "post_ffw_norm.weight");
    if (!ru.p || !pfn.p) {
        err = "super-moe pass3: missing routed_up or post_ffw_norm at block " + std::to_string(il);
        return false;
    }
    const int expert_dim = g.expert_dim > 0 ? g.expert_dim : (int) ru.dim(0);
    LatentMoeWeights mw{};
    mw.routed_up = ru.p;
    mw.routed_up_type = ru.type;
    mw.post_norm = pfn.as<float>();

    std::int64_t heads = 0;
    for (const LayerSpec& ls : g.layers) heads = std::max<std::int64_t>(heads, ls.n_heads);
    const std::int64_t widest = std::max<std::int64_t>({(std::int64_t) n_embd * hc,
                                                        (std::int64_t) g.q_lora_rank,
                                                        (std::int64_t) g.v_head_dim * heads,
                                                        (std::int64_t) g.dense_ff});
    const std::int64_t welems =
        std::max<std::int64_t>((std::int64_t) g.dense_ff * n_embd,
                               (std::int64_t) g.q_lora_rank * g.qk_head_dim * heads);

    auto& mb = lm.moe_buf[buf_idx];
    for (std::size_t off = 0; off < bN; off += (std::size_t) chunk) {
        const int n = (int) std::min((std::size_t) chunk, bN - off);
        MatCtx* mc = nullptr;
        if (n > gemm_t()) {
            std::string merr;
            mc = mat_ctx(n, widest, welems, stream, merr);
            if (mc) mat_pass_begin(mc);
        }
        S ffn_out = sc_pool.get(Scratch::kFfnOut, (std::size_t) n_embd * (std::size_t) n * sizeof(float));
        S next_st = sc_pool.get(Scratch::kNext, width * (std::size_t) n * sizeof(float));
        S q8_sc   = sc_pool.get(Scratch::kCurQ8, own::act_size(expert_dim, n));
        if (!ffn_out.p || !next_st.p || !q8_sc.p) {
            err = "super-moe pass3: scratch allocation failed";
            return false;
        }
        latent_moe_finish(mb.latent.as<float>() + off * (std::size_t) expert_dim,
                          mb.shexp.as<float>() + off * (std::size_t) n_embd,
                          mw, n_embd, expert_dim, n, rms_eps, ffn_out.as<float>(),
                          q8_sc.p, stream, mc);
        const std::size_t st_bytes = width * (std::size_t) n * sizeof(float);
        if (lm.state_device) {
            float* st_ptr = lm.state_storage.as<float>() + (b0 + off) * width;
            hc_post(ffn_out.as<float>(), st_ptr, mb.post.as<float>() + off * (std::size_t) hc,
                    n_embd, hc, n, next_st.as<float>(), stream);
            if (cudaMemcpyAsync(st_ptr, next_st.p, st_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = "super-moe pass3: state store failed";
                return false;
            }
        } else {
            S cur_st = sc_pool.get(Scratch::kState, st_bytes);
            if (!cur_st.p || (!lm.host_state && !lm.host_state_bf16)) {
                err = "super-moe pass3: host state scratch failed";
                return false;
            }
            if (!lm_state_load_to_dev(lm, cur_st.as<float>(), (b0 + off) * width, width * (std::size_t) n, stream)) {
                err = "super-moe pass3: host state H2D failed";
                return false;
            }
            hc_post(ffn_out.as<float>(), cur_st.as<float>(), mb.post.as<float>() + off * (std::size_t) hc,
                    n_embd, hc, n, next_st.as<float>(), stream);
            if (!lm_state_store_from_dev(lm, next_st.as<float>(), (b0 + off) * width, width * (std::size_t) n, stream)) {
                err = "super-moe pass3: host state D2H failed";
                return false;
            }
        }
    }
    return true;
}

static bool forward_prefill_impl(const std::string& gguf_path, const Geometry& g, const std::string& pack_dir,
                     const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err,
                     const ForwardOptions& opt) try {
    // A capture is only ever valid after a pass that finished; every early return below leaves it false.
    if (opt.dfly != nullptr) opt.dfly->valid = false;
    // #521 P0 Vision OOM safety net: opt.picture bypasses layer-major prefill, so never allow a
    // monolithic >512-token activation arena pass on a picture prompt; chunk cleanly at <= 512 tokens.
    if (opt.picture != nullptr && !g_layer_major && tokens.size() > 512 && opt.cache != nullptr &&
        (!opt.want_logits || opt.logits_last_only)) {
        const int pic_chunk = std::min(prefill_compute_chunk(), 512);
        const int original = opt.cache->len;
        std::vector<int32_t> pic_hist;
        if (opt.history == nullptr || opt.history->size() < (std::size_t) original + tokens.size()) {
            if (original > 0) {
                if (opt.history == nullptr || opt.history->size() < (std::size_t) original) {
                    err = "vision prefill chunking: cached prefix requires token history";
                    logits_out.clear();
                    return false;
                }
                pic_hist.assign(opt.history->begin(), opt.history->begin() + original);
            }
            pic_hist.insert(pic_hist.end(), tokens.begin(), tokens.end());
        }
        for (std::size_t at = 0; at < tokens.size(); at += (std::size_t) pic_chunk) {
            if (opt.cancel && opt.cancel()) {
                if (opt.cancelled_out) *opt.cancelled_out = true;
                opt.cache->len = original;
                err = "prefill cancelled";
                logits_out.clear();
                return false;
            }
            const std::size_t n = std::min((std::size_t) pic_chunk, tokens.size() - at);
            const bool is_last = (at + n == tokens.size());
            std::vector<int32_t> part(tokens.begin() + (std::ptrdiff_t) at,
                                      tokens.begin() + (std::ptrdiff_t) (at + n));
            ForwardOptions co = opt;
            if (!pic_hist.empty()) co.history = &pic_hist;
            co.want_logits = is_last ? opt.want_logits : false;
            co.logits_last_only = is_last ? (opt.logits_last_only || n > (std::size_t) kGemmT) : true;
            co.dfly = is_last ? opt.dfly : nullptr;
            co.hidden_out = nullptr;
            if (opt.hidden_out != nullptr) {
                if (opt.hidden_all_rows) co.hidden_out = opt.hidden_out + at * (std::size_t) g.hidden_dim;
                else if (is_last) co.hidden_out = opt.hidden_out;
            }
            std::vector<float> sub_logits;
            if (!forward_prefill_impl(gguf_path, g, pack_dir, part, is_last ? logits_out : sub_logits, err, co)) {
                opt.cache->len = original;
                logits_out.clear();
                return false;
            }
        }
        return true;
    }
    const bool loan_active = opt.dense && opt.dense->work && opt.dense->work->borrow_phase == 1;
    const bool borrow_len_ok = loan_active || (g_layer_major && g_layer_major->borrow_eligible) ||
                               tokens.size() >= (std::size_t) prefill_borrow_min_tokens();
    const bool allow_borrow = prefill_borrow_on() && !opt.resident_experts && borrow_len_ok;
    const bool lm_eligible = !opt.exact_columns && !opt.picture && opt.cache && opt.dense &&
                             (!opt.want_logits || opt.logits_last_only) &&
                             !opt.on_block && !opt.teacher_state && !opt.on_routing && !opt.poison_scratch;
    const bool lm_env_set = std::getenv("STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR") != nullptr;
    const bool lm_partial_tier = !lm_env_set && opt.dense && opt.dense->work &&
                                 opt.dense->work->slices.slot_bytes > 0 &&
                                 !opt.dense->work->slices.complete &&
                                 !opt.dense->work->slices.pools_full;
    const bool lm_use = layer_major_on() || lm_partial_tier;
    // Plan 3 S8: under S1/S4 SSD store, keep reading only needed single experts for short turns:
    // extend threshold to ~1,500 tokens on 16 GB class cards (<= 18 GiB), and >= chunk (512/1024/2048) on larger cards.
    std::size_t lm_min_tokens = (std::size_t) std::min(prefill_compute_chunk(), 512);
    if (g_ssd_store_active.load(std::memory_order_relaxed)) {
        std::size_t s8_free = 0, s8_total = 0;
        if (strata::hy4_flash::own::mem_info(&s8_free, &s8_total) == cudaSuccess &&
            s8_total > 0 && s8_total <= (std::size_t(18) << 30)) {
            lm_min_tokens = 1500;
        } else {
            lm_min_tokens = (std::size_t) std::max(prefill_compute_chunk(), 512);
        }
    }
    if(lm_eligible && lm_use && !opt.wide_verify && (!auto_chunk_on() || g_auto_dispatch) && !g_layer_major && (tokens.size()>lm_min_tokens || (allow_borrow && tokens.size()>(std::size_t)kGemmT))){
        if(!opt.cache || !opt.dense || (opt.want_logits && !opt.logits_last_only) || opt.on_block || opt.teacher_state || opt.on_routing || opt.poison_scratch){
            err="layer-major requires cached last-row inference without diagnostic hooks";return false;
        }
        const int nb=(int)g.layers.size()-g.n_mtp_blocks;
        int chunk=prefill_compute_chunk();
        const int original=opt.cache->len;const std::size_t width=(std::size_t)g.hidden_dim*g.hc_mult;
        if(original<0 || (original>0 && (!opt.history || opt.history->size()<(std::size_t)original))){
            err="layer-major: the cached prefix needs its token history";return false;}
        if((std::size_t)original+tokens.size()>(std::size_t)opt.cache->max_tokens){
            err="layer-major: prompt exceeds the reserved KV context";return false;}
        if(opt.dense->work && opt.dense->work->idx && !indexer_cache_rewind(*opt.dense->work->idx,original)){
            err="layer-major: indexer cannot rewind to the requested prefix";return false;}
        // Release any temporary auto-opened prefill ring from a prior short pass so layer-major
        // gets full VRAM for whole-layer weights, ping-pong staging, and device state.
        if (opt.dense->work && opt.dense->work->slices.auto_pring) {
            opt.dense->work->slices.prefill_ring_close();
            opt.dense->work->slices.auto_pring = false;
        }
        std::vector<int32_t> history;
        if(original>0)history.assign(opt.history->begin(),opt.history->begin()+original);
        history.insert(history.end(),tokens.begin(),tokens.end());
        LayerMajorCall lm;
        lm.n_prompt_tokens = tokens.size();
        lm.borrow_eligible=allow_borrow;
        lm.state_bytes=width*tokens.size()*sizeof(float);
        // Temporary prefill chunk/state buffers are freed before forward_prefill_impl returns
        // (before dfly.bind() or after dfly is already accounted for in mem_info), so do NOT
        // include opt.draft_vram_reserve in unloaded_bytes here (prevents 1.1+ GiB double-counting
        // that crippled chunk size & device_state on 16-32 GB GPUs under DFly2.1).
        std::size_t unloaded_bytes = 0;
        lm.draft_reserve_bytes = opt.draft_vram_reserve;
        lm.dense_loaded_bytes = opt.dense ? &opt.dense->bytes : nullptr;
        {
            const char* idx_env_lm = std::getenv("STRATA_HY4_FLASH_INDEXER");
            const bool idx_on_lm = idx_env_lm == nullptr || std::atoi(idx_env_lm) != 0;
            if (idx_on_lm && g.idx_kpool > 0 && opt.cache != nullptr &&
                (!opt.dense || !opt.dense->work || !opt.dense->work->idx)) {
                int n_sp = 0;
                for (int bi = 0; bi < nb; ++bi)
                    if (g.layers[(std::size_t) bi].attention != Attention::Sliding) ++n_sp;
                lm.indexer_reserve_bytes = indexer_cache_bytes(n_sp, g.idx_key_dim, g.idx_kpool, opt.cache->max_tokens);
                unloaded_bytes += lm.indexer_reserve_bytes;
            }
        }
        if (opt.dense && (!opt.dense->work || !opt.dense->work->warm)) {
            if (opt.dense->file && !opt.dense->file->gg.dense_arena_ready()) {
                const PeerExpertTier* p_est = opt.dense->work ? opt.dense->work->peer.get() : nullptr;
                const std::size_t est = opt.dense->file->gg.estimate_dense_bytes(
                    nb, p_est && p_est->has_lm_head_tp(), p_est && p_est->has_attn_tp());
                lm.dense_est_bytes = est;
                if (est > opt.dense->bytes) unloaded_bytes += est - opt.dense->bytes;
            } else if (!opt.dense->file) {
                // Conservative fallback before opt.dense->file is opened (GSQ-RCO/Q3_K_S dense trunk + margin).
                lm.dense_est_bytes = std::size_t(7) << 30;
                unloaded_bytes += std::size_t(7) << 30;
            }
        }
        // P1 + P4: Ensure expert pool is open BEFORE choosing prompt chunk & state location!
        if (opt.dense && opt.dense->work && opt.dense->file &&
            opt.dense->work->slices.slot_bytes == 0 && opt.expert_vram_bytes > 0) {
            resolve_dense_format_flags(opt.dense->file->gg, opt);
            open_expert_tier(opt.dense->work->slices, opt.dense->file->gg, g, opt, opt.dense->work->peer.get());
        }
        // Step down default chunk automatically when live VRAM is tight (e.g. 11-12 GB + DFly2.1 at 128K
        // or Q4_K_M at 64K-128K) so zero-env-var prefill never OOMs.
        // P4: Count our own reusable persistent scratch (`wk.sc.owned_bytes()`) as available so Turn 2+
        // never downgrades chunk size (e.g. 1024 -> 256) simply because Turn 1 already allocated scratch!
        if (g_auto_chunk <= 0 && std::getenv("STRATA_HY4_FLASH_PREFILL_CHUNK") == nullptr) {
            std::size_t fb = 0, tb = 0;
            if (strata::hy4_flash::own::mem_info(&fb, &tb) == cudaSuccess && tb > 0) {
                const std::size_t own_sc = (opt.dense && opt.dense->work) ? opt.dense->work->sc.owned_bytes() : 0u;
                const std::size_t win_floor = windows_vram_floor_bytes(tb);
                const std::size_t fb_eff = fb + own_sc;
                const std::size_t eff = fb_eff > (unloaded_bytes + win_floor) ? (fb_eff - unloaded_bytes - win_floor) : 0;
                if (tb <= (std::size_t(13) << 30)) {
                    // P7: Drop unconditional chunk=128 at >64K on 12 GB when live headroom safely fits 256!
                    if (opt.cache && opt.cache->max_tokens > 65536) {
                        if (chunk > 256 && eff < (std::size_t(2200) << 20)) chunk = 256;
                        if (chunk > 128 && eff < (std::size_t(1500) << 20)) chunk = 128;
                    } else if (chunk > 128 &&
                               ((opt.cache && opt.cache->max_tokens > 16384 && eff < (std::size_t(1350) << 20)) ||
                                eff < (std::size_t(1050) << 20))) {
                        chunk = 128;
                    }
                } else {
                    if (chunk > 1024 && eff < (std::size_t(5600) << 20)) chunk = 1024;
                    if (chunk > 512 && eff < (std::size_t(3600) << 20)) chunk = 512;
                    if (chunk > 256 && eff < (std::size_t(1800) << 20)) chunk = 256;
                }
            }
        }
        struct AutoPringScope {
            DenseResidency* d;
            ~AutoPringScope() {
                if (d && d->work && d->work->slices.auto_pring) {
                    d->work->slices.prefill_ring_close();
                    d->work->slices.auto_pring = false;
                }
            }
        } auto_pring_scope{opt.dense};
        std::size_t lm_layer_bytes = 0;
        if (opt.dense && opt.dense->work &&
            !opt.dense->work->slices.complete && !opt.dense->work->slices.pools_full &&
            opt.dense->work->slices.n_expert > 0) {
            lm_layer_bytes = opt.dense->work->slices.slot_bytes * (std::size_t) opt.dense->work->slices.n_expert;
        }
        const std::size_t own_sc_lm = (opt.dense && opt.dense->work) ? opt.dense->work->sc.owned_bytes() : 0u;
        lm.state_device=layer_major_state_device(lm.state_bytes, unloaded_bytes, lm_layer_bytes, own_sc_lm);
        // Plan 3 S8: on <= 18 GiB cards under Direct-IO SSD store, short turns (<= 1,536 tokens)
        // bypass whole-layer 2.2 GB/layer read-ahead and fetch only touched experts via S4 v2 read_group!
        if (opt.dense && opt.dense->work && opt.dense->work->slices.ssd_active && tokens.size() <= 1536) {
            std::size_t fb8 = 0, tb8 = 0;
            if (strata::hy4_flash::own::mem_info(&fb8, &tb8) == cudaSuccess && tb8 > 0 && tb8 <= (std::size_t(18) << 30)) {
                lm.stream_experts = true;
            }
        }
        // C2/ARCH-2: BF16 lm.host_state halves pinned host RAM & PCIe activation traffic (48 -> 24 KiB/tok).
        const ArchTuning at_lm_st = detect_arch_tuning(own::engine_device());
        const bool want_bf16_host_state = [&]() {
            if (const char* v = std::getenv("STRATA_HY4_FLASH_BF16_LM_STATE")) return std::atoi(v) != 0;
            return at_lm_st.bf16_layer_major_state;
        }();
        bool host_state_alloc_ok = lm.state_device;
        if (!lm.state_device) {
            if (want_bf16_host_state) {
                const std::size_t bf16_bytes = width * tokens.size() * sizeof(uint16_t);
                if (cudaHostAlloc((void**)&lm.host_state_bf16, bf16_bytes,
                                  strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess) {
                    lm.host_state_is_bf16 = true;
                    host_state_alloc_ok = true;
                    g_v3_bf16_lm_saved_mib.fetch_add((lm.state_bytes - bf16_bytes) >> 20, std::memory_order_relaxed);
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (!host_state_alloc_ok &&
                cudaHostAlloc((void**)&lm.host_state, lm.state_bytes,
                              strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess) {
                host_state_alloc_ok = true;
            }
        }
        // Plan 3 S4 OOM superchunk shrink fallback: if pinned host activation state allocation fails
        // for a large superchunk, split the superchunk in half (aligned to kpool) and run sequentially!
        if (!host_state_alloc_ok) {
            (void) cudaGetLastError();
            const std::size_t kpool_a = (std::size_t) std::max(1, g.idx_kpool);
            const std::size_t half = ((tokens.size() / 2) / kpool_a) * kpool_a;
            if (half >= (std::size_t) std::max(64, chunk) && half < tokens.size()) {
                std::fprintf(stderr, "HY4_FLASH_S4_OOM_SHRINK splitting superchunk %zu -> %zu + %zu tokens\n",
                             tokens.size(), half, tokens.size() - half);
                const std::vector<int32_t> p1(tokens.begin(), tokens.begin() + (std::ptrdiff_t) half);
                const std::vector<int32_t> p2(tokens.begin() + (std::ptrdiff_t) half, tokens.end());
                ForwardOptions o1 = opt;
                o1.want_logits = false;
                o1.dfly = nullptr;
                o1.history = &history;
                if (!forward_prefill_impl(gguf_path, g, pack_dir, p1, logits_out, err, o1)) return false;
                ForwardOptions o2 = opt;
                o2.history = &history;
                return forward_prefill_impl(gguf_path, g, pack_dir, p2, logits_out, err, o2);
            }
            err = "layer-major: host activation buffer allocation failed";
            return false;
        }
        struct Scope { ~Scope() { g_layer_major = nullptr; } } scope;
        {
            int prio_lo = 0, prio_hi = 0;
            if (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) != cudaSuccess ||
                cudaStreamCreateWithPriority(&lm.compute_stream, cudaStreamNonBlocking, prio_hi) != cudaSuccess) {
                if (cudaStreamCreate(&lm.compute_stream) != cudaSuccess) lm.compute_stream = nullptr;
            }
        }
        g_layer_major=&lm;logits_out.clear();
        const auto began=std::chrono::steady_clock::now();
        static const int super_moe_tok = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_SUPER_MOE");
            const int def_cap = detect_arch_tuning(own::engine_device()).super_moe_max_tok;
            if (!v) return def_cap;
            const int n = std::atoi(v);
            if (n <= 0) return 0;
            return n == 1 ? def_cap : std::min(n, 32768);
        }();
        static const bool peer_overlap_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_OVERLAP");
            return !v || std::atoi(v) != 0;
        }();
        static const bool peer_stream_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_STREAM_MOE");
            return !v || std::atoi(v) != 0;
        }();
        const bool skip_all_final_ffn = (!opt.want_logits && !opt.hidden_out && !opt.hidden_all_rows &&
                                         !opt.dfly && !opt.on_block && !opt.teacher_state &&
                                         !opt.on_routing && !opt.picture);
        bool peer_pipe_attempted = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // ARCH-19a: Zero-env 1-Pass 8K (4K-16K) Layer-Major Superchunk + Dual-Stream Attention-Overlapped
        // Cold-Expert Slab H2D Pipeline for partial-VRAM discrete GPUs (12-48 GB, 0 B expert_d2d, 1x cold H2D!).
        static const bool lm8k_pipe_env_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_LM8K_PIPE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        bool lm8k_active = false;
        bool lm8k_was_used = false;
        lm8k::LayerMajor8kPlan lm8k_plan{};
        lm8k::LayerMajor8kPipe lm8k_pipe;
        int lm8k_sc_tok = 0;
        void* lm8k_mmq_ptr = nullptr;
        std::size_t lm8k_mmq_bytes = 0;
        std::vector<lm8k::LayerExpertDesc> lm8k_descs;
        std::vector<std::array<std::vector<const void*>, 3>> lm8k_tier_ptrs;
        std::vector<std::array<std::vector<const void*>, 3>> lm8k_host_ptrs;
        std::vector<std::array<int, 3>> lm8k_wt_types;
        lm8k::CopyAsyncFn lm8k_copy_cb;
        std::size_t lm8k_super_end = tokens.size();
        if ((lm8k_super_end % (std::size_t)chunk) == 1) lm8k_super_end -= 1;

        // Ensure FP32 device state (when chosen) is allocated BEFORE lm8k planning so lm8k sees live VRAM!
        if (lm.state_device && !lm.state_storage.p) {
            lm.state_storage = Buf(lm.state_bytes);
            if (!lm.state_storage.p) {
                (void) cudaGetLastError();
                lm.state_device = false;
                if (!lm.host_state &&
                    cudaHostAlloc((void**)&lm.host_state, lm.state_bytes,
                                  strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
            }
        }
        const bool lm8k_state_ok = (lm.state_device && lm.state_storage.p) ||
                                   (!lm.state_device && lm.host_state != nullptr && !lm.host_state_is_bf16);
        const bool lm8k_host_ok = opt.dense && opt.dense->work &&
            (!opt.dense->work->slices.exclusive || opt.dense->work->slices.pinned_ram != nullptr);
        if (lm8k_pipe_env_on && lm8k_state_ok && lm8k_host_ok && lm.compute_stream != nullptr &&
            lm8k_super_end >= 2048 && lm8k_super_end > (std::size_t)chunk &&
            opt.dense && opt.dense->work && opt.dense->file &&
            !opt.dense->work->peer && !opt.dense->work->slices.complete &&
            !opt.dense->work->slices.pools_full && !opt.dense->work->slices.ssd_active &&
            opt.dense->work->slices.tier.p != nullptr &&
            !opt.on_block && !opt.teacher_state && !opt.on_routing && !opt.poison_scratch && !opt.picture) {
            auto& wk_8k = *opt.dense->work;
            auto& gg_8k = opt.dense->file->gg;
            auto& sl_8k = wk_8k.slices;
            const int E = g.n_experts;
            std::size_t fb8 = 0, tb8 = 0;
            if (strata::hy4_flash::own::mem_info(&fb8, &tb8) == cudaSuccess && fb8 > 0) {
                lm8k::LayerMajor8kPlanInput pin{};
                pin.arch = detect_arch_tuning(own::engine_device());
                pin.vram_total_bytes = tb8;
                pin.vram_free_bytes = fb8 + (lm.state_device ? lm.state_bytes : 0u);
                // Reserve explicit headroom for lazy Layer-0/Layer-2 allocations (MatCtx ~180 MiB + sc_pool
                // + sparse indexer + elastic KV growth) on Superchunk 0; only treat scratch as live after a
                // real multi-token prefill chunk (>= 64 tok), NEVER after a 1-token M1 warmup!
                const bool ws_live = wk_8k.prefill_ws_live;
                const std::size_t idx_pad = (!ws_live && opt.cache && opt.cache->max_tokens >= 16384)
                    ? (opt.cache->max_tokens >= 32768 ? (std::size_t(512) << 20) : (std::size_t(320) << 20))
                    : 0u;
                const std::size_t base_ws_pad = ws_live
                    ? ((opt.cache && opt.cache->max_tokens >= 65536) ? (std::size_t(1152) << 20)
                                                                     : (std::size_t(640) << 20))
                    : ((chunk >= 1024) ? (std::size_t(2048) << 20)
                      : (chunk >= 512) ? (std::size_t(896) << 20)
                                       : (std::size_t(640) << 20));
                const std::size_t prefill_ws_pad = base_ws_pad + idx_pad;
                pin.vram_keep_bytes = lm_vram_keep_bytes(lm, gg_8k, wk_8k, nb) + prefill_ws_pad;
                (void) host_available_memory(pin.host_mem);
#ifdef _WIN32
                pin.is_windows = true;
#else
                pin.is_windows = false;
#endif
                pin.n_layers = nb;
                pin.n_moe_layers = nb - 1;
                pin.n_experts = E;
                pin.top_k = g.top_k;
                pin.hidden_dim = g.hidden_dim;
                pin.hc_mult = g.hc_mult;
                pin.expert_dim = g.expert_dim;
                pin.expert_ff = g.expert_ff;
                pin.max_layer_expert_bytes = lm_max_layer_bytes(gg_8k, g, nb, nullptr);
                int total_res = 0, n_moe_cnt = 0;
                for (int bi = 0; bi < nb; ++bi) {
                    if (g.layers[(std::size_t)bi].expert_ordinal < 0) continue;
                    ++n_moe_cnt;
                    for (int e = 0; e < E; ++e)
                        if (sl_8k.slot_of[(std::size_t)bi * (std::size_t)E + (std::size_t)e] >= 0) ++total_res;
                }
                pin.avg_resident_experts_per_layer = n_moe_cnt > 0 ? (total_res / n_moe_cnt) : 0;
                pin.full_resident = false;
                pin.ssd_active = false;
                pin.dense_preloaded = gg_8k.dense_arena_ready();
                pin.n_prompt_tokens = static_cast<int>(lm8k_super_end);
                pin.base_pos = original;
                pin.kv_max_tokens = opt.cache ? opt.cache->max_tokens : 16384;
                pin.swa_window = g.sliding_window;
                pin.idx_top_k = g.idx_top_k;
                pin.has_engram_file = !opt.no_engram;
                lm8k_plan = lm8k::plan_layer_major_8k(pin);

                if (lm8k_plan.use_1pass_pipe && lm8k_plan.superchunk_tokens >= 2048 &&
                    lm8k_plan.superchunk_tokens > chunk) {
                    const int eff_sc = std::min<int>(static_cast<int>(lm8k_super_end), lm8k_plan.superchunk_tokens);
                    const int eff_sb = std::min<int>(eff_sc, lm8k_plan.moe_subbatch_tokens);
                    // Verify all MoE layers 1..nb-2 support fused_moe_v2_mixed & mapped host pointers.
                    bool layers_ok = true;
                    std::size_t max_per_exp = 0;
                    lm8k_descs.assign((std::size_t)nb, lm8k::LayerExpertDesc{});
                    lm8k_tier_ptrs.resize((std::size_t)nb);
                    lm8k_host_ptrs.resize((std::size_t)nb);
                    lm8k_wt_types.assign((std::size_t)nb, {0, 0, 0});
                    for (int bi = 0; bi < nb; ++bi) {
                        lm8k_descs[(std::size_t)bi].layer_id = bi;
                        lm8k_descs[(std::size_t)bi].n_experts = E;
                        if (bi == 0 || bi == nb - 1 || g.layers[(std::size_t)bi].expert_ordinal < 0) {
                            lm8k_descs[(std::size_t)bi].is_moe = false;
                            continue;
                        }
                        const int pi = (sl_8k.pool_of.size() > (std::size_t)bi) ? sl_8k.pool_of[(std::size_t)bi] : -1;
                        const TensorInfo* ts[3] = {
                            gg_8k.info(blk(bi) + "ffn_gate_exps.weight"),
                            gg_8k.info(blk(bi) + "ffn_up_exps.weight"),
                            gg_8k.info(blk(bi) + "ffn_down_exps.weight")
                        };
                        if (pi < 0 || !ts[0] || !ts[1] || !ts[2] ||
                            !moe_fused_v2_usable((int)ts[0]->type, (int)ts[1]->type, (int)ts[2]->type,
                                                 g.expert_dim, g.expert_ff, eff_sb)) {
                            layers_ok = false;
                            break;
                        }
                        lm8k_wt_types[(std::size_t)bi] = {(int)ts[0]->type, (int)ts[1]->type, (int)ts[2]->type};
                        const auto& pool = sl_8k.pools[pi];
                        std::size_t sum_per = 0;
                        for (int r = 0; r < 3; ++r) {
                            const std::size_t pb = hy4_tensor_payload_bytes(*ts[r]) / (std::size_t)E;
                            lm8k_descs[(std::size_t)bi].per_bytes[r] = pb;
                            sum_per += pb;
                            lm8k_tier_ptrs[(std::size_t)bi][r].assign((std::size_t)E, nullptr);
                            lm8k_host_ptrs[(std::size_t)bi][r].assign((std::size_t)E, nullptr);
                            for (int e = 0; e < E; ++e) {
                                const int sl = sl_8k.slot_of[(std::size_t)bi * (std::size_t)E + (std::size_t)e];
                                if (sl >= 0) {
                                    lm8k_tier_ptrs[(std::size_t)bi][r][(std::size_t)e] =
                                        static_cast<const char*>(sl_8k.tier.p) + pool.plane[r] +
                                        (std::size_t)sl * pool.stride_r[r];
                                } else {
                                    const void* hp = sl_8k.exclusive
                                        ? static_cast<const void*>(sl_8k.ram_plane(bi * E + e, r))
                                        : gg_8k.at(gg_8k.data_start() + ts[r]->offset + (std::size_t)e * pb, pb);
                                    if (!hp) { layers_ok = false; break; }
                                    lm8k_host_ptrs[(std::size_t)bi][r][(std::size_t)e] = hp;
                                }
                            }
                            if (!layers_ok) break;
                            lm8k_descs[(std::size_t)bi].tier_planes[r] = lm8k_tier_ptrs[(std::size_t)bi][r].data();
                            lm8k_descs[(std::size_t)bi].host_planes[r] = lm8k_host_ptrs[(std::size_t)bi][r].data();
                        }
                        if (!layers_ok) break;
                        lm8k_descs[(std::size_t)bi].is_moe = true;
                        max_per_exp = std::max(max_per_exp, sum_per);
                    }
                    if (layers_ok && max_per_exp > 0) {
                        const std::size_t need_sc = latent_moe_fused_v2_scratch_bytes(
                            g.expert_dim, g.expert_ff, E, g.top_k, eff_sb);
                        cudaStream_t prev_s = wk_8k.sc.active_stream;
                        wk_8k.sc.active_stream = lm.compute_stream;
                        S mmq_sc = wk_8k.sc.get(Scratch::kFfnSc, need_sc);
                        wk_8k.sc.active_stream = prev_s;
                        if (mmq_sc.p && lm.ensure_moe_buffers(eff_sc, g.hidden_dim, g.expert_dim, g.top_k, g.hc_mult, 1)) {
                            // Choose largest safe slab ring (512x2 > 512x1 > 256x2 > 256x1 > 128x2 > 96x2 > 64x2 > 64x1):
                            // 512e cuts fused_moe_v2 launches 4x (160 -> 40) while STILL overlapping 100% of PCIe H2D
                            // behind Layer L+1 Attention (~32 ms H2D << ~80-250 ms Attention)!
                            std::size_t fb_live = 0, tb_live = 0;
                            (void) strata::hy4_flash::own::mem_info(&fb_live, &tb_live);
                            const std::size_t live_guard = prefill_ws_pad;
                            const int max_se = std::min(E, std::max(lm8k_plan.slab_experts, 512));
                            const struct { int se; int rd; } slab_cands[] = {
                                {max_se, 2}, {max_se, 1}, {256, 2}, {256, 1},
                                {128, 2}, {96, 2}, {64, 2}, {64, 1}, {32, 1}
                            };
                            int chosen_se = 0;
                            int chosen_rd = 0;
                            for (const auto& sc : slab_cands) {
                                if (sc.se <= 0 || sc.se > E || sc.rd <= 0) continue;
                                const std::size_t ring_b = static_cast<std::size_t>(sc.se) *
                                    static_cast<std::size_t>(sc.rd) * max_per_exp + (16u << 20);
                                if (fb_live > live_guard + ring_b) {
                                    chosen_se = sc.se;
                                    chosen_rd = sc.rd;
                                    break;
                                }
                            }
                            lm8k::LayerMajor8kPipeConfig pcfg{};
                            pcfg.n_experts = E;
                            pcfg.superchunk_tokens = eff_sc;
                            pcfg.moe_subbatch_tokens = eff_sb;
                            pcfg.state_width_floats = static_cast<int>(width);
                            pcfg.state_loc = lm.state_device ? lm8k::StateLocation::DeviceFp32
                                                             : lm8k::StateLocation::HostPinnedFp32;
                            pcfg.slab_experts = chosen_se;
                            pcfg.ring_depth = chosen_rd;
                            pcfg.max_expert_blob_bytes = max_per_exp;
                            pcfg.external_compute_stream = lm.compute_stream;
                            pcfg.allocate_state_store = false;
                            std::string perr;
                            if (chosen_se > 0) {
                                if (!lm8k_pipe.init(pcfg, perr) && pcfg.slab_experts > 64) {
                                    pcfg.slab_experts = 64;
                                    pcfg.ring_depth = 2;
                                    if (!lm8k_pipe.init(pcfg, perr)) {
                                        pcfg.ring_depth = 1;
                                        (void) lm8k_pipe.init(pcfg, perr);
                                    }
                                }
                            }
                            if (lm8k_pipe.initialized()) {
                                lm8k_active = true;
                                lm8k_was_used = true;
                                lm8k_plan.slab_experts = pcfg.slab_experts;
                                lm8k_plan.slab_ring_depth = pcfg.ring_depth;
                                lm8k_plan.attn_chunk_tokens = chunk;
                                lm8k_sc_tok = eff_sc;
                                lm8k_mmq_ptr = mmq_sc.p;
                                lm8k_mmq_bytes = need_sc;
                                if (!sl_8k.exclusive) {
                                    lm8k_copy_cb = [&gg_8k](void* dst, const void* src, std::size_t rb, void* cst) -> bool {
                                        return gg_8k.copy_expert_async(dst, src, rb, static_cast<cudaStream_t>(cst)) == cudaSuccess;
                                    };
                                } else {
                                    // Mode=resident pinned_ram is layer-major constant-stride -> leave copy_cb empty
                                    // so lm8k_pipe uses 1x hardware cudaMemcpy2DAsync per slab plane!
                                    lm8k_copy_cb = {};
                                }
                            }
                        }
                    }
                }
            }
        }
#endif
        // P3: Block-ahead AsyncSsd Engram prefetch via EngramPrefetchScheduler across all 4 tables
        // for the entire superchunk BEFORE Layer 0 starts (hides all 4 NVMe reads behind 10 layers each!).
        if (!opt.no_engram && opt.dense && opt.dense->file && opt.dense->work &&
            !opt.dense->file->no_engram && engram_io_mode() == EngramIo::AsyncSsd &&
            tokens.size() > (std::size_t)chunk && !opt.picture) {
            auto& gg_eg = opt.dense->file->gg;
            auto& wk_eg = *opt.dense->work;
            const TensorInfo* tbl_eg = gg_eg.info("per_layer_token_embd.weight");
            if (tbl_eg != nullptr) {
                if (opt.dense->token_map.empty()) {
                    std::string terr;
                    if (!engram_token_map_load_or_gguf(pack_dir, gguf_path, opt.dense->token_map, terr) &&
                        !gg_eg.engram_path().empty()) {
                        (void) engram_token_map_load_or_gguf("", gg_eg.engram_path(), opt.dense->token_map, terr);
                    }
                }
                const int rb_eg = engram_encoding_row_bytes(tbl_eg->type, g.engram_head_dim);
                if (!opt.dense->token_map.empty() && engram_encoding_supported(tbl_eg->type) && rb_eg > 0) {
                    if (!wk_eg.engram) {
                        wk_eg.engram.reset(new EngramRows);
                        std::string e_open;
                        const uint64_t n_trows = tbl_eg->shape.size() > 1 ? tbl_eg->shape[1] : 0;
                        std::string tpath;
                        uint64_t pbase = 0;
                        if (gg_eg.physical(gg_eg.data_start() + tbl_eg->offset,
                                           (std::size_t)hy4_tensor_payload_bytes(*tbl_eg), tpath, pbase) &&
                            wk_eg.engram->open(tpath, pbase, n_trows, (uint32_t)rb_eg, e_open)) {
                            if (wk_eg.slices.ssd_active && wk_eg.slices.ssd_store && wk_eg.slices.ssd_store->active())
                                wk_eg.engram->attach_shared_queue(wk_eg.slices.ssd_store->queue());
                        } else {
                            wk_eg.engram.reset();
                        }
                    }
                    if (wk_eg.engram && wk_eg.engram->is_open()) {
                        std::vector<int> eblks;
                        for (int bi = 0; bi < nb; ++bi)
                            if (g.layers[(std::size_t)bi].engram_table >= 0) eblks.push_back(bi);
                        const EngramSegmentPlan eplan = build_engram_segment_plan(nb, eblks);
                        if (eplan.n_engram_slots > 0) {
                            std::array<std::vector<int64_t>, EngramSegmentPlan::kMaxEngramSlots> s_ids{};
                            bool all_ids_ok = true;
                            const int nt_all = static_cast<int>(tokens.size());
                            std::vector<int32_t> pos_all((std::size_t)nt_all);
                            for (int i = 0; i < nt_all; ++i) pos_all[(std::size_t)i] = original + i;
                            const int64_t n_prev_eg = g.engram_ngram_size - 1;
                            std::vector<int32_t> prev_all((std::size_t)(nt_all * n_prev_eg), 0);
                            for (int i = 0; i < nt_all; ++i) {
                                for (int64_t sp2 = 0; sp2 < n_prev_eg; ++sp2) {
                                    const int64_t abs = (int64_t)original + i - (n_prev_eg - sp2);
                                    if (abs >= 0 && abs < (int64_t)history.size())
                                        prev_all[(std::size_t)(i * n_prev_eg + sp2)] = history[(std::size_t)abs];
                                }
                            }
                            for (int s = 0; s < eplan.n_engram_slots && all_ids_ok; ++s) {
                                const int eb = eplan.engram_blocks[(std::size_t)s];
                                lm.lm_engram_blocks[(std::size_t)s] = eb;
                                const EngramTable& et = g.engram_tables[(std::size_t)g.layers[(std::size_t)eb].engram_table];
                                EngramHashParams hp;
                                hp.ngram_size = g.engram_ngram_size;
                                hp.heads_per_ngram = g.engram_heads_per_ngram;
                                hp.columns = g.engram_heads;
                                hp.pad_token = g.engram_pad_token;
                                hp.multipliers = et.multipliers;
                                hp.primes = et.head_bucket_counts;
                                hp.offsets = et.head_offsets;
                                hp.token_map = opt.dense->token_map.data();
                                hp.token_map_len = (int64_t)opt.dense->token_map.size();
                                std::string herr;
                                if (!engram_row_ids(hp, tokens.data(), pos_all.data(), prev_all.data(), nullptr,
                                                    nt_all, s_ids[(std::size_t)s], lm.lm_engram_valid[(std::size_t)s], herr)) {
                                    all_ids_ok = false;
                                }
                            }
                            if (all_ids_ok) {
                                lm.lm_engram_sched = std::make_unique<EngramPrefetchScheduler>();
                                EngramRows* er_ptr = wk_eg.engram.get();
                                lm.lm_engram_sched->configure(
                                    eplan, (uint32_t)rb_eg,
                                    [er_ptr](int sl, const int64_t* ids, std::size_t n, uint8_t* dst, std::string& e) {
                                        return er_ptr->prefetch_layer(sl, ids, n, dst, e);
                                    },
                                    [er_ptr](int sl, std::string& e) { return er_ptr->wait_layer(sl, e); },
                                    [er_ptr]() { er_ptr->cancel_all(); });
                                std::string kerr;
                                const uint64_t sig = EngramPrefetchScheduler::round_signature(original, tokens.data(), nt_all);
                                if (lm.lm_engram_sched->kick_pre_verify(sig, s_ids, kerr)) {
                                    lm.lm_engram_active = true;
                                    lm.lm_engram_row_bytes = rb_eg;
                                    lm.lm_engram_type = (int)tbl_eg->type;
                                }
                            }
                        }
                    }
                }
            }
        }
        struct MatLayerResetScope { ~MatLayerResetScope() { mat_set_current_layer(-1); } } mat_layer_reset;
        for(int il=0;il<nb;++il){
            mat_set_current_layer(il);
            // P3: If this layer consumes a block-ahead Engram table, wait ONCE for its slot!
            lm.lm_engram_cur_raw = nullptr;
            lm.lm_engram_cur_rows = 0;
            if (lm.lm_engram_active && lm.lm_engram_sched) {
                const auto& eplan = lm.lm_engram_sched->plan();
                for (int seg = 0; seg < eplan.n_segments; ++seg) {
                    if (eplan.segments[(std::size_t)seg].wait_engram_block == il) {
                        std::string werr_eg;
                        if (!lm.lm_engram_sched->wait_for_segment(seg, lm.lm_engram_cur_raw, lm.lm_engram_cur_rows, werr_eg)) {
                            lm.lm_engram_sched->cancel_on_rewind();
                            opt.cache->len = original;
                            logits_out.clear();
                            err = "layer-major Engram block-ahead wait failed: " + werr_eg;
                            return false;
                        }
                        break;
                    }
                }
            }
            // P6: On 12/16 GB --kv-resident when sequence exceeds resident_cells, stage THIS sparse
            // layer's KV once onto GPU VRAM instead of reading pinned host RAM over PCIe on every chunk!
            lm.kv_stage_layer = -1;
            if (opt.cache && opt.cache->resident_streaming && !opt.cache->block_is_ring(il) &&
                g.layers[(std::size_t)il].attention != Attention::Sliding &&
                (original + (int)tokens.size() > opt.cache->resident_cells) &&
                lm.compute_stream != nullptr && !opt.picture) {
                const int need_cells = original + (int)tokens.size();
                const std::size_t lrb = kv_cache_lat_row_bytes(opt.cache->kv_lora, kv_format(*opt.cache), opt.cache->n_rot);
                const std::size_t prb = kv_cache_pe_row_bytes(opt.cache->n_rot, kv_format(*opt.cache));
                const std::size_t need_lat = lrb * (std::size_t)need_cells;
                const std::size_t need_pe = prb * (std::size_t)need_cells;
                if (lm.kv_stage_cap < need_cells) {
                    lm.kv_stage_lat.reset();
                    lm.kv_stage_pe.reset();
                    lm.kv_stage_cap = 0;
                    std::size_t fb_kv = 0, tb_kv = 0;
                    if (strata::hy4_flash::own::mem_info(&fb_kv, &tb_kv) == cudaSuccess &&
                        fb_kv >= need_lat + need_pe + (std::size_t(384) << 20)) {
                        lm.kv_stage_lat = Buf(need_lat);
                        lm.kv_stage_pe = Buf(need_pe);
                        if (lm.kv_stage_lat.p && lm.kv_stage_pe.p) {
                            lm.kv_stage_cap = need_cells;
                        } else {
                            lm.kv_stage_lat.reset();
                            lm.kv_stage_pe.reset();
                        }
                    }
                }
                if (lm.kv_stage_cap >= need_cells && lm.kv_stage_lat.p && lm.kv_stage_pe.p) {
                    bool stg_ok = true;
                    if (original > 0) {
                        const void* h_lat = opt.cache->host_kv_cmpr[(std::size_t)il]
                            ? opt.cache->host_kv_cmpr[(std::size_t)il] : opt.cache->kv_cmpr[(std::size_t)il];
                        const void* h_pe = opt.cache->host_k_pe[(std::size_t)il]
                            ? opt.cache->host_k_pe[(std::size_t)il] : opt.cache->k_pe[(std::size_t)il];
                        if (cudaMemcpyAsync(lm.kv_stage_lat.p, h_lat, lrb * (std::size_t)original,
                                            cudaMemcpyHostToDevice, lm.compute_stream) != cudaSuccess ||
                            cudaMemcpyAsync(lm.kv_stage_pe.p, h_pe, prb * (std::size_t)original,
                                            cudaMemcpyHostToDevice, lm.compute_stream) != cudaSuccess) {
                            (void) cudaGetLastError();
                            stg_ok = false;
                        }
                    }
                    if (stg_ok) {
                        lm.kv_stage_layer = il;
                        lm.kv_stage_stride = need_cells;
                        lm.kv_stage_lat_rb = lrb;
                        lm.kv_stage_pe_rb = prb;
                    }
                }
            }
            // M7: Check cancellation once per layer in long prompts so STOP reacts in <1s instead of 11-33s!
            if (opt.cancel && opt.cancel()) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                if (lm8k_active) {
                    (void) lm8k_pipe.sync_end_of_superchunk();
                    lm8k_pipe.destroy();
                    lm8k_active = false;
                }
#endif
                lm.release_weights();
                std::string cerr;
                if (!cancel_prefill_restore(g, opt, original, lm.compute_stream, cerr)) {
                    err = cerr;
                    logits_out.clear();
                    return false;
                }
                if (opt.cancelled_out) *opt.cancelled_out = true;
                err = "prefill cancelled";
                logits_out.clear();
                return false;
            }
            lm.skip_dead_ffn = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            // Free lm8k slab ring VRAM right before Layer nb-1 (final layer) so Layer nb-1 can allocate
            // a full weight slot cleanly (0 streamed_layers!) instead of falling back to per-chunk streaming!
            if (lm8k_active && il == nb - 1) {
                (void) lm8k_pipe.sync_end_of_superchunk();
                lm8k_pipe.destroy();
                lm8k_active = false;
            }
            // ARCH-19a: At Layer 0 (dense), overlap Layer 1 Cold Slab 0+1 H2D behind ALL of Layer 0 Attention + 13,824 FFN!
            if (lm8k_active && il == 0 && nb > 2 && lm8k_descs[1].is_moe) {
                (void) lm8k_pipe.begin_layer_attention(lm8k_descs[0], &lm8k_descs[1], lm8k_copy_cb);
            }
            // ARCH-19a: 1-Pass 8K (4K-16K) MoE execution with in-place TierPool (0 B D2D) & attention-overlapped cold slabs!
            if (lm8k_active && il >= 1 && il < nb - 1 && lm8k_descs[(std::size_t)il].is_moe) {
                lm.layer = il;
                auto& wk_8k = *opt.dense->work;
                auto& gg_8k = opt.dense->file->gg;
                auto& sl_8k = wk_8k.slices;
                const int E = g.n_experts;
                const int pi = sl_8k.pool_of[(std::size_t)il];
                const auto& wtypes = lm8k_wt_types[(std::size_t)il];
                const lm8k::LayerExpertDesc* next_desc =
                    (il + 1 < nb - 1 && lm8k_descs[(std::size_t)(il + 1)].is_moe)
                        ? &lm8k_descs[(std::size_t)(il + 1)] : nullptr;

                std::vector<int64_t> lm8k_layer_counts((std::size_t)E, 0);
                if (lm.smoe_cnt_cap < E) {
                    lm.smoe_cnt_dev = Buf((std::size_t)E * sizeof(int32_t));
                    if (lm.smoe_cnt_host) { cudaFreeHost(lm.smoe_cnt_host); lm.smoe_cnt_host = nullptr; }
                    if (lm.smoe_cnt_dev.p &&
                        cudaHostAlloc((void**)&lm.smoe_cnt_host, (std::size_t)E * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
                        lm.smoe_cnt_cap = E;
                    }
                }
                for (std::size_t sc0 = 0; sc0 < lm8k_super_end; sc0 += (std::size_t)lm8k_sc_tok) {
                    const std::size_t scN = std::min<std::size_t>((std::size_t)lm8k_sc_tok, lm8k_super_end - sc0);
                    const bool is_last_sc = (sc0 + scN >= lm8k_super_end);
                    // 1) Kick Layer L (and/or L+1) cold-slab H2D AT THE EXACT START OF LAYER L ATTENTION!
                    if (!lm8k_pipe.begin_layer_attention(lm8k_descs[(std::size_t)il],
                                                         is_last_sc ? next_desc : nullptr, lm8k_copy_cb)) {
                        opt.cache->len = original; logits_out.clear();
                        err = "lm8k: begin_layer_attention failed at block " + std::to_string(il);
                        return false;
                    }
                    // 2) Pass 1: Dense Attention + Router + Shared Expert across all scN tokens into lm.moe_buf[0]
                    lm.moe_phase = LayerMajorCall::MoePhase::Prepare;
                    lm.moe_active_buf = 0;
                    for (std::size_t off = 0; off < scN; off += (std::size_t)chunk) {
                        const std::size_t at = sc0 + off;
                        const std::size_t n = std::min((std::size_t)chunk, scN - off);
                        std::vector<int32_t> part(tokens.begin() + (std::ptrdiff_t)at,
                                                  tokens.begin() + (std::ptrdiff_t)(at + n));
                        ForwardOptions co = opt;
                        co.history = &history;
                        co.logits_last_only = n > (std::size_t)kGemmT;
                        const bool final_chunk = (at + n == tokens.size());
                        co.dfly = final_chunk ? opt.dfly : nullptr;
                        co.want_logits = false;
                        co.hidden_out = nullptr;
                        lm.moe_local_off = off;
                        lm.state_offset = at * width;
                        lm.state = lm.state_device ? nullptr : (lm.host_state ? lm.host_state + lm.state_offset : nullptr);
                        opt.cache->len = original + (int)at;
                        std::vector<float> row;
                        if (!forward_prefill(gguf_path, g, pack_dir, part, row, err, co)) {
                            lm.moe_phase = LayerMajorCall::MoePhase::Full;
                            opt.cache->len = original;
                            logits_out.clear();
                            return false;
                        }
                    }
                    lm.moe_phase = LayerMajorCall::MoePhase::Full;

                    // Bind pool_i so lm_pool_layer_quota() sees this layer's TierPool!
                    sl_8k.pool_i = pi;
                    const char* admit_env = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
                    const bool admit_enabled = (!admit_env || std::atoi(admit_env) != 0);
                    const int layer_quota = (!sl_8k.pools_full && !sl_8k.exclusive && admit_enabled)
                        ? lm_pool_layer_quota(sl_8k, il) : 0;

                    // Count expert hits BEFORE Pass 2 ONLY when we are actively admitting experts into an empty
                    // TierPool (mode=full, e.g. 3090/5090); avoids 40x mid-layer sync bubbles on mode=resident 12G!
                    auto& mb = lm.moe_buf[0];
                    const bool sync_counts_before = (layer_quota > 0 && lm.smoe_cnt_cap >= E);
                    if (sync_counts_before) {
                        if (lm8k::count_active_experts_gpu(mb.ids.as<int32_t>(), (int)scN * g.top_k, E,
                                                           lm.smoe_cnt_dev.as<int32_t>(), lm.compute_stream) &&
                            cudaMemcpyAsync(lm.smoe_cnt_host, lm.smoe_cnt_dev.p, (std::size_t)E * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, lm.compute_stream) == cudaSuccess &&
                            cudaStreamSynchronize(lm.compute_stream) == cudaSuccess) {
                            for (int e = 0; e < E; ++e) lm8k_layer_counts[(std::size_t)e] += lm.smoe_cnt_host[e];
                        }
                    }

                    // 3) Pass 2: 1-Pass MoE across ALL S sub-batches sharing the SAME VRAM cold slab (1x PCIe H2D!)
                    lm8k::MoeSubBatchComputeFn comp_cb = [&](const lm8k::SubBatchSlice& sb,
                                                             const void* const* hg, const void* const* hu,
                                                             const void* const* hd, const std::int32_t* hmask,
                                                             int /*n_active*/, int /*pass_idx*/, bool accum,
                                                             void* cst) -> bool {
                        if (sb.tok_offset >= (int)scN) return true;
                        const int take_t = std::min<int>(sb.tok_count, (int)scN - sb.tok_offset);
                        if (take_t <= 0) return true;
                        return latent_moe_experts_fused_v2_mixed(
                            mb.routed_in.as<float>() + (std::size_t)sb.tok_offset * (std::size_t)g.expert_dim,
                            hg, hu, hd, hmask, wtypes[0], wtypes[1], wtypes[2],
                            g.expert_dim, g.expert_ff, E, g.top_k, take_t,
                            mb.ids.as<int32_t>() + (std::size_t)sb.tok_offset * (std::size_t)g.top_k,
                            mb.rw.as<float>() + (std::size_t)sb.tok_offset * (std::size_t)g.top_k,
                            g.swiglu_clamp,
                            mb.latent.as<float>() + (std::size_t)sb.tok_offset * (std::size_t)g.expert_dim,
                            lm8k_mmq_ptr, lm8k_mmq_bytes, cst, accum);
                    };

                    lm8k::SlabAdmitFn admit_cb;
                    if (layer_quota > 0) {
                        admit_cb = [&](int /*lid*/, const std::int32_t* s_ids, int n_slab,
                                       const void* const* hg, const void* const* hu,
                                       const void* const* hd, void* cst) {
                            sl_8k.pool_i = pi;
                            const int quota = lm_pool_layer_quota(sl_8k, il);
                            if (quota <= 0 || n_slab <= 0) return;
                            std::vector<int32_t> sorted_ids(s_ids, s_ids + n_slab);
                            std::stable_sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
                                return lm8k_layer_counts[(std::size_t)a] > lm8k_layer_counts[(std::size_t)b];
                            });
                            const int take_q = std::min<int>(quota, (int)sorted_ids.size());
                            auto& q_adm = sl_8k.pools[pi];
                            const auto st_a = static_cast<cudaStream_t>(cst);
                            const auto& per = lm8k_descs[(std::size_t)il].per_bytes;
                            for (int qi = 0; qi < take_q; ++qi) {
                                const int e_ad = sorted_ids[(std::size_t)qi];
                                if (sl_8k.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e_ad] >= 0) continue;
                                if (q_adm.next_free >= q_adm.permanent_alloc()) break;
                                const int dst_sl = q_adm.next_free++;
                                const int key_ad = il * E + e_ad;
                                char* d0 = static_cast<char*>(sl_8k.tier.p) + q_adm.plane[0] + (std::size_t)dst_sl * q_adm.stride_r[0];
                                char* d1 = static_cast<char*>(sl_8k.tier.p) + q_adm.plane[1] + (std::size_t)dst_sl * q_adm.stride_r[1];
                                char* d2 = static_cast<char*>(sl_8k.tier.p) + q_adm.plane[2] + (std::size_t)dst_sl * q_adm.stride_r[2];
                                if (cudaMemcpyAsync(d0, hg[(std::size_t)e_ad], per[0], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess &&
                                    cudaMemcpyAsync(d1, hu[(std::size_t)e_ad], per[1], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess &&
                                    cudaMemcpyAsync(d2, hd[(std::size_t)e_ad], per[2], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess) {
                                    sl_8k.slot_of[(std::size_t)key_ad] = dst_sl;
                                    sl_8k.key_of[q_adm.g0 + dst_sl] = key_ad;
                                    sl_8k.used[q_adm.g0 + dst_sl] = 1;
                                    sl_8k.async_map_dirty = true;
                                    sl_8k.pring.tier_slot_dirty = true;
                                    ++sl_8k.prefill_admitted;
                                    // Immediately promote in lm8k_descs so subsequent 64K/128K superchunks read
                                    // this expert in-place from VRAM TierPool (0 B H2D, 0 B D2D)!
                                    lm8k_tier_ptrs[(std::size_t)il][0][(std::size_t)e_ad] = d0;
                                    lm8k_tier_ptrs[(std::size_t)il][1][(std::size_t)e_ad] = d1;
                                    lm8k_tier_ptrs[(std::size_t)il][2][(std::size_t)e_ad] = d2;
                                    lm8k_host_ptrs[(std::size_t)il][0][(std::size_t)e_ad] = nullptr;
                                    lm8k_host_ptrs[(std::size_t)il][1][(std::size_t)e_ad] = nullptr;
                                    lm8k_host_ptrs[(std::size_t)il][2][(std::size_t)e_ad] = nullptr;
                                }
                            }
                        };
                    }

                    lm8k::LayerExecReport rep{};
                    if (!lm8k_pipe.execute_layer_moe(lm8k_descs[(std::size_t)il],
                                                     is_last_sc ? next_desc : nullptr,
                                                     comp_cb, &rep, lm8k_copy_cb, admit_cb)) {
                        opt.cache->len = original; logits_out.clear();
                        err = "lm8k: execute_layer_moe failed at block " + std::to_string(il);
                        return false;
                    }
                    lm.h2d += rep.bytes_h2d;
                    if (rep.overlapped_slabs > 0) ++lm.prefetch_hits;

                    // 4) Pass 3: routed_up + shexp + post_ffw_norm + hc_post -> FP32 state (overlaps L+1 Slab 0 H2D!)
                    if (!lm_run_super_moe_pass3(lm, gg_8k, opt.dense, g, il, 0, sc0, scN, chunk, err)) {
                        opt.cache->len = original; logits_out.clear();
                        return false;
                    }
                }
                ++lm.super_moe_layers;
                lm.super_moe_cap = std::max(lm.super_moe_cap, lm8k_sc_tok);
                if (lm8k_sc_tok >= 8192) g_v3_smoe_16k.fetch_add(1, std::memory_order_relaxed);
                g_v3_smoe_mixed.fetch_add(1, std::memory_order_relaxed);
                if (!sl_8k.pools_full && sl_8k.hot_cache) {
                    std::vector<int32_t> cnt32((std::size_t)E, 0);
                    for (int e = 0; e < E; ++e)
                        cnt32[(std::size_t)e] = (int32_t)std::min<int64_t>(lm8k_layer_counts[(std::size_t)e], INT32_MAX);
                    sl_8k.heat.seed_from_prefill(il, E, cnt32.data(), (int64_t)lm8k_super_end, g.top_k);
                }
                // Handle rare 1-token tail if tokens.size() % chunk == 1
                if (lm8k_super_end < tokens.size()) {
                    const std::size_t at = lm8k_super_end;
                    const std::size_t n = tokens.size() - at;
                    std::vector<int32_t> part(tokens.begin() + (std::ptrdiff_t)at,
                                              tokens.begin() + (std::ptrdiff_t)(at + n));
                    ForwardOptions co = opt;
                    co.history = &history;
                    co.logits_last_only = n > (std::size_t)kGemmT;
                    co.dfly = opt.dfly;
                    co.want_logits = false;
                    co.hidden_out = nullptr;
                    lm.state_offset = at * width;
                    lm.state = nullptr;
                    opt.cache->len = original + (int)at;
                    std::vector<float> row;
                    if (!forward_prefill(gguf_path, g, pack_dir, part, row, err, co)) {
                        opt.cache->len = original; logits_out.clear(); return false;
                    }
                }
                continue;
            }
#endif
            // Wave 10 Stage 10B+10C: Dual-GPU causal cross-layer pipelining across L1..L40
            // (GPU 0 Attention+Prepare+Finish overlapped with GPU 1 single-pass 4096-tok MoE + L17..L40 streaming!)
            if (!peer_pipe_attempted && il == 1 && super_moe_tok > 0 && tokens.size() > (std::size_t)chunk &&
                (tokens.size() % (std::size_t)chunk) != 1 && lm.state_device && lm.state_storage.p && lm.compute_stream &&
                opt.dense && opt.dense->work && opt.dense->file &&
                opt.dense->work->peer && opt.dense->work->peer->active() &&
                !opt.on_block && !opt.teacher_state && !opt.on_routing && !opt.poison_scratch && !opt.picture) {
                peer_pipe_attempted = true;
                auto& wk_p = *opt.dense->work;
                auto& gg_p = opt.dense->file->gg;
                auto& peer = *wk_p.peer;
                int eff_super = std::min<int>(super_moe_tok, (int)tokens.size());
                if (peer_overlap_on && tokens.size() <= (std::size_t)super_moe_tok) {
                    const int half = (((int)(tokens.size() / 2) + chunk - 1) / chunk) * chunk;
                    eff_super = std::max(chunk, std::min(half, super_moe_tok));
                }
                const bool borrowed_ok = peer.begin_prefill_borrow(eff_super);
                const bool can_ov = peer_overlap_on && peer.can_overlap_moe_attn() && (tokens.size() > (std::size_t)eff_super);
                struct PipeLayer {
                    int il = -1;
                    bool is_streamed = false;
                    int stream_slot = -1;   // 0 or 1 for streamed layers
                    int stream_ord = -1;    // index into stream_list
                    int frees_slot = -1;    // 0 for L15, 1 for L16, stream_slot for streamed
                    uint64_t gate_off = 0, up_off = 0, down_off = 0;
                    std::size_t gate_per = 0, up_per = 0, down_per = 0;
                    int gate_type = 0, up_type = 0, down_type = 0;
                };
                std::vector<PipeLayer> pipe;
                std::vector<int> stream_pipe_indices;
                const bool slot0_clean = !peer.is_stream_slot_dirty(0);
                const bool slot1_clean = !peer.is_stream_slot_dirty(1);
                const int scratch_blk = peer.borrowed_scratch_block();
                const int slot0_blk = peer.borrowed_stream_slot_block(0);
                const int slot1_blk = peer.borrowed_stream_slot_block(1);
                const auto align256_fn = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
                for (int blk_i = il; blk_i < nb - 1; ++blk_i) {
                    if (g.layers[blk_i].expert_ordinal < 0) break;
                    const TensorInfo* tge = gg_p.info(blk(blk_i) + "ffn_gate_exps.weight");
                    const TensorInfo* tue = gg_p.info(blk(blk_i) + "ffn_up_exps.weight");
                    const TensorInfo* tde = gg_p.info(blk(blk_i) + "ffn_down_exps.weight");
                    if (!tge || !tue || !tde) break;
                    if (!moe_mmq_usable((int)tge->type, (int)tue->type, (int)tde->type, g.expert_dim, g.expert_ff, eff_super))
                        break;
                    const std::size_t gp = hy4_tensor_payload_bytes(*tge) / g.n_experts;
                    const std::size_t up = hy4_tensor_payload_bytes(*tue) / g.n_experts;
                    const std::size_t dp = hy4_tensor_payload_bytes(*tde) / g.n_experts;
                    PipeLayer pl{};
                    pl.il = blk_i;
                    pl.gate_off = gg_p.data_start() + tge->offset;
                    pl.up_off   = gg_p.data_start() + tue->offset;
                    pl.down_off = gg_p.data_start() + tde->offset;
                    pl.gate_per = gp; pl.up_per = up; pl.down_per = dp;
                    pl.gate_type = (int)tge->type; pl.up_type = (int)tue->type; pl.down_type = (int)tde->type;
                    const bool is_dirty_slot = (blk_i == slot0_blk && !slot0_clean) || (blk_i == slot1_blk && !slot1_clean);
                    if (peer.has_block(blk_i) && blk_i != scratch_blk && !is_dirty_slot) {
                        pl.is_streamed = false;
                        if (blk_i == slot0_blk) pl.frees_slot = 0;
                        else if (blk_i == slot1_blk) pl.frees_slot = 1;
                        pipe.push_back(pl);
                    } else if (peer_stream_on && borrowed_ok) {
                        const int sslot = (int)(stream_pipe_indices.size() & 1u);
                        const std::size_t need_b = align256_fn(gp * g.n_experts) + align256_fn(up * g.n_experts) + align256_fn(dp * g.n_experts);
                        if (!peer.can_stream_borrowed_layer(sslot, need_b)) break;
                        pl.is_streamed = true;
                        pl.stream_slot = sslot;
                        pl.stream_ord = (int)stream_pipe_indices.size();
                        pl.frees_slot = sslot;
                        stream_pipe_indices.push_back((int)pipe.size());
                        pipe.push_back(pl);
                    } else {
                        break;
                    }
                }
                // When stream slots 0/1 stayed dirty from a prior intermediate superchunk, attach their
                // initial prefetch triggers to the last two clean resident layers (e.g. L13 -> L15, L14 -> L16).
                if (!stream_pipe_indices.empty()) {
                    std::size_t res_count = 0;
                    bool has_f0 = false, has_f1 = false;
                    while (res_count < pipe.size() && !pipe[res_count].is_streamed) {
                        if (pipe[res_count].frees_slot == 0) has_f0 = true;
                        if (pipe[res_count].frees_slot == 1) has_f1 = true;
                        ++res_count;
                    }
                    if (!has_f0 && !has_f1) {
                        if (res_count >= 2) {
                            pipe[res_count - 2].frees_slot = 0;
                            pipe[res_count - 1].frees_slot = 1;
                        } else {
                            pipe.clear();
                        }
                    } else if (!has_f0) {
                        if (res_count >= 1 && pipe[res_count - 1].frees_slot < 0) pipe[res_count - 1].frees_slot = 0;
                        else if (res_count >= 2 && pipe[res_count - 2].frees_slot < 0) pipe[res_count - 2].frees_slot = 0;
                        else pipe.clear();
                    } else if (!has_f1) {
                        if (res_count >= 1 && pipe[res_count - 1].frees_slot < 0) pipe[res_count - 1].frees_slot = 1;
                        else if (res_count >= 2 && pipe[res_count - 2].frees_slot < 0) pipe[res_count - 2].frees_slot = 1;
                        else pipe.clear();
                    }
                }
                const int n_buf_sets = can_ov ? 2 : 1;
                if (!pipe.empty() && lm.ensure_moe_buffers(eff_super, g.hidden_dim, g.expert_dim, g.top_k, g.hc_mult, n_buf_sets)) {
                    std::vector<std::pair<std::size_t, std::size_t>> halves;
                    for (std::size_t b0 = 0; b0 < tokens.size(); b0 += (std::size_t)eff_super) {
                        halves.push_back({b0, std::min((std::size_t)eff_super, tokens.size() - b0)});
                    }
                    const auto host_src = make_peer_host_source(&gg_p);
                    const auto run_pass1 = [&](int target_il, int h_idx, int buf_idx) -> bool {
                        const std::size_t b0 = halves[h_idx].first;
                        const std::size_t bN = halves[h_idx].second;
                        lm.layer = target_il;
                        lm.moe_phase = LayerMajorCall::MoePhase::Prepare;
                        lm.moe_active_buf = buf_idx;
                        for (std::size_t off = 0; off < bN; off += (std::size_t)chunk) {
                            const std::size_t at = b0 + off;
                            const std::size_t n = std::min((std::size_t)chunk, bN - off);
                            std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
                            ForwardOptions co = opt;
                            co.history = &history;
                            co.logits_last_only = n > (std::size_t)kGemmT;
                            const bool final_chunk = (at + n == tokens.size());
                            co.dfly = final_chunk ? opt.dfly : nullptr;
                            co.want_logits = false;
                            co.hidden_out = nullptr;
                            lm.moe_local_off = off;
                            lm.state_offset = at * width;
                            lm.state = nullptr;
                            opt.cache->len = original + (int)at;
                            std::vector<float> row;
                            if (!forward_prefill(gguf_path, g, pack_dir, part, row, err, co)) {
                                lm.moe_phase = LayerMajorCall::MoePhase::Full;
            lm.skip_dead_ffn = false;
                                return false;
                            }
                        }
                        lm.moe_phase = LayerMajorCall::MoePhase::Full;
                        return true;
                    };
                    const auto kick_moe = [&](int p_idx, int h_idx, int buf_idx) -> bool {
                        const auto& pl = pipe[p_idx];
                        const auto& mb = lm.moe_buf[buf_idx];
                        const int bN = (int)halves[h_idx].second;
                        bool ok = pl.is_streamed
                            ? peer.prefill_moe_borrowed_begin(pl.stream_slot, mb.routed_in.as<float>(), mb.ids.as<int32_t>(),
                                                              mb.rw.as<float>(), bN, lm.compute_stream)
                            : peer.prefill_moe_begin(pl.il, mb.routed_in.as<float>(), mb.ids.as<int32_t>(),
                                                     mb.rw.as<float>(), bN, lm.compute_stream);
                        if (!ok) {
                            err = "peer-pipe: prefill_moe_begin failed at block " + std::to_string(pl.il);
                            return false;
                        }
                        if (h_idx == 0 && pl.is_streamed && wk_p.borrow_phase == 1 && !peer.has_block(pl.il) &&
                            !wk_p.borrowed_observed.empty()) {
                            const std::size_t obase = (std::size_t)pl.il * (std::size_t)g.n_experts;
                            if (obase + (std::size_t)g.n_experts <= wk_p.borrowed_observed.size()) {
                                std::fill_n(wk_p.borrowed_observed.data() + obase, g.n_experts, uint8_t(1));
                            }
                        }
                        return true;
                    };
                    const auto finish_moe = [&](int h_idx, int buf_idx) -> bool {
                        const int bN = (int)halves[h_idx].second;
                        if (!peer.prefill_moe_end(lm.moe_buf[buf_idx].latent.as<float>(), bN, lm.compute_stream)) {
                            err = "peer-pipe: prefill_moe_end failed";
                            return false;
                        }
                        return true;
                    };
                    const auto maybe_prefetch_after = [&](int done_p_idx) -> bool {
                        const auto& dpl = pipe[done_p_idx];
                        if (dpl.frees_slot < 0) return true;
                        int next_ord = -1;
                        if (!dpl.is_streamed) {
                            // L15 frees slot 0 -> prefetch stream_list[0] (L17); L16 frees slot 1 -> stream_list[1] (L18)
                            next_ord = dpl.frees_slot;
                        } else {
                            next_ord = dpl.stream_ord + 2;
                        }
                        if (next_ord < 0 || next_ord >= (int)stream_pipe_indices.size()) return true;
                        const auto& npl = pipe[stream_pipe_indices[next_ord]];
                        if (!peer.prefetch_borrowed_layer(npl.stream_slot, npl.il,
                                                          npl.gate_off, npl.gate_per, npl.gate_type,
                                                          npl.up_off, npl.up_per, npl.up_type,
                                                          npl.down_off, npl.down_per, npl.down_type,
                                                          host_src)) {
                            err = "peer-pipe: prefetch_borrowed_layer failed for block " + std::to_string(npl.il);
                            return false;
                        }
                        return true;
                    };

                    const bool is_final_superchunk = (wk_p.borrow_phase != 1 || !skip_all_final_ffn);
                    const bool want_next_layer_prefetch = (pipe.back().il + 1 < nb) &&
                        !(pipe.back().il + 1 == nb - 1 && skip_all_final_ffn);
                    // Wave 10 Polish #2: Background paced pre-warm of empty GPU 0 decode expert slots
                    // during L1..L40 (untouched during peer pipeline; cuts cold-start decode refill ~520 ms!).
                    struct PrewarmItem {
                        int key, pi, slot;
                        const void* src[3];
                        void* dst[3];
                        std::size_t per[3];
                    };
                    std::vector<PrewarmItem> prewarm_plan;
                    static const bool prewarm_on = [] {
                        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_PREWARM");
                        return !v || std::atoi(v) != 0;
                    }();
                    const char* admit_pw_env = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
                    const bool admit_pw_on = !admit_pw_env || std::atoi(admit_pw_env) != 0;
                    auto& es_pw = wk_p.slices;
                    if (prewarm_on && admit_pw_on && wk_p.borrow_phase == 1 && !es_pw.pools_full &&
                        !es_pw.exclusive && !es_pw.complete && es_pw.tier.p && !es_pw.slot_of.empty() &&
                        es_pw.ensure_copy()) {
                        const char* pw_names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
                        int free_at[ExpertSlices::kMaxPools] = {};
                        for (int il_pw = 0; il_pw < nb; ++il_pw) {
                            if (g.layers[il_pw].expert_ordinal < 0) continue;
                            const int p_idx = es_pw.pool_of[il_pw];
                            if (p_idx < 0 || p_idx >= es_pw.n_pools) continue;
                            auto& q = es_pw.pools[p_idx];
                            int& slot = free_at[p_idx];
                            const TensorInfo* ti[3] = {
                                gg_p.info(blk(il_pw) + pw_names[0]),
                                gg_p.info(blk(il_pw) + pw_names[1]),
                                gg_p.info(blk(il_pw) + pw_names[2])
                            };
                            if (!ti[0] || !ti[1] || !ti[2]) continue;
                            const std::size_t per[3] = {
                                hy4_tensor_payload_bytes(*ti[0]) / (std::size_t)g.n_experts,
                                hy4_tensor_payload_bytes(*ti[1]) / (std::size_t)g.n_experts,
                                hy4_tensor_payload_bytes(*ti[2]) / (std::size_t)g.n_experts
                            };
                            for (int e = 0; e < g.n_experts; ++e) {
                                while (slot < q.permanent_alloc() && es_pw.key_of[q.g0 + slot] >= 0) ++slot;
                                if (slot >= q.permanent_alloc()) break;
                                const int key = il_pw * g.n_experts + e;
                                if (key < 0 || (std::size_t)key >= es_pw.slot_of.size()) continue;
                                if (es_pw.slot_of[key] >= 0) continue;
                                if ((std::size_t)key < wk_p.decode_slot_of.size() && wk_p.decode_slot_of[key] >= 0) continue;
                                PrewarmItem it{};
                                it.key = key; it.pi = p_idx; it.slot = slot;
                                bool ok_src = true;
                                for (int r = 0; r < 3; ++r) {
                                    it.per[r] = per[r];
                                    it.src[r] = gg_p.at(gg_p.data_start() + ti[r]->offset + (uint64_t)e * per[r], per[r]);
                                    it.dst[r] = static_cast<char*>(es_pw.tier.p) + q.plane[r] + (std::size_t)slot * q.stride_r[r];
                                    if (!it.src[r]) { ok_src = false; break; }
                                }
                                if (!ok_src) continue;
                                prewarm_plan.push_back(it);
                                ++slot;
                            }
                        }
                    }
                    std::atomic<bool> prewarm_stop{false};
                    std::atomic<std::size_t> prewarm_done{0};
                    cudaEvent_t pw_ev = nullptr;
                    std::thread prewarm_thread;
                    if (!prewarm_plan.empty() && cudaEventCreateWithFlags(&pw_ev, cudaEventDisableTiming) == cudaSuccess) {
                        int primary_dev = 0;
                        cudaGetDevice(&primary_dev);
                        const Gguf* gg_ptr = &gg_p;
                        cudaStream_t pw_stream = es_pw.copy;
                        prewarm_thread = std::thread([primary_dev, gg_ptr, pw_stream, pw_ev, &prewarm_plan, &prewarm_stop, &prewarm_done]() {
                            cudaSetDevice(primary_dev);
                            constexpr std::size_t kBurst = 4;
                            for (std::size_t i = 0; i < prewarm_plan.size(); ) {
                                if (prewarm_stop.load(std::memory_order_acquire)) break;
                                const std::size_t end = std::min(prewarm_plan.size(), i + kBurst);
                                bool ok = true;
                                for (std::size_t j = i; j < end; ++j) {
                                    const auto& it = prewarm_plan[j];
                                    for (int r = 0; r < 3; ++r) {
                                        if (gg_ptr->copy_expert_async(it.dst[r], it.src[r], it.per[r], pw_stream) != cudaSuccess) {
                                            ok = false; break;
                                        }
                                    }
                                    if (!ok) break;
                                }
                                if (!ok || cudaEventRecord(pw_ev, pw_stream) != cudaSuccess ||
                                    cudaEventSynchronize(pw_ev) != cudaSuccess) {
                                    break;
                                }
                                prewarm_done.store(end, std::memory_order_release);
                                i = end;
                                if (i < prewarm_plan.size() && !prewarm_stop.load(std::memory_order_acquire)) {
                                    std::this_thread::sleep_for(std::chrono::microseconds(250));
                                }
                            }
                        });
                    }
                    auto finish_prewarm = [&](bool commit) {
                        prewarm_stop.store(true, std::memory_order_release);
                        if (prewarm_thread.joinable()) prewarm_thread.join();
                        if (pw_ev) { cudaEventDestroy(pw_ev); pw_ev = nullptr; }
                        if (commit) {
                            const std::size_t n_done = prewarm_done.load(std::memory_order_acquire);
                            for (std::size_t i = 0; i < n_done; ++i) {
                                const auto& it = prewarm_plan[i];
                                auto& q = es_pw.pools[it.pi];
                                es_pw.slot_of[it.key] = it.slot;
                                es_pw.key_of[q.g0 + it.slot] = (int32_t)it.key;
                                es_pw.used[q.g0 + it.slot] = 1;
                                q.next_free = std::max(q.next_free, it.slot + 1);
                                ++es_pw.prefill_admitted;
                            }
                        }
                    };
                    bool pipe_ok = true;
                    if (can_ov && halves.size() >= 2) {
                        // Full causal cross-layer pipeline: H0 // H1 within each layer + L(il).H_last // L(il+1).H0!
                        bool inflight = false;
                        int inf_p = -1, inf_h = -1, inf_buf = -1;
                        int next_buf = 0;
                        pipe_ok = run_pass1(pipe[0].il, 0, next_buf);
                        for (int pi = 0; pi < (int)pipe.size() && pipe_ok; ++pi) {
                            const int cur_il = pipe[pi].il;
                            // Kick next GPU 0 layer (e.g. L41) prefetch early on GPU 0's idle copy_stream (~105 ms head start!).
                            if (pi + 1 == (int)pipe.size() && want_next_layer_prefetch) {
                                lm_start_prefetch(lm, gg_p, wk_p, nb, g.n_experts, pipe.back().il + 1, 0);
                            }
                            if (inflight) {
                                pipe_ok = finish_moe(inf_h, inf_buf);
                                const int prev_p = inf_p, prev_h = inf_h, prev_buf = inf_buf;
                                if (pipe_ok) pipe_ok = kick_moe(pi, 0, next_buf);
                                if (pipe_ok) pipe_ok = maybe_prefetch_after(prev_p);
                                inflight = true; inf_p = pi; inf_h = 0; inf_buf = next_buf;
                                if (pipe_ok) {
                                    pipe_ok = lm_run_super_moe_pass3(lm, gg_p, opt.dense, g, pipe[prev_p].il, prev_buf,
                                                                     halves[prev_h].first, halves[prev_h].second, chunk, err);
                                }
                            } else {
                                pipe_ok = kick_moe(pi, 0, next_buf);
                                inflight = true; inf_p = pi; inf_h = 0; inf_buf = next_buf;
                            }
                            for (int h = 1; h < (int)halves.size() && pipe_ok; ++h) {
                                const int my_buf = inf_buf ^ 1;
                                pipe_ok = run_pass1(cur_il, h, my_buf);
                                if (pipe_ok) pipe_ok = finish_moe(inf_h, inf_buf);
                                const int prev_h = inf_h, prev_buf = inf_buf;
                                if (pipe_ok) pipe_ok = kick_moe(pi, h, my_buf);
                                inflight = true; inf_p = pi; inf_h = h; inf_buf = my_buf;
                                if (pipe_ok) {
                                    pipe_ok = lm_run_super_moe_pass3(lm, gg_p, opt.dense, g, cur_il, prev_buf,
                                                                     halves[prev_h].first, halves[prev_h].second, chunk, err);
                                }
                            }
                            if (!pipe_ok) break;
                            if (pi + 1 < (int)pipe.size()) {
                                next_buf = inf_buf ^ 1;
                                pipe_ok = run_pass1(pipe[pi + 1].il, 0, next_buf);
                            } else {
                                pipe_ok = finish_moe(inf_h, inf_buf);
                                const int done_p = inf_p, done_h = inf_h, done_buf = inf_buf;
                                inflight = false;
                                if (pipe_ok) {
                                    // Kick GPU 1 restore only on final superchunk; keep slots live across intermediate 32K+ superchunks!
                                    if (is_final_superchunk && peer.has_borrowed_dirty()) peer.restore_borrowed_layers_async(host_src);
                                    if (want_next_layer_prefetch) {
                                        lm_start_prefetch(lm, gg_p, wk_p, nb, g.n_experts, pipe.back().il + 1, 0);
                                    }
                                    pipe_ok = lm_run_super_moe_pass3(lm, gg_p, opt.dense, g, pipe[done_p].il, done_buf,
                                                                     halves[done_h].first, halves[done_h].second, chunk, err);
                                }
                            }
                        }
                    } else {
                        // Non-overlapped single-pass (e.g. STRATA_HY4_FLASH_PEER_OVERLAP=0 for A/B)
                        for (int pi = 0; pi < (int)pipe.size() && pipe_ok; ++pi) {
                            const int cur_il = pipe[pi].il;
                            for (int h = 0; h < (int)halves.size() && pipe_ok; ++h) {
                                pipe_ok = run_pass1(cur_il, h, 0) &&
                                          kick_moe(pi, h, 0) &&
                                          finish_moe(h, 0);
                                if (pipe_ok && h + 1 == (int)halves.size()) {
                                    pipe_ok = maybe_prefetch_after(pi);
                                }
                                if (pipe_ok) {
                                    pipe_ok = lm_run_super_moe_pass3(lm, gg_p, opt.dense, g, cur_il, 0,
                                                                     halves[h].first, halves[h].second, chunk, err);
                                }
                            }
                        }
                        if (pipe_ok) {
                            if (is_final_superchunk && peer.has_borrowed_dirty()) peer.restore_borrowed_layers_async(host_src);
                            if (want_next_layer_prefetch) {
                                lm_start_prefetch(lm, gg_p, wk_p, nb, g.n_experts, pipe.back().il + 1, 0);
                            }
                        }
                    }
                    finish_prewarm(pipe_ok);
                    if (!pipe_ok) {
                        if (peer.has_borrowed_dirty()) {
                            peer.restore_borrowed_layers_async(host_src);
                            peer.wait_restore_borrowed_layers();
                        }
                        opt.cache->len = original;
                        logits_out.clear();
                        return false;
                    }
                    il = pipe.back().il;
                    continue;
                } else if (peer.has_borrowed_dirty()) {
                    peer.restore_borrowed_layers_async(make_peer_host_source(&gg_p));
                    peer.wait_restore_borrowed_layers();
                }
            }
            if (il == 1 && opt.dense && opt.dense->work && opt.dense->work->peer &&
                opt.dense->work->peer->has_borrowed_dirty() && opt.dense->file) {
                opt.dense->work->peer->restore_borrowed_layers_async(make_peer_host_source(&opt.dense->file->gg));
                if (!opt.dense->work->peer->wait_restore_borrowed_layers()) {
                    opt.cache->len = original; logits_out.clear();
                    err = "layer-major: peer borrowed layer restore failed";
                    return false;
                }
            }
            lm.layer=il;
            lm.moe_phase = LayerMajorCall::MoePhase::Full;
            // Wave 10+ Turbo: Universal Superchunk-wide (4096/2048-tok) 0-ULP Bit-Exact Batched MoE!
            // Works OOTB (zero env vars, no PREFILL_BORROW required) across 12-96 GB GPUs via sliced MMQ
            // plus 2-slot or 1-slot Pass3+Pass1 overlapped async H2D prefetch, for both device & host state.
            bool use_super_moe = false;
            bool use_sliced_super_moe = false;
            bool use_mixed_inplace_smoe = false;
            bool use_slab_v2_smoe = false;
            int mixed_slab_cap = 0;
            bool super_peer_layer = false;
            bool super_complete_layer = false;
            int eff_super_tok = super_moe_tok;
            int super_row_cap = 0;
            void* gpu0_mmq_ptr = nullptr;
            std::size_t gpu0_mmq_bytes = 0;
            const TensorInfo *sti_ge = nullptr, *sti_ue = nullptr, *sti_de = nullptr;
            const bool lm_state_ready = (lm.state_device && lm.state_storage.p) ||
                                        (!lm.state_device && (lm.host_state != nullptr || lm.host_state_bf16 != nullptr));
            if (super_moe_tok > chunk && tokens.size() > (std::size_t)chunk && lm_state_ready &&
                lm.compute_stream &&
                il < nb - 1 && g.layers[il].expert_ordinal >= 0 &&
                opt.dense && opt.dense->work && opt.dense->file &&
                !opt.on_block && !opt.teacher_state && !opt.on_routing && !opt.poison_scratch && !opt.picture) {
                auto& wk_s = *opt.dense->work;
                auto& gg_s = opt.dense->file->gg;
                super_peer_layer = (wk_s.peer != nullptr && wk_s.peer->has_block(il));
                super_complete_layer = !super_peer_layer && wk_s.slices.complete;
                sti_ge = gg_s.info(blk(il) + "ffn_gate_exps.weight");
                sti_ue = gg_s.info(blk(il) + "ffn_up_exps.weight");
                sti_de = gg_s.info(blk(il) + "ffn_down_exps.weight");
                const int cap_tok = (int)std::min<std::size_t>((std::size_t)super_moe_tok, tokens.size());
                if (sti_ge && sti_ue && sti_de &&
                    moe_mmq_usable((int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type, g.expert_dim, g.expert_ff, cap_tok)) {
                    if (super_peer_layer) {
                        eff_super_tok = cap_tok;
                        use_super_moe = lm.ensure_moe_buffers(cap_tok, g.hidden_dim, g.expert_dim, g.top_k, g.hc_mult, 1);
                    } else if (!lm.stream_experts) {
                        const bool fm2_ok = moe_fused_v2_usable((int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                                                g.expert_dim, g.expert_ff, cap_tok);
                        const std::size_t need_mmq = fm2_ok
                            ? latent_moe_fused_v2_scratch_bytes(g.expert_dim, g.expert_ff, g.n_experts, g.top_k, cap_tok)
                            : latent_moe_mmq_scratch_bytes(g.expert_dim, g.expert_ff, g.n_experts, g.top_k, cap_tok, 0);
                        if (!super_complete_layer &&
                            lm_carve_gpu0_mmq_scratch(wk_s.sc, gpu0_mmq_ptr, gpu0_mmq_bytes) &&
                            gpu0_mmq_bytes >= need_mmq &&
                            lm.ensure_moe_buffers(cap_tok, g.hidden_dim, g.expert_dim, g.top_k, g.hc_mult, 1)) {
                            eff_super_tok = cap_tok;
                            use_super_moe = true;
                        } else {
                            // C1: Zero-env 16K/8K/4K/2K/1K single-GPU Super-MoE with in-place TierPool + compact miss-slab fallback!
                            const std::size_t cur_lb = hy4_tensor_payload_bytes(*sti_ge) +
                                                       hy4_tensor_payload_bytes(*sti_ue) +
                                                       hy4_tensor_payload_bytes(*sti_de);
                            const std::size_t per_exp_b = cur_lb / (std::size_t)std::max(1, g.n_experts);
                            const std::size_t max_lb = super_complete_layer ? 0u : lm_max_layer_bytes(gg_s, g, nb, wk_s.peer.get());
                            const std::size_t keep_b = lm_vram_keep_bytes(lm, gg_s, wk_s, nb);
                            const bool mixed_eligible = !super_complete_layer && !wk_s.slices.ssd_active &&
                                                        !wk_s.slices.exclusive && wk_s.slices.tier.p != nullptr &&
                                                        wk_s.slices.pool_of.size() > (std::size_t)il &&
                                                        wk_s.slices.pool_of[(std::size_t)il] >= 0;
                            std::size_t fb = 0, tb = 0;
                            if (strata::hy4_flash::own::mem_info(&fb, &tb) == cudaSuccess && fb > 0) {
                                // Pass A: prefer full-layer Super-MoE (preserves prefetch_hits=41 & 64/64 0-diff parity).
                                // Pass B (46-1): Bounded <=128-expert double-buffered in-place TierPool SlabTierPoolStreamer
                                // activates AUTOMATICALLY (zero-env default-ON!) whenever full-layer 512e does not fit in
                                // VRAM (e.g. RTX 3060 12G Q3_K 1.45 GiB/layer, 2080 Ti 11G, 4080 16G Q3_K), keeping 100%
                                // GPU-side 0-ULP execution with strict 512 MiB VRAM guard (no CPU tail split, no OOM!).
                                static const int slab_v2_mode = [] {
                                    const char* v = std::getenv("STRATA_HY4_FLASH_SLAB_TIERPOOL_V2");
                                    return v != nullptr ? std::atoi(v) : 1;
                                }();
                                static const bool mixed_compact_optin = [] {
                                    const char* v = std::getenv("STRATA_HY4_FLASH_SUPER_MOE_MIXED");
                                    return v != nullptr && std::atoi(v) != 0;
                                }();
                                const bool enable_pass_b = (slab_v2_mode > 0) || mixed_compact_optin;
                                const int cands[5] = {super_moe_tok, 8192, 4096, 2048, 1024};
                                for (int allow_compact = (slab_v2_mode >= 2 ? 1 : 0); allow_compact < (enable_pass_b ? 2 : 1) && !use_super_moe; ++allow_compact) {
                                for (int ci = 0; ci < 5; ++ci) {
                                    const int raw_cand = cands[ci];
                                    if (ci > 0 && raw_cand >= cands[ci - 1]) continue;
                                    int cand = (int)std::min<std::size_t>((std::size_t)raw_cand, tokens.size());
                                    if (cand > chunk) cand = (cand / chunk) * chunk;
                                    if (cand <= chunk) continue;
                                    const bool cand_fm2 = moe_fused_v2_usable((int)sti_ge->type, (int)sti_ue->type,
                                                                              (int)sti_de->type, g.expert_dim,
                                                                              g.expert_ff, cand);
                                    const int rcap = (cand >= 4096) ? 16384 : 8192;
                                    const std::size_t mmq_need = cand_fm2
                                        ? latent_moe_fused_v2_scratch_bytes(g.expert_dim, g.expert_ff, g.n_experts, g.top_k, cand)
                                        : latent_moe_mmq_scratch_bytes(g.expert_dim, g.expert_ff, g.n_experts, g.top_k, cand, rcap);
                                    const std::size_t parts_need = cand_fm2 ? 0u
                                        : ((std::size_t)cand * (std::size_t)g.top_k * (std::size_t)g.expert_dim * sizeof(float));
                                    const std::size_t mb_need = (std::size_t)cand *
                                        (std::size_t)(2 * g.expert_dim + 2 * g.top_k + g.hc_mult + g.hidden_dim) * sizeof(float);
                                    const std::size_t sc_extra = mmq_need > wk_s.sc.cap[Scratch::kFfnSc]
                                        ? (mmq_need - wk_s.sc.cap[Scratch::kFfnSc]) : 0u;
                                    const std::size_t parts_extra = parts_need > lm.super_parts_bytes ? parts_need : 0u;
                                    const std::size_t mb_extra = (lm.moe_cap_tok >= cand && lm.moe_buf_count >= 1) ? 0u : mb_need;
                                    const std::size_t smoe_extra = sc_extra + parts_extra + mb_extra;
                                    const std::size_t slot_need = (!super_complete_layer && !wk_s.borrowed_layer &&
                                        (lm.owned_n_slots == 0 || lm.owned_slot_bytes < cur_lb)) ? std::max(cur_lb, max_lb) : 0u;
                                    const std::size_t slot_need_min = (!super_complete_layer && !wk_s.borrowed_layer &&
                                        (lm.owned_n_slots == 0 || lm.owned_slot_bytes < cur_lb)) ? cur_lb : 0u;
                                    const std::size_t need_slot = (fb > keep_b + smoe_extra + slot_need) ? slot_need : slot_need_min;
                                    const std::size_t cand_guard = (cand >= 16384) ? (512u << 20)
                                        : ((cand >= 8192) ? (256u << 20) : 0u);
                                    const bool fits_full = (slab_v2_mode < 2) &&
                                                           ((smoe_extra == 0 && need_slot == 0) ||
                                                            (fb > keep_b + smoe_extra + need_slot + cand_guard));
                                    int compact_slab_e = 0;
                                    int compact_ring_d = 1;
                                    bool want_slab_v2 = false;
                                    if (!fits_full) {
                                        if (!allow_compact || !cand_fm2 || !mixed_eligible || wk_s.borrowed_layer || per_exp_b == 0)
                                            continue;
                                        const std::size_t avail_for_slab = (fb > keep_b + smoe_extra + cand_guard)
                                            ? (fb - keep_b - smoe_extra - cand_guard) : 0u;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                                        if (slab_v2_mode > 0) {
                                            const std::size_t cur_ring_b = lm.slab_streamer.slab_vram_bytes();
                                            const std::size_t eff_avail = avail_for_slab + cur_ring_b;
                                            if (lm.slab_streamer.slab_experts() >= 64 &&
                                                lm.slab_streamer.expert_blob_bytes() >= per_exp_b) {
                                                compact_slab_e = lm.slab_streamer.slab_experts();
                                                compact_ring_d = lm.slab_streamer.ring_depth();
                                                want_slab_v2 = true;
                                            } else {
                                                // Prefer 2-slot double-buffered <=128e slab ring with >= 512 MiB guard,
                                                // gracefully stepping down to 1-slot 128e/96e/64e on ultra-tight 11-12 GB cards!
                                                const struct { int se; int rd; std::size_t guard; } plans[] = {
                                                    {128, 2, 512u << 20},
                                                    { 96, 2, 512u << 20},
                                                    { 64, 2, 384u << 20},
                                                    {128, 1, 384u << 20},
                                                    { 96, 1, 320u << 20},
                                                    { 64, 1, 256u << 20},
                                                };
                                                for (const auto& pl : plans) {
                                                    const std::size_t need_r = (std::size_t)pl.se * (std::size_t)pl.rd * per_exp_b + pl.guard;
                                                    if (eff_avail >= need_r) {
                                                        compact_slab_e = pl.se;
                                                        compact_ring_d = pl.rd;
                                                        want_slab_v2 = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if (!want_slab_v2) continue;
                                        } else
#endif
                                        {
                                            const std::size_t cur_slot_e = lm.owned_n_slots > 0 ? (lm.owned_slot_bytes / per_exp_b) : 0u;
                                            if (cur_slot_e >= 64) {
                                                compact_slab_e = (int)std::min<std::size_t>(cur_slot_e, (std::size_t)g.n_experts);
                                            } else {
                                                for (int sc : {256, 192, 128, 64}) {
                                                    const std::size_t sb = (std::size_t)sc * per_exp_b;
                                                    if (avail_for_slab > sb) { compact_slab_e = sc; break; }
                                                }
                                            }
                                            if (compact_slab_e < 64) continue;
                                        }
                                    }

                                    if (compact_slab_e > 0) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                                        if (want_slab_v2) {
                                            if (lm.slab_streamer.slab_experts() < compact_slab_e ||
                                                lm.slab_streamer.expert_blob_bytes() < per_exp_b) {
                                                lm.join_prefetch();
                                                lm.owned_slots[0].reset();
                                                lm.owned_slots[1].reset();
                                                lm.owned_slot_bytes = 0;
                                                lm.owned_n_slots = 0;
                                                lm.loaded = -1;
                                                lm.prefetched_layer = -1;
                                                own::SlabStreamerConfig scfg{};
                                                scfg.n_experts = g.n_experts;
                                                scfg.slab_experts = compact_slab_e;
                                                scfg.ring_depth = compact_ring_d;
                                                scfg.expert_blob_bytes = std::max(per_exp_b, max_lb / (std::size_t)std::max(1, g.n_experts));
                                                scfg.cpu_share_max_nt = 0;
                                                std::string serr;
                                                if (!lm.slab_streamer.init(scfg, serr)) {
                                                    continue;
                                                }
                                            }
                                            use_mixed_inplace_smoe = true;
                                            use_slab_v2_smoe = true;
                                            mixed_slab_cap = lm.slab_streamer.slab_experts();
                                        } else
#endif
                                        {
                                            const std::size_t sb = (std::size_t)compact_slab_e * per_exp_b;
                                            if (lm.owned_n_slots == 0 || lm.owned_slot_bytes < sb) {
                                                std::string serr;
                                                if (!lm_ensure_owned_slots(lm, gg_s, wk_s, nb, sb, sb, smoe_extra + cand_guard,
                                                                           /*try_two_slots=*/false, serr)) {
                                                    continue;
                                                }
                                            }
                                            use_mixed_inplace_smoe = true;
                                            mixed_slab_cap = (int)std::min<std::size_t>(lm.owned_slot_bytes / per_exp_b, (std::size_t)g.n_experts);
                                        }
                                    } else if (!super_complete_layer && !wk_s.borrowed_layer &&
                                        (lm.owned_n_slots == 0 || lm.owned_slot_bytes < cur_lb)) {
                                        std::string serr;
                                        if (!lm_ensure_owned_slots(lm, gg_s, wk_s, nb, cur_lb, max_lb, smoe_extra + cand_guard,
                                                                   /*try_two_slots=*/true, serr)) {
                                            continue;
                                        }
                                    }
                                    if (!lm.ensure_moe_buffers(cand, g.hidden_dim, g.expert_dim, g.top_k, g.hc_mult, 1))
                                        continue;
                                    if (parts_need > 0 && lm.super_parts_bytes < parts_need) {
                                        lm.super_parts = Buf(parts_need);
                                        if (!lm.super_parts.p) {
                                            cudaGetLastError();
                                            lm.super_parts_bytes = 0;
                                            continue;
                                        }
                                        lm.super_parts_bytes = parts_need;
                                    }
                                    cudaStream_t prev_s = wk_s.sc.active_stream;
                                    wk_s.sc.active_stream = lm.compute_stream;
                                    S mmq_sc = wk_s.sc.get(Scratch::kFfnSc, mmq_need);
                                    wk_s.sc.active_stream = prev_s;
                                    if (!mmq_sc.p) {
                                        cudaGetLastError();
                                        continue;
                                    }
                                    if (!use_mixed_inplace_smoe && !super_complete_layer && !wk_s.borrowed_layer &&
                                        lm.owned_n_slots == 1 && lm.prefetched_layer != il && lm.loaded != il) {
                                        std::size_t fb_up = 0, tb_up = 0;
                                        if (strata::hy4_flash::own::mem_info(&fb_up, &tb_up) == cudaSuccess &&
                                            fb_up > keep_b + max_lb + (256u << 20)) {
                                            std::string serr2;
                                            (void) lm_ensure_owned_slots(lm, gg_s, wk_s, nb, cur_lb, max_lb, 0, true, serr2);
                                        }
                                    }
                                    // Compact in-place TierPool + miss-slab Super-MoE activates automatically when
                                    // !fits_full (above), or when explicitly forced (=2) via STRATA_HY4_FLASH_SUPER_MOE_MIXED.
                                    // Keeping full-layer ping-pong H2D when fits_full preserves prefetch_hits=41 and 0-diff parity!
                                    if (!use_mixed_inplace_smoe && cand_fm2 && mixed_eligible) {
                                        static const int mixed_force = [] {
                                            const char* v = std::getenv("STRATA_HY4_FLASH_SUPER_MOE_MIXED");
                                            return v ? std::atoi(v) : 0;
                                        }();
                                        if (mixed_force >= 2) {
                                            std::size_t sc_cap = 0; int sc_ns = 0;
                                            (void) lm_weight_slot_ptr(lm, wk_s, 0, sc_cap, sc_ns);
                                            if (per_exp_b > 0 && sc_cap >= 64 * per_exp_b) {
                                                use_mixed_inplace_smoe = true;
                                                mixed_slab_cap = (int)std::min<std::size_t>(sc_cap / per_exp_b, (std::size_t)g.n_experts);
                                            }
                                        }
                                    }
                                    gpu0_mmq_ptr = mmq_sc.p;
                                    gpu0_mmq_bytes = mmq_need;
                                    eff_super_tok = cand;
                                    super_row_cap = cand_fm2 ? 0 : rcap;
                                    use_super_moe = true;
                                    use_sliced_super_moe = !cand_fm2;
                                    break;
                                }
                                }
                            }
                        }
                    }
                }
            }
            (void)mixed_slab_cap;
            if (use_super_moe) {
                ++lm.super_moe_layers;
                lm.super_moe_cap = std::max(lm.super_moe_cap, eff_super_tok);
                if (eff_super_tok >= 8192) g_v3_smoe_16k.fetch_add(1, std::memory_order_relaxed);
                auto& wk_s = *opt.dense->work;
                auto& gg_s = opt.dense->file->gg;
                // Avoid a 1-token tail inside superchunk (n==1 uses fused add_post_rms_streams_k in Full mode).
                std::size_t super_end = tokens.size();
                if ((super_end % (std::size_t)chunk) == 1) super_end -= 1;
                // Kick prefetch of non-peer layer il right now so H2D overlaps Pass 1(H0)!
                if (!use_mixed_inplace_smoe && !super_peer_layer && !super_complete_layer && lm.loaded != il && lm.prefetched_layer != il) {
                    std::size_t dummy_cap = 0; int ns = 0;
                    (void) lm_weight_slot_ptr(lm, wk_s, 0, dummy_cap, ns);
                    const int tgt = (ns >= 2) ? (lm.active_slot ^ 1) : 0;
                    lm_start_prefetch(lm, gg_s, wk_s, nb, g.n_experts, il, tgt, /*allow_single_slot=*/(ns == 1));
                }
                std::vector<int64_t> super_layer_counts((std::size_t)g.n_experts, 0);
                for (std::size_t b0 = 0; b0 < super_end; b0 += (std::size_t)eff_super_tok) {
                    std::size_t bN = std::min((std::size_t)eff_super_tok, super_end - b0);
                    const bool is_last_batch = (b0 + bN >= super_end && super_end == tokens.size());
                    // Pass 1: Attention + hc_pre_norm_q8 + router + routed_down + shared_expert across bN tokens
                    lm.moe_phase = LayerMajorCall::MoePhase::Prepare;
                    lm.moe_active_buf = 0;
                    for (std::size_t off = 0; off < bN; off += (std::size_t)chunk) {
                        const std::size_t at = b0 + off;
                        const std::size_t n = std::min((std::size_t)chunk, bN - off);
                        std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
                        ForwardOptions co = opt;
                        co.history = &history;
                        co.logits_last_only = n > (std::size_t)kGemmT;
                        const bool final_chunk = (at + n == tokens.size());
                        co.dfly = final_chunk ? opt.dfly : nullptr;
                        co.want_logits = false;
                        co.hidden_out = nullptr;
                        lm.moe_local_off = off;
                        lm.state_offset = at * width;
                        lm.state = lm.state_device ? nullptr : (lm.host_state ? lm.host_state + lm.state_offset : nullptr);
                        opt.cache->len = original + (int)at;
                        std::vector<float> row;
                        if (!forward_prefill(gguf_path, g, pack_dir, part, row, err, co)) {
                            lm.moe_phase = LayerMajorCall::MoePhase::Full;
                            opt.cache->len = original;
                            logits_out.clear();
                            return false;
                        }
                    }
                    lm.moe_phase = LayerMajorCall::MoePhase::Full;
                    // Pass 2: 0-ULP Bit-Exact bN-token Batched MoE (1 call per 2048-4096 tokens!)
                    auto& mb = lm.moe_buf[0];
                    if (super_peer_layer) {
                        if (!wk_s.peer->prefill_moe_begin(il, mb.routed_in.as<float>(), mb.ids.as<int32_t>(),
                                                          mb.rw.as<float>(), (int)bN, lm.compute_stream)) {
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe: peer prefill_moe_begin failed at block " + std::to_string(il);
                            return false;
                        }
                        if (il + 1 < nb && !(wk_s.peer && wk_s.peer->has_block(il + 1))) {
                            lm_start_prefetch(lm, gg_s, wk_s, nb, g.n_experts, il + 1, 0);
                        }
                        if (!wk_s.peer->prefill_moe_end(mb.latent.as<float>(), (int)bN, lm.compute_stream)) {
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe: peer prefill_moe_end failed at block " + std::to_string(il);
                            return false;
                        }
                    } else if (super_complete_layer) {
                        ExpertGroup rg_c{};
                        if (!wk_s.slices.resident_group(il, &rg_c)) {
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe: resident_group failed at block " + std::to_string(il);
                            return false;
                        }
                        const int base_e = wk_s.slices.block_base[(std::size_t) il];
                        ExpertGroup rg_off = rg_c;
                        rg_off.gate = static_cast<const char*>(rg_c.gate) + (std::size_t) base_e * rg_c.gate_stride;
                        rg_off.up   = static_cast<const char*>(rg_c.up)   + (std::size_t) base_e * rg_c.up_stride;
                        rg_off.down = static_cast<const char*>(rg_c.down) + (std::size_t) base_e * rg_c.down_stride;
                        if (!latent_moe_experts_mmq_sliced(mb.routed_in.as<float>(), rg_off,
                                                           (int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                                           g.expert_dim, g.expert_ff, g.n_experts, g.top_k, (int)bN,
                                                           mb.ids.as<int32_t>(), mb.rw.as<float>(), g.swiglu_clamp,
                                                           mb.latent.as<float>(), lm.super_parts.as<float>(), super_row_cap,
                                                           gpu0_mmq_ptr, gpu0_mmq_bytes, lm.compute_stream)) {
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe: resident sliced MMQ failed at block " + std::to_string(il);
                            return false;
                        }
                    } else if (use_mixed_inplace_smoe) {
                        // 46-1 (double-buffered SlabTierPoolStreamer) + C1 (legacy single-slot fallback):
                        // In-place TierPool resident binding + bounded <=128-expert miss-only slab streaming!
                        g_v3_smoe_mixed.fetch_add(1, std::memory_order_relaxed);
                        auto& slices = wk_s.slices;
                        const int E = g.n_experts;
                        if (lm.smoe_cnt_cap < E) {
                            lm.smoe_cnt_dev = Buf((std::size_t)E * sizeof(int32_t));
                            if (lm.smoe_cnt_host) { cudaFreeHost(lm.smoe_cnt_host); lm.smoe_cnt_host = nullptr; }
                            if (!lm.smoe_cnt_dev.p ||
                                cudaHostAlloc((void**)&lm.smoe_cnt_host, (std::size_t)E * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                                opt.cache->len = original; logits_out.clear();
                                err = "super-moe mixed: count buffer alloc failed"; return false;
                            }
                            lm.smoe_cnt_cap = E;
                        }
                        if (cudaMemsetAsync(lm.smoe_cnt_dev.p, 0, (std::size_t)E * sizeof(int32_t), lm.compute_stream) != cudaSuccess) {
                            opt.cache->len = original; logits_out.clear(); err = "super-moe mixed: count memset failed"; return false;
                        }
                        const int n_entries = (int)bN * g.top_k;
                        lm_count_expert_hits_k<<<(unsigned)((n_entries + 255) / 256), 256, 0, lm.compute_stream>>>(
                            mb.ids.as<int32_t>(), n_entries, E, lm.smoe_cnt_dev.as<int32_t>());
                        if (cudaMemcpyAsync(lm.smoe_cnt_host, lm.smoe_cnt_dev.p, (std::size_t)E * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, lm.compute_stream) != cudaSuccess ||
                            cudaStreamSynchronize(lm.compute_stream) != cudaSuccess) {
                            opt.cache->len = original; logits_out.clear(); err = "super-moe mixed: count D2H failed"; return false;
                        }
                        const int pi = slices.pool_of[(std::size_t)il];
                        const auto& pool = slices.pools[pi];
                        const TensorInfo* ts[3] = {sti_ge, sti_ue, sti_de};
                        std::size_t per[3] = {
                            hy4_tensor_payload_bytes(*sti_ge) / (std::size_t)E,
                            hy4_tensor_payload_bytes(*sti_ue) / (std::size_t)E,
                            hy4_tensor_payload_bytes(*sti_de) / (std::size_t)E
                        };
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                        if (use_slab_v2_smoe) {
                            std::vector<const void*> tier_p[3];
                            std::vector<const void*> host_p[3];
                            for (int r = 0; r < 3; ++r) {
                                tier_p[r].assign((std::size_t)E, nullptr);
                                host_p[r].assign((std::size_t)E, nullptr);
                            }
                            for (int e = 0; e < E; ++e) {
                                const int c = lm.smoe_cnt_host[e];
                                super_layer_counts[(std::size_t)e] += c;
                                if (c <= 0) continue;
                                const int sl = slices.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e];
                                if (sl >= 0) {
                                    for (int r = 0; r < 3; ++r)
                                        tier_p[r][(std::size_t)e] = static_cast<const char*>(slices.tier.p) + pool.plane[r] + (std::size_t)sl * pool.stride_r[r];
                                } else {
                                    for (int r = 0; r < 3; ++r)
                                        host_p[r][(std::size_t)e] = gg_s.at(gg_s.data_start() + ts[r]->offset + (std::size_t)e * per[r], per[r]);
                                }
                            }
                            const void* const* tier_ptrs[3] = {tier_p[0].data(), tier_p[1].data(), tier_p[2].data()};
                            const void* const* host_ptrs[3] = {host_p[0].data(), host_p[1].data(), host_p[2].data()};
                            own::SlabRunReport srep{};
                            auto copy_cb = [&](void* dst, const void* src, std::size_t rb, void* cst) -> bool {
                                return gg_s.copy_expert_async(dst, src, rb, static_cast<cudaStream_t>(cst)) == cudaSuccess;
                            };
                            auto comp_cb = [&](const void* const* hg, const void* const* hu, const void* const* hd,
                                               const std::int32_t* hmask, int /*n_active*/, int pass_idx, void* cst) -> bool {
                                return latent_moe_experts_fused_v2_mixed(
                                    mb.routed_in.as<float>(), hg, hu, hd, hmask,
                                    (int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                    g.expert_dim, g.expert_ff, E, g.top_k, (int)bN,
                                    mb.ids.as<int32_t>(), mb.rw.as<float>(), g.swiglu_clamp,
                                    mb.latent.as<float>(), gpu0_mmq_ptr, gpu0_mmq_bytes,
                                    cst, /*accumulate=*/pass_idx > 0);
                            };
                            own::SlabAdmit3PlaneFn admit_cb;
                            if (is_last_batch && !slices.pools_full) {
                                const char* admit = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
                                if (!admit || std::atoi(admit) != 0) {
                                    admit_cb = [&](const std::int32_t* s_ids, int n_slab,
                                                   const void* const* hg, const void* const* hu,
                                                   const void* const* hd, void* cst) {
                                        const int quota = lm_pool_layer_quota(slices, il);
                                        if (quota <= 0 || n_slab <= 0) return;
                                        std::vector<int32_t> sorted_ids(s_ids, s_ids + n_slab);
                                        std::stable_sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
                                            return super_layer_counts[(std::size_t)a] > super_layer_counts[(std::size_t)b];
                                        });
                                        const int take_q = std::min<int>(quota, (int)sorted_ids.size());
                                        auto& q_adm = slices.pools[pi];
                                        for (int qi = 0; qi < take_q; ++qi) {
                                            const int e_ad = sorted_ids[(std::size_t)qi];
                                            if (slices.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e_ad] >= 0) continue;
                                            if (q_adm.next_free >= q_adm.permanent_alloc()) break;
                                            const int dst_sl = q_adm.next_free++;
                                            const int key_ad = il * E + e_ad;
                                            const auto st_a = static_cast<cudaStream_t>(cst);
                                            if (cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[0] + (std::size_t)dst_sl * q_adm.stride_r[0],
                                                                hg[(std::size_t)e_ad], per[0], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess &&
                                                cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[1] + (std::size_t)dst_sl * q_adm.stride_r[1],
                                                                hu[(std::size_t)e_ad], per[1], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess &&
                                                cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[2] + (std::size_t)dst_sl * q_adm.stride_r[2],
                                                                hd[(std::size_t)e_ad], per[2], cudaMemcpyDeviceToDevice, st_a) == cudaSuccess) {
                                                slices.slot_of[(std::size_t)key_ad] = dst_sl;
                                                slices.key_of[q_adm.g0 + dst_sl] = key_ad;
                                                slices.used[q_adm.g0 + dst_sl] = 1;
                                                slices.async_map_dirty = true;
                                                slices.pring.tier_slot_dirty = true;
                                                ++slices.prefill_admitted;
                                            }
                                        }
                                    };
                                }
                            }
                            if (!lm.slab_streamer.execute_layer_3plane(
                                    per, tier_ptrs, host_ptrs, lm.smoe_cnt_host, comp_cb,
                                    lm.compute_stream, &srep, copy_cb, admit_cb)) {
                                opt.cache->len = original; logits_out.clear();
                                err = "super-moe slab_v2: execute_layer_3plane failed at block " + std::to_string(il);
                                return false;
                            }
                            if (srep.resident_experts_bound == 0 && srep.missed_experts_streamed == 0) {
                                (void) cudaMemsetAsync(mb.latent.p, 0, bN * (std::size_t)g.expert_dim * sizeof(float), lm.compute_stream);
                            }
                            lm.h2d += srep.bytes_copied_h2d;
                            if (is_last_batch && !slices.pools_full && slices.hot_cache) {
                                std::vector<int32_t> cnt32((std::size_t)E, 0);
                                for (int e = 0; e < E; ++e)
                                    cnt32[(std::size_t)e] = (int32_t)std::min<int64_t>(super_layer_counts[(std::size_t)e], INT32_MAX);
                                slices.heat.seed_from_prefill(il, E, cnt32.data(), (int64_t)super_end, g.top_k);
                            }
                        } else {
#endif
                        const ArchTuning at_c1 = detect_arch_tuning(own::engine_device());
                        const int t_cpu_cfg = [&]() {
                            if (const char* v = std::getenv("STRATA_HY4_FLASH_SUPER_MOE_CPU_TAIL")) return std::atoi(v);
                            return at_c1.super_moe_cpu_tail_max;
                        }();
                        cpu::NativeFmt cpu_fmt{};
                        std::string cpu_ferr;
                        const bool cpu_tail_avail = t_cpu_cfg > 0 && slices.cpu_experts != nullptr &&
                            !at_c1.unified_memory && !slices.ssd_active && (int)bN <= 8192 &&
                            CpuExperts::make_format((int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                                    g.expert_dim, g.expert_ff, g.swiglu_clamp, cpu_fmt, cpu_ferr, true);

                        std::vector<int> res_list, hot_miss_list, tail_miss_list;
                        res_list.reserve(E); hot_miss_list.reserve(E); tail_miss_list.reserve(128);
                        std::vector<uint8_t> is_tail((std::size_t)E, 0);
                        for (int e = 0; e < E; ++e) {
                            const int c = lm.smoe_cnt_host[e];
                            super_layer_counts[(std::size_t)e] += c;
                            if (c <= 0) continue;
                            const int sl = slices.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e];
                            if (sl >= 0) {
                                res_list.push_back(e);
                            } else if (cpu_tail_avail && c <= t_cpu_cfg) {
                                tail_miss_list.push_back(e);
                                is_tail[(std::size_t)e] = 1;
                            } else {
                                hot_miss_list.push_back(e);
                            }
                        }
                        const bool run_cpu_tail = cpu_tail_avail && (int)tail_miss_list.size() >= 8;
                        if (!run_cpu_tail && !tail_miss_list.empty()) {
                            for (int e : tail_miss_list) { is_tail[(std::size_t)e] = 0; hot_miss_list.push_back(e); }
                            tail_miss_list.clear();
                        }
                        std::vector<float> h_cpu_delta;
                        std::thread cpu_tail_thread;
                        std::atomic<bool> cpu_tail_ok{true};
                        if (run_cpu_tail) {
                            g_v3_smoe_cpu_tail.fetch_add((uint64_t)tail_miss_list.size(), std::memory_order_relaxed);
                            std::vector<int32_t> h_ids((std::size_t)n_entries);
                            std::vector<float> h_rw((std::size_t)n_entries);
                            std::vector<float> h_in((std::size_t)bN * (std::size_t)g.expert_dim);
                            if (cudaMemcpyAsync(h_ids.data(), mb.ids.p, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, lm.compute_stream) != cudaSuccess ||
                                cudaMemcpyAsync(h_rw.data(), mb.rw.p, h_rw.size() * sizeof(float), cudaMemcpyDeviceToHost, lm.compute_stream) != cudaSuccess ||
                                cudaMemcpyAsync(h_in.data(), mb.routed_in.p, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost, lm.compute_stream) != cudaSuccess ||
                                cudaStreamSynchronize(lm.compute_stream) != cudaSuccess) {
                                opt.cache->len = original; logits_out.clear();
                                err = "super-moe mixed: CPU tail D2H failed"; return false;
                            }
                            h_cpu_delta.assign((std::size_t)bN * (std::size_t)g.expert_dim, 0.0f);
                            cpu_tail_thread = std::thread([&, h_ids = std::move(h_ids), h_rw = std::move(h_rw), h_in = std::move(h_in)]() {
                                std::vector<float> parts((std::size_t)g.top_k * (std::size_t)g.expert_dim);
                                const uint64_t base_off[3] = {
                                    gg_s.data_start() + ts[0]->offset,
                                    gg_s.data_start() + ts[1]->offset,
                                    gg_s.data_start() + ts[2]->offset
                                };
                                std::string cerr;
                                for (std::size_t t = 0; t < bN; ++t) {
                                    const uint8_t* gp[16]; const uint8_t* up[16]; const uint8_t* dp[16];
                                    int ranks[16];
                                    int n_t = 0;
                                    for (int r = 0; r < g.top_k; ++r) {
                                        const int e = h_ids[t * (std::size_t)g.top_k + (std::size_t)r];
                                        if (e < 0 || e >= E || !is_tail[(std::size_t)e]) continue;
                                        const void* p0 = gg_s.at(base_off[0] + (uint64_t)e * per[0], per[0]);
                                        const void* p1 = gg_s.at(base_off[1] + (uint64_t)e * per[1], per[1]);
                                        const void* p2 = gg_s.at(base_off[2] + (uint64_t)e * per[2], per[2]);
                                        if (!p0 || !p1 || !p2) { cpu_tail_ok.store(false); return; }
                                        gp[n_t] = static_cast<const uint8_t*>(p0);
                                        up[n_t] = static_cast<const uint8_t*>(p1);
                                        dp[n_t] = static_cast<const uint8_t*>(p2);
                                        ranks[n_t] = r;
                                        ++n_t;
                                    }
                                    if (n_t == 0) continue;
                                    if (!slices.cpu_experts->compute(cpu_fmt, gp, up, dp, ranks, n_t,
                                                                     h_in.data() + t * (std::size_t)g.expert_dim,
                                                                     parts.data(), cerr)) {
                                        cpu_tail_ok.store(false); return;
                                    }
                                    float* dst_t = h_cpu_delta.data() + t * (std::size_t)g.expert_dim;
                                    for (int j = 0; j < n_t; ++j) {
                                        const int r = ranks[j];
                                        const float w = h_rw[t * (std::size_t)g.top_k + (std::size_t)r];
                                        const float* src_p = parts.data() + (std::size_t)r * (std::size_t)g.expert_dim;
                                        for (int d = 0; d < g.expert_dim; ++d) dst_t[d] += w * src_p[d];
                                    }
                                }
                            });
                        }

                        std::size_t slab_bytes = 0; int slab_ns = 0;
                        void* slab_base = lm_weight_slot_ptr(lm, wk_s, 0, slab_bytes, slab_ns);
                        const std::size_t per_sum = per[0] + per[1] + per[2];
                        const int slab_cap = (slab_base && per_sum > 0)
                            ? std::max(1, (int)std::min<std::size_t>(slab_bytes / per_sum, (std::size_t)E)) : 0;
                        if (!slab_base || slab_cap <= 0) {
                            if (cpu_tail_thread.joinable()) cpu_tail_thread.join();
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe mixed: no miss slab buffer available"; return false;
                        }
                        lm.join_prefetch();
                        lm.loaded = -1;
                        lm.prefetched_layer = -1;
                        std::vector<const void*> h_g((std::size_t)E, nullptr), h_u((std::size_t)E, nullptr), h_d((std::size_t)E, nullptr);
                        std::vector<int32_t> h_mask((std::size_t)E, -1);
                        bool first_pass = true;
                        std::size_t m_at = 0;
                        do {
                            std::fill(h_mask.begin(), h_mask.end(), int32_t(-1));
                            if (first_pass) {
                                for (int e : res_list) {
                                    const int sl = slices.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e];
                                    h_g[(std::size_t)e] = static_cast<const char*>(slices.tier.p) + pool.plane[0] + (std::size_t)sl * pool.stride_r[0];
                                    h_u[(std::size_t)e] = static_cast<const char*>(slices.tier.p) + pool.plane[1] + (std::size_t)sl * pool.stride_r[1];
                                    h_d[(std::size_t)e] = static_cast<const char*>(slices.tier.p) + pool.plane[2] + (std::size_t)sl * pool.stride_r[2];
                                    h_mask[(std::size_t)e] = e;
                                }
                            }
                            const std::size_t m_take = std::min<std::size_t>((std::size_t)slab_cap, hot_miss_list.size() - m_at);
                            if (m_take > 0) {
                                const std::size_t slab_off[3] = {0u, m_take * per[0], m_take * (per[0] + per[1])};
                                for (int r = 0; r < 3; ++r) {
                                    for (std::size_t j = 0; j < m_take;) {
                                        const int e0 = hot_miss_list[m_at + j];
                                        std::size_t run = 1;
                                        while (j + run < m_take && hot_miss_list[m_at + j + run] == e0 + (int)run) ++run;
                                        const std::size_t rb = run * per[r];
                                        const void* src = gg_s.at(gg_s.data_start() + ts[r]->offset + (std::size_t)e0 * per[r], rb);
                                        void* dst = static_cast<char*>(slab_base) + slab_off[r] + j * per[r];
                                        if (!src || gg_s.copy_expert_async(dst, src, rb, lm.compute_stream) != cudaSuccess) {
                                            if (cpu_tail_thread.joinable()) cpu_tail_thread.join();
                                            opt.cache->len = original; logits_out.clear();
                                            err = "super-moe mixed: miss slab H2D failed"; return false;
                                        }
                                        lm.h2d += rb;
                                        j += run;
                                    }
                                }
                                for (std::size_t j = 0; j < m_take; ++j) {
                                    const int e = hot_miss_list[m_at + j];
                                    h_g[(std::size_t)e] = static_cast<const char*>(slab_base) + slab_off[0] + j * per[0];
                                    h_u[(std::size_t)e] = static_cast<const char*>(slab_base) + slab_off[1] + j * per[1];
                                    h_d[(std::size_t)e] = static_cast<const char*>(slab_base) + slab_off[2] + j * per[2];
                                    h_mask[(std::size_t)e] = e;
                                }
                                if (is_last_batch && !slices.pools_full) {
                                    const char* admit = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
                                    if (!admit || std::atoi(admit) != 0) {
                                        const int quota = lm_pool_layer_quota(slices, il);
                                        if (quota > 0) {
                                            std::vector<int32_t> slab_ids;
                                            slab_ids.reserve(m_take);
                                            for (std::size_t j = 0; j < m_take; ++j) slab_ids.push_back(hot_miss_list[m_at + j]);
                                            std::stable_sort(slab_ids.begin(), slab_ids.end(), [&](int32_t a, int32_t b) {
                                                return super_layer_counts[(std::size_t)a] > super_layer_counts[(std::size_t)b];
                                            });
                                            const int take_q = std::min<int>(quota, (int)slab_ids.size());
                                            auto& q_adm = slices.pools[pi];
                                            for (int qi = 0; qi < take_q; ++qi) {
                                                const int e_ad = slab_ids[(std::size_t)qi];
                                                if (slices.slot_of[(std::size_t)il * (std::size_t)E + (std::size_t)e_ad] >= 0) continue;
                                                if (q_adm.next_free >= q_adm.permanent_alloc()) break;
                                                const int dst_sl = q_adm.next_free++;
                                                const int key_ad = il * E + e_ad;
                                                if (cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[0] + (std::size_t)dst_sl * q_adm.stride_r[0],
                                                                    h_g[(std::size_t)e_ad], per[0], cudaMemcpyDeviceToDevice, lm.compute_stream) == cudaSuccess &&
                                                    cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[1] + (std::size_t)dst_sl * q_adm.stride_r[1],
                                                                    h_u[(std::size_t)e_ad], per[1], cudaMemcpyDeviceToDevice, lm.compute_stream) == cudaSuccess &&
                                                    cudaMemcpyAsync(static_cast<char*>(slices.tier.p) + q_adm.plane[2] + (std::size_t)dst_sl * q_adm.stride_r[2],
                                                                    h_d[(std::size_t)e_ad], per[2], cudaMemcpyDeviceToDevice, lm.compute_stream) == cudaSuccess) {
                                                    slices.slot_of[(std::size_t)key_ad] = dst_sl;
                                                    slices.key_of[q_adm.g0 + dst_sl] = key_ad;
                                                    slices.used[q_adm.g0 + dst_sl] = 1;
                                                    slices.async_map_dirty = true;
                                                    slices.pring.tier_slot_dirty = true;
                                                    ++slices.prefill_admitted;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            const bool has_any_gpu = (first_pass && !res_list.empty()) || m_take > 0;
                            if (has_any_gpu) {
                                if (!latent_moe_experts_fused_v2_mixed(
                                        mb.routed_in.as<float>(), h_g.data(), h_u.data(), h_d.data(), h_mask.data(),
                                        (int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                        g.expert_dim, g.expert_ff, E, g.top_k, (int)bN,
                                        mb.ids.as<int32_t>(), mb.rw.as<float>(), g.swiglu_clamp,
                                        mb.latent.as<float>(), gpu0_mmq_ptr, gpu0_mmq_bytes,
                                        lm.compute_stream, /*accumulate=*/!first_pass)) {
                                    if (cpu_tail_thread.joinable()) cpu_tail_thread.join();
                                    opt.cache->len = original; logits_out.clear();
                                    err = "super-moe mixed: latent_moe_experts_fused_v2_mixed failed at block " + std::to_string(il);
                                    return false;
                                }
                            } else if (first_pass) {
                                (void) cudaMemsetAsync(mb.latent.p, 0, bN * (std::size_t)g.expert_dim * sizeof(float), lm.compute_stream);
                            }
                            m_at += m_take;
                            first_pass = false;
                        } while (m_at < hot_miss_list.size());

                        if (run_cpu_tail) {
                            if (cpu_tail_thread.joinable()) cpu_tail_thread.join();
                            if (!cpu_tail_ok.load()) {
                                opt.cache->len = original; logits_out.clear();
                                err = "super-moe mixed: concurrent CPU tail-miss compute failed"; return false;
                            }
                            const std::size_t lat_elems = bN * (std::size_t)g.expert_dim;
                            const std::size_t lat_bytes = lat_elems * sizeof(float);
                            if (lm.smoe_cpu_lat_bytes < lat_bytes) {
                                lm.smoe_cpu_lat_dev = Buf(lat_bytes);
                                lm.smoe_cpu_lat_bytes = lm.smoe_cpu_lat_dev.p ? lat_bytes : 0;
                            }
                            if (!lm.smoe_cpu_lat_dev.p ||
                                cudaMemcpyAsync(lm.smoe_cpu_lat_dev.p, h_cpu_delta.data(), lat_bytes,
                                                cudaMemcpyHostToDevice, lm.compute_stream) != cudaSuccess) {
                                opt.cache->len = original; logits_out.clear();
                                err = "super-moe mixed: CPU tail H2D failed"; return false;
                            }
                            lm_add_f32_inplace_k<<<(unsigned)((lat_elems + 255) / 256), 256, 0, lm.compute_stream>>>(
                                mb.latent.as<float>(), lm.smoe_cpu_lat_dev.as<float>(), lat_elems);
                        }
                        if (is_last_batch && !slices.pools_full && slices.hot_cache) {
                            std::vector<int32_t> cnt32((std::size_t)E, 0);
                            for (int e = 0; e < E; ++e)
                                cnt32[(std::size_t)e] = (int32_t)std::min<int64_t>(super_layer_counts[(std::size_t)e], INT32_MAX);
                            slices.heat.seed_from_prefill(il, E, cnt32.data(), (int64_t)super_end, g.top_k);
                        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                        }
#endif
                    } else {
                        std::size_t dummy_cap = 0; int ns = 0;
                        (void) lm_weight_slot_ptr(lm, wk_s, 0, dummy_cap, ns);
                        const bool kick_next_pf = !(il + 1 == nb - 1 && skip_all_final_ffn) && (ns >= 2);
                        if (!lm_load_layer_weights(lm, gg_s, wk_s, il, nb, g.n_experts,
                                                   g.expert_dim, g.expert_ff, lm.compute_stream, err, kick_next_pf,
                                                   /*allow_per_layer_stream=*/false, /*defer_admit=*/true)) {
                            opt.cache->len = original; logits_out.clear();
                            if (err.empty()) err = "super-moe: weight load declined at block " + std::to_string(il);
                            return false;
                        }
                        const bool mmq_ok = use_sliced_super_moe
                            ? latent_moe_experts_mmq_sliced(mb.routed_in.as<float>(), lm.group,
                                                            (int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                                            g.expert_dim, g.expert_ff, g.n_experts, g.top_k, (int)bN,
                                                            mb.ids.as<int32_t>(), mb.rw.as<float>(), g.swiglu_clamp,
                                                            mb.latent.as<float>(), lm.super_parts.as<float>(), super_row_cap,
                                                            gpu0_mmq_ptr, gpu0_mmq_bytes, lm.compute_stream)
                            : latent_moe_experts_mmq(mb.routed_in.as<float>(), lm.group, 0,
                                                     (int)sti_ge->type, (int)sti_ue->type, (int)sti_de->type,
                                                     g.expert_dim, g.expert_ff, g.n_experts, g.top_k, (int)bN,
                                                     mb.ids.as<int32_t>(), mb.rw.as<float>(), g.swiglu_clamp,
                                                     mb.latent.as<float>(), gpu0_mmq_ptr, gpu0_mmq_bytes,
                                                     lm.compute_stream, lm.identity.as<int32_t>(), g.n_experts);
                        if (!mmq_ok) {
                            opt.cache->len = original; logits_out.clear();
                            err = "super-moe: GPU0 latent_moe_experts_mmq failed at block " + std::to_string(il);
                            return false;
                        }
                        // ARCH-12: accumulate routing counts across ALL Super-MoE batches (zero host stall on
                        // resident/complete tiers) so BOTH admitted AND spilled hot experts get proportional
                        // Turn-1 warm heat via `strata::core::async_promo::seed_usage_from_prefill`!
                        if (lm.weights.p && !wk_s.slices.pools_full) {
                            std::vector<int32_t> batch_cnt;
                            prefill_moe_last_counts(g.n_experts, batch_cnt);
                            for (int e = 0; e < (int)batch_cnt.size() && e < g.n_experts; ++e)
                                super_layer_counts[(std::size_t)e] += batch_cnt[(std::size_t)e];
                        }
                        if (is_last_batch && lm.weights.p && !wk_s.slices.pools_full) {
                            if (wk_s.slices.hot_cache) {
                                std::vector<int32_t> cnt32((std::size_t)g.n_experts, 0);
                                for (int e = 0; e < g.n_experts; ++e)
                                    cnt32[(std::size_t)e] = (int32_t)std::min<int64_t>(super_layer_counts[(std::size_t)e], INT32_MAX);
                                wk_s.slices.heat.seed_from_prefill(il, g.n_experts, cnt32.data(), (int64_t)super_end, g.top_k);
                            }
                            const char* admit = std::getenv("STRATA_HY4_FLASH_PREFILL_ADMIT");
                            if (!admit || std::atoi(admit) != 0) {
                                const int quota = lm_pool_layer_quota(wk_s.slices, il);
                                if (quota > 0) {
                                    std::vector<int32_t> ranked(g.n_experts);
                                    for (int e = 0; e < g.n_experts; ++e) ranked[(std::size_t)e] = e;
                                    std::stable_sort(ranked.begin(), ranked.end(), [&](int32_t a, int32_t b) {
                                        if (super_layer_counts[(std::size_t)a] != super_layer_counts[(std::size_t)b])
                                            return super_layer_counts[(std::size_t)a] > super_layer_counts[(std::size_t)b];
                                        if (wk_s.slices.hot_cache) {
                                            return wk_s.slices.heat.score((std::size_t)il * (std::size_t)g.n_experts + (std::size_t)a) >
                                                   wk_s.slices.heat.score((std::size_t)il * (std::size_t)g.n_experts + (std::size_t)b);
                                        }
                                        return a < b;
                                    });
                                    ExpertSlices::PrefillRing bank;
                                    bank.dev = lm.weights.p;
                                    bank.plane[0] = (std::size_t)(static_cast<const char*>(lm.group.gate) - static_cast<const char*>(lm.weights.p));
                                    bank.plane[1] = (std::size_t)(static_cast<const char*>(lm.group.up)   - static_cast<const char*>(lm.weights.p));
                                    bank.plane[2] = (std::size_t)(static_cast<const char*>(lm.group.down) - static_cast<const char*>(lm.weights.p));
                                    bank.stride_r[0] = lm.group.gate_stride;
                                    bank.stride_r[1] = lm.group.up_stride;
                                    bank.stride_r[2] = lm.group.down_stride;
                                    wk_s.slices.prefill_ring_admit(bank, il, ranked, lm.compute_stream,
                                                                   /*identity_indexed=*/true, quota);
                                }
                                if (wk_s.borrow_phase == 1)
                                    for (int e = 0; e < g.n_experts; ++e)
                                        wk_s.borrowed_observed[(std::size_t)il * (std::size_t)g.n_experts + (std::size_t)e] = 1;
                            }
                        }
                        if (lm.slot_done_ev[lm.active_slot]) {
                            cudaEventRecord(lm.slot_done_ev[lm.active_slot], lm.compute_stream);
                            lm.slot_done_rec[lm.active_slot] = true;
                        }
                        // Even with 1 weight slot (16 GB cards!), Pass 3 of layer il and Pass 1 of layer il+1
                        // never read lm.weights — overlap layer il+1 H2D right behind Pass 3 + next Pass 1!
                        if (ns == 1 && is_last_batch && il + 1 < nb &&
                            !(il + 1 == nb - 1 && skip_all_final_ffn) &&
                            !(wk_s.peer && wk_s.peer->has_block(il + 1))) {
                            lm_start_prefetch(lm, gg_s, wk_s, nb, g.n_experts, il + 1, 0, /*allow_single_slot=*/true);
                        }
                    }
                    // Pass 3: routed_up + shexp + post_ffw_norm + hc_post -> lm.state_storage / lm.host_state
                    if (!lm_run_super_moe_pass3(lm, gg_s, opt.dense, g, il, 0, b0, bN, chunk, err)) {
                        opt.cache->len = original; logits_out.clear();
                        return false;
                    }
                }
                // Handle rare 1-token tail if tokens.size() % chunk == 1
                if (super_end < tokens.size()) {
                    const std::size_t at = super_end;
                    const std::size_t n = tokens.size() - at;
                    std::vector<int32_t> part(tokens.begin() + at, tokens.begin() + at + n);
                    ForwardOptions co = opt;
                    co.history = &history;
                    co.logits_last_only = n > (std::size_t)kGemmT;
                    co.dfly = opt.dfly;
                    co.want_logits = false;
                    co.hidden_out = nullptr;
                    lm.state_offset = at * width;
                    lm.state = nullptr;
                    opt.cache->len = original + (int)at;
                    std::vector<float> row;
                    if (!forward_prefill(gguf_path, g, pack_dir, part, row, err, co)) {
                        opt.cache->len = original; logits_out.clear(); return false;
                    }
                }
                continue;
            }
            for(std::size_t at=0;at<tokens.size();at+=(std::size_t)chunk){
                if (opt.cancel && opt.cancel()) {
                    lm.release_weights();
                    std::string cerr;
                    if (!cancel_prefill_restore(g, opt, original, lm.compute_stream, cerr)) {
                        err = cerr;
                        logits_out.clear();
                        return false;
                    }
                    if (opt.cancelled_out) *opt.cancelled_out = true;
                    err = "prefill cancelled";
                    logits_out.clear();
                    return false;
                }
                const std::size_t n=std::min((std::size_t)chunk,tokens.size()-at);
                std::vector<int32_t> part(tokens.begin()+at,tokens.begin()+at+n);
                ForwardOptions co=opt;
                co.cancel=nullptr;
                co.cancelled_out=nullptr;
                co.history=&history;
                // Keep the baseline head's multi-column arithmetic for a <=8-token tail, then
                // return only its last row to the superchunk caller.
                co.logits_last_only=n>(std::size_t)kGemmT;
                const bool final_layer = il == nb - 1;
                const bool final_chunk = at + n == tokens.size();
                lm.skip_dead_ffn = final_layer && (
                    skip_all_final_ffn ||
                    (!final_chunk && opt.want_logits && opt.logits_last_only &&
                     !opt.hidden_out && !opt.hidden_all_rows && !opt.on_block &&
                     !opt.teacher_state && !opt.on_routing && !opt.picture));
                // Selections belong to individual sparse layers. Collect the last row at each
                // of them, then publish the hidden state and complete the capture at the head.
                co.dfly = final_chunk ? opt.dfly : nullptr;
                co.want_logits = opt.want_logits && final_layer && final_chunk;
                co.hidden_out = nullptr;
                Buf tail_hidden;
                if (final_layer && opt.hidden_out) {
                    if (opt.hidden_all_rows || !opt.logits_last_only) {
                        co.hidden_all_rows = true;
                        co.hidden_out = opt.hidden_out + at * g.hidden_dim;
                    } else if (final_chunk) {
                        // The short-tail head computes all rows. Keep its arithmetic but
                        // copy only the last row to a caller with space for one.
                        if (!co.logits_last_only && n > 1) {
                            tail_hidden = Buf(n * g.hidden_dim * sizeof(float));
                            if (!tail_hidden.p) {
                                opt.cache->len = original;
                                err = "layer-major: short-tail hidden buffer allocation failed";
                                return false;
                            }
                        }
                        co.hidden_out = tail_hidden.p ? tail_hidden.as<float>() : opt.hidden_out;
                    }
                }
                lm.state_offset=at*width;lm.state=lm.host_state?lm.host_state+lm.state_offset:nullptr;opt.cache->len=original+(int)at;
                std::vector<float> row;
                if(!forward_prefill(gguf_path,g,pack_dir,part,row,err,co)){
                    opt.cache->len=original;logits_out.clear();return false;}
                const size_t last_row = co.logits_last_only ? 0 : n - 1;
                if (tail_hidden.p && cudaMemcpy(opt.hidden_out, co.hidden_out + last_row * g.hidden_dim,
                                                g.hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    opt.cache->len = original;
                    err = "layer-major: last hidden row copy failed";
                    return false;
                }
                if (co.want_logits) {
                    if (opt.device_logits_out)
                        *opt.device_logits_out += last_row * g.vocab_size;
                    else
                        logits_out.assign(row.end() - g.vocab_size, row.end());
                }
            }
        }
        const bool final_superchunk_exit = (!opt.dense || !opt.dense->work ||
                                            opt.dense->work->borrow_phase != 1 || !skip_all_final_ffn);
        if (final_superchunk_exit && opt.dense && opt.dense->work && opt.dense->work->peer &&
            opt.dense->work->peer->has_borrowed_dirty() && opt.dense->file) {
            opt.dense->work->peer->restore_borrowed_layers_async(make_peer_host_source(&opt.dense->file->gg));
            opt.dense->work->peer->wait_restore_borrowed_layers();
        }
        if (lm.compute_stream && cudaStreamSynchronize(lm.compute_stream) != cudaSuccess) {
            opt.cache->len=original;logits_out.clear();err="layer-major: compute stream sync failed";return false;
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (lm8k_active) {
            (void) lm8k_pipe.sync_end_of_superchunk();
        }
        if (lm8k_was_used) {
            const std::string banner = lm8k::format_layer_major_8k_banner(lm8k_plan, lm8k::layer_major_8k_stats());
            std::fprintf(stderr, "%s\n", banner.c_str());
        }
#endif
        opt.cache->len=original+(int)tokens.size();
        const auto pg_st = pgemm::stats();
        const auto idx_st = indexer_stats();
        const auto fm2_st = prefill_moe_v2_stats();
        const auto mat_st = mat_v2_stats();
        const auto mla_leg = own::mla_hmma_legacy_stats();
        std::fprintf(stderr,"HY4_FLASH_LAYER_MAJOR tokens=%zu chunk=%d layers=%d expert_h2d=%zu expert_d2d=%zu host_state=%zu device_state=%zu total_ms=%.3f streamed_experts=%d streamed_layers=%d super_moe_layers=%d super_moe_cap=%d prefetch_hits=%d weight_slots=%d pgemm_bkt=%llu pgemm_dec=%llu idx_fast=%llu idx_tc=%llu fm2_grp=%llu fm2_i8=%llu fm2_mxf=%llu fm2_q3k=%llu fm2_q2k=%llu d_bf16=%llu d_w8a8=%llu d_w8blk=%llu dead_f16_skip=%llu leg_tc=%llu leg_mla=%llu\n",
            tokens.size(),chunk,nb,lm.h2d,lm.d2d,lm.state_device?0:lm.state_bytes,lm.state_device?lm.state_bytes:0,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count(),
            (int)lm.stream_experts, lm.streamed_layers, lm.super_moe_layers, lm.super_moe_cap,
            lm.prefetch_hits, lm.max_weight_slots,
            (unsigned long long) pg_st.bucketed_launches, (unsigned long long) pg_st.decoded_tile_launches,
            (unsigned long long) idx_st.fast_select_hits, (unsigned long long) idx_st.tc_score_hits,
            (unsigned long long) fm2_st.group_launches,
            (unsigned long long) (fm2_st.int8_gu_launches + fm2_st.int8_down_launches),
            (unsigned long long) (fm2_st.mxfp8_gu_launches + fm2_st.mxfp8_down_launches),
            (unsigned long long) fm2_st.q3k_folded_launches,
            (unsigned long long) fm2_st.q2k_folded_launches,
            (unsigned long long) mat_st.bf16_direct_calls,
            (unsigned long long) mat_st.w8a8_q8_calls,
            (unsigned long long) mat_st.w8a8_arch_blocked,
            (unsigned long long) mat_st.dead_f16_skipped,
            (unsigned long long) (fm2_st.legacy_sm75_launches + fm2_st.legacy_sm70_launches),
            (unsigned long long) (mla_leg.sm75_launches + mla_leg.sm70_launches));
        return true;
    }
    g_poison = opt.poison_scratch;
    // Measure host-side work with wall-clock time.
    PhaseTime* pt = opt.timing;
    const auto t_call = std::chrono::steady_clock::now();
    auto tick = [](double& into, const std::chrono::steady_clock::time_point& from) {
        into += std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
    };
    cudaStream_t stream{};
    bool owns_stream = true;
    if (g_layer_major && g_layer_major->compute_stream) {
        stream = g_layer_major->compute_stream;
        owns_stream = false;
    } else {
        int dev = 0;
        cudaGetDevice(&dev);
        int prio_lo = 0, prio_hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess &&
            cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, prio_hi) == cudaSuccess) {
            // High-priority non-blocking compute stream for CUDA0.
        } else if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "forward_prefill: no CUDA stream";
            return false;
        }
    }
    struct StreamGuard {
        cudaStream_t s;
        bool owns = true;
        DenseResidency* packed_owner = nullptr;
        Scratch* sc = nullptr;
        cudaStream_t prev_sc_stream = nullptr;
        int exceptions = std::uncaught_exceptions();
        bool verify_barrier = false, completed = false;
        ~StreamGuard() {
            if (sc) sc->active_stream = prev_sc_stream;
            // Only the opt-in packed path arms this. Reuse the existing async abort protocol:
            // publish error first so already-enqueued GPU waiters can retire before any sync.
            if (packed_owner && std::uncaught_exceptions() > exceptions && packed_owner->work) {
                auto& wk = *packed_owner->work;
                wk.slices.async_fail(32, "dense arena forward exception");
                wk.slices.window_fail("forward exception");
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
                    cudaGraph_t unfinished = nullptr;
                    (void)cudaStreamEndCapture(s, &unfinished);
                    if (unfinished) (void)cudaGraphDestroy(unfinished);
                }
                wk.slices.stop_window();wk.slices.stop_async();
            }
            // An exception can interrupt the shared-expert branch before its join. A failed verify
            // must drain that stream too, before the caller resets or releases captured buffers.
            if (verify_barrier && !completed) strata::hy4_flash::own::device_sync();
            if (owns) cudaStreamDestroy(s);
        }
    } guard{stream, owns_stream};
    guard.verify_barrier = opt.exact_columns || opt.dfly != nullptr;

    // C5: Enable resident programmatic dependent launch on sm_90+ when supported (never on partial-VRAM async decode).
    const bool pdl_want = [&]() {
        if (!kernels::pdl_supported()) return false;
        const ArchTuning at_pdl = detect_arch_tuning(own::engine_device());
        const bool cfg = [] (bool def) {
            const char* v = std::getenv("STRATA_HY4_FLASH_PDL");
            return v ? (std::atoi(v) != 0) : def;
        }(at_pdl.resident_pdl_default);
        if (!cfg) return false;
        const bool is_res = (opt.dense && opt.dense->work && opt.dense->work->slices.complete);
        return is_res || tokens.size() > 1;
    }();
    if (pdl_want) g_v3_resident_pdl.fetch_add(1, std::memory_order_relaxed);
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~PdlScope() { kernels::pdl_scope() = prev; }
    } pdl_pass(pdl_want);

    const int n_embd = g.hidden_dim, hc = g.hc_mult, vocab = g.vocab_size;
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;   // the trunk; the draft block is separate

    // The dense weights, kept across calls when the caller asked for it - and with them the open file and
    // its mapping, which is the part a decode step cannot do without. One slot per trunk block and one more
    // for the embedding and head; `take` below fills a slot the first time it is asked for a name.
    DenseResidency* res = opt.dense;
    if (res != nullptr && (int) res->slots.size() != n_blocks + 1) {
        for (DenseResidency::Slot* s : res->slots) delete s;
        res->slots.clear();
        res->bytes = 0;
        for (int i = 0; i <= n_blocks; ++i) res->slots.push_back(new DenseResidency::Slot());
        if (res->work != nullptr) res->work->attn_graph.assign((std::size_t) n_blocks, nullptr);
    }
    std::unique_ptr<Gguf> own_gg;
    std::unique_ptr<DenseResidency::Work> own_work;
    if (res != nullptr) {
        if (res->file == nullptr) res->file = new DenseResidency::Open(gguf_path, opt.engram_path, opt.no_engram);
        if (res->work == nullptr) res->work = new DenseResidency::Work();
        if ((int) res->work->attn_graph.size() != n_blocks)
            res->work->attn_graph.assign((std::size_t) n_blocks, nullptr);
        // Invalidate per-layer attn_graph before multi-token scratch growth can change device addresses.
        // D5 + D9: Keep whole-token token_graph alive across prompts; its sc_pool.generation + KV +
        // vhead address check at capture/replay invalidates it automatically only if anything moved!
        if ((int) tokens.size() != res->work->captured_nt()) {
            for (cudaGraphExec_t& g : res->work->attn_graph)
                if (g != nullptr) {
                    cudaGraphExecDestroy(g);
                    g = nullptr;
                }
        }
    } else {
        own_gg.reset(new Gguf(gguf_path, opt.engram_path, opt.no_engram));
        own_work.reset(new DenseResidency::Work());
    }
    Gguf& gg = res != nullptr ? res->file->gg : *own_gg;
    DenseResidency::Work& wk = res != nullptr ? *res->work : *own_work;
    if (opt.cpu_workers > 0) wk.slices.configured_cpu_workers = opt.cpu_workers;
    if(!wk.slices.drain_window()){err="window service drain failed";return false;}
    // Prompt reuse does not itself invalidate window captures. Address generation,
    // KV identity, Engram buffer growth and indexer-mode changes do so below.
    Scratch& sc_pool = wk.sc;
    guard.sc = &sc_pool;
    guard.prev_sc_stream = sc_pool.active_stream;
    sc_pool.active_stream = stream;
    if (!gg.ok()) {
        err = "forward_prefill: cannot open " + gguf_path;
        return false;
    }
    const int nt = (int) tokens.size();
    if (nt <= 0) {
        err = "forward_prefill: no tokens";
        return false;
    }

    // The queries' absolute positions. For a prefill that is 0..nt-1; for decode it continues from the
    // cache, so RoPE and the causal mask see the real position instead of 0 again.
    const int base_pos = opt.cache != nullptr ? opt.cache->len : opt.first_pos;
    if (opt.cache != nullptr && opt.cache->elastic) {
        std::string kv_err;
        if (!kv_cache_ensure_mapped(*opt.cache, base_pos + nt, kv_err)) {
            // M3: Elastic KV grow failed -> Step 1: release temporary scratch + graphs & retry!
            prefill_moe_release();
            mat_ctx_release();
            wk.invalidate_token_graph();
            wk.invalidate_window_graphs();
            wk.invalidate_verify_graphs();
            for (auto& graph : wk.attn_graph) {
                if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
            }
            wk.sc.clear();
            wk.prefill_ws_live = false;
            wk.slices.prefill_ring_close();
            wk.slices.auto_pring = false;
            kv_err.clear();
            if (kv_cache_ensure_mapped(*opt.cache, base_pos + nt, kv_err)) {
                std::fprintf(stderr, "HY4_FLASH_KV_GROW_RECLAIM recovered=1 step=scratch target_len=%d\n", base_pos + nt);
            } else if (!g_layer_major && !wk.slices.pools_full && !wk.slices.exclusive &&
                       wk.slices.tier.p != nullptr && wk.slices.tier_capacity > (std::size_t(768) << 20)) {
                // M3 Step 2: Reclaim 512 MiB of cold expert tier slots so long-chat KV growth succeeds!
                (void) wk.slices.drain_window();
                wk.slices.stop_window();
                (void) wk.slices.drain_async();
                wk.slices.t1_pause();
                wk.slices.stop_async();
                (void) strata::hy4_flash::own::device_sync();
                const std::size_t shrink_b = std::size_t(512) << 20;
                const std::size_t new_budget = wk.slices.tier_capacity - shrink_b;
                auto saved_heat = wk.slices.heat;
                const int saved_cw = wk.slices.configured_cpu_workers;
                wk.slices.~ExpertSlices();
                new (&wk.slices) ExpertSlices();
                wk.slices.configured_cpu_workers = saved_cw;
                ForwardOptions shrink_opt = opt;
                shrink_opt.expert_vram_bytes = new_budget;
                open_expert_tier(wk.slices, gg, g, shrink_opt, wk.peer.get());
                if (!wk.slices.slot_of.empty() && saved_heat.size() == wk.slices.slot_of.size())
                    wk.slices.heat = std::move(saved_heat);
                wk.async_primed = false;
                kv_err.clear();
                if (!kv_cache_ensure_mapped(*opt.cache, base_pos + nt, kv_err)) {
                    err = kv_err;
                    return false;
                }
                std::fprintf(stderr, "HY4_FLASH_KV_GROW_RECLAIM recovered=1 step=cold_experts target_len=%d new_tier_mib=%zu\n",
                             base_pos + nt, wk.slices.tier_capacity >> 20);
            } else {
                err = kv_err;
                return false;
            }
        }
    }
    static const bool async_option = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_ASYNC_MOE"))
            return std::atoi(v) != 0;
        const char* pe = std::getenv("STRATA_DF_PDL");
        return !(pe != nullptr && std::atoi(pe) != 0);
    }();
    static const bool dfly_graph_option = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_GRAPH");
        if (v && std::atoi(v) == 0) return false;
        // These diagnostics read back or deliberately use a host-length attention loop.
        for (const char* name : {"STRATA_HY4_FLASH_DFLY_PQ_LOOP", "STRATA_HY4_FLASH_DFLY_PQ_CHECK",
                                 "STRATA_HY4_FLASH_DFLY_MOE_CHECK", "STRATA_HY4_FLASH_FUSED_CHECK",
                                 "STRATA_HY4_FLASH_SPLIT_CHECK", "STRATA_HY4_FLASH_SEL_DIAG"}) {
            const char* d = std::getenv(name);
            if (d && std::atoi(d) != 0) return false;
        }
        return true;
    }();
    const bool verify_prepare = dfly_graph_option && graphs_enabled() && opt.exact_columns &&
        opt.dfly != nullptr && opt.dfly->mode == DflyCapture::Mode::verify_window && nt >= 1 && nt <= DflyDrafter::kMaxK + 1 &&
        res != nullptr && opt.cache != nullptr && kv_format(*opt.cache) != kKvF32 && !g_layer_major &&
        !opt.picture && opt.rope_delta == 0 &&
        !opt.on_block && !opt.on_attn && !opt.on_routing && !opt.teacher_state && !pt && !opt.poison_scratch;
    // C7: Do NOT unconditionally throw away verify graphs on base_pos==0; verify_addr + verify_shape +
    // sc_pool.generation + rope_delta checks already invalidate whenever any device address/shape changes!
    static const int cpu_requested=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_CPU_MISS_MAX");return e?std::atoi(e):0;
    }();
    if(cpu_requested<0 || cpu_requested>16 || (cpu_requested && !async_option)) {
        err="STRATA_HY4_FLASH_CPU_MISS_MAX must be 0..16 and requires STRATA_HY4_FLASH_ASYNC_MOE=1";
        return false;
    }
    // Single-phase publication requires the device expert plan.
    static const bool single_phase = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ASYNC_SINGLE_PHASE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool device_plan_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ASYNC_DEVICE_PLAN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (single_phase && (!async_option || !device_plan_on)) {
        err = "forward_prefill: STRATA_HY4_FLASH_ASYNC_SINGLE_PHASE needs STRATA_HY4_FLASH_ASYNC_MOE=1 and "
              "STRATA_HY4_FLASH_ASYNC_DEVICE_PLAN=1 - without the device plan the wait-all route cannot "
              "distinguish an all-hit epoch from a real miss";
        return false;
    }
    // The mode is baked into captured graphs. Runtime changes require a clean request boundary.
    if (wk.single_phase != single_phase) {
        if (!wk.slices.drain_async()) { err = "single-phase transition drain failed"; return false; }
        for (auto& graph : wk.attn_graph) if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
        wk.invalidate_token_graph();
        wk.async_primed = false; wk.single_phase = single_phase;
        std::fprintf(stderr, "ASYNC_SINGLE_PHASE active=%d graphs_invalidated=1\n", (int) single_phase);
    }
    // Guard the combination of asynchronous expert scheduling and PDL.
    static const bool pdl_on = [] {
        const char* v = std::getenv("STRATA_DF_PDL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool async_allow_pdl = [] {
        const char* v = std::getenv("HY4_FLASH_ASYNC_ALLOW_PDL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (async_option && pdl_on && !async_allow_pdl) {
        err = "forward_prefill: STRATA_HY4_FLASH_ASYNC_MOE and STRATA_DF_PDL are not validated together - "
              "set HY4_FLASH_ASYNC_ALLOW_PDL=1 to run them anyway, or unset one of them";
        return false;
    }
    // D5 + D9: Drain async work before a prompt or fresh start, but keep wk.async_primed and
    // token_graph alive once warmed (token_path's generation/address check handles invalidation!)
    // so Token 1 after a prompt enters fast-path decode immediately with zero graph recapture!
    if(nt!=1 || base_pos==0) {
        if(!wk.warm || (!wk.slices.complete && wk.slices.slot_bytes == 0)) {
            wk.invalidate_token_graph();
            wk.async_primed=false;
        }
        if(!wk.slices.drain_async()){err="async MoE prefill drain failed";return false;}
    }
    // The captured set, on the other hand, only has to go when the WIDTH it was built for changes (or the
    // sequence restarts). While nothing is captured `captured_nt()` is 1, so for a T1-only capture policy
    // this fires on exactly the calls the old `nt!=1` test fired on.
    if(nt!=wk.captured_nt() || base_pos==0) {
        for(auto& graph:wk.attn_graph)if(graph){cudaGraphExecDestroy(graph);graph=nullptr;}
        wk.graph_nt=nt;
    }


    std::vector<int32_t> pos((std::size_t) nt);
    for (int i = 0; i < nt; ++i) pos[(std::size_t) i] = base_pos + i;
    S d_pos = sc_pool.get(Scratch::kPos, (std::size_t) nt * 4);
    if (g_layer_major == nullptr) {
        if (wk.pos_pin_cap < nt) {
            if (wk.pos_pin != nullptr) { cudaFreeHost(wk.pos_pin); wk.pos_pin = nullptr; wk.pos_pin_cap = 0; }
            const int want = std::max(nt, 512);
            if (cudaHostAlloc((void**) &wk.pos_pin, (std::size_t) want * sizeof(int32_t),
                              strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess) {
                wk.pos_pin_cap = want;
            } else {
                cudaGetLastError();
            }
        }
        if (wk.pos_pin != nullptr) {
            std::memcpy(wk.pos_pin, pos.data(), pos.size() * 4);
            cudaMemcpyAsync(d_pos.p, wk.pos_pin, pos.size() * 4, cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemcpy(d_pos.p, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        }
    }

    // Cached positions are absolute. Initialize the position table once to capacity.
    const int n_kv = opt.cache != nullptr ? opt.cache->len + nt : nt;
    const int kv_stride = opt.cache != nullptr ? opt.cache->max_tokens : n_kv;
    S d_kv_pos, d_len;
    if (opt.cache != nullptr) {
        if (opt.cache->len + nt > opt.cache->max_tokens) {
            err = "forward_prefill: the cache holds " + std::to_string(opt.cache->max_tokens) +
                  " positions and this call needs " + std::to_string(opt.cache->len + nt);
            return false;
        }
        d_kv_pos = sc_pool.get(Scratch::kKvPos, (std::size_t) kv_stride * 4);
        if (!res->kv_pos_filled) {
            std::vector<int32_t> kvp((std::size_t) kv_stride);
            for (int i = 0; i < kv_stride; ++i) kvp[(std::size_t) i] = i;
            cudaMemcpyAsync(d_kv_pos.p, kvp.data(), kvp.size() * 4, cudaMemcpyHostToDevice, stream);
            res->kv_pos_filled = true;
        }
        // The two counts the attention half needs that change every token: where to append, and how many
        // keys there now are. On the device so a captured graph can read them instead of baking them.
        const int32_t meta[2] = {(int32_t) opt.cache->len, (int32_t) (opt.cache->len + nt)};
        d_len = sc_pool.get(Scratch::kLen, 2 * sizeof(int32_t));
        if (g_layer_major == nullptr) {
            if (wk.meta_pin == nullptr) {
                if (cudaHostAlloc((void**) &wk.meta_pin, 2 * sizeof(int32_t),
                                  strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
                    cudaGetLastError();
                    wk.meta_pin = nullptr;
                }
            }
            if (wk.meta_pin != nullptr) {
                wk.meta_pin[0] = meta[0];
                wk.meta_pin[1] = meta[1];
                cudaMemcpyAsync(d_len.p, wk.meta_pin, sizeof meta, cudaMemcpyHostToDevice, stream);
            } else {
                cudaMemcpy(d_len.p, meta, sizeof meta, cudaMemcpyHostToDevice);
            }
        }
    }
    if (g_layer_major != nullptr) {
        fill_chunk_pos_meta_k<<<(unsigned)((nt + 255) / 256), 256, 0, stream>>>(
            d_pos.as<int32_t>(), opt.cache != nullptr ? d_len.as<int32_t>() : nullptr,
            (int32_t) base_pos, opt.cache != nullptr ? (int32_t) opt.cache->len : 0, (int32_t) nt);
        if (cudaGetLastError() != cudaSuccess) {
            err = "forward_prefill: layer-major position metadata launch failed";
            return false;
        }
    }

    const float rms_eps = g.rms_norm_eps, hc_eps = g.hc_eps, magnitude = g.hc_magnitude;

    DenseResidency::Slot* head_slot = res != nullptr ? res->slots[(std::size_t) n_blocks] : nullptr;
    std::size_t* budget = res != nullptr ? &res->bytes : nullptr;

    // F3: Resolve load-time BF16 -> Q8_0 dense trunk compression via the single unified decision function.
    if (!wk.warm && (res == nullptr || res->bytes == 0) && !gg.dense_arena_ready()) {
        resolve_dense_format_flags(gg, opt);
    }

    // 17I: Strictly opt-in non-destructive expert mask & router profiler (empty paths = 0-ULP stock).
    if (!opt.expert_mask_path.empty() && !wk.expert_mask_tried) {
        wk.expert_mask_tried = true;
        std::string merr;
        if (!wk.expert_mask.load_file(opt.expert_mask_path, n_blocks, g.n_experts, g.top_k, merr)) {
            err = "forward_prefill: --expert-mask: " + merr;
            return false;
        }
        if (wk.expert_mask.active()) {
            const std::size_t mb = static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(g.n_experts);
            wk.d_expert_mask = Buf(mb);
            if (!wk.d_expert_mask.p ||
                cudaMemcpy(wk.d_expert_mask.p, wk.expert_mask.raw_data(), mb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "forward_prefill: --expert-mask GPU upload failed";
                return false;
            }
            std::fprintf(stderr, "HY4_FLASH_EXPERT_MASK loaded=%s masked=%lld/%lld (%.1f%%)\n",
                         opt.expert_mask_path.c_str(), (long long)wk.expert_mask.masked_count(),
                         (long long)wk.expert_mask.total_experts(), 100.0 * wk.expert_mask.masked_fraction());
        }
    }
    if (!opt.expert_stats_out_path.empty() && !wk.expert_stats_active) {
        if (wk.expert_stats.init(n_blocks, g.n_experts, g.top_k)) {
            const std::size_t sb = wk.expert_stats.total_slots() * sizeof(ExpertStatSlot);
            wk.d_stats_prefill = Buf(sb);
            wk.d_stats_decode = Buf(sb);
            if (wk.d_stats_prefill.p && wk.d_stats_decode.p) {
                wk.expert_stats_active = true;
                std::fprintf(stderr, "HY4_FLASH_EXPERT_STATS active=1 layers=%d experts=%d\n", n_blocks, g.n_experts);
            }
        }
    }
    if (wk.expert_stats_active && (!g_layer_major || g_layer_major->layer == 0)) {
        if (nt > 1) wk.stats_pf_tokens += static_cast<uint64_t>(nt);
        else wk.stats_dec_tokens += static_cast<uint64_t>(nt);
    }

    // ---- the VRAM tier, opened once per residency, sized from the file's own strides.
    if (!wk.peer && own::peer_device() >= 0 && !init_peer_tier(wk.peer, gguf_path, gg, g, err)) return false;
    if (wk.slices.slot_bytes == 0) open_expert_tier(wk.slices, gg, g, opt, wk.peer.get());

    // Use one timestamp across all layers so layer-major prefill does not age early layers faster.
    // Defer speculative window heat until verification confirms the accepted rows.
    const bool defer_window_heat = !opt.picture && expert_window_enabled() && opt.speculative &&
        opt.decode_equivalent && nt > 1 && nt <= kWindowTokens && !g_layer_major && res &&
        opt.cache && base_pos > 0 && !wk.slices.complete;
    if (wk.slices.hot_cache && !defer_window_heat && !(auto_chunk_on() && !g_auto_dispatch && nt>kGemmT) && (!g_layer_major || g_layer_major->layer==0)) wk.slices.heat.advance_tokens((uint64_t)nt);

    // Preload all trunk experts when the tier can hold them.
    if (wk.slices.pools_full && !wk.slices.complete) {
        std::vector<std::string> prefixes((std::size_t) n_blocks);
        for (int il = 0; il < n_blocks; ++il) prefixes[(std::size_t) il] = blk(il);
        wk.slices.prefill_all(gg, prefixes);
    }

    static const bool pin_expert_mmap = [] {
        const char* p = std::getenv("STRATA_HY4_FLASH_PIN_EXPERT_MMAP");
        if (p != nullptr) return std::atoi(p) != 0;
        const auto at_p = detect_arch_tuning(own::engine_device());
        return !at_p.unified_memory && !g_ssd_store_active.load(std::memory_order_relaxed);
    }();
    static const bool prefill_direct_dma = [] {
        const char* v=std::getenv("STRATA_HY4_FLASH_PREFILL_DIRECT_DMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!opt.resident_experts && pin_expert_mmap && (async_option || (nt>1 && prefill_direct_dma)) &&
        !wk.slices.pools_full && !gg.expert_pin_attempted()) {
        std::vector<std::pair<uint64_t, std::size_t>> tensors;
        const char* roles[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int il = 0; il < n_blocks; ++il) {
            if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
            if (wk.peer && wk.peer->has_block(il)) continue;
            for (const char* role : roles) {
                const TensorInfo* t = gg.info(blk(il) + role);
                if (!t) { err = "pin expert mmap: missing expert tensor"; return false; }
                tensors.emplace_back(gg.data_start() + t->offset, (std::size_t) hy4_tensor_payload_bytes(*t));
            }
        }
        // After the ordinary file warmup, but before the initial prompt computation. Failures
        // leave no partial registration and preserve staged supply; startup costs remain visible.
        if (!gg.pin_expert_ranges(tensors))
            std::fprintf(stderr, "HY4_FLASH_PIN_EXPERT_MMAP initialization unavailable; using staged copies\n");
    }

    static const bool dense_arena_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DENSE_ARENA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (dense_arena_on) {
        guard.packed_owner = res;
        if (gg.dense_arena_failed()) { err="dense arena is failed; recreate the engine"; return false; }
    }
    if (dense_arena_on && !gg.dense_arena_ready()) {
        if (!res || res->bytes != 0 || wk.warm) {
            err = "dense arena requires a fresh persistent DenseResidency"; return false;
        }
        static const char* const suffixes[] = {
            "attn_gate.weight",
            "attn_k_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_sinks.weight",
            "attn_v_b.weight",
            "engram_gate.weight",
            "engram_hc_scale.weight",
            "engram_kv.weight",
            "engram_kv_b.weight",
            "engram_lookup_norm.weight",
            "engram_pre_gamma.weight",
            "exp_probs_b.bias",
            "ffn_down.weight",
            "ffn_down_shexp.weight",
            "ffn_gate.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_norm.weight",
            "ffn_routed_down.weight",
            "ffn_routed_up.weight",
            "ffn_up.weight",
            "ffn_up_shexp.weight",
            "hc_attn_base.weight",
            "hc_attn_fn.weight",
            "hc_attn_scale.weight",
            "hc_ffn_base.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_scale.weight",
            // Enumerate indexer weights only for sparse attention blocks.
            "indexer.attn_k.weight",
            "indexer.attn_q_b.weight",
            "indexer.k_norm.weight",
            "indexer.proj.weight",
            "indexer_compressor_ape.weight",
            "indexer_compressor_gate.weight",
            "indexer_compressor_norm.weight",
            "indexer_compressor_value.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight"
        };
        const bool skip_lm_w = (wk.peer != nullptr && wk.peer->has_lm_head_tp());
        const bool skip_attn_w = (wk.peer != nullptr && wk.peer->has_attn_tp());
        std::vector<std::string> names = {"output_hc_base.weight", "output_hc_fn.weight", "output_hc_scale.weight", "output_norm.weight", "token_embd.weight"};
        if (!skip_lm_w) names.push_back("output.weight");
        for (int il = 0; il < n_blocks; ++il)
            for (const char* suffix : suffixes) {
                if (skip_attn_w && (std::strcmp(suffix, "attn_gate.weight") == 0 ||
                                    std::strcmp(suffix, "attn_output.weight") == 0))
                    continue;
                names.push_back(blk(il) + suffix);
            }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        if (!gg.prepare_dense_arena(names, err)) return false;
    }
    // C9 L2 AccessPolicyWindow: strictly opt-in (`STRATA_HY4_FLASH_L2_PERSIST_WINDOW=1`).
    // Rule-2 silicon A/B across PRO 6000 (96G), RTX 5080 (16G), and RTX 5070 (12G) proved pinning
    // dense_arena[0..60 MiB] locks L2 onto layer 0 / embeddings and starves layers 1..41 MoE & MLA KV
    // (-3.1% TG on PRO 6000 Q3_K, -0.8% on PRO 6000 IQ2_XXS, -18.7% on RTX 5070).
    static const bool c9_l2_window_optin = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_L2_PERSIST_WINDOW");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (c9_l2_window_optin && gg.dense_arena_ready() && gg.dense_arena_bytes() > 0 &&
        sm120_moe::stats().l2_pin_calls == 0) {
        const auto at_l2 = detect_arch_tuning(own::engine_device());
        int want_l2_mib = at_l2.l2_persist_mib;
        if (const char* l2e = std::getenv("STRATA_HY4_FLASH_L2_PERSIST_MIB")) {
            want_l2_mib = std::max(0, std::atoi(l2e));
        }
        if (want_l2_mib > 0 && at_l2.cc >= 80) {
            const std::size_t pin_b = std::min<std::size_t>(
                static_cast<std::size_t>(want_l2_mib) << 20, gg.dense_arena_bytes());
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (at_l2.cc == 89) {
                if (ada_fp8::pin_l2_persist_window(stream, gg.dense_arena_ptr(), pin_b, 1.0f, own::engine_device())) {
                    const auto ast = ada_fp8::stats();
                    g_v3_l2_persist_mib.store(ast.l2_pinned_bytes >> 20, std::memory_order_relaxed);
                    std::fprintf(stderr, "HY4_FLASH_ADA_L2_WINDOW pinned_mib=%zu hit_prop=Persisting arch=%s\n",
                                 static_cast<std::size_t>(ast.l2_pinned_bytes >> 20), at_l2.name);
                }
            } else
#endif
            if (sm120_moe::set_l2_persist_window(stream, gg.dense_arena_ptr(), pin_b, 1.0f, own::engine_device())) {
                const auto l2st = sm120_moe::stats();
                g_v3_l2_persist_mib.store(l2st.l2_pinned_bytes >> 20, std::memory_order_relaxed);
                std::fprintf(stderr, "HY4_FLASH_C9_L2_WINDOW pinned_mib=%zu hit_prop=Persisting arch=%s\n",
                             static_cast<std::size_t>(l2st.l2_pinned_bytes >> 20), at_l2.name);
            }
        }
    }

    // Resolve automatic chunking AFTER the real dense/expert allocations, before mutating KV or
    // indexer contents. Recursive calls perform the original numerical path at the chosen extent.
    if(auto_chunk_on() && !g_auto_dispatch && !opt.wide_verify && nt>kGemmT) {
        if(!res || !opt.cache || !dense_arena_on || opt.on_block || opt.teacher_state ||
           opt.on_routing || opt.poison_scratch || (opt.want_logits && !opt.logits_last_only)) {
            err="automatic prefill chunk requires dense arena, cached last-row inference and no hooks";
            return false;
        }
        std::size_t free_bytes=0,total_bytes=0;
        if(strata::hy4_flash::own::mem_info(&free_bytes,&total_bytes)!=cudaSuccess){err="automatic chunk: memory query failed";return false;}
        std::int64_t heads=0;int slots=0;std::size_t layer_bytes=0;
        for(int pi=0;pi<wk.slices.n_pools;++pi)slots=std::max(slots,wk.slices.pools[pi].n);
        for(int il=0;il<n_blocks;++il){
            heads=std::max<std::int64_t>(heads,g.layers[il].n_heads);
            if(g.layers[il].expert_ordinal>=0){
                std::size_t bytes=0;
                for(const char* role:{"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"}){
                    const auto* ti=gg.info(blk(il)+role);
                    if(!ti){err="automatic chunk: missing expert tensor";return false;}
                    bytes+=hy4_tensor_payload_bytes(*ti);
                }
                layer_bytes=std::max(layer_bytes,bytes);
            }
        }
        const std::int64_t widest=std::max<std::int64_t>({(std::int64_t)n_embd*hc,g.q_lora_rank,g.v_head_dim*heads,g.dense_ff});
        const std::int64_t welems=std::max<std::int64_t>((std::int64_t)g.dense_ff*n_embd,(std::int64_t)g.q_lora_rank*g.qk_head_dim*heads);

        std::size_t lendable=0;
        if(allow_borrow && !wk.slices.pools_full){
            if(!layer_major_on()){err="prefill borrow currently requires layer-major";return false;}
            const char* pe=std::getenv("STRATA_HY4_FLASH_PREFILL_LEND_PCT");const int pct=pe?std::atoi(pe):90;
            if(pct<1||pct>100){err="prefill lend percent must be 1..100";return false;}
            std::size_t smallest=SIZE_MAX;
            for(int pi=0;pi<wk.slices.n_pools;++pi){const auto& q=wk.slices.pools[pi];smallest=std::min(smallest,q.slot_bytes?q.slot_bytes:(q.stride_r[0]+q.stride_r[1]+q.stride_r[2]));}
            const auto arena=wk.slices.tier_capacity;
            if(arena>128*smallest)lendable=std::min(arena/100*pct,arena-128*smallest);
        }
        int chosen=0;std::size_t selected_need=0;
        // A loan spans all outer chunks of one prompt. Keep its already-provisioned compute
        // extent until logits return the loan; replanning against its own live backend would
        // double-charge startup headroom and change numerical shapes halfway through a prompt.
        if(wk.auto_prompt_chunk>0)chosen=wk.auto_prompt_chunk;
        else if(allow_borrow && wk.borrow_phase==1)
            chosen=std::min(auto_chunk_cap(),wk.borrow_tokens);
        for(int candidate:{8192,4096,2048,1024,512,256,128}){
            if(chosen)break;
            if(candidate>auto_chunk_cap())continue;
            const int ct=std::min(candidate,nt);
            const bool relayout=allow_borrow && !wk.slices.pools_full &&
                (wk.borrow_phase!=1 || ct>wk.borrow_tokens);
            std::size_t available=free_bytes;
            const auto owned=mat_ctx_owned_bytes();
            if(relayout){
                // These allocations are synchronously released before the new phase allocates.
                // Credit only owned buffers; borrowed views are already inside the expert arena.
                available+=owned;
                for(int i=0;i<Scratch::kCount;++i)if(sc_pool.buf[i].owns)available+=sc_pool.cap[i];
                for(auto n:wk.async_engram_rows_cap)available+=n;
                for(auto n:wk.async_engram_valid_cap)available+=n;
            }
            const int logit_rows = relayout ? kGemmT : opt.want_logits ? 1 : 0;
            const int min_head_rows = relayout ? kGemmT : 1;
            const int head_rows = opt.hidden_all_rows || (opt.hidden_out && !opt.logits_last_only)
                ? std::max(ct,min_head_rows) : min_head_rows;
            const auto plan=prefill_workspace_plan(gg,g,ct,kv_stride,base_pos,head_rows,slots,
                                                  layer_major_on() || wk.slices.complete,logit_rows,opt.cache);
            // Scratch growth constructs the replacement before freeing the old slot. Account for
            // that transient as well as final growth, rather than silently exceeding the budget.
            std::size_t need=0,overlap=0;
            for(int i=0;i<Scratch::kCount;++i)if(plan[i]>sc_pool.cap[i]){
                need+=plan[i]-sc_pool.cap[i];overlap=std::max(overlap,sc_pool.cap[i]);
            }
            need+=overlap;
            if(allow_borrow && !wk.slices.pools_full){
                // The arena already includes the currently borrowed scratch. Count its complete
                // replacement, not just growth, before crediting the lending capacity once.
                need=0;for(auto bytes:plan)need+=(bytes+255)&~std::size_t(255);
            }
            const auto mat=mat_ctx_plan_bytes(ct,widest,welems);
            if(relayout)need+=mat;else if(mat>owned)need+=mat-owned;
            if(!wk.slices.complete)need+=layer_major_on()?layer_bytes:layer_bytes/8; // whole layer or <=64-expert ring
            if(!wk.idx && g.idx_kpool>0){
                int sparse=0;for(const auto& l:g.layers)if(l.attention!=Attention::Sliding)++sparse;
                need+=(std::size_t)sparse*g.idx_key_dim*4*((kv_stride+g.idx_kpool-1)/g.idx_kpool+1+2*g.idx_kpool);
            }
            if(async_option && !opt.no_engram && !(res != nullptr && res->file != nullptr && res->file->no_engram))
                for(int il=0;il<n_blocks;++il)if(g.layers[il].engram_table>=0){
                const std::size_t rows=(std::size_t)g.engram_heads*g.engram_head_dim*ct*4,valid=(std::size_t)g.engram_heads*ct*4;
                const auto rc=il<(int)wk.async_engram_rows_cap.size()?wk.async_engram_rows_cap[il]:0;
                const auto vc=il<(int)wk.async_engram_valid_cap.size()?wk.async_engram_valid_cap[il]:0;
                if(relayout || rows>rc)need+=rows; if(relayout || valid>vc)need+=valid;
            }
            // The super-chunk residual is allocated separately after entering the loan. It must
            // fit OUTSIDE the expert arena; do not count it as borrowed scratch or reclaimable state.
            if(layer_major_on() && layer_major_state_device((std::size_t)n_embd*hc*nt*sizeof(float)) &&
               (nt>candidate || allow_borrow))
                need+=(std::size_t)n_embd*hc*nt*sizeof(float);
            // cuBLAS/MMQ internal allocations, small maps/events and allocator rounding.
            need+=512ull<<20;

            std::size_t scratch_bytes=0;for(auto bytes:plan)scratch_bytes+=(bytes+255)&~std::size_t(255);
            const auto loan_bytes=scratch_bytes+layer_bytes;
            const bool fits_loan=!allow_borrow || wk.slices.pools_full ||
                (loan_bytes<=lendable && need>=loan_bytes && need-loan_bytes<=available);
            if(need<=available+lendable && fits_loan){
                chosen=candidate;selected_need=need;break;
            }
        }
        if(!chosen){err="automatic chunk: even 128 tokens do not fit beside the expert tier; lower expert budget";return false;}
        std::fprintf(stderr,"HY4_FLASH_PREFILL_AUTO tokens=%d chunk=%d free=%zu planned_extra=%zu lendable=%zu layer_major=%d\n",
                     nt,chosen,free_bytes,selected_need,lendable,(int)layer_major_on());
        wk.auto_prompt_chunk=chosen;
        struct AutoScope{~AutoScope(){g_auto_dispatch=false;g_auto_chunk=0;}}auto_scope;
        g_auto_dispatch=true;g_auto_chunk=chosen;
        if(layer_major_on() || nt<=chosen)
            return forward_prefill(gguf_path,g,pack_dir,tokens,logits_out,err,opt);
        // Chunk-major remains available as the exact same selected-chunk reference.
        std::vector<int32_t> history;
        if(base_pos>0){
            if(!opt.history || opt.history->size()<(std::size_t)base_pos){err="automatic chunk: prefix history missing";return false;}
            history.assign(opt.history->begin(),opt.history->begin()+base_pos);
        }
        history.insert(history.end(),tokens.begin(),tokens.end());logits_out.clear();
        for(std::size_t at=0;at<tokens.size();at+=chosen){
            if (opt.cancel && opt.cancel()) {
                std::string cerr;
                if (!cancel_prefill_restore(g, opt, base_pos, stream, cerr)) {
                    err = cerr; logits_out.clear(); return false;
                }
                if (opt.cancelled_out) *opt.cancelled_out = true;
                err = "prefill cancelled"; logits_out.clear(); return false;
            }
            const std::size_t count=std::min((std::size_t)chosen,tokens.size()-at);
            std::vector<int32_t> part(tokens.begin()+at,tokens.begin()+at+count);std::vector<float> row;
            auto co=opt;co.history=&history;co.want_logits=opt.want_logits&&at+count==tokens.size();
            bool child_cancelled=false;
            co.cancelled_out=&child_cancelled;
            co.dfly = at + count == tokens.size() ? opt.dfly : nullptr;
            co.logits_last_only=opt.logits_last_only;
            if (opt.hidden_out) {
                if (opt.hidden_all_rows || !opt.logits_last_only)
                    co.hidden_out = opt.hidden_out + at * n_embd;
                else if (at + count != tokens.size())
                    co.hidden_out = nullptr;
            }
            if(!forward_prefill(gguf_path,g,pack_dir,part,row,err,co)){
                if (child_cancelled && opt.cancelled_out) *opt.cancelled_out = true;
                logits_out.clear();return false;
            }
            // Serving may return logits directly on the GPU. Only a host caller
            // has a vector to move; the callee already published the device view.
            if(co.want_logits && !opt.device_logits_out) logits_out=std::move(row);
        }
        return true;
    }


    if(allow_borrow){
        if(!layer_major_on()){err="prefill borrow currently requires layer-major";return false;}
        const auto before=sc_pool.generation;
        if(!prefill_phase_transition(res,g,opt,(!opt.wide_verify && nt>kGemmT)||g_layer_major,nt,stream,err))return false;
        // The transition clears persistent scratch. Reacquire the positions and device metadata;
        // no earlier GPU computation in this call has consumed them.
        if(sc_pool.generation!=before){
        d_pos=sc_pool.get(Scratch::kPos,(std::size_t)nt*4);
        d_kv_pos=sc_pool.get(Scratch::kKvPos,(std::size_t)kv_stride*4);
        if(!res->kv_pos_filled){std::vector<int32_t> kp(kv_stride);for(int i=0;i<kv_stride;++i)kp[i]=i;
            if(cudaMemcpyAsync(d_kv_pos.p,kp.data(),kp.size()*4,cudaMemcpyHostToDevice,stream)!=cudaSuccess){err="prefill borrow: KV positions failed";return false;}res->kv_pos_filled=true;}
        d_len=sc_pool.get(Scratch::kLen,8);
        if (g_layer_major != nullptr) {
            fill_chunk_pos_meta_k<<<(unsigned)((nt + 255) / 256), 256, 0, stream>>>(
                d_pos.as<int32_t>(), d_len.as<int32_t>(),
                (int32_t) base_pos, (int32_t) base_pos, (int32_t) nt);
            if (cudaGetLastError() != cudaSuccess) {
                err = "prefill borrow: layer-major position metadata launch failed";
                return false;
            }
        } else {
            if(cudaMemcpyAsync(d_pos.p,pos.data(),pos.size()*4,cudaMemcpyHostToDevice,stream)!=cudaSuccess){err="prefill borrow: position upload failed";return false;}
            const int32_t meta[2]={base_pos,base_pos+nt};
            if(cudaMemcpyAsync(d_len.p,meta,8,cudaMemcpyHostToDevice,stream)!=cudaSuccess){err="prefill borrow: metadata upload failed";return false;}
        }
        }
    }
    // Allocate only after dense/tier setup and the prefill loan transition. The outer owner
    // survives scratch relayouts, layer boundaries and small tails; no captured decode uses it.
    if (!g_layer_major && res && res->work && res->work->peer &&
        res->work->peer->has_borrowed_dirty() && res->file) {
        res->work->peer->restore_borrowed_layers_async(make_peer_host_source(&res->file->gg));
        if (!res->work->peer->wait_restore_borrowed_layers()) {
            err = "peer borrowed layer restore failed before single-chunk pass";
            return false;
        }
    }
    if(g_layer_major && g_layer_major->state_device){
        auto& lm=*g_layer_major;
        if(!lm.state_storage.p)lm.state_storage=Buf(lm.state_bytes);
        if(!lm.state_storage.p){
            cudaGetLastError();
            lm.state_device=false;
            if(!lm.host_state && cudaHostAlloc((void**)&lm.host_state,lm.state_bytes,strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess){
                err="layer-major: activation buffer allocation failed";return false;
            }
            lm.state=lm.host_state+lm.state_offset;
        } else {
            lm.state=lm.state_storage.as<float>()+lm.state_offset;
        }
    }
    // ---- the embedding, broadcast into all hc streams
    S state = sc_pool.get(Scratch::kState, (std::size_t) n_embd * hc * nt * 4);
    if(g_layer_major && g_layer_major->layer>0){
        if(!lm_state_load_to_dev(*g_layer_major, state.as<float>(), g_layer_major->state_offset,
                                 (std::size_t)n_embd*hc*nt, stream)){
            err="layer-major: state upload failed";return false;
        }
    } else {
        S sc = sc_pool.get(Scratch::kEmbedSc, embed_tokens_scratch_bytes(n_embd, nt));
        W te = take(gg, head_slot, budget, "token_embd.weight");
        if (te.p == nullptr || sc.p == nullptr) {
            err = "forward_prefill: cannot upload token_embd";
            return false;
        }
        embed_tokens(te.p, te.type, tokens.data(), n_embd, hc, nt, state.as<float>(), sc.p, stream);
        if (opt.picture) opt.picture->embed(state.as<float>(), base_pos, nt, stream);
        if (opt.picture || g_layer_major || nt > kWindowTokens || !(async_option || verify_prepare))
            cudaStreamSynchronize(stream);
    }

    // ---- the Engram token map & rows, for the blocks that have a table (skipped when --no-engram is set)
    const bool use_engram = !opt.no_engram && !(res != nullptr && res->file != nullptr && res->file->no_engram);
    const int head_dim = g.engram_head_dim, columns = g.engram_heads;
    const TensorInfo* table = nullptr;
    int row_bytes = 0;
    const auto dequant_engram_row = [&](const uint8_t* src, float* dst) {
        dequant_engram_row_by_type(table->type, src, head_dim, dst);
    };
    std::vector<std::vector<float>> engram_rows((std::size_t) n_blocks);
    std::vector<std::vector<float>> engram_valid((std::size_t) n_blocks);
    std::array<std::vector<uint8_t>, EngramRows::kMaxPrioritySlots> engram_async_raw{};
    std::array<int, EngramRows::kMaxPrioritySlots> engram_slot_block{{-1, -1, -1, -1}};
    std::vector<int> engram_block_slot((std::size_t) n_blocks, -1);
    bool engram_deferred_wait = false, engram_mailbox_active = false;
    int engram_n_slots = 0;
    struct EngramMbGuard {
        EngramMailbox* mb = nullptr; EngramRows* r = nullptr; cudaStream_t s = nullptr; bool active = false, ok = false;
        ~EngramMbGuard() { if (active && !ok) { if (mb) mb->error = 1u; std::atomic_thread_fence(std::memory_order_release); if (r) r->cancel_all(); if (s) cudaStreamSynchronize(s); if (r) r->drain_worker(); } }
    } engram_mb_guard{nullptr, nullptr, stream, false, false};

    if (use_engram) {
    std::vector<int32_t> own_tmap;
    auto load_tmap = [&](std::vector<int32_t>& dst) -> bool {
        if (engram_token_map_load_or_gguf(pack_dir, gguf_path, dst, err)) return true;
        if (!gg.engram_path().empty()) {
            std::string e2;
            if (engram_token_map_load_or_gguf("", gg.engram_path(), dst, e2)) {
                err.clear();
                return true;
            }
        }
        return false;
    };
    if (res != nullptr) {
        if (res->token_map.empty() && !load_tmap(res->token_map))
            return false;
    } else if (!load_tmap(own_tmap)) {
        return false;
    }
    const std::vector<int32_t>& tmap = res != nullptr ? res->token_map : own_tmap;
    table = gg.info("per_layer_token_embd.weight");
    if (table == nullptr) {
        err = "forward_prefill: the Engram table is missing from the model (pass --engram ngram.gguf, place ngram.gguf beside the model, or pass --no-engram)";
        return false;
    }
    const uint64_t table_base = gg.data_start() + table->offset;
    row_bytes = engram_encoding_row_bytes(table->type, g.engram_head_dim);
    if (!engram_encoding_supported(table->type) || row_bytes <= 0) {
        err = "forward_prefill: unsupported Engram encoding (" + std::to_string(table->type) + ")";
        return false;
    }

    // Collect Engram row requests for every table before running the first block.
    auto engram_ids_for = [&](int il, std::vector<int64_t>& ids, std::vector<float>& valid,
                              std::string& e) -> bool {
        const LayerSpec& sp = g.layers[(std::size_t) il];
        const EngramTable& et = g.engram_tables[(std::size_t) sp.engram_table];
        EngramHashParams hp;
        hp.ngram_size = g.engram_ngram_size;
        hp.heads_per_ngram = g.engram_heads_per_ngram;
        hp.columns = columns;
        hp.pad_token = g.engram_pad_token;
        hp.multipliers = et.multipliers;
        hp.primes = et.head_bucket_counts;
        hp.offsets = et.head_offsets;
        hp.token_map = tmap.data();
        hp.token_map_len = (int64_t) tmap.size();
        // Resolve Engram predecessors by absolute position across chunk boundaries.
        const int64_t n_prev = hp.ngram_size - 1;
        std::vector<int32_t> prev((std::size_t) (nt * n_prev), 0);
        for (int i = 0; i < nt; ++i)
            for (int64_t sp2 = 0; sp2 < n_prev; ++sp2) {
                const int64_t back = n_prev - sp2;                   // how far behind this token
                const int64_t abs = (int64_t) base_pos + i - back;   // its absolute position
                int32_t id = 0;
                if (abs >= 0) {
                    if (abs >= base_pos)
                        id = tokens[(std::size_t) (abs - base_pos)];
                    else if (opt.history != nullptr && abs < (int64_t) opt.history->size())
                        id = (*opt.history)[(std::size_t) abs];
                }
                prev[(std::size_t) (i * n_prev + sp2)] = id;
            }
        const uint8_t* mask = nullptr;
        if (opt.picture && base_pos + nt <= static_cast<int>(opt.picture->image_mask.size()))
            mask = opt.picture->image_mask.data() + base_pos;
        return engram_row_ids(hp, tokens.data(), pos.data(), prev.data(), mask, nt, ids, valid, e);
    };
    // Read the four blocks' rows concurrently in priority order (1 -> 11 -> 21 -> 31).
    // P3: When layer-major prefill already block-ahead prefetched this layer's Engram rows via
    // EngramPrefetchScheduler, slice [chunk_tok_off .. chunk_tok_off + nt) directly with zero NVMe I/O!
    if (g_layer_major != nullptr && g_layer_major->lm_engram_active &&
        g_layer_major->lm_engram_cur_raw != nullptr &&
        g.layers[(std::size_t)g_layer_major->layer].engram_table >= 0) {
        const int il = g_layer_major->layer;
        int e_slot = -1;
        for (int s = 0; s < EngramSegmentPlan::kMaxEngramSlots; ++s)
            if (g_layer_major->lm_engram_blocks[(std::size_t)s] == il) { e_slot = s; break; }
        const std::size_t width_eg = (std::size_t)n_embd * (std::size_t)hc;
        const std::size_t tok_off = (width_eg > 0) ? (g_layer_major->state_offset / width_eg) : 0u;
        const std::size_t row_off = tok_off * (std::size_t)columns;
        const std::size_t row_cnt = (std::size_t)nt * (std::size_t)columns;
        if (e_slot >= 0 && row_off + row_cnt <= g_layer_major->lm_engram_cur_rows &&
            row_off + row_cnt <= g_layer_major->lm_engram_valid[(std::size_t)e_slot].size()) {
            engram_rows[(std::size_t)il].assign(row_cnt * (std::size_t)head_dim, 0.0f);
            engram_valid[(std::size_t)il].assign(
                g_layer_major->lm_engram_valid[(std::size_t)e_slot].begin() + (std::ptrdiff_t)row_off,
                g_layer_major->lm_engram_valid[(std::size_t)e_slot].begin() + (std::ptrdiff_t)(row_off + row_cnt));
            const uint8_t* rawp = g_layer_major->lm_engram_cur_raw + row_off * (std::size_t)row_bytes;
            float* dst_base = engram_rows[(std::size_t)il].data();
            for (std::size_t ri = 0; ri < row_cnt; ++ri) {
                dequant_engram_row(rawp + ri * (std::size_t)row_bytes, dst_base + ri * (std::size_t)head_dim);
            }
        }
    } else {
        struct Job { int il; int t; int c; int64_t id; };
        std::vector<Job> jobs;
        std::array<std::vector<int64_t>, EngramRows::kMaxPrioritySlots> slot_ids{};
        int n_slots = 0;
        bool ids_ok = true;
        for (int il = 0; il < n_blocks && ids_ok; ++il) {
            if(g_layer_major && il!=g_layer_major->layer)continue;
            if (g.layers[(std::size_t) il].engram_table < 0) continue;
            std::vector<int64_t> ids;
            if (!engram_ids_for(il, ids, engram_valid[(std::size_t) il], err)) {
                ids_ok = false;
                break;
            }
            engram_rows[(std::size_t) il].assign((std::size_t) head_dim * columns * nt, 0.0f);
            if (n_slots < EngramRows::kMaxPrioritySlots) {
                engram_slot_block[(std::size_t) n_slots] = il;
                engram_block_slot[(std::size_t) il] = n_slots;
                slot_ids[(std::size_t) n_slots] = ids;
                ++n_slots;
            }
            for (int t = 0; t < nt; ++t)
                for (int c = 0; c < columns; ++c)
                    jobs.push_back({il, t, c, ids[(std::size_t) (t * columns + c)]});
        }
        if (!ids_ok) return false;
        const auto t_pf = std::chrono::steady_clock::now();
        std::atomic<bool> failed{false};
        const auto dequant_job = [&](std::size_t i, const uint8_t* src) {
            const Job& j = jobs[i];
            float* dst = engram_rows[(std::size_t) j.il].data() +
                (std::size_t) (j.t * columns + j.c) * head_dim;
            dequant_engram_row(src, dst);
        };

        // Use the persistent async/direct SSD reader (keeps Shard 2 on SSD unless surplus RAM >= 192 GiB).
        bool read = false;
        const EngramIo io_mode = engram_io_mode();
        if (res != nullptr && !jobs.empty() && (io_mode == EngramIo::Direct || io_mode == EngramIo::AsyncSsd)) {
            if (!wk.engram) {
                wk.engram.reset(new EngramRows);
                std::string e;
                const uint64_t n_table_rows = table->shape.size() > 1 ? table->shape[1] : 0;
                std::string table_path;
                uint64_t physical_base = 0;
                if (!gg.physical(table_base, (std::size_t) hy4_tensor_payload_bytes(*table), table_path, physical_base))
                    e = "Engram table is outside the GGUF shards";
                else if (!wk.engram->open(table_path, physical_base, n_table_rows, (uint32_t) row_bytes, e))
                    e = "EngramRows: " + e;
                if (!e.empty()) {
                    std::fprintf(stderr, "hy4_flash: %s\n", e.c_str());
                    wk.engram.reset();
                } else if (wk.slices.ssd_active && wk.slices.ssd_store && wk.slices.ssd_store->active()) {
                    // Plan 3 S7: share DirectIoQueue between EngramRows and SsdExpertStore when SSD store is active!
                    wk.engram->attach_shared_queue(wk.slices.ssd_store->queue());
                }
            }
            if (wk.engram && wk.engram->is_open()) {
                const bool mb_want = io_mode == EngramIo::AsyncSsd && !g_layer_major && (async_option || verify_prepare) &&
                    nt >= 1 && nt <= kWindowTokens && n_slots > 0 && n_slots <= EngramRows::kMaxPrioritySlots && !opt.picture && !pt;
                auto ensure_mapped = [](float*& hp, float*& dp, std::size_t& cap, std::size_t need) {
                    if (dp && cap >= need) return true;
                    if (hp) cudaFreeHost(hp);
                    hp = nullptr; dp = nullptr; cap = 0;
                    void *h = nullptr, *d = nullptr;
                    if (cudaHostAlloc(&h, need, own::host_alloc_flags(cudaHostAllocMapped)) == cudaSuccess &&
                        cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) { hp = (float*) h; dp = (float*) d; cap = need; return true; }
                    if (h) cudaFreeHost(h);
                    cudaGetLastError(); return false;
                };
                if (mb_want && !wk.engram_mb_host) {
                    void *h = nullptr, *d = nullptr;
                    if (cudaHostAlloc(&h, sizeof(EngramMailbox), own::host_alloc_flags(cudaHostAllocMapped)) == cudaSuccess &&
                        cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) { wk.engram_mb_host = new (h) EngramMailbox{}; wk.engram_mb_dev = (EngramMailbox*) d; }
                    else { if (h) cudaFreeHost(h); cudaGetLastError(); }
                }
                if (mb_want && wk.engram_mb_host && wk.engram_mb_dev) {
                    if (wk.async_engram_rows.size() != (std::size_t) n_blocks) {
                        wk.async_engram_rows.resize(n_blocks); wk.async_engram_valid.resize(n_blocks);
                        wk.async_engram_rows_cap.resize(n_blocks, 0); wk.async_engram_valid_cap.resize(n_blocks, 0);
                    }
                    if (wk.async_engram_h_rows.size() != (std::size_t) n_blocks) {
                        wk.async_engram_h_rows.resize(n_blocks, nullptr); wk.async_engram_h_valid.resize(n_blocks, nullptr);
                        wk.async_engram_h_rows_cap.resize(n_blocks, 0); wk.async_engram_h_valid_cap.resize(n_blocks, 0);
                        wk.async_engram_d_rows_mapped.resize(n_blocks, nullptr); wk.async_engram_d_valid_mapped.resize(n_blocks, nullptr);
                    }
                    const std::size_t rb_max = (std::size_t) kWindowTokens * columns * head_dim * 4, vb_max = (std::size_t) kWindowTokens * columns * 4;
                    bool ok_bufs = true;
                    for (int s = 0; s < n_slots && ok_bufs; ++s) {
                        const int il = engram_slot_block[(std::size_t) s];
                        if (wk.async_engram_rows_cap[il] < rb_max || wk.async_engram_valid_cap[il] < vb_max ||
                            !wk.async_engram_d_rows_mapped[il] || wk.async_engram_h_rows_cap[il] < rb_max ||
                            !wk.async_engram_d_valid_mapped[il] || wk.async_engram_h_valid_cap[il] < vb_max) {
                            wk.invalidate_token_graph(); wk.invalidate_window_graphs(); wk.invalidate_verify_graphs();
                            for (auto& graph : wk.attn_graph) if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
                        }
                        if (wk.async_engram_rows_cap[il] < rb_max) { wk.async_engram_rows[il] = Buf(rb_max); wk.async_engram_rows_cap[il] = wk.async_engram_rows[il].p ? rb_max : 0; }
                        if (wk.async_engram_valid_cap[il] < vb_max) { wk.async_engram_valid[il] = Buf(vb_max); wk.async_engram_valid_cap[il] = wk.async_engram_valid[il].p ? vb_max : 0; }
                        ok_bufs = wk.async_engram_rows[il].p && wk.async_engram_valid[il].p &&
                            ensure_mapped(wk.async_engram_h_rows[il], wk.async_engram_d_rows_mapped[il], wk.async_engram_h_rows_cap[il], rb_max) &&
                            ensure_mapped(wk.async_engram_h_valid[il], wk.async_engram_d_valid_mapped[il], wk.async_engram_h_valid_cap[il], vb_max);
                    }
                    if (ok_bufs) {
                        if (++wk.engram_mb_epoch == 0u) { wk.engram_mb_epoch = 1u; for (auto& rdy : wk.engram_mb_host->ready) rdy = 0u; }
                        const uint32_t ep = wk.engram_mb_epoch; wk.engram_mb_host->error = 0u;
                        std::atomic_thread_fence(std::memory_order_release); wk.engram_mb_host->expected = ep;
                        engram_mb_guard.mb = wk.engram_mb_host; engram_mb_guard.r = wk.engram.get(); engram_mb_guard.active = true; engram_mb_guard.ok = false; engram_n_slots = n_slots;
                        for (int s = 0; s < n_slots; ++s) {
                            const int il = engram_slot_block[(std::size_t) s], cb_t = table->type, cb_d = head_dim, cb_rb = row_bytes;
                            const auto& sids = slot_ids[(std::size_t) s]; const std::size_t cb_n = sids.size();
                            float* cb_dst = wk.async_engram_h_rows[(std::size_t) il];
                            if (!engram_valid[(std::size_t) il].empty()) std::memcpy(wk.async_engram_h_valid[(std::size_t) il], engram_valid[(std::size_t) il].data(), engram_valid[(std::size_t) il].size() * 4);
                            wk.engram_slot_raw[(std::size_t) s].resize(cb_n * (std::size_t) cb_rb);
                            std::string e;
                            if (!wk.engram->prefetch_layer_signal(s, sids.data(), cb_n, wk.engram_slot_raw[(std::size_t) s].data(),
                                    [cb_t, cb_d, cb_rb, cb_n, cb_dst](const uint8_t* rawp) { for (std::size_t i = 0; i < cb_n; ++i) dequant_engram_row_by_type(cb_t, rawp + i * (std::size_t) cb_rb, cb_d, cb_dst + i * (std::size_t) cb_d); },
                                    &wk.engram_mb_host->ready[(std::size_t) s], &wk.engram_mb_host->error, ep, e)) {
                                err = "forward_prefill: async Engram mailbox prefetch failed: " + e; return false;
                            }
                        }
                        engram_mailbox_active = true; read = true;
                    }
                }
                if (read) {
                } else if (io_mode == EngramIo::AsyncSsd && n_slots > 0 && n_slots <= EngramRows::kMaxPrioritySlots) {
                    // Submit deterministic async reads in consumption priority order (1 -> 11 -> 21 -> 31).
                    for (int s = 0; s < n_slots; ++s) {
                        const auto& sids = slot_ids[(std::size_t) s];
                        engram_async_raw[(std::size_t) s].resize(sids.size() * (std::size_t) row_bytes);
                        std::string e;
                        if (!wk.engram->prefetch_layer(s, sids.data(), sids.size(),
                                                       engram_async_raw[(std::size_t) s].data(), e)) {
                            err = "forward_prefill: async Engram prefetch failed: " + e;
                            return false;
                        }
                    }
                    // Plan 3 S7: defer per-layer Engram waits (1->11->21->31) on plain/eager passes,
                    // but ALWAYS pre-wait and pre-upload before whole-pass CUDA graph capture or replay
                    // so no graph captures a cudaMemcpyAsync from stack-local engram_rows[il].data().
                    const bool next_idx_engaged =
                        wk.idx != nullptr && opt.cache != nullptr &&
                        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, nt).engaged;
                    const bool idx_will_flip =
                        wk.idx != nullptr && !g_layer_major && next_idx_engaged != wk.idx_engaged;
                    const bool will_use_graph = graphs_enabled() && wk.warm && !g_layer_major &&
                        ((!idx_will_flip && async_option && (wk.token_graph != nullptr || wk.token_warm)) ||
                         (verify_prepare && nt >= 1 && nt <= DflyDrafter::kMaxK + 1 &&
                          (wk.verify_graphs[(std::size_t)(nt - 1) * 2 + (next_idx_engaged ? 1 : 0)].exec != nullptr ||
                           wk.verify_graphs[(std::size_t)(nt - 1) * 2 + (next_idx_engaged ? 1 : 0)].warm)) ||
                         (!idx_will_flip && opt.speculative && opt.decode_equivalent &&
                          nt >= 1 && nt <= DflyDrafter::kMaxK + 1 &&
                          (wk.window_graph[nt].exec != nullptr || wk.window_graph[nt].warm)));
                    if (!will_use_graph) {
                        engram_deferred_wait = true;
                        read = true;
                    } else {
                        for (int s = 0; s < n_slots; ++s) {
                            std::string e;
                            if (!wk.engram->wait_layer(s, e)) {
                                err = "forward_prefill: async Engram wait failed: " + e;
                                return false;
                            }
                            const int il = engram_slot_block[(std::size_t) s];
                            const std::size_t n_rows_slot = slot_ids[(std::size_t) s].size();
                            const uint8_t* rawp = engram_async_raw[(std::size_t) s].data();
                            float* dst_base = engram_rows[(std::size_t) il].data();
                            for (std::size_t ri = 0; ri < n_rows_slot; ++ri) {
                                dequant_engram_row(rawp + ri * (std::size_t) row_bytes, dst_base + ri * (std::size_t) head_dim);
                            }
                        }
                        read = true;
                    }
                } else {
                    std::vector<int64_t> want_ids(jobs.size());
                    for (std::size_t i = 0; i < jobs.size(); ++i) want_ids[i] = jobs[i].id;
                    wk.engram_raw.resize(jobs.size() * (std::size_t) row_bytes);
                    std::string e;
                    if (!wk.engram->gather(want_ids.data(), want_ids.size(), wk.engram_raw.data(), e)) {
                        err = "forward_prefill: reading the Engram rows: " + e;
                        return false;
                    }
                    for (std::size_t i = 0; i < jobs.size(); ++i)
                        dequant_job(i, wk.engram_raw.data() + i * (std::size_t) row_bytes);
                    read = true;
                }
            }
        }

        // Read from the GGUF mapping so repeated rows can be served from the page cache.
        if (!read) {
            static const int cap = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_ENGRAM_THREADS");
                const int n = v != nullptr ? std::atoi(v) : 16;
                return n > 0 ? n : 16;
            }();
            Pool* pool = nullptr;
            if (res != nullptr) {
                if (!wk.engram_pool) wk.engram_pool.reset(new Pool(cap));
                pool = wk.engram_pool.get();
            }
            const auto one = [&](std::size_t i) {
                if (failed.load()) return;
                std::vector<uint8_t> raw;
                const uint64_t at = table_base + (uint64_t) jobs[i].id * (uint64_t) row_bytes;
                const void* src = gg.at(at, (std::size_t) row_bytes);
                if (src == nullptr) {
                    // No mapping: a positioned read, which is thread-safe where fseek+fread is not.
                    raw.resize((std::size_t) row_bytes);
                    if (!gg.pread_at(at, raw.data(), raw.size())) {
                        failed.store(true);
                        return;
                    }
                    src = raw.data();
                }
                dequant_job(i, static_cast<const uint8_t*>(src));
            };
            if (pool != nullptr)
                pool->run((int) jobs.size(), [&](int i) { one((std::size_t) i); });
            else
                for (std::size_t i = 0; i < jobs.size(); ++i) one(i);
        }
        if (failed.load()) {
            err = "forward_prefill: reading the Engram rows";
            return false;
        }
        if (pt != nullptr) tick(pt->engram_read, t_pf);
        // S1: the same interval, with no CUDA call in it, so a graph-capturing run reports it too.
        if (!jobs.empty()) {
            g_engram_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf).count();
            ++g_engram_steps;
            g_engram_requests += (long) jobs.size();
            if (engram_stats_on())
                for (const Job& j : jobs)
                    if (!g_engram_seen.insert((uint64_t) j.id).second) ++g_engram_recur;
        }
    }
    }  // if (use_engram)

    // Upload all four Engram inputs before any GPU expert wait can execute. Each table owns a
    // stable buffer: no default-stream pageable memcpy occurs between asynchronous MoE graphs.
    if(use_engram && (async_option || verify_prepare) && !engram_mailbox_active) {
        if(!wk.slices.drain_async()){err="async Engram upload drain";return false;}
        if(wk.async_engram_rows.size()!=(std::size_t)n_blocks) {
            wk.async_engram_rows.resize(n_blocks);wk.async_engram_valid.resize(n_blocks);
            wk.async_engram_rows_cap.resize(n_blocks);wk.async_engram_valid_cap.resize(n_blocks);
        }
        for(int ei=0;ei<n_blocks;++ei)if(!engram_rows[ei].empty()) {
            const std::size_t rb=engram_rows[ei].size()*sizeof(float),vb=engram_valid[ei].size()*sizeof(float);
            if(wk.async_engram_rows_cap[ei]<rb || wk.async_engram_valid_cap[ei]<vb) {
                // A changed reservation must never leave captured pointers to an old buffer.
                wk.invalidate_token_graph();
                wk.invalidate_window_graphs();
                wk.invalidate_verify_graphs();
                for(auto& graph:wk.attn_graph)if(graph){cudaGraphExecDestroy(graph);graph=nullptr;}
                if(wk.async_engram_rows_cap[ei]<rb){wk.async_engram_rows[ei]=Buf(rb);wk.async_engram_rows_cap[ei]=rb;}
                if(wk.async_engram_valid_cap[ei]<vb){wk.async_engram_valid[ei]=Buf(vb);wk.async_engram_valid_cap[ei]=vb;}
            }
            if(!wk.async_engram_rows[ei].p || !wk.async_engram_valid[ei].p ||
               (!engram_deferred_wait && cudaMemcpyAsync(wk.async_engram_rows[ei].p,engram_rows[ei].data(),rb,cudaMemcpyHostToDevice,stream)!=cudaSuccess) ||
               cudaMemcpyAsync(wk.async_engram_valid[ei].p,engram_valid[ei].data(),vb,cudaMemcpyHostToDevice,stream)!=cudaSuccess){
                err="async Engram preupload failed";return false;
            }
        }
    }

    S scratch_hc = sc_pool.get(Scratch::kHcSc, hc_scratch_bytes(n_embd * hc, nt));
    S mixes = sc_pool.get(Scratch::kMixes, (std::size_t) 2 * hc * nt * 4);
    S pre = sc_pool.get(Scratch::kPre, (std::size_t) hc * nt * 4);
    S post = sc_pool.get(Scratch::kPost, (std::size_t) hc * nt * 4);
    S reduced = sc_pool.get(Scratch::kReduced, (std::size_t) n_embd * nt * 4);
    S next = sc_pool.get(Scratch::kNext, (std::size_t) n_embd * hc * nt * 4);
    S attn_out = sc_pool.get(Scratch::kAttnOut, (std::size_t) n_embd * nt * 4);
    S ffn_out = sc_pool.get(Scratch::kFfnOut, (std::size_t) n_embd * nt * 4);
    const bool window_explicit = std::getenv("STRATA_HY4_FLASH_WINDOW") != nullptr;
    const bool window_option = expert_window_enabled() &&
                               (window_explicit || (!pdl_on && async_option && g.top_k == kWindowTopK && g.idx_kpool == 4));
    if(window_option && (pdl_on || !async_option ||
       g.top_k!=kWindowTopK || g.idx_kpool!=4)) {
        err="hy4-flash window path requires ASYNC_MOE=1, PDL=0, top16/kpool4";
        return false;
    }
    const bool async_decode=!opt.picture && !(window_option && opt.speculative && opt.decode_equivalent) && !g_layer_major && async_option && wk.async_primed && nt==1 && base_pos>0 && !wk.slices.complete && opt.on_routing==nullptr && opt.on_routing_top32==nullptr && opt.on_early_routing==nullptr && opt.on_block==nullptr && opt.teacher_state==nullptr && pt==nullptr && !opt.poison_scratch;
    const bool window_decode=!opt.picture && window_option && opt.speculative && opt.decode_equivalent &&
        nt>=1 && nt<=kWindowTokens && !g_layer_major && res && opt.cache && base_pos>0 &&
        !wk.slices.complete && !opt.on_routing && !opt.on_routing_top32 && !opt.on_early_routing && !opt.on_block &&
        !opt.teacher_state && !pt && !opt.poison_scratch;
    if (!window_decode && !async_decode && wk.slices.t1.enabled) {
        (void) wk.slices.drain_window();
        (void) wk.slices.drain_async();
        wk.slices.t1_pause();
    }
    if(window_decode && !wk.slices.prepare_window(gg,nt,g.expert_dim,g.expert_ff,g.swiglu_clamp,opt.speculative && nt>1)) {
        err="window supply initialization failed (requires 32 staging slots per pool)";return false;
    }
    struct WindowPassGuard {
        ExpertSlices* slices=nullptr;cudaStream_t stream=nullptr;bool complete=false;
        ~WindowPassGuard() {
            if(slices&&!complete) {
                slices->window_fail("window pass abandoned");
                // Any nested capture guard has already ended capture at this point.
                cudaStreamSynchronize(stream);
            }
        }
    } window_guard{window_decode?&wk.slices:nullptr,stream};
    std::vector<ExpertAsyncGroup> async_groups((std::size_t)n_blocks);
    if(async_decode) {
        for(int ai=0;ai<n_blocks;++ai)if(wk.slices.pool_of[(std::size_t)ai]>=0)
            if(!wk.slices.prepare_async(gg,blk(ai),ai,n_embd,0,g.top_k,g.swiglu_clamp,&async_groups[(std::size_t)ai],stream)){
                err="async MoE initialization failed at block "+std::to_string(ai);return false;
            }
        for(int ai=0;ai<n_blocks;++ai)if(wk.slices.pool_of[(std::size_t)ai]>=0)
            async_groups[(std::size_t)ai].single_phase=single_phase;
    }
    int async_last_layer=-1;uint32_t async_last_expected=0;
    ExpertSlices& slices = wk.slices;   // kept across passes: its pinned ring is expensive to allocate

    // Keep indexer pools alongside the KV cache for the same conversation.
    static const bool idx_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_INDEXER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (idx_on && opt.cache != nullptr && g.idx_key_dim > 0 && g.idx_kpool > 0 && wk.idx == nullptr) {
        std::vector<int32_t> has((std::size_t) n_blocks, 0);
        for (int bi = 0; bi < n_blocks; ++bi)
            has[(std::size_t) bi] = g.layers[(std::size_t) bi].attention == Attention::Sliding ? 0 : 1;
        auto c = std::make_unique<IndexerCache>();
        if (!indexer_cache_init(*c, has, g.idx_key_dim, g.idx_kpool, (int) kv_stride, err,
                                /*host_exact_keys=*/opt.cache->resident_streaming)) return false;
        wk.idx = std::move(c);
    }
    // ---- THE OPT-IN SPECULATIVE-VERIFY CONTRACT (`ForwardOptions::dfly`, `exact_columns`). Everything is
    // refused here, before the pass writes anything, with a message that names the unmet condition.
    if (opt.dfly != nullptr) opt.dfly->valid = false;
    if (opt.dfly != nullptr || opt.exact_columns) {
        if (opt.cache == nullptr) { err = "dfly: needs a KV cache"; return false; }
        if (g_layer_major && (opt.exact_columns || opt.dfly->mode != DflyCapture::Mode::prefill_tail)) {
            err = "dfly: a verification window cannot execute inside a layer-major prefill";
            return false;
        }
    }
    if (opt.exact_columns) {
        const int max_exact = opt.wide_verify ? own::kWideMaxTokens : std::min(DflyDrafter::kMaxK + 1, gemm_t());
        if (nt < 1 || nt > max_exact) {
            err = "dfly exact_columns: unsupported verification width (n_tok " + std::to_string(nt) +
                  ", max_exact " + std::to_string(max_exact) + ")";
            return false;
        }
        if (wk.idx != nullptr &&
            indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, 1).engaged !=
                indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, nt).engaged) {
            err = "dfly exact_columns: the window crosses the indexer's engaged boundary at " +
                  std::to_string(base_pos) + "; shorten it";
            return false;
        }
    }
    // Each verify query needs its own visible key count and group-to-head mapping.
    static const bool pq_merged_env = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_VERIFY_PQ_MERGED");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool pq_crosses = wk.idx != nullptr &&
        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, 1).engaged !=
            indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, nt).engaged;
    const bool pq_window = opt.cache != nullptr && kv_format(*opt.cache) != kKvF32 && nt >= 2 &&
        (opt.exact_columns || (nt <= 4 && opt.decode_equivalent && pq_merged_env && !pq_crosses));
    if (opt.decode_equivalent && pq_merged_env && opt.cache != nullptr && kv_format(*opt.cache) != kKvF32 && nt >= 2 && nt <= 4) {
        static int said = 0;
        if ((said & (pq_window ? 1 : 2)) == 0) {
            said |= pq_window ? 1 : 2;
            std::fprintf(stderr, "HY4_FLASH_VERIFY_PQ_MERGED %s: n_tok=%d base_pos=%d\n",
                         pq_window ? "engaged" : "declined (crosses the indexer's engaged boundary) -> per-head path",
                         nt, base_pos);
        }
    }
    MlaPerQuery pq_meta{};
    int32_t* pq_dev = nullptr;
    int pq_heads = 0;
    if (pq_window) {
        for (const auto& l : g.layers) pq_heads = std::max(pq_heads, (int) l.n_heads);
        S d_meta = sc_pool.get(Scratch::kExactMeta, ((std::size_t) nt + (std::size_t) pq_heads * nt) * 4);
        if (d_meta.p == nullptr) {
            err = "verify window: the per-query metadata allocation failed";
            return false;
        }
        pq_dev = d_meta.as<int32_t>();
        pq_meta.n_kv = pq_dev;
        pq_meta.head_of = pq_dev + nt;
    }
    if (opt.dfly != nullptr) {
        const DflyCapture& d = *opt.dfly;
        const bool verify = d.mode == DflyCapture::Mode::verify_window;
        if ((!opt.want_logits && !g_layer_major) || (verify && opt.logits_last_only && nt > 1)) {
            err = "dfly: capture needs logits, and every row of them for a verify window";
            return false;
        }
        if (wk.idx == nullptr || d.hidden == nullptr || d.n_embd != n_embd || d.key_dim != g.idx_key_dim ||
            d.kpool != g.idx_kpool || d.n_idx_layers != wk.idx->n_layers ||
            (std::size_t) d.n_idx_layers != d.vg.size() || d.sel.size() != d.sel_blocks.size()) {
            err = "dfly: the capture is not initialised for this model, or the indexer is off";
            return false;
        }
        if (verify && (nt > d.capacity_rows || d.kpool - 1 + nt > d.kpool - 1 + d.capacity_rows)) {
            err = "dfly: a " + std::to_string(nt) + "-row window exceeds the capture's " +
                  std::to_string(d.capacity_rows) + " rows";
            return false;
        }
        for (int b : d.sel_blocks)
            if (b < 0 || b >= n_blocks || wk.idx->ids[(std::size_t) b] < 0) {
                err = "dfly: selection block " + std::to_string(b) + " is not a sparse block";
                return false;
            }
    }
    // Reset each layer's pooled state when the next pass resumes from a different position.
    if(g_layer_major && wk.idx){
        wk.idx->n_pool=base_pos/g.idx_kpool;wk.idx->carry=base_pos%g.idx_kpool;wk.idx->valid_pos=base_pos;
        const int counters[2]={wk.idx->carry,wk.idx->n_pool};
        if(cudaMemcpyAsync(wk.idx->counters,counters,sizeof(counters),cudaMemcpyHostToDevice,stream)!=cudaSuccess){err="layer-major: indexer cursor upload failed";return false;}
    }
    if (wk.idx != nullptr && !indexer_cache_rewind(*wk.idx, base_pos)) {
        err = "indexer cache cannot rewind from " + std::to_string(wk.idx->valid_pos) + " to " +
              std::to_string(base_pos) + " (mid-group); align reuse to " + std::to_string(g.idx_kpool);
        return false;
    }
    // C6: Save speculative indexer checkpoint for BOTH offload verify AND standalone suffix windows
    // (up to kWideMaxTokens=32 rows) so mid-group rejection rollbacks are 100% lossless!
    if (wk.idx && (opt.speculative || (opt.exact_columns && nt > 1))) {
        auto& idx = *wk.idx;
        const int want_cap = std::max(8, own::kWideMaxTokens);
        if (idx.verify_capacity < want_cap) {
            for (void*& ptr : idx.verify_vg) { if (ptr) { cudaFree(ptr); ptr = nullptr; } }
            idx.verify_capacity = want_cap;
            idx.verify_vg.assign(idx.n_layers, nullptr);
            for (void*& ptr : idx.verify_vg)
                if (cudaMalloc(&ptr, (std::size_t) 2 * idx.key_dim * (want_cap + idx.kpool) * sizeof(float)) != cudaSuccess) {
                    err = "speculative indexer checkpoint allocation failed"; return false;
                }
        }
        idx.verify_base = nt <= idx.verify_capacity ? base_pos : -1;
        idx.verify_tokens = nt;
    }

    // Use GEMM for eligible prompt chunks while keeping decode on the matvec path.
    MatCtx* mc = nullptr;
    if (nt > gemm_t()) {
        // The head count is per block (LayerSpec::n_heads, not a scalar), so take the widest block.
        std::int64_t heads = 0;
        for (const LayerSpec& ls : g.layers) heads = std::max<std::int64_t>(heads, ls.n_heads);
        const std::int64_t widest = std::max<std::int64_t>({(std::int64_t) n_embd * hc,
                                                            (std::int64_t) g.q_lora_rank,
                                                            (std::int64_t) g.v_head_dim * heads,
                                                            (std::int64_t) g.dense_ff});
        const std::int64_t welems =
            std::max<std::int64_t>((std::int64_t) g.dense_ff * n_embd,
                                   (std::int64_t) g.q_lora_rank * g.qk_head_dim * heads);
        std::string merr;
        mc = mat_ctx(nt, widest, welems, stream, merr);
        if((auto_chunk_on() || allow_borrow) && !mat_ctx_require_prefill(mc,stream,merr)){
            err=merr;return false;
        }
        if (mc == nullptr) {
            // Fall back to split matvecs if the GEMM workspace cannot be allocated.
            static int said = 0;
            if (said++ == 0)
                std::fprintf(stderr, "hy4_flash: the prompt's GEMM backend could not be built for %d-token "
                                     "chunks, so they run on the matvecs - %s\n", nt, merr.c_str());
        } else {
            mat_pass_begin(mc);
        }
    }

    // Read pooling extents from device counters so captured launches can replay at different positions.
    const bool idx_engaged =
        wk.idx != nullptr && opt.cache != nullptr &&
        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, nt).engaged;
    if (wk.idx != nullptr && !g_layer_major && idx_engaged != wk.idx_engaged) {
        wk.idx_engaged = idx_engaged;
        wk.invalidate_window_graphs();
        wk.invalidate_token_graph();
        for (std::size_t bi = 0; bi < wk.attn_graph.size(); ++bi)
            if (wk.attn_graph[bi] != nullptr) {
                cudaGraphExecDestroy(wk.attn_graph[bi]);
                wk.attn_graph[bi] = nullptr;
            }
        std::fprintf(stderr, "hy4_flash indexer: selection %s at position %d - graphs rebuilt\n",
                     idx_engaged ? "ENGAGED" : "disengaged", base_pos);
    }

    // --kv-resident: when active length crosses resident_cells (VRAM hot window <-> pinned host backing),
    // invalidate captured CUDA graphs so attention re-binds the authoritative device pointers bit-exact!
    const bool kv_res_window = opt.cache != nullptr && opt.cache->resident_streaming &&
                               (base_pos + nt <= opt.cache->resident_cells);
    if (!g_layer_major && kv_res_window != wk.kv_res_window_active) {
        wk.kv_res_window_active = kv_res_window;
        wk.invalidate_window_graphs();
        wk.invalidate_token_graph();
        wk.invalidate_verify_graphs();
        for (std::size_t bi = 0; bi < wk.attn_graph.size(); ++bi)
            if (wk.attn_graph[bi] != nullptr) {
                cudaGraphExecDestroy(wk.attn_graph[bi]);
                wk.attn_graph[bi] = nullptr;
            }
        std::fprintf(stderr, "HY4_FLASH_KV_RESIDENT_SWITCH mode=%s at pos=%d (resident_cells=%d) - graphs rebuilt\n",
                     kv_res_window ? "vram_window" : "pinned_host", base_pos,
                     opt.cache ? opt.cache->resident_cells : 0);
    }

    // Decode graphs: default ON on single GPU and active CUDA1 PeerDev (whose peer.st compute
    // is fully decoupled from CUDA0's stream), cleanly guarded OFF for layer-split or passive peer pool.
    const bool peer_active = (opt.gpu_mode == 2) ||
                             ((own::peer_device() >= 0 || opt.gpu_mode == 1) && !wk.slices.peer.ready());
    static const int token_graph_env = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_TOKEN_GRAPH");
        return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    static const int window_graph_env = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_GRAPH");
        return e == nullptr ? -1 : (std::atoi(e) != 0 ? 1 : 0);
    }();
    // Keep whole-pass async token_graph opt-in via STRATA_HY4_FLASH_TOKEN_GRAPH=1 (requires
    // explicit single-phase mailbox sync), while per-layer attn_graph, verify_graph, and window_graph
    // follow --decode-graphs out of the box. Active PeerExpertTier (wk.peer->active()) uses
    // device-side mailbox signaling for nt==1 decode and supports token_graph cleanly.
    // D9: Full-resident single-GPU cards (`wk.slices.complete`) need zero async mailboxes and enable
    // whole-token CUDA graph capture/replay automatically whenever --decode-graphs is on!
    const bool peer_tier_active = (wk.peer != nullptr && wk.peer->active());
    const bool ssd_kv_active = (opt.cache != nullptr && opt.cache->ssd_spill);
    const bool resident_token_graph_eligible = wk.slices.complete && !peer_active && !ssd_kv_active &&
        !g_layer_major && nt == 1 && base_pos > 0 && !opt.picture && opt.rope_delta == 0 &&
        !opt.speculative && opt.dfly == nullptr && res != nullptr && opt.cache != nullptr &&
        opt.want_logits && wk.warm && !engram_deferred_wait &&
        opt.on_routing == nullptr && opt.on_routing_top32 == nullptr && opt.on_early_routing == nullptr &&
        opt.on_block == nullptr && opt.teacher_state == nullptr && pt == nullptr && !opt.poison_scratch &&
        opt.decode_graphs && (token_graph_env != 0);
    const bool token_graph_option = (!peer_active || peer_tier_active) && !ssd_kv_active && (token_graph_env > 0);
    const bool window_graph_option = !peer_active && !ssd_kv_active && (window_graph_env >= 0 ? (window_graph_env != 0) : opt.decode_graphs);
    // The fallback attention loop bakes each query's host length. Capture only geometries that
    // use the merged, device-length implementation in every block.
    bool verify_geometry = verify_prepare && !ssd_kv_active;
    if (verify_geometry && nt > 1) {
        for (int il = 0; il < n_blocks; ++il) {
            const auto* kb = gg.info(blk(il) + "attn_k_b.weight");
            const auto* vb = gg.info(blk(il) + "attn_v_b.weight");
            if (!kb || !vb || !mla_per_query_supported(g.kv_lora_rank, g.rope_dim,
                    g.layers[il].n_heads, opt.cache->fp16, (int)kb->type, (int)vb->type)) {
                verify_geometry = false;
                break;
            }
        }
    }
    const bool dfly_window_ok = (opt.dfly == nullptr) || verify_geometry;
    const bool window_graph_path=window_decode && window_graph_option && graphs_enabled() &&
        wk.warm && opt.want_logits && !opt.logits_last_only && dfly_window_ok && opt.rope_delta == 0;
    const bool token_path = window_graph_path ||
                            (graphs_enabled() && resident_token_graph_eligible) ||
                            (!opt.picture && opt.rope_delta == 0 && !opt.speculative && token_graph_option && graphs_enabled() && async_decode &&
                             opt.dfly == nullptr && res != nullptr && opt.cache != nullptr && opt.want_logits && wk.warm);
    const int head_rows = opt.hidden_all_rows ? nt : opt.logits_last_only ? 1 : nt;
    const int logit_rows = opt.want_logits ? (opt.logits_last_only ? 1 : nt) : 0;
    // Phase B (46-5): Lazy, CUDA-Graph-safe creation of 4-bit exact-greedy bitplane LM head (`>= 22 GiB`, `T = 1..16`).
    // Built ONCE outside graph capture after prefill releases layer-major buffers, with strict 512 MiB VRAM guard!
    bool use_vhead_pass = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (opt.want_logits && opt.greedy_argmax_out != nullptr && !g_layer_major &&
        !(wk.peer && wk.peer->has_lm_head_tp()) && logit_rows >= 1 && logit_rows <= own::kVheadMaxTokens &&
        wk.warm && res != nullptr && !res->slots.empty() && res->slots.back() != nullptr) {
        if (!wk.vhead_tried) {
            wk.vhead_tried = true;
            static const bool vhead_opt = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_VHEAD_BITPLANE");
                if (v != nullptr) return std::atoi(v) != 0;
                return own::vhead_bitplane_auto_eligible();
            }();
            if (vhead_opt && own::vhead_bitplane_hw_supported()) {
                const auto& m = res->slots.back()->by_name;
                const auto it = m.find("output.weight");
                if (it != m.end() && it->second.p != nullptr && (n_embd & 255) == 0) {
                    const int ot = it->second.type;
                    if (ot == own::kVheadTypeBF16 || ot == own::kVheadTypeQ8_0 ||
                        ot == own::kVheadTypeQ6_K || ot == own::kVheadTypeQ4_K) {
                        const std::size_t n_tiles = (std::size_t)((vocab + 15) >> 4);
                        const std::size_t nb32 = (std::size_t)(n_embd >> 5);
                        const std::size_t est_b = n_tiles * nb32 * (32u * 8u + 16u * 2u) + (32ull << 20);
                        std::size_t fb_vh = 0, tb_vh = 0;
                        if (strata::hy4_flash::own::mem_info(&fb_vh, &tb_vh) == cudaSuccess &&
                            fb_vh >= est_b + (512ull << 20)) {
                            const bool force_low = (std::getenv("STRATA_HY4_FLASH_VHEAD_BITPLANE") != nullptr);
                            own::VheadBitplaneHandle* vh = own::vhead_bitplane_create(
                                ot, it->second.p, n_embd, vocab, own::kVheadMaxTokens, force_low);
                            if (vh != nullptr) {
                                int32_t* dtok = nullptr;
                                float* dsc = nullptr;
                                if (cudaMalloc(&dtok, own::kVheadMaxTokens * sizeof(int32_t)) == cudaSuccess &&
                                    cudaMalloc(&dsc, own::kVheadMaxTokens * sizeof(float)) == cudaSuccess) {
                                    wk.vhead = vh;
                                    wk.d_vhead_tokens = dtok;
                                    wk.d_vhead_scores = dsc;
                                    std::fprintf(stderr, "HY4_FLASH_VHEAD_BITPLANE active=1 type=%d vram_mib=%.1f vocab=%d\n",
                                                 ot, (double) own::vhead_bitplane_bytes(vh) / (1024.0 * 1024.0), vocab);
                                } else {
                                    cudaGetLastError();
                                    if (dtok) cudaFree(dtok);
                                    if (dsc) cudaFree(dsc);
                                    own::vhead_bitplane_destroy(vh);
                                }
                            }
                        }
                    }
                }
            }
        }
        use_vhead_pass = (wk.vhead != nullptr && wk.d_vhead_tokens != nullptr && wk.d_vhead_scores != nullptr);
    }
#endif
    S d_logits;
    if (token_path && !window_graph_path) {
        // All of these addresses were exercised by a complete eager T1 pass before capture.
        d_logits = sc_pool.get(Scratch::kLogits, (std::size_t)vocab * head_rows * 4);
        if (wk.idx != nullptr) {
            const int max_sel = g.idx_top_k + g.idx_kpool;
            if (!sc_pool.get(Scratch::kIndexerSc, indexer_scratch_bytes(g.idx_heads, g.idx_key_dim,
                    g.idx_kpool, nt, wk.idx->max_pool, max_sel)).p ||
                !sc_pool.get(Scratch::kIndexerSel, (std::size_t)max_sel * nt * 4).p) {
                err = "token graph: indexer scratch allocation failed";
                return false;
            }
        }
        const bool changed = wk.token_scratch_generation != sc_pool.generation ||
                             wk.token_kv_stride != kv_stride || wk.token_kv_format != kv_format(*opt.cache) ||
                             wk.token_vhead_active != (use_vhead_pass ? 1 : 0) ||
                             wk.token_engram_mb_active != engram_mailbox_active ||
                             wk.token_kv != opt.cache->kv_cmpr || wk.token_pe != opt.cache->k_pe;
        if (changed) {
            wk.invalidate_token_graph();
            wk.token_scratch_generation = sc_pool.generation;
            wk.token_kv_stride = kv_stride;
            wk.token_kv_format = kv_format(*opt.cache);
            wk.token_vhead_active = use_vhead_pass ? 1 : 0;
            wk.token_engram_mb_active = engram_mailbox_active;
            wk.token_kv = opt.cache->kv_cmpr;
            wk.token_pe = opt.cache->k_pe;
        }
    }
    if(window_graph_path) {
        d_logits=sc_pool.get(Scratch::kLogits,(std::size_t)vocab*logit_rows*4);
        if(opt.dfly==nullptr) {
            if(!wk.window_hidden.p)wk.window_hidden=Buf((std::size_t)kWindowTokens*n_embd*4);
            if(!wk.window_hidden.p){err="window hidden scratch allocation failed";return false;}
        }
        std::vector<const void*> w_dfly_addr;
        std::vector<int> w_dfly_shape;
        if(opt.dfly!=nullptr) {
            const int max_sel = g.idx_top_k + g.idx_kpool;
            if (!sc_pool.get(Scratch::kIndexerSc, indexer_scratch_bytes(g.idx_heads, g.idx_key_dim,
                    g.idx_kpool, nt, wk.idx->max_pool, max_sel)).p ||
                !sc_pool.get(Scratch::kIndexerSel, (std::size_t)max_sel * nt * 4).p) {
                err = "window dfly graph: indexer scratch allocation failed";
                return false;
            }
            w_dfly_addr = {opt.cache, wk.idx.get(), opt.dfly->hidden,
                           wk.idx ? wk.idx->counters : nullptr};
            for (const auto& v : {opt.cache->kv_cmpr, opt.cache->k_pe, wk.idx->pooled, wk.idx->vg,
                                  wk.idx->verify_vg, opt.dfly->sel, opt.dfly->vg})
                w_dfly_addr.insert(w_dfly_addr.end(), v.begin(), v.end());
            for (const auto& b : wk.async_engram_rows) w_dfly_addr.push_back(b.p);
            for (const auto& b : wk.async_engram_valid) w_dfly_addr.push_back(b.p);
            w_dfly_addr.push_back(wk.engram_mb_dev);
            for (const float* p : wk.async_engram_d_rows_mapped) w_dfly_addr.push_back(p);
            for (const float* p : wk.async_engram_d_valid_mapped) w_dfly_addr.push_back(p);
            w_dfly_shape = {kv_stride, kv_format(*opt.cache), opt.dfly->capacity_rows,
                            opt.dfly->sel_cap, opt.dfly->n_embd, opt.dfly->key_dim, opt.dfly->kpool};
            w_dfly_shape.insert(w_dfly_shape.end(), opt.dfly->sel_blocks.begin(), opt.dfly->sel_blocks.end());
        }
        if(wk.window_generation!=sc_pool.generation || wk.window_kv_stride!=kv_stride ||
           wk.window_kv_format!=kv_format(*opt.cache) || wk.window_stagger_mid!=wk.slices.window_exec.stagger_mid ||
           wk.window_vhead_active!=(use_vhead_pass?1:0) || wk.window_engram_mb_active!=engram_mailbox_active ||
           wk.window_kv!=opt.cache->kv_cmpr || wk.window_pe!=opt.cache->k_pe ||
           wk.window_dfly_addresses!=w_dfly_addr || wk.window_dfly_shape!=w_dfly_shape) {
            wk.invalidate_window_graphs();wk.window_generation=sc_pool.generation;
            wk.window_kv_format=kv_format(*opt.cache);
            wk.window_stagger_mid=wk.slices.window_exec.stagger_mid;
            wk.window_vhead_active=use_vhead_pass?1:0; wk.window_engram_mb_active=engram_mailbox_active;
            wk.window_kv_stride=kv_stride;wk.window_kv=opt.cache->kv_cmpr;wk.window_pe=opt.cache->k_pe;
            wk.window_dfly_addresses=std::move(w_dfly_addr);wk.window_dfly_shape=std::move(w_dfly_shape);
        }
    }
    auto& wg=wk.window_graph[window_graph_path?nt:0];
    cudaGraphExec_t& pass_graph=window_graph_path?wg.exec:wk.token_graph;
    bool& pass_warm=window_graph_path?wg.warm:wk.token_warm;
    // ASYNC_MOE enables offload when the tier is partial; a complete tier never
    // enters that executor. Admit graphs from the actual execution path, since
    // the serving environment also enables ASYNC_MOE on fully resident models.
    const bool verify_path = verify_geometry && wk.warm && wk.slices.complete &&
                             !async_decode && !window_decode &&
                             !opt.logits_last_only && opt.want_logits;
    DenseResidency::Work::VerifyGraph* verify_entry = nullptr;
    if (verify_path) {
        d_logits = sc_pool.get(Scratch::kLogits, (std::size_t)vocab * nt * 4);
        // Below engagement, plan.n_sel still grows with position. Reserve its ceiling before capture.
        const int max_sel = g.idx_top_k + g.idx_kpool;
        if (!sc_pool.get(Scratch::kIndexerSc, indexer_scratch_bytes(g.idx_heads, g.idx_key_dim,
                g.idx_kpool, nt, wk.idx->max_pool, max_sel)).p ||
            !sc_pool.get(Scratch::kIndexerSel, (std::size_t)max_sel * nt * 4).p) {
            err = "dfly graph: indexer scratch allocation failed";
            return false;
        }
        std::vector<const void*> addresses{opt.cache, wk.idx.get(), opt.dfly->hidden,
                                          wk.idx ? wk.idx->counters : nullptr};
        for (const auto& v : {opt.cache->kv_cmpr, opt.cache->k_pe, wk.idx->pooled, wk.idx->vg,
                             opt.dfly->sel, opt.dfly->vg})
            addresses.insert(addresses.end(), v.begin(), v.end());
        for (const auto& b : wk.async_engram_rows) addresses.push_back(b.p);
        for (const auto& b : wk.async_engram_valid) addresses.push_back(b.p);
        addresses.push_back(wk.engram_mb_dev);
        for (const float* p : wk.async_engram_d_rows_mapped) addresses.push_back(p);
        for (const float* p : wk.async_engram_d_valid_mapped) addresses.push_back(p);
        std::vector<int> shape{kv_stride, kv_format(*opt.cache), opt.dfly->capacity_rows,
                              opt.dfly->sel_cap, opt.dfly->n_embd, opt.dfly->key_dim, opt.dfly->kpool,
                              use_vhead_pass ? 1 : 0, engram_mailbox_active ? 1 : 0, opt.rope_delta, opt.picture != nullptr ? 1 : 0};
        shape.insert(shape.end(), opt.dfly->sel_blocks.begin(), opt.dfly->sel_blocks.end());
        if (addresses != wk.verify_addresses || shape != wk.verify_shape ||
            wk.verify_scratch_generation != sc_pool.generation) {
            wk.invalidate_verify_graphs();
            wk.verify_addresses = std::move(addresses);
            wk.verify_shape = std::move(shape);
            wk.verify_scratch_generation = sc_pool.generation;
        }
        verify_entry = &wk.verify_graphs[(nt - 1) * 2 + (idx_engaged ? 1 : 0)];
    }
    const bool verify_replay = verify_entry && verify_entry->exec;
    const bool verify_capturing = verify_entry && verify_entry->warm && !verify_replay;
    const bool token_replay = (token_path && pass_graph != nullptr) || verify_replay;
    const bool engram_inline_h2d = use_engram && (engram_deferred_wait || (!async_option && !verify_prepare));
    const bool token_capturing = !engram_inline_h2d && ((token_path && pass_warm && !token_replay) || verify_capturing);
    struct TokenCaptureGuard {
        cudaStream_t stream;
        bool active = false;
        ~TokenCaptureGuard() {
            if (active) {
                cudaGraph_t abandoned = nullptr;
                cudaStreamEndCapture(stream, &abandoned);
                if (abandoned) cudaGraphDestroy(abandoned);
            }
        }
    } token_capture_guard{stream};
    std::chrono::steady_clock::time_point capture_start;
    if (token_capturing) {
        capture_start = std::chrono::steady_clock::now();
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "forward_prefill: token graph begin capture failed";
            return false;
        }
        token_capture_guard.active = true;
    }
    // The requested epoch is read BEFORE launch, never inferred from a temporarily idle worker.
    int window_last=-1;uint32_t window_epoch=0, window_epoch_b=0;
    if(window_decode)for(int il=0;il<n_blocks;++il)if(wk.slices.pool_of[il]>=0) {
        window_last=il;
        window_epoch=ExpertSlices::flag_load(&wk.slices.window_exec.layers[il]->host->request)+1;
        window_epoch_b=wk.slices.window_exec.layers[il]->host_b ?
            ExpertSlices::flag_load(&wk.slices.window_exec.layers[il]->host_b->request)+1 : 0;
    }
    if (token_path && !window_graph_path && async_decode) {
        for (int il=0; il<n_blocks; ++il) if (wk.slices.pool_of[(std::size_t)il]>=0) {
            async_last_layer=il;
            async_last_expected=ExpertSlices::flag_load(&wk.slices.async_layers[(std::size_t)il]->host->request)+1;
        }
    }
    auto t_hd = std::chrono::steady_clock::now();
    // Task 15 (opt-in STRATA_HY4_FLASH_SM120_OVERLAP=1): lazily pack contiguous [gate; up; down]
    // expert blobs for Blackwell OverlappedMoe partial-residency decode when geometry & types are uniform.
    const bool use_sm120_overlap = own::sm120_overlap_enabled() && nt == 1 && !g_layer_major &&
                                   !wk.slices.complete && !peer_active && !window_decode &&
                                   !opt.picture && opt.dfly == nullptr;
    if (use_sm120_overlap && !wk.sm120_overlap_tried && wk.warm && !token_capturing && !token_replay) {
        wk.sm120_overlap_tried = true;
        int n_moe_layers = 0, up_t = -1, dn_t = -1, ne_ov = 0;
        std::size_t gate_b = 0, up_b = 0, dn_b = 0;
        bool uniform = true;
        for (int il = 0; il < n_blocks; ++il) {
            if (g.layers[(std::size_t) il].expert_ordinal < 0) continue;
            const auto* tg = gg.info(blk(il) + "ffn_gate_exps.weight");
            const auto* tu = gg.info(blk(il) + "ffn_up_exps.weight");
            const auto* td = gg.info(blk(il) + "ffn_down_exps.weight");
            if (!tg || !tu || !td) { uniform = false; break; }
            const int ne_i = (int) (tg->shape.size() > 2 ? tg->shape[2] : 1);
            const std::size_t gb = hy4_tensor_payload_bytes(*tg) / (std::size_t) ne_i;
            const std::size_t ub = hy4_tensor_payload_bytes(*tu) / (std::size_t) ne_i;
            const std::size_t db = hy4_tensor_payload_bytes(*td) / (std::size_t) ne_i;
            if ((int) tg->type != (int) tu->type || gb != ub) { uniform = false; break; }
            if (n_moe_layers == 0) {
                up_t = (int) tg->type; dn_t = (int) td->type; ne_ov = ne_i;
                gate_b = gb; up_b = ub; dn_b = db;
            } else if (up_t != (int) tg->type || dn_t != (int) td->type || ne_ov != ne_i ||
                       gate_b != gb || dn_b != db) {
                uniform = false; break;
            }
            ++n_moe_layers;
        }
        if (uniform && n_moe_layers > 0 && ne_ov > 0 && g.expert_dim == 1536 && g.expert_ff == 1536) {
            const std::size_t b1 = (gate_b + up_b + 15u) & ~std::size_t(15u);
            const std::size_t b2 = (dn_b + 15u) & ~std::size_t(15u);
            const std::size_t blob_b = (b1 + b2 + 255u) & ~std::size_t(255u);
            const std::size_t total_host_b = (std::size_t) n_moe_layers * (std::size_t) ne_ov * blob_b;
            HostMemory hm{};
            if (host_available_memory(hm) && hm.available > total_host_b + (std::size_t(4) << 30)) {
                if (cudaHostAlloc(&wk.sm120_overlap_host_arena, total_host_b, cudaHostAllocMapped) == cudaSuccess) {
                    auto* hbase = static_cast<uint8_t*>(wk.sm120_overlap_host_arena);
                    wk.sm120_overlap_host.assign((std::size_t) n_moe_layers * (std::size_t) ne_ov, nullptr);
                    wk.sm120_overlap_res.assign((std::size_t) n_moe_layers * (std::size_t) ne_ov, nullptr);
                    std::vector<float> h_bias((std::size_t) n_moe_layers * (std::size_t) ne_ov, 0.0f);
                    bool pack_ok = true;
                    for (int il = 0; il < n_blocks && pack_ok; ++il) {
                        const int ord = g.layers[(std::size_t) il].expert_ordinal;
                        if (ord < 0) continue;
                        const auto* tg = gg.info(blk(il) + "ffn_gate_exps.weight");
                        const auto* tu = gg.info(blk(il) + "ffn_up_exps.weight");
                        const auto* td = gg.info(blk(il) + "ffn_down_exps.weight");
                        const auto* tb = gg.info(blk(il) + "exp_probs_b.bias");
                        if (tb) {
                            (void) gg.pread_at(gg.data_start() + tb->offset,
                                               h_bias.data() + (std::size_t) ord * (std::size_t) ne_ov,
                                               (std::size_t) ne_ov * sizeof(float));
                        }
                        for (int e = 0; e < ne_ov; ++e) {
                            const std::size_t idx = (std::size_t) ord * (std::size_t) ne_ov + (std::size_t) e;
                            uint8_t* dst = hbase + idx * blob_b;
                            if (!gg.pread_at(gg.data_start() + tg->offset + (uint64_t) e * gate_b, dst, gate_b) ||
                                !gg.pread_at(gg.data_start() + tu->offset + (uint64_t) e * up_b, dst + gate_b, up_b) ||
                                !gg.pread_at(gg.data_start() + td->offset + (uint64_t) e * dn_b, dst + b1, dn_b)) {
                                pack_ok = false; break;
                            }
                            wk.sm120_overlap_host[idx] = dst;
                        }
                    }
                    if (pack_ok) {
                        wk.sm120_overlap_bias = Buf(h_bias.size() * sizeof(float));
                        if (wk.sm120_overlap_bias.p &&
                            cudaMemcpy(wk.sm120_overlap_bias.p, h_bias.data(), h_bias.size() * sizeof(float),
                                       cudaMemcpyHostToDevice) == cudaSuccess &&
                            wk.sm120_overlap.init(n_moe_layers, up_t, dn_t, g.routed_scale,
                                                  wk.sm120_overlap_host_arena, std::min<std::size_t>(total_host_b, 16u << 20),
                                                  stream) &&
                            wk.sm120_overlap.set_tables(stream, wk.sm120_overlap_res.data(), wk.sm120_overlap_host.data())) {
                            wk.sm120_overlap.set_bias(wk.sm120_overlap_bias.as<float>());
                            wk.sm120_overlap_ready = true;
                            std::fprintf(stderr, "HY4_FLASH_SM120_OVERLAP active: layers=%d experts=%d blob=%zu B\n",
                                         n_moe_layers, ne_ov, blob_b);
                        }
                    }
                    if (!wk.sm120_overlap_ready) {
                        wk.sm120_overlap.destroy();
                        cudaFreeHost(wk.sm120_overlap_host_arena);
                        wk.sm120_overlap_host_arena = nullptr;
                    }
                } else {
                    cudaGetLastError();
                }
            }
        }
    }
    const bool sm120_overlap_pass = use_sm120_overlap && wk.sm120_overlap_ready;
    if (!token_replay) {
    if (sm120_overlap_pass) (void) wk.sm120_overlap.begin(stream);
    // Inside any whole-pass capture that began above, so a replay recomputes the counts from its own d_len.
    if (pq_dev != nullptr) mla_per_query_meta(d_len.as<int32_t>(), pq_dev, pq_dev + nt, nt, pq_heads, stream);
    const int first_layer=g_layer_major?g_layer_major->layer:0;
    const int end_layer=g_layer_major?first_layer+1:n_blocks;
    for (int il = first_layer; il < end_layer; ++il) {
        if (!g_layer_major && nt > kGemmT && !token_capturing && !token_replay && opt.cancel && opt.cancel()) {
            std::string cerr;
            if (!cancel_prefill_restore(g, opt, base_pos, stream, cerr)) {
                err = cerr;
                logits_out.clear();
                return false;
            }
            if (opt.cancelled_out) *opt.cancelled_out = true;
            err = "prefill cancelled";
            logits_out.clear();
            return false;
        }
        // Reuse the FP16 activation arena after each block finishes reading its inputs.
        mat_pass_begin(mc);
        const LayerSpec& spec = g.layers[(std::size_t) il];
        MatLayerScope mat_layer_scope(g_layer_major ? il : -1);
        const uint32_t window_expected=window_decode && wk.slices.pool_of[il]>=0 ?
            ExpertSlices::flag_load(&wk.slices.window_exec.layers[il]->host->request)+1:0;
        const bool async_this_layer=async_decode && wk.slices.pool_of[(std::size_t)il]>=0;
        const uint32_t async_expected=async_this_layer ? ExpertSlices::flag_load(&wk.slices.async_layers[(std::size_t)il]->host->request)+1 : 0;
        DenseResidency::Slot* rs = res != nullptr ? res->slots[(std::size_t) il] : nullptr;
        const bool sliding = spec.attention == Attention::Sliding;
        const float rope_base = sliding ? g.rope_theta_sliding : g.rope_theta_sparse;
        // 512 attended positions INCLUDING the query, matching is_masked_swa's p1 - p0 >= n_swa.
        const int window = sliding ? g.sliding_window : 0;
        // The ceiling on the indexer's per-query cell count, for the attention scratch's slot list. From the
        // GEOMETRY, so it is the same for every block and every chunk - `indexer_plan` can only return
        // `kpool * n_top + kpool` with `n_top <= top_k/kpool - 1`, which is `top_k` once engaged.
        const int max_sel =
            (!sliding && wk.idx != nullptr && g.idx_top_k > 0) ? g.idx_top_k + g.idx_kpool : 0;

        // --- Engram first, where the reference puts it: it writes into the streams BEFORE the attention
        // pre-mix reads them, so a table block's input is engram(previous l_out).
        if (use_engram && spec.engram_table >= 0) {
            if (engram_mailbox_active && engram_block_slot[(std::size_t) il] >= 0) {
                engram_wait_stage_k<<<1, 256, 0, stream>>>(
                    wk.engram_mb_dev, engram_block_slot[(std::size_t) il],
                    wk.async_engram_d_rows_mapped[(std::size_t) il], wk.async_engram_rows[(std::size_t) il].as<float>(), head_dim * columns * nt,
                    wk.async_engram_d_valid_mapped[(std::size_t) il], wk.async_engram_valid[(std::size_t) il].as<float>(), columns * nt);
            } else if (engram_deferred_wait && wk.engram && engram_block_slot[(std::size_t) il] >= 0) {
                const int s = engram_block_slot[(std::size_t) il];
                std::string e;
                if (!wk.engram->wait_layer(s, e)) {
                    err = "forward_prefill: async Engram wait at block " + std::to_string(il) + ": " + e;
                    return false;
                }
                const std::size_t n_rows_slot = (std::size_t) columns * (std::size_t) nt;
                const uint8_t* rawp = engram_async_raw[(std::size_t) s].data();
                float* dst_base = engram_rows[(std::size_t) il].data();
                for (std::size_t ri = 0; ri < n_rows_slot; ++ri) {
                    dequant_engram_row(rawp + ri * (std::size_t) row_bytes, dst_base + ri * (std::size_t) head_dim);
                }
            }
            const std::vector<float>& rows = engram_rows[(std::size_t) il];
            const std::vector<float>& valid = engram_valid[(std::size_t) il];
            const auto t_eg = std::chrono::steady_clock::now();
            S d_rows,d_valid;
            if(async_option || verify_prepare){
                d_rows.p=wk.async_engram_rows[il].p;d_valid.p=wk.async_engram_valid[il].p;
                if (engram_deferred_wait) {
                    if (cudaMemcpyAsync(d_rows.p, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = "forward_prefill: deferred async Engram H2D upload failed at block " + std::to_string(il);
                        return false;
                    }
                }
            }
            else {
                d_rows=sc_pool.get(Scratch::kEngramRows, rows.size()*4);
                d_valid=sc_pool.get(Scratch::kEngramValid, valid.size()*4);
                if (!d_rows.p || !d_valid.p ||
                    cudaMemcpyAsync(d_rows.p,rows.data(),rows.size()*4,cudaMemcpyHostToDevice,stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_valid.p,valid.data(),valid.size()*4,cudaMemcpyHostToDevice,stream) != cudaSuccess) {
                    err = "forward_prefill: cannot upload Engram inputs for " + std::to_string(nt) + " tokens";
                    return false;
                }
            }
            W e_kv = take(gg, rs, budget, blk(il) + "engram_kv.weight");
            W e_kvb = take(gg, rs, budget, blk(il) + "engram_kv_b.weight");
            W e_gate = take(gg, rs, budget, blk(il) + "engram_gate.weight");
            W e_ln = take(gg, rs, budget, blk(il) + "engram_lookup_norm.weight");
            W e_pg = take(gg, rs, budget, blk(il) + "engram_pre_gamma.weight");
            W e_hs = take(gg, rs, budget, blk(il) + "engram_hc_scale.weight");
            const size_t engram_scratch = engram_layer_scratch_bytes(n_embd, hc, head_dim, columns, nt);
            S e_sc = sc_pool.get(Scratch::kEngramSc, engram_scratch);
            if (!e_sc.p) {
                size_t free_bytes = 0, total_bytes = 0;
                strata::hy4_flash::own::mem_info(&free_bytes, &total_bytes);
                cudaGetLastError();
                err = "forward_prefill: cannot allocate Engram buffers for " + std::to_string(nt) +
                      " tokens (scratch " + std::to_string(engram_scratch >> 20) + " MiB, " +
                      std::to_string(free_bytes >> 20) + " MiB free); lower the prefill chunk or --expert-vram";
                return false;
            }
            if (!e_kv.p || !e_kvb.p || !e_gate.p || !e_ln.p || !e_pg.p || !e_hs.p) {
                err = "forward_prefill: block " + std::to_string(il) + "'s Engram weights";
                return false;
            }
            EngramLayerWeights ew{};
            ew.kv = e_kv.p;
            ew.kv_type = e_kv.type;
            ew.kv_b = e_kvb.as<float>();
            ew.gate = e_gate.as<float>();
            ew.lookup_norm = e_ln.as<float>();
            ew.pre_gamma = e_pg.as<float>();
            ew.hc_scale = e_hs.as<float>();
            engram_layer(state.as<float>(), d_rows.as<float>(), d_valid.as<float>(), ew, n_embd, hc, head_dim,
                         columns, nt, next.as<float>(), e_sc.p, stream, mc);
            // The stream orders the kernels across the host pointer swap.
            std::swap(state, next);
            if (pt != nullptr) {
                cudaStreamSynchronize(stream);
                tick(pt->engram_gpu, t_eg);
            }
        }

        // --- the attention half
        const auto t_aw = std::chrono::steady_clock::now();
        W hcfn = take(gg, rs, budget, blk(il) + "hc_attn_fn.weight");
        W hcs = take(gg, rs, budget, blk(il) + "hc_attn_scale.weight");
        W hcb = take(gg, rs, budget, blk(il) + "hc_attn_base.weight");
        W anorm = take(gg, rs, budget, blk(il) + "attn_norm.weight");
        W qa = take(gg, rs, budget, blk(il) + "attn_q_a.weight");
        W qan = take(gg, rs, budget, blk(il) + "attn_q_a_norm.weight");
        W qb = take(gg, rs, budget, blk(il) + "attn_q_b.weight");
        W kvm = take(gg, rs, budget, blk(il) + "attn_kv_a_mqa.weight");
        W kvn = take(gg, rs, budget, blk(il) + "attn_kv_a_norm.weight");
        W kb = take(gg, rs, budget, blk(il) + "attn_k_b.weight");
        W vb = take(gg, rs, budget, blk(il) + "attn_v_b.weight");
        W sinks = take(gg, rs, budget, blk(il) + "attn_sinks.weight");
        const bool use_peer_attn = (wk.peer != nullptr && wk.peer->has_attn_tp());
        W agate = use_peer_attn ? W{} : take(gg, rs, budget, blk(il) + "attn_gate.weight");
        W wo = use_peer_attn ? W{} : take(gg, rs, budget, blk(il) + "attn_output.weight");
        W pan = take(gg, rs, budget, blk(il) + "post_attention_norm.weight");
        // The compressed indexer's eight, on the sparse blocks only. A sliding block attends a 512 window and
        // needs no selection; a sparse block has no window and is what the indexer exists for.
        W ix_k, ix_qb, ix_pr, ix_kn, ix_cv, ix_cg, ix_cn, ix_ape;
        if (!sliding) {
            ix_k = take(gg, rs, budget, blk(il) + "indexer.attn_k.weight");
            ix_qb = take(gg, rs, budget, blk(il) + "indexer.attn_q_b.weight");
            ix_pr = take(gg, rs, budget, blk(il) + "indexer.proj.weight");
            ix_kn = take(gg, rs, budget, blk(il) + "indexer.k_norm.weight");
            ix_cv = take(gg, rs, budget, blk(il) + "indexer_compressor_value.weight");
            ix_cg = take(gg, rs, budget, blk(il) + "indexer_compressor_gate.weight");
            ix_cn = take(gg, rs, budget, blk(il) + "indexer_compressor_norm.weight");
            ix_ape = take(gg, rs, budget, blk(il) + "indexer_compressor_ape.weight");
        }
        if (!hcfn.p || !qa.p || !qb.p || !kvm.p || !kb.p || !vb.p || (!use_peer_attn && (!agate.p || !wo.p)) || !pan.p) {
            // Include available VRAM when reporting allocation failures.
            std::size_t mfree = 0, mtot = 0;
            strata::hy4_flash::own::mem_info(&mfree, &mtot);
            cudaGetLastError();
            err = "forward_prefill: block " + std::to_string(il) + "'s attention weights did not fit (" +
                  std::to_string((long) (mfree / (1024 * 1024))) + " MiB free of " +
                  std::to_string((long) (mtot / (1024 * 1024))) + ", " + std::to_string(nt) +
                  "-token chunk) - lower STRATA_HY4_FLASH_PREFILL_CHUNK or --expert-vram";
            return false;
        }
        const int n_head = spec.n_heads;
        const int qk_head = (int) (qb.dim(1) / n_head);
        const int n_rot = g.rope_dim, kv_lora = g.kv_lora_rank, q_lora = g.q_lora_rank;
        const int v_head = (int) vb.dim(1);
        const int nope = qk_head - n_rot;
        if (pt != nullptr) tick(pt->weights, t_aw);

        // Plan 3 T3: TRUE half-layer stagger for dual-group verify on sliding-window MoE blocks!
        // Overlaps Group A's PCIe/CPU misses against Group B's Attention/Dense, AND Group B's misses
        // against Group A's MoE Collect — 100% causally exact (Group A appends KV before Group B attends)
        // and 100% 0-ULP bit-exact with non-staggered verify!
        const int stagger_mid = (window_decode && slices.window_exec.stagger_mid > 0 &&
                                 slices.window_exec.stagger_mid < nt) ? slices.window_exec.stagger_mid : 0;
        const bool true_half_stagger = (stagger_mid > 0 && spec.expert_ordinal >= 0 &&
                                        sliding && !g_layer_major && !opt.picture && !use_peer_attn &&
                                        !(wk.peer && wk.peer->has_block(il)) && opt.cache != nullptr &&
                                        !opt.cache->resident_streaming &&
                                        nt <= KvCache::kSwaVerifyMargin &&
                                        opt.on_attn == nullptr && opt.on_routing == nullptr &&
                                        opt.on_routing_top32 == nullptr && opt.on_early_routing == nullptr &&
                                        opt.on_block == nullptr && opt.teacher_state == nullptr &&
                                        pt == nullptr && slices.window_exec.layers[il] != nullptr);
        if (true_half_stagger) {
            const int nt_a = stagger_mid;
            const int nt_b = nt - stagger_mid;
            const uint32_t we_a = slices.window_exec.layers[il]->served.load() + 1;
            const uint32_t we_b = slices.window_exec.layers[il]->served_b.load() + 1;
            const std::size_t width_st = (std::size_t) n_embd * (std::size_t) hc;
            // Load FFN/MoE weights up front so Group A issue starts immediately after Group A attention.
            W ffn_hcfn = take(gg, rs, budget, blk(il) + "hc_ffn_fn.weight");
            W ffn_hcs  = take(gg, rs, budget, blk(il) + "hc_ffn_scale.weight");
            W ffn_hcb  = take(gg, rs, budget, blk(il) + "hc_ffn_base.weight");
            W ffn_nm   = take(gg, rs, budget, blk(il) + "ffn_norm.weight");
            W gi = take(gg, rs, budget, blk(il) + "ffn_gate_inp.weight");
            W pb = take(gg, rs, budget, blk(il) + "exp_probs_b.bias");
            W rd = take(gg, rs, budget, blk(il) + "ffn_routed_down.weight");
            W ru = take(gg, rs, budget, blk(il) + "ffn_routed_up.weight");
            W gs = take(gg, rs, budget, blk(il) + "ffn_gate_shexp.weight");
            W us = take(gg, rs, budget, blk(il) + "ffn_up_shexp.weight");
            W ds = take(gg, rs, budget, blk(il) + "ffn_down_shexp.weight");
            W pfn = take(gg, rs, budget, blk(il) + "post_ffw_norm.weight");
            const TensorInfo* ti_ge = gg.info(blk(il) + "ffn_gate_exps.weight");
            const TensorInfo* ti_ue = gg.info(blk(il) + "ffn_up_exps.weight");
            const TensorInfo* ti_de = gg.info(blk(il) + "ffn_down_exps.weight");
            if (ffn_hcfn.p && ffn_hcs.p && ffn_hcb.p && ffn_nm.p && gi.p && rd.p && ru.p &&
                gs.p && us.p && ds.p && pfn.p && ti_ge && ti_ue && ti_de) {
                const int n_expert = g.n_experts;
                const int expert_dim = g.expert_dim > 0 ? g.expert_dim : (int) rd.dim(1);
                const int expert_ff  = g.expert_ff > 0 ? g.expert_ff : (int) gs.dim(1);
                const bool swa_ring_s = opt.cache->block_is_ring(il);
                int blk_kv_stride = swa_ring_s ? opt.cache->block_cap[(std::size_t) il] : kv_stride;
                const int32_t* blk_kv_pos = swa_ring_s ? opt.cache->ring_kv_pos[(std::size_t) il] : d_kv_pos.as<int32_t>();
                const int kv_fmt_s = kv_format(*opt.cache);
                const void* kv_k = nullptr;
                const void* kv_pe = nullptr;
                kv_cache_active_ptrs(*opt.cache, il, base_pos + nt, kv_k, kv_pe, blk_kv_stride);
                MlaSm120PlanarQ8 q8v{};
                const MlaSm120PlanarQ8* q8p = nullptr;
                if (opt.cache->sm120_planar_q8 && (std::size_t) il < opt.cache->sm120_q8_codes.size() &&
                    opt.cache->sm120_q8_codes[(std::size_t) il] != nullptr) {
                    q8v.codes = static_cast<const int8_t*>(opt.cache->sm120_q8_codes[(std::size_t) il]);
                    q8v.scales = opt.cache->sm120_q8_scales[(std::size_t) il];
                    q8p = &q8v;
                }
                S p_sc  = sc_pool.get(Scratch::kProjSc, mla_project_scratch_bytes(n_embd, q_lora, kv_lora, qk_head, n_rot, n_head, nt));
                S a_sc  = sc_pool.get(Scratch::kAbsorbSc, mla_absorb_scratch_bytes(nope, nt, n_head));
                S absorbed = sc_pool.get(Scratch::kAbsorbed, (std::size_t) kv_lora * nt * n_head * 4);
                S at_sc = sc_pool.get(Scratch::kAttnSc, mla_attention_scratch_bytes(kv_lora, v_head, n_head, 1, blk_kv_stride, 0, false));
                S kqv   = sc_pool.get(Scratch::kKqv, (std::size_t) v_head * n_head * nt * 4);
                S o_sc  = sc_pool.get(Scratch::kOutSc, mla_output_scratch_bytes(n_embd, v_head * n_head, nt));
                S cur_q8 = sc_pool.get(Scratch::kCurQ8, own::act_size(n_embd, nt));
                S m_sc  = sc_pool.get(Scratch::kFfnSc, latent_moe_scratch_bytes(n_embd, expert_dim, expert_ff, n_expert,
                                                                                g.top_k, nt, (int) ti_ge->type, (int) ti_ue->type, (int) ti_de->type));
                // Group-separated scratch slices for reduced/routed_in/rw/post + graph-safe per-query n_kv
                const std::size_t r_sz = ((std::size_t) expert_dim * nt * 4 + 15) & ~std::size_t(15);
                const std::size_t w_sz = ((std::size_t) g.top_k * nt * 4 + 15) & ~std::size_t(15);
                const std::size_t nkv_sz = ((std::size_t) nt * 4 + 15) & ~std::size_t(15);
                S stag_buf = sc_pool.get(Scratch::kIndexerSc,
                                         r_sz + w_sz + nkv_sz + (std::size_t) n_embd * nt * 4 + (std::size_t) hc * nt * 4 + 64);
                float* routed_all = stag_buf.as<float>();
                float* rw_all     = reinterpret_cast<float*>(reinterpret_cast<char*>(routed_all) + r_sz);
                int32_t* d_nkv_arr = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(rw_all) + w_sz);
                float* ffn_red    = reinterpret_cast<float*>(reinterpret_cast<char*>(d_nkv_arr) + nkv_sz);
                float* ffn_post_s = ffn_red + (std::size_t) n_embd * nt;
                fill_stagger_nkv_k<<<1, 32, 0, stream>>>(d_nkv_arr, d_pos.as<int32_t>(), nt, blk_kv_stride);

                LatentMoeWeights mw{};
                mw.window = &slices.window_exec.layers[il]->device;
                mw.verify_exact = true;
                mw.context_n_tok = 1;
                mw.gate_inp = gi.as<float>();
                mw.exp_probs_b = pb.p ? pb.as<float>() : nullptr;
                mw.routed_down = rd.p; mw.routed_down_type = rd.type;
                mw.gate_exps_type = (int) ti_ge->type;
                mw.up_exps_type = (int) ti_ue->type;
                mw.down_exps_type = (int) ti_de->type;
                mw.routed_up = ru.p; mw.routed_up_type = ru.type;
                mw.gate_shexp = gs.p; mw.gate_shexp_type = gs.type;
                mw.up_shexp = us.p; mw.up_shexp_type = us.type;
                mw.down_shexp = ds.p; mw.down_shexp_type = ds.type;
                mw.post_norm = pfn.as<float>();

                auto run_attn_group = [&](int t_off, int t_cnt) -> bool {
                    float* st_in  = state.as<float>() + (std::size_t) t_off * width_st;
                    float* st_out = next.as<float>()  + (std::size_t) t_off * width_st;
                    hc_pre_norm_q8(st_in, hcfn.p, hcs.as<float>(), hcb.as<float>(), anorm.as<float>(),
                                   n_embd, hc, t_cnt, 2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p,
                                   mixes.as<float>(), pre.as<float>(), post.as<float>(), reduced.as<float>(),
                                   cur_q8.p, stream, mc, hcfn.type);
                    const MatIn cin = mat_staged(mc, reduced.as<float>(), cur_q8.p, n_embd, t_cnt, stream);
                    MlaProjected pj{};
                    const ImageRope eff_rope_g = opt.picture ? opt.picture->rope : ImageRope{nullptr, 0, opt.rope_delta};
                    mla_project(reduced.as<float>(), qa.p, qa.type, qan.as<float>(), qb.p, qb.type,
                                kvm.p, kvm.type, kvn.as<float>(), n_embd, q_lora, kv_lora, qk_head, n_rot,
                                n_head, t_cnt, d_pos.as<int32_t>() + t_off, rms_eps, rope_base, p_sc.p, pj, cin, stream, eff_rope_g);
                    if (!kv_cache_append_dev(*opt.cache, il, d_pos.as<int32_t>() + t_off,
                                             pj.kv_cmpr, pj.k_pe, t_cnt, err, stream))
                        return false;
                    for (int j = 0; j < t_cnt; ++j) {
                        mla_absorb(pj.q + (std::size_t) j * qk_head * n_head, kb.p, kb.type, qk_head, nope,
                                   kv_lora, n_head, 1, absorbed.as<float>(), a_sc.p, stream);
                        mla_attention(absorbed.as<float>(),
                                      pj.q_pe + (std::size_t) j * n_rot * n_head, kv_k, kv_pe, kv_fmt_s,
                                      sinks.as<float>(), vb.p, vb.type, kv_lora, n_rot, v_head, n_head, 1,
                                      blk_kv_stride,
                                      d_pos.as<int32_t>() + t_off + j, blk_kv_pos, window,
                                      1.0f / std::sqrt((float) qk_head),
                                      kqv.as<float>() + (std::size_t) j * v_head * n_head, at_sc.p, stream,
                                      blk_kv_stride, d_nkv_arr + t_off + j, nullptr, 0, 0, nullptr, q8p);
                    }
                    const bool fuse_att_post_g = (t_cnt >= 1 && t_cnt <= 16 && hc == 4 && n_embd > 2048 && n_embd <= 4096);
                    mla_output(kqv.as<float>(), reduced.as<float>(), agate.p, agate.type, wo.p, wo.type,
                               fuse_att_post_g ? nullptr : pan.as<float>(), n_embd, v_head * n_head, t_cnt, rms_eps,
                               attn_out.as<float>(), o_sc.p, stream, cin, nullptr);
                    if (fuse_att_post_g)
                        hc_post_rms(attn_out.as<float>(), pan.as<float>(), st_in, post.as<float>(),
                                    n_embd, hc, t_cnt, rms_eps, st_out, stream);
                    else
                        hc_post(attn_out.as<float>(), st_in, post.as<float>(), n_embd, hc, t_cnt, st_out, stream);
                    return true;
                };

                // 1. Group A Attention -> immediately issue Group A Router + misses!
                if (!run_attn_group(0, nt_a)) return false;
                hc_pre_norm_q8(next.as<float>(), ffn_hcfn.p, ffn_hcs.as<float>(), ffn_hcb.as<float>(),
                               ffn_nm.as<float>(), n_embd, hc, nt_a, 2 * hc, rms_eps, hc_eps, magnitude,
                               scratch_hc.p, mixes.as<float>(), pre.as<float>(), ffn_post_s, ffn_red,
                               cur_q8.p, stream, mc, ffn_hcfn.type);
                const MatIn fa_in = mat_staged(mc, ffn_red, cur_q8.p, n_embd, nt_a, stream);
                latent_moe_window_issue_group(ffn_red, mw, n_embd, expert_dim, n_expert, g.top_k, nt_a, 0,
                                              g.routed_scale, routed_all, rw_all, m_sc.p, stream, fa_in);

                // 2. Group B Attention — OVERLAPPED WITH GROUP A'S PCIE/CPU MISSES!
                if (!run_attn_group(nt_a, nt_b)) return false;
                hc_pre_norm_q8(next.as<float>() + (std::size_t) nt_a * width_st, ffn_hcfn.p,
                               ffn_hcs.as<float>(), ffn_hcb.as<float>(), ffn_nm.as<float>(), n_embd, hc, nt_b,
                               2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p, mixes.as<float>(),
                               pre.as<float>(), ffn_post_s + (std::size_t) nt_a * hc,
                               ffn_red + (std::size_t) nt_a * n_embd, cur_q8.p, stream, mc, ffn_hcfn.type);
                const MatIn fb_in = mat_staged(mc, ffn_red + (std::size_t) nt_a * n_embd, cur_q8.p, n_embd, nt_b, stream);
                latent_moe_window_issue_group(ffn_red + (std::size_t) nt_a * n_embd, mw, n_embd, expert_dim,
                                              n_expert, g.top_k, nt_b, 1, g.routed_scale,
                                              routed_all + (std::size_t) nt_a * expert_dim,
                                              rw_all + (std::size_t) nt_a * g.top_k, m_sc.p, stream, fb_in);

                // 3. Group A MoE Collect + Finish — OVERLAPPED WITH GROUP B'S PCIE/CPU MISSES!
                mw.hc_residual = next.as<float>();
                mw.hc_post = ffn_post_s;
                mw.hc_out = state.as<float>();
                mw.hc_streams = hc;
                latent_moe_window_collect_group(ffn_red, routed_all, rw_all, mw, n_embd, expert_dim, expert_ff,
                                                g.top_k, nt_a, 0, g.swiglu_clamp, rms_eps,
                                                ffn_out.as<float>(), m_sc.p, stream);

                // 4. Group B MoE Collect + Finish
                mw.hc_residual = next.as<float>() + (std::size_t) nt_a * width_st;
                mw.hc_post = ffn_post_s + (std::size_t) nt_a * hc;
                mw.hc_out = state.as<float>() + (std::size_t) nt_a * width_st;
                mw.hc_streams = hc;
                latent_moe_window_collect_group(ffn_red + (std::size_t) nt_a * n_embd,
                                                routed_all + (std::size_t) nt_a * expert_dim,
                                                rw_all + (std::size_t) nt_a * g.top_k, mw, n_embd, expert_dim, expert_ff,
                                                g.top_k, nt_b, 1, g.swiglu_clamp, rms_eps,
                                                ffn_out.as<float>() + (std::size_t) nt_a * n_embd, m_sc.p, stream);

                if (!token_capturing) {
                    (void) cudaStreamQuery(stream);
                    if (!slices.wait_window_layer(il, we_a, we_b)) {
                        err = "true half-layer stagger window supply failed";
                        return false;
                    }
                }
                continue;
            }
        }

        const auto t_at = std::chrono::steady_clock::now();

        // Warm weights before capture and keep scratch pointers stable. KV position and length change on
        // device.
        static const bool verify_graph_option = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_VERIFY_GRAPH");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int verify_graph_max_nt = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_VERIFY_GRAPH_MAX_NT");
            const int n = v != nullptr ? std::atoi(v) : 4;
            return n < 1 ? 1 : (n > kWindowTokens ? kWindowTokens : n);
        }();
        // Prompt chunks in a speculative request also set speculative. Only decode-equivalent
        // windows use this graph. The async option preloads Engram rows into stable per-layer
        // buffers so no blocking table upload occurs during capture.
        const bool spec_capture = verify_graph_option && opt.speculative && opt.decode_equivalent &&
                                  nt > 1 && nt <= verify_graph_max_nt && async_option &&
                                  wk.slices.complete && !window_decode && !async_decode &&
                                  wk.spec_warm_nt == nt;
        // Report the first declined window to explain why capture was skipped.
        if (verify_graph_option && opt.speculative && opt.decode_equivalent && !spec_capture && il == 0) {
            static int said = 0;
            if (said++ == 0)
                std::fprintf(stderr,
                             "HY4_FLASH_VERIFY_GRAPH declined: nt=%d complete=%d window=%d async=%d graphs=%d "
                             "warm=%d spec_warm_nt=%d max_nt=%d token_path=%d layer_major=%d cache=%d base_pos=%d\n",
                             nt, wk.slices.complete ? 1 : 0, window_decode ? 1 : 0, async_decode ? 1 : 0,
                             graphs_enabled() ? 1 : 0, wk.warm ? 1 : 0, wk.spec_warm_nt, verify_graph_max_nt, token_path ? 1 : 0,
                             g_layer_major ? 1 : 0, opt.cache != nullptr ? 1 : 0, base_pos);
        }
        const bool can_capture = !opt.picture && opt.rope_delta == 0 && (!opt.speculative || spec_capture) && !g_layer_major && !token_path && opt.dfly == nullptr && res != nullptr && opt.cache != nullptr && (nt == 1 || spec_capture) && base_pos > 0 &&
                                 opt.on_block == nullptr && opt.teacher_state == nullptr &&
                                 opt.on_attn == nullptr &&
                                 opt.on_routing == nullptr && opt.on_routing_top32 == nullptr && opt.on_early_routing == nullptr &&
                                 pt == nullptr && !opt.poison_scratch &&
                                 graphs_enabled() && wk.warm && (!async_option || wk.async_primed || spec_capture);
        // Capture attention alone when isolating FFN capture failures.
        static const bool capture_attn_only = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_CAPTURE_ATTN_ONLY");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // Identify the first operation that invalidates stream capture.
        static const bool capture_probe = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_CAPTURE_PROBE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool partial_attn_graph = can_capture &&
            ((!wk.slices.complete && !async_decode) || (spec_capture && capture_attn_only));
        cudaGraphExec_t graph = can_capture ? wk.attn_graph[(std::size_t) il] : nullptr;
        const bool replay = graph != nullptr;
        const bool capturing = can_capture && !replay;
        auto probe = [&](const char* where) {
            if (!capture_probe || !capturing) return;
            cudaStreamCaptureStatus st{};
            if (cudaStreamGetCaptureInfo(stream, &st, nullptr) != cudaSuccess ||
                st != cudaStreamCaptureStatusActive) {
                static int said = 0;
                if (said++ == 0)
                    std::fprintf(stderr, "HY4_FLASH_CAPTURE_PROBE invalidated by nt=%d block=%d after %s\n",
                                 nt, il, where);
            }
        };
        if (capturing && cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "forward_prefill: cannot begin graph capture at block " + std::to_string(il);
            return false;
        }
        bool hc_trans_done = false;
        W hc_ffn_pfn{};
        S hc_ffn_q8{};
        if (!replay) {
        S cur_q8 = sc_pool.get(Scratch::kCurQ8, own::act_size(n_embd, nt));
        hc_pre_norm_q8(state.as<float>(), hcfn.p, hcs.as<float>(), hcb.as<float>(), anorm.as<float>(),
                       n_embd, hc, nt, 2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p,
                       mixes.as<float>(), pre.as<float>(), post.as<float>(), reduced.as<float>(),
                       cur_q8.p, stream, mc, hcfn.type);
        // The pair this half's projections read `reduced` through: the Q8_1 above, plus the FP16 image on a
        // prompt chunk.
        const MatIn cur_in = mat_staged(mc, reduced.as<float>(), cur_q8.p, n_embd, nt, stream);
        if (use_peer_attn) {
            if (nt == 1 && !g_layer_major) {
                wk.peer->attn_gate_decode_kick(il, cur_q8.p, stream);
            } else if (!wk.peer->attn_gate_prefill_begin(il, reduced.as<float>(), cur_q8.p, nt, stream)) {
                err = "forward_prefill: peer attn_gate_prefill_begin failed";
                return false;
            }
        }
        probe("hc_pre + norm + stage");

        S p_sc = sc_pool.get(Scratch::kProjSc,
                             mla_project_scratch_bytes(n_embd, q_lora, kv_lora, qk_head, n_rot, n_head, nt));
        S a_sc = sc_pool.get(Scratch::kAbsorbSc, mla_absorb_scratch_bytes(nope, nt, n_head));
        S absorbed = sc_pool.get(Scratch::kAbsorbed, (std::size_t) kv_lora * nt * n_head * 4);
        // Per-query verification uses each token's decode key count, window floor and
        // attention split to match the single-token reduction order.
        static const bool per_query_env = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_VERIFY_PER_QUERY");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // Batch per-query verification projections while retaining single-token arithmetic.
        static const bool pq_loop_env = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_PQ_LOOP");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool pq_merged = pq_meta.n_kv != nullptr && !pq_loop_env &&
                               mla_per_query_supported(kv_lora, n_rot, n_head, kv_format(*opt.cache) != kKvF32, kb.type, vb.type);
        const bool per_query = pq_merged || ((per_query_env || opt.exact_columns) && opt.cache != nullptr &&
                                             nt >= 2 && nt <= (opt.wide_verify ? own::kWideMaxTokens : kGemmT));
        // Sized by visible window (SWA ring cap / sparse top-k) rather than full kv_stride, keeping
        // graph scratch pointers stable while saving up to ~1.9 GB VRAM at 128K context.
        const bool swa_ring_blk = opt.cache != nullptr && opt.cache->block_is_ring(il);
        const bool sparse_compact = !sliding && wk.idx != nullptr && ix_k.p != nullptr &&
                                    opt.cache != nullptr && kv_format(*opt.cache) != kKvF32 &&
                                    strata::hy4_flash::own::compute_major() >= 8;
        const int attn_kv = attention_visible_kv(g, sliding, swa_ring_blk, sparse_compact, nt, kv_stride);
        S at_sc = sc_pool.get(Scratch::kAttnSc,
                              std::max(mla_attention_scratch_bytes(kv_lora, v_head, n_head, nt, attn_kv,
                                                                   max_sel),
                                       pq_merged ? mla_attention_scratch_bytes(kv_lora, v_head, n_head, nt,
                                                                               attn_kv, max_sel, true)
                                       : per_query ? mla_attention_scratch_bytes(kv_lora, v_head, n_head, 1,
                                                                                 attn_kv, max_sel)
                                                   : (std::size_t) 0));
        S kqv = sc_pool.get(Scratch::kKqv, (std::size_t) v_head * n_head * nt * 4);
        S o_sc = sc_pool.get(Scratch::kOutSc, mla_output_scratch_bytes(n_embd, v_head * n_head, nt));
        // Compute the attention gate concurrently with the exact verification path.
        static const bool gate_fork_env = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_GATE_FORK");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // One stream and two events per thread AND device: made on first use, made again when the thread's
        // device has changed, released at thread exit (errors ignored there - at process exit the runtime
        // may already be gone). A partial creation releases what it made.
        struct GateForkStream {
            cudaStream_t stream = nullptr;
            cudaEvent_t fork = nullptr, join = nullptr;
            int device = -1;
            void release() {
                if (join != nullptr) cudaEventDestroy(join);
                if (fork != nullptr) cudaEventDestroy(fork);
                if (stream != nullptr) cudaStreamDestroy(stream);
                stream = nullptr;
                fork = join = nullptr;
                device = -1;
            }
            bool ensure() {
                int dev = -1;
                if (cudaGetDevice(&dev) != cudaSuccess) return false;
                if (dev == device) return true;
                release();
                cudaStream_t s = nullptr;
                cudaEvent_t f = nullptr, j = nullptr;
                const bool made = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
                                  cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess &&
                                  cudaEventCreateWithFlags(&j, cudaEventDisableTiming) == cudaSuccess;
                stream = s;
                fork = f;
                join = j;
                if (!made) {
                    cudaGetLastError();
                    release();
                    return false;
                }
                device = dev;
                return true;
            }
            ~GateForkStream() { release(); }
        };
        static thread_local GateForkStream gate_fs;
        cudaEvent_t gate_join = nullptr;
        const bool gate_fork = !use_peer_attn && gate_fork_env && opt.exact_columns && nt > 1 && cur_in.q8 != nullptr &&
                               !mat_gemm_path(cur_in.mc, nt);
        if (gate_fork) {
            if (!gate_fs.ensure()) {
                err = "forward_prefill: the gate fork's stream and events could not be created";
                return false;
            }
            if (cudaEventRecord(gate_fs.fork, stream) != cudaSuccess ||
                cudaStreamWaitEvent(gate_fs.stream, gate_fs.fork, 0) != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                err = "forward_prefill: the gate fork could not leave the main stream";
                return false;
            }
            mla_gate(agate.p, agate.type, cur_in, n_embd, v_head * n_head, nt, o_sc.p, gate_fs.stream);
            if (cudaEventRecord(gate_fs.join, gate_fs.stream) != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                err = "forward_prefill: the gate fork's join event failed";
                return false;
            }
            gate_join = gate_fs.join;
        }
        // wq_a, wkv_a_mqa and the attention gate all read the same `reduced`, which nothing between them
        // writes, so the one Q8 made with the norm above serves all three.
        MlaProjected pj{};
        const ImageRope eff_rope = opt.picture ? opt.picture->rope : ImageRope{nullptr, 0, opt.rope_delta};
        mla_project(reduced.as<float>(), qa.p, qa.type, qan.as<float>(), qb.p, qb.type, kvm.p, kvm.type,
                    kvn.as<float>(), n_embd, q_lora, kv_lora, qk_head, n_rot, n_head, nt,
                    d_pos.as<int32_t>(), rms_eps, rope_base, p_sc.p, pj, cur_in, stream, eff_rope);
        probe("mla_project");
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // Rule-2 silicon A/B verdict across PRO 6000 (chunk=4096, +220 ms), RTX 3090 (chunk=1024, +333 ms),
        // and RTX 5070 (chunk=256, +1,250..5,000 ms): Strata's Tensor-Core absorbed `mla_latent_attn` is already
        // faster than unabsorbed K/V expansion across all tested tiers; keep opt-in only!
        static const bool unabsorbed_swa_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_UNABSORBED_SWA");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool want_unabsorbed_swa = unabsorbed_swa_on && sliding && !pq_merged && !per_query &&
            nt >= 128 && opt.cache != nullptr && mc != nullptr && !capturing && !token_capturing &&
            (kv_format(*opt.cache) == kKvF32 || kv_format(*opt.cache) == kKvF16);
#else
        const bool want_unabsorbed_swa = false;
#endif
        if (!want_unabsorbed_swa) {
            if (pq_merged) {
                // [kv_lora, nt, n_head], the batched layout, which is what the per-query attention reads.
                mla_absorb(pj.q, kb.p, kb.type, qk_head, nope, kv_lora, n_head, nt, absorbed.as<float>(), a_sc.p,
                           stream, &pq_meta);
            } else if (per_query) {
                for (int j = 0; j < nt; ++j)
                    mla_absorb(pj.q + (std::size_t) j * qk_head * n_head, kb.p, kb.type, qk_head, nope, kv_lora,
                               n_head, 1, absorbed.as<float>() + (std::size_t) j * kv_lora * n_head, a_sc.p, stream);
            } else {
                mla_absorb(pj.q, kb.p, kb.type, qk_head, nope, kv_lora, n_head, nt, absorbed.as<float>(), a_sc.p,
                           stream);
            }
            probe("mla_absorb");
        }
        // With a cache: append this chunk's rows, then attend over everything cached. Without: the chunk
        // attends itself.
        const void* keys = pj.kv_cmpr;
        const void* keys_pe = pj.k_pe;
        // Without a cache the rows are the projection's own, which are F32 whatever the cache would be.
        int keys_format = kKvF32;
        const int32_t* kv_pos = d_pos.as<int32_t>();
        const bool swa_ring = opt.cache != nullptr && opt.cache->block_is_ring(il);
        const bool swa_staged = swa_ring && nt > KvCache::kSwaVerifyMargin;
        int block_n_kv = n_kv;
        int block_kv_stride = kv_stride;
        const int32_t* block_d_n_kv = opt.cache != nullptr ? d_len.as<int32_t>() + 1 : nullptr;
        if (opt.cache != nullptr) {
            if (swa_staged) {
                if (!kv_cache_swa_stage_prefill(*opt.cache, il, base_pos, pj.kv_cmpr, pj.k_pe, nt,
                                                block_n_kv, err, stream))
                    return false;
                keys = opt.cache->stage_lat;
                keys_pe = opt.cache->stage_pe;
                keys_format = kv_format(*opt.cache);
                kv_pos = opt.cache->stage_pos;
                block_kv_stride = block_n_kv;
                block_d_n_kv = nullptr;
            } else {
                if (!kv_cache_append_dev(*opt.cache, il, d_len.as<int32_t>(), pj.kv_cmpr, pj.k_pe, nt, err,
                                         stream))
                    return false;
                probe("kv_cache_append_dev");
                // No sync: the append and the attention that reads it are on the same stream, in that order.
                // `--kv-resident`: transparently serve active_len <= resident_cells from VRAM, then switch
                // to authoritative pinned host RAM (invalidating captured graphs on the crossing!).
                if (opt.cache->resident_streaming && !swa_ring) {
                    const bool want_vram = (base_pos + nt) <= opt.cache->resident_cells;
                    if (want_vram != wk.kv_resident_vram_mode) {
                        wk.kv_resident_vram_mode = want_vram;
                        wk.invalidate_token_graph();
                        wk.invalidate_window_graphs();
                        wk.invalidate_verify_graphs();
                        for (auto& gr : wk.attn_graph) if (gr) { cudaGraphExecDestroy(gr); gr = nullptr; }
                    }
                }
                kv_cache_active_ptrs(*opt.cache, il, base_pos + nt, keys, keys_pe, block_kv_stride);
                // P6: In layer-major prefill on 12/16 GB --kv-resident beyond resident_cells, mirror
                // just this chunk's appended rows into the per-layer VRAM stage and read 100% VRAM!
                if (g_layer_major != nullptr && g_layer_major->kv_stage_layer == il &&
                    g_layer_major->kv_stage_lat.p != nullptr && g_layer_major->kv_stage_pe.p != nullptr &&
                    base_pos + nt <= g_layer_major->kv_stage_stride) {
                    const std::size_t l_off = (std::size_t)base_pos * g_layer_major->kv_stage_lat_rb;
                    const std::size_t l_cnt = (std::size_t)nt * g_layer_major->kv_stage_lat_rb;
                    const std::size_t p_off = (std::size_t)base_pos * g_layer_major->kv_stage_pe_rb;
                    const std::size_t p_cnt = (std::size_t)nt * g_layer_major->kv_stage_pe_rb;
                    if (cudaMemcpyAsync(static_cast<char*>(g_layer_major->kv_stage_lat.p) + l_off,
                                        static_cast<const char*>(opt.cache->kv_cmpr[(std::size_t)il]) + l_off,
                                        l_cnt, cudaMemcpyDefault, stream) == cudaSuccess &&
                        cudaMemcpyAsync(static_cast<char*>(g_layer_major->kv_stage_pe.p) + p_off,
                                        static_cast<const char*>(opt.cache->k_pe[(std::size_t)il]) + p_off,
                                        p_cnt, cudaMemcpyDefault, stream) == cudaSuccess) {
                        keys = g_layer_major->kv_stage_lat.p;
                        keys_pe = g_layer_major->kv_stage_pe.p;
                        block_kv_stride = g_layer_major->kv_stage_stride;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                keys_format = kv_format(*opt.cache);
                if (swa_ring) {
                    kv_pos = opt.cache->ring_kv_pos[(std::size_t) il];
                    block_kv_stride = opt.cache->block_cap[(std::size_t) il];
                    block_n_kv = std::min(n_kv, block_kv_stride);
                } else {
                    kv_pos = d_kv_pos.as<int32_t>();
                }
            }
        }
        // Update the sparse index even before selection becomes necessary.
        const int32_t* sel = nullptr;
        int n_sel = 0;
        bool sel_is_slots = false;
        MlaPerQuery pq_use = pq_meta;
        if (!sliding && ix_k.p != nullptr && opt.cache != nullptr && wk.idx != nullptr) {
            const int ilayer = wk.idx->ids[(std::size_t) il];
            probe("before the indexer");
            const IndexerPlan plan = indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, base_pos, nt);
            if (ilayer >= 0) {
                S ix_sc = sc_pool.get(Scratch::kIndexerSc,
                                      indexer_scratch_bytes(g.idx_heads, g.idx_key_dim, g.idx_kpool, nt,
                                                            wk.idx->max_pool, plan.n_sel));
                S ix_sel = sc_pool.get(Scratch::kIndexerSel,
                                       (std::size_t) (window_decode ? std::max(1,max_sel) : (plan.n_sel > 0 ? plan.n_sel : 1)) * nt * 4);
                if (ix_sc.p == nullptr || ix_sel.p == nullptr) {
                    logits_out.clear();
                    err = "forward_prefill: indexer scratch allocation failed";
                    return false;
                }
                IndexerWeights iw{};
                iw.attn_k = ix_k.p;            iw.attn_k_type = ix_k.type;
                iw.attn_q_b = ix_qb.p;         iw.attn_q_b_type = ix_qb.type;
                iw.proj = ix_pr.p;             iw.proj_type = ix_pr.type;
                iw.value = ix_cv.p;            iw.value_type = ix_cv.type;
                iw.gate = ix_cg.p;             iw.gate_type = ix_cg.type;
                iw.k_norm = ix_kn.as<float>();
                iw.compressor_norm = ix_cn.as<float>();
                iw.ape = ix_ape.as<float>();
                indexer_select(*wk.idx, ilayer, iw, plan, cur_in.q8, reduced.as<float>(), pj.q_resid_q8,
                               pj.q_resid, mc, n_embd, q_lora, g.idx_heads, n_rot, nt, base_pos,
                               d_pos.as<int32_t>(), rope_base, rms_eps, ix_sel.as<int32_t>(), ix_sc.p,
                               stream, eff_rope,
                               opt.dfly != nullptr && opt.dfly->mode == DflyCapture::Mode::verify_window
                                   ? (float*) opt.dfly->vg[(std::size_t) ilayer] : nullptr);
                if (opt.dfly != nullptr && plan.engaged) {
                    // The selection buffer is shared by every sparse block and the next one overwrites it,
                    // so a block the drafter reads is copied out NOW, same stream, before that.
                    DflyCapture& d = *opt.dfly;
                    const bool tail = d.mode == DflyCapture::Mode::prefill_tail;
                    for (std::size_t i = 0; i < d.sel_blocks.size(); ++i) {
                        if (d.sel_blocks[i] != il) continue;
                        if (plan.n_sel > d.sel_cap) { err = "dfly: selection wider than the capture"; return false; }
                        const int rows = tail ? 1 : nt;
                        const int32_t* from = ix_sel.as<int32_t>() + (tail ? (std::size_t) (nt - 1) * plan.n_sel : 0);
                        if (cudaMemcpyAsync(d.sel[i], from, (std::size_t) rows * plan.n_sel * 4,
                                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                            err = "dfly: the selection copy failed at block " + std::to_string(il);
                            return false;
                        }
                    }
                }
                if (plan.engaged) {
                    sel = ix_sel.as<int32_t>();
                    n_sel = plan.n_sel;
                    // Report the first use of sparse selection.
                    static bool said = false;
                    if (!said) {
                        said = true;
                        std::fprintf(stderr,
                                     "hy4_flash indexer: ENGAGED at position %d - %d of %d visible pools kept, "
                                     "%d cells a token\n",
                                     base_pos, plan.n_top, (base_pos + nt) / g.idx_kpool, plan.n_sel);
                    }
                    // W2-2 + E12: When --kv-resident overflows VRAM (> resident_cells), coalesce the top-512
                    // DSA-selected pages across L0 VRAM + L1 VRAM ring + pinned host RAM / E12 SSD into a
                    // contiguous VRAM slab (and persistent 6.8 MiB DFly slab for layers {25,29,33,37,41}!)
                    // so all 32 attention heads read 100% from VRAM across BOTH AR (nt=1) AND DFly verify (nt=2..8)!
                    if (opt.cache != nullptr && opt.cache->resident_streaming && !swa_ring &&
                        (base_pos + nt) > opt.cache->resident_cells && n_sel > 0) {
                        if (nt == 1 && n_sel <= opt.cache->gather_cap) {
                            const void* g_lat = nullptr;
                            const void* g_pe = nullptr;
                            const int32_t* g_pos = nullptr;
                            int g_n_kv = 0;
                            if (kv_cache_3zone_gather(*opt.cache, il, sel, n_sel, base_pos + nt,
                                                      g_lat, g_pe, g_pos, g_n_kv, stream, base_pos)) {
                                keys = g_lat;
                                keys_pe = g_pe;
                                kv_pos = g_pos;
                                block_n_kv = g_n_kv;
                                block_kv_stride = g_n_kv;
                                block_d_n_kv = nullptr;
                                sel = nullptr;
                                n_sel = 0;
                            }
                        } else if (nt >= 2 && nt <= 8 && (pq_merged || opt.cache->ssd_spill) && max_sel > 0 &&
                                   n_sel <= KvCache::kGatherCap && n_sel * nt <= opt.cache->gather_cap) {
                            const void* g_lat = nullptr;
                            const void* g_pe = nullptr;
                            const int32_t* g_pos = nullptr;
                            const int32_t* g_sel_local = nullptr;
                            const int32_t* g_pq_n_kv = nullptr;
                            int g_stride = 0;
                            if (kv_cache_3zone_gather_batch(*opt.cache, il, sel, n_sel, nt, base_pos + nt,
                                                            base_pos + nt - 1, g_lat, g_pe, g_pos,
                                                            g_sel_local, g_pq_n_kv, g_stride, stream)) {
                                keys = g_lat;
                                keys_pe = g_pe;
                                kv_pos = g_pos;
                                sel = g_sel_local;
                                sel_is_slots = true;
                                block_n_kv = g_stride;
                                block_kv_stride = g_stride;
                                block_d_n_kv = nullptr;
                                if (pq_merged) pq_use.n_kv = const_cast<int32_t*>(g_pq_n_kv);
                            }
                        }
                    }
                } else if (sparse_compact && attn_kv < block_kv_stride) {
                    // Before indexer engagement, live keys are strictly <= idx_top_k <= attn_kv;
                    // match block_kv_stride to the visible-window scratch capacity.
                    block_kv_stride = attn_kv;
                }
            }
        }
        probe("the indexer");
        MlaSm120PlanarQ8 sm120_q8_view{};
        const MlaSm120PlanarQ8* sm120_q8_ptr = nullptr;
        if (opt.cache != nullptr && opt.cache->sm120_planar_q8 && !swa_staged &&
            (std::size_t) il < opt.cache->sm120_q8_codes.size() &&
            opt.cache->sm120_q8_codes[(std::size_t) il] != nullptr) {
            sm120_q8_view.codes = static_cast<const int8_t*>(opt.cache->sm120_q8_codes[(std::size_t) il]);
            sm120_q8_view.scales = opt.cache->sm120_q8_scales[(std::size_t) il];
            sm120_q8_ptr = &sm120_q8_view;
        }
        bool did_unabsorbed_swa = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (want_unabsorbed_swa && (keys_format == kKvF32 || keys_format == kKvF16) &&
            block_n_kv > 0 && block_kv_stride == block_n_kv) {
            const std::size_t unabs_need = selective_dense_pp::unabsorbed_swa_scratch_bytes(
                n_head, kv_lora, nope, v_head, block_n_kv);
            // Bound transient scratch to <= 320 MiB (reuses existing Scratch::kAttnSc -> 0 B persistent VRAM!).
            if (unabs_need > 0 && unabs_need <= (std::size_t(320) << 20)) {
                S unabs_sc = sc_pool.get(Scratch::kAttnSc, unabs_need);
                void* blas_h = mat_cublas_handle(mc, stream);
                if (unabs_sc.p != nullptr && blas_h != nullptr) {
                    selective_dense_pp::UnabsorbedSwaParams sp{};
                    sp.q = pj.q;
                    sp.q_pe = pj.q_pe;
                    sp.kv_cmpr = keys;
                    sp.k_pe = keys_pe;
                    sp.kv_format = keys_format;
                    sp.wk_b = kb.p;
                    sp.wk_b_type = kb.type;
                    sp.wv_b = vb.p;
                    sp.wv_b_type = vb.type;
                    sp.sinks = sinks.as<float>();
                    sp.q_pos = d_pos.as<int32_t>();
                    sp.kv_pos = kv_pos;
                    sp.n_tok = nt;
                    sp.n_kv = block_n_kv;
                    sp.n_head = n_head;
                    sp.kv_lora = kv_lora;
                    sp.qk_head = qk_head;
                    sp.nope = nope;
                    sp.n_rot = n_rot;
                    sp.v_head = v_head;
                    sp.causal_window = window;
                    sp.kq_scale = 1.0f / std::sqrt((float) qk_head);
                    sp.out = kqv.as<float>();
                    sp.scratch = unabs_sc.p;
                    sp.scratch_bytes = unabs_need;
                    sp.max_kv_tile = std::max(1024, block_n_kv);
                    did_unabsorbed_swa = selective_dense_pp::run_unabsorbed_swa_prefill(sp, blas_h, stream);
                }
            }
        }
#endif
        if (!did_unabsorbed_swa) {
            if (want_unabsorbed_swa) {
                mla_absorb(pj.q, kb.p, kb.type, qk_head, nope, kv_lora, n_head, nt, absorbed.as<float>(), a_sc.p,
                           stream);
            }
            const bool e12_ssd_prefill_chunked =
                !pq_merged && !per_query && nt > 8 && opt.cache != nullptr && opt.cache->ssd_spill &&
                !swa_ring && sel != nullptr && n_sel > 0 && n_sel <= KvCache::kGatherCap &&
                (base_pos + nt) > opt.cache->ssd_ram_cells;
            if (e12_ssd_prefill_chunked) {
                // E12: When cold KV overflows the compact host RAM ring to SSD during long prefill (nt > 8),
                // stream sub-batches of up to 8 tokens through kv_cache_3zone_gather_batch so mla_attention
                // reads ONLY top-512 selected DSA pages from VRAM/SSD with zero OOB reads & exact parity!
                const std::size_t sub_abs_bytes = (std::size_t) kv_lora * 8u * (std::size_t) n_head * sizeof(float);
                Buf sub_abs(sub_abs_bytes);
                if (!sub_abs.p) {
                    err = "forward_prefill: E12 SSD prefill sub-batch scratch allocation failed";
                    return false;
                }
                for (int t0 = 0; t0 < nt; t0 += 8) {
                    const int sub_nt = std::min(8, nt - t0);
                    const std::size_t width_b = (std::size_t) sub_nt * (std::size_t) kv_lora * sizeof(float);
                    const std::size_t spitch_b = (std::size_t) nt * (std::size_t) kv_lora * sizeof(float);
                    if (cudaMemcpy2DAsync(sub_abs.p, width_b,
                                          absorbed.as<float>() + (std::size_t) t0 * kv_lora, spitch_b,
                                          width_b, (std::size_t) n_head, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        err = "forward_prefill: E12 SSD prefill absorbed slice copy failed";
                        return false;
                    }
                    const void* g_lat = nullptr;
                    const void* g_pe = nullptr;
                    const int32_t* g_pos = nullptr;
                    const int32_t* g_sel_local = nullptr;
                    const int32_t* g_pq_n_kv = nullptr;
                    int g_n_kv = 0;
                    bool g_ok = false;
                    if (sub_nt == 1) {
                        g_ok = kv_cache_3zone_gather(*opt.cache, il, sel + (std::size_t) t0 * n_sel, n_sel,
                                                     base_pos + t0 + 1, g_lat, g_pe, g_pos, g_n_kv, stream, -1);
                    } else {
                        g_ok = kv_cache_3zone_gather_batch(*opt.cache, il, sel + (std::size_t) t0 * n_sel, n_sel,
                                                           sub_nt, base_pos + t0 + sub_nt, -1,
                                                           g_lat, g_pe, g_pos, g_sel_local, g_pq_n_kv, g_n_kv, stream);
                    }
                    if (!g_ok) {
                        err = "forward_prefill: E12 SSD prefill 3-zone gather failed at block " + std::to_string(il);
                        return false;
                    }
                    mla_attention(sub_abs.as<float>(),
                                  pj.q_pe + (std::size_t) t0 * n_head * n_rot,
                                  g_lat, g_pe, keys_format, sinks.as<float>(), vb.p, vb.type,
                                  kv_lora, n_rot, v_head, n_head, sub_nt, g_n_kv,
                                  d_pos.as<int32_t>() + t0, g_pos, window, 1.0f / std::sqrt((float) qk_head),
                                  kqv.as<float>() + (std::size_t) t0 * n_head * v_head,
                                  at_sc.p, stream, g_n_kv, nullptr,
                                  sub_nt == 1 ? nullptr : g_sel_local, sub_nt == 1 ? 0 : n_sel, max_sel,
                                  nullptr, nullptr, sub_nt > 1);
                }
            } else if (pq_merged) {
                // Every query's own count comes from pq_use; n_kv is the largest of them.
                mla_attention(absorbed.as<float>(), pj.q_pe, keys, keys_pe, keys_format, sinks.as<float>(), vb.p,
                              vb.type, kv_lora, n_rot, v_head, n_head, nt,
                              sel_is_slots ? block_kv_stride : std::min(base_pos + nt, block_kv_stride),
                              d_pos.as<int32_t>(), kv_pos, window, 1.0f / std::sqrt((float) qk_head), kqv.as<float>(),
                              at_sc.p, stream, block_kv_stride, nullptr, sel, n_sel, max_sel, &pq_use, sm120_q8_ptr,
                              sel_is_slots);
            } else if (per_query) {
                // Query j as the decode step at base_pos + j: the host n_kv is what that step's device count
                // holds (len + 1), so passing it with no device count gives the kernel the same partition.
                for (int j = 0; j < nt; ++j)
                    mla_attention(absorbed.as<float>() + (std::size_t) j * kv_lora * n_head,
                                  pj.q_pe + (std::size_t) j * n_rot * n_head, keys, keys_pe, keys_format,
                                  sinks.as<float>(), vb.p, vb.type, kv_lora, n_rot, v_head, n_head, 1,
                                  std::min(base_pos + j + 1, block_kv_stride), d_pos.as<int32_t>() + j, kv_pos, window,
                                  1.0f / std::sqrt((float) qk_head),
                                  kqv.as<float>() + (std::size_t) j * v_head * n_head, at_sc.p, stream, block_kv_stride,
                                  nullptr, sel != nullptr ? sel + (std::size_t) j * n_sel : nullptr, n_sel, max_sel,
                                  nullptr, sm120_q8_ptr);
            } else {
                mla_attention(absorbed.as<float>(), pj.q_pe, keys, keys_pe, keys_format, sinks.as<float>(), vb.p, vb.type, kv_lora,
                              n_rot, v_head, n_head, nt, block_n_kv, d_pos.as<int32_t>(), kv_pos, window,
                              1.0f / std::sqrt((float) qk_head), kqv.as<float>(), at_sc.p, stream, block_kv_stride,
                              block_d_n_kv, sel, n_sel, max_sel, nullptr, sm120_q8_ptr, sel_is_slots);
            }
        }
        if (swa_staged && !kv_cache_swa_commit_prefill(*opt.cache, il, base_pos, nt, err, stream))
            return false;
        probe("mla_attention");
        // C4: While GPU executes MLA attention + output projection for layer `il`, issue CPU L3
        // `_mm_prefetch` hints for top-K hottest non-resident RAM experts of layer `il`!
        if (!g_layer_major && nt <= 8 && !capturing && !token_capturing && !slices.complete &&
            !slices.ssd_active && slices.hot_cache && spec.expert_ordinal >= 0 &&
            slices.n_expert > 0 && slices.pool_of.size() > (std::size_t)il && slices.pool_of[(std::size_t)il] >= 0) {
            static const int c4_k = detect_arch_tuning(own::engine_device()).c4_prefetch_experts;
            if (c4_k > 0) {
                const int E_c4 = slices.n_expert;
                const std::size_t base_k = (std::size_t)il * (std::size_t)E_c4;
                if (base_k + (std::size_t)E_c4 <= slices.slot_of.size()) {
                    const TensorInfo* tg_c4 = slices.exclusive ? nullptr : gg.info(blk(il) + "ffn_gate_exps.weight");
                    const std::size_t per_g = tg_c4 ? (hy4_tensor_payload_bytes(*tg_c4) / (std::size_t)E_c4) : 0;
                    const uint64_t base_g = tg_c4 ? (gg.data_start() + tg_c4->offset) : 0;
                    int issued = 0;
                    // Quick scan for top-c4_k hottest non-resident experts (fixed small stride, < 2 us).
                    int top_e[16];
                    uint16_t top_s[16];
                    const int lim = std::min(c4_k, 16);
                    for (int e = 0; e < E_c4; ++e) {
                        if (slices.slot_of[base_k + (std::size_t)e] >= 0) continue;
                        const uint16_t sc = slices.heat.score(base_k + (std::size_t)e);
                        if (sc == 0) continue;
                        if (issued < lim) {
                            top_e[issued] = e; top_s[issued] = sc; ++issued;
                        } else {
                            int min_i = 0;
                            for (int j = 1; j < lim; ++j) if (top_s[j] < top_s[min_i]) min_i = j;
                            if (sc > top_s[min_i]) { top_e[min_i] = e; top_s[min_i] = sc; }
                        }
                    }
                    for (int j = 0; j < issued; ++j) {
                        const int e = top_e[j];
                        const void* rp = slices.exclusive
                            ? slices.ram_plane((int)(base_k + (std::size_t)e), 0)
                            : (per_g > 0 ? gg.at(base_g + (uint64_t)e * per_g, per_g) : nullptr);
                        if (rp != nullptr) {
                            const char* cp = static_cast<const char*>(rp);
                            c4_prefetch_line(cp);
                            c4_prefetch_line(cp + 64);
                            c4_prefetch_line(cp + 128);
                            c4_prefetch_line(cp + 192);
                        }
                    }
                    if (issued > 0) g_v3_c4_l3_pf.fetch_add((uint64_t)issued, std::memory_order_relaxed);
                }
            }
        }
        // Optionally compare per-query intermediate attention values against a reference.
        static const bool pq_check = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_PQ_CHECK");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (pq_merged && pq_check) {
            const std::size_t na = (std::size_t) kv_lora * nt * n_head, nk = (std::size_t) v_head * n_head * nt;
            Buf ra(na * 4), rk(nk * 4);
            for (int j = 0; j < nt; ++j) {
                mla_absorb(pj.q + (std::size_t) j * qk_head * n_head, kb.p, kb.type, qk_head, nope, kv_lora,
                           n_head, 1, ra.as<float>() + (std::size_t) j * kv_lora * n_head, a_sc.p, stream);
                mla_attention(ra.as<float>() + (std::size_t) j * kv_lora * n_head,
                              pj.q_pe + (std::size_t) j * n_rot * n_head, keys, keys_pe, keys_format,
                              sinks.as<float>(), vb.p, vb.type, kv_lora, n_rot, v_head, n_head, 1,
                              base_pos + j + 1, d_pos.as<int32_t>() + j, kv_pos, window,
                              1.0f / std::sqrt((float) qk_head),
                              rk.as<float>() + (std::size_t) j * v_head * n_head, at_sc.p, stream, block_kv_stride,
                              nullptr, sel != nullptr ? sel + (std::size_t) j * n_sel : nullptr, n_sel, max_sel);
            }
            std::vector<uint32_t> ga(na), gk(nk), wa(na), wkq(nk);
            cudaStreamSynchronize(stream);
            cudaMemcpy(ga.data(), absorbed.p, na * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gk.data(), kqv.p, nk * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wa.data(), ra.p, na * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wkq.data(), rk.p, nk * 4, cudaMemcpyDeviceToHost);
            // merged absorbed is [kv_lora, nt, n_head]; the reference's query t is [kv_lora, n_head]
            std::size_t bad_a = 0, bad_k = 0;
            for (int h = 0; h < n_head; ++h)
                for (int t = 0; t < nt; ++t)
                    for (int d = 0; d < kv_lora; ++d)
                        bad_a += ga[((std::size_t) h * nt + t) * kv_lora + d] !=
                                 wa[((std::size_t) t * n_head + h) * kv_lora + d];
            for (std::size_t x = 0; x < nk; ++x) bad_k += gk[x] != wkq[x];
            static std::size_t blocks = 0, values = 0, bad_blocks = 0;
            ++blocks;
            values += na + nk;
            if (bad_a != 0 || bad_k != 0) {
                ++bad_blocks;
                std::fprintf(stderr, "DFLY_PQ_CHECK MISMATCH block %d pos %d nt %d: absorbed %zu/%zu, kqv %zu/%zu\n",
                             il, base_pos, nt, bad_a, na, bad_k, nk);
            }
            if (il == n_blocks - 1)
                std::fprintf(stderr, "DFLY_PQ_CHECK pos %d nt %d: %zu blocks, %zu values, %zu blocks differ\n",
                             base_pos, nt, blocks, values, bad_blocks);
        }
        // The attention's own output, BEFORE `mla_output` - which gates `kqv` in place, so after it the raw
        // result is gone. A block's two halves, told apart.
        if (opt.on_attn != nullptr) {
            cudaStreamSynchronize(stream);
            opt.on_attn(il, kqv.as<float>(), opt.user);
        }
        const bool fuse_att_post = (nt >= 1 && nt <= 16 && !g_layer_major && hc == 4 && n_embd > 2048 && n_embd <= 4096);
        if (use_peer_attn && nt == 1 && fuse_att_post) {
            char* op = static_cast<char*>(o_sc.p);
            op += ((std::size_t) v_head * n_head * nt * sizeof(float) + 15) & ~(std::size_t) 15;
            wk.peer->attn_wo_decode_fused(il, kqv.as<float>(), pan.as<float>(), state.as<float>(),
                                          post.as<float>(), rms_eps, attn_out.as<float>(), op,
                                          next.as<float>(), stream);
            probe("peer_attn_wo + hc_post_rms");
        } else if (use_peer_attn) {
            if (!wk.peer->attn_wo_prefill(il, kqv.as<float>(), fuse_att_post ? nullptr : pan.as<float>(), nt, rms_eps,
                                          attn_out.as<float>(), o_sc.p, mc, stream)) {
                err = "forward_prefill: peer attn_wo_prefill failed";
                return false;
            }
            probe("peer_attn_wo_prefill");
            if (fuse_att_post)
                hc_post_rms(attn_out.as<float>(), pan.as<float>(), state.as<float>(), post.as<float>(),
                            n_embd, hc, nt, rms_eps, next.as<float>(), stream);
            else
                hc_post(attn_out.as<float>(), state.as<float>(), post.as<float>(), n_embd, hc, nt, next.as<float>(),
                        stream);
            probe("hc_post (end of the attention half)");
        } else {
            mla_output(kqv.as<float>(), reduced.as<float>(), agate.p, agate.type, wo.p, wo.type,
                       fuse_att_post ? nullptr : pan.as<float>(), n_embd,
                       v_head * n_head, nt, rms_eps, attn_out.as<float>(), o_sc.p, stream, cur_in, gate_join);
            probe("mla_output");
            // W2-4: HC transition fusion — EXPLICITLY REJECTED (Rule 2 silicon evidence on RTX PRO 6000):
            // 1-CTA version regressed -5.2% (75.40 vs 79.52 t/s) and 32-CTA parallel version regressed -1.7%
            // (78.14 vs 79.49 t/s) vs separate hc_post_rms_v2 + hc_pre_norm_q8_v2 due to register pressure
            // reducing occupancy on 384 KiB hc_ffn_fn reads. Default OFF (opt-in diagnostic only).
            static const bool hc_trans_v2_on = [] {
                const char* e = std::getenv("STRATA_HY4_FLASH_HC_TRANSITION_V2");
                return e != nullptr && std::atoi(e) != 0;
            }();
            const bool can_hc_trans = hc_trans_v2_on && fuse_att_post && !partial_attn_graph &&
                                      !g_layer_major && opt.on_early_routing == nullptr &&
                                      nt >= 1 && nt <= 8 && hc == 4 && n_embd <= 4096;
            if (can_hc_trans) {
                W hcffn_t = take(gg, rs, budget, blk(il) + "hc_ffn_fn.weight");
                W hcfs_t  = take(gg, rs, budget, blk(il) + "hc_ffn_scale.weight");
                W hcfb_t  = take(gg, rs, budget, blk(il) + "hc_ffn_base.weight");
                W fnorm_t = take(gg, rs, budget, blk(il) + "ffn_norm.weight");
                W pfn_t   = take(gg, rs, budget, blk(il) + "post_ffw_norm.weight");
                S fq8_t   = sc_pool.get(Scratch::kCurQ8, own::act_size(n_embd, nt));
                if (hcffn_t.p && hcfs_t.p && hcfb_t.p && fnorm_t.p && fq8_t.p &&
                    (hcffn_t.type == own::kTypeF32 || hcffn_t.type == own::kTypeBF16) &&
                    own::hc_transition_fused_v2(
                        attn_out.as<float>(), pan.as<float>(), state.as<float>(), post.as<float>(),
                        hcffn_t.p, hcffn_t.type, hcfs_t.as<float>(), hcfb_t.as<float>(), fnorm_t.as<float>(),
                        n_embd, nt, 2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p,
                        next.as<float>(), mixes.as<float>(), post.as<float>(), reduced.as<float>(),
                        fq8_t.p, stream)) {
                    hc_trans_done = true;
                    hc_ffn_pfn = std::move(pfn_t);
                    hc_ffn_q8 = std::move(fq8_t);
                    probe("hc_transition_fused_v2 (attn_post + ffn_pre)");
                }
            }
            if (!hc_trans_done) {
                // The residual is the state the block RECEIVED - after Engram, where there is one.
                if (fuse_att_post)
                    hc_post_rms(attn_out.as<float>(), pan.as<float>(), state.as<float>(), post.as<float>(),
                                n_embd, hc, nt, rms_eps, next.as<float>(), stream);
                else
                    hc_post(attn_out.as<float>(), state.as<float>(), post.as<float>(), n_embd, hc, nt, next.as<float>(),
                            stream);
                probe("hc_post (end of the attention half)");
            }
        }
        }  // !replay
        // Partial residency: only the pure-GPU attention half is captured. Host expert planning and
        // every FFN operation still execute below on every token, including a graph replay.
        if (capture_probe && capturing) probe("everything before EndCapture");
        if (partial_attn_graph) {
            if (capturing) {
                cudaGraph_t g{};
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess ||
                    cudaGraphInstantiate(&graph, g, nullptr, nullptr, 0) != cudaSuccess) {
                    err = "forward_prefill: partial attention graph capture failed at block " + std::to_string(il);
                    return false;
                }
                std::size_t nodes = 0;
                cudaGraphGetNodes(g, nullptr, &nodes);
                if(async_decode){std::size_t nodes=0;cudaGraphGetNodes(g,nullptr,&nodes);std::fprintf(stderr,"ASYNC_GRAPH layer=%d nodes=%zu\n",il,nodes); }
            cudaGraphDestroy(g);
                wk.attn_graph[(std::size_t) il] = graph;
                std::fprintf(stderr, "CAUSAL_PARTIAL_GRAPH layer=%d nodes=%zu captured\n", il, nodes);
            }
            if (cudaGraphLaunch(graph, stream) != cudaSuccess) {
                err = "forward_prefill: partial attention graph launch failed at block " + std::to_string(il);
                return false;
            }
        }
        // Swap residual buffers on the host after queuing the current layer.
        std::swap(state, next);
        // Plan 3 Y1: Early next-layer router forecast hook (uses post-attention residual state `state`
        // fed through layer il+1's hc_ffn + ffn_norm + gate_inp to predict il+1's top-16 experts!).
        if (opt.on_early_routing != nullptr && il + 1 < n_blocks &&
            g.layers[(std::size_t)(il + 1)].expert_ordinal >= 0 && !g_layer_major) {
            DenseResidency::Slot* rs_n = res != nullptr ? res->slots[(std::size_t)(il + 1)] : nullptr;
            W e_fn   = take(gg, rs_n, budget, blk(il + 1) + "hc_ffn_fn.weight");
            W e_sc   = take(gg, rs_n, budget, blk(il + 1) + "hc_ffn_scale.weight");
            W e_ba   = take(gg, rs_n, budget, blk(il + 1) + "hc_ffn_base.weight");
            W e_nm   = take(gg, rs_n, budget, blk(il + 1) + "ffn_norm.weight");
            W e_gi   = take(gg, rs_n, budget, blk(il + 1) + "ffn_gate_inp.weight");
            W e_pb   = take(gg, rs_n, budget, blk(il + 1) + "exp_probs_b.bias");
            if (e_fn.p && e_sc.p && e_ba.p && e_nm.p && e_gi.p) {
                S e_q8 = sc_pool.get(Scratch::kCurQ8, own::act_size(n_embd, nt));
                hc_pre_norm_q8(state.as<float>(), e_fn.p, e_sc.as<float>(), e_ba.as<float>(), e_nm.as<float>(),
                               n_embd, hc, nt, 2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p,
                               mixes.as<float>(), pre.as<float>(), post.as<float>(), reduced.as<float>(),
                               e_q8.p, stream, mc, e_fn.type);
                Buf e_logits((std::size_t) g.n_experts * (std::size_t) nt * sizeof(float));
                Buf e_ids((std::size_t) g.top_k * (std::size_t) nt * sizeof(int32_t));
                Buf e_rw((std::size_t) g.top_k * (std::size_t) nt * sizeof(float));
                if (e_logits.p && e_ids.p && e_rw.p) {
                    f32_matvec_dequant(e_gi.p, e_gi.type, reduced.as<float>(), e_logits.as<float>(),
                                       n_embd, g.n_experts, nt, stream);
                    own::router_sigmoid(e_logits.as<float>(), e_pb.p ? e_pb.as<float>() : nullptr,
                                        e_ids.as<int32_t>(), e_rw.as<float>(), g.n_experts, g.top_k, nt,
                                        g.routed_scale, stream);
                    cudaStreamSynchronize(stream);
                    opt.on_early_routing(il, il + 1, e_ids.as<int32_t>(), opt.user);
                }
            }
        }
        const bool lm_prepare_only = (g_layer_major && g_layer_major->moe_phase == LayerMajorCall::MoePhase::Prepare &&
                                      spec.expert_ordinal >= 0);
        if (lm_prepare_only) {
            if (!lm_state_store_from_dev(*g_layer_major, state.as<float>(), g_layer_major->state_offset,
                                         (std::size_t)n_embd * hc * nt, stream)) {
                err = "forward_prefill: super-moe post-attn state store failed";
                return false;
            }
        }
        if (pt != nullptr) {
            cudaStreamSynchronize(stream);
            tick(pt->attention, t_at);
        }
        // Freed before the FFN half uploads its own, so a pass that streams peaks at one half of one
        // block. With a residency these are no-ops: the whole point is that the next step finds them.
        hcfn.reset(); qa.reset(); qb.reset(); kvm.reset(); kb.reset(); vb.reset(); agate.reset(); wo.reset();

        // Wave 10: On non-final chunks of the final trunk layer, KV[il] and wk.idx are already written above;
        // their post-FFN residual is never consumed when only the last token row enters output_head (0-ULP exact!).
        if (g_layer_major && g_layer_major->skip_dead_ffn && il == n_blocks - 1) continue;
        // Capture the FFN with attention when expert execution supports it.
        const auto t_fw = std::chrono::steady_clock::now();
        if (!replay || partial_attn_graph) {
        W pfn{};
        S f_cur_q8{};
        if (hc_trans_done) {
            pfn = std::move(hc_ffn_pfn);
            f_cur_q8 = std::move(hc_ffn_q8);
        } else {
            W hcffn = take(gg, rs, budget, blk(il) + "hc_ffn_fn.weight");
            W hcfs = take(gg, rs, budget, blk(il) + "hc_ffn_scale.weight");
            W hcfb = take(gg, rs, budget, blk(il) + "hc_ffn_base.weight");
            W fnorm = take(gg, rs, budget, blk(il) + "ffn_norm.weight");
            pfn = take(gg, rs, budget, blk(il) + "post_ffw_norm.weight");
            f_cur_q8 = sc_pool.get(Scratch::kCurQ8, own::act_size(n_embd, nt));
            hc_pre_norm_q8(state.as<float>(), hcffn.p, hcfs.as<float>(), hcfb.as<float>(), fnorm.as<float>(),
                           n_embd, hc, nt, 2 * hc, rms_eps, hc_eps, magnitude, scratch_hc.p,
                           mixes.as<float>(), pre.as<float>(), post.as<float>(), reduced.as<float>(),
                           f_cur_q8.p, stream, mc, hcffn.type);
        }
        // The pair this half's projections read `reduced` through - the router, the shared expert and the
        // experts' down-projection all take it.
        const MatIn f_cur_in = mat_staged(mc, reduced.as<float>(), f_cur_q8.p, n_embd, nt, stream);
        if (pt != nullptr) tick(pt->weights, t_fw);

        const auto t_ff = std::chrono::steady_clock::now();
        bool moe_fused_done = false;
        if (spec.expert_ordinal < 0) {
            W fg = take(gg, rs, budget, blk(il) + "ffn_gate.weight");
            W fu = take(gg, rs, budget, blk(il) + "ffn_up.weight");
            W fd = take(gg, rs, budget, blk(il) + "ffn_down.weight");
            const int n_ff = (int) fg.dim(1);
            S f_sc = sc_pool.get(Scratch::kFfnSc, dense_ffn_scratch_bytes(n_embd, n_ff, nt));
            if (!fg.p || !fu.p || !fd.p || !f_sc.p) {
                err = "forward_prefill: block " + std::to_string(il) + "'s dense FFN weights";
                return false;
            }
            // UNCLAMPED: this architecture never reads swiglu_clamp_shexp, so only the routed experts are
            // clamped.
            dense_ffn(reduced.as<float>(), fg.p, fg.type, fu.p, fu.type, fd.p, fd.type, pfn.as<float>(), n_embd, n_ff,
                      nt, rms_eps, ffn_out.as<float>(), f_sc.p, stream, f_cur_in);
        } else {
            int t_ge = 0, t_ue = 0, t_de = 0;
            std::vector<int64_t> ge_shape;
            W gi = take(gg, rs, budget, blk(il) + "ffn_gate_inp.weight");
            W pb = take(gg, rs, budget, blk(il) + "exp_probs_b.bias");
            W rd = take(gg, rs, budget, blk(il) + "ffn_routed_down.weight");
            W ru = take(gg, rs, budget, blk(il) + "ffn_routed_up.weight");
            // NOT uploaded: the router picks 16 of 512, so the block's 2.35 GB of experts is fetched a
            // slice at a time below. Their types and shapes still come from the file's own directory.
            const TensorInfo* ti_ge = gg.info(blk(il) + "ffn_gate_exps.weight");
            const TensorInfo* ti_ue = gg.info(blk(il) + "ffn_up_exps.weight");
            const TensorInfo* ti_de = gg.info(blk(il) + "ffn_down_exps.weight");
            if (ti_ge == nullptr || ti_ue == nullptr || ti_de == nullptr) {
                err = "forward_prefill: block " + std::to_string(il) + "'s expert tensors";
                return false;
            }
            t_ge = (int) ti_ge->type;
            t_ue = (int) ti_ue->type;
            t_de = (int) ti_de->type;
            ge_shape.clear();
            for (uint64_t d : ti_ge->shape) ge_shape.push_back((int64_t) d);
            W gs = take(gg, rs, budget, blk(il) + "ffn_gate_shexp.weight");
            W us = take(gg, rs, budget, blk(il) + "ffn_up_shexp.weight");
            W ds = take(gg, rs, budget, blk(il) + "ffn_down_shexp.weight");
            if (!gi.p || !rd.p || !ru.p || !gs.p || !us.p || !ds.p) {
                err = "forward_prefill: block " + std::to_string(il) + "'s MoE weights";
                return false;
            }
            const int expert_dim = (int) rd.dim(1), expert_ff = (int) ge_shape[0];
            const int n_expert = (int) gi.dim(1);
            if (lm_prepare_only) {
                auto& lm = *g_layer_major;
                auto& mb = lm.moe_buf[lm.moe_active_buf];
                const std::size_t loff = lm.moe_local_off;
                if (cudaMemcpyAsync(mb.post.as<float>() + loff * (std::size_t)hc, post.p,
                                    (std::size_t)hc * (std::size_t)nt * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    err = "forward_prefill: super-moe post copy failed";
                    return false;
                }
                const std::size_t prep_sc_bytes =
                    ((std::size_t)n_expert * (std::size_t)nt + 2 * (std::size_t)expert_ff * (std::size_t)nt) * sizeof(float) +
                    own::act_size(n_embd > expert_ff ? n_embd : expert_ff, nt) +
                    own::act_size(expert_ff, nt) + 1024;
                S m_sc = sc_pool.get(Scratch::kFfnSc, prep_sc_bytes);
                if (!m_sc.p) {
                    err = "forward_prefill: super-moe prepare scratch failed";
                    return false;
                }
                LatentMoeWeights mw{};
                mw.gate_inp = gi.as<float>();
                mw.exp_probs_b = pb.p != nullptr ? pb.as<float>() : nullptr;
                mw.routed_down = rd.p;   mw.routed_down_type = rd.type;
                mw.gate_shexp = gs.p;    mw.gate_shexp_type = gs.type;
                mw.up_shexp = us.p;      mw.up_shexp_type = us.type;
                mw.down_shexp = ds.p;    mw.down_shexp_type = ds.type;
                if (opt.route_prior_lambda > 0.0f && !slices.complete && slices.pool_i >= 0) {
                    if (const int32_t* rp_slots = slices.prefill_tier_slots(il, stream)) {
                        mw.route_prior_lambda = opt.route_prior_lambda;
                        mw.route_prior_slots = rp_slots;
                    }
                }
                if (wk.expert_mask.active() && wk.d_expert_mask.p != nullptr) {
                    mw.expert_mask = static_cast<const uint8_t*>(wk.d_expert_mask.p) + (std::size_t)il * (std::size_t)n_expert;
                }
                if (wk.expert_stats_active) {
                    mw.expert_stats_dev = (nt > 1 ? wk.d_stats_prefill.as<ExpertStatSlot>() : wk.d_stats_decode.as<ExpertStatSlot>());
                    mw.expert_stats_layer = il;
                }
                latent_moe_prepare(reduced.as<float>(), mw, n_embd, expert_dim, expert_ff, n_expert, g.top_k, nt,
                                   g.routed_scale,
                                   mb.routed_in.as<float>() + loff * (std::size_t)expert_dim,
                                   mb.ids.as<int32_t>() + loff * (std::size_t)g.top_k,
                                   mb.rw.as<float>() + loff * (std::size_t)g.top_k,
                                   mb.shexp.as<float>() + loff * (std::size_t)n_embd,
                                   m_sc.p, stream, f_cur_in);
                continue;
            }
            static const bool resident_mmq = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_RESIDENT_MMQ");
                return v == nullptr || std::atoi(v) != 0;
            }();
            // Only the slot-indexed route tables grow, roughly 12 bytes per pool slot. Without this
            // reserve the resident pass always declines a pool larger than one layer and restages hits.
            const int mmq_slots = resident_mmq && nt > 1 && !slices.complete && slices.pool_i >= 0
                                  ? std::max(n_expert, slices.pools[slices.pool_i].n) : n_expert;
            const int mmq_rows = !slices.complete && (!g_layer_major || g_layer_major->stream_experts)
                                 ? moe_group_rows(g.top_k, nt) : 0;
            // Exact expert deduplication for verify windows (opt-in: resident_stripe_groups is faster on Blackwell).
            static const bool moe_window_env = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_MOE_WINDOW");
                const char* loop = std::getenv("STRATA_HY4_FLASH_DFLY_MOE_LOOP");
                return v && std::atoi(v) != 0 && !(loop && std::atoi(loop) != 0);
            }();
            // Batch all token/expert pairs without changing the per-token arithmetic.
            static const bool moe_wide_env = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_MOE_WIDE");
                const char* loop = std::getenv("STRATA_HY4_FLASH_DFLY_MOE_LOOP");
                return v && std::atoi(v) != 0 && !(loop && std::atoi(loop) != 0);
            }();
            const bool moe_window = opt.exact_columns && nt > 1 && moe_window_env;
            const bool moe_wide = opt.exact_columns && nt > 1 && moe_wide_env && !moe_window;
            S m_sc = sc_pool.get(Scratch::kFfnSc,
                                 latent_moe_scratch_bytes(n_embd, expert_dim, expert_ff, n_expert,
                                                          g.top_k, nt, t_ge, t_ue, t_de, mmq_slots, mmq_rows,
                                                          moe_window || moe_wide));
            if (!m_sc.p) {
                err = "forward_prefill: block " + std::to_string(il) + "'s MoE scratch";
                return false;
            }
            LatentMoeWeights mw{};
            // The resident stripes for every verify window, MTP's and Dfly's: the same per-entry arithmetic
            // as the token loop, one launch a stage. An explicit DFLY_MOE_WINDOW/WIDE request keeps the loop
            // it asks for; STRATA_HY4_FLASH_RESIDENT_STRIPES=0 turns the stripes off for both.
            mw.verify_exact = ((opt.decode_equivalent || (opt.exact_columns && !moe_window && !moe_wide)) &&
                               nt <= (opt.wide_verify ? own::kWideMaxTokens : 8)) ||
                              (nt == 1 && opt.dfly != nullptr);
            mw.context_n_tok = opt.exact_columns ? 1 : 0;
            mw.exact_window = moe_window;
            mw.exact_wide = moe_wide;
            mw.stage_scratch_slots = mmq_slots;
            mw.stage_scratch_rows = mmq_rows;
            mw.gate_inp = gi.as<float>();
            mw.exp_probs_b = pb.p != nullptr ? pb.as<float>() : nullptr;
            mw.routed_down = rd.p;  mw.routed_down_type = rd.type;
            mw.gate_exps = nullptr; mw.gate_exps_type = t_ge;
            mw.up_exps = nullptr;   mw.up_exps_type = t_ue;
            mw.down_exps = nullptr; mw.down_exps_type = t_de;
            const bool peer_layer = wk.peer && wk.peer->has_block(il);
            if (!peer_layer && !window_decode && !async_decode && !slices.open_block(gg, blk(il), il, expert_dim, expert_ff, stream)) {
                err = "forward_prefill: cannot open block " + std::to_string(il) + "'s expert slices";
                return false;
            }
            if (!peer_layer && slices.n_slots <= 0) {
                err = "forward_prefill: block " + std::to_string(il) + " has nowhere to put its experts";
                return false;
            }
            // A full tier maps expert IDs to slots on device.
            ExpertGroup rg{};
            // The resident staging plan must outlive latent_moe.
            ExpertGroup rg_part{};
            bool lm_resident_ok = false;
            if (peer_layer) {
                mw.peer_gpu = wk.peer->handle(il);
                if (g_layer_major && nt > 1 && il + 1 < n_blocks && !(wk.peer && wk.peer->has_block(il + 1))) {
                    lm_start_prefetch(*g_layer_major, gg, wk, n_blocks, n_expert, il + 1, 0);
                }
            } else if(window_decode) {
                mw.window=&slices.window_exec.layers[il]->device;
            } else if (async_decode) {
                mw.async_group=&async_groups[(std::size_t)il];
                static const bool direct_cpu_parts=[] {
                    const char* e=std::getenv("STRATA_HY4_FLASH_CPU_DIRECT_PARTS");
                    return e == nullptr || std::atoi(e)!=0;
                }();
                if (direct_cpu_parts && mw.async_group->cpu_parts != nullptr &&
                    (!slices.async_layers[(std::size_t)il] ||
                     slices.async_layers[(std::size_t)il]->cpu_dim != expert_dim ||
                     nt != 1 || g.top_k != 16)) {
                    err="forward_prefill: direct CPU parts allocation shape mismatch";
                    return false;
                }
            } else if (slices.complete && slices.resident_group(il, &rg)) {
                mw.resident = &rg;
                mw.resident_slot_of = static_cast<const int32_t*>(slices.slot_dev.p) +
                                      (std::size_t) il * (std::size_t) n_expert;
                mw.resident_base = slices.block_base[(std::size_t) il];
            } else {
                if (g_layer_major && !g_layer_major->stream_experts && !slices.complete) {
                    auto& lm = *g_layer_major;
                    const bool loaded_ok = lm_load_layer_weights(
                        lm, gg, wk, il, n_blocks, n_expert, expert_dim, expert_ff, stream, err,
                        /*kick_next_prefetch=*/true, /*allow_per_layer_stream=*/true);
                    if (!loaded_ok && !err.empty()) return false;
                    if (loaded_ok) {
                        mw.resident = &lm.group; mw.resident_base = 0; mw.resident_slot_of = lm.identity.as<int32_t>();
                        lm_resident_ok = true;
                    }
                }
                if (!lm_resident_ok) {
                mw.fetch_experts = fetch_experts_cb;
                mw.fetch_user = &slices;
                // Batch prompt experts in a staging ring. When whole-layer staging could not fit
                // (e.g. tight 11-12 GB cards), auto-open a compact pipelined ring so prefill stays
                // on batched prompt GEMM instead of falling back to slow token-by-token fetches.
                static const int ring_env = [] {
                    const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ");
                    return v != nullptr ? std::atoi(v) : -1;
                }();
                if (ring_env != 0 && nt > kMoeBatchMin) {
                    std::string rerr;
                    bool ring_ok = false;
                    if (ring_env > 0) {
                        ring_ok = slices.prefill_ring_open(ring_env, n_expert, rerr);
                    } else if (slices.pring.dev != nullptr) {
                        ring_ok = true;
                    } else {
                        std::size_t free_b = 0, total_b = 0;
                        strata::hy4_flash::own::mem_info(&free_b, &total_b);
                        const std::size_t slot_b = slices.pool_i >= 0 ? slices.pools[slices.pool_i].slot_bytes : (std::size_t(2) << 20);
                        // auto_pring is freed by ~AutoPringScope() before forward_prefill returns (before dfly.bind()),
                        // so do NOT hold back opt.draft_vram_reserve here (unlocks batched fused_moe_v2 on 16-24 GB GPUs!).
                        std::size_t keep_b = (std::size_t(256) << 20);
                        if (!wk.idx && g.idx_kpool > 0 && opt.cache != nullptr) {
                            const char* idx_env_pr = std::getenv("STRATA_HY4_FLASH_INDEXER");
                            if (idx_env_pr == nullptr || std::atoi(idx_env_pr) != 0) {
                                int n_sp = 0;
                                for (int bi = 0; bi < n_blocks; ++bi)
                                    if (g.layers[(std::size_t) bi].attention != Attention::Sliding) ++n_sp;
                                keep_b += indexer_cache_bytes(n_sp, g.idx_key_dim, g.idx_kpool, opt.cache->max_tokens);
                            }
                        }
                        if (!wk.warm && !gg.dense_arena_ready()) {
                            const std::size_t est = gg.estimate_dense_bytes(
                                n_blocks, wk.peer && wk.peer->has_lm_head_tp(), wk.peer && wk.peer->has_attn_tp());
                            const std::size_t loaded = res ? res->bytes : 0;
                            if (est > loaded) keep_b += est - loaded;
                        }
                        // If an undersized whole-layer slot (e.g. min_layer_b for Q1_0 layers) couldn't fit
                        // this larger layer and is starving auto_pring, release it so all larger layers can
                        // open a full 128-256 slot pipelined ring for fused_moe_v2 instead of streaming.
                        if (g_layer_major && !wk.borrowed_layer && g_layer_major->owned_n_slots > 0 &&
                            free_b <= keep_b + (std::size_t) 128 * slot_b + (std::size_t(64) << 20)) {
                            auto& lm_rel = *g_layer_major;
                            lm_rel.join_prefetch();
                            if (lm_rel.copy_stream) (void) cudaStreamSynchronize(lm_rel.copy_stream);
                            if (lm_rel.compute_stream) (void) cudaStreamSynchronize(lm_rel.compute_stream);
                            (void) cudaStreamSynchronize(stream);
                            lm_rel.weights.reset();
                            lm_rel.weight_capacity = 0;
                            lm_rel.owned_slots[0].reset();
                            lm_rel.owned_slots[1].reset();
                            lm_rel.owned_slot_bytes = 0;
                            lm_rel.owned_n_slots = 0;
                            lm_rel.loaded = -1;
                            lm_rel.prefetched_layer = -1;
                            lm_rel.slot_done_rec[0] = lm_rel.slot_done_rec[1] = false;
                            strata::hy4_flash::own::mem_info(&free_b, &total_b);
                        }
                        for (int cand : {256, 128, 64, 32}) {
                            const std::size_t need_b = (std::size_t) cand * slot_b + (std::size_t(64) << 20);
                            if (free_b > keep_b + need_b &&
                                slices.prefill_ring_open(cand, n_expert, rerr, cand >= 64 ? 1 : 0)) {
                                slices.auto_pring = true;
                                ring_ok = true;
                                break;
                            }
                        }
                    }
                    if (ring_ok) {
                        mw.stage_experts = stage_experts_cb;
                        if (slices.pring_pipelined) {
                            mw.stage_plan = stage_plan_cb;
                            mw.stage_release = stage_release_cb;
                        }
                        mw.stage_user = &slices;
                        mw.stage_batch_max = slices.pring.slots;
                        mw.stage_n_slot = slices.pring.slots;
                        mw.stage_block = il;
                        // Read resident weights directly using the tier's slot map.
                        const bool rg_ok = slices.pool_i >= 0 && slices.resident_group_raw(il, &rg_part);
                        const int32_t* ts = rg_ok ? slices.prefill_tier_slots(il, stream) : nullptr;
                        {
                            static int dsaid = 0;
                            if (dsaid++ == 0)
                                std::fprintf(stderr, "HY4_FLASH_PREFILL_RESIDENT_WIRE pool_i=%d rg=%d ts=%d\n",
                                             slices.pool_i, rg_ok ? 1 : 0, ts != nullptr ? 1 : 0);
                        }
                        if (rg_ok) {
                            if (ts != nullptr) {
                                mw.stage_slot_of = ts;
                                mw.stage_resident = &rg_part;
                                const int base = slices.pring.tier_slot_base;
                                rg_part.gate = static_cast<const char*>(rg_part.gate) + (std::size_t) base * rg_part.gate_stride;
                                rg_part.up = static_cast<const char*>(rg_part.up) + (std::size_t) base * rg_part.up_stride;
                                rg_part.down = static_cast<const char*>(rg_part.down) + (std::size_t) base * rg_part.down_stride;
                                mw.stage_resident_slots = slices.pring.tier_slot_count;
                            }
                        }
                    } else {
                        static int said = 0;
                        if (said++ == 0)
                            std::fprintf(stderr, "hy4_flash: the prompt expert ring is off: %s\n",
                                         rerr.c_str());
                    }
                }
                }
            }
            mw.routed_up = ru.p;    mw.routed_up_type = ru.type;
            if (nt == 1 && !peer_layer && wk.peer && wk.peer->has_shexp(il)) {
                mw.peer_shexp = wk.peer->shexp_handle(il);
            }
            mw.gate_shexp = gs.p;   mw.gate_shexp_type = gs.type;
            mw.up_shexp = us.p;     mw.up_shexp_type = us.type;
            mw.down_shexp = ds.p;   mw.down_shexp_type = ds.type;
            mw.post_norm = pfn.as<float>();
            if (sm120_overlap_pass && !peer_layer && spec.expert_ordinal >= 0) {
                mw.sm120_overlap = &wk.sm120_overlap;
                mw.sm120_overlap_layer = spec.expert_ordinal;
            }
            // #520: Strictly opt-in residency-aware routing prior (`--route-prior <lambda>`, default 0.0 = OFF).
            if (opt.route_prior_lambda > 0.0f && !peer_layer && !slices.complete) {
                const int32_t* rp_slots = nullptr;
                if (window_decode && mw.window != nullptr) rp_slots = mw.window->device_slot_of;
                else if (async_decode && mw.async_group != nullptr) rp_slots = mw.async_group->device_slot_of;
                else if (mw.stage_slot_of != nullptr) rp_slots = mw.stage_slot_of;
                else if (slices.pool_i >= 0) rp_slots = slices.prefill_tier_slots(il, stream);
                if (rp_slots != nullptr) {
                    mw.route_prior_lambda = opt.route_prior_lambda;
                    mw.route_prior_slots = rp_slots;
                }
            }
            if (wk.expert_mask.active() && wk.d_expert_mask.p != nullptr) {
                mw.expert_mask = static_cast<const uint8_t*>(wk.d_expert_mask.p) + (std::size_t)il * (std::size_t)n_expert;
            }
            if (wk.expert_stats_active) {
                mw.expert_stats_dev = (nt > 1 ? wk.d_stats_prefill.as<ExpertStatSlot>() : wk.d_stats_decode.as<ExpertStatSlot>());
                mw.expert_stats_layer = il;
            }
            const bool want_trace_any = (opt.on_routing != nullptr) || (opt.on_routing_top32 != nullptr) ||
                (g_layer_major && slices.ssd_active && slices.ssd_store && g_layer_major->s4_ra_block == il && opt.want_logits) ||
                (nt == 1 && !can_capture && !token_capturing && !window_decode && (slices.hot_cache || slices.ssd_active) && !slices.complete);
            mw.want_top32 = (opt.on_routing_top32 != nullptr) ||
                (nt == 1 && !can_capture && !token_capturing && !window_decode && (slices.hot_cache || slices.ssd_active) && !slices.complete);
            const bool fuse_moe_hc = (nt >= 1 && nt <= 16 && !g_layer_major && hc == 4 && n_embd > 2048 && n_embd <= 4096 && !want_trace_any);
            if (fuse_moe_hc) {
                mw.hc_residual = state.as<float>();
                mw.hc_post = post.as<float>();
                mw.hc_out = next.as<float>();
                mw.hc_streams = hc;
                moe_fused_done = true;
            }
            LatentMoeTrace tr{};
            latent_moe(reduced.as<float>(), mw, n_embd, expert_dim, expert_ff, n_expert, g.top_k, nt,
                       g.routed_scale, g.swiglu_clamp, rms_eps, ffn_out.as<float>(), m_sc.p, stream,
                       want_trace_any ? &tr : nullptr,
                       // AND THE MatIn, NOT THE RAW Q8 (ours): the projections dispatch on it.
                       f_cur_in);
                // ARCH-12: seed ExpertHeat proportionally on non-Super-MoE batched prefill chunks too
                // (bounded <= 1.25f total per expert inside seed_from_prefill to prevent eviction thrash).
                if (nt > kMoeBatchMin && !peer_layer && !slices.pools_full && slices.hot_cache) {
                    std::vector<int32_t> batch_cnt;
                    prefill_moe_last_counts(n_expert, batch_cnt);
                    if ((int) batch_cnt.size() >= n_expert)
                        slices.heat.seed_from_prefill(il, n_expert, batch_cnt.data(), (int64_t) nt, g.top_k, 0.15f, 1.25f);
                }
                if (g_layer_major && !peer_layer && g_layer_major->loaded == il &&
                    g_layer_major->slot_done_ev[g_layer_major->active_slot]) {
                    cudaEventRecord(g_layer_major->slot_done_ev[g_layer_major->active_slot], stream);
                    g_layer_major->slot_done_rec[g_layer_major->active_slot] = true;
                }
            if (want_trace_any) {
                if (opt.on_routing != nullptr) {
                    cudaStreamSynchronize(stream);
                    opt.on_routing(il, tr.ids, opt.user);
                }
                if (opt.on_routing_top32 != nullptr && tr.ids32 != nullptr && tr.scores32 != nullptr) {
                    cudaStreamSynchronize(stream);
                    opt.on_routing_top32(il, tr.ids32, tr.scores32, opt.user);
                }
                // Plan 3 Y2: feed ranks 17..32 near-misses into ExpertHeat / SsdExpertStore!
                if (mw.want_top32 && tr.ids32 != nullptr && nt == 1 && (slices.hot_cache || slices.ssd_active)) {
                    int32_t h32[32] = {};
                    if (cudaMemcpyAsync(h32, tr.ids32, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaStreamSynchronize(stream) == cudaSuccess) {
                        if (slices.hot_cache) {
                            for (int r = g.top_k; r < 32; ++r) {
                                if (h32[r] >= 0 && h32[r] < n_expert)
                                    slices.heat.observe_near_miss((std::size_t)il * (std::size_t)n_expert + (std::size_t)h32[r]);
                            }
                        }
                        if (slices.ssd_active && slices.ssd_store && slices.ssd_store->active()) {
                            slices.ssd_store->observe_near_miss(il, h32 + g.top_k, 32 - g.top_k);
                        }
                    }
                }
                // Plan 3 S5: after the final superchunk's layer il completes, populate SsdExpertStore RAM set
                // directly from the already-read S4 layer buffer using this prompt's hottest experts (0 extra SSD reads!).
                if (g_layer_major && slices.ssd_active && slices.ssd_store && slices.ssd_store->active() &&
                    g_layer_major->s4_ra_block == il && opt.want_logits && tr.ids != nullptr) {
                    std::vector<int32_t> h_ids((std::size_t) g.top_k * (std::size_t) nt);
                    if (cudaMemcpyAsync(h_ids.data(), tr.ids, h_ids.size() * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaStreamSynchronize(stream) == cudaSuccess) {
                        std::vector<std::pair<uint32_t, int32_t>> freq((std::size_t) n_expert);
                        for (int e = 0; e < n_expert; ++e) freq[(std::size_t)e] = {0u, e};
                        for (int32_t eid : h_ids)
                            if (eid >= 0 && eid < n_expert) ++freq[(std::size_t)eid].first;
                        std::sort(freq.begin(), freq.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        std::vector<int32_t> hot;
                        hot.reserve(64);
                        for (int i = 0; i < n_expert && (int)hot.size() < 64 && freq[(std::size_t)i].first > 0; ++i)
                            hot.push_back(freq[(std::size_t)i].second);
                        if (!hot.empty())
                            (void) slices.ssd_store->admit_from_layer_buffer(il, g_layer_major->s4_ra_planes, hot);
                    }
                    g_layer_major->s4_ra_block = -1;
                }
            }
        }
        if (pt != nullptr) {
            cudaStreamSynchronize(stream);
            tick(spec.expert_ordinal < 0 ? pt->dense_ffn : pt->moe, t_ff);
        }
        probe("the MoE half (latent_moe)");
        if (!moe_fused_done)
            hc_post(ffn_out.as<float>(), state.as<float>(), post.as<float>(), n_embd, hc, nt, next.as<float>(),
                    stream);
        probe("the MoE hc_post - the whole block");
        }  // !replay
        if (capturing && !partial_attn_graph) {
            cudaGraph_t g{};
            if (cudaStreamEndCapture(stream, &g) != cudaSuccess ||
                cudaGraphInstantiate(&graph, g, nullptr, nullptr, 0) != cudaSuccess) {
                err = "forward_prefill: graph capture failed at block " + std::to_string(il);
                return false;
            }
            if(async_decode){std::size_t nodes=0;cudaGraphGetNodes(g,nullptr,&nodes);std::fprintf(stderr,"ASYNC_GRAPH layer=%d nodes=%zu\n",il,nodes); }
            // Report each verification width when its implementation actually runs.
            if (spec_capture && il == 0) {
                std::size_t nodes = 0;
                cudaGraphGetNodes(g, nullptr, &nodes);
                std::fprintf(stderr, "HY4_FLASH_VERIFY_GRAPH captured nt=%d blocks=%d nodes_block0=%zu ffn=%d\n",
                             nt, n_blocks, nodes, partial_attn_graph ? 0 : 1);
            }
            cudaGraphDestroy(g);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
            // Pre-upload async mailbox graphs while host service workers are idle so the first
            // cudaGraphLaunch does not run cuGraphUpload under the CUDA context SRWLock while
            // async_loop calls cuMemcpyHtoDAsync_v2 (Windows WDDM AB-BA deadlock).
            if (async_decode) {
                (void) cudaGraphUpload(graph, stream);
                (void) cudaStreamSynchronize(stream);
            }
#endif
            wk.attn_graph[(std::size_t) il] = graph;
        }
        // Capture RECORDS rather than runs, so the launch is what executes this block - on the pass that
        // captured it as much as on every pass after.
        if (can_capture && !partial_attn_graph && cudaGraphLaunch(graph, stream) != cudaSuccess) {
            err = "forward_prefill: graph launch failed at block " + std::to_string(il);
            return false;
        }
        std::swap(state, next);

        if(window_expected && !token_capturing) {
            (void)cudaStreamQuery(stream);
            if(!slices.wait_window_layer(il,window_expected)) {err="window layer supply failed";return false;}
        }
        if(async_this_layer) {
            async_last_layer=il;async_last_expected=async_expected;
            // Eager launch backpressure and first-capture CUDA allocation remain bounded. Warm graph
            // replay submits all blocks without per-layer CPU completion waits.
            if(!token_capturing && (!can_capture || capturing)) {
                (void)cudaStreamQuery(stream);
                if(!slices.wait_async_layer(il,async_expected)){
                    err="async layer completion failed at "+std::to_string(il);return false;
                }
            }
        }
        // Wait for device work before invoking a host observer.
        const bool host_reads_state = opt.on_block != nullptr || opt.teacher_state != nullptr;
        if (host_reads_state && cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "forward_prefill: block " + std::to_string(il) + " did not complete";
            return false;
        }
        if (opt.on_block != nullptr && !opt.on_block(il, state.as<float>(), opt.user)) {
            err = "forward_prefill: the caller stopped the pass at block " + std::to_string(il);
            return false;
        }
        if (opt.teacher_state != nullptr)
            if (const float* t = opt.teacher_state(il, opt.user)) {
                cudaMemcpyAsync(state.p, t, (std::size_t) n_embd * hc * nt * 4, cudaMemcpyHostToDevice, stream);
                cudaStreamSynchronize(stream);
            }
    }

    // Advance the shared pool counters after every sparse layer has consumed the chunk.
    if (wk.idx != nullptr && opt.cache != nullptr && g.idx_kpool > 0)
        indexer_advance(*wk.idx, nt, stream);

    // Drain the last asynchronous layer before the head consumes its output.
    // Flush WDDM user-mode batch queues after warm per-layer graph replay so the GPU begins
    // executing before the host spins on the final async mailbox.
    if (!token_capturing && async_last_layer >= 0) {
        (void)cudaStreamQuery(stream);
        if (!slices.wait_async_layer(async_last_layer, async_last_expected)) {
            if (!slices.async_error()) slices.async_fail(9, "async last-layer wait failed");
            cudaStreamSynchronize(stream);
            err = "forward_prefill: the async expert service did not complete its last layer";
            return false;
        }
    }
    if (!token_capturing && !slices.drain_async()) {
        err = "forward_prefill: the async expert service could not be drained";
        return false;
    }
    // ---- the output head, unless this is a prompt chunk nothing reads (opt.want_logits)
    t_hd = std::chrono::steady_clock::now();
    if (opt.want_logits || opt.hidden_out) {
    // All MoE layers are finished for this pass; release the whole-layer staging buffers (and
    // superchunk residual on the final chunk) before uploading output.weight so tight 11-12 GB GPUs
    // have maximum headroom for the output head.
    if (g_layer_major) {
        g_layer_major->release_weights();
        if (opt.want_logits) {
            g_layer_major->state_storage.reset();
            if (g_layer_major->state_device) g_layer_major->state = nullptr;
        }
    }
    if (slices.pring.dev != nullptr && !slices.complete) {
        std::size_t fb = 0, tb = 0;
        if (strata::hy4_flash::own::mem_info(&fb, &tb) == cudaSuccess && fb < (std::size_t(1024) << 20))
            slices.prefill_ring_close();
    }
    if (logit_rows) {
        const auto bytes = (std::size_t)vocab * logit_rows * sizeof(float);
        if (opt.device_logits_out && wk.borrow_phase == 1) {
            wk.prefill_device_logits = Buf(bytes);
            if (!wk.prefill_device_logits.p) { err="prefill loan: device logits allocation failed"; return false; }
            d_logits = {wk.prefill_device_logits.p};
        } else {
            d_logits = sc_pool.get(Scratch::kLogits, bytes);
        }
    }
    {
        W hfn = take(gg, head_slot, budget, "output_hc_fn.weight");
        W hcs = take(gg, head_slot, budget, "output_hc_scale.weight");
        W hcb = take(gg, head_slot, budget, "output_hc_base.weight");
        W on = take(gg, head_slot, budget, "output_norm.weight");
        const bool use_peer_lm = (wk.peer != nullptr && wk.peer->has_lm_head_tp());
        W ow = use_peer_lm ? W{} : take(gg, head_slot, budget, "output.weight");
        S sc = sc_pool.get(Scratch::kHeadSc, output_head_scratch_bytes(n_embd, hc, vocab, head_rows));
        if (!hfn.p || (!use_peer_lm && !ow.p) || !sc.p) {
            // Include the failing allocation in the error report.
            std::size_t mfree = 0, mtot = 0;
            strata::hy4_flash::own::mem_info(&mfree, &mtot);
            cudaGetLastError();
            const double mb = 1.0 / (1024.0 * 1024.0);
            err = "forward_prefill: the output head did not fit beside a " + std::to_string(nt) +
                  "-token chunk's buffers (" + std::string(hfn.p == nullptr ? "output_hc_fn " : "") +
                  std::string(ow.p == nullptr ? "output.weight " : "") +
                  std::string(sc.p == nullptr ? "head scratch " : "") + "failed; " +
                  std::to_string((long) (mfree * mb)) + " MiB free of " +
                  std::to_string((long) (mtot * mb)) + ", head scratch wants " +
                  std::to_string((long) (output_head_scratch_bytes(n_embd, hc, vocab, head_rows) * mb)) +
                  " MiB for " + std::to_string(head_rows) + " rows) - lower STRATA_HY4_FLASH_PREFILL_CHUNK or "
                  "--expert-vram";
            return false;
        }
        // The LAST row only, when that is all the caller reads: `state` is [n_embd, hc, n_tok] with token
        // t at `t * n_embd * hc`, so the final token's slice is a pointer offset and nothing else changes.
        output_head(state.as<float>() + (std::size_t) (nt - head_rows) * n_embd * hc, hfn.p, hfn.type,
                    hcs.as<float>(), hcb.as<float>(), on.as<float>(), ow.p, ow.type, n_embd, hc, vocab,
                    head_rows, rms_eps, hc_eps, logit_rows ? d_logits.as<float>() : nullptr, sc.p,
                    stream, mc, (window_graph_path && opt.dfly == nullptr) ? static_cast<float*>(wk.window_hidden.p) : opt.hidden_out, logit_rows,
                    opt.dfly != nullptr ? (float*) opt.dfly->hidden : nullptr,
                    opt.dfly == nullptr ? 0
                        : (opt.dfly->mode == DflyCapture::Mode::prefill_tail ? 1 : nt),
                    use_peer_lm ? wk.peer.get() : nullptr,
                    (nt == 1 && !g_layer_major),
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                    use_vhead_pass ? wk.vhead : nullptr,
                    use_vhead_pass ? wk.d_vhead_tokens : nullptr,
                    use_vhead_pass ? wk.d_vhead_scores : nullptr
#else
                    nullptr, nullptr, nullptr
#endif
        );
        if (!token_capturing) cudaStreamSynchronize(stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // Phase B (46-5): Pre-warm 4-bit exact-greedy bitplane LM head ONCE at the end of prefill (outside decode
        // timing!) so decode/DFly round 1 pays 0 ms repack latency and avoids spurious cold-guard 1-row steps.
        if (!token_capturing && !use_peer_lm && !wk.vhead_tried &&
            ow.p != nullptr && (n_embd & 255) == 0 && opt.want_logits &&
            std::getenv("HY4_FLASH_LOGITS_DIR") == nullptr) {
            wk.vhead_tried = true;
            static const bool vhead_opt_pw = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_VHEAD_BITPLANE");
                if (v != nullptr) return std::atoi(v) != 0;
                return own::vhead_bitplane_auto_eligible();
            }();
            if (vhead_opt_pw && own::vhead_bitplane_hw_supported() &&
                (ow.type == own::kVheadTypeBF16 || ow.type == own::kVheadTypeQ8_0 ||
                 ow.type == own::kVheadTypeQ6_K || ow.type == own::kVheadTypeQ4_K)) {
                const std::size_t n_tiles = (std::size_t)((vocab + 15) >> 4);
                const std::size_t nb32 = (std::size_t)(n_embd >> 5);
                const std::size_t est_b = n_tiles * nb32 * (32u * 8u + 16u * 2u) + (32ull << 20);
                std::size_t fb_vh = 0, tb_vh = 0;
                if (strata::hy4_flash::own::mem_info(&fb_vh, &tb_vh) == cudaSuccess &&
                    fb_vh >= est_b + (512ull << 20)) {
                    const bool force_low = (std::getenv("STRATA_HY4_FLASH_VHEAD_BITPLANE") != nullptr);
                    own::VheadBitplaneHandle* vh = own::vhead_bitplane_create(
                        ow.type, ow.p, n_embd, vocab, own::kVheadMaxTokens, force_low);
                    if (vh != nullptr) {
                        int32_t* dtok = nullptr;
                        float* dsc = nullptr;
                        if (cudaMalloc(&dtok, own::kVheadMaxTokens * sizeof(int32_t)) == cudaSuccess &&
                            cudaMalloc(&dsc, own::kVheadMaxTokens * sizeof(float)) == cudaSuccess) {
                            wk.vhead = vh;
                            wk.d_vhead_tokens = dtok;
                            wk.d_vhead_scores = dsc;
                            std::fprintf(stderr, "HY4_FLASH_VHEAD_BITPLANE active=1 type=%d vram_mib=%.1f vocab=%d (prewarm)\n",
                                         ow.type, (double) own::vhead_bitplane_bytes(vh) / (1024.0 * 1024.0), vocab);
                        } else {
                            cudaGetLastError();
                            if (dtok) cudaFree(dtok);
                            if (dsc) cudaFree(dsc);
                            own::vhead_bitplane_destroy(vh);
                        }
                    }
                }
            }
        }
#endif
    }
    }
    } // !token_replay: recording includes the original head and original shared-stream joins

    // Keep the host counter mirror consistent with the device update.
    if (wk.idx != nullptr && opt.cache != nullptr && g.idx_kpool > 0) {
        const int have = wk.idx->carry + nt;
        wk.idx->n_pool += have / g.idx_kpool;
        wk.idx->carry = have % g.idx_kpool;
        wk.idx->valid_pos = base_pos + nt;
    }
    if (token_capturing) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
        const auto capture_end = std::chrono::steady_clock::now();
        token_capture_guard.active = false;
        if (ended != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            err = "forward_prefill: token graph end capture failed";
            return false;
        }
        std::size_t nodes = 0;
        cudaGraphGetNodes(graph, nullptr, &nodes);
        cudaGraphExec_t* destination = verify_capturing ? &verify_entry->exec : &pass_graph;
        const auto instantiate_start = std::chrono::steady_clock::now();
        const cudaError_t instantiated = cudaGraphInstantiate(destination, graph, nullptr, nullptr, 0);
        const auto instantiate_end = std::chrono::steady_clock::now();
        const char* loop_mode=std::getenv("STRATA_HY4_FLASH_DEVICE_LOOP");
        if(window_graph_path&&opt.dfly==nullptr&&loop_mode&&std::atoi(loop_mode))wg.source=graph;
        else cudaGraphDestroy(graph);
        if (instantiated != cudaSuccess) {
            if (verify_capturing) wk.invalidate_verify_graphs();
            else if(window_graph_path)wk.invalidate_window_graphs();else wk.invalidate_token_graph();
            err = "forward_prefill: token graph instantiate failed";
            return false;
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
        // Pre-upload whole-pass mailbox graphs before launching so the first cudaGraphLaunch
        // does not invoke cuGraphUpload under the CUDA context SRWLock while window_loop /
        // async_loop issues cuMemcpyHtoDAsync_v2 (Windows WDDM AB-BA deadlock).
        if (window_graph_path || (token_path && async_decode)) {
            (void) cudaGraphUpload(*destination, stream);
            (void) cudaStreamSynchronize(stream);
        }
#endif
        if (verify_capturing || (token_path && !window_graph_path))
        std::fprintf(stderr, "%s captured T=%d carry=%d nodes=%zu scratch_generation=%llu capture_ms=%.3f instantiate_ms=%.3f\n",
                     window_graph_path?"HY4_FLASH_WINDOW_GRAPH":"HY4_FLASH_TOKEN_GRAPH",nt,base_pos%4,nodes,(unsigned long long)sc_pool.generation,
                     std::chrono::duration<double, std::milli>(capture_end-capture_start).count(),
                     std::chrono::duration<double, std::milli>(instantiate_end-instantiate_start).count());
    }
    if (token_capturing || token_replay) {
        if (sm120_overlap_pass && !verify_entry && !window_graph_path) {
            if (!wk.sm120_overlap.launch_step(pass_graph, stream) || !wk.sm120_overlap.healthy()) {
                err = "forward_prefill: sm120 OverlappedMoe graph launch failed";
                return false;
            }
        } else if (cudaGraphLaunch(verify_entry ? verify_entry->exec : pass_graph, stream) != cudaSuccess) {
            err = "forward_prefill: token graph launch failed";
            return false;
        }
        if (verify_replay && !verify_entry->replay_reported) {
            std::fprintf(stderr, "HY4_FLASH_DFLY_GRAPH replay w=%d engaged=%d position=%d\n", nt,
                         (int)idx_engaged, base_pos);
            verify_entry->replay_reported = true;
        }
        if(window_graph_path) {
            (void)cudaStreamQuery(stream);
            if(window_last<0 || !slices.wait_window_layer(window_last,window_epoch,window_epoch_b) || !slices.drain_window()) {
                slices.window_fail("graph completion");cudaStreamSynchronize(stream);
                err="window graph expert service failed";return false;
            }
        } else if (token_path && async_decode) {
            (void)cudaStreamQuery(stream);
            if (async_last_layer < 0 || !slices.wait_async_layer(async_last_layer, async_last_expected) ||
                !slices.drain_async() || slices.async_error()) {
            // Release every layer's wait even if completion itself timed out, then finish all
            // already submitted readers before caller teardown or a possible retry. Destroying a
            // CUDA stream alone is asynchronous and is not a lifetime barrier.
            if (!slices.async_error()) slices.async_fail(8, "token graph completion failed");
            cudaStreamSynchronize(stream);
            err = "forward_prefill: token graph expert service failed; output not committed";
            logits_out.clear();
            return false;
            }
        }
    }
    if(window_graph_path && opt.dfly == nullptr && opt.hidden_out &&
       cudaMemcpyAsync(opt.hidden_out,wk.window_hidden.p,(std::size_t)n_embd*head_rows*4,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess) {
        err="window hidden result copy failed";return false;
    }
    const bool lm_async_chunk = (!owns_stream && g_layer_major &&
                                 (g_layer_major->state_device || g_layer_major->host_state != nullptr || g_layer_major->host_state_bf16 != nullptr) &&
                                 !opt.want_logits && !opt.hidden_out && !opt.dfly && !window_decode &&
                                 opt.on_block == nullptr && opt.teacher_state == nullptr && opt.on_routing == nullptr);
    if (lm_async_chunk) {
        if (cudaGetLastError() != cudaSuccess) {
            err = "forward_prefill: async layer-major chunk launch error";
            return false;
        }
    } else if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        err = "forward_prefill: the pass did not complete on the device";
        return false;
    }
    if (engram_mailbox_active) {
        std::string ee; bool eng_ok = (wk.engram_mb_host->error == 0u);
        for (int s = 0; s < engram_n_slots; ++s) { std::string se; if (!wk.engram->wait_layer(s, se)) { eng_ok = false; if (ee.empty()) ee = se; } }
        engram_mb_guard.ok = true;
        if (!eng_ok) { err = "forward_prefill: async Engram mailbox failed" + (ee.empty() ? std::string() : (": " + ee)); logits_out.clear(); return false; }
    }
    if (!g_layer_major && slices.auto_pring) {
        // P10: Keep prefill ring open between turns when ample VRAM (>= 1.5 GiB) remains free!
        std::size_t fb_pr = 0, tb_pr = 0;
        const bool keep_open = (strata::hy4_flash::own::mem_info(&fb_pr, &tb_pr) == cudaSuccess &&
                                fb_pr >= (std::size_t(1536) << 20));
        if (!keep_open) {
            slices.prefill_ring_close();
            slices.auto_pring = false;
        }
    }
    if(window_decode && !slices.drain_window()){err="window supply failed; output not committed";logits_out.clear();return false;}
    window_guard.complete=true;
    if (window_decode && slices.window_exec.defer_heat) slices.window_exec.pending_heat = true;
    if(g_layer_major && g_layer_major->layer < n_blocks - 1 &&
       g_layer_major->moe_phase != LayerMajorCall::MoePhase::Prepare && !g_layer_major->skip_dead_ffn){
        auto& lm=*g_layer_major;
        // Copy the FINAL state, not the initial kState pointer: Engram adds one ping-pong swap.
        if (!lm_state_store_from_dev(lm, state.as<float>(), lm.state_offset, (std::size_t)n_embd * hc * nt, stream) ||
            (!lm_async_chunk && cudaStreamSynchronize(stream) != cudaSuccess)) {
            err = lm.state_device ? "layer-major: device state store failed" : "layer-major: state download failed";
            return false;
        }
    }
    if (opt.want_logits) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (use_vhead_pass && opt.greedy_argmax_out != nullptr) {
            opt.greedy_argmax_out->resize((std::size_t) logit_rows);
            const cudaError_t c1 = cudaMemcpy(opt.greedy_argmax_out->data(), wk.d_vhead_tokens,
                                              (std::size_t) logit_rows * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaError_t c2 = cudaSuccess;
            if (opt.greedy_scores_out != nullptr) {
                opt.greedy_scores_out->resize((std::size_t) logit_rows);
                c2 = cudaMemcpy(opt.greedy_scores_out->data(), wk.d_vhead_scores,
                                (std::size_t) logit_rows * sizeof(float), cudaMemcpyDeviceToHost);
            }
            if (c1 != cudaSuccess || c2 != cudaSuccess) {
                cudaGetLastError();
                opt.greedy_argmax_out->clear();
                err = "vhead_bitplane: argmax readback failed";
                logits_out.clear();
                return false;
            }
            if (opt.device_logits_out) *opt.device_logits_out = nullptr;
            logits_out.clear();
        } else
#endif
        {
        if (opt.greedy_argmax_out != nullptr) opt.greedy_argmax_out->clear();
        if(opt.device_logits_out){*opt.device_logits_out=d_logits.as<float>();logits_out.clear();}
        else {
            logits_out.resize((std::size_t) vocab * logit_rows);
            const cudaError_t d2h = cudaMemcpy(logits_out.data(), d_logits.p, logits_out.size() * 4, cudaMemcpyDeviceToHost);
            if (opt.dfly != nullptr && d2h != cudaSuccess) {
                cudaGetLastError();
                err = "dfly: the logits could not be copied back";
                logits_out.clear();
                return false;
            }
        }
        }
        if (opt.dfly != nullptr) {
            // Every copy above is on `stream` and the sync above succeeded, so the capture is complete.
            DflyCapture& d = *opt.dfly;
            const bool tail = d.mode == DflyCapture::Mode::prefill_tail;
            d.has_window = !tail;
            d.pos_begin = tail ? base_pos + nt - 1 : base_pos;
            d.n_rows = tail ? 1 : nt;
            d.engaged = indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, d.pos_begin, tail ? 1 : nt).engaged;
            d.n_sel = d.engaged ? indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, d.pos_begin, tail ? 1 : nt).n_sel : 0;
            d.win_start = base_pos - base_pos % g.idx_kpool;
            d.win_rows = base_pos % g.idx_kpool + nt;
            d.generation += 1;
            d.valid = true;
        }
    } else {
        logits_out.clear();
    }
    if (pt != nullptr) tick(pt->head, t_hd);
    if(!wk.slices.drain_async() || wk.slices.async_error()){err="async MoE supply failed; output not committed";logits_out.clear();return false;}
    if (verify_path && !verify_capturing && !verify_replay) {
        if (wk.verify_scratch_generation != sc_pool.generation) wk.invalidate_verify_graphs();
        wk.verify_scratch_generation = sc_pool.generation;
        verify_entry->warm = true;
    }
    // Unset HY4_FLASH_DEVICE_PLAN_STATS to disable reporting. A value of zero still enables it.
    static const bool plan_stats = std::getenv("HY4_FLASH_DEVICE_PLAN_STATS") != nullptr;
    if (plan_stats) wk.slices.report_device_plan();
    if (token_path && !token_capturing && !token_replay) {
        // This was a real eager token, not a duplicate warmup that could mutate KV/history twice.
        // A newly encountered shape may have grown scratch inside the layer loop.
        // Retire earlier shapes before adopting that generation as the new baseline.
        if(window_graph_path && wk.window_generation!=sc_pool.generation)wk.invalidate_window_graphs();
        pass_warm = true;
        if(window_graph_path)wk.window_generation=sc_pool.generation;
        wk.token_scratch_generation = sc_pool.generation;
        std::fprintf(stderr, "%s eager_warmup complete scratch_generation=%llu\n",
                     window_graph_path?"HY4_FLASH_WINDOW_GRAPH":"HY4_FLASH_TOKEN_GRAPH",(unsigned long long)sc_pool.generation);
    }
    // D5: Prime async_primed after ANY warm pass (including prompts!) when partial-VRAM async decode is ready!
    if(!g_layer_major && async_option && !wk.slices.complete && wk.slices.slot_bytes > 0) wk.async_primed=true;
    if (nt >= 64) wk.prefill_ws_live = true;
    // Mark the verification width warm only after a full window completes.
    if(!g_layer_major && opt.speculative && opt.decode_equivalent && nt>1 && base_pos>0)wk.spec_warm_nt=nt;

    if(allow_borrow && opt.want_logits && wk.borrow_phase==1){
        if(g_layer_major){
            g_layer_major->release_weights();
        }
        if(!prefill_phase_transition(res,g,opt,false,1,stream,err)){logits_out.clear();return false;}
    }
    // Advanced only now: a pass that failed half way leaves the cache as it was, so a caller can retry
    // rather than find the sequence half extended.
    if (opt.cache != nullptr) opt.cache->len += nt;
    if (res != nullptr) {
        res->tier_slots = wk.slices.n_slots;
        res->tier_filled = wk.slices.filled();
        res->tier_bytes = wk.slices.tier_bytes();
        res->tier_hits = wk.slices.hits;
        res->tier_misses = wk.slices.misses;
        if (wk.slices.peer.ready() && wk.slices.peer_evals > 0) {
            std::fprintf(stderr, "CUDA1 peer experts: %llu / %llu (executed=%llu, promoted=%llu, arena %.2f / %.2f GiB)\n",
                         (unsigned long long) wk.slices.peer_hits,
                         (unsigned long long) wk.slices.peer_evals,
                         (unsigned long long) wk.slices.peer_compute_experts.load(),
                         (unsigned long long) wk.slices.peer_promotions,
                         double(wk.slices.peer_used_bytes) / double(1ull << 30),
                         double(wk.slices.peer.exp_bytes) / double(1ull << 30));
        }
        res->cpu_experts = wk.slices.cpu_jobs.load();
        res->cpu_result_bytes = wk.slices.cpu_result_bytes.load();
        res->h2d_bytes = wk.slices.h2d_bytes;
        res->d2d_bytes = wk.slices.d2d_bytes;
        res->offload={wk.slices.h2d_bytes+wk.slices.prefill_weight_bytes.load(),
            (uint64_t)wk.slices.n_fetch+wk.slices.prefill_weight_transfers.load(),
            (uint64_t)wk.slices.hits,(uint64_t)wk.slices.misses,
            wk.slices.window_exec.windows,wk.slices.window_exec.entries,wk.slices.window_exec.unique};
    }
    if (pt != nullptr) {
        tick(pt->total, t_call);
        ++pt->passes;
        // Subtract the previous cumulative counters to report this pass.
        pt->fetch_wait += slices.t_wait - pt->seen_wait;
        pt->fetch_read += slices.t_read - pt->seen_read;
        pt->fetch_post += slices.t_post - pt->seen_post;
        pt->fetches += slices.n_fetch - pt->seen_fetch;
        pt->seen_wait = slices.t_wait;
        pt->seen_read = slices.t_read;
        pt->seen_post = slices.t_post;
        pt->seen_fetch = slices.n_fetch;
    }
    // Every dense name this geometry uses is now in the residency's map, so no later pass uploads and a
    // capture has nothing it cannot contain. See Work::warm.
    if (res != nullptr && res->work != nullptr) res->work->warm = true;
    gg.report_dense_q8_summary();
    guard.completed = true;
    return true;
} catch (const DenseArenaError& e) { err=e.what(); logits_out.clear(); return false; }


bool expert_window_enabled() {
    static const bool enabled = [] {
        if (const char* value = std::getenv("STRATA_HY4_FLASH_WINDOW"))
            return std::atoi(value) != 0;
        const char* ae = std::getenv("STRATA_HY4_FLASH_ASYNC_MOE");
        const bool async_off = ae != nullptr && std::atoi(ae) == 0;
        const char* pe = std::getenv("STRATA_DF_PDL");
        const bool pdl_on = pe != nullptr && std::atoi(pe) != 0;
        return !async_off && !pdl_on;
    }();
    return enabled;
}

bool dense_experts_complete(const DenseResidency& res) {
    // `Work` and its `ExpertSlices` are private to this file, so the question has to be answered here
    // rather than by the caller reaching in. Null `work` means no pass has run yet.
    return res.work != nullptr && res.work->slices.complete;
}

bool forward_prefill(const std::string& gguf_path, const Geometry& g, const std::string& pack_dir,
                     const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err,
                     const ForwardOptions& opt) {
    own::prepare_decode_mv_device();
    own::sm120_prepare_device();
    own::sm120_v3_prepare_device();
    struct MatMode {
        bool previous=mat_decode_equivalent();
        ~MatMode(){mat_set_decode_equivalent(previous);}
    } mode;
    mat_set_decode_equivalent(opt.decode_equivalent);
    if(!opt.resident_experts && !auto_chunk_on() && !prefill_borrow_on())
        return forward_prefill_impl(gguf_path,g,pack_dir,tokens,logits_out,err,opt);
    if(opt.dense && opt.dense->work && opt.dense->work->borrow_failed){
        err="previous forward pass failed; recreate the session";logits_out.clear();return false;
    }
    // A failed pass may already have written KV/indexer contents even if its host length was not
    // committed. Do not retry against those contents or publish a partially returned expert arena.
    // A clean user cancel restores cache/indexer/expert-pool state and leaves the session usable.
    bool clean_cancel = false;
    ForwardOptions wopt = opt;
    wopt.cancelled_out = &clean_cancel;
    try {
        if(forward_prefill_impl(gguf_path,g,pack_dir,tokens,logits_out,err,wopt)){
            if(opt.want_logits && opt.dense && opt.dense->work)opt.dense->work->auto_prompt_chunk=0;
            return true;
        }
    } catch(const std::exception& e){err=e.what();}
    if (clean_cancel) {
        if (opt.cancelled_out) *opt.cancelled_out = true;
        if (opt.dense && opt.dense->work) opt.dense->work->auto_prompt_chunk = 0;
        logits_out.clear();
        return false;
    }
    if(opt.dense && opt.dense->work){opt.dense->work->borrow_failed=true;opt.dense->work->auto_prompt_chunk=0;}
    logits_out.clear();return false;
}

const void* forward_weight(DenseResidency& dense, const std::string& name, int& type) {
    if (!dense.file || dense.slots.empty()) throw std::runtime_error("target weights are not initialized");
    W weight = take(dense.file->gg, dense.slots.back(), &dense.bytes, name);
    type = weight.type;
    return weight.p;
}
IndexerCache* forward_indexer(DenseResidency& dense) {
    return dense.work ? dense.work->idx.get() : nullptr;
}
IndexerCache* forward_ensure_indexer(DenseResidency& dense, const Geometry& g, int n_blocks, int max_tokens) {
    static const bool idx_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_INDEXER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!idx_on || g.idx_key_dim <= 0 || g.idx_kpool <= 0 || n_blocks <= 0 || max_tokens <= 0) return nullptr;
    if (!dense.work) dense.work = new DenseResidency::Work();
    if (!dense.work->idx) {
        std::vector<int32_t> has((std::size_t) n_blocks, 0);
        for (int bi = 0; bi < n_blocks && bi < (int) g.layers.size(); ++bi)
            has[(std::size_t) bi] = g.layers[(std::size_t) bi].attention == Attention::Sliding ? 0 : 1;
        auto c = std::make_unique<IndexerCache>();
        std::string ierr;
        if (!indexer_cache_init(*c, has, g.idx_key_dim, g.idx_kpool, max_tokens, ierr)) return nullptr;
        dense.work->idx = std::move(c);
    }
    return dense.work->idx.get();
}

void forward_commit_device(DenseResidency& dense,const RoundVerdict* verdict,void* stream) {
    if(!dense.work)throw std::runtime_error("target device commit: uninitialized residency");
    if(dense.work->idx)indexer_commit_device(*dense.work->idx,verdict,stream);
}
void forward_observe_window_heat(DenseResidency& dense, int accepted_rows) {
    if (dense.work) dense.work->slices.observe_window_heat(accepted_rows);
}
void forward_export_heat(const DenseResidency& dense, std::vector<uint16_t>& out) {
    out.clear();
    if (!dense.work) return;
    auto& s = dense.work->slices;
    if (s.hot_cache) s.heat.export_scores(out);
    else if (s.ssd_active && s.ssd_store) s.ssd_store->export_heat(out);
}
void forward_import_heat(DenseResidency& dense, const std::vector<uint16_t>& in) {
    if (!dense.work || in.empty()) return;
    auto& s = dense.work->slices;
    if (s.hot_cache) s.heat.import_scores(in);
    if (s.ssd_active && s.ssd_store) s.ssd_store->import_heat(in);
}
bool forward_ssd_active(const DenseResidency& dense) {
    return dense.work != nullptr && dense.work->slices.ssd_active;
}
void forward_set_drafting(DenseResidency& dense, bool drafting) {
    if (!dense.work) return;
    auto& s = dense.work->slices;
    if (s.hot_cache) s.heat.set_drafting(drafting);
    if (s.ssd_active && s.ssd_store && s.ssd_store->active()) s.ssd_store->set_drafting(drafting);
}
void forward_commit_mirror(DenseResidency& dense,KvCache& cache,const RoundVerdict& verdict) {
    if(verdict.count<1||verdict.count>8||verdict.next_position>cache.len||verdict.next_position<0)
        throw std::runtime_error("target device commit: invalid verdict");
    forward_observe_window_heat(dense, verdict.count);
    cache.len=verdict.next_position;
    if(dense.work && dense.work->idx) {
        auto& c=*dense.work->idx;c.valid_pos=cache.len;c.carry=cache.len%c.kpool;c.n_pool=cache.len/c.kpool;
    }
}


bool DflyCapture::init(const Geometry& g, int rows, std::string& e) {
    release();
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;
    if (rows < 1 || g.idx_key_dim <= 0 || g.idx_kpool <= 0 || g.idx_top_k <= 0) {
        e = "DflyCapture: needs rows >= 1 and a geometry with an indexer";
        return false;
    }
    n_embd = g.hidden_dim; key_dim = g.idx_key_dim; kpool = g.idx_kpool; capacity_rows = rows;
    sel_cap = g.idx_top_k + g.idx_kpool;
    n_idx_layers = 0;
    std::vector<char> sparse((std::size_t) n_blocks, 0);
    for (int b = 0; b < n_blocks; ++b)
        if (g.layers[(std::size_t) b].attention != Attention::Sliding) { sparse[(std::size_t) b] = 1; ++n_idx_layers; }
    for (int b : sel_blocks)
        if (b < 0 || b >= n_blocks || !sparse[(std::size_t) b]) {
            e = "DflyCapture: selection block " + std::to_string(b) + " is not a sparse block";
            release();
            return false;
        }
    auto grab = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        return p;
    };
    hidden = grab((std::size_t) rows * n_embd * 4);
    bool ok = hidden != nullptr;
    for (std::size_t i = 0; ok && i < sel_blocks.size(); ++i) {
        sel.push_back(grab((std::size_t) rows * sel_cap * 4));
        ok = sel.back() != nullptr;
    }
    for (int l = 0; ok && l < n_idx_layers; ++l) {
        vg.push_back(grab((std::size_t) (kpool - 1 + rows) * 2 * key_dim * 4));
        ok = vg.back() != nullptr;
    }
    if (!ok) {
        e = "DflyCapture: out of device memory";
        release();
        return false;
    }
    return true;
}

void DflyCapture::release() {
    if (hidden) cudaFree(hidden);
    for (void* p : sel) if (p) cudaFree(p);
    for (void* p : vg) if (p) cudaFree(p);
    hidden = nullptr; sel.clear(); vg.clear();
    valid = false; capacity_rows = 0; n_idx_layers = 0;
}

bool dfly_target_weights(const DenseResidency& res, DflyTargetWeights& out, std::string& err) {
    out = DflyTargetWeights{};
    if (res.work == nullptr || !res.work->warm || res.slots.empty() || res.slots.back() == nullptr) {
        err = "dfly_target_weights: no whole pass has run through this residency yet";
        return false;
    }
    const auto& m = res.slots.back()->by_name;
    const auto e = m.find("token_embd.weight");
    const auto o = m.find("output.weight");
    const PeerExpertTier* peer_lm = (res.work->peer && res.work->peer->has_lm_head_tp()) ? res.work->peer.get() : nullptr;
    if (e == m.end() || e->second.p == nullptr || (peer_lm == nullptr && (o == m.end() || o->second.p == nullptr))) {
        err = "dfly_target_weights: the residency holds no token_embd/output (run a pass with logits first)";
        return false;
    }
    out.token_embd = e->second.p;
    out.token_embd_type = e->second.type;
    out.token_embd_shape = e->second.shape;
    if (peer_lm != nullptr) {
        out.peer_lm = peer_lm;
        out.output = nullptr;
        out.output_type = 30;
        if (res.file != nullptr) {
            if (const auto* ow = res.file->gg.info("output.weight"); ow != nullptr) {
                out.output_shape.assign(ow->shape.begin(), ow->shape.end());
            }
        }
        if (out.output_shape.empty()) out.output_shape = e->second.shape;
    } else {
        out.output = o->second.p;
        out.output_type = o->second.type;
        out.output_shape = o->second.shape;
    }
    return true;
}

bool dfly_rewind(DenseResidency& res, KvCache& cache, const DflyCapture& cap, int new_len, std::string& err) {
    if (res.work == nullptr || res.work->idx == nullptr) { err = "dfly_rewind: no indexer cache"; return false; }
    if (!cap.valid || !cap.has_window) { err = "dfly_rewind: the capture holds no verify window"; return false; }
    IndexerCache& c = *res.work->idx;
    const int end = cap.pos_begin + cap.n_rows;
    if (new_len < cap.pos_begin || new_len > end) {
        err = "dfly_rewind: " + std::to_string(new_len) + " is outside [" + std::to_string(cap.pos_begin) + "," +
              std::to_string(end) + "]";
        return false;
    }
    if (cache.len != end || c.valid_pos != end) {
        err = "dfly_rewind: the cache is not at the end of the pass this capture came from";
        return false;
    }
    if (new_len != end) {
        if (res.work != nullptr && res.work->engram) res.work->engram->cancel_all();
        // C5: 1-kernel async batched indexer carry/counter restore + 1-kernel batched SWA rollback,
        // followed by a single stream-0 sync so subsequent non-blocking compute streams never race
        // against the restore writes (replaces 12+ sequential cudaMemcpy + full device_sync).
        if (!indexer_restore_window_async(c, cap.vg, cap.win_start, end, new_len, nullptr, err)) return false;
        if (cache.has_rings() && !kv_cache_swa_rollback(cache, new_len, nullptr)) {
            err = "dfly_rewind: SWA ring rollback failed";
            return false;
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            cudaGetLastError();
            err = "dfly_rewind: rewind stream sync failed";
            return false;
        }
        g_v3_dfly_async_rw.fetch_add(1, std::memory_order_relaxed);
    }
    forward_observe_window_heat(res, new_len - cap.pos_begin);
    cache.len = new_len;
    return true;
}

void forward_expert_stats_reset(DenseResidency& dense) {
    if (!dense.work || !dense.work->expert_stats_active) return;
    auto& wk = *dense.work;
    wk.expert_stats.reset();
    wk.stats_pf_tokens = 0;
    wk.stats_dec_tokens = 0;
    const std::size_t sb = wk.expert_stats.total_slots() * sizeof(ExpertStatSlot);
    if (wk.d_stats_prefill.p) (void) cudaMemset(wk.d_stats_prefill.p, 0, sb);
    if (wk.d_stats_decode.p) (void) cudaMemset(wk.d_stats_decode.p, 0, sb);
    (void) cudaDeviceSynchronize();
}

bool forward_expert_stats_dump(DenseResidency& dense, const std::string& path, std::string& err) {
    if (!dense.work || !dense.work->expert_stats_active) {
        err = "expert_stats: profiler is not active (pass --expert-stats-out)";
        return false;
    }
    auto& wk = *dense.work;
    const std::size_t n_slots = wk.expert_stats.total_slots();
    const std::size_t sb = n_slots * sizeof(ExpertStatSlot);
    std::vector<ExpertStatSlot> h_pf(n_slots), h_dec(n_slots);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(h_pf.data(), wk.d_stats_prefill.p, sb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_dec.data(), wk.d_stats_decode.p, sb, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "expert_stats: GPU readback failed";
        return false;
    }
    wk.expert_stats.reset();
    wk.expert_stats.merge_device_slots(StatsPhase::Prefill, h_pf.data(), n_slots, wk.stats_pf_tokens);
    wk.expert_stats.merge_device_slots(StatsPhase::Decode, h_dec.data(), n_slots, wk.stats_dec_tokens);
    const bool is_json = (path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0);
    if (is_json) {
        const std::string js = wk.expert_stats.to_json(true);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { err = "expert_stats: cannot open " + path; return false; }
        const bool ok = std::fwrite(js.data(), 1, js.size(), f) == js.size();
        std::fclose(f);
        if (!ok) { err = "expert_stats: write failed for " + path; return false; }
        return true;
    }
    return wk.expert_stats.save_binary(path, err);
}

DflyResetResult dfly_abort_reset(DenseResidency& res, KvCache& cache, std::string& err) {
    if (res.work != nullptr && res.work->engram) res.work->engram->cancel_all();
    if (res.work != nullptr && res.work->slices.t1.enabled) res.work->slices.t1_pause();
    // F10: Sticky async/window supply error flags cannot be cleared safely in place;
    // return restart_worker so strata-serve respawns a clean worker instead of failing all future turns.
    if (res.work != nullptr &&
        (res.work->slices.async_error() ||
         res.work->slices.window_exec.failed.load(std::memory_order_acquire) != 0)) {
        err = "dfly_abort_reset: sticky expert supply error set; restart the worker";
        return DflyResetResult::restart_worker;
    }
    if (strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "dfly_abort_reset: the device did not drain; restart the worker";
        return DflyResetResult::restart_worker;
    }
    if (res.work != nullptr) {
        res.work->invalidate_token_graph();
        res.work->invalidate_window_graphs();
        res.work->invalidate_verify_graphs();
        // If a prefill loan was left mid-borrow, the expert arena cannot be reused safely;
        // force the server to respawn a fresh worker instead of poisoning all future requests.
        if (res.work->borrow_phase == 1) {
            err = "dfly_abort_reset: expert arena left mid-borrow; restart the worker";
            return DflyResetResult::restart_worker;
        }
        res.work->borrow_failed = false;
        res.work->auto_prompt_chunk = 0;
    }
    if (res.work != nullptr && res.work->idx != nullptr) {
        if (!indexer_force_reset(*res.work->idx, err))
            return DflyResetResult::restart_worker;
        (void) cudaStreamSynchronize(0);
    }
    if (!kv_cache_reset(cache, nullptr)) return DflyResetResult::restart_worker;
    // #521 P0 Server Recovery fix: if expert tier is NOT still lent to prefill (borrow_phase != 1),
    // clear borrow_failed so subsequent requests succeed without bricking the serve worker!
    if (res.work != nullptr) {
        if (res.work->borrow_phase == 1) {
            err = "dfly_abort_reset: expert tier still lent to prefill (borrow_phase=1); restart the worker";
            return DflyResetResult::restart_worker;
        }
        res.work->borrow_failed = false;
        res.work->auto_prompt_chunk = 0;
    }
    return DflyResetResult::clean;
}

bool dfly_indexer_snapshot(const DenseResidency& res, std::vector<unsigned char>& out, std::string& err) {
    out.clear();
    if (res.work == nullptr || res.work->idx == nullptr) { err = "dfly_indexer_snapshot: no indexer cache"; return false; }
    const IndexerCache& c = *res.work->idx;
    auto put = [&out](const void* p, std::size_t n) {
        const unsigned char* b = (const unsigned char*) p;
        out.insert(out.end(), b, b + n);
    };
    const int32_t host[3] = {c.n_pool, c.carry, c.valid_pos};
    put(host, sizeof host);
    int32_t dev[2] = {-1, -1};
    if (strata::hy4_flash::own::device_sync() != cudaSuccess ||
        cudaMemcpy(dev, c.counters, sizeof dev, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        err = "dfly_indexer_snapshot: the device counters could not be read";
        return false;
    }
    put(dev, sizeof dev);
    std::vector<unsigned char> tmp;
    for (int l = 0; l < c.n_layers; ++l) {
        const std::size_t pb = (std::size_t) c.n_pool * c.key_dim * 4, vb = (std::size_t) c.carry * 2 * c.key_dim * 4;
        tmp.resize(std::max(pb, vb));
        if (pb && cudaMemcpy(tmp.data(), c.pooled[(std::size_t) l], pb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError(); err = "dfly_indexer_snapshot: pooled read failed"; return false;
        }
        put(tmp.data(), pb);
        if (vb && cudaMemcpy(tmp.data(), c.vg[(std::size_t) l], vb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError(); err = "dfly_indexer_snapshot: vg read failed"; return false;
        }
        put(tmp.data(), vb);
    }
    return true;
}

#include "device_loop.inc"
}  // namespace strata::hy4_flash
