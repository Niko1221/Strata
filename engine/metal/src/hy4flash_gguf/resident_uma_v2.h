// engine/metal/src/hy4flash_gguf/resident_uma_v2.h
// Cleanroom Apple Silicon Metal v2 Runtime Layer for Hy4.1-Flash:
//   1. ResidentUmaArena: True zero-copy mmap + newBufferWithBytesNoCopy resident UMA trunk wrapper
//      (zero pread copy, zero mlock startup stall, zero 16 KiB size-class padding waste, zero ExpertStream cuts),
//      plus class-rounded streaming budget fallback for tight-RAM Macs.
//   2. AppleArchProfile: Strict per-architecture separation (M5 Apple10 MPP != M4 Apple9 != M3 Apple9 != M1/M2 Apple7/8)
//      with runtime Metal 4 coop_k4() probe, dual-mode v2 shader compilation (M5 MPP & M1-M4 pure Metal 3), and
//      Rule-2 zero-env telemetry banner + dispatch counters.
//   3. WindowGraphCache: QFN-style single-CB cached FlatDispatch replay (`wcache_` + `run_graph_flat`) with
//      in-place pos0 / grid[0] patching (< 10 us CPU) and linear-time O(N) barrier pruning.
//   4. EngramThreadPool: Persistent 4-thread worker pool eliminating 4x pthread_create/join per decode window.
#pragma once

#include "gguf_lite.h"
#include "mtl_rt.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::metal_engine {
class ExpertStream;
}

namespace strata::hy4_flash::v2 {

// ====================================================================================================================
// 1. Strict Per-Architecture Separation (Apple Silicon M5 != M4 != M3 != M1/M2)
// ====================================================================================================================
enum class AppleArchTier : int {
    M1M2_APPLE78 = 0,     // Apple7 / Apple8 (M1 / M2): simdgroup_matrix + GEMV_DECODE_ONCE + gemv16
    M3_APPLE9    = 1,     // Apple9 (M3): simdgroup_matrix mm_gu6_m3/tg + qmm_f16 + gemv16
    M4_APPLE9    = 2,     // Apple9 (M4): simdgroup_matrix mm_gu6_m3/tg + qmm_f16 + NR=1 spill-free down + gemv16
    M5_APPLE10_MPP = 3,   // Apple10+ (M5): Metal 4 MPP gemm_f16 + mm_gu7/mm_down7 + gemv16
};

struct AppleArchProfile {
    AppleArchTier tier = AppleArchTier::M3_APPLE9;
    std::string device_name;
    int gpu_cores = 0;
    uint64_t phys_bytes = 0;
    uint64_t working_set_bytes = 0;
    bool supports_metal4 = false;
    bool coop_k4 = false;           // runtime Metal 4 cooperative-tensor K4 layout probe result
    bool use_mpp = false;           // true ONLY on M5_APPLE10_MPP (when coop_k4 == true)
    bool decode_once = false;       // true on M1/M2 Apple7/8 (HY4_V2_DECODE_ONCE)
    bool m4_down_nr1 = false;       // true on M4 Apple9 (avoids NR=2 register spill)
    bool gemv16_eligible = false;   // per-arch FP16 decode policy (Golden-36 gated)
    int moe_ms = 4;                 // 8 on M5 MPP (mm_gu7), 4 on M1-M4 (mm_gu6_m3 / mm_gu6_tg)
    int resident_draft_k = 7;       // 7 on 100%-resident >=64 GB UMA, 5 on <=48 GB / M1-M2

    const char* tier_name() const;
};

/// Runtime Metal 4 cooperative-tensor K4 layout probe (distinguishes Apple M5+ from M1-M4 Macs).
/// Honors COOP_K4=0|1 override for testing M1-M4 non-MPP path on M5 silicon.
bool probe_coop_k4(mtl::Context& cx, const std::string& msl_dir);

/// Detects Apple Silicon tier and fills strict per-architecture tuning knobs.
AppleArchProfile detect_arch_profile(mtl::Context& cx, const std::string& msl_dir, bool resident_uma = true);

/// Compiles the Hy4.1-Flash MSL library extended with v2 shaders (hy4_mpp_v2.metal, hy4_gpu_route_v2.metal,
/// hy4_indexer_v2.metal). When `enable_mpp == false`, Metal 4 MPP sections are stripped/excluded so M1-M4
/// and macOS 15 / STRATA_METAL_EMULATE_PRE26 compile with 0 errors and zero MetalPerformancePrimitives refs.
/// Returns library id >= 0 on success, or -1 with compiler log in `err`.
int compile_hy4_v2_library(mtl::Context& cx, const std::string& msl_dir, bool enable_mpp, std::string& err,
                           const std::string& extra_prelude = "");

/// Helper: selects the optimal v2 MoE gate/up kernel name (handles both homogeneous and mixed gate != up!).
/// Sets `*is_split = true` if universal split (gate7 + up_glu7) is required instead of a fused specialization.
struct MoeV2KernelChoice {
    std::string gu_fn;          // fused gate+up kernel name (empty if split)
    std::string gate_fn;        // split gate kernel name (only if split)
    std::string up_glu_fn;      // split up+SwiGLU kernel name (only if split)
    std::string down_fn;        // down kernel name
    int ms = 4;                 // subtiles per tile (4 or 8)
    int tn_gu = 32;             // output tile width for gate/up
    int tn_dn = 64;             // output tile width for down
    int sg_gu = 4;              // simdgroups per TG for gate/up
    int sg_dn = 4;              // simdgroups per TG for down
    bool is_mpp = false;
    bool is_split = false;
};

MoeV2KernelChoice select_moe_v2_kernels(const AppleArchProfile& arch, int gate_type, int up_type, int down_type,
                                        bool prefer_low_tg = false);

/// Rule-2 zero-env feature telemetry & live kernel dispatch hit counters.
struct V2DispatchStats {
    std::atomic<uint64_t> mpp_dense_hits{0};
    std::atomic<uint64_t> mpp_moe_hits{0};
    std::atomic<uint64_t> m3_qmm_hits{0};
    std::atomic<uint64_t> m3_moe_hits{0};
    std::atomic<uint64_t> gpu_route_hits{0};
    std::atomic<uint64_t> indexer_v2_hits{0};
    std::atomic<uint64_t> mla_f16_hits{0};
    std::atomic<uint64_t> dfly_mla_batched_hits{0};
    std::atomic<uint64_t> gemv16_hits{0};
    std::atomic<uint64_t> wcache_hits{0};
    std::atomic<uint64_t> wcache_misses{0};
    std::atomic<uint64_t> engram_pool_jobs{0};
    std::atomic<uint64_t> trunk_mla_v3_hits{0};
    std::atomic<uint64_t> hcp_v3_hits{0};
    std::atomic<uint64_t> dfly_v2_gemv16_hits{0};
    // v4 Metal Prefill Turbo (ARCH-22 / 24C) zero-env dispatch telemetry
    std::atomic<uint64_t> v4_unabs_swa_hits{0};
    std::atomic<uint64_t> v4_dsa_mpp_hits{0};
    std::atomic<uint64_t> v4_moe_bucket_hits{0};
    std::atomic<uint64_t> v4_idx_mpp_hits{0};
    std::atomic<uint64_t> v4_hc_pf_hits{0};
    std::atomic<uint64_t> v4_post_hc_hits{0};
    // Wave 0-3 Review Remediation (X1, X3, X5, X9) zero-env dispatch telemetry
    std::atomic<uint64_t> engram_next_chunk_hits{0};
    std::atomic<uint64_t> fast_nosort_samples{0};
    std::atomic<uint64_t> swa_ring_ckpt_saves{0};
    std::atomic<uint64_t> swa_ring_ckpt_restores{0};
    std::atomic<uint64_t> dfly_zero_draft_skips{0};

    void reset();
    std::string format_dispatch_stats() const;
};

std::string format_active_features(const AppleArchProfile& arch, bool resident_uma, bool gpu_route,
                                   bool dense_pooled_idx, bool wcache_on, int engram_workers);

// ====================================================================================================================
// 2. True Zero-Copy Resident UMA Arena (mmap + newBufferWithBytesNoCopy)
// ====================================================================================================================
class ResidentUmaArena {
public:
    ResidentUmaArena() = default;
    ~ResidentUmaArena();
    ResidentUmaArena(const ResidentUmaArena&) = delete;
    ResidentUmaArena& operator=(const ResidentUmaArena&) = delete;

    /// Returns true if a tensor name belongs to an unused MTP block (blk.<b_id>.* where b_id >= trunk_blocks).
    static bool is_unused_mtp_tensor(const std::string& name, int32_t trunk_blocks = 42) noexcept;

    /// Computes context-scaled resident UMA overhead in GiB (X10):
    /// Keeps the validated 12.0 GiB baseline up to 128K context and adds exact KV + indexer + dense_pooled bytes
    /// above 128K (e.g. ~31 GiB at 1M context instead of fixed 12 GiB) so long contexts never underestimate UMA.
    static double compute_resident_overhead_gb(int32_t max_context, int32_t trunk_blocks = 42,
                                               int32_t n_sparse_layers = 12, int32_t kv_lora = 512,
                                               int32_t rope_dim = 64, int32_t idx_dim = 128,
                                               int32_t idx_kpool = 4, uint32_t idxc_cols = 2,
                                               uint32_t swa_ring_len = 528, bool dense_pooled_idx = true) noexcept;

    /// Returns true if Shard-1 trunk (excluding per_layer_token_embd.weight and unused blk.>=trunk_blocks MTP
    /// weights when !with_mtp [X4]) fits comfortably in UMA alongside context-scaled KV, indexer, scratch, and OS headroom.
    /// Honors STRATA_METAL_STREAM=1 (force false) and STRATA_METAL_STREAM=0 (force true).
    static bool fits_resident(const gguf::File& f, const mtl::Context& cx, double overhead_gb = 12.0,
                              int32_t trunk_blocks = 42, bool with_mtp = false);

    /// Exact class-rounded expert arena budget (fixes experts.cpp:96 93.2% truncation bug on 128 GB UMA
    /// when streaming mode is used: accounts for 16 KiB size-class padding + per-class min_slots).
    static uint64_t class_rounded_expert_bytes(const strata::metal_engine::ExpertStream& stream, int min_slots);

    /// Zero-copy wraps `f.map` (mmapped Shard 1) as Metal shared storage buffer(s) via newBufferWithBytesNoCopy.
    /// Excludes any embedded `per_layer_token_embd.weight` and unused MTP block pages (when !with_mtp) via
    /// `wrap_ranges` / MADV_DONTNEED so 96 GB Macs never wire unused blk.42 bytes into UMA.
    bool map_zero_copy(const gguf::File& f, mtl::Context& cx, std::string& err, bool keep_resident_flag = false,
                       int32_t trunk_blocks = 42, bool with_mtp = false);

    /// Releases the Metal buffer handles (does NOT unmap `gguf::File`, which owns the mmap).
    void release();

    // Advises macOS to prefetch (`MADV_WILLNEED`) or reclaim (`MADV_DONTNEED`) mapped trunk pages.
    void prefetch_pages() const;
    /// Safe parallel page-touch when mapped ranges fit comfortably within 75% of GPU working set.
    void prefault_pages_if_safe() const;
    void advise_dontneed() const;

    bool active() const { return W_.handle != nullptr; }
    const mtl::Buffer& weights() const { return W_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t max_span_bytes() const { return max_span_; }
    size_t n_chunks() const { return W_.chunks ? W_.chunks->size() : (W_.handle ? 1 : 0); }

    /// Direct tensor offset inside `weights()` (identical to `t.offset` in Shard 1 — zero relocation!).
    static uint64_t tensor_offset(const gguf::Tensor& t) { return t.offset; }

private:
    mtl::Context* cx_ = nullptr;
    mtl::Buffer W_;
    void* map_base_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t max_span_ = 0;
    bool keep_res_ = false;
    std::vector<std::pair<size_t, size_t>> wrapped_ranges_;
};

// ====================================================================================================================
// 3. Single-CB Cached Dispatch Graph Replay (`WindowGraphCache` — QFN wcache_ + run_graph_flat)
// ====================================================================================================================
struct WindowCacheKey {
    int n_tok = 1;
    bool head = false;
    bool sparse_sel = false;
    bool mrope = false;
    bool f16_decode = false;
    int extra_flags = 0;

    bool operator<(const WindowCacheKey& o) const {
        if (n_tok != o.n_tok) return n_tok < o.n_tok;
        if (head != o.head) return head < o.head;
        if (sparse_sel != o.sparse_sel) return sparse_sel < o.sparse_sel;
        if (mrope != o.mrope) return mrope < o.mrope;
        if (f16_decode != o.f16_decode) return f16_decode < o.f16_decode;
        return extra_flags < o.extra_flags;
    }
};

enum class PatchKind : uint8_t {
    kInlineBytes  = 0,   // overwrite `byte_len` bytes at `flat[dispatch_idx].args[arg_idx].val[byte_off]`
    kGridX        = 1,   // overwrite `flat[dispatch_idx].grid[0]`
    kGridY        = 2,   // overwrite `flat[dispatch_idx].grid[1]`
    kBufferOffset = 3,   // overwrite `flat[dispatch_idx].args[arg_idx].off`
};

struct PatchSite {
    uint32_t dispatch_idx = 0;
    uint8_t arg_idx = 0;
    uint8_t byte_off = 0;
    uint8_t byte_len = 0;
    PatchKind kind = PatchKind::kInlineBytes;
    uint32_t tag = 0;   // caller-defined semantic tag (e.g. kTagScoreGridX, kTagPos0, kTagKvOffset)
};

struct CachedWindowGraph {
    std::vector<mtl::FlatDispatch> flat;
    std::vector<PatchSite> patches;
    uint64_t replay_count = 0;

    /// Patch all sites matching `tag` with a POD value (for kInlineBytes) or uint32/size_t (for Grid/Offset).
    template <typename T>
    void patch_value(uint32_t tag, const T& val) noexcept {
        for (const PatchSite& ps : patches) {
            if (ps.tag != tag || ps.dispatch_idx >= flat.size()) continue;
            mtl::FlatDispatch& d = flat[ps.dispatch_idx];
            if (ps.kind == PatchKind::kInlineBytes && ps.arg_idx < d.n_args &&
                (size_t)ps.byte_off + sizeof(T) <= sizeof(d.args[ps.arg_idx].val)) {
                std::memcpy(d.args[ps.arg_idx].val + ps.byte_off, &val, sizeof(T));
            }
        }
    }

    void patch_grid_x(uint32_t tag, uint32_t gx) noexcept;
    void patch_grid_y(uint32_t tag, uint32_t gy) noexcept;
    void patch_buffer_off(uint32_t tag, size_t off) noexcept;
};

    /// Linear-time O(N) barrier pruner for `std::vector<mtl::Dispatch>` (replaces O(N^2) std::find scans).
    /// `ro_handles` lists read-only buffer handles (weights, host-written plans) ignored for hazard tracking.
size_t prune_redundant_barriers(std::vector<mtl::Dispatch>& ds, const std::vector<uint32_t>* write_arg_masks = nullptr,
                                const std::vector<const void*>* ro_handles = nullptr);

class WindowGraphCache {
public:
    /// Lookup cached graph; returns nullptr on cache miss.
    CachedWindowGraph* find(const WindowCacheKey& key);

    /// Compile a `std::vector<mtl::Dispatch>` + patch sites into zero-alloc `mtl::FlatDispatch` tape and store it.
    CachedWindowGraph& insert(const WindowCacheKey& key, const std::vector<mtl::Dispatch>& ds,
                              std::vector<PatchSite> patches = {}, bool prune_barriers = false,
                              const std::vector<uint32_t>* write_arg_masks = nullptr,
                              const std::vector<const void*>* ro_handles = nullptr);

    /// Replay cached graph in ONE concurrent command buffer with zero heap allocations (`cx.run_graph_flat`).
    /// Returns GPU time in seconds.
    double replay(mtl::Context& cx, CachedWindowGraph& entry, V2DispatchStats* stats = nullptr);

    void clear() { cache_.clear(); }
    size_t size() const { return cache_.size(); }

private:
    std::map<WindowCacheKey, CachedWindowGraph> cache_;
};

// ====================================================================================================================
// 4. Persistent 4-Thread Engram Worker Pool (eliminates 4x pthread_create/join per decode window!)
// ====================================================================================================================
class EngramThreadPool {
public:
    explicit EngramThreadPool(int n_workers = 4);
    ~EngramThreadPool();
    EngramThreadPool(const EngramThreadPool&) = delete;
    EngramThreadPool& operator=(const EngramThreadPool&) = delete;

    /// Submit a job to persistent worker `slot` (0 .. n_workers-1). Waits if slot still holds a prior unfinished job.
    void submit(int slot, std::function<void()> fn);

    /// Wait for worker `slot` to finish its latest submitted job. Returns wait duration in microseconds.
    double wait(int slot);

    /// Wait for all worker slots to complete.
    void wait_all();

    int n_workers() const { return (int)slots_.size(); }

    struct Stats {
        uint64_t jobs_submitted = 0;
        uint64_t jobs_completed = 0;
        double submit_us = 0.0;
        double wait_us = 0.0;
    };
    Stats stats() const;
    void reset_stats();

private:
    struct WorkerSlot {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<void()> fn;
        uint64_t submitted_gen = 0;
        uint64_t completed_gen = 0;
        bool stop = false;
        std::thread th;
    };

    void worker_loop(WorkerSlot* s);

    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    std::atomic<uint64_t> jobs_submitted_{0};
    std::atomic<uint64_t> jobs_completed_{0};
    mutable std::mutex stat_mu_;
    double submit_us_ = 0.0;
    double wait_us_ = 0.0;
};

}  // namespace strata::hy4_flash::v2
