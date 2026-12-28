// Clean-room In-Place b.blob[] TierPool Miss-Only 128-Expert Slab Streaming (46-1)
// + GPU-Initiated stream_fetch_v2 PCIe Pull Inside Captured CUDA Graphs (46-9)
// for Hy4.1-Flash GGUF (Ampere sm_86 RTX 3060/3090 & Ada sm_89 RTX 4080/4090).
//
// Solves two fundamental memory-hierarchy bottlenecks with 0-ULP bit-exact parity:
//   1. `46-1` (`SlabTierPoolStreamer`):
//      - Eliminates whole-layer 512-expert `owned_slots` copies (1.65 GiB/layer on Q3_K that forced
//        RTX 3060 12G out of Super-MoE to 42.4 PP, and re-copied already-resident VRAM experts on 4090/3090!).
//      - Binds already-resident TierPool experts IN-PLACE via `b.blob[]` (0 bytes copied!).
//      - Streams ONLY non-resident missed experts in bounded `<= 128`-expert double-buffered slabs
//        (`~384 MiB` on Q3_K — fits comfortably in 12 GB VRAM!) overlapped with compute via dual streams
//        + cudaEventRecord/cudaStreamWaitEvent fences.
//      - Writes every slab's down output into exact `(token, rank)` slots of `parts_out` followed by
//        one deterministic `top_k` combine -> guaranteed 0-ULP bit-exact parity vs 100%-resident execution!
//   2. `46-9` (`StreamFetchV2`):
//      - Zero-driver-lock GPU-initiated PCIe pull inside captured CUDA Graphs (`k_stream_fetch_v2`):
//        the host worker NEVER calls CUDA runtime/driver APIs while the GPU waits; Block 0 polls mapped
//        host flags with `__nanosleep` (sm_70+) and broadcasts via device-local `d_flag[]`, while all
//        CTAs pull `uint4` vectors from pinned host memory directly into VRAM staging slots!
//      - Includes `select_miss_policy()` implementing `cpu_off_pool_frac = 0.35` (pure PCIe pull when
//        VRAM holds >= 35% of experts on >= 18 GB/s PCIe Gen4) vs concurrent PCIe+CPU split on tight cards.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::hy4_flash::own {

/// Default bounded slab size for miss-only streaming (128 experts = ~384 MiB on Q3_K -> fits 12 GB RTX 3060!).
constexpr int kDefaultSlabExperts = 128;
constexpr int kMaxSlabRingSlots   = 2;

/// Maximum streamed experts per GPU-initiated `stream_fetch_v2` pull ticket (verify window W=1..8).
constexpr int kFetchMaxSlots   = 64;
constexpr int kFetchMaxEntries = 128;  ///< W=8 * top_k=16
constexpr int kFetchMaxMats    = 3;    ///< gate, up, down

/// Adaptive PCIe vs CPU miss split policy (ncx_arch.hpp:233, 280 / pcie_share_rule.hpp).
struct MissSupplyPolicy {
    bool use_cpu_workers = false;
    float pcie_miss_fraction = 1.0f;  ///< Fraction of unique misses pulled over PCIe (0..1)
    int recommended_slab_experts = kDefaultSlabExperts;
};

/// Compute adaptive miss-supply policy from VRAM expert residency fraction, measured PCIe link GB/s,
/// available VRAM GiB, and per-expert blob size.
MissSupplyPolicy select_miss_policy(double vram_pool_frac, double pcie_h2d_gbps,
                                    double vram_free_gib, std::size_t expert_blob_bytes) noexcept;

// =================================================================================================
// Part A (`46-1`): In-Place b.blob[] TierPool + Miss-Only Double-Buffered 128-Expert Slab Streaming
// =================================================================================================

/// Callback invoked by `SlabTierPoolStreamer` to run one slab pass (resident pass OR one miss slab).
/// Receives:
///   - `d_blob_ptrs`: device pointer array `[n_active]` pointing to contiguous `[gate | up | down]`
///                    VRAM expert blobs (in-place TierPool pointers for resident pass, or slab ring
///                    pointers for miss passes!).
///   - `d_slot_of`:   device `[n_expert]` mapping expert ID -> `[0, n_active)` for this pass or `-1`.
///   - `n_active`:    number of active expert slots in this pass (`<= n_expert` resident or `<= slab_experts`).
///   - `pass_idx`:    `0` for in-place resident pass, `1..K` for miss-only slabs.
///   - `compute_stream`: CUDA stream where `d_blob_ptrs` are guaranteed ready.
using SlabComputeFn = std::function<bool(const void* const* d_blob_ptrs,
                                         const std::int32_t* d_slot_of,
                                         int n_active,
                                         int pass_idx,
                                         void* compute_stream)>;

/// Optional callback invoked on host for low-count tail misses (`count <= cpu_share_max_nt`) so
/// AVX2/AVX-512 CPU workers can process sparse tail experts concurrently with GPU slab streaming.
using SlabCpuTailFn = std::function<void(const std::int32_t* tail_expert_ids, int n_tail_experts)>;

/// Callback for 3-plane (`gate`, `up`, `down`) TierPool + double-buffered miss-only slab streaming.
/// `h_gate/h_up/h_down`: host arrays `[n_experts]` of device pointers (valid where `h_mask[e] >= 0`).
/// `h_mask`: host array `[n_experts]` (`e` if active in this pass, `-1` if skipped).
/// `pass_idx`: `0` for in-place TierPool resident pass, `1..K` for miss-only slabs.
using SlabCompute3PlaneFn = std::function<bool(const void* const* h_gate,
                                               const void* const* h_up,
                                               const void* const* h_down,
                                               const std::int32_t* h_mask,
                                               int n_active,
                                               int pass_idx,
                                               void* compute_stream)>;

/// Optional async H2D copy helper (e.g. `gg.copy_expert_async`) for 3-plane slab streaming.
using SlabCopyAsyncFn = std::function<bool(void* dst, const void* src, std::size_t bytes, void* copy_stream)>;

/// Optional post-slab admission callback invoked after slab `pass_idx >= 1` H2D is ready on `compute_stream`.
using SlabAdmit3PlaneFn = std::function<void(const std::int32_t* slab_expert_ids, int n_slab,
                                             const void* const* h_gate, const void* const* h_up,
                                             const void* const* h_down, void* compute_stream)>;

struct SlabStreamerConfig {
    int n_experts = 512;
    int slab_experts = kDefaultSlabExperts;   ///< <= 128 experts per ring slot (bounds Q3_K VRAM to ~384 MiB/slot)
    int ring_depth = kMaxSlabRingSlots;       ///< 2 for double-buffered H2D/compute overlap (1 for ultra-tight VRAM)
    std::size_t expert_blob_bytes = 0;        ///< Contiguous [gate | up | down] bytes per expert (256B aligned)
    int cpu_share_max_nt = 0;                 ///< >0 routes misses with <= this many tokens to optional CPU tail callback
};

struct SlabRunReport {
    int resident_experts_bound = 0;           ///< Experts bound in-place via TierPool b.blob[] (0 bytes copied!)
    int missed_experts_streamed = 0;          ///< Missed experts streamed via slab ring
    int cpu_tail_experts = 0;                 ///< Missed experts diverted to CPU tail callback
    int num_slabs_launched = 0;               ///< Number of miss-only slab H2D+compute waves
    std::size_t bytes_copied_h2d = 0;         ///< Exact PCIe H2D bytes copied (0 for resident experts!)
    std::size_t bytes_avoided_d2d = 0;        ///< Bytes saved vs whole-layer 512-expert owned_slots copy
    std::size_t peak_slab_vram_bytes = 0;     ///< Ring VRAM footprint (slab_experts * ring_depth * blob_bytes)
};

class SlabTierPoolStreamer {
public:
    SlabTierPoolStreamer() = default;
    ~SlabTierPoolStreamer();

    SlabTierPoolStreamer(const SlabTierPoolStreamer&) = delete;
    SlabTierPoolStreamer& operator=(const SlabTierPoolStreamer&) = delete;

    /// Allocate bounded double-buffered VRAM slab ring, dedicated H2D copy stream, events, and pointer tables.
    bool init(const SlabStreamerConfig& cfg, std::string& err);
    void destroy();

    /// Execute one layer with in-place TierPool resident binding + miss-only double-buffered slab streaming:
    ///   - `tier_blob_ptrs`: host array `[n_experts]` of device pointers for VRAM-resident experts (`nullptr` if miss!).
    ///   - `host_blob_ptrs`: host array `[n_experts]` of pinned host pointers for ALL experts (used only for misses!).
    ///   - `expert_token_counts`: optional host array `[n_experts]` of routed token counts; if provided, experts with
    ///                            count == 0 are completely skipped (zero H2D waste on unrouted experts!).
    ///   - `compute_fn`: executes GPU MoE pass on active `(d_blob_ptrs, d_slot_of, n_active)`.
    ///   - `cpu_tail_fn`: optional concurrent CPU callback for sparse tail misses (`0 < count <= cpu_share_max_nt`).
    bool execute_layer(const void* const* tier_blob_ptrs,
                       const void* const* host_blob_ptrs,
                       const std::int32_t* expert_token_counts,
                       const SlabComputeFn& compute_fn,
                       void* compute_stream,
                       SlabRunReport* report_out = nullptr,
                       const SlabCpuTailFn& cpu_tail_fn = {});

    /// 3-plane (`gate`, `up`, `down`) in-place TierPool resident binding + double-buffered miss-only
    /// slab streaming directly into `latent_moe_experts_fused_v2_mixed` (0 B extra D2D, 0-ULP GPU-only).
    /// `per_bytes[3]`: exact byte size per expert for `{gate, up, down}` (sum <= cfg.expert_blob_bytes).
    /// `tier_planes[3]`: host arrays `[n_experts]` of VRAM pointers for resident experts (`nullptr` if miss).
    /// `host_planes[3]`: host arrays `[n_experts]` of host pointers for ALL experts (used only for misses).
    bool execute_layer_3plane(const std::size_t per_bytes[3],
                              const void* const* tier_planes[3],
                              const void* const* host_planes[3],
                              const std::int32_t* expert_token_counts,
                              const SlabCompute3PlaneFn& compute_fn,
                              void* compute_stream,
                              SlabRunReport* report_out = nullptr,
                              const SlabCopyAsyncFn& copy_async_fn = {},
                              const SlabAdmit3PlaneFn& admit_fn = {});

    std::size_t slab_vram_bytes() const noexcept;
    int slab_experts() const noexcept;
    int ring_depth() const noexcept;
    std::size_t expert_blob_bytes() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// =================================================================================================
// Part B (`46-9`): GPU-Initiated `stream_fetch_v2` PCIe Pull Inside Captured CUDA Graphs
// =================================================================================================

/// Matrix byte offsets & sizes inside a contiguous expert blob (16-byte aligned).
struct FetchBlobLayout {
    std::size_t mat_off[kFetchMaxMats]   = {};
    std::size_t mat_bytes[kFetchMaxMats] = {};
    std::size_t total_stride             = 0;
};

/// Cache-line-aligned host-mapped pull ticket shared between GPU `k_stream_fetch_v2` and host worker.
/// Zero host CUDA driver calls occur while the GPU waits on this ticket!
struct alignas(64) StreamFetchTicket {
    volatile std::uint64_t req_epoch        = 0;  ///< GPU publishes monotonic epoch after filling miss_expert_ids
    volatile std::uint64_t host_plan_epoch  = 0;  ///< Host publishes after filling src_blob[] / dst_slot[]
    volatile std::uint64_t gpu_done_epoch   = 0;  ///< Last GPU CTA publishes after all uint4 PCIe copies complete
    volatile std::uint32_t abort_flag       = 0;  ///< Set on shutdown/error to prevent any spin deadlock

    std::int32_t n_miss_unique = 0;               ///< Number of unique missed experts in [0..kFetchMaxSlots]
    std::int32_t all_hit       = 0;               ///< 1 => zero misses; GPU skips pull completely!
    std::int32_t miss_expert_ids[kFetchMaxSlots] = {};
    std::uint64_t src_blob[kFetchMaxSlots]       = {};  ///< Host-mapped device address of pinned host expert blob
    std::uint64_t dst_blob[kFetchMaxSlots]       = {};  ///< Destination VRAM staging address (0 => default stage+i*stride)
    volatile std::uint64_t mat_ready[kFetchMaxSlots][kFetchMaxMats] = {};  ///< == req_epoch once matrix r is ready in pinned RAM
    volatile std::uint32_t bad_slot[kFetchMaxSlots] = {};

    volatile std::uint64_t t_beg_ns = 0;          ///< Device %globaltimer when block 0 saw host_plan_epoch
    volatile std::uint64_t t_end_ns = 0;          ///< Device %globaltimer when last block completed pull
};

/// Device-side persistent metadata (survives CUDA Graph replay with monotonic epochs!).
struct StreamFetchDevState {
    std::uint64_t epoch       = 0;
    std::int32_t  has_misses  = 0;
    std::uint64_t all_hit_cnt = 0;
    std::uint64_t pull_cnt    = 0;
    std::uint64_t pulled_exps = 0;
};

struct StreamFetchConfig {
    int n_experts      = 512;
    int max_pull_slots = 32;                      ///< <= kFetchMaxSlots
    int fetch_blocks   = 16;                      ///< CTAs pulling uint4 over PCIe (16-32 CTAs saturate PCIe 4.0)
    FetchBlobLayout layout{};
};

/// Zero-env feature telemetry counters across both 46-1 & 46-9.
struct SlabTierPoolStats {
    std::uint64_t slab_layers_run         = 0;
    std::uint64_t slab_resident_bound     = 0;
    std::uint64_t slab_misses_streamed    = 0;
    std::uint64_t slab_bytes_h2d          = 0;
    std::uint64_t slab_bytes_avoided_d2d  = 0;
    std::uint64_t fetch_graph_pulls       = 0;
    std::uint64_t fetch_all_hit_skips     = 0;
    std::uint64_t fetch_experts_pulled    = 0;
    std::uint64_t fetch_bytes_pulled      = 0;
};

/// Persistent, 100% CUDA-Graph-capturable GPU-initiated PCIe miss puller (`46-9`).
class StreamFetchV2 {
public:
    StreamFetchV2() = default;
    ~StreamFetchV2();

    StreamFetchV2(const StreamFetchV2&) = delete;
    StreamFetchV2& operator=(const StreamFetchV2&) = delete;

    /// Initialize mapped zero-copy ticket, VRAM staging slots, device flags, and zero-driver-lock host worker.
    /// `host_blob_ptrs`: array `[n_experts]` of `cudaHostRegister` / `cudaHostAllocMapped` host pointers.
    /// The host worker maps their device addresses ONCE at init (`cudaHostGetDevicePointer`) and NEVER calls
    /// any CUDA API during runtime pulls!
    bool init(const StreamFetchConfig& cfg, const void* const* host_blob_ptrs, std::string& err);

    /// Enqueue GPU-side miss classification + GPU-initiated PCIe pull on `stream` (100% CUDA Graph safe!).
    ///   - `d_ids`: device `[n_entries]` routed expert IDs (`<= kFetchMaxEntries`).
    ///   - `d_tier_slot_of`: device `[n_experts]` permanent TierPool slot (`>= 0` hit, `-1` miss).
    ///   - `d_tier_blob_ptrs`: device `[n_permanent]` VRAM addresses of resident TierPool blobs.
    ///   - `d_out_entry_ptrs`: device `[n_entries]` output VRAM pointers resolved for EVERY entry (resident TierPool
    ///                         pointer for hits, pulled staging VRAM pointer for misses!).
    bool enqueue_pull(const std::int32_t* d_ids, int n_entries,
                      const std::int32_t* d_tier_slot_of, int permanent_slots,
                      const void* const* d_tier_blob_ptrs,
                      const void** d_out_entry_ptrs,
                      void* stream);

    /// Last measured device-side PCIe pull time in milliseconds (from GPU %globaltimer).
    double last_pull_ms() const noexcept;

    /// Staging VRAM base pointer (for parity verification).
    const void* staging_vram_ptr() const noexcept;

    /// Drain in-flight host polling cleanly and stop worker thread (sets abort_flag first -> 0 deadlocks).
    void shutdown();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Global telemetry accessors for 46-1 & 46-9.
SlabTierPoolStats slab_tierpool_v2_stats() noexcept;
void slab_tierpool_v2_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
