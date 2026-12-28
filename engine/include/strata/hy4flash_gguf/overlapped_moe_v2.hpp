// Cleanroom C10: Zero-Doorbell Device-Scheduled W=1..8 Partial-VRAM Overlap (`OverlappedMoe v2`).
//
// Eliminates per-layer host sync doorbells during partial-VRAM speculative verification (`W = 1..8`):
//   1. GPU `ov2_classify_publish_k` classifies all `W * top_k` routed experts directly on GPU against
//      `device_slot_of[n_expert]`, builds the Tier-0 resident `VerifyDedupPlan` immediately, deduplicates
//      missing experts in SMEM, splits them into PCIe H2D misses vs CPU worker misses via `pcie_cut`,
//      and publishes a single mapped-memory ticket (`epoch`, `.release.sys`).
//   2. ZERO host wait before Tier-0 GPU compute: GPU immediately launches `verify_dedup_v2` on ALL
//      VRAM-resident experts while the background host DMA/CPU service concurrently streams the H2D
//      miss experts into staging VRAM slots on a dedicated copy stream AND computes tail misses on CPU!
//   3. GPU drains `h2d_ready` -> runs exact `verify_dedup_v2` on staged slots (same `sb += 4` reduction
//      tree = 0-ULP vs 100%-resident `verify_dedup_v2`!), drains `cpu_ready` -> scatters CPU parts,
//      and completes layer with `0` deadlocks, `0` races, `0 B` spills, and 100% CUDA Graph safety!
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "own/verify_dedup_v2.cuh"

namespace strata::hy4_flash::own {

constexpr int kOv2MaxTokens  = 8;
constexpr int kOv2MaxTopK    = 16;
constexpr int kOv2MaxEntries = kOv2MaxTokens * kOv2MaxTopK;  // 128
constexpr int kOv2MaxMisses  = kOv2MaxEntries;               // upper bound on unique misses in one layer
constexpr int kOv2MaxStage   = 64;                           // staging VRAM slots per ring slot

/// Cache-line-aligned mapped host/device ticket for one layer (zero doorbell: GPU writes request &
/// never waits before launching Tier-0 VRAM hits!).
struct alignas(64) Ov2LayerTicket {
    volatile std::uint64_t request_epoch = 0;    ///< GPU publishes monotonic epoch after filling miss list
    volatile std::uint64_t h2d_ready_epoch = 0;  ///< Host publishes after async H2D DMA of stage misses finishes
    volatile std::uint64_t cpu_ready_epoch = 0;  ///< Host publishes after CPU worker miss rows finish
    volatile std::uint64_t gpu_done_epoch = 0;   ///< GPU publishes after staging slots are safe to reuse
    volatile std::uint32_t abort_flag = 0;       ///< Set on shutdown/error to prevent any spin deadlock

    std::int32_t n_tok = 0;
    std::int32_t top_k = 0;
    std::int32_t all_hit = 0;                    ///< 1 => zero misses; host & GPU skip H2D/CPU waits completely!
    std::int32_t n_h2d_unique = 0;               ///< Unique missing experts to H2D-stage into [0..n_h2d_unique)
    std::int32_t n_cpu_unique = 0;               ///< Unique missing experts for CPU workers
    std::int32_t h2d_expert_ids[kOv2MaxStage] = {};
    std::int32_t cpu_expert_ids[kOv2MaxMisses] = {};
    std::uint32_t cpu_entry_mask[kOv2MaxTokens] = {}; ///< Bitmask of (token, rank) entries computed by CPU
    std::int32_t cpu_entry_expert[kOv2MaxEntries] = {}; ///< Routed expert ID per CPU entry (-1 if not CPU)

    volatile unsigned long long stall_cycles_h2d = 0;
    volatile unsigned long long stall_cycles_cpu = 0;
};

/// Host-side callback executing CPU-assigned missing experts for a layer.
/// Must write FP32 `[dim]` rows into `cpu_parts_host + entry * dim` for every entry whose
/// `ticket.cpu_entry_mask[t] & (1u << r)` bit is set.
using Ov2CpuMissFn = std::function<void(int layer, const Ov2LayerTicket& ticket,
                                        const float* x_host, float* cpu_parts_host, int dim)>;

/// Per-layer weight & tier descriptors for `OverlappedMoeV2`.
struct Ov2LayerDesc {
    int gate_type = 0;
    int up_type   = 0;
    int down_type = 0;
    /// Tier-0 permanent VRAM resident expert slab (`permanent_slots` experts).
    const void* vram_gate = nullptr;
    const void* vram_up   = nullptr;
    const void* vram_down = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
    /// Host pinned RAM backing for ALL `n_experts` (used by async H2D DMA copy stream for misses).
    const void* host_gate = nullptr;
    const void* host_up   = nullptr;
    const void* host_down = nullptr;
    /// Device array `[n_experts]`: permanent VRAM slot in `[0, permanent_slots)` or `-1` if miss.
    const std::int32_t* device_slot_of = nullptr;
    int n_experts = 512;
    int permanent_slots = 0;
};

/// Configuration for `OverlappedMoeV2`.
struct Ov2Config {
    int n_layers = 1;
    int dim = 1536;
    int ff = 1536;
    int max_tokens = kOv2MaxTokens;
    int top_k = kOv2MaxTopK;
    int stage_slots = 32;            ///< Staging VRAM slots per layer (<= kOv2MaxStage)
    int h2d_max_unique = 24;         ///< Max unique misses routed to PCIe H2D (rest go to CPU workers!)
    float swiglu_clamp = 10.0f;
    std::size_t max_gate_stride = 0;
    std::size_t max_up_stride   = 0;
    std::size_t max_down_stride = 0;
};

/// Zero-env feature telemetry & dispatch proof counters for C10.
struct OverlappedMoeV2Stats {
    std::uint64_t layers_launched = 0;
    std::uint64_t all_hit_fast_layers = 0;
    std::uint64_t overlap_layers = 0;
    std::uint64_t zero_doorbell_tier0_layers = 0;
    std::uint64_t h2d_unique_experts = 0;
    std::uint64_t cpu_unique_experts = 0;
    std::uint64_t gpu_stall_cycles_h2d = 0;
    std::uint64_t gpu_stall_cycles_cpu = 0;
};

/// Persistent, CUDA-Graph-capturable zero-doorbell overlapped MoE coordinator for `W = 1..8`.
class OverlappedMoeV2 {
public:
    OverlappedMoeV2() = default;
    ~OverlappedMoeV2();

    OverlappedMoeV2(const OverlappedMoeV2&) = delete;
    OverlappedMoeV2& operator=(const OverlappedMoeV2&) = delete;

    /// Allocate staging VRAM, mapped zero-copy tickets, dedicated H2D copy stream, and start background worker.
    bool init(const Ov2Config& cfg, const Ov2LayerDesc* layers, Ov2CpuMissFn cpu_fn, std::string& err);

    /// Dynamically tune H2D-vs-CPU unique-miss split (e.g., from `PcieModel` bandwidth / stall telemetry).
    void set_h2d_cut(int h2d_max_unique) noexcept;

    /// Enqueue one layer's overlapped MoE execution on `compute_stream` (100% CUDA Graph capturable, 0 host syncs!).
    ///   - `x_fp32`: device `[n_tok, dim]` FP32 input
    ///   - `ids`: device `[n_tok * top_k]` routed expert IDs
    ///   - `rw`: device `[n_tok * top_k]` router weights
    ///   - `shared_opt`: optional device `[n_tok, dim]` shared expert output
    ///   - `parts_out`: device `[n_tok * top_k, dim]` FP32 per-entry expert outputs (0-ULP vs verify_dedup_v2!)
    ///   - `latent_out`: optional device `[n_tok, dim]` combined output (if non-null, calls exact `moe_combine_multi`)
    bool enqueue_layer(int layer, const float* x_fp32, const std::int32_t* ids,
                       const float* rw, const float* shared_opt,
                       int n_tok, float* parts_out, float* latent_out,
                       void* compute_stream);

    /// Wait for background host worker to finish all in-flight tickets cleanly (e.g. before shutdown/stats read).
    void drain_host();

    /// Cleanly stop background worker (signals abort_flag first so no GPU kernel can ever deadlock) and free buffers.
    void shutdown();

    /// Read live stall & dispatch counters from mapped tickets into `OverlappedMoeV2Stats`.
    OverlappedMoeV2Stats snapshot_stats() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Global module telemetry accessors.
OverlappedMoeV2Stats overlapped_moe_v2_stats() noexcept;
void overlapped_moe_v2_stats_reset() noexcept;
void overlapped_moe_v2_record_tier0_layer(std::uint64_t delta = 1) noexcept;

}  // namespace strata::hy4_flash::own
