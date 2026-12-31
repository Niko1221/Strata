// SPDX-License-Identifier: MIT
// sy_gguf_experts.hpp - Whole-PC 4-Tier Native GGUF MoE Expert Pool for Hy4.1-Flash on Intel Arc SYCL:
//   Tier 1: Hot VRAM Expert Pool (multi-slab <= 1.4 GiB/slab, Xe2 16-row packed DPAS tiles on bmg-g31/bmg-g21,
//           raw GGUF bytes on Alchemist acm-g10 / spir64, dynamic LRU RAM<->VRAM promotion between steps!)
//   Tier 2: Concurrent CPU Miss Execution (AVX-512 VNNI / AVX2 / scalar via cleanroom strata::quant for
//           Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, BF16, F16, F32 — runs in parallel with GPU VRAM hits!)
//   Tier 3: Safe Pageable RAM Overflow (respects Windows GlobalMemoryStatusEx & Linux cgroup v1/v2 memory.stat!)
//   Tier 4: SSD Streaming Fallback (direct ReadFile / pread from Shard 1 for cold experts overflowing RAM!)
//   Prefill (T >= 16): Batched GPU grouped prefill GEMM (zero PCIe copy for VRAM hits + double-buffered staging for misses).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sy_common.h"
#include "sy_gguf_loader.h"
#include "sy_l0_copy_engine.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"

namespace hy4s {

struct GgufExpertStats {
    uint64_t vram_hits = 0;
    uint64_t peer_vram_hits = 0;
    uint64_t cpu_ram_hits = 0;
    uint64_t cpu_ssd_hits = 0;
    uint64_t promotions = 0;
    uint64_t ram_prepack_hits = 0;
    uint64_t pingpong_waves = 0;
    uint64_t compact_vram_saved_bytes = 0;
    uint64_t raw_vram_reclaimed_bytes = 0;
    uint64_t raw_ram_reclaimed_bytes = 0;
    uint64_t ce_waves = 0;
    uint64_t ce_ring_slots_submitted = 0;
    uint64_t ce_bytes_transferred = 0;
    uint64_t l_next_ce_prefetch = 0;
    uint64_t l_next_ce_prefetch_experts = 0;
    uint64_t gpu_resident_dec_layers = 0;
    uint64_t async_promo_queued = 0;
    uint64_t async_promo_landed = 0;
    uint64_t prefill_heat_seeded = 0;
    uint64_t prefill_warmup_swaps = 0;
    uint64_t vram_evicts_to_ram = 0;
    uint64_t ram_swaps_from_ssd_promo = 0;
    uint64_t cpu_pool_spin_wakes = 0;
    uint64_t cpu_pool_sleep_wakes = 0;
    uint64_t cpu_row_split_dispatches = 0;
    uint64_t cpu_row_split_chunks = 0;
    uint64_t ssd_read_errors = 0;
    uint64_t layer_major_sweeps = 0;
    uint64_t fused_gu_cpu_experts = 0;
    uint64_t fused_gu_cpu_tokens = 0;
    uint64_t direct_io_batches = 0;
    uint64_t direct_io_bytes = 0;
    uint64_t page_cache_evicted_bytes = 0;
    int full_vram_layers = 0;
    int vasync_layers = 0;
    int usm_pinned_experts = 0;
    uint64_t usm_pinned_bytes = 0;
    uint64_t wddm_evw_waits_avoided = 0;
    uint64_t full_vram_zero_sync_layers_run = 0;
    uint64_t vasync_zero_sync_layers_run = 0;
    double gpu_seconds = 0.0;
    double cpu_seconds = 0.0;
    double ssd_bytes = 0.0;
};

class SyGgufExperts {
public:
    SyGgufExperts();
    ~SyGgufExperts();
    SyGgufExperts(const SyGgufExperts&) = delete;
    SyGgufExperts& operator=(const SyGgufExperts&) = delete;

    // Initialize 4-tier GGUF expert pool from Shard 1 metadata (with optional multi-GPU peer devices & opt-in expert mask).
    // vram_budget_gb < 0: auto-size from free GPU VRAM (leaves headroom for KV/scratch/DFly2.1).
    // ram_budget_gb < 0: auto-size from safe OS / cgroup available RAM.
    bool init(const GgufModelInfo& info, int nthreads,
              double vram_budget_gb, double ram_budget_gb,
              size_t vram_reserve_bytes, size_t host_overhead_bytes,
              std::string& err, size_t slab_mb = 1400,
              const std::vector<int>& peer_devs = {},
              const strata::hy4_flash::ExpertMask* expert_mask = nullptr);

    bool active() const;
    int vram_slots() const;
    int peer_slots() const;
    size_t vram_bytes() const;
    size_t peer_vram_bytes() const;
    std::string peer_describe() const;
    size_t ram_bytes() const;
    int ram_experts() const;
    int ram_prepacked_experts() const;
    int ssd_experts() const;
    int nthreads() const;
    const char* cpu_isa_name() const;
    bool compact_slots_active() const;
    bool pingpong_active() const;
    bool prefill_gpu_only(int moe_layer, int T) const;

    // Wave-B V2/V3 raw-GGUF ESIMD + Level Zero V2 Copy Engine + GPU Routing + Hybrid Packer / vasync queries
    bool layer_raw_v2(int moe_layer) const;
    bool layer_dec_v3(int moe_layer) const;
    bool all_layers_raw_v2() const;
    bool layer_all_vram(int moe_layer) const;
    int raw_v2_layers() const;
    int dec_v3_layers() const;
    int full_vram_layers() const;
    int vasync_layers() const;
    int usm_pinned_experts() const;
    const char* fused_cpu_tier_name() const;
    const char* direct_io_backend_name() const;
    void note_zero_sync_layer(int moe_layer, int T);
    int stream_ring_slots() const;
    l0v2::CopyEngineInfo copy_engine_info() const;
    const l0v2::ExpertPtrTriple* layer_exp_table(int moe_layer) const;
    bool has_peers() const;
    bool expert_mask_active() const;

    // Zero-stall GPU VRAM decode/verify prelaunch (recordable inside SYCL command_graph before evw.wait()!).
    bool can_gpu_prelaunch_vram(int moe_layer, int T) const;
    void launch_gpu_vram_pre(int moe_layer, int T,
                             const int32_t* d_idx, const float* d_w,
                             const float* z_dev, float* zout_gpu_dev);
    void finish_decode_with_prelaunched_vram(int moe_layer, int T,
                                             const float* z_dev, const float* z_host,
                                             const int32_t* idx_host, const float* w_host,
                                             const float* zout_gpu_dev,
                                             float* zout_dev, float* zout_host_tmp);

    // Layer-Major Superchunk MoE sweep across N_sc tokens (reads each RAM/SSD expert ONCE per superchunk!).
    bool run_layer_superchunk(int moe_layer, int N_sc,
                              const int8_t* xq_tok_dev, const float* dx_tok_dev,
                              const int32_t* idx_host, const float* w_host,
                              float* zout_sc_dev);

    // Async L0 V2 Copy Engine prefetch of Layer `next_moe_layer` cold experts overlapping Layer `L`->`L+1` dense attention.
    void prefetch_layer_cold_async(int next_moe_layer);
    void clear_layer_prefetch();

    // Execute one MoE layer (moe_layer in 0..40 -> model layer 1..41).
    // For decode/verify (T <= 16): runs GPU VRAM hits & CPU misses concurrently and sums into zout_dev!
    // For prefill (T >= 16): runs grouped GPU MoE prefill (direct VRAM hits + streamed misses) into zout_dev!
    void run_layer(int moe_layer, int T,
                   const float* z_dev, const float* z_host,
                   const int32_t* idx_host, const float* w_host,
                   float* zout_dev, float* zout_host_tmp);

    // ARCH-12: Seed decaying adaptive heat from prefill routing counts & trigger Turn-1 warm migration.
    void seed_prefill_heat();

    // Deterministic between-step promotion (call strictly on committed tokens so plain == speculative!).
    void commit_adapt(int n_committed, int next_pos);

    // Opt-in --expert-stats-out: export non-decayed lifetime expert routing counts as JSON.
    bool write_expert_stats(const std::string& path, std::string& err) const;

    // I17: SSD read error surfacing (never silently feed corrupt weights!)
    bool has_io_error() const;
    std::string last_io_error() const;
    void clear_io_error();

    const GgufExpertStats& stats() const;
    void reset_stats();

private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

// I4: Pure Card 0 / Peer Card expert storage layout planner guaranteeing storage == dispatch layout!
struct CardExpertLayoutPlan {
    bool card0_raw_v2 = false;
    bool card0_xe2_packed = false;
    bool peer_xe2_packed = false;
    bool layouts_aligned = true;
};

inline CardExpertLayoutPlan plan_card_expert_layout(bool card0_use_xe2, bool has_peers,
                                                    bool raw_v2_supported, bool xe2_packable,
                                                    bool peer_use_xe2 = false) noexcept {
    CardExpertLayoutPlan p{};
    if (!has_peers) {
        p.card0_raw_v2 = card0_use_xe2 && raw_v2_supported;
        p.card0_xe2_packed = card0_use_xe2 && !p.card0_raw_v2 && xe2_packable;
        p.peer_xe2_packed = false;
        p.layouts_aligned = true;
    } else {
        // Multi-GPU path dispatches Stage-1 Xe2-packed grouped prefill & decode waves on Card 0 + Peer(s).
        // Align Card 0 to Xe2-packed (never raw_v2!) so Card 0 storage matches multi-GPU dispatch 100%.
        p.card0_raw_v2 = false;
        p.card0_xe2_packed = card0_use_xe2 && xe2_packable;
        p.peer_xe2_packed = peer_use_xe2 && xe2_packable;
        p.layouts_aligned = !p.card0_raw_v2;
    }
    return p;
}

// I11: Choose clean row-split factor dividing ff/32 and dim/32 evenly when unique miss experts < 2 * nthreads.
inline int choose_cpu_miss_row_splits(int n_unique_experts, int n_threads, int ff, int dim) noexcept {
    if (n_threads <= 1 || n_unique_experts <= 0 || n_unique_experts >= n_threads * 2) return 1;
    if ((ff & 31) != 0 || (dim & 31) != 0) return 1;
    const int ff_blk = ff / 32;
    const int dim_blk = dim / 32;
    const int want = std::max(2, (n_threads * 2 + n_unique_experts - 1) / n_unique_experts);
    constexpr int kCands[5] = {8, 6, 4, 3, 2};
    for (int s : kCands) {
        if (s <= want && (ff_blk % s) == 0 && (dim_blk % s) == 0) return s;
    }
    for (int i = 4; i >= 0; --i) {
        const int s = kCands[i];
        if ((ff_blk % s) == 0 && (dim_blk % s) == 0) return s;
    }
    return 1;
}

// Direct single-expert / multi-token cleanroom CPU dot-product helpers (also exposed for unit tests & hy4s_cpuexp).
bool gguf_cpu_expert_eval_mixed(int gate_fmt, int up_fmt, int dn_fmt,
                                const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                                const float* x_in, float* y_out,
                                int dim, int ff, float swiglu_clamp = 10.0f);

// I11: Row-split fused CPU expert evaluation helper (also exposed for 0-ULP unit testing against whole-expert!).
bool gguf_cpu_expert_eval_row_split(int gate_fmt, int up_fmt, int dn_fmt,
                                    const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                                    const float* x_in, float* y_out,
                                    int dim, int ff, int splits, float swiglu_clamp = 10.0f);

bool gguf_cpu_expert_eval(int gu_fmt, int dn_fmt,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const float* x_in, float* y_out,
                          int dim, int ff, float swiglu_clamp = 10.0f);

}  // namespace hy4s
