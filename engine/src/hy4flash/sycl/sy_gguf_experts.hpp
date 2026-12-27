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

    // Initialize 4-tier GGUF expert pool from Shard 1 metadata (with optional multi-GPU peer devices).
    // vram_budget_gb < 0: auto-size from free GPU VRAM (leaves headroom for KV/scratch/DFly2.1).
    // ram_budget_gb < 0: auto-size from safe OS / cgroup available RAM.
    bool init(const GgufModelInfo& info, int nthreads,
              double vram_budget_gb, double ram_budget_gb,
              size_t vram_reserve_bytes, size_t host_overhead_bytes,
              std::string& err, size_t slab_mb = 1400,
              const std::vector<int>& peer_devs = {});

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

    // Execute one MoE layer (moe_layer in 0..40 -> model layer 1..41).
    // For decode/verify (T <= 16): runs GPU VRAM hits & CPU misses concurrently and sums into zout_dev!
    // For prefill (T >= 16): runs grouped GPU MoE prefill (direct VRAM hits + streamed misses) into zout_dev!
    void run_layer(int moe_layer, int T,
                   const float* z_dev, const float* z_host,
                   const int32_t* idx_host, const float* w_host,
                   float* zout_dev, float* zout_host_tmp);

    // Deterministic between-step promotion (call strictly on committed tokens so plain == speculative!).
    void commit_adapt(int n_committed, int next_pos);

    const GgufExpertStats& stats() const;
    void reset_stats();

private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

// Direct single-expert / multi-token cleanroom CPU dot-product helpers (also exposed for unit tests & hy4s_cpuexp).
bool gguf_cpu_expert_eval_mixed(int gate_fmt, int up_fmt, int dn_fmt,
                                const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                                const float* x_in, float* y_out,
                                int dim, int ff, float swiglu_clamp = 10.0f);

bool gguf_cpu_expert_eval(int gu_fmt, int dn_fmt,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const float* x_in, float* y_out,
                          int dim, int ff, float swiglu_clamp = 10.0f);

}  // namespace hy4s
