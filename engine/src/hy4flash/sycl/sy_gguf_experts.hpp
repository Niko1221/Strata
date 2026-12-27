// SPDX-License-Identifier: MIT
// sy_gguf_experts.hpp - Whole-PC 4-Tier Native GGUF MoE Expert Pool for Hy4.1-Flash on Intel Arc SYCL:
//   Tier 1: Hot VRAM Expert Pool (multi-slab <= 1.4 GiB/slab, Xe2 16-row packed DPAS tiles on bmg-g31/bmg-g21,
//           raw GGUF bytes on Alchemist acm-g10 / spir64, dynamic LRU RAM<->VRAM promotion between steps!)
//   Tier 2: Concurrent CPU Miss Execution (AVX-512 VNNI / AVX2 / scalar via cleanroom strata::quant for
//           IQ2_XXS, IQ3_XXS, Q4_K, Q6_K, Q3_K, Q8_0, BF16 — runs in parallel with GPU VRAM hits!)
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

#ifdef HY4S_IQ_VNNI
// Host only. Caller checks the ISA, the 1,536-wide IQ layout and the Q8_K contract.
void iq_dot_vnni(bool iq2, const uint8_t* w, const uint8_t* act, float* out, int rows, const void* grid);
inline constexpr int IQ_BATCH = 6;
void iq_multi_vnni(bool iq2, const uint8_t* w, const uint8_t* const* act, float* const* out,
                   int rows, const void* grid, int n);
void iq_pack_avx512(bool iq2, const uint8_t* src, uint8_t* dst);
bool iq_q8k_interior(const float* g, const float* u, float lim, float* x, uint16_t* refine);
#endif

struct GgufExpertStats {
    uint64_t vram_hits = 0;
    uint64_t cpu_ram_hits = 0;
    uint64_t cpu_ssd_hits = 0;
    uint64_t promotions = 0;
    uint64_t offloaded = 0;  // Subset of RAM hits computed from a packed copy.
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

    // Initialize 4-tier GGUF expert pool from Shard 1 metadata.
    // vram_budget_gb < 0: auto-size from free GPU VRAM (leaves headroom for KV/scratch/DFly2.1).
    // ram_budget_gb < 0: auto-size from safe OS / cgroup available RAM.
    bool init(const GgufModelInfo& info, int nthreads,
              double vram_budget_gb, double ram_budget_gb,
              size_t vram_reserve_bytes, size_t host_overhead_bytes,
              std::string& err, size_t slab_mb = 1400, bool verify_cache = false);

    bool active() const;
    int vram_slots() const;
    size_t vram_bytes() const;
    size_t ram_bytes() const;
    int ram_experts() const;
    int ssd_experts() const;
    int nthreads() const;
    const char* cpu_isa_name() const;

    // Execute one MoE layer (moe_layer in 0..40 -> model layer 1..41).
    // For decode/verify (T <= 16): runs GPU VRAM hits & CPU misses concurrently and sums into zout_dev!
    // For prefill (T >= 16): runs grouped GPU MoE prefill (direct VRAM hits + streamed misses) into zout_dev!
    void run_layer(int moe_layer, int T,
                   const float* z_dev, const float* z_host,
                   const int32_t* idx_host, const float* w_host,
                   float* zout_dev, float* zout_host_tmp, bool pinned_result = false);

    // Deterministic between-step promotion (call strictly on committed tokens so plain == speculative!).
    int verify_room() const;
    void begin_verify(int rows);
    void commit_adapt(int n_committed, int next_pos, const int* path = nullptr);

    const GgufExpertStats& stats() const;
    void reset_stats();

private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

// Direct single-expert / multi-token cleanroom CPU dot-product helper (also exposed for unit tests & hy4s_cpuexp).
bool gguf_cpu_expert_eval(int gu_fmt, int dn_fmt,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const float* x_in, float* y_out,
                          int dim, int ff, float swiglu_clamp = 10.0f);

}  // namespace hy4s
