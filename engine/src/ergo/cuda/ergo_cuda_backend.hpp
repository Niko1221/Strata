// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_cuda_backend.hpp - 12 GB VRAM-bounded CUDA streaming engine interface for Amazon Ergo.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../ergo_config.hpp"
#include "../ergo_weight_store.hpp"

namespace strata::ergo {

struct ErgoCudaTelemetry {
    std::string device_name;
    int         sm_major              = 0;
    int         sm_minor              = 0;
    uint64_t    device_total_bytes    = 0;
    uint64_t    vram_budget_bytes     = 0;
    uint64_t    vram_allocated_bytes  = 0;
    uint64_t    vram_measured_used    = 0;  // Actual cudaMemGetInfo delta + baseline
    uint64_t    vram_cache_hits       = 0;
    uint64_t    vram_cache_misses     = 0;
    int         vram_expert_slots     = 0;
    double      last_step_ms          = 0.0;
};

class ErgoCudaEngine {
public:
    ErgoCudaEngine();
    ~ErgoCudaEngine();

    ErgoCudaEngine(const ErgoCudaEngine&) = delete;
    ErgoCudaEngine& operator=(const ErgoCudaEngine&) = delete;

    bool init(ErgoWeightStore* store, const ErgoRuntimeOpts& opts, std::string& err);
    bool forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err, bool skip_head = false, int* pick = nullptr, float* score = nullptr);
    void reset_kv();

    const ErgoVramPlan& plan() const noexcept;
    ErgoCudaTelemetry telemetry() const noexcept;

    // Allocates the FULL 1.1T Amazon Ergo VRAM layout (H=8192, L=64, E=256, K=8, V=262144)
    // within `opts.vram_budget_mib`, executes real CUDA kernels for full-size dense + MoE +
    // SWA/Global attention + chunked 262K LM head, and verifies actual peak VRAM <= budget.
    static bool run_full_scale_vram_benchmark(const ErgoConfig& cfg,
                                              const ErgoRuntimeOpts& opts,
                                              ErgoCudaTelemetry& out_tel,
                                              std::string& report,
                                              std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::ergo
