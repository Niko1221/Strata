// src/comm/split_dflash2.hpp - pipeline layer-split DFlash2 tap forwarding planner (STRATA_SPLIT_DFLASH2, off by default).
//
// In --layer-split mode, DFlash2 (~539 MB packed / ~405 MB Q4_0, taps [19, 23, 27, 31, 35] on Qwen4-35B-A3B) runs on the
// final pipeline stage GPU (the head card). Any tap activations produced on earlier stage(s) (8 KiB/row/tap at n_embd=2048
// FP32, i.e. 32 KiB per tap across a 4-row window) are forwarded asynchronously into the head card's DFlash2 landing buffer
// right when the earlier stage completes its boundary handoff, overlapping the copy with the later stage(s)' compute rather
// than waiting until the final stage finishes.
//
// Header-only, plain C++20, no GPU dependency: mirrors strata/core/tap_plan.hpp so host tests verify every split geometry
// (Qwen4 L=40 block-input taps [19,23,27,31,35], Flash-Next L=48 output taps [5,15,25,35,45], 2..8 stages).
#pragma once

#include "strata/core/tap_plan.hpp"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::comm::split_dflash2 {

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SPLIT_DFLASH2");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

struct StageTapPlan {
    int stage = 0;
    int lb = 0;
    int le = 0;
    int slot0 = 0;
    std::vector<int> tap_layers;
    bool forwards_to_head = false;
    int64_t bytes_per_row = 0;   // tap_layers.size() * n_embd * sizeof(float)
};

struct PipelineTapPlan {
    int n_stages = 1;
    int head_stage = 0;
    int total_taps = 0;
    int forwarded_taps = 0;
    int64_t forwarded_bytes_per_row = 0;
    int64_t boundary_bytes_per_row = 0;   // 4-stream HC residual at stage boundary: 4 * n_embd * sizeof(float)
    std::vector<StageTapPlan> stages;
};

/// Build the per-stage DFlash2 tap forwarding plan for a layer split defined by `split_at` (first layer of stages 1..S-1).
inline PipelineTapPlan plan_pipeline_taps(const std::vector<int64_t>& split_at, int n_layers, int n_embd,
                                          const std::vector<int>& requested_taps, bool block_input, int n_streams = 4) {
    PipelineTapPlan p;
    p.n_stages = (int) split_at.size() + 1;
    p.head_stage = p.n_stages - 1;
    const auto style = block_input ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
    p.total_taps = strata::core::tap_plan::total(requested_taps, n_layers);
    p.boundary_bytes_per_row = (int64_t) n_streams * (int64_t) n_embd * (int64_t) sizeof(float);
    p.stages.resize((size_t) p.n_stages);

    for (int k = 0; k < p.n_stages; ++k) {
        StageTapPlan& s = p.stages[(size_t) k];
        s.stage = k;
        s.lb = k == 0 ? 0 : (int) split_at[(size_t) k - 1];
        s.le = k + 1 < p.n_stages ? (int) split_at[(size_t) k] : n_layers;
        s.slot0 = strata::core::tap_plan::slot0(requested_taps, style, s.lb, n_layers);
        s.tap_layers = strata::core::tap_plan::stage_layers(requested_taps, style, s.lb, s.le, n_layers);
        s.bytes_per_row = (int64_t) s.tap_layers.size() * (int64_t) n_embd * (int64_t) sizeof(float);
        s.forwards_to_head = (k < p.head_stage) && !s.tap_layers.empty();
        if (s.forwards_to_head) {
            p.forwarded_taps += (int) s.tap_layers.size();
            p.forwarded_bytes_per_row += s.bytes_per_row;
        }
    }
    return p;
}

/// Whether an earlier stage verifier should eagerly enqueue its async tap copy to the head stage's landing buffer right
/// when it hands off boundary activations to the next stage (overlapping PCIe tap forwarding with the head stage's compute).
inline bool eager_forward_eligible(bool split_df2_on, int stage_dev, int landing_dev, int stage_taps, bool is_batch_rec) {
    return split_df2_on && stage_taps > 0 && stage_dev != landing_dev && !is_batch_rec;
}

}  // namespace strata::comm::split_dflash2
