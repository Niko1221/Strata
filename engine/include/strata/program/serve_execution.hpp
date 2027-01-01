#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/core/layer.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/program/batch_window_planner.hpp"

#include <algorithm>
#include <string_view>

namespace strata::program {

// The planner replaces the stock window only on a single stage.
inline int serve_window_rows(execution::Backend backend, int stock, int compiled, bool planner, int configured) {
    if (!planner) return stock;
    const int rows = batch_window_planner::effective_window_cap(compiled, configured);
    // Metal's stock limit reflects the active kernel, even with the planner on.
    return backend == execution::Backend::metal ? (std::min)(rows, stock) : rows;
}

// The allocation distinguishes packed formats that share a policy storage tag.
inline std::string_view serve_kv(execution::Backend backend, const core::QsaState* state, bool fp8) {
    if (backend == execution::Backend::metal) return "int8";
    if (!state) return {};
    if (state->kv_hybrid) return "k8v4";
    if (state->kv_q4) return "q4_0";
    if (state->kv_int8) return fp8 ? "fp8" : "int8";
    if (state->storage == memory::KvFormat::Bf16) return "bf16";
    if (state->storage == memory::KvFormat::Fp16) return "fp16";
    return {};
}

// Under EngineBuilder, an explicit multi-group pipeline request must never silently collapse to 1 group.
inline bool serve_batch_groups_allowed(bool engine_builder, bool explicit_groups,
                                       int batch_groups, int batch_slots, bool multi_stage) {
    if (!engine_builder || !explicit_groups) return true;
    if (batch_groups < 1) return false;
    if (batch_groups == 1) return true;
    return multi_stage && batch_slots > 0 && (batch_slots % batch_groups) == 0;
}

// Explicit split-window eligibility used by serve_execution().
inline bool serve_can_split_windows(bool batch_mtp, bool batch_df2, int batch_groups,
                                    bool planner, bool waves) {
    return batch_mtp || batch_df2 || batch_groups > 1 || planner || waves;
}

// Checkpoint III: OOM window shrink in batch DFlash2 may trim opportunistic draft rows,
// but under EngineBuilder it must never reduce the window below the approved decode row budget.
inline bool serve_df2_shrink_allowed(bool engine_builder, int next_win_cap,
                                     int min_decode_rows, int planned_decode_rows) {
    if (next_win_cap < 1) return false;
    if (!engine_builder) return true;
    const int floor_rows = (std::max)(1, (std::max)(min_decode_rows, planned_decode_rows));
    return next_win_cap >= floor_rows;
}

// Session memory and the chosen group layout become known after compile_engine.
// Both Flash-Next and Qwen4 use the same verification and batch-window limits.
inline execution::ExecutionSchedule serve_execution(execution::BuiltExecutionPlan& plan,
                                                    int requested, int allocated, int window_rows,
                                                    bool can_split, std::string_view requested_kv,
                                                    std::string_view actual_kv, int min_decode_rows = 1) {
    using namespace execution;
    ExecutionCapabilities caps{};
    caps.backend = plan.backend;
    caps.max_sequences = (std::min)(allocated, kernels::kBatchMaxSlots);
    caps.max_decode_rows = window_rows;
    caps.split_windows = can_split;
    caps.features.private_state = plan.verification.kernel == Kernel::slot_rows;
    caps.features.cancel = true;
    caps.features.shared_prefix = plan.runtime_policy.admission.allow_clone;
    if (actual_kv.empty() || requested_kv != actual_kv)
        return {0, 0, "requested KV format differs from the allocated cache"};
    caps.kv = memory::kv_format(actual_kv);
    if (caps.kv && caps.kv != plan.runtime_policy.kv_format())
        return {0, 0, "prepared KV format differs from the allocated cache"};

    ExecutionRequest req{};
    req.backend = plan.backend;
    req.sequences = requested;
    req.min_decode_rows = min_decode_rows;
    req.required.cancel = requested > 1;
    if (caps.kv) req.kv = plan.runtime_policy.memory.kv;
    const auto schedule = EngineBuilder{}.with_capabilities(caps).build_schedule(req, plan.verification.rows);
    if (schedule) {
        // Publish fitted decode limits together. Verification also accommodates
        // speculative token rows and retains its independent capacity.
        plan.execution = schedule;
        plan.effective_window_rows = schedule.decode_rows;
    }
    return schedule;
}

} // namespace strata::program

#pragma pop_macro("max")
#pragma pop_macro("min")
