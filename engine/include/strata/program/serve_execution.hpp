#pragma once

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
