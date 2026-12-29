#pragma once

#include "strata/execution/engine_builder.hpp"
#include <algorithm>
#include "strata/kernels/window_limits.hpp"

namespace strata::program {

// Session memory and the chosen group layout become known after compile_engine.
// Both Flash-Next and Qwen4 use the same verification and batch-window limits.
inline execution::ExecutionSchedule serve_execution(const execution::BuiltExecutionPlan& plan,
                                                    int requested, int allocated, int window_rows,
                                                    bool can_split) {
    using namespace execution;
    ExecutionCapabilities caps{};
    caps.backend = plan.backend;
    caps.max_sequences = (std::min)(allocated, kernels::kBatchMaxSlots);
    caps.max_decode_rows = window_rows;
    caps.split_windows = can_split;
    caps.features.private_state = plan.verification.kernel == Kernel::slot_rows;
    caps.features.cancel = true;
    caps.features.shared_prefix = plan.runtime_policy.admission.allow_clone;
    caps.kv = plan.runtime_policy.kv_format();

    ExecutionRequest req{};
    req.backend = plan.backend;
    req.sequences = requested;
    req.required.cancel = requested > 1;
    req.kv = plan.runtime_policy.memory.kv;
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, plan.verification.rows);
}

} // namespace strata::program
