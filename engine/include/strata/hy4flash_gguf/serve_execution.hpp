#pragma once

#include "strata/execution/engine_builder.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

namespace strata::hy4_flash {

// This loop serves a single GEN at a time. Conversation cache entries
// are snapshots, not additional active sessions.
inline execution::ExecutionSchedule serve_execution(const ServeState& state,
                                                    const execution::ExecutionRequest& request) {
    using execution::DrafterKind;
    execution::ExecutionCapabilities caps{};
    caps.backend = execution::Backend::cuda;
    caps.max_sequences = caps.max_decode_rows = 1;
    caps.features.cancel = true;
    caps.features.sampling = true;
    if (!state.vision_shard.empty()) caps.features.vision = execution::VisionMode::exclusive;
    if (state.mtp) {
        caps.draft = {DrafterKind::mtp, state.draft_tokens, false, false};
    } else if (state.dfly && (state.dfly_model || state.enable_suffix)) {
        caps.draft = {state.dfly_model ? DrafterKind::dfly2 : DrafterKind::suffix,
                      state.dfly_k_max, false, true};
    }
    return execution::EngineBuilder{}.with_capabilities(caps).build_schedule(request, 1);
}

} // namespace strata::hy4_flash
