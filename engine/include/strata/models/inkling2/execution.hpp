#pragma once

#include "strata/execution/engine_builder.hpp"

#include <optional>
#include <string_view>

namespace strata::models::inkling2 {

// One startup snapshot. The backend can reserve separate state for every
// slot while still requiring prefill to finish before batched speculation.
struct ServeCapabilities {
    std::string_view backend;
    int slots;
    bool prefill_first;
    bool shared_checkpoint;
    bool dspark;
    bool batched_dspark;
    bool sampled_dspark;
};

inline std::optional<execution::ExecutionCapabilities> capabilities(const ServeCapabilities& facts) {
    using namespace execution;
    // Backend names can include the placement (cuda-ls, hip-ep2, etc.).
    const auto name = facts.backend.substr(0, facts.backend.find('-'));
    ExecutionCapabilities caps{};
    if (name == "cuda") caps.backend = Backend::cuda;
    else if (name == "hip") caps.backend = Backend::hip;
    else if (name == "metal") caps.backend = Backend::metal;
    else if (name == "sycl") caps.backend = Backend::sycl;
    else if (name != "cpu") return std::nullopt;

    caps.max_sequences = caps.max_decode_rows = facts.slots;
    caps.features.private_state = true;
    caps.features.prefill_sequences = facts.prefill_first ? 1 : facts.slots;
    caps.features.mixed_step = !facts.prefill_first;
    caps.features.cancel = true;
    caps.features.sampling = true;
    caps.features.shared_prefix = facts.shared_checkpoint;
    if (facts.dspark) {
        // The batched step takes greedy rows only. A single request can
        // still use a backend's sampled verifier.
        caps.draft = {DrafterKind::dspark, 7, facts.batched_dspark,
                      facts.slots == 1 && facts.sampled_dspark};
    }

    return caps;
}

inline execution::ExecutionSchedule serve_schedule(const ServeCapabilities& facts, int requested,
                                                    bool require_draft) {
    using namespace execution;
    const auto caps = capabilities(facts);
    if (!caps) return {0, 0, "unknown Inkling backend"};
    ExecutionRequest req{};
    req.backend = caps->backend;
    req.sequences = requested;
    req.required.cancel = true;
    if (require_draft) {
        req.drafter = DrafterKind::dspark;
        req.draft_tokens = 1;
    }
    return EngineBuilder{}.with_capabilities(*caps).build_schedule(req, facts.slots);
}

} // namespace strata::models::inkling2
