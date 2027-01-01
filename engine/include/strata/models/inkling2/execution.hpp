#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"

#include <optional>
#include <string_view>

namespace strata::models::inkling2 {

// One startup snapshot. The backend can reserve separate state for every
// slot while still requiring prefill to finish before batched speculation.
// Verification rows scale independently of decode writers when DSpark is active.
struct ServeCapabilities {
    std::string_view backend;
    int slots;
    bool prefill_first;
    bool shared_checkpoint;
    bool dspark;
    bool batched_dspark;
    bool sampled_dspark;
    int max_verify_rows = 0;  // 0 derives slots * (1 + max_draft_tokens)
    std::optional<memory::KvFormat> kv = std::nullopt;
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
    caps.kv = facts.kv;
    caps.features.private_state = true;
    caps.features.prefill_sequences = facts.prefill_first ? 1 : facts.slots;
    caps.features.mixed_step = !facts.prefill_first;
    caps.features.cancel = true;
    caps.features.sampling = true;
    caps.features.shared_prefix = facts.shared_checkpoint;
    int derived_verify_rows = facts.slots > 0 ? facts.slots : 0;
    if (facts.dspark) {
        constexpr int kMaxDsparkTokens = 7;
        // The batched step takes greedy rows only. A single request can
        // still use a backend's sampled verifier.
        caps.draft = {DrafterKind::dspark, kMaxDsparkTokens, facts.batched_dspark,
                      facts.slots == 1 && facts.sampled_dspark};
        derived_verify_rows = facts.slots > 0 ? facts.slots * (1 + kMaxDsparkTokens) : 0;
    }
    caps.max_verify_rows = facts.max_verify_rows != 0 ? facts.max_verify_rows : derived_verify_rows;

    return caps;
}

inline execution::ExecutionSchedule serve_schedule(
    const ServeCapabilities& facts, int requested, bool require_draft, int draft_tokens = 1,
    std::optional<memory::KvFormat> requested_kv = std::nullopt) {
    using namespace execution;
    const auto caps = capabilities(facts);
    if (!caps) {
        ExecutionSchedule fail{};
        fail.error = "unknown Inkling backend";
        return fail;
    }
    ExecutionRequest req{};
    req.backend = caps->backend;
    req.sequences = requested;
    req.kv = requested_kv;
    req.required.cancel = true;
    if (require_draft) {
        req.drafter = DrafterKind::dspark;
        req.draft_tokens = draft_tokens;
    }
    const int verify_budget = caps->max_verify_rows > 0 ? caps->max_verify_rows : facts.slots;
    return EngineBuilder{}.with_capabilities(*caps).build_schedule(req, verify_budget);
}

} // namespace strata::models::inkling2

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
