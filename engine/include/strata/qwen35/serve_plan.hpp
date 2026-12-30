#pragma once

#include "strata/execution/engine_builder.hpp"
#include <string_view>

namespace strata::qwen35 {

inline constexpr int verify_rows = 8;

inline bool batch_mtp_requested(bool cli, const char* env) {
    return cli || (env && std::string_view(env) != "0");
}

// One forward advances every occupied session. A batched MTP proposal
// uses a spare row only when one is available. Eight sessions remain legal
// because a later step with an idle slot can still verify a proposal.
inline execution::ExecutionSchedule serve_plan(execution::Backend backend, int sessions,
                                               bool has_mtp, int mtp_depth, bool batch_mtp) {
    using namespace execution;
    if (mtp_depth < 0 || mtp_depth >= verify_rows)
        return {0, 0, "MTP depth exceeds the verification window"};
    if (mtp_depth > 0 && !has_mtp)
        return {0, 0, "requested MTP block is missing from the model"};
    if (batch_mtp && (sessions < 2 || mtp_depth < 1))
        return {0, 0, "batch MTP requires multiple sessions and a positive MTP depth"};

    ExecutionCapabilities caps{};
    caps.backend = backend;
    caps.max_sequences = caps.max_decode_rows = verify_rows;
    caps.features.private_state = true;
    caps.features.cancel = true;
    caps.features.sampling = true;
    if (has_mtp)
        caps.draft = {DrafterKind::mtp, sessions > 1 ? 1 : verify_rows - 1, true, false};

    ExecutionRequest req{};
    req.backend = backend;
    req.sequences = sessions;
    req.required.cancel = sessions > 1;
    if (mtp_depth > 0 && (sessions == 1 || batch_mtp)) {
        req.drafter = DrafterKind::mtp;
        // GEN uses the configured depth. BGEN offers one proposal per
        // eligible session only when --batch-mtp is enabled.
        req.draft_tokens = sessions > 1 ? 1 : mtp_depth;
    }
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, verify_rows);
}

} // namespace strata::qwen35
