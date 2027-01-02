#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include <string_view>

namespace strata::qwen35 {

inline constexpr int verify_rows = 8;

inline constexpr execution::Backend serve_backend() noexcept {
    return execution::compiled_for(execution::Backend::hip)
        ? execution::Backend::hip
        : execution::Backend::cuda;
}

inline bool batch_mtp_requested(bool cli, const char* env) {
    return cli || (env && std::string_view(env) != "0");
}

// The Qwen3.6 / Ornith runtime always advances all active sessions
// (split_windows = false) inside kVerify = 8.
// - Solo (GEN, sessions == 1): reserves 1 + mtp_depth rows (mandatory_per_writer).
// - Batch (BGEN, sessions in 2..8, --batch-mtp): reserves 1 anchor row per active
//   writer and opportunistically fills up to (kVerify - active) spare rows with
//   proposals in window_mtp(), falling back cleanly to window_plain() at active = 8
//   (opportunistic_spare_rows).
inline execution::ExecutionSchedule serve_plan(
    execution::Backend backend, int sessions, bool has_mtp, int mtp_depth, bool batch_mtp,
    std::optional<memory::KvFormat> kv = std::nullopt) {
    using namespace execution;
    auto fail = [](const char* msg) -> ExecutionSchedule {
        ExecutionSchedule out{};
        out.error = msg;
        return out;
    };
    if (mtp_depth < 0 || mtp_depth >= verify_rows)
        return fail("MTP depth exceeds the verification window");
    if (mtp_depth > 0 && !has_mtp)
        return fail("requested MTP block is missing from the model");
    if (batch_mtp && (sessions < 2 || mtp_depth < 1))
        return fail("batch MTP requires multiple sessions and a positive MTP depth");

    ExecutionCapabilities caps{};
    caps.backend = backend;
    caps.max_sequences = caps.max_decode_rows = verify_rows;
    caps.max_verify_rows = verify_rows;
    caps.split_windows = false;
    caps.kv = kv;
    caps.features.private_state = true;
    caps.features.cancel = true;
    caps.features.sampling = true;
    if (has_mtp) {
        caps.draft = {DrafterKind::mtp, sessions > 1 ? 1 : verify_rows - 1, true, false};
        caps.draft_reservation = (batch_mtp && sessions > 1)
            ? SpeculationReservation::opportunistic_spare_rows
            : SpeculationReservation::mandatory_per_writer;
    }

    ExecutionRequest req{};
    req.backend = backend;
    req.sequences = sessions;
    req.kv = kv;
    req.required.cancel = sessions > 1;
    if (mtp_depth > 0 && (sessions == 1 || batch_mtp)) {
        req.drafter = DrafterKind::mtp;
        // GEN uses the configured depth. BGEN permits up to one proposal per
        // eligible writer in spare verification rows (kVerify - active).
        req.draft_tokens = sessions > 1 ? 1 : mtp_depth;
    }
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, verify_rows);
}

} // namespace strata::qwen35

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
