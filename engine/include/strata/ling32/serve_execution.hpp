#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include <algorithm>

namespace strata::ling32 {

inline constexpr execution::Backend serve_backend() noexcept {
    const auto b = execution::compiled_backend();
    return b == execution::Backend::cpu ? execution::Backend::cuda : b;
}

inline constexpr const char* serve_backend_name() noexcept {
    switch (serve_backend()) {
    case execution::Backend::cuda:  return "cuda";
    case execution::Backend::hip:   return "hip";
    case execution::Backend::metal: return "metal";
    case execution::Backend::sycl:  return "sycl";
    case execution::Backend::cpu:   return "cpu";
    }
    return "unknown";
}

struct CliModeCheck {
    bool ok = true;
    const char* error = nullptr;
    constexpr explicit operator bool() const noexcept { return ok; }
};

// --engine-builder validates either live serving (--serve) or dry-run planning (--plan),
// never combined with each other or with offline batch job modes.
inline constexpr CliModeCheck validate_cli_mode(bool engine_builder, bool serve,
                                                bool plan_only, bool has_offline_jobs) noexcept {
    if (!engine_builder) return {true, nullptr};
    if (has_offline_jobs) {
        return {false, "--engine-builder cannot combine --serve with offline jobs"};
    }
    if (serve && plan_only) {
        return {false, "--engine-builder cannot combine --serve with --plan"};
    }
    if (!serve && !plan_only) {
        return {false, "--engine-builder requires --serve or --plan"};
    }
    return {true, nullptr};
}

// Text verification reserves one target row in every buffer. A zero
// logits limit means a whole chunk. Zero scratch means no separate decode set.
// SV-13 (ling32_serve.hpp:327): picture turns take plain decode because the
// speculative MTP loop does not accept image rows. A single request combining
// vision and MTP fails closed.
inline execution::ExecutionSchedule serve_execution(const execution::ExecutionRequest& req,
                                                     int chunk, int logits, int scratch,
                                                     bool mtp_sidecar, bool vision,
                                                     std::optional<memory::KvFormat> kv = std::nullopt,
                                                     bool grow_kv = false) {
    using namespace execution;
    if (req.required.vision != VisionMode::disabled && req.drafter != DrafterKind::none) {
        ExecutionSchedule fail{};
        fail.error = "vision turns cannot run speculative MTP concurrently";
        return fail;
    }
    ExecutionCapabilities caps{};
    caps.backend = serve_backend();
    caps.max_sequences = caps.max_decode_rows = 1;
    caps.kv = kv;
    caps.features.cancel = true;
    caps.features.resume = true;
    caps.features.sampling = true;
    caps.features.grow_kv = grow_kv;
    if (vision) caps.features.vision = VisionMode::exclusive;
    int rows = chunk;
    if (logits > 0) rows = (std::min)(rows, logits);
    if (scratch > 0) rows = (std::min)(rows, scratch);
    caps.max_verify_rows = rows > 0 ? rows : 0;
    if (mtp_sidecar && rows > 1)
        caps.draft = {DrafterKind::mtp, (std::min)(8, rows - 1), false, true};
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, rows);
}

// Validates both per-turn server modes explicitly: text turns (with optional MTP)
// and exclusive image turns (plain decode, drafter = none when vision is active).
struct ServeModeSchedules {
    execution::ExecutionSchedule text{};
    execution::ExecutionSchedule image{};
    bool vision_requested = false;
    bool vision_drops_mtp = false;

    constexpr explicit operator bool() const noexcept {
        return static_cast<bool>(text) && (!vision_requested || static_cast<bool>(image));
    }
    constexpr const char* error() const noexcept {
        if (!text) return text.error ? text.error : "text execution plan failed";
        if (vision_requested && !image)
            return image.error ? image.error : "vision execution plan failed";
        return nullptr;
    }
};

inline ServeModeSchedules serve_execution_modes(int chunk, int logits, int scratch,
                                                bool mtp_sidecar, int draft_tokens,
                                                bool require_mtp, bool vision_loaded,
                                                bool require_vision,
                                                int requested_sequences = 1,
                                                std::optional<memory::KvFormat> kv = std::nullopt,
                                                bool grow_kv = false) {
    using namespace execution;
    ServeModeSchedules out{};
    out.vision_requested = require_vision;
    out.vision_drops_mtp = require_vision && require_mtp;

    ExecutionRequest text_req{};
    text_req.backend = serve_backend();
    text_req.sequences = requested_sequences;
    text_req.kv = kv;
    text_req.required.grow_kv = grow_kv;
    if (require_mtp) {
        text_req.drafter = DrafterKind::mtp;
        text_req.draft_tokens = draft_tokens;
    }
    out.text = serve_execution(text_req, chunk, logits, scratch, mtp_sidecar, vision_loaded, kv, grow_kv);

    if (require_vision) {
        ExecutionRequest image_req{};
        image_req.backend = serve_backend();
        image_req.sequences = requested_sequences;
        image_req.kv = kv;
        image_req.required.grow_kv = grow_kv;
        image_req.required.vision = VisionMode::exclusive;
        out.image = serve_execution(image_req, chunk, logits, scratch, mtp_sidecar, vision_loaded, kv, grow_kv);
    }
    return out;
}

} // namespace strata::ling32

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
