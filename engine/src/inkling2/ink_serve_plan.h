#pragma once
// engine/src/inkling2/ink_serve_plan.h - Pre-admission serve capacity and explicit draft validation (#12366).
// MIT License - Copyright (c) 2026 Strata contributors

#include <algorithm>
#include <string_view>

namespace ink2 {

struct ServeCapabilities {
    std::string_view backend;
    int slots = 0;
    bool prefill_first = false;
    bool shared_checkpoint = false;
    bool dspark = false;
    bool batched_dspark = false;
    bool sampled_dspark = false;
};

struct ServePlan {
    int sequences = 0;
    int decode_rows = 0;
    const char* error = nullptr;

    constexpr explicit operator bool() const noexcept { return error == nullptr && decode_rows > 0; }
};

inline bool known_inkling_backend(std::string_view backend) noexcept {
    const auto name = backend.substr(0, backend.find('-'));
    return name == "cuda" || name == "hip" || name == "metal" || name == "sycl" || name == "cpu";
}

// Resolve requested slot count and explicit draft requirement against backend capacity before slot admission.
// Never relaxes requested capacity or required drafting silently.
inline ServePlan resolve_serve_plan(const ServeCapabilities& facts, int requested, bool require_draft) noexcept {
    if (!known_inkling_backend(facts.backend)) return {0, 0, "unknown Inkling backend"};
    if (requested < 1 || facts.slots < 1 || requested > facts.slots) {
        return {0, 0, "sequence capacity exceeded"};
    }
    if (require_draft) {
        if (!facts.dspark) return {0, 0, "draft kind or length unavailable"};
        if (requested > 1 && !facts.batched_dspark) return {0, 0, "batched drafting unavailable"};
    }
    const int rows = std::min(requested, facts.slots);
    return {requested, rows, nullptr};
}

}  // namespace ink2
