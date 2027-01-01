#pragma once
// engine/src/glimmer/glimmer_execution.hpp - Self-contained pre-READY serve schedule validation (#12367).
// Validates slot capacity, paged private-state requirements, and vision availability before READY is emitted.

#include <algorithm>
#include <cstdint>

namespace strata::glimmer {

enum class GlimmerBackend : std::uint8_t { cuda, hip, sycl, metal };

inline constexpr const char* glimmer_backend_name(GlimmerBackend backend) noexcept {
    switch (backend) {
    case GlimmerBackend::cuda:  return "cuda";
    case GlimmerBackend::hip:   return "hip";
    case GlimmerBackend::sycl:  return "sycl";
    case GlimmerBackend::metal: return "metal";
    }
    return "cuda";
}

struct ServeSchedule {
    int sequences = 0;
    int decode_rows = 0;
    const char* error = nullptr;

    constexpr bool split() const noexcept { return sequences > decode_rows; }
    constexpr explicit operator bool() const noexcept { return !error && decode_rows > 0; }
};

// The line protocol admits each prompt on its own and advances all live slots together.
// A solo allocation or multi-GPU split cannot back independent multi-slot batching.
inline constexpr ServeSchedule serve_schedule(GlimmerBackend /*backend*/, int requested,
                                              int slots, int gpus, bool paged,
                                              bool vision_loaded, bool require_vision) noexcept {
    const int cap = (std::min)(64, slots);
    if (requested < 1 || requested > cap) {
        return {0, 0, "sequence capacity exceeded"};
    }
    const int rows = (std::min)(requested, cap);
    if (rows < 1) {
        return {0, 0, "insufficient decode rows"};
    }
    const bool private_state = paged && (gpus == 1);
    if (requested > 1 && !private_state) {
        return {0, 0, "independent sequence state required"};
    }
    if (require_vision && !vision_loaded) {
        return {0, 0, "requested image scheduling unavailable"};
    }
    return {requested, rows, nullptr};
}

} // namespace strata::glimmer
