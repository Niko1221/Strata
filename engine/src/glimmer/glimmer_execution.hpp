#pragma once

#include "strata/execution/engine_builder.hpp"
#include <algorithm>

namespace strata::glimmer {

// The line protocol admits each prompt on its own. Its next decode
// advances all live slots. A solo allocation cannot back other slots.
inline execution::ExecutionSchedule serve_schedule(execution::Backend backend, int requested,
                                                    int slots, int gpus, bool paged,
                                                    bool vision_loaded, bool require_vision) {
    using namespace execution;
    ExecutionCapabilities caps{};
    caps.backend = backend;
    caps.max_sequences = caps.max_decode_rows = (std::min)(64, slots);
    caps.features.private_state = paged && gpus == 1;
    caps.features.cancel = true;
    caps.features.vision = vision_loaded ? VisionMode::exclusive : VisionMode::disabled;

    ExecutionRequest req{};
    req.backend = backend;
    req.sequences = requested;
    req.required.cancel = requested > 1;
    if (require_vision) req.required.vision = VisionMode::exclusive;
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, slots);
}

} // namespace strata::glimmer
