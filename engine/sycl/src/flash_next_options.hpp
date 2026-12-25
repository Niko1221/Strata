#pragma once

#include "bmg_prefill_options.hpp"
#include "strata/core/geometry.hpp"
#include <cstddef>
#include <cstdlib>
#include <cstring>

// Keep the existing controls independent. The device, layout and size
// checks belong at the operation that owns the buffers.
namespace strata::flash_next {
inline constexpr bool geometry = [] {
    constexpr const auto& g = core::kCompiledGeometry;
    return g.n_layers == 48 && g.n_embd == 2560 && g.n_ff == 640 && g.hc == 4 &&
           g.hc_lr == 320 && g.n_expert == 512 && g.n_expert_used == 10;
}();

inline bool stream_topk() {
    static const bool use = !std::getenv("STRATA_TOPK_OLD") &&
        bmg::env_tri("STRATA_TOPK_STREAM") != bmg::Mode::Disabled &&
        !std::getenv("STRATA_TOPK_CAPACITY_GUARD") && !std::getenv("STRATA_TOPK_ACTIVE_ANY") &&
        !std::getenv("STRATA_QSA_TOPK_SCAN");
    return geometry && use;
}

inline bool stream_verify() {
    static const bool use = !std::getenv("STRATA_QSA_SCORES_TRANSPOSED") &&
        !std::getenv("STRATA_SCORES_MULTI") && !std::getenv("STRATA_QSA_EARLY_EXIT");
    return stream_topk() && use;
}

inline bool expert_pair() {
    static const char* value = std::getenv("STRATA_SYCL_F16_EXPERT_PAIR");
    return value && value[0] == '1';
}

inline bool group_short(int64_t rows) {
    return geometry && rows >= 2048 && rows < 4096 && !expert_pair() && bmg::experts_enabled() &&
           bmg::window_mode() != bmg::Mode::Disabled;
}
} // namespace strata::flash_next
