#pragma once

namespace strata::operations {
struct PrefillSchedule {
    bool routed_whole_stage = false;
    bool gdn_inline_double_stage = false;
    bool routed_queue = false;
    bool gdn_inline = false;
    bool int8_staged = false;
    constexpr bool any() const noexcept {
        return routed_whole_stage || gdn_inline_double_stage || routed_queue || gdn_inline || int8_staged;
    }
};
}
