#pragma once

namespace strata::operations {
struct PrefillSchedule {
    bool routed_whole_stage = false;
    bool gdn_inline_double_stage = false;
    constexpr bool any() const noexcept {
        return routed_whole_stage || gdn_inline_double_stage;
    }
};
}
