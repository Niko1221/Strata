#pragma once

#include <cstdint>

namespace strata::core {

/// Repeated core passes in a looped verify window can run after an earlier pass evicted a resident expert via
/// STRATA_ADAPT_FETCH while hits_.d_res still holds the window-start snapshot. Returning null makes
/// doorbell_publish_res copy the activation rows unconditionally instead of trusting the stale table.
inline const int32_t* doorbell_res_ptr(const int32_t* d_res_layer, bool loop_on, int pass, bool fetch_admit_active) {
    return loop_on && pass > 0 && fetch_admit_active ? nullptr : d_res_layer;
}

}  // namespace strata::core
