// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>

namespace strata::core {

// Compare the full context budget with the primary card's free memory at load time.
// Use subtraction so even a malformed size cannot wrap the total and appear to fit.
constexpr bool ink_single_gpu_fits(uint64_t free, uint64_t trunk, uint64_t experts,
                                   uint64_t reserve, uint64_t extra_kv) noexcept {
    if (trunk == 0 || experts == 0) return false;
    const uint64_t costs[] = {trunk, experts, reserve, extra_kv};
    for (const uint64_t bytes : costs) {
        if (bytes > free) return false;
        free -= bytes;
    }
    return true;
}

}  // namespace strata::core
