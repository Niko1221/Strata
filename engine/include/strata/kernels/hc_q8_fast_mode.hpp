// Row grouping for the Q8 HC fast-down kernel.
#pragma once

namespace strata::kernels {
constexpr int hc_q8_fast_rows(int requested, int fallback, int lr, int warps) {
    const int rows = requested == 0 ? fallback : requested;
    // The Q8 kernel requires lr % (warps * 4) == 0, so the stock fallback is always valid.
    return (rows == 1 || rows == 2 || rows == 4) && lr % (warps * rows) == 0 ? rows : 4;
}
}  // namespace strata::kernels
