// Format the optional geometry fields from an MTP sidecar or the model it was built for.
#pragma once

#include <cstdint>
#include <limits>
#include <string>

namespace strata::core {
inline std::string mtp_geometry_text(int64_t ne, int64_t embd, int64_t ff) {
    const auto value = [](int64_t n) {
        return n > 0 && n != std::numeric_limits<int64_t>::max() ? std::to_string(n) : std::string("unknown");
    };
    return "n_expert=" + value(ne) + ", n_embd=" + value(embd) + ", n_ff=" + value(ff);
}
} // namespace strata::core
