#pragma once

#include <cstdlib>
#include <string_view>

namespace strata::ds4 {

inline bool route384_enabled(const char* value) {
    if (!value) return false;
    const std::string_view s(value);
    if (s == "true" || s == "TRUE" || s == "True") return true;
    char* end = nullptr;
    const long flag = std::strtol(value, &end, 10);
    return end != value && *end == '\0' && flag != 0;
}

// Routing groups by ID only when every expert has a distinct resident slot.
// Slot counts belong to the lead. Each member supplies its own device table.
template<class Window, class Layer>
inline bool use_route384(bool enabled, int rows, int dim, const Window& window,
                         const Layer& lead, const Layer& member, int lane) {
    return enabled && window.async && rows >= 2 && rows <= 6 && window.nrow == 0 && window.vl == 0 &&
           !lead.mtp && !lead.cpu_only && dim == 5120 && member.n_exp == 384 && member.k_exp == 6 &&
           lead.n_vram == 384 && lead.n_main == 384 && member.vram_tab != nullptr && lane < 0;
}

}  // namespace strata::ds4
