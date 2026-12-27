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

constexpr int kRoute384Dim = 5120;
enum class Route384 { fallback, resident, mixed };

// The lead owns the slot counts. Each member has its own table. A streamed window
// can acquire more device pointers after routing and must group after the fetch.
template<class Window, class Layer>
inline Route384 route384_mode(bool enabled, int rows, int dim, const Window& window,
                               const Layer& lead, const Layer& member, int stream_lane) {
    if (!enabled || !window.async || rows < 2 || rows > 6 || window.nrow != 0 || window.vl != 0 ||
        lead.mtp || lead.cpu_only || dim != kRoute384Dim || member.n_exp != 384 || member.k_exp != 6 ||
        member.vram_tab == nullptr || stream_lane >= 0) return Route384::fallback;
    return lead.n_vram == 384 && lead.n_main == 384 ? Route384::resident : Route384::mixed;
}

}  // namespace strata::ds4
