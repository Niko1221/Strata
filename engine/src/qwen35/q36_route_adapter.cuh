#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q36route {

enum class Mode { Default, Fused, Int8, Grouped };

inline Mode requested_mode_from_env(const char* value) {
    if (value == nullptr) return Mode::Default;
    if (std::strcmp(value, "fused") == 0) return Mode::Fused;
    if (std::strcmp(value, "int8") == 0) return Mode::Int8;
    if (std::strcmp(value, "grouped") == 0) return Mode::Grouped;
    if (std::strcmp(value, "default") == 0) return Mode::Default;
    std::fprintf(stderr, "strata-q36: route selector %s is not a Stage 1 mode; default kept\n", value);
    return Mode::Default;
}

inline uint64_t fused_mask_from_env() {
    const char* value = std::getenv("STRATA_Q36_ROUTE_FUSED_MASK");
    if (value == nullptr || value[0] == '\0') return ~uint64_t(0);
    char* end = nullptr;
    const uint64_t mask = std::strtoull(value, &end, 16);
    if (end == value || *end != '\0' || value[0] == '-') {
        std::fprintf(stderr, "strata-q36: некорректный STRATA_Q36_ROUTE_FUSED_MASK=%s; включены все слои\n", value);
        return ~uint64_t(0);
    }
    return mask;
}

inline bool trace_enabled() {
    const char* value = std::getenv("STRATA_Q36_ROUTE_TRACE");
    return value && value[0] == '1';
}

inline Mode select_mode(Mode requested, bool use_mmq, bool supported) {
    if (requested == Mode::Default) return Mode::Default;
    if (!use_mmq && supported) return requested;
    std::fprintf(stderr, "strata-q36: route selector fallback: one or more states do not support the requested mode; default kept\n");
    return Mode::Default;
}

inline const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::Fused: return "fused";
        case Mode::Int8: return "int8";
        case Mode::Grouped: return "grouped";
        case Mode::Default:
        default: return "default";
    }
}

enum class PromptRoute { Fused, Int8, Grouped };

struct PromptRouteContext {
    Mode mode;
    size_t layer;
    uint64_t fused_mask;
    bool p4_on;
    bool fused_ready;
    bool i8_ready;
    int64_t entries;
    int experts;
    int i8_few;
};

struct PromptRouteSupport {
    bool fused;
    bool i8;
    bool i8_chunk;
    bool i8_prompt;
};

inline PromptRoute select_prompt_route(const PromptRouteContext&, const PromptRouteSupport& support) {
    if (support.fused) return PromptRoute::Fused;
    if (support.i8) return PromptRoute::Int8;
    return PromptRoute::Grouped;
}

}  // namespace q36route
