#pragma once

#include "provider.hpp"
#include <cerrno>
#include <string>
#include <utility>
#include <vector>
#include "strata/core/defaults_026.hpp"
#include <cstdlib>
#include "strata/core/emulate.hpp"
#include "strata/core/volta_forever.hpp"

namespace strata::cuda_provider {

// Call once at the engine boundary with the process's original values, before
// legacy defaults mutate the environment. The resulting values own no strings.
struct StartupPolicy {
    Compatibility compatibility;
    int mode_override;
    bool malformed = false;

    constexpr ProviderPolicy for_device(int default_mode, Tier ceiling) const noexcept {
        return resolve_policy({mode_override, default_mode, ceiling});
    }
};

inline int parse_expert_mode(const char* text) noexcept {
    if (!text || *text < '0' || *text > '9') return -1;
    char* end = nullptr;
    const int saved = errno;
    errno = 0;
    const long mode = std::strtol(text, &end, 10);
    const bool valid = !errno && end != text && *end == '\0' && mode >= 0 && mode <= 8;
    errno = saved;
    return valid ? static_cast<int>(mode) : -1;
}

inline StartupPolicy parse_startup(const char* emulate_cc, const char* expert_mode,
                                   const char* force_proxy, const char* preload,
                                   const char* proxy_version, const char* proxy_env) {
    const int parsed = parse_expert_mode(expert_mode);
    return {{core::volta_forever_active_from(force_proxy, preload, proxy_version, proxy_env),
             parse_emulated_cc(emulate_cc)}, parsed, expert_mode && parsed < 0};
}

// The caller freezes user overrides before per-card defaults populate the environment.
inline StartupPolicy read_startup() {
    return parse_startup(
        std::getenv("STRATA_EMULATE_CC"), std::getenv("STRATA_EXP_MODE"),
        std::getenv("STRATA_VOLTA_FOREVER"), std::getenv("LD_PRELOAD"),
        core::volta_forever_version_str(), std::getenv("VOLTA_FOREVER"));
}

using DefaultsTable = std::vector<std::pair<std::string, std::string>>;

// Freeze explicit values and the actual homogeneous-device table together,
// before apply_nv_defaults fills variables for existing engine components.
inline ExpertDefaults read_expert_defaults(StartupPolicy original, const DefaultsTable& table) {
    ExpertDefaults d;
    d.requested = original.mode_override;
    d.malformed = original.malformed;
    bool volta_table = false;
    for (const auto& item : table) {
        if (item.first == "STRATA_EXP_MODE") d.table = parse_expert_mode(item.second.c_str());
        if (item.first == "STRATA_SM70_TABLE") volta_table = item.second != "0";
    }
    auto enabled = [](const char* name, bool fallback) {
        const char* raw = std::getenv(name);
        return raw ? std::atoi(raw) != 0 : fallback;
    };
    d.p100 = enabled("STRATA_SM60_TABLE", true);
    d.p40 = enabled("STRATA_SM61_TABLE", true);
    d.volta = enabled("STRATA_SM70_TABLE", volta_table);
    d.turing = enabled("STRATA_SM75_EXP", enabled("STRATA_SM75_PERF", true));
    d.gb10 = enabled("STRATA_SM121_PERF", true) && !strata::qwen_defaults_026();
    const char* nt = std::getenv("STRATA_GU_NT512");
    d.nt512 = nt && *nt ? int(*nt != '0') : -1;
    // Explicit requests for paths outside the prepared K-quant subset retain the original launcher.
    for (auto key : {"STRATA_GROUPED_V1", "STRATA_MOE_W64_TC", "STRATA_EXPERT_V2K", "STRATA_EXPDEC",
                     "STRATA_EXPERT_NIBBLE", "STRATA_NO_SUB16_GU", "STRATA_OLD_IQ_MMVQ", "STRATA_DOWN_WS",
                     "STRATA_KQ_SPLIT", "STRATA_GU_SWIGLU", "STRATA_NIB_GU_PROTO", "STRATA_IQ3_SH9"})
        if (enabled(key, false)) d.legacy_routes = true;
    d.nvfp4_dec_sm120 = enabled("STRATA_NVFP4_DEC_SM120", false);
    return d;
}

} // namespace strata::cuda_provider
