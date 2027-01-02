// nc_kquant_policy.hpp - host-side policy for architecture-specific dense K-quant GEMV launches.
#pragma once

#include <cstddef>
#include <cstring>

namespace strata::nemochonk {

inline bool nc_is_gfx90a_arch(const char* arch) {
    if (arch == nullptr) return false;

    constexpr char kBase[] = "gfx90a";
    constexpr std::size_t kBaseLen = sizeof(kBase) - 1;
    if (std::strncmp(arch, kBase, kBaseLen) != 0) return false;
    if (arch[kBaseLen] == '\0') return true;
    if (arch[kBaseLen] != ':') return false;

    const char* feature = arch + kBaseLen + 1;
    while (*feature != '\0') {
        const char* end = std::strchr(feature, ':');
        if (end == nullptr) end = feature + std::strlen(feature);
        if (end == feature || (end[-1] != '+' && end[-1] != '-')) return false;
        for (const char* p = feature; p + 1 < end; ++p) {
            const bool valid = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                               (*p >= '0' && *p <= '9') || *p == '_';
            if (!valid) return false;
        }
        if (*end == '\0') return true;
        feature = end + 1;
    }
    return false;
}

inline bool nc_gfx90a_q6k_r1_wpb2_policy(const char* arch, int M, int N, int K) {
    if (M != 1 || !nc_is_gfx90a_arch(arch)) return false;
    // These are the only production Q6_K shapes with parity and timing evidence for this launch.
    return (K == 3072 && N == 1536) || (K == 1536 && N == 3072);
}

}  // namespace strata::nemochonk
