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

inline bool nc_gfx90a_q5k_r3_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 3072 && N == 262144 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q5k_r2_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 3072 && N == 4608 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q5k_r1_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 4096 && N == 3072 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q4k_r3_wpb2_policy(const char* arch, int M, int N, int K) {
    if (M != 1 || K != 3072 || !nc_is_gfx90a_arch(arch)) return false;
    return N == 9216 || N == 12288;
}

inline bool nc_gfx90a_q8_r1_wpb6_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 768 && N == 3072 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_wide_rmsnorm_b1024_policy(const char* arch, int T, int H, int R,
                                                 bool prebaked, bool fused_q8) {
    const bool measured_t = T == 1 || T == 2 || T == 6;
    return measured_t && H == 3072 && R == 3 && prebaked && fused_q8 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_cuda_graph_default_policy(const char* arch) {
    return nc_is_gfx90a_arch(arch);
}

}  // namespace strata::nemochonk
