// include/strata/core/r9700_q4_draft.hpp - STRATA_R9700_Q4 drafter switches for main `strata` GGUF engine
// on Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >= 30 GiB discrete VRAM).
//
// OFF by default: when STRATA_R9700_Q4 is unset or 0, every caller runs the stock v0.2.30 path unchanged.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/halo_env.hpp"

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#endif

namespace strata::core {

inline bool r9700_q4_draft_env(const char* name) { return halo_env_truthy(std::getenv(name)); }

inline bool r9700_q4_draft_requested() {
    static const bool r = r9700_q4_draft_env("STRATA_R9700_Q4");
    return r;
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
inline bool r9700_q4_draft_card(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool is_gfx1201 = p.gcnArchName[0] != '\0' && std::strstr(p.gcnArchName, "gfx1201") != nullptr;
    const bool cu_ok = (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
    const bool vram_ok = static_cast<uint64_t>(p.totalGlobalMem) >= (30ULL << 30);
    return is_gfx1201 && cu_ok && vram_ok && (p.integrated == 0);
}
#endif

/// True iff STRATA_R9700_Q4=1 AND every visible HIP device is a Radeon AI PRO R9700 (gfx1201, >=30 GiB, 64 CUs/32 WGPs, discrete).
inline bool r9700_q4_draft_active() {
    static const bool on = [] {
        if (!r9700_q4_draft_requested()) return false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: no HIP device\n");
            return false;
        }
        for (int d = 0; d < n && d < 64; ++d) {
            if (!r9700_q4_draft_card(d)) {
                cudaDeviceProp p{};
                const bool got = cudaGetDeviceProperties(&p, d) == cudaSuccess;
                if (!got) (void)cudaGetLastError();
                std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: device %d (%s, %d MPs, %.1f GiB, %s) "
                                     "is not a Radeon AI PRO R9700 (gfx1201, 64 CUs/32 WGPs, >=30 GiB discrete)\n",
                             d, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                             got ? static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0) : 0.0,
                             got && p.integrated ? "integrated" : "discrete");
                return false;
            }
        }
        return true;
#else
        std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: not a HIP build\n");
        return false;
#endif
    }();
    return on;
}

inline bool r9700_q4_draft_exact() {
    static const bool e = r9700_q4_draft_active() && r9700_q4_draft_env("STRATA_R9700_Q4_EXACT");
    return e;
}

inline bool r9700_q4_draft_part(const char* name, bool def_on = true) {
    if (!r9700_q4_draft_active()) return false;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_on;
    return halo_env_truthy(v);
}

}  // namespace strata::core
