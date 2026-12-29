// include/strata/core/xtx_q4.hpp - the RX 7900 XTX (gfx1100, 96 CUs) Qwen4-35B-A3B switch of the `strata` GGUF engine (Engine A).
//
//   STRATA_XTX_Q4=1   the q4_lite Q4_OPT paths (strata/core/q4_opt.hpp) on an RX 7900 XTX, the fused 256 x 8 router + resident plan included.
//                     Off by default.  STRATA_Q4_OPT=0 still switches every Q4_OPT path off.
//
// The switch takes effect on any active HIP device that is an RX 7900 XTX (gcnArchName gfx1100, 96 CUs / 48 WGPs,
// wave32, discrete, 22-26 GiB).  Checks the active device rather than every visible device so a co-resident Ryzen
// integrated GPU does not refuse STRATA_XTX_Q4=1 (#9054).  Header-only; cached per device at first use.
#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>   // the HIP build's compat header (include/strata/hip_compat)
#endif

namespace strata::core {

/// Was the switch asked for (STRATA_XTX_Q4=1)?  Says nothing about the card.
inline bool xtx_q4_requested() {
    static const bool r = [] {
        const char* v = std::getenv("STRATA_XTX_Q4");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return r;
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
/// Is this device an RX 7900 XTX?  Pure query, no message.
inline bool xtx_q4_props_match(const cudaDeviceProp& p) {
    const char* arch = p.gcnArchName;
    const bool gfx1100 = std::strncmp(arch, "gfx1100", 7) == 0 && (arch[7] == '\0' || arch[7] == ':');
    // Linux ROCm reports 96 CUs; a runtime that counts WGPs reports 48.
    const bool cus = p.multiProcessorCount == 96 || p.multiProcessorCount == 48;
    const unsigned long long mem = (unsigned long long) p.totalGlobalMem;
    return gfx1100 && cus && p.warpSize == 32 && p.integrated == 0 && mem >= (22ull << 30) && mem <= (26ull << 30);
}
#endif

/// The switch is on AND device `dev` is an RX 7900 XTX.  Cached per device so an unused integrated GPU visible
/// alongside the discrete RX 7900 XTX does not refuse STRATA_XTX_Q4=1 (#9054).
inline bool xtx_q4_active(int dev) {
    if (!xtx_q4_requested()) return false;
    if (dev < 0 || dev >= 64) return false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    static std::atomic<int> cache[64]{};   // 0 = unchecked, 1 = matched, 2 = refused
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    const bool ok = got && xtx_q4_props_match(p);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (ok) {
            std::fprintf(stderr, "strata: STRATA_XTX_Q4=1: device %d RX 7900 XTX (gfx1100, %d CUs) matched, Q4_OPT paths on\n",
                         dev, p.multiProcessorCount);
        } else if (!got) {
            std::fprintf(stderr, "strata: STRATA_XTX_Q4=1 refused: device %d's properties could not be read; the engine runs without it\n", dev);
        } else {
            std::fprintf(stderr, "strata: STRATA_XTX_Q4=1 refused: device %d (%s, %s, %d CUs, %.1f GiB, %s) is not an RX 7900 XTX (gfx1100, 96 CUs, "
                                 "24 GiB, discrete); the engine runs without it\n",
                         dev, p.name, p.gcnArchName, p.multiProcessorCount, (double) p.totalGlobalMem / (double) (1ull << 30),
                         p.integrated ? "integrated" : "discrete");
        }
    }
    return ok;
#else
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "strata: STRATA_XTX_Q4=1 refused: not a HIP (gfx1100) build; the engine runs without it\n");
    }
    return false;
#endif
}

/// The switch is on AND the current active HIP device is an RX 7900 XTX.
inline bool xtx_q4_active() {
    if (!xtx_q4_requested()) return false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr, "strata: STRATA_XTX_Q4=1 refused: no active HIP device; the engine runs without it\n");
        }
        return false;
    }
    return xtx_q4_active(dev);
#else
    return xtx_q4_active(0);
#endif
}

}  // namespace strata::core
