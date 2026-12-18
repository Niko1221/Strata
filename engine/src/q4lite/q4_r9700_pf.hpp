// src/q4lite/q4_r9700_pf.hpp - Radeon AI PRO R9700 (gfx1201, discrete, >= 30 GiB VRAM, 64 CUs / 32 WGPs)
// prefill optimization master switch & sub-switches (off by default):
//   STRATA_R9700_Q4=1                       fast form (still tested for 100% greedy parity)
//   STRATA_R9700_Q4=1 STRATA_R9700_Q4_EXACT=1   exact form (0-ULP / bit-exact greedy vs switch off)
//   STRATA_R9700_Q4_PF_<SUB>=0|1            per-feature prefill sub-switches
//
// Any other GPU (16 GB RX 9070, gfx1100, gfx1151, CUDA, etc.) refuses cleanly with one stderr line and runs stock.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/core/halo_env.hpp"

namespace strata::q4lite {

namespace r9700_pf_detail {

inline bool truthy(const char* e) { return strata::core::halo_env_truthy(e); }

// -1 off, 1 exact, 2 fast
inline int env_mode() {
    static const int m = [] {
        if (!truthy(std::getenv("STRATA_R9700_Q4"))) return -1;
        return truthy(std::getenv("STRATA_R9700_Q4_EXACT")) ? 1 : 2;
    }();
    return m;
}

inline bool is_gfx1201(const char* arch) {
    if (!arch) return false;
    return std::strncmp(arch, "gfx1201", 7) == 0 && (arch[7] == '\0' || arch[7] == ':');
}

inline bool card_ok(int dev) {
    static int st[64] = {};   // 0 unknown, 1 yes, 2 no
    static std::mutex mu;
    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(mu);
    if (st[dev] == 0) {
#if defined(STRATA_USE_HIP)
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        (void) cudaGetLastError();
        // Linux ROCm reports 64 CUs; Windows HIP reports 32 WGPs. Require discrete >= 30 GiB VRAM so 16 GB RX 9070 is excluded.
        const bool ok = got && is_gfx1201(p.gcnArchName) && integ == 0 &&
                        (p.multiProcessorCount == 64 || p.multiProcessorCount == 32) &&
                        p.totalGlobalMem >= (30ull << 30);
        st[dev] = ok ? 1 : 2;
        if (ok) {
            std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 prefill on (%s form) for device %d (%s, %s, %d MPs, %.1f GiB)\n",
                         env_mode() == 1 ? "exact" : "fast", dev, p.name, p.gcnArchName, p.multiProcessorCount,
                         static_cast<double>(p.totalGlobalMem) / 1073741824.0);
        } else {
            std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 prefill refused for device %d (%s, %s, %d MPs, %.1f GiB, integrated %d): "
                                 "requires discrete Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=30 GiB); stock path runs\n",
                         dev, got ? p.name : "?", got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / 1073741824.0 : 0.0, integ);
        }
#else
        st[dev] = 2;
        std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 prefill refused for device %d (CUDA build); stock path runs\n", dev);
#endif
    }
    return st[dev] == 1;
}

}  // namespace r9700_pf_detail

inline int r9700_pf_mode(int dev) {
    const int m = r9700_pf_detail::env_mode();
    if (m < 0) return 0;
    return r9700_pf_detail::card_ok(dev) ? m : 0;
}

inline int r9700_pf_mode() {
    if (r9700_pf_detail::env_mode() < 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return r9700_pf_mode(dev);
}

inline bool r9700_pf_on(int dev) { return r9700_pf_mode(dev) != 0; }
inline bool r9700_pf_exact(int dev) { return r9700_pf_mode(dev) == 1; }
inline bool r9700_pf_fast(int dev) { return r9700_pf_mode(dev) == 2; }
inline bool r9700_pf_on() { return r9700_pf_mode() != 0; }
inline bool r9700_pf_exact() { return r9700_pf_mode() == 1; }
inline bool r9700_pf_fast() { return r9700_pf_mode() == 2; }

inline bool r9700_pf_env_sub(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return dflt;
    return r9700_pf_detail::truthy(e);
}

inline int r9700_pf_env_sub_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e == nullptr || e[0] == '\0') ? dflt : std::atoi(e);
}

}  // namespace strata::q4lite
