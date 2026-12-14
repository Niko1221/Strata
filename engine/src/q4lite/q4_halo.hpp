// src/q4lite/q4_halo.hpp - STRATA_HALO_Q4: the Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151, 40 CUs, integrated)
// switch of strata-q4-lite.  OFF by default: with STRATA_HALO_Q4 unset or 0 every caller keeps the 0.1.75.1 path unchanged.
//
//   STRATA_HALO_Q4=1                         fast form (lossy items allowed; each one is listed in HANDOFF.md)
//   STRATA_HALO_Q4=1 STRATA_HALO_Q4_EXACT=1  exact form (greedy output identical to the switch off)
//   STRATA_HALO_Q4_<SUB>=0|1                 per-feature sub-switches (halo_q4_env_sub), only read while the master switch is on
//
// The card guard is per device: gcnArchName is exactly gfx1151, 40 compute units and hipDeviceAttributeIntegrated == 1.
// Any other card (gfx1100 desktop RDNA3, gfx1201, CUDA, a 32-CU 8050S) refuses with one line on stderr and runs the old
// path.  Header-only, host code; the CUDA build always answers 0.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>   // HIP builds: the hip_compat shim of the same name
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/core/halo_env.hpp"

namespace strata::q4lite {

namespace halo_detail {
// a switch value: the rule shared with strata/core/halo_q4.hpp (halo_env.hpp)
inline bool truthy(const char* e) { return strata::core::halo_env_truthy(e); }
// the environment, read once: -1 off, 1 exact, 2 fast
inline int env_mode() {
    static const int m = [] {
        if (!truthy(std::getenv("STRATA_HALO_Q4"))) return -1;
        return truthy(std::getenv("STRATA_HALO_Q4_EXACT")) ? 1 : 2;
    }();
    return m;
}
// the card guard of one device: true only on a real Strix Halo (gfx1151, 40 CUs, integrated)
inline bool card_ok(int dev) {
    static int st[64] = {};   // 0 unknown, 1 yes, 2 no
    static std::mutex mu;
    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(mu);
    if (st[dev] == 0) {
#if defined(STRATA_USE_HIP)
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess && cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        (void) cudaGetLastError();
        // Windows HIP reports RDNA 3.5 WGPs (20 WGPs = 40 CUs on Radeon 8060S); Linux ROCm reports 40 CUs (8050S is 16 WGPs / 32 CUs).
        const bool ok = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1;
        st[dev] = ok ? 1 : 2;
        if (ok)
            std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 on (%s form) for device %d (%s, %s, %d MPs, integrated)\n", env_mode() == 1 ? "exact" : "fast", dev,
                         p.name, p.gcnArchName, p.multiProcessorCount);
        else
            std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 refused for device %d (%s, %s, %d MPs, integrated %d): it is for the Strix Halo (gfx1151, 20 WGPs / 40 CUs, integrated) only; the standard path runs\n",
                         dev, got ? p.name : "?", got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0, integ);
#else
        st[dev] = 2;
        std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 refused for device %d (a CUDA build): it is for the Strix Halo (gfx1151, 40 CUs, integrated) only; the standard path runs\n", dev);
#endif
    }
    return st[dev] == 1;
}
}  // namespace halo_detail

/// 0 off (the switch unset / 0, or not a Strix Halo), 1 the exact form, 2 the fast form - for device `dev`.
inline int halo_q4_mode(int dev) {
    const int m = halo_detail::env_mode();
    if (m < 0) return 0;
    return halo_detail::card_ok(dev) ? m : 0;
}
/// The same for the current device (cudaGetDevice).
inline int halo_q4_mode() {
    if (halo_detail::env_mode() < 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return halo_q4_mode(dev);
}
inline bool halo_q4_on(int dev) { return halo_q4_mode(dev) != 0; }
inline bool halo_q4_exact(int dev) { return halo_q4_mode(dev) == 1; }
inline bool halo_q4_fast(int dev) { return halo_q4_mode(dev) == 2; }
inline bool halo_q4_on() { return halo_q4_mode() != 0; }
inline bool halo_q4_exact() { return halo_q4_mode() == 1; }
inline bool halo_q4_fast() { return halo_q4_mode() == 2; }

/// A sub-switch of the Halo switch: `name` is the FULL variable name, a string literal ("STRATA_HALO_Q4_PACK"), so that tools/settings_register.py finds
/// the read by the `_env` in this function's name (REVIEW-STRIX M6).  Unset / empty: `dflt`; "0" / "false" / "off" / "no": false; anything else: true.
/// Read on every call (callers keep the result in a static).  Only meaningful while halo_q4_on(): callers must test the master switch first.
inline bool halo_q4_env_sub(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return dflt;
    return halo_detail::truthy(e);
}
/// The integer form of a sub-switch (unset / empty: `dflt`).
inline int halo_q4_env_sub_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e == nullptr || e[0] == '\0') ? dflt : std::atoi(e);
}

}  // namespace strata::q4lite
