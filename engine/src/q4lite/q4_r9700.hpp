// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_r9700.hpp - Per-device Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=30 GiB discrete)
// guard and granular sub-switches for strata-q4-lite.
//
//   STRATA_R9700_Q4=1         R9700 (gfx1201) speed paths. Off by default.
//   STRATA_R9700_Q4_EXACT=1   Exact/lossless mode (100% bit-identical greedy output vs switch off).
//                             (Note: all target-pass math in default STRATA_R9700_Q4=1 is also lossless.)
//
// Strictly refuses any card other than discrete gfx1201 with >= 30 GiB VRAM and 64 CUs (Linux) or 32 WGPs (Windows).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite::r9700 {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMinVramBytes = 30ULL * kGiB;

inline bool env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline bool env_sub(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return env_truthy(v);
}

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return std::atoi(v);
}

namespace detail {

// -1 = off, 1 = exact, 2 = fast (both lossless on target verifier)
inline int env_mode() {
    static const int m = []() -> int {
        const bool req = env_truthy(std::getenv("STRATA_R9700_Q4"));
        const bool ex  = env_truthy(std::getenv("STRATA_R9700_Q4_EXACT"));
        if (!req && !ex) return -1;
        return ex ? 1 : 2;
    }();
    return m;
}

inline bool is_gfx1201(const char* gcn) {
    if (!gcn) return false;
    if (std::strncmp(gcn, "gfx1201", 7) != 0) return false;
    const char c = gcn[7];
    return c == '\0' || c == ':' || c == '-';
}

inline bool card_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};   // 0 = unknown, 1 = ok, 2 = refused
    int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool ok = got && is_gfx1201(p.gcnArchName) && p.integrated == 0 &&
                    static_cast<uint64_t>(p.totalGlobalMem) >= kMinVramBytes &&
                    (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (!ok) {
            std::fprintf(stderr,
                         "strata-q4-lite: STRATA_R9700_Q4 refused on device %d (%s, %d CUs, %.1f GiB, %s): "
                         "requires discrete Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=30 GiB)\n",
                         dev, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / static_cast<double>(kGiB) : 0.0,
                         got && p.integrated ? "integrated" : "discrete");
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "strata-q4-lite: STRATA_R9700_Q4 refused on non-HIP build (device %d); running stock path\n", dev);
    }
    return false;
#endif
}

}  // namespace detail

inline int mode(int dev) {
    const int m = detail::env_mode();
    if (m < 0) return 0;
    return detail::card_ok(dev) ? m : 0;
}

inline int mode() {
    if (detail::env_mode() < 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return mode(dev);
}

inline bool enabled(int dev) { return mode(dev) != 0; }
inline bool enabled()        { return mode() != 0; }
inline bool exact_mode(int dev) { return mode(dev) == 1; }
inline bool exact_mode()        { return mode() == 1; }

// ---- Granular sub-switches (all gated behind enabled(dev)) ----
inline bool win_tc_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_WIN_TC", true);
    return v;
}

inline int win_tc_min_n(int dev) {
    if (!win_tc_on(dev)) return 9999;
    static const int v = std::clamp(env_int("STRATA_R9700_Q4_WIN_TC_MIN_N", 6), 2, 16);
    return v;
}

inline int moe_tc_min_n(int dev) {
    if (!win_tc_on(dev)) return 9999;
    static const int v = std::clamp(env_int("STRATA_R9700_Q4_MOE_TC_MIN_N", 12), 2, 32);
    return v;
}

inline int win_grp_min_n(int dev) {
    if (!enabled(dev)) return 0;
    static const int v = env_int("STRATA_R9700_Q4_WIN_GRP", 0);
    return v;
}

inline int win_ns(int dev) {
    if (!enabled(dev)) return 2;
    const int def = 2;   // 2-slice INT8 (16-bit precision) in both exact & default mode for 100% identical greedy output
    static const int v_env = env_int("STRATA_R9700_Q4_WIN_NS", 0);
    if (v_env >= 1 && v_env <= 3) return exact_mode(dev) ? std::max(2, v_env) : v_env;
    return def;
}

inline bool vhead_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_VHEAD", true);
    return v;
}

inline bool vhead_forced(int dev) {
    if (!vhead_on(dev)) return false;
    const char* e = std::getenv("STRATA_R9700_Q4_VHEAD");
    return e && e[0] && env_truthy(e);
}

inline bool gdn_split_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_GDN_SPLIT", false);
    return v;
}

inline bool qsa_256k_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_QSA_256K", true);
    return v;
}

inline bool qsa_batch_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_QSA_BATCH", true);
    return v;
}

inline bool tree16_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_TREE16", true);
    return v;
}

inline bool graph_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_GRAPH", true);
    return v;
}

inline bool one_stream_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_ONE_STREAM", true);
    return v;
}

inline bool pack_s8_on(int dev) {
    if (!enabled(dev)) return false;
    static const bool v = env_sub("STRATA_R9700_Q4_PACK_S8", false);
    return v;
}

}  // namespace strata::q4lite::r9700
