// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/r9700_q4.hpp - Per-device Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=30 GiB discrete)
// switch for the main `strata` GGUF engine.
//
//   STRATA_R9700_Q4=1         R9700 (gfx1201) speed paths. Off by default.
//   STRATA_R9700_Q4_EXACT=1   Exact/lossless mode (100% bit-identical greedy output vs switch off).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#endif

namespace strata::core {

constexpr uint64_t kR9700GiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kR9700MinVramBytes = 30ULL * kR9700GiB;

inline bool r9700_q4_env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline bool r9700_q4_env_sub(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return r9700_q4_env_truthy(v);
}

inline int r9700_q4_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return std::atoi(v);
}

namespace r9700_detail {

inline int env_mode() {
    static const int m = []() -> int {
        const bool req = r9700_q4_env_truthy(std::getenv("STRATA_R9700_Q4"));
        const bool ex  = r9700_q4_env_truthy(std::getenv("STRATA_R9700_Q4_EXACT"));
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
    static std::atomic<int> cache[64]{};
    int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool ok = got && is_gfx1201(p.gcnArchName) && p.integrated == 0 &&
                    static_cast<uint64_t>(p.totalGlobalMem) >= kR9700MinVramBytes &&
                    (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (!ok) {
            std::fprintf(stderr,
                         "strata: STRATA_R9700_Q4 refused on device %d (%s, %d CUs, %.1f GiB, %s): "
                         "requires discrete Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=30 GiB)\n",
                         dev, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / static_cast<double>(kR9700GiB) : 0.0,
                         got && p.integrated ? "integrated" : "discrete");
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "strata: STRATA_R9700_Q4 refused on non-HIP build (device %d); running stock path\n", dev);
    }
    return false;
#endif
}

}  // namespace r9700_detail

inline int r9700_q4_mode(int dev) {
    const int m = r9700_detail::env_mode();
    if (m < 0) return 0;
    return r9700_detail::card_ok(dev) ? m : 0;
}

inline int r9700_q4_mode() {
    if (r9700_detail::env_mode() < 0) return 0;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return r9700_q4_mode(dev);
#else
    return r9700_q4_mode(0);
#endif
}

inline bool r9700_q4_active(int dev) { return r9700_q4_mode(dev) != 0; }
inline bool r9700_q4_active()        { return r9700_q4_mode() != 0; }
inline bool r9700_q4_exact(int dev)  { return r9700_q4_mode(dev) == 1; }
inline bool r9700_q4_exact()         { return r9700_q4_mode() == 1; }

inline bool r9700_q4_wmma_sub(const char* name) {
    if (!r9700_q4_active()) return false;
    const char* v = std::getenv(name);
    if (v && v[0]) return r9700_q4_env_truthy(v);
    return !r9700_q4_exact();
}
inline bool r9700_q4_dense_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_DENSE_WMMA");
    return v && r9700_q4_active();
}
inline bool r9700_q4_sh_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_SH_WMMA");
    return v && r9700_q4_active();
}
inline bool r9700_q4_bf16_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_BF16_WMMA");
    return v && r9700_q4_active();
}
inline bool r9700_q4_router_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_ROUTER_WMMA");
    return v && r9700_q4_active();
}
inline bool r9700_q4_gdn_ab_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_GDN_AB_WMMA");
    return v && r9700_q4_active();
}
inline bool r9700_q4_hc_wmma() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_HC_WMMA");
    return v && r9700_q4_active();
}
inline int r9700_q4_dense_wmma_min_t() {
    static const int v = [] {
        int m = r9700_q4_env_int("STRATA_R9700_Q4_DENSE_WMMA_MIN_T", 4);
        return m < 1 ? 1 : m;
    }();
    return v;
}
inline bool r9700_q4_hc_wide() {
    static const int env = []() -> int {
        const char* v = std::getenv("STRATA_R9700_Q4_HC_WIDE");
        if (!v || !v[0]) return -1;
        return r9700_q4_env_truthy(v) ? 1 : 0;
    }();
    if (!r9700_q4_active()) return false;
    if (env >= 0) return env != 0;
    return !r9700_q4_exact();
}
inline bool r9700_q4_moe_wmma() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_MOE_WMMA", false);
    return v && r9700_q4_active();
}
inline int r9700_q4_moe_wmma_min_e() {
    static const int v = [] {
        int m = r9700_q4_env_int("STRATA_R9700_Q4_MOE_WMMA_MIN_E", 32);
        return m < 1 ? 1 : m;
    }();
    return v;
}
inline int r9700_q4_hc_wide_min_t() {
    static const int v = [] {
        int m = r9700_q4_env_int("STRATA_R9700_Q4_HC_WIDE_MIN_T", 9);
        return m < 1 ? 1 : m;
    }();
    return v;
}
inline bool r9700_q4_bf16_cols16() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_BF16_COLS16", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_attn_wmma() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_WMMA", false);
    return v && r9700_q4_active() && !r9700_q4_exact();
}

inline bool r9700_q4_tree_exact() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_TREE_EXACT", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_hc_r97() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_HC_R97", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_mmvq_wide() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_MMVQ_WIDE", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_q6p_r97() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_Q6P_R97", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_bf16_rows() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_BF16_ROWS", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_qsa_fuse_gate() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_QSA_FUSE_GATE", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_attn_c128() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_C128", false);
    return v && r9700_q4_active();
}
inline bool r9700_q4_hc_fp16x2() {
    static const bool v = r9700_q4_wmma_sub("STRATA_R9700_Q4_HC_FP16X2");
    return v && r9700_q4_active();
}
inline bool r9700_q4_sh_fuse_swiglu() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_SH_FUSE_SWIGLU", false);
    return v && r9700_q4_active();
}
inline bool r9700_q4_gdn_fuse_q8() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_GDN_FUSE_Q8", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_qsa_scores_thread() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_QSA_SCORES_THREAD", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_mmvq_lds() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_MMVQ_LDS", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_moe_lds8() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_MOE_LDS8", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_mmvq_grp() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_MMVQ_GRP", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_bf16_lds() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_BF16_LDS", true);
    return v && r9700_q4_active();
}
inline bool r9700_q4_dense_exact_wmma() {
    static const bool v = r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_EXACT_WMMA", true);
    return v && r9700_q4_active();
}

}  // namespace strata::core
