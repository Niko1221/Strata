// src/q4lite/q4_tree_optin.hpp - Opt-in multi-gen CUDA (Volta sm_70+ / Ampere sm_86 / Ada / Hopper / Blackwell)
// hybrid MTP + confidence-fork + GPU SuffixIndex tree verification switch for strata-q4-lite.
//
// Decoupled from Q4LITE_BW_Q4_ENABLED so stock CUDA 12/13 builds (-DQ4LITE_BW_Q4=OFF) can opt in via
// STRATA_Q4_TREE=1|2..16 or --tree 1|2..16 on Tesla V100 (sm_70), RTX 3090 (sm_86), and newer GPUs.
// OFF by default: when neither STRATA_Q4_TREE nor --tree is enabled, every card runs the stock linear path.
#pragma once

#include "q4_tree_sample.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::q4lite {

namespace tree_optin_detail {

inline bool env_sub_flag(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return dflt;
    return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

inline bool cuda_sm70_plus_ok(int dev) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 64) return false;
    static int cached[64] = {};   // 0 unknown, 1 ok, 2 unsupported
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cached[dev] == 0) {
        int maj = 0, minr = 0;
        const bool ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj >= 7;
        (void)cudaGetLastError();
        cached[dev] = ok ? 1 : 2;
        if (!ok) {
            std::fprintf(stderr, "q4lite: STRATA_Q4_TREE / --tree requires CUDA sm_70+ (device %d is sm_%d%d); running linear verify\n",
                         dev, maj, minr);
        }
    }
    return cached[dev] == 1;
#endif
}

}  // namespace tree_optin_detail

// Raw env width from STRATA_Q4_TREE (0 = off, 2..16 = max tree width).
inline int mtp_tree_env_width() {
    static const int w = parse_q4_tree_width(std::getenv("STRATA_Q4_TREE"));
    return w;
}

// Effective opt-in MTP tree max width on `dev`:
//   cli_width < 0  : fall back to STRATA_Q4_TREE env var (default 0 = off)
//   cli_width == 0 : explicitly disabled via --tree 0
//   cli_width >= 2 : explicitly enabled via --tree N (clamped [2, 16])
// Returns 0 when disabled or when the device does not support sm_70+ tree kernels.
inline int mtp_tree_effective_width(int dev, int cli_width = -1) {
    const int req = (cli_width >= 0) ? (cli_width == 0 ? 0 : std::min(16, std::max(2, cli_width))) : mtp_tree_env_width();
    if (req < 2) return 0;
    return tree_optin_detail::cuda_sm70_plus_ok(dev) ? req : 0;
}

inline bool mtp_tree_optin_on(int dev, int cli_width = -1) {
    return mtp_tree_effective_width(dev, cli_width) >= 2;
}

inline bool mtp_tree_suffix_on() {
    return tree_optin_detail::env_sub_flag("STRATA_Q4_TREE_SUFFIX", true);
}

inline bool mtp_tree_adapt_on() {
    return tree_optin_detail::env_sub_flag("STRATA_Q4_TREE_ADAPT", true);
}

inline bool mtp_tree_beam_on() {
    return tree_optin_detail::env_sub_flag("STRATA_Q4_TREE_BEAM", true);
}

}  // namespace strata::q4lite
