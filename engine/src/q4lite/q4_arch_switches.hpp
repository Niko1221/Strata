// src/q4lite/q4_arch_switches.hpp - Phase 2 modular architecture switches & per-device guards for strata-q4-lite.
//
// Default contract (AGENT-RULES-GPU.md §§1-2):
//   - When STRATA_Q4_ARCH is unset/0 and individual STRATA_Q4_* switches are unset/0, EVERY switch returns false
//     and the unmodified 0.2.29 code path runs unchanged.
//   - STRATA_Q4_ARCH=1 enables the Phase 2 switches (unless an individual switch is explicitly set to 0).
//   - STRATA_Q4_ARCH_EXACT=1 (or <SWITCH>_EXACT=1) selects the exact/lossless tier of each enabled switch.
//   - Per-device checks ensure unsupported GPUs refuse cleanly with no crash and no wrong answers.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite::arch {

inline int env_tri(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return -1;
    if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return 0;
    return 1;
}

inline bool master_on() {
    static const bool on = env_tri("STRATA_Q4_ARCH") == 1 || env_tri("STRATA_Q4_ARCH_EXACT") == 1;
    return on;
}

inline bool master_exact() {
    static const bool ex = env_tri("STRATA_Q4_ARCH_EXACT") == 1 || env_tri("STRATA_EXACT") == 1;
    return ex;
}

inline bool sub_on(const char* name, const char* exact_name) {
    const int e = env_tri(name);
    const int ex = exact_name ? env_tri(exact_name) : -1;
    if (ex == 1) return true;
    if (e >= 0) return e == 1;
    return master_on();
}

inline bool sub_exact(const char* exact_name) {
    const int ex = exact_name ? env_tri(exact_name) : -1;
    if (ex >= 0) return ex == 1;
    return master_exact();
}

inline int cuda_cc_major(int dev) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return 0;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    static std::atomic<int> cached[64];
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj > 0) {
            cached[dev].store(maj, std::memory_order_relaxed);
            v = maj;
        }
    }
    return v;
#endif
}

inline int cuda_cc_minor(int dev) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return 0;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    }
    int mn = 0;
    if (cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 0;
    return mn;
#endif
}

// P1 (sm_89 profile): on compute capability 8.9 (RTX 40 / Ada) the exact tier STRATA_Q4_ARCH_EXACT=1 is the default of strata-q4-lite.
// Only a variable that is not set (or empty) is filled in: an explicit STRATA_Q4_ARCH_EXACT=0 or =1 is kept as the user wrote it.
// Pure decision (no GPU, no environment access) so that it can be tested on any machine.
inline bool sm89_exact_default_applies(int cc_major, int cc_minor, const char* arch_exact_env) {
    if (cc_major != 8 || cc_minor != 9) return false;
    return arch_exact_env == nullptr || arch_exact_env[0] == '\0';
}

// Call once, early in main() (before the first arch:: switch is read: master_on() / master_exact() cache their value).
// Only STRATA_Q4_ARCH_EXACT is set here; STRATA_Q4_MONOMOE(_EXACT) stays explicit opt-in (monomoe_on) and is not touched.
// Returns true when the default was applied.  CUDA only: a HIP build and a machine without a CUDA device do nothing.
inline bool apply_sm89_default(int dev) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 || dev < 0 || dev >= count) return false;
    if (!sm89_exact_default_applies(cuda_cc_major(dev), cuda_cc_minor(dev), std::getenv("STRATA_Q4_ARCH_EXACT"))) return false;
#ifdef _WIN32
    _putenv_s("STRATA_Q4_ARCH_EXACT", "1");
#else
    setenv("STRATA_Q4_ARCH_EXACT", "1", 0);
#endif
    std::fprintf(stderr, "[strata] sm_89 default: STRATA_Q4_ARCH_EXACT=1 (set env to override)\n");
    return true;
#endif
}

// PR 2.2: MonoMoE + Mirage Weight-Major SwapAB MoE decode/verify (M = 1..8).
// Explicitly opt-in (STRATA_Q4_MONOMOE=1 / STRATA_Q4_MONOMOE_EXACT=1): on 188-SM Blackwell (sm_120),
// STRATA_BW_Q4's single-token / small-M kernels remain faster at M=1..4, so STRATA_Q4_ARCH=1 does not
// auto-override them on sm_120 unless STRATA_Q4_MONOMOE is explicitly set.
inline bool monomoe_on(int dev) {
    static const int ex = env_tri("STRATA_Q4_MONOMOE_EXACT");
    static const int sw = env_tri("STRATA_Q4_MONOMOE");
    const bool explicit_on = (ex == 1) || (sw == 1);
    const bool explicit_off = (ex == 0) || (sw == 0);
    if (explicit_off && !explicit_on) return false;
#if defined(STRATA_USE_HIP)
    (void)dev;
    return explicit_on;
#else
    const int maj = cuda_cc_major(dev);
    if (maj < 7) return false;
    return explicit_on;
#endif
}

inline bool monomoe_exact() {
    static const bool ex = sub_exact("STRATA_Q4_MONOMOE_EXACT");
    return ex;
}

// PR 2.4: Unified single-grid multi-codec MoE prefill (400 -> 80 launches/chunk, exact)
inline bool moe_unified_on(int dev) {
    static const bool req = sub_on("STRATA_Q4_MOE_UNIFIED", "STRATA_Q4_MOE_UNIFIED_EXACT");
    if (!req) return false;
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    return cuda_cc_major(dev) >= 8;
#endif
}

// PR 2.4: BF16 4-stream HC residual in prefill (exact mode keeps FP32 I.h)
inline bool hc_bf16_on(int dev) {
    static const bool req = sub_on("STRATA_Q4_HC_BF16", "STRATA_Q4_HC_BF16_EXACT");
    if (!req) return false;
    if (sub_exact("STRATA_Q4_HC_BF16_EXACT")) return false;
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    return cuda_cc_major(dev) >= 8;
#endif
}

// PR 2.4: Lifetime-aliased scratch slab (PLE / GDN / QSA disjoint lifetimes - lossless in both exact & fast)
inline bool scratch_alias_on() {
    static const bool req = sub_on("STRATA_Q4_SCRATCH_ALIAS", "STRATA_Q4_SCRATCH_ALIAS_EXACT");
    return req;
}

// PR 2.4: Fused [12352, 2048] GDN input GEMM + single tail scan + cached device attrs.
// Explicitly opt-in via STRATA_Q4_GDN_FUSE_IN=1 (nz=1 single-grid launch vs split-K nz=2 dense_gemm).
inline bool gdn_fuse_in_on(int dev) {
    static const int ex = env_tri("STRATA_Q4_GDN_FUSE_IN_EXACT");
    static const int sw = env_tri("STRATA_Q4_GDN_FUSE_IN");
    if (ex != 1 && sw != 1) return false;
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    return cuda_cc_major(dev) >= 8;
#endif
}

inline bool gdn_fuse_in_exact() {
    static const bool ex = sub_exact("STRATA_Q4_GDN_FUSE_IN_EXACT");
    return ex;
}

// PR 2.4: Batched ple_gate_bcast_kernel (gridDim.y = N, exact)
inline bool ple_batch_on() {
    static const bool req = sub_on("STRATA_Q4_PLE_BATCH", "STRATA_Q4_PLE_BATCH_EXACT");
    return req;
}

}  // namespace strata::q4lite::arch
