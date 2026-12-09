// strata/core/nv8211.hpp - which NVIDIA cards take the speed parts of the community NVIDIA work (PR #8211, merged for 0.1.76)
// (REVIEW-NV 2026-12-07, findings B2 and M4, and the RTX PRO 6000 / RTX 5090 / sm_86 / sm_89 0-ULP verification gates).
//
// Rule: verified CUDA architectures (sm_120 MeasuredDesktop: RTX PRO 6000 Blackwell / RTX 5090 / RTX 5080; sm_86 Ampere; sm_89 Ada)
// take the bit-exact Tier-1 #8211 defaults when STRATA_PERF_DEFAULTS is unset or non-"0" (default ON) and STRATA_DEFAULTS != 026.
// Setting STRATA_PERF_DEFAULTS=0 (or STRATA_DEFAULTS=026, STRATA_NV8211=0, or STRATA_SM*_PERF=0) reverts cleanly to the legacy
// origin/main opt-in behavior. Other architectures (sm_60, sm_70, sm_75, sm_80, sm_90, sm_121) and unmeasured sm_120 SKUs stay opt-in.
// The parts that round differently in any case (the Ozaki 3xFP16 QSA scorer STRATA_SELECT_F16=3, the q4 HC-Q8 down / cluster up read
// STRATA_HC_Q8_Q4, prompt attention v3 STRATA_QSA_PA_V3) have their own switches and do not ask this header.
//
// Switches (a "0" on STRATA_NV8211 or the architecture's STRATA_SM*_PERF always keeps that architecture off):
//   STRATA_PERF_DEFAULTS=0     disables the new default-on Tier-1 behavior and reverts to origin/main legacy defaults
//   STRATA_NV8211=1            every NVIDIA card, whatever its architecture or SKU ("0": none, whatever else is set)
//   STRATA_SM120_PERF=1        compute capability 12.0, the measured desktop SKUs only (the way Engine B's q4lite/q4_bw.hpp matches a card: name,
//                              SM count, memory, no "Laptop" / "Mobile"): RTX PRO 6000 Blackwell (176-192 SMs, 80+ GiB), RTX 5090 (168-172 SMs,
//                              28-36 GiB), RTX 5080 (82-86 SMs, 14-18 GiB)
//   STRATA_SM120_5070=1        the desktop RTX 5070 12 GB (46-50 SMs, 11-13 GiB)
//   STRATA_SM120_UNMEASURED=1  any other 12.0 card (RTX 50 laptops, RTX 5070 Ti, 5060 / 5060 Ti, RTX PRO 4000-5000)
//   STRATA_SM121_PERF=1        12.1 (GB10, DGX Spark; opt-in)
//   STRATA_SM89_PERF=1         8.9 (RTX 40 / Ada)
//   STRATA_SM86_PERF=1         8.6 (RTX 30 / RTX A-series)
//   STRATA_SM70_PERF=1         7.0 (Volta; opt-in, a V100 4K prompt was 4.8% slower with them, review S6)
//   STRATA_SM60_PERF=1         6.0 / 6.1 (Pascal; opt-in)
// Other architectures (7.5, 8.0, 9.0 ...) only with STRATA_NV8211=1.
// A HIP, SYCL or Metal build (a gfx12 card reports 12.0 too) never takes them.
#pragma once

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm120_series.hpp"

#include <cstdlib>
#include <cstring>

namespace strata {

enum class Sm120Sku : int { NotSm120 = 0, MeasuredDesktop = 1, Rtx5070Desktop = 2, Unmeasured = 3 };

inline bool nv8211_icontains(const char* hay, const char* needle) {
    if (hay == nullptr || needle == nullptr || needle[0] == '\0') return false;
    const size_t n = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        for (; i < n && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
            if (a != b) break;
        }
        if (i == n) return true;
    }
    return false;
}

/// The SKU class of a card: `major`/`minor` raw (cudaDeviceProp), `name` cudaDeviceProp::name, `sms` multiProcessorCount, `total_bytes` totalGlobalMem.
inline Sm120Sku sm120_sku(int major, int minor, const char* name, int sms, double total_bytes, bool integrated) {
    if (!is_sm120(major, minor)) return Sm120Sku::NotSm120;
    if (integrated || name == nullptr || nv8211_icontains(name, "Laptop") || nv8211_icontains(name, "Mobile")) return Sm120Sku::Unmeasured;
    const double gib = total_bytes / 1073741824.0;
    if (nv8211_icontains(name, "PRO 6000") && sms >= 176 && sms <= 192 && gib >= 80.0) return Sm120Sku::MeasuredDesktop;
    if (nv8211_icontains(name, "5090") && sms >= 168 && sms <= 172 && gib >= 28.0 && gib <= 36.0) return Sm120Sku::MeasuredDesktop;
    if (nv8211_icontains(name, "5080") && sms >= 82 && sms <= 86 && gib >= 14.0 && gib <= 18.0) return Sm120Sku::MeasuredDesktop;
    if (nv8211_icontains(name, "5070") && !nv8211_icontains(name, "5070 Ti") && sms >= 46 && sms <= 50 && gib >= 11.0 && gib <= 13.0)
        return Sm120Sku::Rtx5070Desktop;
    return Sm120Sku::Unmeasured;
}

inline int nv8211_env_tri(const char* v) {   // -1 unset / empty, 0 off, 1 on
    if (v == nullptr || v[0] == '\0') return -1;
    return v[0] == '0' ? 0 : 1;
}

/// The pure rule (tests call it): does a card of compute capability `cc` (10 * major + minor as cc_of resolves it) and `sku` take the #8211
/// defaults?  The env texts are the variables of the header comment (nullptr = unset).  `hip`: a HIP build.
/// `perf_defaults_env`: STRATA_PERF_DEFAULTS (nullptr / non-"0": Tier-1 default ON for sm_120 MeasuredDesktop, sm_86, sm_89;
/// "0": legacy origin/main opt-in).  `defaults026`: STRATA_DEFAULTS=026 also reverts to legacy opt-in.
inline bool nv8211_rule(bool hip, int cc, Sm120Sku sku, const char* all_env, const char* arch_env, const char* env5070,
                        const char* env_unm, const char* perf_defaults_env = nullptr, bool defaults026 = false) {
    if (hip) return false;
    const int all = nv8211_env_tri(all_env);
    const int arch = nv8211_env_tri(arch_env);
    if (all == 0 || arch == 0) return false;
    if (all == 1) return true;
    const bool perf_def = !defaults026 && nv8211_env_tri(perf_defaults_env) != 0;
    if (cc == 120) {
        if (sku == Sm120Sku::MeasuredDesktop) return arch == 1 || (arch < 0 && perf_def);
        if (sku == Sm120Sku::Rtx5070Desktop) return nv8211_env_tri(env5070) == 1 || nv8211_env_tri(env_unm) == 1;
        return nv8211_env_tri(env_unm) == 1;
    }
    if (cc == 86 || cc == 89) {
        return arch == 1 || (arch < 0 && perf_def);
    }
    return arch == 1;   // other architectures (sm_60, sm_70, sm_75, sm_80, sm_90, sm_121 ...): opt-in
}

/// The architecture's switch, read (nullptr: unset, or the architecture has none of its own; STRATA_NV8211 still applies).
/// Each name is a literal getenv so tools/settings_register.py sees it.
inline const char* nv8211_arch_env(int cc) {
    switch (cc) {
        case 120: return std::getenv("STRATA_SM120_PERF");
        case 121: return std::getenv("STRATA_SM121_PERF");
        case 89: return std::getenv("STRATA_SM89_PERF");
        case 86: return std::getenv("STRATA_SM86_PERF");
        case 70: return std::getenv("STRATA_SM70_PERF");
        case 60: case 61: return std::getenv("STRATA_SM60_PERF");
        default: return nullptr;
    }
}

/// The same rule given the card's properties; reads the environment.
inline bool nv8211_card(bool hip, int major, int minor, const char* name, int sms, double total_bytes, bool integrated) {
    const int cc = cc_of(major, minor);
    return nv8211_rule(hip, cc, sm120_sku(major, minor, name, sms, total_bytes, integrated), std::getenv("STRATA_NV8211"),
                       nv8211_arch_env(cc), std::getenv("STRATA_SM120_5070"), std::getenv("STRATA_SM120_UNMEASURED"),
                       std::getenv("STRATA_PERF_DEFAULTS"), is_026_token(std::getenv("STRATA_DEFAULTS")));
}

#if defined(STRATA_NV8211_DEVICE_QUERY) || defined(__CUDACC__) || defined(__HIPCC__) || defined(CUDART_VERSION)
/// Device `dev` takes the #8211 defaults (asked once per device; a HIP build never).  Needs the CUDA runtime header before this one.
inline bool nv8211_device(int dev) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL) || defined(STRATA_GPU_METAL)
    (void) dev;
    return false;
#else
    static core::PerDeviceFlag<> flag;
    return flag.get(dev, [](int d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return nv8211_card(false, p.major, p.minor, p.name, p.multiProcessorCount, (double) p.totalGlobalMem, p.integrated != 0);
    });
#endif
}
/// The current device takes the #8211 defaults.
inline bool nv8211_current() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL) || defined(STRATA_GPU_METAL)
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return nv8211_device(dev);
#endif
}
/// The current device is a compute capability 12.0 card that takes the #8211 defaults (the sm_120-only parts).
inline bool nv8211_sm120_current() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL) || defined(STRATA_GPU_METAL)
    return false;
#else
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return is_sm120(ma, mi) && nv8211_device(dev);
#endif
}
#endif

}  // namespace strata
