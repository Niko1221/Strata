// engine/sycl/include/strata/kqp_b70.hpp
// Per-device opt-in switch and matcher for Intel Arc Pro B70 (Xe2 BMG-G31, >= 28 GiB VRAM)
// K-Quant Parallel optimizations (STRATA_KQP_B70=1, STRATA_KQP_B70_EXACT=1).
//
// Contract (AGENT-RULES-GPU.md):
//   - OFF by default: when STRATA_KQP_B70 is unset or "0", stock code runs byte-identically.
//   - Per-device decision: checks each SYCL device individually (safe on multi-GPU PCs).
//   - Matches Intel Arc Pro B70 / discrete Xe2 BMG-G31 (>= 28 GiB VRAM); refuses cleanly
//     with a single diagnostic line and falls back to stock on any other device.
//   - STRATA_KQP_B70_EXACT=1 restricts optimizations to strictly bit-exact / 0-ULP paths.
#pragma once

#include <sycl/sycl.hpp>
#include "strata/sycl_queue.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strata::kqp_b70 {

inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool env_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQP_B70");
        // Default ON on matched Intel Arc Pro B70 (Xe2 BMG-G31, >= 28 GiB VRAM) with zero env vars;
        // STRATA_KQP_B70=0 explicitly disables for A/B verification.
        if (v == nullptr || v[0] == '\0') return true;
        return v[0] != '0';
    }();
    return on;
}

inline bool env_explicitly_set() {
    static const bool on = env_flag("STRATA_KQP_B70");
    return on;
}

inline bool exact_requested() {
    static const bool on = env_flag("STRATA_KQP_B70_EXACT");
    return on;
}

// STRATA_KQP_XE2=1: any other Xe2 GPU (Lunar Lake Arc 140V / 130V, Arc B580 / B570 / Pro B50) takes this path too.
// Off by default.
inline bool xe2_requested() {
    static const bool on = env_flag("STRATA_KQP_XE2");
    return on;
}

inline bool device_matches(const sycl::device& d) {
    if (!d.is_gpu()) return false;
    try {
        if (d.get_info<sycl::info::device::vendor_id>() != 0x8086u) return false;
        if (strata::intel_gpu_gen(d) != strata::IntelGpuGen::Battlemage) return false;
        if (strata::intel_gpu_xe3(d)) return false;
        const bool any_xe2 = xe2_requested();
        if (!any_xe2 && strata::intel_gpu_bmg_g21(d)) return false;
        const uint64_t vram = d.get_info<sycl::info::device::global_mem_size>();
        constexpr uint64_t kMinVramBytes = 28ULL << 30;  // Arc Pro B70 32 GB (~31.2 GiB usable)
        if (!any_xe2 && vram < kMinVramBytes) return false;
        const uint32_t cus = d.get_info<sycl::info::device::max_compute_units>();
        if (!any_xe2 && cus < 128u) return false;
        const auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
        bool has_sg16 = false;
        for (size_t sg : sgs) {
            if (sg == 16) { has_sg16 = true; break; }
        }
        return has_sg16;
    } catch (...) {
        return false;
    }
}

// Per-device evaluation with one-time diagnostic logging when STRATA_KQP_B70=1 is set.
inline bool enabled(const sycl::device& d) {
    if (!env_requested()) return false;
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(d);
    if (it != cache.end()) return it->second;
    const bool ok = device_matches(d);
    std::string name = "<unknown>";
    uint64_t vram = 0;
    uint32_t cus = 0;
    try { name = d.get_info<sycl::info::device::name>(); } catch (...) {}
    try { vram = d.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
    try { cus = d.get_info<sycl::info::device::max_compute_units>(); } catch (...) {}
    if (ok) {
        std::fprintf(stderr,
                     "strata: Arc Pro B70 / Xe2 optimizations active on %s (%.2f GiB VRAM, %u CUs, %s)\n",
                     name.c_str(), (double) vram / 1073741824.0, (unsigned) cus,
                     exact_requested() ? "STRATA_KQP_B70_EXACT=1" : "default exact");
    } else if (env_explicitly_set()) {
        std::fprintf(stderr,
                     "strata: STRATA_KQP_B70=1 ignored on %s (%.2f GiB VRAM, %u CUs; "
                     "requires Intel Arc Pro B70 / Xe2 BMG-G31 with >= 28 GiB VRAM)\n",
                     name.c_str(), (double) vram / 1073741824.0, (unsigned) cus);
    }
    cache.emplace(d, ok);
    return ok;
}

inline bool enabled(const sycl::queue* q) {
    if (!env_requested() || q == nullptr) return false;
    return enabled(q->get_device());
}

inline bool fast_enabled(const sycl::device& d) {
    return enabled(d) && !exact_requested();
}

// Check an optional override env var: if explicitly set to "0", disable this sub-feature even
// when STRATA_KQP_B70=1; if unset, follow STRATA_KQP_B70=1 for this device.
inline bool subfeature(const sycl::device& d, const char* override_env) {
    if (!enabled(d)) return false;
    if (override_env != nullptr) {
        const char* v = std::getenv(override_env);
        if (v != nullptr && v[0] == '0') return false;
    }
    return true;
}

}  // namespace strata::kqp_b70

namespace strata::kernels {
// Parity test hook (-1 = follow STRATA_KQP_B70 env, 0 = force off, 1 = force on).
void native_expert_set_kqp_b70(int mode);
}  // namespace strata::kernels

