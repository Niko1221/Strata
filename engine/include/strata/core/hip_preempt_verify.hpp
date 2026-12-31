// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/hip_preempt_verify.hpp - ROCm KFD preemption guard for expert cache H2D copies (A14, rocm-systems#16406).
//
// On Linux ROCm, if KFD preempts/evicts the process's GPU queues while an expert H2D transfer is in flight, part of the
// copy can be silently dropped without returning a HIP error, leaving a corrupted expert slot in VRAM until restart.
// Reading /sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms before and after a fill or dynamic swap batch has negligible
// overhead (~15 us) and triggers zero D2H readbacks when no preemption occurred. Whenever the eviction counter moved
// during the transfer window, we read back the touched slots via ExpertCache::verify_slot and re-copy any damaged slot.
//
// STRATA_HIP_PREEMPT_VERIFY:
//   unset / "1" / "on" / "auto" -> enabled on Linux HIP (verifies only when evicted_ms increased during the copy)
//   "0" / "off" / "false"       -> disabled
//   "force"                     -> verify every batch even when evicted_ms did not change (self-test / diagnostics)
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "strata/core/kfd_settle.hpp"

namespace strata::core::hip_preempt {

enum class Mode : uint8_t {
    Off = 0,
    OnPreempt = 1,
    Force = 2,
};

inline Mode parse_mode(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return Mode::OnPreempt;
    if (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "no") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(env, "force") == 0 || std::strcmp(env, "FORCE") == 0) {
        return Mode::Force;
    }
    return Mode::OnPreempt;
}

inline Mode configured_mode() noexcept {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const Mode m = parse_mode(std::getenv("STRATA_HIP_PREEMPT_VERIFY"));
    return m;
#else
    return Mode::Off;
#endif
}

inline bool should_verify(const kfd_settle::Reading& before, const kfd_settle::Reading& after, Mode mode) noexcept {
    if (mode == Mode::Off) return false;
    if (mode == Mode::Force) return true;
    return before.kind == kfd_settle::Reading::Ok &&
           after.kind == kfd_settle::Reading::Ok &&
           after.ms > before.ms;
}

inline int64_t evicted_delta_ms(const kfd_settle::Reading& before, const kfd_settle::Reading& after) noexcept {
    if (before.kind == kfd_settle::Reading::Ok && after.kind == kfd_settle::Reading::Ok && after.ms > before.ms) {
        return after.ms - before.ms;
    }
    return 0;
}

struct RepairStats {
    int64_t checked = 0;
    int64_t corrupted = 0;
    int64_t repaired = 0;
    int64_t failed = 0;
};

/// Verify each item in `[begin, end)`. For each item where `verify_fn(item, err)` returns false, invoke
/// `recopy_fn(item, err)` and re-check with `verify_fn(item, err)` up to `max_retries` times.
template <class Iter, class VerifyFn, class RecopyFn>
RepairStats verify_and_repair(Iter begin, Iter end, VerifyFn&& verify_fn, RecopyFn&& recopy_fn,
                              int max_retries = 2) {
    RepairStats st;
    std::string err;
    for (auto it = begin; it != end; ++it) {
        ++st.checked;
        err.clear();
        if (verify_fn(*it, err)) continue;
        ++st.corrupted;
        bool fixed = false;
        for (int attempt = 0; attempt < max_retries; ++attempt) {
            err.clear();
            if (!recopy_fn(*it, err)) continue;
            err.clear();
            if (verify_fn(*it, err)) {
                fixed = true;
                break;
            }
        }
        if (fixed) ++st.repaired;
        else ++st.failed;
    }
    return st;
}

inline kfd_settle::Reading sample_counter(Mode mode) {
#if defined(__linux__)
    if (mode == Mode::Off) return {};
    return kfd_settle::read_own_evicted_ms(kfd_settle::own_proc_dir());
#else
    (void) mode;
    return {};
#endif
}

}  // namespace strata::core::hip_preempt
