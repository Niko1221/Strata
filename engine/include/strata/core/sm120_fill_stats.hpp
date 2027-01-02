// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/sm120_fill_stats.hpp - Zero-overhead host-side dispatch hit counters for the
// Blackwell sm_120 Qwen4-35B-A3B wide-step / fill-the-card kernel pack (STRATA_Q4_SM120_FILL).
//
// Incremented ONLY when an optimization path actually dispatches (graph capture or live execution),
// never when an env var is merely set. Prints a single summary line to stderr at exit whenever any
// counter is non-zero so zero-env QA runs have direct dispatch proof (hits > 0).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core::sm120_fill {

enum Op : size_t {
    kQ8x = 0,
    kHcFast,
    kHcWide,
    kExpertFast,
    kExpertWide,
    kDenseWide,
    kDenseWideForm1,
    kQsaAttn,
    kQsaIndex,
    kRouterFuse,
    kDraftFuse,
    kL2Loader,
    kLateZ,
    kCopyFast,
    kPleFast,
    kStartFast,
    kPpTwin,
    kChats,
    kSpecFit,
    kCount
};

struct Tracker {
    std::array<std::atomic<uint64_t>, kCount> hits{};
    std::atomic<bool> printed{false};

    static const char* name(size_t i) {
        static const char* const kNames[kCount] = {
            "q8x", "hc_fast", "hc_wide", "expert_fast", "expert_wide",
            "dense_wide", "dense_wide_f1", "qsa_attn", "qsa_index", "router_fuse",
            "draft_fuse", "l2_loader", "late_z", "copy_fast", "ple_fast",
            "start_fast", "pp_twin", "chats", "spec_fit"
        };
        return i < kCount ? kNames[i] : "?";
    }

    static Tracker& get() {
        static Tracker* t = [] {
            Tracker* p = new Tracker();
            std::atexit([] { Tracker::get().flush(false); });
            return p;
        }();
        return *t;
    }

    void record(Op op, uint64_t n = 1) {
        hits[(size_t) op].fetch_add(n, std::memory_order_relaxed);
    }

    void flush(bool force_again) {
        if (!force_again && printed.exchange(true, std::memory_order_acq_rel)) return;
        std::string line;
        uint64_t total = 0;
        int active = 0;
        for (size_t i = 0; i < kCount; ++i) {
            const uint64_t v = hits[i].load(std::memory_order_relaxed);
            if (v == 0) continue;
            total += v;
            ++active;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%s=%llu", line.empty() ? "" : " ", name(i), (unsigned long long) v);
            line += buf;
        }
        if (total > 0) {
            std::fprintf(stderr, "strata: STRATA_SM120_FILL dispatch proof: active=%d total_hits=%llu (%s)\n",
                         active, (unsigned long long) total, line.c_str());
            std::fflush(stderr);
        }
    }
};

inline void hit(Op op, uint64_t n = 1) { Tracker::get().record(op, n); }
inline void flush_proof(bool force_again = false) { Tracker::get().flush(force_again); }

}  // namespace strata::core::sm120_fill
