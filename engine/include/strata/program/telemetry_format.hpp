// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/program/telemetry_format.hpp - pure formatters for N7 structured start summary,
// start warnings, and per-request DONE / BDONE key=value telemetry (header-only, no GPU).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program::telemetry {

struct StartSummary {
    std::string engine;
    std::string file;
    int verify_max_t = 0;
    int window_max_t = 0;
    int prompt_fused_layers = 0;
    int64_t total_layers = 0;
    std::string drafter = "none";
    std::string switches;
    int64_t vram_free_mib = 0;
    int64_t slots_planned = 0;
    int64_t slots_opened = 0;
    int64_t slots_total = 0;
    int reserve_mib = 0;
    std::string reserve_source = "default";
    std::string kv_format;
    int64_t kv_cells = 0;
    std::string kv_mode = "vram";
    double experts_ram_gib = 0.0;
    double experts_ssd_gib = 0.0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;
    double expected_link_gbps = 0.0;
    int pool_cores = 0;
    bool file_has_draft_layer = false;
};

#ifdef STRATA_Q4_LITE
// The prompt loan mirrors a subset of the GPU cache in RAM. Count each
// expert missing from both tiers once, using its actual packed length.
template<class InRam, class Bytes>
uint64_t file_only_expert_bytes(const std::vector<int32_t>& gpu_slots, int64_t experts_per_layer,
                                InRam in_ram, Bytes bytes) {
    uint64_t total = 0;
    for (size_t i = 0; i < gpu_slots.size(); ++i) {
        if (gpu_slots[i] >= 0) continue;
        const int64_t layer = int64_t(i) / experts_per_layer;
        const int64_t expert = int64_t(i) % experts_per_layer;
        if (!in_ram(layer, expert)) total += bytes(layer, expert);
    }
    return total;
}
#endif

inline std::string sanitize_token(const std::string& s) {
    if (s.empty()) return "none";
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') out.push_back('_');
        else out.push_back(c);
    }
    return out;
}

inline std::string format_start_summary(const StartSummary& s) {
    char buf[1024];
    std::snprintf(
        buf, sizeof buf,
        "strata start: engine=%s file=%s win=%d/%d prompt_fused=%d/%lld drafter=%s switches=%s "
        "vram_free_mib=%lld slots=%lld/%lld/%lld reserve_mib=%d(%s) kv=%s/%lld/%s "
        "experts_ram_gib=%.2f experts_ssd_gib=%.2f pcie_frac=%.2f link_gbps=%.1f cores=%d",
        sanitize_token(s.engine).c_str(),
        sanitize_token(s.file).c_str(),
        s.verify_max_t, s.window_max_t,
        s.prompt_fused_layers, (long long) s.total_layers,
        sanitize_token(s.drafter).c_str(),
        sanitize_token(s.switches).c_str(),
        (long long) s.vram_free_mib,
        (long long) s.slots_opened, (long long) s.slots_planned, (long long) s.slots_total,
        s.reserve_mib, sanitize_token(s.reserve_source).c_str(),
        sanitize_token(s.kv_format).c_str(), (long long) s.kv_cells, sanitize_token(s.kv_mode).c_str(),
        s.experts_ram_gib, s.experts_ssd_gib,
        s.pcie_frac, s.link_gbps, s.pool_cores);
    return std::string(buf);
}

inline std::vector<std::string> start_warnings(const StartSummary& s) {
    std::vector<std::string> w;
    if (s.slots_planned > 0 && s.slots_opened < s.slots_total &&
        s.slots_opened * 100 < s.slots_planned * 90) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "strata start warning: opened %lld of %lld planned expert slots (%.1f%% < 90%%); "
                      "check free VRAM or --vram-reserve-mib",
                      (long long) s.slots_opened, (long long) s.slots_planned,
                      100.0 * (double) s.slots_opened / (double) std::max<int64_t>(s.slots_planned, 1));
        w.emplace_back(buf);
    }
    if (s.slots_total > 0 && s.slots_opened < s.slots_total && s.slots_opened < 1000) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "strata start warning: only %lld of %lld expert slots resident (< 1000); "
                      "decode will be heavily PCIe/CPU bound (consider lowering --max-context)",
                      (long long) s.slots_opened, (long long) s.slots_total);
        w.emplace_back(buf);
    }
    if (s.link_gbps > 0.0 && s.expected_link_gbps > 0.0 && s.link_gbps < s.expected_link_gbps * 0.5) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "strata start warning: measured PCIe link %.1f GB/s is under half of class expected %.1f GB/s "
                      "(check PCIe slot lanes or laptop power saving)",
                      s.link_gbps, s.expected_link_gbps);
        w.emplace_back(buf);
    }
    if (s.file_has_draft_layer && (s.drafter == "none" || s.drafter == "lookup")) {
        w.emplace_back("strata start warning: model file carries a draft layer (blk.40) but started without MTP/DFlash2 drafting");
    }
    return w;
}

struct RequestTelemetry {
    std::string drafter = "none";
    std::string list = "none";
    int64_t rounds = 0;
    double draft_ms = 0.0;
    int kv_in_vram = 1;
    int64_t copies_declined = 0;
    int64_t cache_hits = 0;
    int64_t cache_lookups = 0;
    int64_t cpu_experts = -1;  ///< >= 0 to include cpu_experts=<N>
};

inline double hit_rate_pct(int64_t hits, int64_t lookups) noexcept {
    if (lookups <= 0) return 100.0;
    const double clamped = std::clamp((double) hits / (double) lookups, 0.0, 1.0);
    return 100.0 * clamped;
}

/// Formats appended ` key=value ...` fields for DONE and BDONE lines (leading space included).
inline std::string format_done_telemetry(const RequestTelemetry& t) {
    char buf[384];
    const double hr = hit_rate_pct(t.cache_hits, t.cache_lookups);
    if (t.cpu_experts >= 0) {
        std::snprintf(
            buf, sizeof buf,
            " drafter=%s list=%s rounds=%lld draft_ms=%.1f kv_in_vram=%d copies_declined=%lld hit_rate=%.1f cpu_experts=%lld",
            sanitize_token(t.drafter).c_str(),
            sanitize_token(t.list).c_str(),
            (long long) std::max<int64_t>(0, t.rounds),
            std::max(0.0, t.draft_ms),
            t.kv_in_vram ? 1 : 0,
            (long long) std::max<int64_t>(0, t.copies_declined),
            hr,
            (long long) t.cpu_experts);
    } else {
        std::snprintf(
            buf, sizeof buf,
            " drafter=%s list=%s rounds=%lld draft_ms=%.1f kv_in_vram=%d copies_declined=%lld hit_rate=%.1f",
            sanitize_token(t.drafter).c_str(),
            sanitize_token(t.list).c_str(),
            (long long) std::max<int64_t>(0, t.rounds),
            std::max(0.0, t.draft_ms),
            t.kv_in_vram ? 1 : 0,
            (long long) std::max<int64_t>(0, t.copies_declined),
            hr);
    }
    return std::string(buf);
}

}  // namespace strata::program::telemetry
