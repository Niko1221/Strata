// src/muse_glimmer/placement.hpp - the Muse-Glimmer weight placement planner.
//
// Muse-Glimmer is dense: every weight matrix is read once per token, so a tier's value is just
// its bandwidth.  The planner assigns each matrix to
//
//   VRAM       resident on the card (no copy)
//   RAM pinned host memory reachable by DMA (a fast re-upload)
//   RAM        pageable host memory (a slower re-upload; the dense model's CPU-lane equivalent)
//   NVMe       an overflow spill file with a 64-bit seek index (a disk read per use)
//
// cheapest tier first, the largest matrices first (first-fit decreasing: it leaves the fast tiers
// with as few unusable holes as it can), and prices the plan in ms per token with the measured
// bandwidths below.  It is pure - no GPU, no file - so the runner applies it and the test drives it.
//
// The tier bandwidths are the same anchors as the NemoChonk planner's cost model
// (include/strata/nemochonk/placement.hpp, read not edited): PCIe 25 GB/s host <-> device,
// sequential NVMe 6 GB/s, pageable copies 1.5x slower than pinned.  One card, one lane.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {

/// Where one weight matrix lives for the run.  The order is the fill order.
enum class Tier : uint8_t { kVram = 0, kRamPinned, kRam, kNvme };
inline constexpr int kTierCount = 4;

inline const char* tier_name(Tier t) {
    switch (t) {
        case Tier::kVram: return "VRAM";
        case Tier::kRamPinned: return "RAM pinned";
        case Tier::kRam: return "RAM";
        case Tier::kNvme: return "NVMe";
    }
    return "?";
}

/// The bandwidths behind the tiers, in GB/s (one place so they are easy to re-measure).
struct TierCosts {
    double pcie_gbps = 25.0;          ///< host -> device copy
    double nvme_gbps = 6.0;           ///< sequential NVMe read
    double pageable_factor = 1.5;     ///< a pageable copy against a pinned one
};

/// The modeled cost of reading one GiB of weights from `t` into the compute, in milliseconds.
/// VRAM is resident (0); an NVMe read overlaps the PCIe copy, so it is the larger of the two.
inline double tier_ms_per_gib(Tier t, const TierCosts& c = {}) {
    switch (t) {
        case Tier::kVram: return 0.0;
        case Tier::kRamPinned: return 1000.0 / c.pcie_gbps;
        case Tier::kRam: return 1000.0 / c.pcie_gbps * c.pageable_factor;
        case Tier::kNvme: return std::max(1000.0 / c.nvme_gbps, 1000.0 / c.pcie_gbps);
    }
    return 0.0;
}

/// One matrix the forward reads every token: its GGUF name, its layer (-1 for a global tensor) and
/// the bytes the runner keeps of it (the GGUF blocks, or F32 when the file has no raw view).
struct MatFootprint {
    std::string name;
    int64_t layer = -1;
    uint64_t bytes = 0;
    bool resident_only = false;
};

/// The byte budgets a plan fills.  A negative VRAM budget means unbounded (everything resident:
/// the default path); zero for a tier means it gets nothing.
struct TierBudget {
    int64_t vram_bytes = -1;
    int64_t pinned_bytes = 0;
    int64_t ram_bytes = 0;
    int64_t nvme_bytes = 0;
    bool bounded() const { return vram_bytes >= 0 || pinned_bytes > 0 || ram_bytes > 0 || nvme_bytes > 0; }
};

/// One decision: where a matrix lives and its byte offset in that tier (the spill file for NVMe).
struct PlacedMat {
    std::string name;
    int64_t layer = -1;
    uint64_t bytes = 0;
    Tier tier = Tier::kVram;
    uint64_t offset = 0;
};

/// The whole decision, one entry per footprint in the footprints' order, plus the per-tier totals.
struct PlacementPlan {
    std::vector<PlacedMat> mats;
    uint64_t tier_bytes[kTierCount] = {};
    uint64_t tier_count[kTierCount] = {};
    double ms_per_token = 0.0;   ///< the cost model's estimate: every matrix read once
    bool resident_overflow = false;
    bool fits = true;            ///< false: the NVMe budget overflowed (the runner refuses such a plan)
};

inline constexpr uint64_t julietta_bytes = 6656ULL * (4 + 19968) * sizeof(float);

inline void account_julietta(std::vector<MatFootprint>& feet) {
    for (auto& m : feet) {
        if (m.layer != 0) continue;
        if (m.name == "blk.0.ffn_gate_inp.weight") {
            m.bytes = 4ULL * 6656 * sizeof(float);
        } else if (m.name == "blk.0.ffn_down_exps.weight") {
            m.bytes = julietta_bytes - 4ULL * 6656 * sizeof(float);
        } else if (m.name != "blk.0.ffn_gate_exps.weight" && m.name != "blk.0.ffn_up_exps.weight") {
            continue;
        }
        m.resident_only = true;
    }
}

/// Reserved matrices take priority. Assigns every other matrix to a tier: VRAM, then pinned RAM, then RAM, then the NVMe spill, the
/// largest first.  Deterministic (equal sizes keep the footprints' order).
inline PlacementPlan plan_matrix_placement(const std::vector<MatFootprint>& footprints, const TierBudget& b,
                                           const TierCosts& c = {}) {
    PlacementPlan p;
    p.mats.resize(footprints.size());
    std::vector<size_t> order(footprints.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t z) {
        if (footprints[a].resident_only != footprints[z].resident_only)
            return footprints[a].resident_only;
        if (footprints[a].bytes != footprints[z].bytes) return footprints[a].bytes > footprints[z].bytes;
        return a < z;
    });
    int64_t used[kTierCount] = {};
    const int64_t budgets[kTierCount] = {b.vram_bytes, b.pinned_bytes, b.ram_bytes, b.nvme_bytes};
    for (size_t i : order) {
        const MatFootprint& f = footprints[i];
        const int64_t bytes = (int64_t) f.bytes;
        int t = 0;
        for (; t < kTierCount; ++t) {
            if (t == 0 && b.vram_bytes < 0) break;                    // unbounded: everything resident
            if (used[t] + bytes <= budgets[t]) break;
        }
        if (f.resident_only && t != 0) {
            p.resident_overflow = true;
            p.fits = false;
            t = 0;  // report the required VRAM even when the plan is infeasible
        }
        if (t == kTierCount) {
            // no tier has room: the spill file overflows (the runner refuses rather than silently
            // reading past it); the entry is listed at the end of the NVMe tier
            t = (int) Tier::kNvme;
            p.fits = false;
        }
        PlacedMat& m = p.mats[i];
        m.name = f.name;
        m.layer = f.layer;
        m.bytes = f.bytes;
        m.tier = (Tier) t;
        m.offset = (uint64_t) used[t];
        used[t] += bytes;
        p.tier_bytes[t] += f.bytes;
        ++p.tier_count[t];
    }
    for (int t = 0; t < kTierCount; ++t)
        p.ms_per_token += (double) p.tier_bytes[t] / (1024.0 * 1024.0 * 1024.0) * tier_ms_per_gib((Tier) t, c);
    return p;
}

/// The plan as the decision table --print-placement prints: one row a tier (matrices, bytes,
/// ms/GiB, modeled ms a token) and the total.
inline std::string placement_table(const PlacementPlan& p, const TierCosts& c = {}) {
    auto human = [](uint64_t bytes) {
        char buf[32];
        const double b = (double) bytes;
        if (b >= 1024.0 * 1024 * 1024) std::snprintf(buf, sizeof buf, "%.2f GiB", b / (1024.0 * 1024 * 1024));
        else if (b >= 1024.0 * 1024) std::snprintf(buf, sizeof buf, "%.1f MiB", b / (1024.0 * 1024));
        else if (b >= 1024.0) std::snprintf(buf, sizeof buf, "%.1f KiB", b / 1024.0);
        else std::snprintf(buf, sizeof buf, "%llu B", (unsigned long long) bytes);
        return std::string(buf);
    };
    std::string s = "tier        matrices       bytes   ms/GiB   ms/token\n";
    for (int t = 0; t < kTierCount; ++t) {
        char row[160];
        std::snprintf(row, sizeof row, "%-10s %8llu %11s %8.2f %10.2f\n", tier_name((Tier) t),
                      (unsigned long long) p.tier_count[t], human(p.tier_bytes[t]).c_str(),
                      tier_ms_per_gib((Tier) t, c), (double) p.tier_bytes[t] / (1024.0 * 1024.0 * 1024.0) * tier_ms_per_gib((Tier) t, c));
        s += row;
    }
    char total[96];
    std::snprintf(total, sizeof total, "total                    %11s            %10.2f\n", human(p.tier_bytes[0] + p.tier_bytes[1] + p.tier_bytes[2] + p.tier_bytes[3]).c_str(), p.ms_per_token);
    s += total;
    if (p.resident_overflow) s += "required resident matrices exceed the VRAM budget\n";
    else if (!p.fits) s += "note: the NVMe budget is too small for the overflow: raise --nvme-dir's space\n";
    return s;
}

}  // namespace strata::muse_glimmer
