// include/strata/nemochonk/placement.hpp - the NemoChonk expert placement planner.
//
// A NemoChonk MoE file holds every expert of every layer, far more than one card's
// VRAM.  The runner streams them through a weight cache; this planner decides where
// each expert should live for a run, by tier:
//
//   VRAM       the hot experts, spread over the available devices (as much as fits)
//   RAM pinned host memory reachable by DMA (a fast re-upload)
//   RAM        pageable host memory (a slower re-upload)
//   NVMe       an overflow spill file with an index (a disk read on a miss)
//   CPU lane   the experts the GPU cannot hold at all: their GEMV runs on the CPU
//
// The planner is pure: it takes the experts' byte sizes (and an optional heat, e.g.
// a routing frequency) and the budgets, and returns a decision per expert with a
// byte offset in its tier.  The runner applies the plan; the test drives it with
// synthetic sizes.  With no budgets the plan is empty and the runner's default
// streaming path is unchanged.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

/// Where one expert's weights live for the run.  The order is the fill order.
enum class ExpertTier : uint8_t {
    kVram = 0,
    kRamPinned,
    kRam,
    kNvme,
    kCpuLane,
};
inline constexpr int kExpertTierCount = 5;

inline const char* expert_tier_name(ExpertTier t) {
    switch (t) {
        case ExpertTier::kVram: return "VRAM";
        case ExpertTier::kRamPinned: return "RAM pinned";
        case ExpertTier::kRam: return "RAM";
        case ExpertTier::kNvme: return "NVMe";
        case ExpertTier::kCpuLane: return "CPU lane";
    }
    return "?";
}

/// One expert's weights: `bytes` is what the runner reads for it in one layer (its up
/// and down matrices together).  `heat` orders the tiers: higher is hotter (0 = no
/// information, ordered by layer then expert).
struct ExpertFootprint {
    int64_t layer = 0;
    int64_t expert = 0;
    int64_t bytes = 0;
    double heat = 0.0;
};

/// The budgets the plan fills, in bytes.  A zero budget means "none of that tier"; a
/// negative one means "unbounded" (only the CPU lane, the compute fallback).
struct PlacementBudgets {
    std::vector<int64_t> vram_bytes;   ///< usable expert VRAM, one entry per device
    int64_t ram_pinned_bytes = 0;
    int64_t ram_bytes = 0;
    std::vector<int64_t> nvme_bytes;   ///< spill capacity, one entry per nvme_dir
    std::vector<std::string> nvme_dirs;   ///< where the spill files go, in nvme_bytes order
    int64_t cpu_lane_bytes = -1;       ///< host memory for CPU-lane experts; < 0 unbounded
    int64_t vram_experts = -1;         ///< cap on the experts kept in VRAM; < 0 no cap
    bool has_budget() const {
        bool any = ram_pinned_bytes > 0 || ram_bytes > 0 || cpu_lane_bytes > 0 || vram_experts >= 0;
        for (int64_t b : vram_bytes) any = any || b > 0;
        for (int64_t b : nvme_bytes) any = any || b > 0;
        return any;
    }
};

/// The measured cost model behind the tiers (ESPA/LUMI, arXiv:2612.29160v1, Appendix H, and our own
/// DS41214 run).  The CPU is not a second accelerator on consumer hardware: its expert kernel falls
/// from 10.7 GB/s alone to 3.7-7.5 GB/s while copies run (the memory controller is shared), and our
/// CPU lane waited 19.1 s per token.  So the CPU lane is priced at its shared bandwidth, which puts
/// an NVMe spill - whose read overlaps the PCIe copy - ahead of it.  The defaults are assumptions
/// anchored on those measurements, all in one place so they are easy to re-measure.
struct PlacementCostModel {
    double pcie_gbps = 25.0;            ///< host <-> device copy (the measured CPU streaming read = the link)
    double nvme_gbps = 6.0;             ///< sequential NVMe read
    double cpu_alone_gbps = 10.7;       ///< the CPU expert kernel with nothing else running
    double cpu_shared_factor = 0.5;     ///< 3.7-7.5 of 10.7 with SSD reads + PCIe copies running
    bool adaptive_cache = false;      ///< the A/B hook: LRU (off) vs adaptive LFU+LRU (on; LFU was 78% slower)
    bool cross_layer_prefetch = false; ///< speculative next-layer reads (~2% double-miss hits, 20% slower decode)
    double prefetch_bandwidth_frac = 0.2;  ///< the bandwidth the speculative reads steal when on
};

/// The modeled time of one miss on `tier`, in milliseconds per GiB of weights (VRAM is resident: 0).
inline double tier_miss_ms(const PlacementCostModel& cm, ExpertTier tier, int64_t bytes) {
    if (tier == ExpertTier::kVram || bytes <= 0) return 0.0;
    const double gb = (double) bytes / (1024.0 * 1024.0 * 1024.0);
    // the speculative reads share the link and the disk, so every copy stretches by their share
    const double contention = cm.cross_layer_prefetch ? 1.0 / (1.0 - cm.prefetch_bandwidth_frac) : 1.0;
    const double pcie = gb / cm.pcie_gbps * 1000.0 * contention;
    switch (tier) {
        case ExpertTier::kVram: return 0.0;
        case ExpertTier::kRamPinned: return pcie;
        case ExpertTier::kRam: return pcie * 1.5;   // pageable memory copies slower
        case ExpertTier::kNvme: return std::max(gb / cm.nvme_gbps * 1000.0 * contention, pcie);  // read overlapped
        case ExpertTier::kCpuLane:
            // the kernel's own rate, shared with the copies around it, and the extra contention
            return gb / (cm.cpu_alone_gbps * cm.cpu_shared_factor) * 1000.0 * contention;
    }
    return 0.0;
}

/// One decision: where expert `expert` of `layer` lives, and where in that tier.
struct PlacedExpert {
    int64_t layer = 0;
    int64_t expert = 0;
    int64_t bytes = 0;
    ExpertTier tier = ExpertTier::kCpuLane;
    int32_t tier_slot = -1;   ///< the VRAM device index or the NVMe path index; else -1
    int64_t offset = 0;       ///< byte offset in that tier's arena (the spill file for NVMe)
};

/// The whole decision: one entry per expert plus the per-tier totals.
struct PlacementPlan {
    std::vector<PlacedExpert> experts;
    int64_t tier_bytes[kExpertTierCount] = {};
    int64_t tier_count[kExpertTierCount] = {};
    bool all_resident = true;   ///< false when an expert fell through to the CPU lane
    bool cpu_overflow = false;  ///< true when the CPU lane's own byte budget was exceeded
    std::vector<int64_t> nvme_bytes;      ///< the per-path spill capacities the plan filled
    int64_t pinned_capacity = 0;         ///< the pinned-RAM budget it planned within
    int64_t ram_capacity = 0;            ///< the pageable-RAM budget it planned within
    std::vector<std::string> nvme_dirs;   ///< the spill paths, in nvme_bytes order
    bool adaptive_cache = false;        ///< the A/B hook: LRU (off) vs adaptive LFU+LRU (on)
    bool cross_layer_prefetch = false;  ///< speculative next-layer reads, off by default
};

/// Assigns every expert to a tier, hottest first: VRAM (device by device), then pinned
/// RAM, then pageable RAM, then the NVMe paths, then the CPU lane.  Deterministic:
/// equal heat orders by layer, then expert.
inline PlacementPlan plan_expert_placement(std::vector<ExpertFootprint> experts, const PlacementBudgets& b) {
    std::stable_sort(experts.begin(), experts.end(), [](const ExpertFootprint& a, const ExpertFootprint& c) {
        if (a.heat != c.heat) return a.heat > c.heat;
        if (a.layer != c.layer) return a.layer < c.layer;
        return a.expert < c.expert;
    });
    std::vector<int64_t> vram_used(b.vram_bytes.size(), 0);
    std::vector<int64_t> nvme_used(b.nvme_bytes.size(), 0);
    int64_t pinned_used = 0, ram_used = 0, cpu_used = 0, vram_n = 0;
    PlacementPlan p;
    for (const ExpertFootprint& e : experts) {
        PlacedExpert pe;
        pe.layer = e.layer;
        pe.expert = e.expert;
        pe.bytes = e.bytes;
        bool placed = false;
        // VRAM: the first device with room (the plan stays simple and predictable).
        if (!placed && (b.vram_experts < 0 || vram_n < b.vram_experts)) {
            for (size_t d = 0; d < vram_used.size(); ++d)
                if (vram_used[d] + e.bytes <= b.vram_bytes[d]) {
                    pe.tier = ExpertTier::kVram;
                    pe.tier_slot = (int32_t) d;
                    pe.offset = vram_used[d];
                    vram_used[d] += e.bytes;
                    ++vram_n;
                    placed = true;
                    break;
                }
        }
        if (!placed && pinned_used + e.bytes <= b.ram_pinned_bytes) {
            pe.tier = ExpertTier::kRamPinned;
            pe.offset = pinned_used;
            pinned_used += e.bytes;
            placed = true;
        }
        if (!placed && ram_used + e.bytes <= b.ram_bytes) {
            pe.tier = ExpertTier::kRam;
            pe.offset = ram_used;
            ram_used += e.bytes;
            placed = true;
        }
        if (!placed) {
            for (size_t n = 0; n < nvme_used.size(); ++n)
                if (nvme_used[n] + e.bytes <= b.nvme_bytes[n]) {
                    pe.tier = ExpertTier::kNvme;
                    pe.tier_slot = (int32_t) n;
                    pe.offset = nvme_used[n];
                    nvme_used[n] += e.bytes;
                    placed = true;
                    break;
                }
        }
        if (!placed) {
            pe.tier = ExpertTier::kCpuLane;
            pe.offset = cpu_used;
            cpu_used += e.bytes;
            p.all_resident = false;   // the CPU lane is the compute fallback, not a resident tier
            if (b.cpu_lane_bytes >= 0 && cpu_used > b.cpu_lane_bytes) p.cpu_overflow = true;
        }
        const int t = (int) pe.tier;
        p.tier_bytes[t] += e.bytes;
        ++p.tier_count[t];
        p.experts.push_back(pe);
    }
    p.nvme_bytes = b.nvme_bytes;
    p.pinned_capacity = b.ram_pinned_bytes;
    p.ram_capacity = b.ram_bytes;
    p.nvme_dirs = b.nvme_dirs;
    return p;
}

/// The tiers as rows of the decision table (count, bytes, modeled miss cost, devices / paths
/// used), the form the runner prints with --print-placement.  `cm` prices each tier and its
/// policy / prefetch fields are the table's footer.
inline std::string placement_table(const PlacementPlan& p, const PlacementCostModel& cm = {}) {
    auto human = [](int64_t bytes) {
        char buf[32];
        const double b = (double) bytes;
        if (b >= 1024.0 * 1024 * 1024) std::snprintf(buf, sizeof buf, "%.2f GiB", b / (1024.0 * 1024 * 1024));
        else if (b >= 1024.0 * 1024) std::snprintf(buf, sizeof buf, "%.1f MiB", b / (1024.0 * 1024));
        else if (b >= 1024.0) std::snprintf(buf, sizeof buf, "%.1f KiB", b / 1024.0);
        else std::snprintf(buf, sizeof buf, "%lld B", (long long) bytes);
        return std::string(buf);
    };
    std::string s = "tier        experts       bytes   ms/GiB   where\n";
    for (int t = 0; t < kExpertTierCount; ++t) {
        std::string where;
        for (const PlacedExpert& e : p.experts) {
            if ((int) e.tier != t || e.tier_slot < 0) continue;
            std::string w = (e.tier == ExpertTier::kVram ? "dev" : "nvme") + std::to_string(e.tier_slot);
            if (where.find(w) == std::string::npos) where += (where.empty() ? "" : ",") + w;
        }
        char row[180];
        std::snprintf(row, sizeof row, "%-10s %7lld %11s %8.1f   %s\n", expert_tier_name((ExpertTier) t),
                      (long long) p.tier_count[t], human(p.tier_bytes[t]).c_str(),
                      tier_miss_ms(cm, (ExpertTier) t, (int64_t) 1 << 30), where.c_str());
        s += row;
    }
    s += std::string("policy: ") + (cm.adaptive_cache ? "adaptive LFU+LRU (A/B hook; LFU measured 78% slower)" : "LRU") +
         "; prefetch: " + (cm.cross_layer_prefetch ? "on (shares the bandwidth)" : "off") + "\n";
    if (p.tier_count[(int) ExpertTier::kCpuLane] > 0)
        s += "note: the CPU lane is priced at its shared bandwidth, not as a second accelerator; an\n"
             "      NVMe spill path (or more RAM) keeps those experts cacheable instead\n";
    return s;
}

}  // namespace strata::nemochonk
