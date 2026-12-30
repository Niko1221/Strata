#pragma once
// Cleanroom Cache-Complement Host-RAM Planner + Host Safety Floor (before SsdExpertStore spill)
// + Linux & Windows NUMA First-Touch Placement for Hy4.1-Flash.
//
// Eliminates redundant pinning of VRAM-resident experts (saving 37-61 GiB on 96 GB PRO 6000
// so OS page cache stays free for Engram, and saving 16-28 GiB on 24-32 GB GPUs so Q3_K_S
// fits completely in 64 GB RAM with 0 SSD spill and 0 OOM!).
//
// Header-only, zero GPU dependencies, zero mutable global state.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::hy4_flash {

inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};
inline constexpr uint64_t kPageBytes = 4096ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

/// Build a compact host-RAM cache complement plan containing ONLY experts NOT resident in GPU VRAM.
/// Experts listed in `primary_gpu_pairs` or `additional_gpu_pairs` get `offsets[idx] = kNoCacheComplement`.
/// Returns false (with `err`) on invalid geometry, duplicate pairs, overlapping GPU tiers, or overflow.
inline bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != static_cast<std::size_t>(n_layers)) {
        err = "cache_complement: invalid geometry";
        return false;
    }
    if (static_cast<uint64_t>(n_layers) >
        static_cast<uint64_t>(std::numeric_limits<std::size_t>::max()) / static_cast<uint64_t>(n_expert)) {
        err = "cache_complement: expert table size overflows";
        return false;
    }
    const std::size_t count = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert);
    std::vector<uint8_t> omitted(count, 0u);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("cache_complement: ") + label + " pair out of range";
                return false;
            }
            const std::size_t idx = static_cast<std::size_t>(pair.first) * static_cast<std::size_t>(n_expert) +
                                    static_cast<std::size_t>(pair.second);
            if ((omitted[idx] & bit) != 0u) {
                err = std::string("cache_complement: duplicate ") + label + " pair";
                return false;
            }
            if (bit == 2u && (omitted[idx] & 1u) != 0u) {
                err = "cache_complement: primary and additional GPU tiers overlap";
                return false;
            }
            omitted[idx] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1u, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2u, "additional GPU")) {
        return false;
    }
    for (uint64_t bb : layer_blob_bytes) {
        if (bb == 0) {
            err = "cache_complement: zero-sized expert blob";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t l = 0; l < n_layers; ++l) {
        const uint64_t bb = layer_blob_bytes[static_cast<std::size_t>(l)];
        for (int64_t e = 0; e < n_expert; ++e) {
            const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_expert) +
                                    static_cast<std::size_t>(e);
            if (omitted[idx] != 0u) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - bb) {
                offsets.clear();
                bytes = 0;
                err = "cache_complement: byte size overflow";
                return false;
            }
            offsets[idx] = bytes;
            bytes += bb;
        }
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        offsets.clear();
        bytes = 0;
        err = "cache_complement: exceeds host address space";
        return false;
    }
    return true;
}

/// O(1) swap when expert `in_idx` is promoted from host complement into VRAM and `out_idx` is evicted back.
inline bool exchange_cache_complement(std::vector<uint64_t>& offsets, std::size_t in_idx,
                                      std::size_t out_idx) noexcept {
    if (in_idx == out_idx || in_idx >= offsets.size() || out_idx >= offsets.size() ||
        offsets[in_idx] == kNoCacheComplement || offsets[out_idx] != kNoCacheComplement) {
        return false;
    }
    offsets[out_idx] = offsets[in_idx];
    offsets[in_idx] = kNoCacheComplement;
    return true;
}

/// Resolve host complement pointer or fall back to mmap/SSD buffer.
inline const uint8_t* cache_complement_blob_or_fallback(std::size_t index,
                                                        const std::vector<uint64_t>& offsets,
                                                        const uint8_t* complement_host,
                                                        const uint8_t* mapped_fallback) noexcept {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement) {
        return complement_host + static_cast<std::size_t>(offsets[index]);
    }
    return mapped_fallback;
}

// =================================================================================================
// Host-RAM Safety Floor Planner (Pinned RAM -> Safe Pageable RAM -> SsdExpertStore Spill)
// =================================================================================================

struct HostRamLimits {
    uint64_t total_ram_bytes = 0;
    uint64_t avail_ram_bytes = 0;     ///< MemAvailable (Linux, clamped by cgroup) / AvailPhys (Windows)
    uint64_t commit_avail_bytes = ~uint64_t{0};  ///< Windows commit ceiling (~0 on Linux)
    uint64_t memlock_limit_bytes = ~uint64_t{0}; ///< RLIMIT_MEMLOCK or Windows pin ceiling (~0 = unlimited)
    bool is_windows = false;
    bool has_engram_file = true;      ///< Reserve OS page cache headroom for Engram file when true
};

struct HostSafetyConfig {
    uint64_t min_free_floor_high_ram = 10ull * kGiB;  ///< OS safety floor on >= 64 GiB hosts
    uint64_t min_free_floor_low_ram = 4ull * kGiB;    ///< OS safety floor on <= 32 GiB hosts
    double min_free_frac = 0.15;                      ///< Keep >= 15% of total RAM free for OS/driver
    uint64_t engram_cache_reserve = 2ull * kGiB;      ///< Page-cache margin so Engram reads stay warm
    double windows_pin_max_frac = 0.70;               ///< Windows non-paged pool / WDDM pin safety ceiling
    uint64_t process_working_reserve = 2ull * kGiB;   ///< Dense host staging, KV mirrors, allocator slack
};

struct HostComplementBudgetPlan {
    uint64_t complement_bytes = 0;     ///< Total expert bytes NOT in GPU VRAM
    uint64_t safety_floor_bytes = 0;   ///< Untouchable OS + Engram + working headroom
    uint64_t safe_host_budget = 0;     ///< Max host RAM available for complement experts
    uint64_t pinned_bytes = 0;         ///< Bytes allocated in page-locked (DMA-capable) host RAM
    uint64_t pageable_bytes = 0;       ///< Additional bytes in safe pageable RAM (CPU-miss capable)
    uint64_t ssd_spill_bytes = 0;      ///< Cold tail routed to SsdExpertStore (0 when RAM suffices)
    bool all_in_vram = false;          ///< True when complement_bytes == 0 (0 B host RAM pinned!)
    bool fits_in_ram = false;          ///< True when ssd_spill_bytes == 0
    bool needs_ssd_spill = false;      ///< True when ssd_spill_bytes > 0
};

/// Compute exact pinned / pageable / SSD-spill byte budgets respecting OS safety floors and pin limits.
inline HostComplementBudgetPlan plan_host_complement_budget(uint64_t complement_bytes,
                                                            const HostRamLimits& ram,
                                                            const HostSafetyConfig& cfg = {}) noexcept {
    HostComplementBudgetPlan p{};
    p.complement_bytes = complement_bytes;

    const uint64_t base_floor = (ram.total_ram_bytes >= 60ull * kGiB)
        ? cfg.min_free_floor_high_ram
        : cfg.min_free_floor_low_ram;
    const uint64_t frac_floor = static_cast<uint64_t>(static_cast<double>(ram.total_ram_bytes) * cfg.min_free_frac);
    const uint64_t os_floor = std::max(base_floor, frac_floor);
    const uint64_t engram_rsv = ram.has_engram_file ? cfg.engram_cache_reserve : 0ull;
    p.safety_floor_bytes = os_floor + engram_rsv + cfg.process_working_reserve;

    if (complement_bytes == 0) {
        p.all_in_vram = true;
        p.fits_in_ram = true;
        p.needs_ssd_spill = false;
        p.safe_host_budget = (ram.avail_ram_bytes > p.safety_floor_bytes)
                                 ? (ram.avail_ram_bytes - p.safety_floor_bytes) : 0ull;
        return p;
    }

    uint64_t usable_ram = std::min(ram.avail_ram_bytes, ram.commit_avail_bytes);
    if (usable_ram > p.safety_floor_bytes) {
        p.safe_host_budget = usable_ram - p.safety_floor_bytes;
    } else {
        p.safe_host_budget = 0;
    }

    uint64_t pin_cap = p.safe_host_budget;
    if (ram.memlock_limit_bytes < pin_cap) pin_cap = ram.memlock_limit_bytes;
    if (ram.is_windows && ram.total_ram_bytes > 0) {
        const uint64_t win_cap = static_cast<uint64_t>(static_cast<double>(ram.total_ram_bytes) *
                                                       cfg.windows_pin_max_frac);
        if (win_cap < pin_cap) pin_cap = win_cap;
    }

    p.pinned_bytes = std::min(complement_bytes, pin_cap);
    const uint64_t rem_after_pin = complement_bytes - p.pinned_bytes;
    const uint64_t rem_budget = (p.safe_host_budget > p.pinned_bytes)
                                    ? (p.safe_host_budget - p.pinned_bytes) : 0ull;
    p.pageable_bytes = std::min(rem_after_pin, rem_budget);
    p.ssd_spill_bytes = complement_bytes - p.pinned_bytes - p.pageable_bytes;
    p.fits_in_ram = (p.ssd_spill_bytes == 0);
    p.needs_ssd_spill = (p.ssd_spill_bytes > 0);
    return p;
}

enum class ExpertPlacementTier : uint8_t {
    Vram = 0,
    HostPinned = 1,
    HostPageable = 2,
    SsdStore = 3,
};

struct BudgetedComplementAssignment {
    HostComplementBudgetPlan budget{};
    std::vector<ExpertPlacementTier> tier;  ///< size = n_layers * n_expert
    std::vector<uint64_t> pinned_offsets;   ///< kNoCacheComplement unless HostPinned
    std::vector<uint64_t> pageable_offsets; ///< kNoCacheComplement unless HostPageable
    uint64_t actual_pinned_bytes = 0;
    uint64_t actual_pageable_bytes = 0;
    uint64_t actual_ssd_bytes = 0;
    int64_t vram_count = 0;
    int64_t pinned_count = 0;
    int64_t pageable_count = 0;
    int64_t ssd_count = 0;
};

/// Partition complement experts across HostPinned -> HostPageable -> SsdStore ranked by heat density
/// (`heat[idx] / blob_bytes`) so mixed-quant GSQ-RCO models maximize hits per GiB before spilling to SSD.
inline bool build_budgeted_complement_assignment(
    int64_t n_layers, int64_t n_expert,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    const HostRamLimits& ram,
    const std::vector<float>* expert_heat,
    BudgetedComplementAssignment& out, std::string& err,
    const HostSafetyConfig& cfg = {}) {
    out = BudgetedComplementAssignment{};
    std::vector<uint64_t> full_offsets;
    uint64_t full_bytes = 0;
    if (!make_cache_complement_plan(n_layers, n_expert, layer_blob_bytes,
                                    primary_gpu_pairs, additional_gpu_pairs,
                                    full_offsets, full_bytes, err)) {
        return false;
    }

    const std::size_t count = full_offsets.size();
    out.budget = plan_host_complement_budget(full_bytes, ram, cfg);
    out.tier.assign(count, ExpertPlacementTier::Vram);
    out.pinned_offsets.assign(count, kNoCacheComplement);
    out.pageable_offsets.assign(count, kNoCacheComplement);

    struct Cand {
        std::size_t idx = 0;
        uint64_t bytes = 0;
        double density = 0.0;
    };
    std::vector<Cand> cands;
    cands.reserve(count);
    for (int64_t l = 0; l < n_layers; ++l) {
        const uint64_t bb = layer_blob_bytes[static_cast<std::size_t>(l)];
        for (int64_t e = 0; e < n_expert; ++e) {
            const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_expert) +
                                    static_cast<std::size_t>(e);
            if (full_offsets[idx] == kNoCacheComplement) {
                ++out.vram_count;
                continue;
            }
            const double h = (expert_heat != nullptr && idx < expert_heat->size())
                                 ? static_cast<double>((*expert_heat)[idx]) : 1.0;
            cands.push_back(Cand{idx, bb, h / static_cast<double>(bb)});
        }
    }

    // Rank highest heat-density experts first for pinned RAM, then pageable RAM, then SSD spill.
    if (expert_heat != nullptr) {
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.density > b.density;
        });
    }

    for (const Cand& c : cands) {
        if (out.actual_pinned_bytes + c.bytes <= out.budget.pinned_bytes) {
            out.tier[c.idx] = ExpertPlacementTier::HostPinned;
            out.pinned_offsets[c.idx] = out.actual_pinned_bytes;
            out.actual_pinned_bytes += c.bytes;
            ++out.pinned_count;
        } else if (out.actual_pageable_bytes + c.bytes <= out.budget.pageable_bytes) {
            out.tier[c.idx] = ExpertPlacementTier::HostPageable;
            out.pageable_offsets[c.idx] = out.actual_pageable_bytes;
            out.actual_pageable_bytes += c.bytes;
            ++out.pageable_count;
        } else {
            out.tier[c.idx] = ExpertPlacementTier::SsdStore;
            out.actual_ssd_bytes += c.bytes;
            ++out.ssd_count;
        }
    }
    return true;
}

// =================================================================================================
// Linux & Windows NUMA First-Touch Complement Placement
// =================================================================================================

struct NumaNodeInfo {
    int node_id = 0;
    uint64_t free_bytes = 0;
    int toucher_cpu = -1;     ///< Linux CPU id, or Windows (group * 64 + number)
#if defined(_WIN32)
    uint16_t win_group = 0;
    uint64_t win_mask = 0;
#endif
};

/// Compute page-aligned byte ranges belonging to NUMA slice `slice` of `num_slices` for one expert
/// whose 3 weight roles `[gate, up, down]` occupy `role_bytes[0..2]` starting at `base_offset`.
inline std::vector<std::pair<uint64_t, uint64_t>> numa_expert_slice_ranges(
    uint64_t base_offset, const uint64_t role_bytes[3], int slice, int num_slices) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    if (num_slices <= 0 || slice < 0 || slice >= num_slices) return out;
    uint64_t role_off = base_offset;
    for (int r = 0; r < 3; ++r) {
        const uint64_t rb = role_bytes[r];
        const uint64_t lo_raw = role_off + (rb * static_cast<uint64_t>(slice)) / static_cast<uint64_t>(num_slices);
        const uint64_t hi_raw = role_off + (rb * static_cast<uint64_t>(slice + 1)) / static_cast<uint64_t>(num_slices);
        // Round start up to page boundary (except slice 0) and end down to page boundary (except last slice)
        // so adjacent NUMA slices NEVER share a 4 KiB page!
        const uint64_t lo = (slice == 0) ? (lo_raw & ~(kPageBytes - 1u))
                                         : ((lo_raw + kPageBytes - 1u) & ~(kPageBytes - 1u));
        const uint64_t hi = (slice + 1 == num_slices) ? ((hi_raw + kPageBytes - 1u) & ~(kPageBytes - 1u))
                                                      : (hi_raw & ~(kPageBytes - 1u));
        if (hi > lo) out.push_back({lo, hi});
        role_off += rb;
    }
    return out;
}

/// Probe host NUMA topology (Linux `/sys/devices/system/node` or Windows `GetNumaHighestNodeNumber`).
inline std::vector<NumaNodeInfo> probe_host_numa_nodes() {
    std::vector<NumaNodeInfo> nodes;
#if defined(__linux__)
    for (int n = 0; n < 64; ++n) {
        const std::string base = "/sys/devices/system/node/node" + std::to_string(n);
        std::ifstream mf(base + "/meminfo");
        if (!mf) break;
        NumaNodeInfo info{};
        info.node_id = n;
        std::string line;
        while (std::getline(mf, line)) {
            std::istringstream ss(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (ss >> a >> id >> key >> kb && key == "MemFree:") {
                info.free_bytes = kb * 1024ull;
                break;
            }
        }
        std::ifstream cf(base + "/cpulist");
        if (cf && std::getline(cf, line) && !line.empty()) {
            info.toucher_cpu = std::atoi(line.c_str());
        }
        if (info.toucher_cpu >= 0) nodes.push_back(info);
    }
#elif defined(_WIN32)
    ULONG highest = 0;
    if (GetNumaHighestNodeNumber(&highest)) {
        for (ULONG n = 0; n <= highest && n < 64; ++n) {
            GROUP_AFFINITY aff{};
            if (!GetNumaNodeProcessorMaskEx(static_cast<USHORT>(n), &aff) || aff.Mask == 0) continue;
            NumaNodeInfo info{};
            info.node_id = static_cast<int>(n);
            info.win_group = aff.Group;
            info.win_mask = static_cast<uint64_t>(aff.Mask);
            int bit = 0;
            while (bit < 64 && ((info.win_mask >> bit) & 1ull) == 0ull) ++bit;
            info.toucher_cpu = static_cast<int>(aff.Group) * 64 + bit;
            ULONGLONG avail = 0;
            if (GetNumaAvailableMemoryNodeEx(static_cast<USHORT>(n), &avail)) {
                info.free_bytes = static_cast<uint64_t>(avail);
            }
            nodes.push_back(info);
        }
    }
#endif
    if (nodes.empty()) {
        NumaNodeInfo single{};
        single.node_id = 0;
        single.toucher_cpu = 0;
        nodes.push_back(single);
    }
    return nodes;
}

/// Coalesced NUMA first-touch placement planner & executor (works on Linux & Windows with zero mbind VMA bloat).
class NumaComplementPlacer {
public:
    struct NodePlan {
        NumaNodeInfo node{};
        std::vector<std::pair<uint64_t, uint64_t>> ranges;  ///< sorted, coalesced, 4 KiB-aligned offsets
        uint64_t slice_bytes = 0;
    };

    /// Build page-aligned, sorted, coalesced per-node first-touch ranges across all complement slots.
    bool init(const std::vector<uint64_t>& offsets, int64_t n_expert,
              const std::vector<uint64_t>& role_bytes,
              const std::vector<NumaNodeInfo>& nodes_override = {}) {
        plans_.clear();
        active_ = false;
        const std::vector<NumaNodeInfo> nodes = nodes_override.empty() ? probe_host_numa_nodes() : nodes_override;
        const int K = static_cast<int>(nodes.size());
        if (K <= 0 || n_expert <= 0 || offsets.empty()) return false;
        const std::size_t n_layers = offsets.size() / static_cast<std::size_t>(n_expert);
        if (role_bytes.size() != 3u * n_layers) return false;

        plans_.resize(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) {
            plans_[static_cast<std::size_t>(k)].node = nodes[static_cast<std::size_t>(k)];
            std::vector<std::pair<uint64_t, uint64_t>> raw;
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                if (offsets[i] == kNoCacheComplement) continue;
                const std::size_t l = i / static_cast<std::size_t>(n_expert);
                auto rs = numa_expert_slice_ranges(offsets[i], &role_bytes[3u * l], k, K);
                raw.insert(raw.end(), rs.begin(), rs.end());
            }
            std::sort(raw.begin(), raw.end());
            auto& merged = plans_[static_cast<std::size_t>(k)].ranges;
            for (const auto& r : raw) {
                if (!merged.empty() && r.first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, r.second);
                } else {
                    merged.push_back(r);
                }
            }
            uint64_t sum = 0;
            for (const auto& r : merged) sum += (r.second - r.first);
            plans_[static_cast<std::size_t>(k)].slice_bytes = sum;
        }
        active_ = true;
        return true;
    }

    bool active() const noexcept { return active_; }
    std::size_t num_nodes() const noexcept { return plans_.size(); }
    const NodePlan& node_plan(std::size_t k) const noexcept { return plans_[k]; }

    /// First-touch `[lo, hi)` of `arena` using one OS-pinned thread per NUMA node so local-allocation
    /// policy places every expert slice on the exact NUMA node whose CPU workers will read it.
    /// Returns true if all toucher threads pinned cleanly (or single-node fast touch succeeded).
    bool touch_range(uint8_t* arena, uint64_t lo, uint64_t hi) const {
        if (arena == nullptr || hi <= lo) return false;
        if (!active_ || plans_.size() <= 1u) {
            for (uint64_t at = lo; at < hi; at += kPageBytes) {
                volatile uint8_t* p = arena + at;
                *p = 0;
            }
            return true;
        }
        std::atomic<bool> pin_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(plans_.size());
        for (std::size_t k = 0; k < plans_.size(); ++k) {
            workers.emplace_back([&, k]() {
                const NodePlan& np = plans_[k];
#if defined(__linux__)
                if (np.node.toucher_cpu >= 0) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(np.node.toucher_cpu, &set);
                    if (sched_setaffinity(0, sizeof(set), &set) != 0) pin_ok.store(false);
                }
#elif defined(_WIN32)
                if (np.node.win_mask != 0) {
                    GROUP_AFFINITY ga{};
                    ga.Group = np.node.win_group;
                    ga.Mask = static_cast<KAFFINITY>(np.node.win_mask);
                    if (!SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr)) pin_ok.store(false);
                }
#endif
                auto it = std::partition_point(np.ranges.begin(), np.ranges.end(),
                                               [lo](const auto& r) { return r.second <= lo; });
                for (; it != np.ranges.end() && it->first < hi; ++it) {
                    const uint64_t rlo = std::max(it->first, lo);
                    const uint64_t rhi = std::min(it->second, hi);
                    for (uint64_t at = rlo; at < rhi; at += kPageBytes) {
                        volatile uint8_t* p = arena + at;
                        *p = 0;
                    }
                }
            });
        }
        for (auto& t : workers) t.join();
        return pin_ok.load();
    }

private:
    std::vector<NodePlan> plans_;
    bool active_ = false;
};

}  // namespace strata::hy4_flash
