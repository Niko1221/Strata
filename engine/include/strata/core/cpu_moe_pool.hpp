// include/strata/core/cpu_moe_pool.hpp - Universal Concurrent CPU-Miss MoE Policy & Online Calibrator.
//
// Applies concurrent VRAM-hit + CPU-miss (+ optional PCIe-DMA) execution universally across ALL GPUs
// and ALL backends (CUDA, HIP, SYCL) whenever effective VRAM expert residency drops below 100% --
// whether on 8-16 GB cards at C1 OR on 24-32 GB cards (RTX 5090 / 4090 / 3090 / R9700 / Arc Pro B70)
// under high concurrency (C8 / C16 / C32), long context (512K-1M), or large quants (UD-Q8_K_XL / Ultra).
//
// Invariants:
//   - Zero overhead when 100% resident (pool_frac >= cpu_on_pool_frac): stays completely dormant
//     (0 worker threads launched, 0 latency added).
//   - Driven by effective runtime pool_frac + measured pinned H2D link bandwidth (link_gbs) +
//     online self-calibration against PCIe DMA copy (never slows down a fast PCIe 5.0 link when DMA wins).
//   - Explicit user override via STRATA_CPU_EXPERTS=auto|0|N (or --cpu-experts) and --pcie-frac always wins.
//   - Pure host C++20 (zero GPU headers): compiles identically in CUDA, HIP, SYCL, and CPU unit tests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::core {

/// Parses Linux sysfs cache size strings such as "98304K", "96M", or "1G" into bytes (0 on failure).
inline uint64_t parse_cache_size_bytes(const char* buf) noexcept {
    if (!buf) return 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(buf, &end, 10);
    if (end == buf || val == 0) return 0;
    if (*end == 'K' || *end == 'k') return (uint64_t) val << 10;
    if (*end == 'M' || *end == 'm') return (uint64_t) val << 20;
    if (*end == 'G' || *end == 'g') return (uint64_t) val << 30;
    return (uint64_t) val;
}

/// Reads the L3 cache size in bytes for a single Linux CPU index from sysfs (0 when unavailable).
inline uint64_t read_cpu_l3_cache_bytes(int cpu) noexcept {
#if defined(__linux__)
    if (cpu < 0) return 0;
    for (int i = 0; i < 6; ++i) {
        char path[128];
        char buf[64];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpu, i);
        std::FILE* fl = std::fopen(path, "r");
        if (!fl) continue;
        const bool is_l3 = (std::fgets(buf, sizeof(buf), fl) != nullptr && buf[0] == '3');
        std::fclose(fl);
        if (!is_l3) continue;

        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/size", cpu, i);
        std::FILE* fs = std::fopen(path, "r");
        if (!fs) continue;
        const bool ok = (std::fgets(buf, sizeof(buf), fs) != nullptr);
        std::fclose(fs);
        if (ok) {
            const uint64_t sz = parse_cache_size_bytes(buf);
            if (sz > 0) return sz;
        }
    }
#else
    (void) cpu;
#endif
    return 0;
}

/// Reads conservative unified L3 cache capacity in bytes across all CPUs allowed by the current process
/// affinity mask on Linux (minimum L3 size across all allowed domains; fails closed to 0 if any allowed
/// CPU's cache metadata cannot be read so partial sysfs visibility never overstates L3 capacity).
/// Returns 0 when unavailable (Windows, macOS, or virtualized/container hosts without cache sysfs).
inline uint64_t detect_l3_cache_bytes() noexcept {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return 0;
    uint64_t min_l3 = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &mask)) continue;
        const uint64_t sz = read_cpu_l3_cache_bytes(cpu);
        if (sz == 0) return 0;
        if (min_l3 == 0 || sz < min_l3) min_l3 = sz;
    }
    return min_l3;
#else
    return 0;
#endif
}

/// Pure policy classifier for `/sys/kernel/mm/transparent_hugepage/defrag`:
/// returns true only for strictly non-stalling policies (`[defer]` or `[never]`), failing closed otherwise.
inline bool thp_defrag_policy_safe(const char* policy) noexcept {
    if (!policy) return false;
    return (std::strstr(policy, "[defer]") != nullptr) || (std::strstr(policy, "[never]") != nullptr);
}

/// Returns true when Linux `/sys/kernel/mm/transparent_hugepage/defrag` explicitly reports `[defer]` or `[never]`.
/// Fails closed (returns false) on Linux when sysfs is unreadable or policy permits synchronous compaction.
/// Returns true on non-Linux hosts.
inline bool thp_defrag_safe() noexcept {
#if defined(__linux__)
    std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
    if (!f) return false;
    char buf[128] = {};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) return false;
    return thp_defrag_policy_safe(buf);
#else
    return true;
#endif
}

/// Computes how many whole CPU-offloaded experts fit into `fill_frac` (default 75%) of unified L3
/// (e.g., ~72 MiB out of 96 MiB 3D V-Cache on AMD Ryzen 7 9800X3D).
inline size_t warm_l3_expert_budget(uint64_t l3_bytes, size_t expert_bytes, double fill_frac = 0.75) noexcept {
    if (l3_bytes == 0 || expert_bytes == 0) return 0;
    const double clamped = (std::max)(0.0, (std::min)(0.95, fill_frac));
    const double usable = (double) l3_bytes * clamped;
    return (size_t) (usable / (double) expert_bytes);
}

/// Lightweight single-writer (pool thread 0) heat tracker separating L3-resident "warm" CPU experts
/// (`_MM_HINT_T0`) from cold DRAM/NVMe streaming experts (`_MM_HINT_NTA` / `PREFETCHNTA`), preventing
/// rare cold sweeps from evicting hot Zipf-skewed experts out of large 3D V-Cache L3.
class WarmL3Tracker {
public:
    void configure(int n_layers, int n_experts, uint64_t l3_bytes, size_t avg_expert_bytes,
                   double fill_frac = 0.75) {
        n_layers_ = (std::max)(0, n_layers);
        n_experts_ = (std::max)(0, n_experts);
        const size_t total = (size_t) n_layers_ * (size_t) n_experts_;
        heat_.assign(total, 0u);
        warm_.assign(total, 0u);
        scratch_.clear();
        warmed_initial_ = 0;
        total_hits_ = 0;
        next_refresh_ = 256;
        next_decay_ = 4096;

        if (total == 0 || l3_bytes == 0 || avg_expert_bytes == 0) {
            configured_ = false;
            all_fit_ = true;
            none_fit_ = false;
            budget_ = 0;
            return;
        }

        budget_ = warm_l3_expert_budget(l3_bytes, avg_expert_bytes, fill_frac);
        configured_ = true;
        if (budget_ == 0) {
            all_fit_ = false;
            none_fit_ = true;
        } else if (budget_ >= total) {
            all_fit_ = true;
            none_fit_ = false;
            std::fill(warm_.begin(), warm_.end(), (uint8_t) 1);
        } else {
            all_fit_ = false;
            none_fit_ = false;
        }
    }

    bool enabled() const noexcept { return configured_; }
    size_t budget() const noexcept { return budget_; }

    /// Records `weight` activations for `(layer, expert)` and periodically refreshes the warm mask.
    void record_hit(int layer, int expert, uint32_t weight = 1) {
        if (!configured_ || all_fit_ || none_fit_) return;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) return;
        const size_t idx = (size_t) layer * (size_t) n_experts_ + (size_t) expert;
        const uint32_t add = weight == 0 ? 1u : weight;
        const uint32_t cur = heat_[idx];
        heat_[idx] = (cur > UINT32_MAX - add) ? UINT32_MAX : (cur + add);

        if (warmed_initial_ < budget_ && warm_[idx] == 0) {
            warm_[idx] = 1;
            ++warmed_initial_;
        }

        ++total_hits_;
        if (total_hits_ >= next_refresh_) {
            refresh();
            next_refresh_ = total_hits_ + 256;
        }
        if (total_hits_ >= next_decay_) {
            for (uint32_t& h : heat_) h >>= 1;
            next_decay_ = total_hits_ + 4096;
        }
    }

    /// Returns true if `(layer, expert)` belongs to the L3-resident warm tier (`_MM_HINT_T0`),
    /// or false if it should stream non-temporally (`_MM_HINT_NTA`) to protect the warm L3 set.
    bool is_warm(int layer, int expert) const noexcept {
        if (!configured_ || all_fit_) return true;
        if (none_fit_) return false;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        return warm_[(size_t) layer * (size_t) n_experts_ + (size_t) expert] != 0;
    }

    /// Selects non-temporal streaming (`true` = PREFETCHNTA) vs warm L3 (`false` = T0) for an active expert.
    /// Returns false (preserve default T0) when unconfigured. Cold-store NVMe experts always stream NTA
    /// and do not consume the resident warm-L3 heat budget.
    bool classify_nta(int layer, int expert, bool is_cold_nvme, uint32_t weight = 1) {
        if (!configured_) return false;
        if (is_cold_nvme) return true;
        record_hit(layer, expert, weight);
        return !is_warm(layer, expert);
    }

    /// Forces an immediate refresh of the warm set from accumulated heat counts.
    void refresh() {
        if (!configured_ || all_fit_ || none_fit_) return;
        scratch_.clear();
        for (uint32_t h : heat_) {
            if (h > 0) scratch_.push_back(h);
        }
        if (scratch_.empty()) return;
        if (scratch_.size() <= budget_) {
            for (size_t i = 0; i < heat_.size(); ++i) warm_[i] = heat_[i] > 0 ? 1u : 0u;
            return;
        }
        const size_t nth = scratch_.size() - budget_;
        std::nth_element(scratch_.begin(), scratch_.begin() + (ptrdiff_t) nth, scratch_.end());
        const uint32_t cutoff = scratch_[nth];

        size_t kept = 0;
        for (size_t i = 0; i < heat_.size(); ++i) {
            if (heat_[i] > cutoff) {
                warm_[i] = 1;
                ++kept;
            } else {
                warm_[i] = 0;
            }
        }
        if (kept < budget_) {
            for (size_t i = 0; i < heat_.size() && kept < budget_; ++i) {
                if (heat_[i] == cutoff && warm_[i] == 0) {
                    warm_[i] = 1;
                    ++kept;
                }
            }
        }
    }

private:
    int n_layers_ = 0;
    int n_experts_ = 0;
    size_t budget_ = 0;
    size_t warmed_initial_ = 0;
    uint64_t total_hits_ = 0;
    uint64_t next_refresh_ = 256;
    uint64_t next_decay_ = 4096;
    bool configured_ = false;
    bool all_fit_ = true;
    bool none_fit_ = false;
    std::vector<uint32_t> heat_;
    std::vector<uint8_t> warm_;
    std::vector<uint32_t> scratch_;
};

enum class CpuExpertsMode : int {
    Auto  = 0,  ///< Dynamic activation from runtime pool_frac + measured link_gbs + online self-calibration
    Off   = 1,  ///< STRATA_CPU_EXPERTS=0|off: prefer 100% GPU PCIe DMA for pinned misses; keep CPU pool dormant
    Fixed = 2,  ///< STRATA_CPU_EXPERTS=N (N >= 1): force concurrent CPU-miss execution with N worker threads
};

struct CpuExpertsConfig {
    CpuExpertsMode mode = CpuExpertsMode::Auto;
    int forced_threads = 0;   ///< > 0 only when mode == CpuExpertsMode::Fixed
};

/// Parses STRATA_CPU_EXPERTS (or --cpu-experts):
///   nullptr / "" / "auto" -> Auto
///   "0" / "off" / "false" / "no" -> Off
///   positive integer N -> Fixed(N) (clamped to [1, 256])
/// Any unrecognized text falls back safely to Auto.
CpuExpertsConfig parse_cpu_experts_env(const char* env) noexcept;

/// Caps default auto CPU-miss worker count on >16-core multi-CCX/NUMA servers to avoid
/// barrier/futex latency spikes on narrow decode misses. Returns 0 when detected_workers <= max_auto_workers
/// (meaning keep ExpertPool's native default untouched), or max_auto_workers when capping applies.
int default_auto_cpu_miss_workers(int detected_workers, int max_auto_workers = 16) noexcept;

/// Thresholds governing universal dynamic CPU-miss activation and online calibration.
struct CpuMoePolicyThresholds {
    double cpu_on_pool_frac = 0.99;   ///< Dormant when pool_frac >= this; active whenever any spill occurs
    double cpu_off_link_gbs = 10.0;   ///< Links >= this (GB/s; PCIe 3.0/4.0/5.0) may switch to pure DMA when CPU pool loses
    double fast_link_ratio  = 0.80;   ///< On very fast links (>= 20 GB/s), jump to pcie_frac=1.0 when link >= ratio * R_cpu and misses fit staging
    double share_ceiling    = 0.95;   ///< Upper clamp for hybrid CPU+PCIe share before DMA-only jump
    double share_floor      = 0.10;   ///< Lower clamp for non-zero hybrid PCIe share
    int    batch_dma_max_rows = 4;    ///< Never drop CPU workers (pcie_frac=1.0) on wide batches where misses exceed staging_cap
};

struct CpuMoeActivationInput {
    CpuExpertsConfig cfg{};
    double pool_frac           = 1.0;   ///< live_gpu_slots / total_expert_pairs in [0.0, 1.0]
    bool   vram_elastic        = false; ///< --vram-elastic: experts can leave VRAM later, so a full cache is planned like a spill (#12834)
    double link_gbs            = 0.0;   ///< measured pinned H2D link speed (GB/s; <= 0 if unprobed)
    int    cpu_workers         = 0;     ///< participating CPU threads (pool workers + host if host_works)
    int    batch_slots         = 0;     ///< configured --batch slots (0/1 = single-slot, >= 2 = concurrent batch)
    int    staging_cap         = 16;    ///< max PCIe blobs GPU staging buffer holds per layer
    bool   discrete_gpu        = true;  ///< false on integrated UMA APUs
    bool   defaults_026        = false; ///< STRATA_DEFAULTS=026 rollback switch
    bool   pcie_explicit       = false; ///< user explicitly passed --pcie-frac
    double explicit_pcie_frac  = -1.0;  ///< user's --pcie-frac value when pcie_explicit == true
    bool   deterministic       = false; ///< --deterministic / STRATA_DETERMINISTIC=1
    bool   pcie_capable        = true;  ///< false when host experts are not PCIe-DMA-accessible (e.g. SYCL xe without --stream-experts)
    bool   user_device_hits    = false; ///< true ONLY when user explicitly set STRATA_VERIFY_DEVICE_HITS
    bool   auto_device_hits    = false; ///< true when per-arch defaults auto-injected STRATA_VERIFY_DEVICE_HITS=1
    bool   pcie_frac_old       = false; ///< STRATA_PCIE_FRAC_DEFAULT=old
    bool   k_rule_on           = true;  ///< pcie_k_rule_default(...)
    bool   hip_build           = false;
    bool   sycl_build          = false;
    double fallback_pcie_frac  = 0.55;  ///< existing probed/base share when link_gbs <= 0 or rollback
    uint64_t l3_cache_bytes    = 0;     ///< unified L3 cache bytes (e.g. 96 MiB on 9800X3D; 0 = unknown/default model)
    CpuMoePolicyThresholds thr{};
};

struct CpuMoeActivationPlan {
    bool   dormant               = true;  ///< true when pool_frac >= cpu_on_pool_frac (0 threads launched, 0 overhead)
    bool   cpu_miss_enabled      = false; ///< true when concurrent CPU-miss execution is active
    bool   self_calibrate        = false; ///< true when CpuMoeMissPool calibrates CPU-miss vs PCIe-DMA online
    bool   override_auto_devhits = false; ///< true when spill on >16 GiB card yields auto-injected DEVICE_HITS to hybrid CPU+PCIe
    double initial_pcie_frac     = 0.0;   ///< initial PCIe share [0.0 .. 1.0] (0.0 = 100% CPU, 1.0 = 100% GPU PCIe DMA)
    int    worker_override       = 0;     ///< > 0 when STRATA_CPU_EXPERTS=N overrides worker count
    const char* reason           = "resident";
};

/// Pure deterministic planner (zero GPU state; directly unit-tested).
CpuMoeActivationPlan plan_cpu_moe_activation(const CpuMoeActivationInput& in) noexcept;

/// Universal online self-calibrator for concurrent CPU-miss vs PCIe-DMA miss splitting.
/// Works identically for single-token decode (C1), speculative DFlash2/MTP verify windows,
/// and concurrent batched decode (C8 / C16 / C32) across CUDA, HIP, and SYCL.
class CpuMoeMissPool {
public:
    void configure(const CpuMoeActivationPlan& plan, double link_gbs, double avg_blob_bytes,
                   int batch_slots, int staging_cap, bool discrete_gpu, bool defaults_026,
                   bool k_rule_on, bool force_cpu_on,
                   const CpuMoePolicyThresholds& thr = {}) noexcept;

    bool   dormant()           const noexcept { return dormant_; }
    bool   cpu_miss_enabled()  const noexcept { return cpu_miss_enabled_; }
    bool   calibrating()       const noexcept { return calib_on_; }
    double link_gbs()          const noexcept { return link_gbs_; }
    double current_pcie_frac() const noexcept { return cur_pcie_frac_; }
    int    current_pcie_num()  const noexcept;
    int    updates()           const noexcept { return updates_; }

    void mark(double ms_run, int64_t jobs) noexcept;

    /// Call after each decode or batch window (C1, DFlash2/MTP verify, or C8/C16/C32 batch).
    /// Returns updated pcie_frac in [0.0, 1.0] when the split should change, or -1.0 when unchanged.
    /// `out_dma_won` is set true when self-calibration determined pure PCIe DMA beats CPU-miss on a fast link.
    double on_window(double ms_run, int64_t jobs, double cur_frac,
                     double* out_tc_us, double* out_cpu_gbs,
                     bool* out_dma_won = nullptr,
                     int active_batch_rows = 1) noexcept;

    void force_share(double pcie_frac) noexcept;
    void stop_calibration() noexcept { calib_on_ = false; }

private:
    bool   dormant_          = true;
    bool   cpu_miss_enabled_ = false;
    bool   calib_on_         = false;
    bool   discrete_         = true;
    bool   defaults_026_     = false;
    bool   k_rule_on_        = true;
    bool   force_cpu_on_     = false;
    int    batch_slots_      = 0;
    int    staging_cap_      = 16;
    double link_gbs_         = 0.0;
    double blob_bytes_       = 0.0;
    double cur_pcie_frac_    = 0.0;
    CpuMoePolicyThresholds thr_{};

    double  mark_ms_   = 0.0;
    int64_t mark_jobs_ = 0;
    double  acc_ms_    = 0.0;
    int64_t acc_jobs_  = 0;
    int64_t acc_rows_  = 0;
    int     acc_win_   = 0;
    int     updates_   = 0;
    // A10 (#11311): require 2 consecutive slow readings before switching to pure DMA, and periodically
    // re-probe the CPU share so transient RAM pressure never disables CPU-miss workers permanently.
    int     slow_dma_streak_   = 0;
    bool    dma_reprobe_wait_  = false;
    bool    dma_reprobe_trial_ = false;
    int     reprobe_countdown_ = 0;
    int     reprobe_interval_  = 256;
    double  prev_hybrid_frac_  = 0.55;
};

}  // namespace strata::core
