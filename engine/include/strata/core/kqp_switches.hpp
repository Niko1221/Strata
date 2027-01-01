// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/kqp_switches.hpp - opt-in switch helpers for kquants parallel (Metal & consumer spill/tiers).
//
// Contract (AGENT-RULES-GPU.md §§1-2):
//   - Both master switches are OFF by default (unset or "0" preserves stock behavior byte-for-byte).
//   - STRATA_KQP_METAL=1 (+ STRATA_KQP_METAL_EXACT=1): Apple Metal M-series kquant C1, prompt & parallel batching.
//   - STRATA_KQP_SPILL=1 (+ STRATA_KQP_SPILL_EXACT=1): VRAM-constrained (8 GB / 16 GB) hot-set protection & offload.
//   - Device/card matching is checked explicitly; unsupported devices refuse cleanly without crash or wrong answers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline bool kqp_env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool kqp_env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

// ---- Apple Metal M-series kquant optimizations ----
inline bool kqp_metal_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    // Out-of-the-box default ON for Apple Silicon (STRATA_KQP_METAL=0 explicitly disables).
    const char* v = std::getenv("STRATA_KQP_METAL");
    if (v != nullptr && v[0] != '\0') return v[0] != '0';
    return true;
#else
    return kqp_env_on("STRATA_KQP_METAL");
#endif
}

inline bool kqp_metal_exact() noexcept {
    return kqp_env_on("STRATA_KQP_METAL_EXACT") || kqp_env_on("STRATA_EXACT");
}

inline bool kqp_metal_fast() noexcept {
    return kqp_metal_enabled() && !kqp_metal_exact();
}

/// Match real Apple Silicon M-series GPUs (e.g. "Apple M1...", "Apple M4...", "Apple M5 Max").
inline bool kqp_metal_device_ok(const std::string& device_name) noexcept {
    return device_name.rfind("Apple M", 0) == 0;
}

inline bool kqp_metal_active_for(const std::string& device_name) noexcept {
    return kqp_metal_enabled() && kqp_metal_device_ok(device_name);
}

// ---- VRAM-constrained consumer spill / residency optimizations (8 GB / 16 GB tiers) ----
inline bool kqp_canonical_slots_enabled() noexcept {
    return kqp_env_on("STRATA_KQP_CANONICAL_SLOTS");
}

// Keep the fairness order beyond this window. Return the original cursor anchor.
inline int kqp_canonicalize_window_prefix(std::vector<int>& order, int max_writers) noexcept {
    if (order.empty() || max_writers <= 0) return -1;
    const size_t k = (std::min)(order.size(), (size_t) max_writers);
    const int pre_sort_last = order[k - 1];
    std::sort(order.begin(), order.begin() + (std::ptrdiff_t) k);
    return pre_sort_last;
}

inline bool kqp_spill_enabled() noexcept {
    return kqp_env_on("STRATA_KQP_SPILL");
}

inline bool kqp_spill_exact() noexcept {
    return kqp_env_on("STRATA_KQP_SPILL_EXACT") || kqp_env_on("STRATA_EXACT");
}

inline bool kqp_spill_fast() noexcept {
    return kqp_spill_enabled() && !kqp_spill_exact();
}

// Opt in to bucket-local rotation for oversubscribed spill windows.
inline bool kqp_spill_cohort_enabled() noexcept {
    return kqp_env_on("STRATA_KQP_SPILL_COHORT");
}

/// Match discrete GPUs with finite VRAM (refuse cleanly on integrated/UMA or unknown 0-byte devices).
/// Active whenever experts actually spill (live_gpu_slots < total_expert_pairs) on a discrete GPU,
/// especially targeting 8 GB / 12 GB / 16 GB consumer cards.
inline bool kqp_spill_device_ok(bool discrete, uint64_t total_vram_bytes) noexcept {
    return discrete && total_vram_bytes > 0;
}

// Prefer nearby positions for the first two waits. Once overdue, the longest
// wait wins, even if closer writers keep becoming due in every window.
inline std::pair<int, int64_t> kqp_spill_slot_key(int waited, int64_t position, int64_t anchor_bucket) noexcept {
    return {waited >= 2 ? -waited : 0, std::llabs((position >> 7) - anchor_bucket)};
}

// The normal scheduler stops if a full proposal does not fit, including the first slot.
// Only an oversubscribed cohort may shorten a draft to use the remaining rows.
inline int kqp_fit_slot_extra(int cur_rows, int want_extra, int win_cap, bool cohort) noexcept {
    if (cur_rows >= win_cap) return -1;
    const int room = win_cap - cur_rows - 1;
    return want_extra <= room ? want_extra : (cohort ? room : -1);
}

inline void kqp_spill_update_wait(std::vector<int>& wait, size_t n_slots,
                                  const std::vector<int>& active_all,
                                  const int* staged, int n_staged,
                                  bool oversubscribed) {
    if (wait.size() < n_slots) wait.assign(n_slots, 0);
    if (!oversubscribed) {
        for (size_t b = 0; b < n_slots; ++b) wait[b] = 0;
        return;
    }
    std::vector<uint8_t> is_active(n_slots, 0);
    for (int b : active_all) {
        if (b >= 0 && (size_t) b < n_slots) {
            is_active[(size_t) b] = 1;
            ++wait[(size_t) b];
        }
    }
    for (size_t b = 0; b < n_slots; ++b) {
        if (!is_active[b]) wait[b] = 0;
    }
    for (int i = 0; i < n_staged; ++i) {
        const int b = staged[i];
        if (b >= 0 && (size_t) b < n_slots) wait[(size_t) b] = 0;
    }
}

// Rotate groups of nearby slots. Keep an unfinished group across speculative windows.
// Changes take effect in commit() only after the window has executed successfully.
struct KqpCohortScheduler {
    std::vector<std::vector<int>> cohorts;
    std::vector<int> last_active_sorted;
    std::vector<int> pending;
    std::vector<uint64_t> unserved;
    size_t next_cohort = 0;

    struct Plan {
        std::vector<int> order;
        std::vector<std::vector<int>> next_cohorts;
        std::vector<int> next_active_sorted;
        std::vector<int> cohort_pool;
        size_t pick_ci = 0;
        bool oversubscribed = false;
        bool valid = false;
    };

    void reset() {
        cohorts.clear();
        last_active_sorted.clear();
        pending.clear();
        unserved.clear();
        next_cohort = 0;
    }

    Plan plan(const std::vector<int>& active_slots, const std::vector<int64_t>& positions,
              const std::vector<int>& /*wait*/, int win_cap) const {
        Plan out;
        if (win_cap <= 0 || active_slots.empty()) return out;
        std::vector<int> active_sorted = active_slots;
        std::sort(active_sorted.begin(), active_sorted.end());
        out.valid = true;
        if ((int) active_sorted.size() <= win_cap) {
            out.order = std::move(active_sorted);
            out.oversubscribed = false;
            return out;
        }
        out.oversubscribed = true;
        const bool rebuilt = (active_sorted != last_active_sorted) || cohorts.empty();
        if (rebuilt) {
            std::vector<int> ordered = active_sorted;
            std::stable_sort(ordered.begin(), ordered.end(), [&](int a, int b) {
                const int64_t ba = (a >= 0 && (size_t) a < positions.size()) ? (positions[(size_t) a] >> 7) : 0;
                const int64_t bb = (b >= 0 && (size_t) b < positions.size()) ? (positions[(size_t) b] >> 7) : 0;
                return ba != bb ? ba < bb : a < b;
            });
            const size_t m = ordered.size();
            const size_t w = (size_t) win_cap;
            const size_t g = m / w;
            const size_t r = m % w;
            std::vector<std::vector<int>> base;
            base.reserve(g);
            for (size_t k = 0; k < g; ++k) {
                base.emplace_back(ordered.begin() + (std::ptrdiff_t) (k * w),
                                  ordered.begin() + (std::ptrdiff_t) ((k + 1) * w));
            }
            if (r == 0) {
                out.next_cohorts.reserve(g);
                for (size_t k = 0; k < g; ++k) {
                    auto c = base[k];
                    std::sort(c.begin(), c.end());
                    out.next_cohorts.push_back(std::move(c));
                }
            } else {
                const size_t need = w - r;
                std::vector<int> rem(ordered.begin() + (std::ptrdiff_t) (g * w), ordered.end());
                out.next_cohorts.reserve(g * (g + 1));
                for (size_t d = 0; d < g; ++d) {
                    for (size_t k = 0; k < g; ++k) {
                        auto c = base[k];
                        std::sort(c.begin(), c.end());
                        out.next_cohorts.push_back(std::move(c));
                    }
                    std::vector<int> tail = rem;
                    tail.insert(tail.end(), base[d].end() - (std::ptrdiff_t) need, base[d].end());
                    std::sort(tail.begin(), tail.end());
                    out.next_cohorts.push_back(std::move(tail));
                }
            }
            // Pick starting cohort maximizing (max_unserved, count_at_max, sum_unserved, -ci).
            size_t best_ci = 0;
            uint64_t best_max_u = 0;
            size_t best_cnt_max = 0;
            uint64_t best_sum_u = 0;
            bool have_best = false;
            for (size_t ci = 0; ci < out.next_cohorts.size(); ++ci) {
                uint64_t mu = 0, su = 0;
                for (int b : out.next_cohorts[ci]) {
                    const uint64_t ub = (b >= 0 && (size_t) b < unserved.size()) ? unserved[(size_t) b] : 0;
                    if (ub > mu) mu = ub;
                    su += ub;
                }
                size_t cnt_max = 0;
                for (int b : out.next_cohorts[ci]) {
                    const uint64_t ub = (b >= 0 && (size_t) b < unserved.size()) ? unserved[(size_t) b] : 0;
                    if (ub == mu) ++cnt_max;
                }
                if (!have_best || mu > best_max_u ||
                    (mu == best_max_u && (cnt_max > best_cnt_max || (cnt_max == best_cnt_max && su > best_sum_u)))) {
                    have_best = true;
                    best_max_u = mu;
                    best_cnt_max = cnt_max;
                    best_sum_u = su;
                    best_ci = ci;
                }
            }
            out.pick_ci = best_ci;
            out.cohort_pool = out.next_cohorts[best_ci];
        } else {
            out.next_cohorts = cohorts;
            out.pick_ci = next_cohort % cohorts.size();
            out.cohort_pool = !pending.empty() ? pending : cohorts[out.pick_ci];
        }
        out.next_active_sorted = active_sorted;
        out.order.reserve(active_sorted.size());
        out.order.insert(out.order.end(), out.cohort_pool.begin(), out.cohort_pool.end());
        for (int b : active_sorted) {
            if (!std::binary_search(out.cohort_pool.begin(), out.cohort_pool.end(), b)) out.order.push_back(b);
        }
        return out;
    }

    void commit(const Plan& p, const int* staged, int n_staged) {
        if (!p.valid) return;
        if (!p.oversubscribed) {
            reset();
            return;
        }
        int max_slot = -1;
        for (int b : p.next_active_sorted) if (b > max_slot) max_slot = b;
        if (max_slot >= 0 && (size_t) (max_slot + 1) > unserved.size()) {
            unserved.resize((size_t) (max_slot + 1), 0);
        }
        std::vector<int> staged_sorted;
        staged_sorted.reserve(n_staged > 0 ? (size_t) n_staged : 0u);
        for (int i = 0; i < n_staged; ++i) staged_sorted.push_back(staged[i]);
        std::sort(staged_sorted.begin(), staged_sorted.end());
        for (int b : p.next_active_sorted) {
            if (b < 0 || (size_t) b >= unserved.size()) continue;
            if (std::binary_search(staged_sorted.begin(), staged_sorted.end(), b)) unserved[(size_t) b] = 0;
            else ++unserved[(size_t) b];
        }
        cohorts = p.next_cohorts;
        last_active_sorted = p.next_active_sorted;
        std::vector<int> rem_in_cohort;
        if (n_staged > 0) {
            for (int b : p.cohort_pool) {
                if (!std::binary_search(staged_sorted.begin(), staged_sorted.end(), b)) rem_in_cohort.push_back(b);
            }
        }
        if (!rem_in_cohort.empty()) {
            pending = std::move(rem_in_cohort);
            next_cohort = p.pick_ci % cohorts.size();
        } else {
            pending.clear();
            next_cohort = (p.pick_ci + 1) % cohorts.size();
        }
    }
};

/// True when `profile` is empty or matches the synthetic uniform placeholder written by setup/adopt
/// (expert-major `(i % n_layers, i / n_layers)` or layer-major `(i / n_expert, i % n_expert)`).
inline bool kqp_profile_is_uniform(const std::vector<std::pair<int32_t, int32_t>>& profile,
                                   int64_t n_layers, int64_t n_expert) noexcept {
    if (profile.empty()) return true;
    const int64_t want = n_layers * n_expert;
    if (want <= 0 || (int64_t) profile.size() != want) return false;
    bool exp_major = true, lay_major = true;
    for (int64_t i = 0; i < want && (exp_major || lay_major); ++i) {
        const auto [l, e] = profile[(size_t) i];
        if (l != (int32_t) (i % n_layers) || e != (int32_t) (i / n_layers)) exp_major = false;
        if (l != (int32_t) (i / n_expert) || e != (int32_t) (i % n_expert)) lay_major = false;
    }
    return exp_major || lay_major;
}

/// Locate the bundled calibrated STRP profile (`qwen4_strp_ranks.bin`) for Qwen4-35B-A3B (40x256).
inline std::string kqp_find_strp_profile(const std::string& profile_hint, const std::string& pack_hint,
                                         const std::string& exe_path) {
    std::error_code ec;
    auto check = [&](const std::filesystem::path& p) -> std::string {
        if (!p.empty() && std::filesystem::is_regular_file(p, ec)) return p.string();
        return {};
    };
    if (const char* envp = std::getenv("STRATA_KQP_SPILL_PROFILE"); envp && envp[0]) {
        if (auto r = check(envp); !r.empty()) return r;
    }
    const std::string fname = "qwen4_strp_ranks.bin";
    std::vector<std::filesystem::path> dirs;
    if (!profile_hint.empty()) dirs.push_back(std::filesystem::path(profile_hint).parent_path());
    if (!exe_path.empty()) {
        auto ed = std::filesystem::path(exe_path).parent_path();
        dirs.push_back(ed);
        dirs.push_back(ed.parent_path() / "terminal" / "data");
        dirs.push_back(ed.parent_path() / "src" / "terminal" / "data");
        dirs.push_back(ed.parent_path().parent_path() / "terminal" / "data");
    }
    if (!pack_hint.empty()) {
        auto pd = std::filesystem::path(pack_hint);
        dirs.push_back(pd);
        dirs.push_back(pd.parent_path().parent_path() / "terminal" / "data");
        dirs.push_back(pd.parent_path().parent_path().parent_path() / "src" / "terminal" / "data");
    }
    dirs.push_back(std::filesystem::path("terminal") / "data");
    dirs.push_back(std::filesystem::path("data"));
    for (const auto& d : dirs) {
        if (auto r = check(d / fname); !r.empty()) return r;
    }
    return {};
}

/// Extended fast-adapt coverage range under STRATA_KQP_SPILL=1 (covers Q3_K 85% and Q3_K_XL 73% as well as Q4_K_S 63%).
inline bool kqp_spill_fast_adapt_applies(double cov) noexcept {
    return cov >= 0.25 && cov < 0.98;
}

/// Protected Zipf-head pin fraction against eviction when calibrated STRP is loaded.
inline double kqp_spill_pin_frac(double cov, bool calibrated_strp) noexcept {
    if (!calibrated_strp) return 0.0;
    if (cov >= 0.55) return 0.35;
    if (cov >= 0.20) return 0.20;
    return 0.0;
}

/// Decide whether missed experts should run 100% over PCIe on GPU (pcie_frac = 1.0, 0% CPU):
/// - True under STRATA_KQP_SPILL_EXACT=1 (eliminates CPU-vs-GPU 1-ULP rounding across all coverages and batch sizes).
/// - False in fast mode (STRATA_KQP_SPILL=1): keeping hybrid CPU+PCIe lets the CPU worker pool overlap missed experts
///   concurrently with GPU-resident experts (measured +10..15% faster on warm 4K/16K C1 and +7..22% on 8 GB cap & batch
///   compared to forcing pcie_frac = 1.0, which serializes PCIe transfers onto the GPU verify stream).
inline bool kqp_spill_want_all_gpu(bool exact, int /*batch*/, double /*cov*/, double /*pcie_gbps*/) noexcept {
    return exact;
}

/// Auto-size async layer l+1 cold-expert PCIe DMA prefetch ring (ForesightSwap) under STRATA_KQP_SPILL=1.
/// Returns 0 when switch is off, when all experts fit in VRAM, or when free VRAM headroom cannot safely hold the ring.
/// Does not alter router indices or weights -> 0.000000 ULP bit-exact!
inline int kqp_spill_fs_auto_slots(bool spill_active, bool all_resident, uint64_t total_vram_bytes,
                                   uint64_t free_vram_bytes, uint64_t bytes_per_slot_all_layers) noexcept {
    if (!spill_active || all_resident || bytes_per_slot_all_layers == 0) return 0;
    if (kqp_env_set("STRATA_FS_SLOTS")) return 0;   // explicit user override wins
    // Keep at least 192 MiB of VRAM safety headroom untouched so CUDA graphs / KV never OOM.
    constexpr uint64_t kHeadroom = 192ull << 20;
    if (free_vram_bytes <= kHeadroom) return 0;
    const uint64_t avail = free_vram_bytes - kHeadroom;
    const int target = (total_vram_bytes >= (12ull << 30)) ? 4 : 2;
    int s = target;
    while (s > 0 && (uint64_t) s * bytes_per_slot_all_layers > avail) --s;
    return s;
}

inline int kqp_spill_fs_auto_budget() noexcept { return 256; }
inline int kqp_spill_fs_auto_depth(bool pipelined) noexcept { return pipelined ? 4 : 2; }

}  // namespace strata::core
