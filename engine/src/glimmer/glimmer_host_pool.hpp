#pragma once
// engine/src/glimmer/glimmer_host_pool.hpp - Persistent pinned CPU worker pool for host FFN slices.
//
// Features:
//   - Lock-free/futex-style spin-wait wakeup (short busy-spin, then condition_variable park).
//   - Thread affinity pinning to physical cores (best-effort on Windows/Linux).
//   - Linux cgroup v1+v2 CPU quota clamping: min(physical_cores, cgroup_quota) - 1
//     (reserves 1 core for GPU kernel submission).
//   - Windows commit-charge + Linux cgroup v1+v2 host RAM probe (probe_host_ram_budget()).
//   - Per-job (request_id, layer, slot, epoch) tagging for instant safe cancellation without
//     ever invoking CUDA driver APIs from worker threads.

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace strata::glimmer {

struct HostRamBudget {
    uint64_t total_physical_bytes = 0;
    uint64_t available_physical_bytes = 0;
    uint64_t commit_available_bytes = 0;  // Windows commit charge headroom (or available RAM on Linux)
    uint64_t cgroup_limit_bytes = 0;      // 0 = unconstrained
    uint64_t cgroup_used_bytes = 0;
    uint64_t usable_budget_bytes = 0;     // Conservative min across physical, commit, and cgroup headroom
    uint64_t safe_pin_ceiling_bytes = 0;  // Safe ceiling for cudaHostAlloc pinned memory before pageable fallback
    bool cgroup_constrained = false;
};

struct HostJobTag {
    uint64_t request_id = 0;
    int32_t layer = -1;
    int32_t slot = -1;
    uint64_t epoch = 0;
};

namespace host_pool_detail {

inline bool read_u64_file(const char* path, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s;
    if (!(f >> s)) return false;
    if (s == "max") return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    if (endp == s.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool read_stat_key(const char* path, const char* target_key, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string key;
    uint64_t val = 0;
    while (f >> key >> val) {
        if (key == target_key) {
            out = val;
            return true;
        }
    }
    return false;
}

inline std::string read_cgroup_v2_dir() {
#if defined(__linux__)
    std::ifstream f("/proc/self/cgroup");
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() >= 3 && line[0] == '0' && line[1] == ':' && line[2] == ':') {
            std::string rel = line.substr(3);
            while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
            while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n' || rel.back() == '/')) rel.pop_back();
            if (!rel.empty()) return std::string("/sys/fs/cgroup/") + rel;
            return "/sys/fs/cgroup";
        }
    }
#endif
    return "/sys/fs/cgroup";
}

inline int read_cgroup_cpu_quota() {
#if defined(__linux__)
    // cgroup v2: walk from process cgroup dir up to /sys/fs/cgroup for cpu.max -> "<quota> <period>"
    {
        std::string dir = read_cgroup_v2_dir();
        int min_cores = 0;
        for (int depth = 0; depth < 16; ++depth) {
            std::ifstream f(dir + "/cpu.max");
            if (f) {
                std::string q_str;
                uint64_t period = 0;
                if ((f >> q_str >> period) && q_str != "max" && period > 0) {
                    uint64_t quota = std::strtoull(q_str.c_str(), nullptr, 10);
                    if (quota > 0) {
                        int cores = static_cast<int>((quota + period - 1) / period);
                        if (cores >= 1 && (min_cores == 0 || cores < min_cores)) min_cores = cores;
                    }
                }
            }
            if (dir == "/sys/fs/cgroup" || dir.size() <= 14) break;
            const auto slash = dir.rfind('/');
            if (slash == std::string::npos || slash < 14) break;
            dir.resize(slash);
        }
        if (min_cores >= 1) return min_cores;
    }
    // cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    {
        std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        if (fq && fp) {
            int64_t quota = -1;
            int64_t period = 0;
            if ((fq >> quota) && (fp >> period) && quota > 0 && period > 0) {
                int cores = static_cast<int>((quota + period - 1) / period);
                if (cores >= 1) return cores;
            }
        }
    }
#endif
    return 0;
}

inline std::vector<int> detect_physical_cpu_ids() {
    std::vector<int> out;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD off = 0;
            while (off < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                    const GROUP_AFFINITY& ga = info->Processor.GroupMask[0];
                    if (ga.Group == 0 && ga.Mask != 0) {
                        int bit = 0;
                        KAFFINITY m = ga.Mask;
                        while ((m & KAFFINITY{1}) == 0 && bit < 64) {
                            m >>= 1;
                            ++bit;
                        }
                        if (bit < 64) out.push_back(bit);
                    }
                }
                if (info->Size == 0) break;
                off += info->Size;
            }
        }
    }
#elif defined(__linux__)
    // Pick the first allowed, online logical CPU per unique (package, die, core)
    // so worker pinning spreads across distinct physical cores instead of colliding
    // on SMT siblings or targeting CPUs disallowed by taskset / cgroup cpusets (#12094).
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    std::vector<std::tuple<int, int, int>> seen;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (have_affinity && !CPU_ISSET(cpu, &allowed)) continue;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        std::ifstream fon(base + "/online");
        if (fon) {
            int is_on = 1;
            if ((fon >> is_on) && is_on == 0) continue;
        }
        std::ifstream fpkg(base + "/topology/physical_package_id");
        std::ifstream fcore(base + "/topology/core_id");
        if (!fpkg || !fcore) continue;
        int pkg = 0, cid = 0;
        if (!((fpkg >> pkg) && (fcore >> cid))) continue;
        int die = 0;
        std::ifstream fdie(base + "/topology/die_id");
        if (fdie) {
            int parsed_die = 0;
            if (fdie >> parsed_die) die = parsed_die;
        }
        const auto key = std::make_tuple(pkg, die, cid);
        if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
            seen.push_back(key);
            out.push_back(cpu);
        }
    }
#endif
    return out;
}

inline std::vector<int> detect_physical_core_cpus() {
    return detect_physical_cpu_ids();
}

inline int detect_physical_cores() {
    auto cpus = detect_physical_core_cpus();
    if (!cpus.empty()) return static_cast<int>(cpus.size());
    unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
}

inline void pin_current_thread(int core_index) {
#if defined(_WIN32)
    DWORD_PTR mask = (core_index >= 0 && core_index < 64) ? (DWORD_PTR{1} << core_index) : 0;
    if (mask != 0) SetThreadAffinityMask(GetCurrentThread(), mask);
#elif defined(__linux__)
    if (core_index >= 0 && core_index < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core_index, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#else
    (void)core_index;
#endif
}

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

} // namespace host_pool_detail

// Computes safe worker count: min(physical_cores, cgroup_quota) - 1, clamped to >= 1.
inline int recommended_host_worker_count(int requested_max = 0) {
    const int phys = host_pool_detail::detect_physical_cores();
    const int cg = host_pool_detail::read_cgroup_cpu_quota();
    int effective = (cg > 0) ? std::min(phys, cg) : phys;
    int workers = std::max(1, effective - 1);
    if (requested_max > 0) workers = std::min(workers, requested_max);
    return workers;
}

// Probes physical RAM, OS commit-charge headroom (Windows), and Linux cgroup v1+v2 memory limits.
inline HostRamBudget probe_host_ram_budget() {
    HostRamBudget b;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        b.total_physical_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        b.available_physical_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        b.commit_available_bytes = static_cast<uint64_t>(ms.ullAvailPageFile);
        b.usable_budget_bytes = std::min(b.available_physical_bytes, b.commit_available_bytes);
    }
#elif defined(__linux__)
    uint64_t mem_total_kb = 0, mem_avail_kb = 0, mem_free_kb = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        uint64_t val = 0;
        while (f >> key >> val >> unit) {
            if (key == "MemTotal:") mem_total_kb = val;
            else if (key == "MemAvailable:") mem_avail_kb = val;
            else if (key == "MemFree:") mem_free_kb = val;
        }
    }
    b.total_physical_bytes = mem_total_kb * 1024ull;
    b.available_physical_bytes = (mem_avail_kb > 0 ? mem_avail_kb : mem_free_kb) * 1024ull;
    b.commit_available_bytes = b.available_physical_bytes;
    b.usable_budget_bytes = b.available_physical_bytes;

    // cgroup v2 memory limits: walk from process cgroup (/proc/self/cgroup) up to /sys/fs/cgroup
    // so bare-metal systemd slices/units (MemoryHigh / MemoryMax) are respected, not just containers.
    uint64_t limit = 0, used = 0;
    {
        std::string dir = host_pool_detail::read_cgroup_v2_dir();
        uint64_t tightest_avail = UINT64_MAX;
        uint64_t tightest_limit = 0;
        uint64_t tightest_used = 0;
        bool found_v2 = false;
        for (int depth = 0; depth < 16; ++depth) {
            uint64_t lim_max = 0, lim_high = 0, lim = 0;
            const bool has_max = host_pool_detail::read_u64_file((dir + "/memory.max").c_str(), lim_max);
            const bool has_high = host_pool_detail::read_u64_file((dir + "/memory.high").c_str(), lim_high);
            if (has_max && has_high) lim = std::min(lim_max, lim_high);
            else if (has_max) lim = lim_max;
            else if (has_high) lim = lim_high;
            if (lim > 0) {
                uint64_t cur = 0, inact = 0;
                host_pool_detail::read_u64_file((dir + "/memory.current").c_str(), cur);
                host_pool_detail::read_stat_key((dir + "/memory.stat").c_str(), "inactive_file", inact);
                const uint64_t eff = (cur > inact) ? (cur - inact) : 0ull;
                const uint64_t avail = (lim > eff) ? (lim - eff) : 0ull;
                if (!found_v2 || avail < tightest_avail) {
                    found_v2 = true;
                    tightest_avail = avail;
                    tightest_limit = lim;
                    tightest_used = eff;
                }
            }
            if (dir == "/sys/fs/cgroup" || dir.size() <= 14) break;
            const auto slash = dir.rfind('/');
            if (slash == std::string::npos || slash < 14) break;
            dir.resize(slash);
        }
        if (found_v2) {
            b.cgroup_constrained = true;
            b.cgroup_limit_bytes = tightest_limit;
            b.cgroup_used_bytes = tightest_used;
            b.usable_budget_bytes = std::min(b.usable_budget_bytes, tightest_avail);
        }
    }
    if (!b.cgroup_constrained && host_pool_detail::read_u64_file(
                   "/sys/fs/cgroup/memory/memory.limit_in_bytes", limit)) {
        // Ignore sentinel values >= 2^60 used by unconstrained cgroup v1 hosts.
        if (limit < (uint64_t{1} << 60)) {
            host_pool_detail::read_u64_file(
                "/sys/fs/cgroup/memory/memory.usage_in_bytes", used);
            uint64_t inactive_file = 0;
            if (!host_pool_detail::read_stat_key(
                    "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file", inactive_file)) {
                host_pool_detail::read_stat_key(
                    "/sys/fs/cgroup/memory/memory.stat", "inactive_file", inactive_file);
            }
            const uint64_t eff_used = (used > inactive_file) ? (used - inactive_file) : 0ull;
            b.cgroup_constrained = true;
            b.cgroup_limit_bytes = limit;
            b.cgroup_used_bytes = eff_used;
            uint64_t cg_avail = (limit > eff_used) ? (limit - eff_used) : 0;
            b.usable_budget_bytes = std::min(b.usable_budget_bytes, cg_avail);
        }
    }
#else
    // Portable conservative fallback if neither Windows nor Linux.
    b.usable_budget_bytes = 0;
#endif
    // Compute conservative safe ceiling for pinned host memory (cudaHostAlloc):
    // Windows WDDM requires >= 2 GiB unpinned headroom and <= 40% pinned; Linux allows <= 60%.
    constexpr uint64_t kPinReserve = 2ull * 1024ull * 1024ull * 1024ull;
    const uint64_t after_res = (b.usable_budget_bytes > kPinReserve) ? (b.usable_budget_bytes - kPinReserve) : 0ull;
#if defined(_WIN32)
    b.safe_pin_ceiling_bytes = std::min<uint64_t>(after_res, (b.usable_budget_bytes * uint64_t{40}) / uint64_t{100});
#else
    b.safe_pin_ceiling_bytes = std::min<uint64_t>(after_res, (b.usable_budget_bytes * uint64_t{60}) / uint64_t{100});
#endif
    return b;
}

// Persistent pinned CPU threadpool with zero CUDA calls from workers.
// Supports spin-wait wakeup, a single-phase reusable spin barrier across workers, and instant
// epoch/request/slot cancellation checks.
class HostFfnPool {
public:
    using TaskFn = std::function<void(int worker_id, int n_workers)>;

    explicit HostFfnPool(int n_workers = 0, bool pin_threads = true, int spin_iters = 16384)
        : n_workers_(n_workers > 0 ? n_workers : recommended_host_worker_count()),
          pin_threads_(pin_threads),
          spin_iters_(spin_iters),
          core_cpus_(host_pool_detail::detect_physical_core_cpus()) {
        if (n_workers_ <= 1) {
            n_workers_ = 1;
            return;
        }
        // Spawn (n_workers_ - 1) background workers; caller participates as worker 0.
        workers_.reserve(static_cast<size_t>(n_workers_ - 1));
        for (int i = 1; i < n_workers_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    HostFfnPool(const HostFfnPool&) = delete;
    HostFfnPool& operator=(const HostFfnPool&) = delete;

    ~HostFfnPool() {
        shutdown();
    }

    int num_workers() const noexcept { return n_workers_; }

    // Monotonic global epoch counter used for instant safe cancellation.
    uint64_t current_epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    uint64_t advance_epoch() noexcept {
        return epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    void cancel_request(uint64_t request_id) noexcept {
        cancelled_request_id_.store(request_id, std::memory_order_release);
    }

    void cancel_slot(int32_t slot) noexcept {
        cancelled_slot_.store(slot, std::memory_order_release);
    }

    void clear_cancellations() noexcept {
        cancelled_request_id_.store(0, std::memory_order_release);
        cancelled_slot_.store(-1, std::memory_order_release);
    }

    bool is_cancelled(const HostJobTag& tag) const noexcept {
        if (tag.epoch != 0 && tag.epoch < epoch_.load(std::memory_order_acquire)) return true;
        if (tag.request_id != 0 &&
            tag.request_id == cancelled_request_id_.load(std::memory_order_acquire)) {
            return true;
        }
        if (tag.slot >= 0 && tag.slot == cancelled_slot_.load(std::memory_order_acquire)) {
            return true;
        }
        return false;
    }

    // Reusable spin barrier for workers participating in the current dispatch.
    void barrier(int /*phase*/ = 0) noexcept {
        if (n_workers_ <= 1) return;
        const uint64_t gen = barrier_gen_.load(std::memory_order_acquire);
        const int arrived = barrier_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (arrived == n_workers_) {
            barrier_count_.store(0, std::memory_order_relaxed);
            barrier_gen_.fetch_add(1, std::memory_order_release);
            return;
        }
        int spins = 0;
        while (barrier_gen_.load(std::memory_order_acquire) == gen) {
            if (++spins < spin_iters_) host_pool_detail::cpu_pause();
            else std::this_thread::yield();
        }
    }

    static void barrier_trampoline(void* ctx, int phase) noexcept {
        static_cast<HostFfnPool*>(ctx)->barrier(phase);
    }

    // Runs `fn(worker_id, n_workers)` synchronously across worker 0 (caller) + background workers.
    // Returns false if `tag` was already cancelled before dispatch.
    bool dispatch(const HostJobTag& tag, TaskFn fn) {
        if (is_cancelled(tag)) return false;
        if (n_workers_ <= 1) {
            fn(0, 1);
            return !is_cancelled(tag);
        }
        std::lock_guard<std::mutex> dispatch_guard(dispatch_mu_);
        current_tag_ = tag;
        current_fn_ = std::move(fn);
        barrier_count_.store(0, std::memory_order_relaxed);
        pending_workers_.store(n_workers_ - 1, std::memory_order_release);
        job_seq_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
        }
        wait_cv_.notify_all();

        // Caller participates as worker 0.
        if (!is_cancelled(current_tag_)) {
            current_fn_(0, n_workers_);
        }

        // Wait for all background workers to complete this job.
        int spins = 0;
        while (pending_workers_.load(std::memory_order_acquire) > 0) {
            if (++spins < spin_iters_) host_pool_detail::cpu_pause();
            else std::this_thread::yield();
        }
        current_fn_ = nullptr;
        return !is_cancelled(tag);
    }

    void shutdown() {
        bool expected = false;
        if (!stop_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
        }
        wait_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

private:
    void worker_loop(int worker_id) {
        if (pin_threads_) {
            // Pin each background worker to a distinct physical core (leaving core_cpus_[0]
            // available for the caller / GPU submission thread). Oversubscribed workers beyond
            // the physical core list stay unpinned instead of wrapping back onto core 0 (#12094).
            if (!core_cpus_.empty()) {
                if (static_cast<size_t>(worker_id) < core_cpus_.size()) {
                    host_pool_detail::pin_current_thread(core_cpus_[static_cast<size_t>(worker_id)]);
                }
            } else {
                host_pool_detail::pin_current_thread(worker_id);
            }
        }
        uint64_t seen_seq = 0;
        while (true) {
            int spins = 0;
            while (!stop_.load(std::memory_order_acquire) &&
                   job_seq_.load(std::memory_order_acquire) == seen_seq) {
                if (++spins < spin_iters_) {
                    host_pool_detail::cpu_pause();
                } else {
                    std::unique_lock<std::mutex> lk(wait_mu_);
                    wait_cv_.wait(lk, [this, seen_seq]() {
                        return stop_.load(std::memory_order_acquire) ||
                               job_seq_.load(std::memory_order_acquire) != seen_seq;
                    });
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) break;
            const uint64_t seq = job_seq_.load(std::memory_order_acquire);
            if (seq == seen_seq) continue;
            seen_seq = seq;

            if (!is_cancelled(current_tag_) && current_fn_) {
                current_fn_(worker_id, n_workers_);
            }
            pending_workers_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int n_workers_ = 1;
    bool pin_threads_ = true;
    int spin_iters_ = 16384;
    std::vector<int> core_cpus_;

    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_seq_{0};
    std::atomic<int> pending_workers_{0};

    std::atomic<uint64_t> barrier_gen_{0};
    std::atomic<int> barrier_count_{0};

    std::atomic<uint64_t> epoch_{1};
    std::atomic<uint64_t> cancelled_request_id_{0};
    std::atomic<int32_t> cancelled_slot_{-1};

    HostJobTag current_tag_{};
    TaskFn current_fn_{};

    std::mutex dispatch_mu_;
    std::mutex wait_mu_;
    std::condition_variable wait_cv_;
    std::vector<std::thread> workers_;
};

} // namespace strata::glimmer
