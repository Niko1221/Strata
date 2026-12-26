// metal/src/engine/arena_balancer.h - closed-loop dynamic expert-arena memory balancer (pure arithmetic, testable
// without a Mac).
//
// Goal: keep the local LLM responsive without disrupting everyday desktop work or causing swap storms on unified-memory
// Macs (e.g. 24 GiB M4 Pro).  When other applications consume more RAM, shrink the streaming expert arena quickly
// (releasing physical pages & Metal working-set bytes back to macOS); when RAM becomes comfortably free and stays
// stable, grow the arena back smoothly in steps and let idle I/O refill hot experts from SSD.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace strata::metal_engine {

struct BalanceConfig {
    bool enabled = false;
    double max_arena = 0.0;           // upper bound (bytes), usually initial arena size
    double min_arena = 0.0;           // hard floor (bytes), at least prefill-safe floor
    double target_free = 2.5e9;       // target effective free headroom kept for macOS + other apps (bytes)
    double shrink_band = 0.5e9;       // start shrinking when eff_avail < target_free - shrink_band (2.0 GB)
    double grow_band = 1.0e9;         // require eff_avail >= target_free + grow_band (3.5 GB) before growing (hysteresis)
    double comp_soft_ratio = 0.24;    // compressor bytes above this share of phys RAM penalize eff_avail 1:1
    double comp_grow_cap_ratio = 0.22;// do not grow while compressor exceeds this share of phys RAM
    double min_step = 0.5e9;          // ignore tiny adjustments below this (bytes) unless hitting min/max cap
    double edge_min_step = 128e6;     // allow smaller final step when snapping cleanly to min_arena or max_arena
    double max_grow_step = 2.0e9;     // cap each single grow step for smooth recovery (bytes)
    double swapout_urgent = 16e6;     // swap-out burst between polls (>= 16 MB) triggers immediate shrink
    double shrink_cooldown_s = 2.0;   // cooldown between normal shrinks (0 for urgent warn/critical/swapout)
    double grow_hold_s = 15.0;        // continuous surplus duration required before growing
    double grow_hold_max_s = 180.0;   // backoff ceiling if a recent grow promptly triggers a shrink (anti-thrashing)
    double grow_cooldown_s = 10.0;    // minimum spacing between consecutive grow steps (and after a shrink)
    double poll_s = 2.0;              // background polling interval (seconds)
};

struct BalanceSample {
    double now_s = 0.0;               // monotonic timestamp (seconds)
    double phys_bytes = 0.0;          // total physical RAM (hw.memsize)
    double avail_bytes = 0.0;         // clean reclaimable RAM (arena_avail)
    double compressor_bytes = 0.0;    // pages occupied by macOS VM compressor (bytes)
    uint64_t swapouts_bytes = 0;      // cumulative swap-out bytes (vm_statistics64.swapouts * page_size)
    int pressure_level = 1;           // 1 = normal, 2 = warn, 4 = critical (kern.memorystatus_vm_pressure_level)
    double proc_footprint = 0.0;      // current process phys_footprint (bytes)
    double current_arena = 0.0;       // current active arena bytes
};

enum class BalanceAction {
    None = 0,
    Shrink = 1,
    Grow = 2,
};

struct BalanceDecision {
    BalanceAction action = BalanceAction::None;
    double target_bytes = 0.0;
    double eff_avail = 0.0;
    double swapout_delta = 0.0;
    bool urgent = false;
    const char* reason = "steady";
};

inline double default_balance_free_bytes(double /*phys_bytes*/) {
    // macOS aggressively fills spare RAM with caches/apps; 2.5 GB clean headroom avoids over-shrinking while keeping swap away.
    return 2.5e9;
}

class ArenaBalancer {
public:
    explicit ArenaBalancer(const BalanceConfig& cfg) : cfg_(cfg) {
        if (cfg_.min_arena > cfg_.max_arena) cfg_.min_arena = cfg_.max_arena;
    }

    const BalanceConfig& config() const { return cfg_; }

    double effective_avail(const BalanceSample& s) const {
        const double comp_cap = s.phys_bytes > 0.0 ? cfg_.comp_soft_ratio * s.phys_bytes : 0.0;
        const double comp_excess = std::max(0.0, s.compressor_bytes - comp_cap);
        return s.avail_bytes - comp_excess;
    }

    bool allow_refill(const BalanceSample& s) const {
        if (!cfg_.enabled) return true;
        if (s.pressure_level >= 2) return false;
        const double comp_ratio = s.phys_bytes > 0.0 ? (s.compressor_bytes / s.phys_bytes) : 0.0;
        if (comp_ratio > cfg_.comp_grow_cap_ratio) return false;
        return effective_avail(s) >= cfg_.target_free;
    }

    BalanceDecision evaluate(const BalanceSample& s) {
        BalanceDecision d;
        d.target_bytes = s.current_arena;
        d.eff_avail = effective_avail(s);

        if (have_prev_swap_) {
            d.swapout_delta = s.swapouts_bytes > prev_swapouts_ ? (double) (s.swapouts_bytes - prev_swapouts_) : 0.0;
        }
        prev_swapouts_ = s.swapouts_bytes;
        have_prev_swap_ = true;

        if (!cfg_.enabled || cfg_.max_arena <= cfg_.min_arena + 16e6) {
            d.reason = "disabled";
            return d;
        }

        const double cur = std::clamp(s.current_arena, cfg_.min_arena, cfg_.max_arena);
        const double comp_ratio = s.phys_bytes > 0.0 ? (s.compressor_bytes / s.phys_bytes) : 0.0;
        const bool swap_burst = d.swapout_delta >= cfg_.swapout_urgent;

        // 1. Critical macOS memory pressure -> immediately drop to hard floor.
        if (s.pressure_level >= 4) {
            surplus_since_ = -1.0;
            if (cur > cfg_.min_arena + cfg_.edge_min_step) {
                d.action = BalanceAction::Shrink;
                d.target_bytes = cfg_.min_arena;
                d.urgent = true;
                d.reason = "critical_pressure";
                note_shrink(s.now_s);
            }
            return d;
        }

        // 2. Warning pressure or active swap-out burst -> immediate aggressive shrink (zero cooldown).
        if (s.pressure_level >= 2 || swap_burst) {
            surplus_since_ = -1.0;
            const double deficit = std::max(2.0e9, (cfg_.target_free - d.eff_avail) + 1.0e9);
            const double target = std::clamp(cur - deficit, cfg_.min_arena, cfg_.max_arena);
            const double delta = cur - target;
            if (delta >= cfg_.min_step || (target <= cfg_.min_arena + 1e6 && delta >= cfg_.edge_min_step)) {
                d.action = BalanceAction::Shrink;
                d.target_bytes = target;
                d.urgent = true;
                d.reason = s.pressure_level >= 2 ? "warn_pressure" : "swapout_burst";
                note_shrink(s.now_s);
            }
            return d;
        }

        // 3. Normal soft shrink when effective available memory dips below (target_free - shrink_band).
        if (d.eff_avail < cfg_.target_free - cfg_.shrink_band) {
            surplus_since_ = -1.0;
            if (last_shrink_s_ >= 0.0 && (s.now_s - last_shrink_s_) < cfg_.shrink_cooldown_s) {
                d.reason = "shrink_cooldown";
                return d;
            }
            const double deficit = cfg_.target_free - d.eff_avail;
            const double target = std::clamp(cur - deficit, cfg_.min_arena, cfg_.max_arena);
            const double delta = cur - target;
            if (delta >= cfg_.min_step || (target <= cfg_.min_arena + 1e6 && delta >= cfg_.edge_min_step)) {
                d.action = BalanceAction::Shrink;
                d.target_bytes = target;
                d.reason = comp_ratio > cfg_.comp_soft_ratio ? "compressor_pressure" : "low_avail";
                note_shrink(s.now_s);
            }
            return d;
        }

        // 4. Smooth hysteresis-guarded grow back toward max_arena when memory is comfortably free.
        const bool comfy = (s.pressure_level <= 1) && (d.swapout_delta == 0.0) &&
                           (comp_ratio <= cfg_.comp_grow_cap_ratio) &&
                           (d.eff_avail >= cfg_.target_free + cfg_.grow_band);
        if (!comfy || cur >= cfg_.max_arena - cfg_.edge_min_step) {
            surplus_since_ = -1.0;
            return d;
        }

        if (surplus_since_ < 0.0) {
            surplus_since_ = s.now_s;
            d.reason = "grow_holding";
            return d;
        }
        // Reset backoff after a long calm period (3x current hold without any shrink).
        const double need_hold = current_grow_hold_s();
        if (last_shrink_s_ >= 0.0 && (s.now_s - last_shrink_s_) >= std::max(180.0, 3.0 * need_hold)) {
            grow_backoff_ = 0;
        }
        if ((s.now_s - surplus_since_) < current_grow_hold_s()) {
            d.reason = "grow_holding";
            return d;
        }
        if (last_action_s_ >= 0.0 && (s.now_s - last_action_s_) < cfg_.grow_cooldown_s) {
            d.reason = "grow_cooldown";
            return d;
        }

        const double surplus = std::max(0.0, d.eff_avail - cfg_.target_free);
        const double step = std::min(0.5 * surplus, cfg_.max_grow_step);
        const double target = std::clamp(cur + step, cfg_.min_arena, cfg_.max_arena);
        const double delta = target - cur;
        if (delta >= cfg_.min_step || (target >= cfg_.max_arena - 1e6 && delta >= cfg_.edge_min_step)) {
            d.action = BalanceAction::Grow;
            d.target_bytes = target;
            d.reason = "surplus_restore";
            last_action_s_ = s.now_s;
            last_grow_s_ = s.now_s;
        }
        return d;
    }

    double current_grow_hold_s() const {
        const double scaled = cfg_.grow_hold_s * (double) (1u << std::min(grow_backoff_, 4u));
        return std::min(scaled, std::max(cfg_.grow_hold_s, cfg_.grow_hold_max_s));
    }

private:
    void note_shrink(double now_s) {
        if (last_grow_s_ >= 0.0 && (now_s - last_grow_s_) <= 60.0 && grow_backoff_ < 4u) {
            ++grow_backoff_;
        }
        last_action_s_ = now_s;
        last_shrink_s_ = now_s;
    }

    BalanceConfig cfg_;
    uint64_t prev_swapouts_ = 0;
    bool have_prev_swap_ = false;
    double surplus_since_ = -1.0;
    double last_action_s_ = -1.0;
    double last_shrink_s_ = -1.0;
    double last_grow_s_ = -1.0;
    unsigned grow_backoff_ = 0;
};

#ifdef __APPLE__
// Serialized GCD memory-pressure watcher with synchronous cancel-handler drain.
// Once stop() returns, every in-flight callback has completed on the dedicated serial queue
// and no further callbacks can fire, so the caller can safely tear down owned state.
class MemoryPressureWatcher {
public:
    using Callback = std::function<void(unsigned long)>;

    MemoryPressureWatcher() = default;
    ~MemoryPressureWatcher() { stop(); }
    MemoryPressureWatcher(const MemoryPressureWatcher&) = delete;
    MemoryPressureWatcher& operator=(const MemoryPressureWatcher&) = delete;

    bool start(Callback cb, dispatch_source_type_t type = DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
               unsigned long mask = DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL) {
        stop();
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        dispatch_queue_t q = dispatch_queue_create("strata.metal.balance.pressure", attr);
        if (!q) return false;
        dispatch_source_t src = dispatch_source_create(type, 0, mask, q);
        if (!src) {
            dispatch_release(q);
            return false;
        }
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        if (!sem) {
            dispatch_release(src);
            dispatch_release(q);
            return false;
        }
        auto* state = new State{src, sem, std::move(cb), false};
        dispatch_set_context(src, state);
        dispatch_source_set_event_handler_f(src, [](void* raw) {
            auto* st = static_cast<State*>(raw);
            if (!st || st->stopped.load(std::memory_order_acquire)) return;
            const unsigned long ev = dispatch_source_get_data(st->src);
            if (ev != 0 && st->cb) st->cb(ev);
        });
        dispatch_source_set_cancel_handler_f(src, [](void* raw) {
            auto* st = static_cast<State*>(raw);
            // GCD guarantees all in-flight event handlers on this serial queue have returned
            // before the cancel handler runs, and no future event handlers will be dispatched.
            dispatch_semaphore_signal(st->cancel_sem);
        });
        queue_ = q;
        src_ = src;
        cancel_sem_ = sem;
        state_ = state;
        dispatch_resume(src_);
        return true;
    }

    // Exposed only for deterministic stress tests using DISPATCH_SOURCE_TYPE_DATA_OR.
    dispatch_source_t raw_source_for_test() const { return src_; }

    void stop() {
        if (!src_) return;
        state_->stopped.store(true, std::memory_order_release);
        dispatch_source_cancel(src_);
        dispatch_semaphore_wait(cancel_sem_, DISPATCH_TIME_FOREVER);
        dispatch_release(src_);
        src_ = nullptr;
        dispatch_release(queue_);
        queue_ = nullptr;
        dispatch_release(cancel_sem_);
        cancel_sem_ = nullptr;
        delete state_;
        state_ = nullptr;
    }

    bool active() const { return src_ != nullptr; }

private:
    struct State {
        dispatch_source_t src;
        dispatch_semaphore_t cancel_sem;
        Callback cb;
        std::atomic<bool> stopped;
    };
    dispatch_queue_t queue_ = nullptr;
    dispatch_source_t src_ = nullptr;
    dispatch_semaphore_t cancel_sem_ = nullptr;
    State* state_ = nullptr;
};
#endif

}  // namespace strata::metal_engine
