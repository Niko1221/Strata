// metal/tests/arena_balancer_test.cpp - unit tests for ArenaBalancer closed-loop policy.
#include "engine/arena_balancer.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>

using namespace strata::metal_engine;

static int fails = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

int main() {
    BalanceConfig cfg;
    cfg.enabled = true;
    cfg.max_arena = 9.8e9;
    cfg.min_arena = 2.75e9;
    cfg.target_free = 4.5e9;
    cfg.shrink_band = 0.5e9;
    cfg.grow_band = 1.5e9;
    cfg.comp_soft_ratio = 0.24;
    cfg.comp_grow_cap_ratio = 0.22;
    cfg.min_step = 0.5e9;
    cfg.max_grow_step = 2.0e9;
    cfg.shrink_cooldown_s = 2.0;
    cfg.grow_hold_s = 15.0;
    cfg.grow_cooldown_s = 10.0;

    ArenaBalancer bal(cfg);
    const double phys = 25.77e9; // 24 GiB M4 Pro

    auto sample = [&](double t, double avail, double comp, uint64_t sw, int pres, double cur) {
        BalanceSample s;
        s.now_s = t;
        s.phys_bytes = phys;
        s.avail_bytes = avail;
        s.compressor_bytes = comp;
        s.swapouts_bytes = sw;
        s.pressure_level = pres;
        s.current_arena = cur;
        return s;
    };

    // 0. Default free headroom is 2.5 GB
    check(std::fabs(default_balance_free_bytes(phys) - 2.5e9) < 1e3, "default balance free headroom is 2.5 GB");

    // 1. Comfortable idle at max_arena -> steady (None)
    auto d = bal.evaluate(sample(0.0, 7.0e9, 3.0e9, 1000, 1, 9.8e9));
    check(d.action == BalanceAction::None, "steady when plenty free at max_arena");
    check(bal.allow_refill(sample(0.0, 7.0e9, 3.0e9, 1000, 1, 9.8e9)), "refill allowed when comfortable");

    // 2. Hysteresis deadband (avail = 4.2 GB, inside [4.0, 6.0]) -> no shrink
    d = bal.evaluate(sample(2.0, 4.2e9, 3.0e9, 1000, 1, 9.8e9));
    check(d.action == BalanceAction::None, "deadband does not trigger shrink");

    // 3. Another app takes RAM -> avail drops to 2.0 GB -> shrink by ~2.5 GB (9.8 -> 7.3 GB)
    d = bal.evaluate(sample(4.0, 2.0e9, 4.0e9, 1000, 1, 9.8e9));
    check(d.action == BalanceAction::Shrink && std::fabs(d.target_bytes - 7.3e9) < 0.05e9,
          "soft shrink reduces arena by deficit (9.8 -> 7.3 GB)");

    // 4. Shrink cooldown blocks immediate second soft shrink within 2s
    d = bal.evaluate(sample(5.0, 1.5e9, 4.0e9, 1000, 1, 7.3e9));
    check(d.action == BalanceAction::None, "soft shrink respects cooldown");

    // 5. Compressor bloat (>24% of 25.77 GB = 6.18 GB): avail=5.0 GB but comp=8.2 GB -> comp_excess ~2.02 GB -> eff=2.98 GB -> shrinks!
    d = bal.evaluate(sample(7.0, 5.0e9, 8.2e9, 1000, 1, 7.3e9));
    check(d.action == BalanceAction::Shrink && d.target_bytes < 6.0e9,
          "high compressor triggers preemptive shrink even if avail=5 GB");
    check(!bal.allow_refill(sample(7.0, 5.0e9, 8.2e9, 1000, 1, 5.8e9)), "refill blocked when compressor high");

    // 6. Active swap-out burst (+32 MB) bypasses cooldown and shrinks aggressively!
    d = bal.evaluate(sample(7.5, 4.2e9, 5.0e9, 1000 + (32ull << 20), 1, 5.8e9));
    check(d.action == BalanceAction::Shrink && d.urgent && d.target_bytes <= 3.8e9 + 1e6,
          "swapout burst bypasses cooldown and shrinks urgently");

    // 7. Critical pressure drops straight to min_arena
    d = bal.evaluate(sample(8.0, 3.0e9, 5.0e9, 1000 + (32ull << 20), 4, 3.8e9));
    check(d.action == BalanceAction::Shrink && d.urgent && std::fabs(d.target_bytes - cfg.min_arena) < 1e6,
          "critical pressure snaps immediately to min_arena");

    // 8. Grow requires continuous surplus for grow_hold_s (15s) and low compressor
    d = bal.evaluate(sample(10.0, 8.0e9, 3.0e9, 1000 + (32ull << 20), 1, 2.75e9));
    check(d.action == BalanceAction::None, "grow holds at start of surplus");
    d = bal.evaluate(sample(20.0, 8.0e9, 3.0e9, 1000 + (32ull << 20), 1, 2.75e9));
    check(d.action == BalanceAction::None, "grow still holding at 10s < 15s");
    // At t=26s (16s of surplus >= 15s, 18s since last shrink >= 10s): surplus = 3.5 GB, step = min(1.75, 2.0) = 1.75 GB
    d = bal.evaluate(sample(26.0, 8.0e9, 3.0e9, 1000 + (32ull << 20), 1, 2.75e9));
    check(d.action == BalanceAction::Grow && std::fabs(d.target_bytes - 4.5e9) < 0.05e9,
          "smooth grow step after 15s hold (2.75 -> 4.50 GB)");

    // 9. Grow cooldown prevents immediate second grow step
    d = bal.evaluate(sample(30.0, 9.0e9, 2.0e9, 1000 + (32ull << 20), 1, 4.5e9));
    check(d.action == BalanceAction::None, "grow cooldown holds 10s between steps");

    // 10. Next grow step capped at max_grow_step (2.0 GB) even if huge surplus
    d = bal.evaluate(sample(37.0, 12.0e9, 2.0e9, 1000 + (32ull << 20), 1, 4.5e9));
    check(d.action == BalanceAction::Grow && std::fabs(d.target_bytes - 6.5e9) < 0.05e9,
          "grow step capped at max_grow_step (2.0 GB)");

    // 11. Anti-thrash backoff: shrink within 60s after grow doubles grow_hold_s (15s -> 30s)
    d = bal.evaluate(sample(45.0, 2.0e9, 4.0e9, 1000 + (32ull << 20), 2, 6.5e9));
    check(d.action == BalanceAction::Shrink && std::fabs(bal.current_grow_hold_s() - 30.0) < 1e-6,
          "shrink shortly after grow doubles grow_hold_s to 30s");
    d = bal.evaluate(sample(50.0, 9.0e9, 2.0e9, 1000 + (32ull << 20), 1, 3.0e9));
    check(d.action == BalanceAction::None, "backoff starts hold timer at t=50");
    d = bal.evaluate(sample(68.0, 9.0e9, 2.0e9, 1000 + (32ull << 20), 1, 3.0e9));
    check(d.action == BalanceAction::None, "backoff still holding at 18s < 30s");
    d = bal.evaluate(sample(81.0, 9.0e9, 2.0e9, 1000 + (32ull << 20), 1, 3.0e9));
    check(d.action == BalanceAction::Grow, "grow resumes after 30s backoff hold");

#ifdef __APPLE__
    // 12. Repeated shutdown under concurrent GCD pressure storms: verify synchronous cancel drain
    //     prevents any callback from accessing state after stop() / destruction.
    {
        std::atomic<int> after_stop_hits{0};
        std::atomic<int> total_callbacks{0};
        constexpr int kRounds = 120;
        for (int round = 0; round < kRounds; ++round) {
            struct Harness {
                std::mutex mu;
                std::condition_variable cv;
                std::atomic<bool> stop_flag{false};
                std::atomic<bool> alive{true};
                std::atomic<int> pressure_lvl{1};
                MemoryPressureWatcher watcher;
                std::thread poll_thread;
            };
            auto h = std::make_unique<Harness>();
            auto* hp = h.get();
            const bool started = hp->watcher.start(
                [hp, &after_stop_hits, &total_callbacks](unsigned long ev) {
                    if (!hp->alive.load(std::memory_order_acquire)) {
                        after_stop_hits.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    // Widen the race window so stop() frequently overlaps an in-flight callback.
                    std::this_thread::yield();
                    const int lvl = (ev & DISPATCH_MEMORYPRESSURE_CRITICAL) ? 4
                                  : ((ev & DISPATCH_MEMORYPRESSURE_WARN) ? 2 : 1);
                    {
                        std::lock_guard<std::mutex> lk(hp->mu);
                        if (lvl > hp->pressure_lvl.load(std::memory_order_relaxed)) {
                            hp->pressure_lvl.store(lvl, std::memory_order_relaxed);
                        }
                    }
                    hp->cv.notify_one();
                    total_callbacks.fetch_add(1, std::memory_order_relaxed);
                },
                DISPATCH_SOURCE_TYPE_DATA_OR, 0);
            check(started, "MemoryPressureWatcher starts with synthetic DATA_OR source");

            hp->poll_thread = std::thread([hp] {
                while (!hp->stop_flag.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(hp->mu);
                    hp->cv.wait_for(lk, std::chrono::milliseconds(5), [hp] {
                        return hp->stop_flag.load(std::memory_order_acquire) ||
                               hp->pressure_lvl.load(std::memory_order_relaxed) > 1;
                    });
                    hp->pressure_lvl.exchange(1, std::memory_order_acq_rel);
                }
            });

            // Hammer the source from a separate thread while main tears down the watcher.
            dispatch_source_t raw_src = hp->watcher.raw_source_for_test();
            dispatch_retain(raw_src);
            std::atomic<bool> fire_stop{false};
            std::thread fire_thread([raw_src, &fire_stop] {
                for (int i = 0; i < 400 && !fire_stop.load(std::memory_order_relaxed); ++i) {
                    dispatch_source_merge_data(raw_src, (i & 1) ? DISPATCH_MEMORYPRESSURE_CRITICAL
                                                                : DISPATCH_MEMORYPRESSURE_WARN);
                    if ((i & 7) == 0) std::this_thread::yield();
                }
            });

            // Let a few callbacks enter flight, then stop under active pressure.
            std::this_thread::sleep_for(std::chrono::microseconds(250));
            hp->watcher.stop();
            hp->alive.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(hp->mu);
                hp->stop_flag.store(true, std::memory_order_release);
            }
            hp->cv.notify_all();
            hp->poll_thread.join();

            // Keep firing briefly after stop()+join() before releasing raw_src; no callback may run.
            fire_stop.store(true, std::memory_order_release);
            fire_thread.join();
            dispatch_release(raw_src);
            h.reset();   // Destroy mutex/cv/atomics immediately after stop().
        }
        check(after_stop_hits.load() == 0, "zero callbacks executed after MemoryPressureWatcher::stop()");
        check(total_callbacks.load() > 0, "stress test exercised live pressure callbacks");
    }
#endif

    if (fails == 0) {
        std::printf("arena_balancer_test: ALL 12 CHECKS PASSED\n");
        return 0;
    }
    return 1;
}
