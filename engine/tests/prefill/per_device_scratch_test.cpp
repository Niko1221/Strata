// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
// Host regression test for strata::core::PerDeviceScratch (no GPU required).
#include "strata/core/per_device_scratch.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
struct Alloc { int dev = -1; int64_t elems = 0; };

struct MockRt {
    std::mutex mu;
    std::unordered_map<uint16_t*, Alloc> live;
    int syncs[64]{}, frees[64]{}, allocs[64]{}, sync_seq[64]{}, free_seq[64]{}, seq = 0;
    int fail_over = 0;
    bool fail_all = false, sync_before_free[64]{};
    std::atomic<int> errs{0};

    ~MockRt() {
        for (const auto& kv : live) std::free(kv.first);
    }
    Alloc info(uint16_t* p) {
        std::lock_guard<std::mutex> g(mu);
        auto it = live.find(p);
        assert(it != live.end());
        return it->second;
    }
    strata::core::PerDeviceScratch<uint16_t>::Lease ensure(
        strata::core::PerDeviceScratch<uint16_t>& s, int dev, int64_t need, int64_t pref) {
        return s.ensure(
            dev, need, pref,
            [&] {
                std::lock_guard<std::mutex> g(mu);
                if (dev < 0 || dev >= 64) { errs.fetch_add(1); return; }
                ++syncs[dev];
                sync_seq[dev] = ++seq;
            },
            [&](uint16_t* p) {
                std::lock_guard<std::mutex> g(mu);
                auto it = live.find(p);
                if (dev < 0 || dev >= 64 || it == live.end() || it->second.dev != dev) {
                    errs.fetch_add(1);
                    return;
                }
                ++frees[dev];
                free_seq[dev] = ++seq;
                sync_before_free[dev] = (sync_seq[dev] > 0 && sync_seq[dev] < free_seq[dev]);
                live.erase(it);
                std::free(p);
            },
            [&](uint16_t** out, int64_t elems) {
                std::lock_guard<std::mutex> g(mu);
                if (dev < 0 || dev >= 64 || elems <= 0) { errs.fetch_add(1); return false; }
                ++allocs[dev];
                if (fail_all || (fail_over > 0 && elems > fail_over)) { *out = nullptr; return false; }
                auto* mem = static_cast<uint16_t*>(std::malloc(static_cast<size_t>(elems) * sizeof(uint16_t)));
                assert(mem != nullptr);
                live.emplace(mem, Alloc{dev, elems});
                *out = mem;
                return true;
            });
    }
};

void test_dual_gpu_isolation_and_reuse() {
    MockRt rt;
    strata::core::PerDeviceScratch<uint16_t> s;
    auto r0 = rt.ensure(s, 0, 1024, 1024);
    assert(r0.ptr && r0.allocated && rt.info(r0.ptr).dev == 0 && rt.info(r0.ptr).elems == 1024);
    uint16_t* const p0 = r0.ptr;

    // dev 1 asks for <= dev 0 cap while dev 0 lease is held: must not block or alias dev 0.
    auto r1 = rt.ensure(s, 1, 512, 512);
    assert(r1.ptr && r1.allocated && r1.ptr != p0 && rt.info(r1.ptr).dev == 1 && rt.info(r1.ptr).elems == 512);

    // Release dev 0 lease then reuse: same ptr, zero new allocs.
    r0 = {};
    const int a0 = rt.allocs[0];
    auto r0_re = rt.ensure(s, 0, 512, 512);
    assert(r0_re.ptr == p0 && !r0_re.allocated && rt.allocs[0] == a0);

    // Release dev 1 lease and grow while dev 0 lease stays held: syncs/frees only dev 1.
    r1 = {};
    auto r1_g = rt.ensure(s, 1, 2048, 2048);
    assert(r1_g.ptr && r1_g.allocated && rt.info(r1_g.ptr).dev == 1 && rt.info(r1_g.ptr).elems == 2048);
    assert(rt.syncs[1] == 1 && rt.frees[1] == 1 && rt.sync_before_free[1]);
    assert(rt.syncs[0] == 0 && rt.frees[0] == 0 && rt.info(r0_re.ptr).dev == 0 && rt.errs.load() == 0);
}

void test_preferred_fallback_and_oom_recovery() {
    MockRt rt;
    strata::core::PerDeviceScratch<uint16_t> s;
    rt.fail_over = 1024;
    {
        auto r = rt.ensure(s, 0, 1024, 4096);
        assert(r.ptr && r.allocated && rt.info(r.ptr).dev == 0 && rt.info(r.ptr).elems == 1024 && rt.allocs[0] == 2);
    }
    rt.fail_all = true;
    {
        auto r = rt.ensure(s, 1, 512, 1024);
        assert(!r.ptr && !r.allocated);
    }
    rt.fail_all = false;
    rt.fail_over = 0;
    {
        auto r = rt.ensure(s, 1, 512, 1024);
        assert(r.ptr && r.allocated && rt.info(r.ptr).dev == 1 && rt.info(r.ptr).elems == 1024);
    }
    assert(rt.errs.load() == 0);
}

void test_invalid_inputs_fail_closed() {
    strata::core::PerDeviceScratch<uint16_t> s;
    int calls = 0;
    auto sync = [&] { ++calls; };
    auto fre = [&](uint16_t*) { ++calls; };
    auto al = [&](uint16_t** p, int64_t) { ++calls; *p = nullptr; return false; };
    assert(!s.ensure(-1, 64, 64, sync, fre, al).ptr);
    assert(!s.ensure(64, 64, 64, sync, fre, al).ptr);
    assert(!s.ensure(0, 0, 0, sync, fre, al).ptr);
    assert(!s.ensure(0, -5, 64, sync, fre, al).ptr);
    assert(calls == 0);
}

void test_concurrent_dual_gpu_stress() {
    MockRt rt;
    strata::core::PerDeviceScratch<uint16_t> s;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < 400; ++i) {
                const int dev = (t + i) % 2;
                const int64_t need = 256 + ((t * 131 + i * 97) % 3840);
                auto lease = rt.ensure(s, dev, need, need + (i % 3 == 0 ? 512 : 0));
                if (!lease.ptr) { rt.errs.fetch_add(1); continue; }
                std::lock_guard<std::mutex> g(rt.mu);
                auto it = rt.live.find(lease.ptr);
                if (it == rt.live.end() || it->second.dev != dev || it->second.elems < need) rt.errs.fetch_add(1);
            }
        });
    }
    for (auto& th : threads) th.join();
    assert(rt.errs.load() == 0);
}
}  // namespace

int main() {
    test_dual_gpu_isolation_and_reuse();
    test_preferred_fallback_and_oom_recovery();
    test_invalid_inputs_fail_closed();
    test_concurrent_dual_gpu_stress();
    std::puts("PASS: PerDeviceScratch isolates devices, reuses slots, syncs before free, handles OOM, rejects bad inputs, and is thread-safe");
    return 0;
}
