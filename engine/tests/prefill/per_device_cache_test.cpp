// Standalone CPU regression for the cache used by mmq_plan().
// Host regression for the per-device plan cache.
#include "../../src/prefill/per_device_cache.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    for (int first = 0; first < 2; ++first) {
        strata::prefill::PerDeviceCache<int> cache;
        std::atomic<int> builds[2]{};
        const int& initial = cache.get(first, [&] { ++builds[first]; return first ? 120 : 86; });
        assert(initial == (first ? 120 : 86));
        std::vector<std::thread> workers;
        for (int t = 0; t < 12; ++t) workers.emplace_back([&, t] {
            for (int i = 0; i < 1000; ++i) {
                const int device = (i + t + first) % 2;
                const int& value = cache.get(device, [&] { ++builds[device]; return device ? 120 : 86; });
                assert(value == (device ? 120 : 86));
            }
        });
        for (auto& worker : workers) worker.join();
        assert(builds[0] == 1 && builds[1] == 1);
        const int* p = &cache.get(0, [] { return -1; });
        for (int i = 2; i < 100; ++i) cache.get(i, [=] { return i; });
        assert(*p == 86 && p == &cache.get(0, [] { return -1; }));
    }
    std::puts("PASS: per-device cache preserves results in both orders, concurrent calls, and map growth");
}
