#include "strata/core/wddm_recovery.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using Recovery = strata::core::WddmRecovery;
using Event = Recovery::Event;
using Sample = strata::core::WddmMemorySample;
using Range = std::pair<std::uint64_t, std::uint64_t>;

#define CHECK(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #__VA_ARGS__); std::exit(1); } } while (false)

int main() {
    constexpr auto MiB = Recovery::MiB;
    constexpr auto bytes = 2 * Recovery::kStep + 4096;
    const Sample healthy{31000 * MiB, 29000 * MiB, 19000 * MiB, 3000 * MiB, 29000 * MiB, 19000 * MiB};
    const Sample pressure{27000 * MiB, 27000 * MiB, 21000 * MiB, 3000 * MiB, 29000 * MiB, 19000 * MiB};
    const Sample released{31000 * MiB, 27000 * MiB, 21000 * MiB, 3000 * MiB, 29000 * MiB, 19000 * MiB};
    Recovery recovery;
    std::vector<Range> touched;
    bool accepted = true;
    auto step = [&](Sample s, bool safe = true) {
        return recovery.step(s, bytes, safe, [&](auto at, auto count) {
            CHECK(count > 0 && count <= Recovery::kStep && at + count <= bytes);
            touched.emplace_back(at, count);
            return accepted;
        });
    };
    CHECK(step(healthy) == Event::Baseline);
    CHECK(step({healthy.budget, healthy.local, pressure.nonlocal}) == Event::None);
    CHECK(step({pressure.budget, pressure.local, healthy.nonlocal}) == Event::None);
    CHECK(step(pressure) == Event::Displaced);
    for (int i = 0; i < 10; ++i) CHECK(step(pressure) == Event::None);
    CHECK(touched.empty());

    // DXGI usage can be unchanged across an observed residency loss.
    // Once the budget is back, another process can still hold the adapter's room.
    auto occupied = released;
    occupied.adapter_free = 1900 * MiB;
    for (int i = 0; i < 10; ++i) CHECK(step(occupied) == Event::None);
    CHECK(touched.empty());

    CHECK(step(released) == Event::None);
    CHECK(step({}) == Event::None); // missing sensor breaks the release dwell
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::None);
    CHECK(step(released, false) == Event::None); // another stream owns the cache
    CHECK(touched.empty());
    CHECK(step(released) == Event::None);
    CHECK(touched == std::vector<Range>{{0, Recovery::kStep}});

    CHECK(step(pressure) == Event::None); // another process took the budget back
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::None);
    CHECK(touched.size() == 1);
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::None);
    CHECK(touched == std::vector<Range>{{0, Recovery::kStep}, {0, Recovery::kStep},
                                       {Recovery::kStep, Recovery::kStep}, {2 * Recovery::kStep, 4096}});
    CHECK(step(healthy) == Event::None);
    CHECK(step(healthy) == Event::None);
    CHECK(step(healthy) == Event::Recovered);

    // A second episode can re-arm. A refused GPU read ends just its sweep.
    CHECK(step(pressure) == Event::Displaced);
    accepted = false;
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::TouchFailed);
    CHECK(touched.back() == Range(0, Recovery::kStep));
    CHECK(step(released) == Event::None);
    CHECK(touched.size() == 5);
    CHECK(step(healthy) == Event::None);
    CHECK(step(healthy) == Event::None);
    CHECK(step(healthy) == Event::Recovered);

    // Unchanged driver readings after a sweep are not reported as recovery.
    accepted = true;
    CHECK(step(pressure) == Event::Displaced);
    for (int i = 0; i < 7; ++i) CHECK(step(released) == Event::None);
    CHECK(step(released) == Event::SweepExhausted);
    CHECK(step(released) == Event::None);
    CHECK(touched.size() == 8);
    std::puts("WDDM recovery: simulated pressure, renewed pressure, recovery, refusal and no-migration cases passed");
}
