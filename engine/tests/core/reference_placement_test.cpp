#include "strata/core/reference_placement.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    using namespace strata::core;
    using Profile = std::vector<std::pair<int32_t, int32_t>>;
    const Profile order{{1, 0}, {0, 2}, {1, 1}, {1, 2}, {0, 0}, {0, 1}};
    // The profile determines membership even when the cache permutes its physical slots.
    std::vector<int32_t> slots{-1, -1, 2, 0, 1, -1};
    std::vector<uint8_t> hits;
    CHECK(!reference_membership(order, slots, 2, 3, 3, 2, hits));
    CHECK(hits == std::vector<uint8_t>({0, 0, 1, 1, 0, 0}));
    CHECK(!reference_membership(order, slots, 2, 3, 3, 3, hits));
    CHECK(reference_membership(order, slots, 2, 3, 3, 4, hits));
    CHECK(reference_membership(order, slots, 2, 3, 3, 0, hits));
    CHECK(reference_membership(order, slots, 3, 3, 3, 2, hits));
    for (auto invalid : {std::make_pair(-1, 0), std::make_pair(0, 3), std::make_pair(1, 1)}) {
        auto broken = order;
        broken.back() = invalid;
        CHECK(reference_membership(broken, slots, 2, 3, 3, 2, hits));
    }
    for (const std::vector<int32_t>& broken : {
        std::vector<int32_t>{0, -1, 2, -1, 1, -1}, std::vector<int32_t>{-1, -1, 1, 0, 1, -1},
        std::vector<int32_t>{-1, -1, 3, 0, 1, -1}}) {
        CHECK(reference_membership(order, broken, 2, 3, 3, 2, hits));
    }

    // Four former misses are resident now. The 17th miss still needs the CPU.
    ReferenceWindow w{16};
    for (int j = 0; j < 16; ++j) CHECK(!w.cpu(false));
    CHECK(!w.cpu(true));
    CHECK(w.cpu(false));
    CHECK(w.cpu(false));

    // Compare each distinct decision with a smaller static cache. Include
    // windows whose physical hits cover every routed expert.
    std::mt19937 gen(19);
    Profile profile;
    for (int i = 0; i < 64; ++i) profile.emplace_back(0, i);
    for (int n = 0; n < 256; ++n) {
        std::shuffle(profile.begin(), profile.end(), gen);
        const int physical = 17 + int(gen() % 47);
        const int reference = 1 + int(gen() % physical);
        slots.assign(64, -1);
        for (int i = 0; i < physical; ++i) slots[profile[i].second] = i;
        CHECK(!reference_membership(profile, slots, 1, 64, physical, reference, hits));
        for (int cap : {1, 8, 16}) {
            ReferenceWindow window{cap};
            int misses = 0;
            std::vector<bool> seen(64);
            for (int row = 0; row < 128; ++row) {
                const int id = int(gen() % (n % 2 ? physical : 64));
                const auto e = profile[id].second;
                if (seen[e]) continue;
                seen[e] = true;
                const bool cpu = id >= reference && ++misses > cap;
                CHECK(window.cpu(hits[e]) == cpu);
            }
        }
    }
    return 0;
}
