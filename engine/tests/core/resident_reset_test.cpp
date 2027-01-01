// A successful Q4 tier reset has to preserve every expert, including the
// RAM-only owner of a GPU slot that the snapshot replaces.
#include "strata/core/q4_tier_reset.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

using namespace strata::core;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)

struct Source {
    uint8_t ram[5] = {};
    uint8_t tmp = 0;
    int give = -1, take = -1;
    const uint8_t* resident_blob(int layer, int e) const { return !layer && ram[e] ? &ram[e] : nullptr; }
    uint8_t* exchange_buffer(int, int) { return &tmp; }
    bool stage_exchange(int, int a, int b, int) {
        if (!ram[a] || ram[b] || tmp != b + 1) return false;
        give = a;
        take = b;
        return true;
    }
    int commit_exchanges() {
        ram[give] = 0;
        ram[take] = tmp;
        return 1;
    }
};

int main() {
    CHECK(!resident_reset_requested(nullptr));
    for (const char* value : {"", "0", "1", "02", " 2", "2 ", "2x", "-2", "20"})
        CHECK(!resident_reset_requested(value));
    CHECK(resident_reset_requested("2"));
    const std::vector<int32_t> current{0, 1, 2, -1, -1};
    std::vector<ResidentResetSwap> plan;
    int cases = 0;
    std::array<int, 5> order{0, 1, 2, 3, 4};
    do {
        if (order[3] > order[4]) continue;
        std::vector<int32_t> snapshot(5, -1);
        for (int i = 0; i < 3; ++i) snapshot[order[i]] = i;
        for (int mask = 0; mask < 8; ++mask) {
            uint8_t gpu[3] = {1, 2, 3};
            Source src;
            for (int i = 0; i < 5; ++i)
                if (i >= 3 || (mask & (1 << i))) src.ram[i] = uint8_t(i + 1);
            CHECK(resident_reset_plan(current, snapshot, 5, 3,
                [&](int layer, int expert) { return src.resident_blob(layer, expert) != nullptr; }, plan));
            for (const auto& s : plan) {
                CHECK(resident_reset_swap(s, src,
                    [&](int slot, uint8_t* p) { *p = gpu[slot]; return true; },
                    [&](int slot, const uint8_t* p) { gpu[slot] = *p; return true; },
                    [&](int dst, int from) { gpu[dst] = gpu[from]; return true; }));
            }
            for (int i = 0; i < 5; ++i) {
                const int slot = snapshot[i];
                if (slot >= 0) CHECK(gpu[slot] == i + 1);
                const bool mirrored = slot < 0 || (mask & (1 << slot));
                CHECK(src.ram[i] == (mirrored ? i + 1 : 0));
            }
            ++cases;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    CHECK(cases == 480);
    auto all = [](int, int) { return true; };
    CHECK(!resident_reset_plan(current, {-1, 1, 2, 0, -1}, 5, 3, [](int, int) { return false; }, plan));
    CHECK(!resident_reset_plan({0, -1}, {-1, 0}, 1, 1, all, plan));  // cross-layer
    CHECK(!resident_reset_plan({1, 1}, {0, 1}, 2, 2, all, plan));
    CHECK(!resident_reset_plan({0, 1}, {0, 2}, 2, 2, all, plan));
    CHECK(!resident_reset_plan({0, 1}, {1, 1}, 2, 2, all, plan));
    CHECK(plan.empty());
    Source src;
    src.ram[3] = 4;
    bool wrote = false;
    CHECK(!resident_reset_swap(ResidentResetSwap{0, 3, 0, 0, -1}, src,
        [](int, uint8_t*) { return false; },
        [&](int, const uint8_t*) { wrote = true; return true; },
        [](int, int) { return false; }));
    CHECK(!wrote && src.ram[3] == 4);
    std::printf("resident_reset_test: %d placement and mirror cases plus rejection checks passed\n", cases);
    return 0;
}
