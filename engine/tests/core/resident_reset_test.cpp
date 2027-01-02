// A successful Q4 tier reset has to preserve every expert, including the
// RAM-only owner of a GPU slot that the snapshot replaces.
#include "strata/core/q4_tier_reset.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>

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
            std::vector<uint8_t> initial(5), desired(5);
            for (int i = 0; i < 5; ++i) {
                initial[i] = src.ram[i] != 0;
                desired[i] = snapshot[i] < 0 || (mask & (1 << snapshot[i]));
            }
            CHECK(resident_reset_complete(current, initial));
            CHECK(resident_reset_matches_ram(plan, initial, desired, 5));
            // Queue transfers, like a pinned CUDA/HIP stream. A commit must
            // never read the temporary buffer before all DMA has landed.
            std::vector<std::function<void()>> queued;
            for (const auto& s : plan) {
                CHECK(resident_reset_swap(s, src,
                    [&](int slot, uint8_t* p) { queued.push_back([&, slot, p] { *p = gpu[slot]; }); return true; },
                    [&](int slot, const uint8_t* p) { queued.push_back([&, slot, p] { gpu[slot] = *p; }); return true; },
                    [&](int dst, int from) { queued.push_back([&, dst, from] { gpu[dst] = gpu[from]; }); return true; },
                    [&] { for (const auto& op : queued) op(); queued.clear(); return true; }));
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
        [](int, int) { return false; }, [] { return true; }));
    CHECK(!wrote && src.ram[3] == 4);
    CHECK(!resident_reset_swap(ResidentResetSwap{0, 3, 0, 0, -1}, src,
        [](int, uint8_t* p) { *p = 1; return true; },
        [](int, const uint8_t*) { return true; },
        [](int, int) { return false; }, [] { return false; }));
    CHECK(src.ram[3] == 4 && src.ram[0] == 0);
    CHECK(!resident_reset_complete(current, {0, 0, 0, 1, 0}));
    CHECK(!resident_reset_matches_ram({}, {1, 0}, {0, 1}, 2));

    // Partial cache: all 60 ordered placements of three RAM slots among five
    // experts, paired with every other placement. Slot bytes and pin classes
    // must follow the exact snapshot, with the minimum possible file reads.
    std::vector<std::vector<uint64_t>> placements;
    order = {0, 1, 2, 3, 4};
    do {
        if (order[3] > order[4]) continue;
        std::vector<uint64_t> offsets(5, kResetNoRam);
        for (int i = 0; i < 3; ++i) offsets[order[i]] = i;
        placements.push_back(offsets);
    } while (std::next_permutation(order.begin(), order.end()));
    int partial_cases = 0;
    for (const auto& initial : placements) for (const auto& target : placements) {
        std::vector<ResidentRamMove> moves;
        CHECK(resident_ram_reset_plan(initial, target, 5, moves));
        auto live = initial;
        std::array<int, 3> ram{};
        int missing = 0, reads = 0;
        for (int i = 0; i < 5; ++i) {
            if (live[i] != kResetNoRam) ram[live[i]] = i + 1;
            else if (target[i] != kResetNoRam) ++missing;
        }
        for (const auto& m : moves) {
            CHECK(m.layer == 0 && live[m.outgoing] != kResetNoRam);
            CHECK(m.from_ram == (live[m.incoming] != kResetNoRam));
            if (m.from_ram) std::swap(ram[live[m.incoming]], ram[live[m.outgoing]]);
            else { ram[live[m.outgoing]] = m.incoming + 1; ++reads; }
            std::swap(live[m.incoming], live[m.outgoing]);
        }
        CHECK(live == target && reads == missing);
        for (int i = 0; i < 5; ++i)
            if (target[i] != kResetNoRam) CHECK(ram[target[i]] == i + 1);
        ++partial_cases;
    }
    CHECK(partial_cases == 3600);
    std::vector<ResidentRamMove> ram_moves;
    const auto N = kResetNoRam;
    CHECK(resident_ram_reset_plan({0, N, 1, N}, {N, 0, N, 1}, 2, ram_moves));
    CHECK(ram_moves.size() == 2 && ram_moves[0].layer == 0 && ram_moves[1].layer == 1);
    CHECK(!resident_ram_reset_plan({0, N, 1, N}, {1, N, 0, N}, 2, ram_moves));
    CHECK(ram_moves.empty());
    CHECK(!resident_ram_reset_plan({0, 0, N}, {0, N, 0}, 3, ram_moves));
    CHECK(!resident_ram_reset_plan({0, 1, N}, {0, 0, N}, 3, ram_moves));
    CHECK(!resident_ram_reset_plan({0, 1, N}, {0, 2, N}, 3, ram_moves));
    CHECK(!resident_ram_reset_plan({0, 1, N}, {0, N, N}, 3, ram_moves));
    std::printf("resident_reset_test: %d full placements, %d partial placement pairs, queue fence and rejection checks passed\n", cases, partial_cases);
    return 0;
}
