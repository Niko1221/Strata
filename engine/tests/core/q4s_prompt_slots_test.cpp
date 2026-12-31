// Exercise partition changes and reuse without a GPU or model weights.
#include "q4s_prompt_slots.hpp"

#include <cstdio>
#include <iterator>
#include <map>
#include <memory>
#include <random>

#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "failed at line %d\n", __LINE__); return 1; } } while (0)

int main() {
    using namespace strata::prefill::q4s_prompt;
    constexpr size_t bytes = 160 * MiB + 2 * bank_bytes + 256;
    std::unique_ptr<uint8_t[]> owner(new uint8_t[bytes]);
    auto* base = owner.get();
    Region area{base, 160 * MiB};
    auto* banks = base + area.bytes;
    PromptSlots pool;
    pool.begin(nullptr, area);
    CHECK(!pool.active());
    pool.begin(banks, area);
    CHECK(pool.active() && pool.bank(0).address == banks && pool.bank(1).address == banks + bank_bytes);
    CHECK(pool.bank(2).address == banks && pool.bank(1).bytes == bank_bytes);
    CHECK(!pool.reserve(0, 0, 0) && !pool.reserve(0, 0, 257));
    CHECK(pool.reserve(0, 0, 2 * MiB) == base && !pool.reserve(0, 0, MiB));
    CHECK(pool.reserve(0, 1, 2 * MiB) == base + 2 * MiB);
    CHECK(!pool.reserve(0, 2, MiB));
    pool.release(0, 0);
    CHECK(!pool.find(0, 0));
    CHECK(pool.reserve(0, 2, MiB) == base && pool.reserve(0, 3, MiB) == base + MiB);
    pool.begin(banks, area);
    CHECK(pool.find(0, 2) == base);

    // A changed extent invalidates all slots. Only a full observation
    // across layers can redistribute space to the heaviest layer.
    area.bytes -= 256;
    pool.begin(banks, area);
    CHECK(!pool.find(0, 2));
    for (int l = 0; l < int(layers); ++l) {
        CHECK(pool.reserve(l, 0, MiB));
        pool.observe(l, l == 0 ? 128 * MiB : 0);
    }
    pool.begin(banks, area);
    for (int l = 0; l < int(layers); ++l) CHECK(!pool.find(l, 0));
    CHECK(pool.reserve(0, 1, 16 * MiB));
    pool.begin(banks, area);
    CHECK(pool.find(0, 1) == base);
    pool.begin(banks + 256, area);
    CHECK(!pool.find(0, 1));

    std::mt19937 gen(1603);
    std::map<size_t, size_t> live;
    int filled = 0, recycled = 0;
    for (int j = 0; j < 30000; ++j) {
        const int l = int(gen() % layers), e = int(gen() % 20);
        if (auto* p = pool.find(l, e)) {
            const size_t offset = size_t(p - base);
            CHECK(live.count(offset) && *p == uint8_t(l + 1) && p[live.at(offset) - 1] == uint8_t(e + 1));
            pool.release(l, e);
            live.erase(offset);
            ++recycled;
        } else {
            const size_t n = (3 + gen() % 7) * (MiB / 4);
            auto* slot = pool.reserve(l, e, n);
            if (!slot) continue;
            const size_t offset = size_t(slot - base);
            CHECK(offset % 256 == 0 && offset + n <= area.bytes);
            auto next = live.lower_bound(offset);
            CHECK(next == live.end() || offset + n <= next->first);
            CHECK(next == live.begin() || std::prev(next)->first + std::prev(next)->second <= offset);
            CHECK(live.emplace(offset, n).second);
            slot[0] = uint8_t(l + 1);
            slot[n - 1] = uint8_t(e + 1);
            ++filled;
        }
    }
    pool.reset();
    CHECK(!pool.active() && filled > 100 && recycled > 100);
    std::printf("PASS 30000 operations, %d reservations, %d releases\n", filled, recycled);
}
