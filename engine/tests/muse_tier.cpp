#undef NDEBUG
#include "../src/glimmer/hip/muse_tier.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
#include <vector>

static void geometry_checks() {
    // Empty (rank-0) shape rejected.
    assert(!check_tensor_geometry(1, 0, {}));
    assert(!check_tensor_geometry(0, 4, {}));
    // 1-D tensor checks non-zero payload.
    assert(check_tensor_geometry(4, 0, {1}));
    assert(!check_tensor_geometry(0, 0, {1}));
    // 2-D matrix exact row-bytes * cols.
    assert(check_tensor_geometry(256 * 4 * 8, 256 * 4, {256, 8}));
    assert(!check_tensor_geometry(256 * 4 * 8 - 1, 256 * 4, {256, 8}));
    assert(!check_tensor_geometry(256 * 4 * 8, 0, {256, 8}));
    // DFlash conv_base rank-3 F32 shape {6656, 2, 2}: 6656 * 4 * 2 * 2 = 106496 bytes.
    const size_t conv_rb = 6656u * 4u;
    assert(check_tensor_geometry(106496u, conv_rb, {6656u, 2u, 2u}));
    assert(!check_tensor_geometry(53248u, conv_rb, {6656u, 2u, 2u}));
    assert(!check_tensor_geometry(106495u, conv_rb, {6656u, 2u, 2u}));
    assert(!check_tensor_geometry(106497u, conv_rb, {6656u, 2u, 2u}));
    assert(!check_tensor_geometry(0u, conv_rb, {6656u, 2u, 0u}));
    // Trailing-dimension overflow rejected.
    const uint64_t umax = (std::numeric_limits<uint64_t>::max)();
    assert(!check_tensor_geometry(106496u, conv_rb, {6656u, umax, 2u}));
    assert(!check_tensor_geometry(umax, umax, {2u, 2u, 1u}));
}

static void edge_tier_checks() {
    // Negative and zero layer counts produce safe empty tiers.
    MuseTier neg(-5, 0);
    assert(neg.cold_layers.empty() && neg.ordinal.empty());
    assert(!neg.cold(0) && !neg.cold(-1));

    MuseTier zero(0, 0);
    assert(zero.cold_layers.empty() && zero.ordinal.empty());

    MuseTier all_hot(52, -1);
    assert(all_hot.cold_layers.empty());
    assert(all_hot.ordinal.size() == 52);

    MuseTier all_cold(52, 0);
    assert(all_cold.cold_layers.size() == 52);
    for (int64_t l = 0; l < 52; ++l) {
        assert(all_cold.cold(l) && all_cold.ordinal[l] == l);
    }

    // Constexpr helper boundary checks.
    static_assert(MuseTier::prefetch_slot(0, 4) == 0);
    static_assert(MuseTier::prefetch_slot(5, 4) == 1);
    static_assert(MuseTier::prefetch_slot(3, 0) == 0);
    static_assert(MuseTier::initial_prefetch_count(10, 4) == 3);
    static_assert(MuseTier::initial_prefetch_count(2, 4) == 2);
    static_assert(MuseTier::initial_prefetch_count(5, 1) == 0);
    static_assert(MuseTier::has_next_prefetch(0, 4, 4));
    static_assert(!MuseTier::has_next_prefetch(1, 4, 4));
    static_assert(!MuseTier::has_next_prefetch(0, 3, 4));
    static_assert(!MuseTier::has_next_prefetch(0, 10, 1));
    static_assert(MuseTier::next_prefetch_ord(2, 4) == 5);
}

int main() {
    geometry_checks();
    edge_tier_checks();
    for (int hot = -1; hot <= 53; ++hot) {
        for (bool spread : {false, true}) {
            MuseTier tier(52, hot, spread);
            const size_t cold = (hot < 0 || hot >= 52) ? 0u : static_cast<size_t>(52 - hot);
            assert(tier.cold_layers.size() == cold);
            for (int slots = 2; slots <= 8; ++slots) {
                std::vector<int64_t> slot_owner(static_cast<size_t>(slots), -1);
                std::vector<int> prefetch_count(cold, 0);
                auto issue_prefetch = [&](size_t ord) {
                    const int slot = MuseTier::prefetch_slot(ord, slots);
                    assert(slot >= 0 && slot < slots);
                    // Must never clobber an unconsumed in-flight slot.
                    assert(slot_owner[static_cast<size_t>(slot)] == -1);
                    slot_owner[static_cast<size_t>(slot)] = tier.cold_layers[ord];
                    ++prefetch_count[ord];
                };

                const size_t init = MuseTier::initial_prefetch_count(cold, slots);
                assert(init == std::min(cold, static_cast<size_t>(slots - 1)));
                for (size_t ord = 0; ord < init; ++ord) issue_prefetch(ord);

                size_t seen = 0;
                for (int64_t l = 0; l < 52; ++l) {
                    if (!spread && cold > 0) assert(tier.cold(l) == (l >= 52 - static_cast<int64_t>(cold)));
                    if (!tier.cold(l)) continue;
                    const size_t ord = static_cast<size_t>(tier.ordinal[l]);
                    assert(ord == seen);
                    if (MuseTier::has_next_prefetch(ord, cold, slots)) {
                        issue_prefetch(MuseTier::next_prefetch_ord(ord, slots));
                    }
                    const int slot = MuseTier::prefetch_slot(ord, slots);
                    assert(slot_owner[static_cast<size_t>(slot)] == l);
                    slot_owner[static_cast<size_t>(slot)] = -1;
                    ++seen;
                }
                assert(seen == cold);
                for (size_t ord = 0; ord < cold; ++ord) {
                    assert(prefetch_count[ord] == 1);
                }
                for (int64_t owner : slot_owner) {
                    assert(owner == -1);
                }
            }
        }
    }
}
