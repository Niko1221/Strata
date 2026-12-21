#include "../src/glimmer/hip/muse_tier.hpp"
#include <algorithm>
#include <cassert>
#include <limits>

static void geometry_checks() {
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

int main() {
    geometry_checks();
    for (int hot = -1; hot <= 53; ++hot) {
        for (bool spread : {false, true}) {
            MuseTier tier(52, hot, spread);
            int cold = hot < 0 ? 0 : std::max(0, 52 - hot);
            assert((int)tier.cold_layers.size() == cold);
            for (int slots = 2; slots <= 8; ++slots) {
                int64_t buf[8] = {};
                auto copy = [&](int i) {
                    if (i < cold) buf[i % slots] = tier.cold_layers[i];
                };
                for (int i = 0; i < slots - 1; ++i) copy(i);
                int i = 0;
                for (int l = 0; l < 52; ++l) {
                    if (!spread) assert(tier.cold(l) == (l >= 52 - cold));
                    if (!tier.cold(l)) continue;
                    assert(tier.ordinal[l] == i);
                    copy(i + slots - 1);
                    assert(buf[i % slots] == l);
                    ++i;
                }
                assert(i == cold);
            }
        }
    }
}
