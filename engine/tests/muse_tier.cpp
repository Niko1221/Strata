#undef NDEBUG
#include "../src/museglimmer/muse_tier.hpp"
#include <algorithm>
#include <cassert>
#include <limits>

int main() {
    for (int layers : {-5, 0}) {
        MuseTier empty(layers, 0);
        assert(empty.cold_layers.empty() && empty.ordinal.empty());
        assert(!empty.cold(0) && !empty.cold(-1));
    }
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
