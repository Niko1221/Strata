#include <cassert>
#include "strata/kernels/hyper_photon_spacetime.hpp"

int main() {
    using namespace strata::kernels;
    float keys[] = {8, 8, 2, 1, -2, -3, -5, -6};
    const float q[] = {1};
    HyperPhotonSpacetimeIndex index(1, 2);
    index.build(keys, 8);
    auto check = [&](int count, bool warm) {
        HyperPhotonStats stats;
        const auto ids = index.select_topk_exact(keys, count, q, 1, 2, &stats);
        const bool promoted = count == 8 && keys[7] > 8;
        assert(ids == (promoted ? std::vector<int>{7, 0} : std::vector<int>{0, 1}));
        assert((stats.l1_temporal_zero_read_pruned > 0) == warm);
    };
    check(8, false);
    check(8, true);
    index.reset_temporal_cache();
    check(8, false);
    check(8, true);
    for (float value : {16.f, -6.f, 17.f, -7.f, 18.f}) {
        keys[7] = value;
        check(8, false);
        check(8, true);
    }
    check(6, false);
    check(6, true);
    check(8, false);
    check(8, true);
}
