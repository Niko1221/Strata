// Host-only. Exercise the same count decision used before staging expert blobs.
#include "strata/core/expert_source.hpp"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    const bool dump = argc == 2 && std::strcmp(argv[1], "--dump") == 0;
    if (argc > 1 && !dump) return 2;
    // Keep original row order and repeated experts. A CPU fallback and a
    // staged transfer must be distinguishable even at the same requested share.
    const int32_t ids[]{8, 2, 7, 8, 1, 0}, kinds[]{1, -1, 0, 1, -2, 2};
    if (strata::core::detail::dispatch_line(12, 2, 3, ids, kinds) !=
        "12 2 3 | 8:1 2:-1 7:0 8:1 1:-2 0:2\n") return 1;
    strata::core::PcieModel model{};
    for (int misses = 0; misses <= 64; ++misses) {
        if (dump) std::printf("%d", misses);
        for (bool min_one : {false, true}) {
            int expected = 0;
            for (int share = 0; share <= 256; ++share) {
                // Independent threshold oracle. The nth job requires at least n/total of the link.
                while ((expected + 1) * 256 <= misses * share) ++expected;
                const int floor = min_one && share && misses >= 2 ? 1 : 0;
                const int count = model.route_count(misses, share, true, min_one);
                if (count != (std::max)(expected, floor) || model.route_count(misses, share, false, min_one)) {
                    std::fprintf(stderr, "misses=%d share=%d min_one=%d observed=%d\n", misses, share, min_one, count);
                    return 1;
                }
                if (dump) std::printf(" %d", count);
            }
        }
        if (dump) std::puts("");
    }
    // A disabled layer must not advance the adaptive model's exploration counter.
    model.on = true;
    model.explore = 63;
    if (model.route_count(3, 0, false, false) != 0 || model.explore != 63 ||
        model.route_count(3, 0, true, false) != 1 || model.explore != 64) return 1;
}
