// CPU reference for lane placement and the original-slot tie rule used by lane_head.cu.
#include "lane_head.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
struct Entry { float score; int slot; };
void require(bool ok) {
    if (!ok) { std::fprintf(stderr, "DFlash2 lane head check failed\n"); std::exit(1); }
}

void test_merge(int cards, int home, bool ties) {
    std::vector<Entry> all, packets;
    std::vector<std::vector<Entry>> parts(cards);
    for (int slot = 0; slot < 509; ++slot) {
        // Nonsequential IDs with repeats. Sorting by token ID instead of slot changes this result.
        const int token = (slot * 71) % 211;
        Entry e{ties ? 0.f : float((token * 17) % 37), slot};
        all.push_back(e);
        parts[token * cards / 211].push_back(e);
    }
    auto order = [](Entry a, Entry b) { return a.score == b.score ? a.slot < b.slot : a.score > b.score; };
    std::sort(all.begin(), all.end(), order);
    std::swap(parts[0], parts[home]);
    for (auto& part : parts) {
        std::sort(part.begin(), part.end(), order);
        require(part.size() >= lane_head::top);
        packets.insert(packets.end(), part.begin(), part.begin() + lane_head::top);
    }
    std::vector<int> winners(lane_head::top, -1);
    for (int i = 0; i < int(packets.size()); ++i) {
        int rank = 0;
        for (int j = 0; j < int(packets.size()); ++j)
            rank += lane_head::before(packets[j].score, packets[j].slot, j, packets[i].score, packets[i].slot, i);
        if (rank < lane_head::top) {
            require(winners[rank] == -1);
            winners[rank] = packets[i].slot;
        }
    }
    for (int k = 0; k < lane_head::top; ++k) require(winners[k] == all[k].slot);
}
}  // namespace

int main() {
    for (int cards = 2; cards <= lane_head::max_cards; ++cards) {
        for (int lanes = 1; lanes <= 8; ++lanes) {
            const int owners = std::min(lanes, cards);
            std::vector<int> count(owners);
            for (int i = 0; i < lanes; ++i) {
                int c = lane_head::owner(i, owners);
                require(c >= 0 && c < owners && c <= i && lane_head::owner(c, owners) == c);
                ++count[c];
            }
            require(*std::min_element(count.begin(), count.end()) >= 1);
            require(*std::max_element(count.begin(), count.end()) - *std::min_element(count.begin(), count.end()) <= 1);
        }
        for (int home = 0; home < cards; ++home) {
            test_merge(cards, home, false);
            test_merge(cards, home, true);
        }
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    require(lane_head::before(0, 4, 1, nan, 0, 0));
    require(!lane_head::before(nan, 0, 0, 0, 4, 1));
    require(lane_head::before(nan, 0, 1, nan, 0, 2));
    require(lane_head::before(-INFINITY, 3, 0, -INFINITY, 3, 1));
    std::puts("PASS DFlash2 placement (2-4 cards, 1-8 lanes) and top-16 merge order");
}
