// Image identity for cached conversation and draft prefixes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

// Request keys are ordered by token position. An image starting at the cut belongs to the suffix.
inline auto conversation_image_cut(const std::vector<ConversationImageKey>& images, int64_t cut) {
    return std::lower_bound(images.begin(), images.end(), cut,
                            [](const ConversationImageKey& key, int64_t pos) { return key.start < pos; });
}

// Equal placeholder IDs can stand for different pixels. Limit a token match to the first changed image.
inline int64_t conversation_image_lcp(const std::vector<ConversationImageKey>& a,
                                      const std::vector<ConversationImageKey>& b, int64_t limit) {
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end() && i->start < limit && *i == *j) {
        ++i;
        ++j;
    }
    if (i != a.end()) limit = std::min(limit, i->start);
    if (j != b.end()) limit = std::min(limit, j->start);
    return limit;
}

} // namespace strata::core
