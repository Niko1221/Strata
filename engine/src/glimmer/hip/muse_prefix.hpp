// Host-only prefix matching and bounded rewind for the Muse serve loop.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace strata::museglimmer::prefix {

// The server keys its projection cache by a hash of normalized pixels. At the
// engine boundary only the actual projected bytes are authoritative. Never
// trust a file name, patch count, hash alone, or a partially matched picture.
inline size_t common(const std::vector<int32_t>& cached, const std::vector<int32_t>& ids,
                     const std::vector<float>& previous, const std::vector<float>& rows, size_t width) {
    if (width == 0 && (!previous.empty() || !rows.empty())) return 0;
    size_t pos = 0, offset = 0;
    while (pos < cached.size() && pos < ids.size() && cached[pos] == ids[pos]) {
        if (ids[pos] != -1) {
            ++pos;
            continue;
        }
        const size_t first = pos;
        while (pos < ids.size() && ids[pos] == -1) ++pos;
        size_t cached_end = first;
        while (cached_end < cached.size() && cached[cached_end] == -1) ++cached_end;
        const size_t run = pos - first;
        if (cached_end != pos || width == 0 ||
            run > std::numeric_limits<size_t>::max() / width)
            return first;
        const size_t count = run * width;
        if (count > previous.size() || offset > previous.size() - count ||
            count > rows.size() || offset > rows.size() - count)
            return first;
        for (size_t i = 0; i < count; ++i) {
            if (!(previous[offset + i] == rows[offset + i])) return first;
        }
        offset += count;
    }
    return pos;
}

// Checkpoints can fall in the middle of a picture, even though common()
// checks whole pictures. Advance the embedding cursor only after all rewinds.
inline size_t skipped(const std::vector<int32_t>& ids, size_t reuse, size_t width) {
    const size_t n = std::min(reuse, ids.size());
    return static_cast<size_t>(std::count(ids.begin(), ids.begin() + n, -1)) * width;
}

inline bool available(size_t pos, int oldest, int64_t window) {
    if (oldest < 0 || window < 0) return false;
    return oldest == 0 || (int64_t)pos + 1 - window >= oldest;
}

// Full-attention layers retain all earlier rows at their absolute offsets.
// Only ring layers need a copy, including their high-water mark (shorter
// turns cannot undo evictions). Keep one copy just before wrap, which can
// restore even a very short prefix, and one near the latest prompt end.
class Checkpoints {
    struct Snapshot {
        size_t end = 0;
        int oldest = 0;
        std::vector<uint8_t> data;
    } first, recent;
    bool disabled = false;

public:
    // transfer(bytes, save) copies the same fixed layout in either direction.
    template<class Transfer>
    void capture(size_t pos, int oldest, int ring, int chunk, bool prompt_end,
                 size_t bytes, Transfer transfer) {
        if (disabled || !bytes || !pos) return;
        Snapshot* slot = nullptr;
        if (!oldest && (int64_t)pos + chunk > ring) slot = &first;
        else if (prompt_end) slot = &recent;
        if (!slot || slot->end == pos) return;
        try {
            slot->data.resize(bytes);
        } catch (const std::bad_alloc&) {
            disabled = true;
            return; // Continue with the live ring and any prior valid copy.
        }
        transfer(slot->data.data(), true);
        slot->end = pos;
        slot->oldest = oldest;
    }

    template<class Transfer>
    size_t rewind(size_t match, int& oldest, int64_t window, Transfer transfer) {
        if (available(match, oldest, window)) return match;
        Snapshot* best = nullptr;
        size_t resume = 0;
        for (Snapshot* slot : {&first, &recent}) {
            const size_t pos = std::min(match, slot->end);
            if (pos > resume && available(pos, slot->oldest, window)) {
                resume = pos;
                best = slot;
            }
        }
        if (best) {
            transfer(best->data.data(), false);
            oldest = best->oldest;
        }
        return resume;
    }

    // Never resurrect a snapshot from a different branch of the conversation.
    void truncate(size_t reuse) {
        if (first.end > reuse) first.end = 0;
        if (recent.end > reuse) recent.end = 0;
    }
};

}  // namespace strata::museglimmer::prefix
