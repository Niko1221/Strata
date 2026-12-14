#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace strata::core::conversation_detail {

// The canonical image orders each page by head. Each owner stores a contiguous
// subset of those heads for every page. Project both endpoints into each owner
// so a segmented snapshot may start or end inside a head, with no read-modify-write.
// Byte is const for restoring, mutable for saving. The callback moves contiguous
// runs between scratch and owner storage, independently of the backend or format.
template<class Byte, class Transfer>
bool split_plane(Byte* image, size_t offset, size_t count, size_t page_bytes, size_t owners, Transfer move) {
    if (!count) return true;
    if (!image || !owners || !page_bytes || page_bytes % owners || count > SIZE_MAX - offset) return false;
    const size_t stripe = page_bytes / owners;
    std::vector<uint8_t> scratch(std::min<size_t>(count, 1 << 20));
    for (size_t rank = 0; rank < owners; ++rank) {
        auto project = [&](size_t x) {
            const size_t within = x % page_bytes;
            return x / page_bytes * stripe + (within > rank * stripe ? std::min(stripe, within - rank * stripe) : 0);
        };
        const size_t end = project(offset + count);
        for (size_t at = project(offset); at < end;) {
            const size_t bytes = std::min(end - at, scratch.size());
            if constexpr (!std::is_const_v<Byte>)
                if (!move(rank, at, scratch.data(), bytes)) return false;
            for (size_t i = 0; i < bytes;) {
                const size_t in = (at + i) % stripe;
                const size_t out = (at + i) / stripe * page_bytes + rank * stripe + in - offset;
                const size_t n = std::min(stripe - in, bytes - i);
                if constexpr (std::is_const_v<Byte>) std::memcpy(scratch.data() + i, image + out, n);
                else std::memcpy(image + out, scratch.data() + i, n);
                i += n;
            }
            if constexpr (std::is_const_v<Byte>)
                if (!move(rank, at, scratch.data(), bytes)) return false;
            at += bytes;
        }
    }
    return true;
}

} // namespace strata::core::conversation_detail
