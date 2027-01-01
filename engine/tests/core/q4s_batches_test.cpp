// The unclaimed row suffix must stay between the largest live batch
// and the end of the actual allocation, for both GU and activations.
#include "q4s_prompt_slots.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    using strata::prefill::q4s_prompt::batch_tail;
    constexpr size_t capacity = 193;
    for (size_t width : {1024u, 512u}) {
        std::vector<float> buffer(capacity * width);
        auto* first = reinterpret_cast<uint8_t*>(buffer.data());
        auto* end = first + buffer.size() * sizeof(float);
        if (batch_tail(buffer.data(), capacity, width, capacity + 1, 1).address ||
            batch_tail(buffer.data(), capacity, width, 128, 129).address) return 1;
        for (size_t routes = 1; routes <= capacity; ++routes) {
            for (size_t live = 0; live <= routes; ++live) {
                auto tail = batch_tail(buffer.data(), capacity, width, routes, live);
                const size_t bytes = tail.bytes;
                if (bytes != ((routes - live) / 64 * 64) * width * sizeof(float)) return 1;
                if (tail.address < first + live * width * sizeof(float) ||
                    tail.address + bytes != first + routes * width * sizeof(float) ||
                    tail.address + bytes > end) return 1;
                if (tail.take(bytes + 1)) return 1;
                if (bytes && (!tail.take(bytes) || tail.take(1))) return 1;
            }
        }
    }
    std::puts("PASS Q4S batch placement in GU and activation tails");
}
