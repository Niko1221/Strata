// CPU-only: use the production FIFO and join policy, not a CUDA model.
#include "ds4_engram_io.hpp"
#include <array>
#include <cassert>
#include <fstream>
using namespace strata::ds4;
using namespace std::chrono_literals;

static std::array<uint8_t, 4> run(bool overlap, const char* path) {
    EgReader reader;
    reader.start({path}, 2);
    std::array<uint8_t, 2> slots{};
    std::array<uint8_t, 4> result{};
    int joins = 0;
    int64_t wait = 0;
    auto fetch = [&](int k) {
        std::this_thread::sleep_for(40ms);
        EgBatch b;
        b.reads.push_back({0, (uint64_t) k, 1, &slots[k % 2]});
        reader.submit(b);
        reader.wait(b);
        assert(b.ok[0]);
    };
    const auto start = now_ns();
    auto next = std::async(std::launch::async, fetch, 0);
    for (int k = 0; k < 4; ++k) {
        EgChunkJoin gate(next, overlap);
        auto join = [&] {
            const auto t = now_ns();
            next.get();
            wait += now_ns() - t;
            ++joins;
            if (k < 3) next = std::async(std::launch::async, fetch, k + 1);
        };
        if (!gate.deferred()) join();
        gate.consume(false, join);
        std::this_thread::sleep_for(25ms); // independent layer
        gate.consume(k != 2, join); // chunk 2 skips local Engram
        if (k != 2) result[k] = slots[k % 2];
        gate.consume(true, join);
        assert(joins == k + 1);
    }
    std::printf("overlap=%d wait_ms=%.2f wall_ms=%.2f\n", overlap, wait / 1e6, (now_ns()-start) / 1e6);
    return result;
}
int main() {
    const char* path = "eg-test-input.bin";
    std::ofstream(path, std::ios::binary).write("abcd", 4);
    const std::array<uint8_t, 4> expected{'a','b',0,'d'};
    for (bool enabled : {false, true}) {
        auto output = run(enabled, path);
        assert(output == expected);
    }
    std::promise<void> done;
    auto ready = done.get_future();
    done.set_value();
    assert(!EgChunkJoin(ready, true).deferred());
    ready.get();
    assert(!EgChunkJoin(ready, true).deferred());
    // Early exit: destruction of the async future drains writes before reuse.
    uint8_t slot = 0;
    {
        auto abandoned = std::async(std::launch::async, [&] {
            std::this_thread::sleep_for(10ms);
            slot = 7;
        });
        EgChunkJoin gate(abandoned, true);
        gate.consume(false, [] { assert(false); });
    }
    assert(slot == 7);
    std::remove(path);
}
