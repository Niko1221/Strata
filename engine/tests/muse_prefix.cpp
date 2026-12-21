// c++ -std=c++17 -O2 engine/tests/muse_prefix.cpp -o /tmp/muse-prefix && /tmp/muse-prefix
// Two forks of this API are live: museglimmer/muse_prefix.hpp (the serve-path reference this test pins
// by default) and glimmer/hip/muse_prefix.hpp (what the HIP engine calls). The CMake targets select one
// each; a standalone build exercises the default.
// This test uses assert for checks and side effects in both header variants.
// Keep assertions active even in Release and standalone builds.
#undef NDEBUG

#ifdef MUSE_PREFIX_HEADER
#include MUSE_PREFIX_HEADER
#else
#include "../src/museglimmer/muse_prefix.hpp"
#endif

#include <cassert>
#include <iostream>
#include <random>

using namespace strata::museglimmer::prefix;

static void pictures() {
    const std::vector<int32_t> ids{1, 200080, -1, -1, 200081, 2, 200080, -1, 200081, 3};
    const std::vector<float> a{1, 2, 3, 4, 5, 6};
    assert(common(ids, ids, a, a, 2) == ids.size());
    auto b = a;
    b[3] = -4;
    assert(common(ids, ids, a, b, 2) == 2);  // last component of the first image changed
    b = a;
    b[5] = -6;
    assert(common(ids, ids, a, b, 2) == 7);
    assert(common(ids, ids, {}, a, 2) == 2);
    auto shorter = ids;
    shorter.erase(shorter.begin() + 2);
    assert(common(ids, shorter, a, a, 2) == 2);
    assert(common(shorter, ids, a, a, 2) == 2);
    auto text = ids;
    text[2] = 200092; // literal token in GEN, not a GENI embedding
    assert(common(ids, text, a, {}, 2) == 2);
    assert(common(text, ids, {}, a, 2) == 2);
    auto followup = ids;
    followup.push_back(4);
    assert(common(ids, followup, a, a, 2) == ids.size());
    assert(skipped(ids, 3, 2) == 2); // restore inside first picture
    assert(skipped(ids, 7, 2) == 4);
    assert(skipped(ids, 8, 2) == 6);
}

constexpr int window = 2048, chunk = 128, ring = window + chunk - 1;
constexpr size_t context = 131072;

static void boundaries() {
    Checkpoints cp;
    int live = 0;
    auto transfer = [&](uint8_t* host, bool save) {
        if (save) std::memcpy(host, &live, sizeof(live));
        else std::memcpy(&live, host, sizeof(live));
    };
    assert(available(0, 0, window));
    assert(available(10, 0, window));
    assert(available(window - 1, 0, window));
    assert(available(window, 1, window));
    assert(!available(window - 1, 1, window));
    assert(available(window + 5, 6, window));
    assert(!available(window + 4, 6, window));
    live = 2048;
    cp.capture(2048, 0, ring, chunk, false, sizeof(live), transfer);
    live = 4096;
    cp.capture(4096, 4096 - ring, ring, chunk, true, sizeof(live), transfer);
    live = 8192;
    int oldest = live - ring;
    assert(cp.rewind(8192 - chunk, oldest, window, transfer) == 8192 - chunk && live == 8192);
    assert(cp.rewind(8192 - chunk - 1, oldest, window, transfer) == 4096 && live == 4096);
    assert(oldest == 4096 - ring);
    cp.truncate(4096);
    assert(cp.rewind(4096 - chunk, oldest, window, transfer) == 4096 - chunk);
    cp.truncate(4096 - chunk);
    assert(cp.rewind(4096 - chunk - 1, oldest, window, transfer) == 2048 && live == 2048);
    assert(oldest == 0);
    cp.truncate(0);
    oldest = 1;
    assert(cp.rewind(2047, oldest, window, transfer) == 0); // stale copies unreachable after reset
}

// Simulate batched writes before attention, including turns close to the
// configured context limit. Every visible cell must belong to this branch.
static void turns() {
    Checkpoints cp;
    std::vector<int32_t> expected, cells(ring, -1);
    auto transfer = [&](uint8_t* host, bool save) {
        if (save) std::memcpy(host, cells.data(), ring * sizeof(int32_t));
        else std::memcpy(cells.data(), host, ring * sizeof(int32_t));
    };
    int oldest = 0, serial = 0;
    std::mt19937 random(1);
    for (size_t turn = 0; turn < 128; ++turn) {
        const size_t match = random() % (expected.size() + 1);
        const size_t length = turn % 16 && match < context ? match + random() % (context - match) + 1 : context;
        const size_t pos = cp.rewind(match, oldest, window, transfer);
        assert(pos <= match);
        if (!pos) oldest = 0;
        cp.truncate(pos);
        expected.resize(match);
        while (expected.size() < length) expected.push_back(++serial);
        for (size_t start = pos; start < length; start += chunk) {
            const size_t end = std::min(start + chunk, length);
            for (size_t i = start; i < end; ++i) cells[i % ring] = expected[i];
            const size_t left = start + 1 > window ? start + 1 - window : 0;
            for (size_t i = left; i < end; ++i) assert(cells[i % ring] == expected[i]);
            oldest = std::max(oldest, (int)end - ring);
            cp.capture(end, oldest, ring, chunk, end == length, ring * sizeof(int32_t), transfer);
        }
    }
}

// Verify that a speculative mismatch followed by a single-token pending EOS
// preserves the high-water physical write position for ring-wrap reuse checks.
static void spec_eos_high_water() {
    int pos = 2200;
    int written = pos;
    int oldest = 0;
    // 16-row speculative verification writes [2200, 2216), keeps 1 anchor, emits pending EOS.
    const int verify_end = pos + 16;
    written = std::max(written, verify_end);
    pos += 1;  // keep anchor
    // Ordinary anchor forward advances s.pos to 2202, must NOT shrink written from 2216.
    pos += 1;
    written = std::max(written, pos);
    assert(written == 2216);
    oldest = std::max(oldest, written - ring);
    assert(oldest == 41);
    // Divergent follow-up matching 2074 requires row 27 (overwritten); 2075 requires row 28.
    assert(available(2074, 27, window));   // what buggy oldest=27 would wrongly accept
    assert(!available(2074, oldest, window));
    assert(!available(2075, oldest, window));
    assert(!available(2087, oldest, window));
    assert(available(2088, oldest, window));
    assert(available(2089, oldest, window));
}

int main() {
    pictures();
    boundaries();
    spec_eos_high_water();
    turns();
    std::cout << "Muse prefix tests passed\n";
}
