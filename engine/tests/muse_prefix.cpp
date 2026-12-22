#undef NDEBUG
// c++ -std=c++17 -O2 engine/tests/muse_prefix.cpp -o /tmp/muse-prefix && /tmp/muse-prefix
#include "../src/glimmer/hip/muse_prefix.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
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

// Verify that a speculative write advancing past the ring high-water mark
// causes Checkpoints::rewind to fall back to the pre-wrap snapshot instead of
// serving evicted rows.
static void checkpoints_eos_and_eviction() {
    Checkpoints cp;
    int live = 0;
    auto transfer = [&](uint8_t* host, bool save) {
        if (save) std::memcpy(host, &live, sizeof(live));
        else std::memcpy(&live, host, sizeof(live));
    };

    // Pre-wrap snapshot at pos=2048 with oldest=0 (covers short prefixes safely).
    live = 2048;
    cp.capture(2048, 0, ring, chunk, false, sizeof(live), transfer);

    // 16-row speculative verification writes [2200, 2216), keeps 1 anchor, emits EOS.
    // Physical high water remains 2216 so oldest = max(0, 2216 - 2175) = 41.
    const int written = 2216;
    int oldest = std::max(0, written - ring);
    assert(oldest == 41);
    live = written;
    cp.capture(written, oldest, ring, chunk, true, sizeof(live), transfer);

    // Divergent follow-up matching 2074 requires row 27 (< 41): must restore pre-wrap 2048.
    assert(!available(2074, oldest, window));
    assert(available(2088, oldest, window));
    const size_t restored = cp.rewind(2074, oldest, window, transfer);
    assert(restored == 2048);
    assert(live == 2048);
    assert(oldest == 0);

    // Re-capture post-eviction state, verify in-window rewind does not restore, and truncate clears stale copy.
    oldest = 41;
    live = written;
    cp.capture(written, oldest, ring, chunk, true, sizeof(live), transfer);
    assert(cp.rewind(2088, oldest, window, transfer) == 2088);
    assert(oldest == 41);
    cp.truncate(2048);
    assert(cp.rewind(2074, oldest, window, transfer) == 2048);
    assert(oldest == 0);
}

static void skipped_oob_clamp() {
    const std::vector<int32_t> ids{1, 200080, -1, -1, 200081, 2};
    assert(skipped(ids, 0, 2) == 0);
    assert(skipped(ids, 3, 2) == 2);
    assert(skipped(ids, 4, 2) == 4);
    assert(skipped(ids, ids.size(), 2) == 4);
    assert(skipped(ids, ids.size() + 100, 2) == 4);
    assert(skipped({}, 10, 2) == 0);
}

static void nan_and_trailing_minus_one() {
    // Identical quiet-NaN bit patterns must NOT compare equal in common().
    const std::vector<int32_t> ids{1, 200080, -1, -1, 200081, 3};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> nan_a{1.0f, 2.0f, qnan, 4.0f};
    std::vector<float> nan_b(nan_a.size());
    std::memcpy(nan_b.data(), nan_a.data(), nan_a.size() * sizeof(float));
    assert(common(ids, ids, nan_a, nan_b, 2) == 2);

    // Identical trailing -1 placeholder runs match when embeddings match.
    const std::vector<int32_t> trail{1, 200080, -1, -1};
    const std::vector<float> emb{1.0f, 2.0f, 3.0f, 4.0f};
    assert(common(trail, trail, emb, emb, 2) == trail.size());
    auto emb_diff = emb;
    emb_diff[3] = 9.0f;
    assert(common(trail, trail, emb, emb_diff, 2) == 2);

    // Unequal-length trailing -1 runs still reject the whole picture.
    const std::vector<int32_t> trail_more{1, 200080, -1, -1, -1};
    const std::vector<float> emb_more{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    assert(common(trail, trail_more, emb, emb_more, 2) == 2);
    assert(common(trail_more, trail, emb_more, emb, 2) == 2);
}

static void golden_prefix_vectors() {
    const std::vector<int32_t> img{1, 200080, -1, -1, 200081, 3};
    const std::vector<int32_t> trail{1, 200080, -1, -1};
    const std::vector<int32_t> trail_long{1, 200080, -1, -1, -1};
    const std::vector<int32_t> lit{1, 200080, 200092, -1, 200081, 3};
    const std::vector<float> emb{1.f, 2.f, 3.f, 4.f};
    const std::vector<float> emb_diff{1.f, 2.f, 3.f, 5.f};
    const std::vector<float> emb_long{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> emb_nan{1.f, qnan, 3.f, 4.f};
    std::vector<float> emb_nan2(emb_nan.size());
    std::memcpy(emb_nan2.data(), emb_nan.data(), emb_nan.size() * sizeof(float));

    assert(common(img, img, emb, emb, 2) == 6);
    assert(common(img, img, emb, emb_diff, 2) == 2);
    assert(common(img, img, emb_nan, emb_nan2, 2) == 2);
    assert(common(trail, trail, emb, emb, 2) == 4);
    assert(common(trail, trail_long, emb, emb_long, 2) == 2);
    assert(common(img, lit, emb, emb, 2) == 2);
    assert(skipped(img, 99, 2) == 4);

    // width == 0 must reject -1 embedding markers and non-empty embedding vectors.
    assert(common(img, img, {}, {}, 0) == 2);
    assert(common(img, img, emb, emb, 0) == 0);
    assert(common({1, 2}, {1, 2}, emb, {}, 0) == 0);
    assert(common({1, 2}, {1, 2}, {}, emb, 0) == 0);

    // available() must reject negative oldest or negative window.
    assert(!available(10, -1, 2048));
    assert(!available(10, 0, -1));
    assert(!available(10, -1, -1));
}

int main() {
    pictures();
    boundaries();
    checkpoints_eos_and_eviction();
    skipped_oob_clamp();
    nan_and_trailing_minus_one();
    golden_prefix_vectors();
    turns();
    std::cout << "Muse prefix tests passed\n";
}
