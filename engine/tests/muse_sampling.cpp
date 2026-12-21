// From the repository root:
// c++ -std=c++17 -O2 -Iengine/include engine/tests/muse_sampling.cpp -o /tmp/muse_sampling && /tmp/muse_sampling
// Keep this assertion-based test active in optimized builds, including standalone runs.
#undef NDEBUG

#ifdef STRATA_TEST_MUSE_CUDA_SAMPLER
#include "../src/museglimmer/muse_sampling.hpp"
#else
#include "../src/glimmer/hip/muse_sampling.hpp"
#endif

#include <cassert>
#include <cstdio>
#include <limits>

using namespace strata::museglimmer;

// Hold the target rows fixed. Force a miss at every possible position,
// then compare the emitted tokens AND the next RNG state with ordinary
// sampling, including after a full match and when no proposal fits.
static void match_plain(const Sampling& sampling, unsigned seed) {
    const std::vector<int32_t> history = {1, 0, 1, 3, 0};
    const std::vector<float> rows = {
        1.4f, 1.1f, .9f, -.3f, .4f,
        .8f, 1.2f, .6f, .7f, .5f,
        .5f, .3f, -.2f, 1.1f, .4f,
        .1f, .9f, .9f, 1.6f, .8f
    };
    for (int miss = 0; miss <= 4; ++miss) {
        std::mt19937_64 plain(seed), draft(seed);
        std::vector<int32_t> hist = history;
        std::vector<int> ids{history.back()};
        int pending = -1;
        for (int i = 0; i < 4; ++i) {
            auto begin = rows.begin() + i * 5;
            std::vector<float> row(begin, begin + 5);
            const int id = sample(row, sampling, hist, plain);
            if (i == miss) {
                pending = id;
                ids.push_back((id + 1) % 5);
                ids.resize(5, 1);
                break;
            }
            hist.push_back(id);
            ids.push_back(id);
        }
        const auto result = verify_prefix(ids, rows.data(), 5, sampling, history, draft, -1);
        assert(result.keep == miss + 1 && result.pending == pending);
        assert(plain == draft);
    }
    std::mt19937_64 rng(seed);
    const auto single = verify_prefix({0}, nullptr, 5, sampling, history, rng, -1);
    assert(single.keep == 1 && single.pending == -1 && rng == std::mt19937_64(seed));
}

static void distribution() {
    Sampling s;
    s.temperature = .8f;
    const float scores[] = {0.f, s.temperature * std::log(3.f)};
    std::mt19937_64 rng(10);
    int count = 0;
    constexpr int trials = 50000;
    for (int i = 0; i < trials; ++i) {
        // The draft always proposes token 0 even though 1 is more likely.
        const auto r = verify_prefix({1, 0}, scores, 2, s, {1}, rng, -1);
        if (r.keep == 2) {
            assert(r.pending == -1);
            ++count;
        } else assert(r.keep == 1 && r.pending == 1);
    }
    assert(std::abs(count / double(trials) - .25) < .01);
    std::printf("P(token 0) with constant draft 0: %d/%d (target 0.25)\n", count, trials);
}

static void stop_conditions() {
    Sampling s;
    s.temperature = .7f;
    s.top_k = 1;
    const float scores[] = {0.f, 1.f, 2.f, 0.f};
    std::mt19937_64 rng(11), expected(11);
    std::vector<float> row{0.f, 1.f};
    assert(sample(row, s, {0}, expected) == 1);
    const auto match = verify_prefix({0, 1, 0}, scores, 2, s, {0}, rng, 1);
    assert(match.keep == 2 && match.pending == -1 && expected == rng);
    rng.seed(11);
#ifndef STRATA_TEST_MUSE_CUDA_SAMPLER
    // Only the HIP helper currently takes a separate EOT token.
    const auto match_eot = verify_prefix({0, 1, 0}, scores, 2, s, {0}, rng, 99, 1);
    assert(match_eot.keep == 2 && match_eot.pending == -1 && expected == rng);
    rng.seed(11);
#endif
    const auto miss = verify_prefix({0, 0, 0}, scores, 2, s, {0}, rng, 1);
    assert(miss.keep == 1 && miss.pending == 1 && expected == rng);
    const auto ignored = verify_prefix({0, 1, 0}, scores, 2, s, {0}, rng, -1);
    assert(ignored.keep == 3 && ignored.pending == -1);
    const float bad[] = {0.f, std::numeric_limits<float>::quiet_NaN()};
    expected = rng;
    const auto invalid = verify_prefix({0, 1}, bad, 2, s, {0}, rng, -1);
    assert(invalid.keep == 1 && invalid.pending == -1 && expected == rng);
}

static void rewind() {
    constexpr int w = 2048, block = 16, ring = w + block;
    for (int pos : {w - 1, w, w + 1, 4096, 131072 - block}) {
        DraftSpan span{pos, pos};
        span.record(pos + block);  // all mask rows physically written
        span.record(pos + 5);      // anchor and four proposals
        span.end = pos + 1;        // all proposals rejected
        assert(span.written == pos + block);
        assert(span.rewind(pos + 1, pos + 1, w, ring) == pos + 1);
        assert(span.rewind(pos - 10, pos - 1, w, ring) == pos - 10);
        assert(span.written == pos + block);
        const int expected = pos > w ? 0 : pos - 11;
        assert(span.rewind(pos - 11, pos - 2, w, ring) == expected);
        if (!expected) assert(span.written == 0);
    }
    // Target can still rewind 100 rows here. An early draft query
    // requires the checkpoint, a longer suffix can refill live taps.
    DraftSpan masked{2341, 2357};
    assert(masked.required_oldest(166, 2250, w, ring) == 293);
    assert(masked.required_oldest(166, 2340, w, ring) == 166);
    assert(masked.required_oldest(310, 2250, w, ring) == 310);
    DraftSpan span{4096, 4100};
    assert(span.rewind(4097, 4100, w, ring) == 0);
    assert(span.end == 0 && span.written == 0);
}

static void top_k_disabled_full_vocab() {
    Sampling s;
    s.temperature = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    s.min_p = 0.0f;
    constexpr int vocab = 128;
    std::vector<float> logits(vocab, 0.0f);
    // Slight slope so indices 0..63 are ranked ahead of 64..127, while all remain eligible.
    for (int i = 0; i < vocab; ++i) logits[i] = -0.001f * static_cast<float>(i);
    std::mt19937_64 rng(42);
    int above_64 = 0;
    constexpr int trials = 2000;
    for (int i = 0; i < trials; ++i) {
        auto copy = logits;
        const int id = sample(copy, s, {}, rng);
        assert(id >= 0 && id < vocab);
        if (id >= 64) ++above_64;
    }
    assert(above_64 > 700);
    std::printf("top_k=0 full-vocab test: %d/%d draws >= 64 (vocab=%d)\n", above_64, trials, vocab);
}

static void draft_budget_never_passes_context() {
    assert(draft_budget(16, 24, 1) == 1);
    assert(draft_budget(16, 3, 4096) == 3);
    assert(draft_budget(4, 24, 4096) == 4);
    assert(draft_budget(16, 24, 0) == 1);
}

int main() {
    draft_budget_never_passes_context();
    for (int window : {-1, 0, 1, 3, 64}) {
        Sampling s;
        s.last_n = window;
        s.repeat = 1.3f;
        s.freq = .25f;
        s.present = .4f;
        match_plain(s, 42);
        s.temperature = .85f;
        s.top_k = 4;
        s.top_p = .83f;
        s.min_p = .21f;
        for (int seed = 0; seed < 1024; ++seed) match_plain(s, seed);
    }
    distribution();
    stop_conditions();
    top_k_disabled_full_vocab();
    rewind();
    std::puts("Muse target sampling, penalties, stop tokens, top_k=0, rollback and draft ring checks passed");
}
