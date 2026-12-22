#undef NDEBUG
// Host differential test for exact lossless on-GPU greedy verify reduction
// (engine/src/glimmer/hip/glimmer_hip.cu and muse_impl.cuh).
// From the repository root:
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined engine/tests/muse_greedy_verify.cpp -o /tmp/muse_greedy_verify && /tmp/muse_greedy_verify

#include "../src/glimmer/hip/muse_sampling.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::museglimmer;

// Exact mirror of GreedyRow / greedy_merge / k_greedy_argmax in muse_impl.cuh
// and verify_prefix_greedy in glimmer_hip.cu.
struct GreedyRow {
    float score;
    int id;
    int nonfinite;
};

static_assert(sizeof(GreedyRow) == 12, "GreedyRow must remain compact 12 bytes/row");

inline GreedyRow greedy_merge(GreedyRow a, GreedyRow b) {
    if (a.nonfinite | b.nonfinite) return {0.f, -1, 1};
    if (a.id < 0) return b;
    if (b.id < 0) return a;
    if (b.score > a.score || (b.score == a.score && b.id < a.id)) return b;
    return a;
}

constexpr int kGreedyChunks = 32;
constexpr int kGreedyThreads = 256;

// Simulates both GPU reduction stages with exact chunk/thread tree topology.
GreedyRow simulate_gpu_argmax_row(const float* row, int vocab) {
    std::vector<GreedyRow> parts(kGreedyChunks);
    for (int bx = 0; bx < kGreedyChunks; ++bx) {
        GreedyRow sh[kGreedyThreads];
        for (int t = 0; t < kGreedyThreads; ++t) {
            GreedyRow best{0.f, -1, 0};
            for (int i = bx * kGreedyThreads + t; i < vocab; i += kGreedyChunks * kGreedyThreads) {
                const float x = row[i];
                const GreedyRow v = std::isfinite(x) ? GreedyRow{x, i, 0} : GreedyRow{0.f, -1, 1};
                best = greedy_merge(best, v);
            }
            sh[t] = best;
        }
        for (int step = kGreedyThreads / 2; step > 0; step >>= 1) {
            for (int t = 0; t < step; ++t) sh[t] = greedy_merge(sh[t], sh[t + step]);
        }
        parts[bx] = sh[0];
    }
    GreedyRow sh[kGreedyThreads];
    for (int t = 0; t < kGreedyThreads; ++t) {
        GreedyRow best{0.f, -1, 0};
        for (int i = t; i < kGreedyChunks; i += kGreedyThreads) {
            best = greedy_merge(best, parts[i]);
        }
        sh[t] = best;
    }
    for (int step = kGreedyThreads / 2; step > 0; step >>= 1) {
        for (int t = 0; t < step; ++t) sh[t] = greedy_merge(sh[t], sh[t + step]);
    }
    return sh[0];
}

VerifiedPrefix verify_prefix_greedy(const std::vector<int>& ids, const GreedyRow* rows,
                                      int n_rows, int eos, int eot = -1) {
    VerifiedPrefix result;
    for (size_t i = 1; i < ids.size(); ++i) {
        if (static_cast<int>(i - 1) >= n_rows) break;
        const GreedyRow& r = rows[i - 1];
        if (r.nonfinite || r.id < 0) break;
        if (r.id != ids[i]) {
            result.pending = r.id;
            break;
        }
        ++result.keep;
        if ((eos >= 0 && r.id == eos) || (eot >= 0 && r.id == eot)) break;
    }
    return result;
}

void assert_matches_reference(const std::vector<int>& ids, const std::vector<float>& scores,
                              int vocab, int eos, int eot) {
    const int n_rows = static_cast<int>(scores.size()) / vocab;
    assert(static_cast<size_t>(n_rows) * vocab == scores.size());
    std::vector<GreedyRow> reduced(n_rows);
    for (int r = 0; r < n_rows; ++r) {
        reduced[r] = simulate_gpu_argmax_row(scores.data() + static_cast<size_t>(r) * vocab, vocab);
    }
    Sampling greedy;
    assert(!greedy.needs_logits());
    std::mt19937_64 rng_ref(777ULL);
    const std::mt19937_64 rng_init = rng_ref;
    const auto ref = verify_prefix(ids, scores.data(), vocab, greedy, {0, 1, 2}, rng_ref, eos, eot);
    assert(rng_ref == rng_init);
    const auto got = verify_prefix_greedy(ids, reduced.data(), n_rows, eos, eot);
    assert(got.keep == ref.keep && got.pending == ref.pending);
}

void test_needs_logits_gate() {
    Sampling s;
    assert(!s.needs_logits());
    s.temperature = -1.0f;
    s.top_k = 5;
    s.top_p = 0.5f;
    s.min_p = 0.1f;
    s.last_n = 16;
    assert(!s.needs_logits());

    s = Sampling{};
    s.temperature = 0.001f;
    assert(s.needs_logits());

    s = Sampling{};
    s.repeat = 1.05f;
    assert(s.needs_logits());

    s = Sampling{};
    s.freq = 0.1f;
    assert(s.needs_logits());

    s = Sampling{};
    s.present = -0.1f;
    assert(s.needs_logits());
}

void test_ties_and_signed_zero() {
    // Ties across thread and chunk boundaries must always select lowest index.
    for (int vocab : {2, 31, 32, 255, 256, 257, 10000}) {
        std::vector<float> row(vocab, -10.f);
        row[0] = 3.5f;
        row[vocab - 1] = 3.5f;
        if (vocab > 256) row[256] = 3.5f;
        if (vocab > 512) row[512] = 3.5f;
        const GreedyRow g0 = simulate_gpu_argmax_row(row.data(), vocab);
        assert(!g0.nonfinite && g0.id == 0 && g0.score == 3.5f);

        std::fill(row.begin(), row.end(), -10.f);
        const int first_tie = vocab / 3;
        row[first_tie] = 7.25f;
        row[vocab - 1] = 7.25f;
        const GreedyRow g1 = simulate_gpu_argmax_row(row.data(), vocab);
        assert(!g1.nonfinite && g1.id == first_tie && g1.score == 7.25f);
        assert_matches_reference({1, first_tie}, row, vocab, -1, -1);
    }

    // Signed zero: -0.0f == +0.0f in IEEE 754, so lowest index wins regardless of sign.
    const float neg0 = -0.0f;
    const float pos0 = +0.0f;
    for (int vocab : {2, 300, 9000}) {
        std::vector<float> row(vocab, -1.0f);
        const int i_lo = (vocab > 100) ? 17 : 0;
        const int i_hi = vocab - 1;
        row[i_lo] = neg0;
        row[i_hi] = pos0;
        const GreedyRow a = simulate_gpu_argmax_row(row.data(), vocab);
        assert(!a.nonfinite && a.id == i_lo);
        assert_matches_reference({0, i_lo}, row, vocab, -1, -1);

        row[i_lo] = pos0;
        row[i_hi] = neg0;
        const GreedyRow b = simulate_gpu_argmax_row(row.data(), vocab);
        assert(!b.nonfinite && b.id == i_lo);
        assert_matches_reference({0, i_lo}, row, vocab, -1, -1);
    }

    // All -FLT_MAX row.
    std::vector<float> flt_min_row(513, -std::numeric_limits<float>::max());
    const GreedyRow m = simulate_gpu_argmax_row(flt_min_row.data(), 513);
    assert(!m.nonfinite && m.id == 0);
    assert_matches_reference({0, 0}, flt_min_row, 513, -1, -1);
}

void test_nonfinite_propagation() {
    constexpr int vocab = 600;
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        for (int bad_idx : {0, 1, 255, 256, 599}) {
            std::vector<float> row(vocab, 0.5f);
            row[12] = 100.0f;
            row[bad_idx] = bad;
            const GreedyRow g = simulate_gpu_argmax_row(row.data(), vocab);
            assert(g.nonfinite == 1 && g.id == -1);
            assert_matches_reference({0, 12}, row, vocab, -1, -1);
        }
    }

    // Row 0 accepted, row 1 has NaN -> keep=2, pending=-1 (mirrors verify_prefix).
    std::vector<float> scores(3 * vocab, 0.f);
    scores[0 * vocab + 5] = 2.0f;
    scores[1 * vocab + 7] = 2.0f;
    scores[1 * vocab + 411] = std::numeric_limits<float>::quiet_NaN();
    scores[2 * vocab + 9] = 2.0f;
    assert_matches_reference({1, 5, 7, 9}, scores, vocab, -1, -1);
}

void test_early_full_accept_and_stop_tokens() {
    constexpr int vocab = 300;
    constexpr int drafts = 15;
    constexpr int rows = drafts + 1; // n = 16
    assert(rows * sizeof(GreedyRow) == 192);
    assert(static_cast<size_t>(rows) * 202048 * sizeof(float) == 12931072);

    std::vector<float> scores(rows * vocab, -1.0f);
    std::vector<int> ids{42};
    for (int r = 0; r < drafts; ++r) {
        const int tok = 10 + r;
        scores[r * vocab + tok] = 5.0f;
        ids.push_back(tok);
    }
    // Full acceptance (all 15 drafts match).
    assert_matches_reference(ids, scores, vocab, -1, -1);

    // Reject at every single position 0..drafts-1.
    for (int miss = 0; miss < drafts; ++miss) {
        auto mod_ids = ids;
        mod_ids[miss + 1] = 250; // guaranteed mismatch
        assert_matches_reference(mod_ids, scores, vocab, -1, -1);
    }

    // Empty draft list (anchor only).
    assert_matches_reference({42}, scores, vocab, -1, -1);

    // EOS and EOT stop tokens (including token id 0 and ignore_eos = -1).
    assert_matches_reference(ids, scores, vocab, 13, -1);
    assert_matches_reference(ids, scores, vocab, -1, 17);
    assert_matches_reference(ids, scores, vocab, 13, 17);
    assert_matches_reference(ids, scores, vocab, 17, 13);

    std::vector<float> zero_eot(3 * vocab, -2.0f);
    zero_eot[0 * vocab + 0] = 3.0f;
    zero_eot[1 * vocab + 4] = 3.0f;
    assert_matches_reference({9, 0, 4}, zero_eot, vocab, -1, 0);
    assert_matches_reference({9, 0, 4}, zero_eot, vocab, -1, -1);

    // Mismatch that lands on EOS sets pending = EOS and keeps only anchor.
    auto miss_eos = ids;
    miss_eos[1] = 99;
    assert_matches_reference(miss_eos, scores, vocab, 10, -1);
}

void test_random_differential_fuzz() {
    std::mt19937 rng(0x6E33D701u);
    std::uniform_int_distribution<int> vdist(1, 700);
    std::uniform_int_distribution<int> ndist(1, 16);
    std::uniform_real_distribution<float> fdist(-5.0f, 5.0f);
    std::uniform_int_distribution<int> coin(0, 9);

    for (int iter = 0; iter < 500; ++iter) {
        const int vocab = vdist(rng);
        const int n = ndist(rng);
        std::vector<float> scores(static_cast<size_t>(n) * vocab);
        for (float& v : scores) v = fdist(rng);
        // Inject frequent ties and occasional signed zero.
        for (int r = 0; r < n; ++r) {
            if (coin(rng) < 3 && vocab >= 2) {
                const int a = static_cast<int>(rng() % vocab);
                const int b = static_cast<int>(rng() % vocab);
                scores[static_cast<size_t>(r) * vocab + b] = scores[static_cast<size_t>(r) * vocab + a];
            }
            if (coin(rng) == 0) {
                const int idx = static_cast<int>(rng() % vocab);
                scores[static_cast<size_t>(r) * vocab + idx] = (coin(rng) < 5) ? -0.0f : +0.0f;
            }
        }
        std::vector<int> ids(n);
        ids[0] = static_cast<int>(rng() % vocab);
        for (int r = 1; r < n; ++r) {
            if (coin(rng) < 6) {
                const auto best = simulate_gpu_argmax_row(scores.data() + static_cast<size_t>(r - 1) * vocab, vocab);
                ids[r] = best.id >= 0 ? best.id : 0;
            } else {
                ids[r] = static_cast<int>(rng() % vocab);
            }
        }
        const int eos = (coin(rng) < 4) ? static_cast<int>(rng() % vocab) : -1;
        const int eot = (coin(rng) < 4) ? static_cast<int>(rng() % vocab) : -1;
        assert_matches_reference(ids, scores, vocab, eos, eot);
    }
}

} // namespace

int main() {
    test_needs_logits_gate();
    test_ties_and_signed_zero();
    test_nonfinite_propagation();
    test_early_full_accept_and_stop_tokens();
    test_random_differential_fuzz();
    std::puts("muse_greedy_verify: exact lossless greedy verify reduction checks passed");
    return 0;
}
