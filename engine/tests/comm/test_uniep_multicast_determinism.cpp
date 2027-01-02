// tests/comm/test_uniep_multicast_determinism.cpp - src/comm/uniep.hpp on the CPU: the Stirling arithmetic of the copies a
// top-8 token sends to 2 / 4 / 8 cards, the dispatch plan measured on routed tokens, the fixed-slot combine's independence of
// arrival order (0.0 difference), the card-order combine, the comm -> comp task order and the peer tier's row compaction.
#include "../../src/comm/split_dflash2.hpp"
#include "../../src/comm/uniep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace u = strata::comm::uniep;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);            \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

// top-k distinct experts per token (a router's choice), uniform
static std::vector<int32_t> route_distinct(int n_tok, int k, int n_expert, std::mt19937_64& g) {
    std::vector<int32_t> ids((size_t) n_tok * k);
    std::vector<int32_t> pool((size_t) n_expert);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < k; ++j) {   // partial Fisher-Yates
            std::uniform_int_distribution<int> d(j, n_expert - 1);
            std::swap(pool[(size_t) j], pool[(size_t) d(g)]);
            ids[(size_t) t * k + j] = pool[(size_t) j];
        }
    }
    return ids;
}
// k independent picks (repeats allowed): the model the Stirling formula counts
static std::vector<int32_t> route_independent(int n_tok, int k, int n_expert, std::mt19937_64& g) {
    std::vector<int32_t> ids((size_t) n_tok * k);
    std::uniform_int_distribution<int> d(0, n_expert - 1);
    for (auto& e : ids) e = d(g);
    return ids;
}

static void test_arithmetic() {
    CHECK(u::stirling2(8, 1) == 1.0);
    CHECK(u::stirling2(8, 2) == 127.0);
    CHECK(u::stirling2(8, 3) == 966.0);
    CHECK(u::stirling2(8, 4) == 1701.0);
    CHECK(u::stirling2(8, 8) == 1.0);
    CHECK(u::stirling2(8, 9) == 0.0);
    std::printf("arithmetic: K = 8 routed experts per token\n");
    const double want_red[] = {75.1, 55.0, 34.4};   // the published reductions, to one decimal
    int idx = 0;
    for (int W : {2, 4, 8}) {
        const double es = u::expected_ranks_stirling(W, 8), ec = u::expected_ranks_closed(W, 8);
        const double ed = u::expected_ranks_distinct(W, 8, 256);
        const double red = 100.0 * u::traffic_reduction(W, 8);
        std::printf("  EP%d: E[distinct cards] Stirling %.6f closed %.6f (|diff| %.1e) -> copies 8 -> %.4f = -%.2f%%; "
                    "top-8 of 256 distinct: %.6f = -%.2f%%\n",
                    W, es, ec, std::fabs(es - ec), es, red, ed, 100.0 * (1.0 - ed / 8.0));
        CHECK(std::fabs(es - ec) < 1e-12);
        CHECK(std::fabs(std::round(red * 10.0) / 10.0 - want_red[idx]) < 1e-9);
        CHECK(ed >= es);   // distinct picks reach at least as many cards
        ++idx;
    }
    CHECK(u::expected_ranks_stirling(2, 8) == 1.9921875);   // 2 (1 - 2^-8), exact in binary
}

static void test_plan_measured() {
    std::mt19937_64 g(20261208);
    const int T = 65536, K = 8, E = 256;
    std::printf("dispatch plans measured on %d routed tokens (top-8 of 256):\n", T);
    for (bool distinct : {false, true}) {
        const auto ids = distinct ? route_distinct(T, K, E, g) : route_independent(T, K, E, g);
        for (int W : {2, 4, 8}) {
            const auto pl = u::Placement::blocks(E, W);
            const auto p = u::plan_dispatch(ids.data(), T, K, pl, 0);
            const double expect = distinct ? u::expected_ranks_distinct(W, K, E) : u::expected_ranks_stirling(W, K);
            const double per_tok = (double) p.copies_dedup / T;
            // the per-token count is bounded by min(W, K); its stdev is under sqrt(W) / 2, so 6 sigma of the mean is generous
            const double tol = 6.0 * 0.5 * std::sqrt((double) W) / std::sqrt((double) T);
            std::printf("  %s EP%d: copies %lld -> %lld (%.4f per token, expected %.4f) = -%.2f%% all cards, "
                        "-%.2f%% over the link (remote %lld -> %lld); bytes q8 %.1f -> %.1f MiB\n",
                        distinct ? "distinct   " : "independent", W, (long long) p.copies_naive, (long long) p.copies_dedup,
                        per_tok, expect, 100.0 * p.reduction(), 100.0 * p.remote_reduction(), (long long) p.remote_naive,
                        (long long) p.remote_dedup, u::send_bytes_naive(p, 2048, false) / 1048576.0,
                        u::send_bytes_dedup(p, 2048, false) / 1048576.0);
            CHECK(p.copies_naive == (int64_t) T * K);
            CHECK(std::fabs(per_tok - expect) < tol);
            // every slot goes to exactly one card, every token at most once per card, tokens ascending
            std::vector<int> seen((size_t) T * K, 0);
            for (int r = 0; r < W; ++r) {
                const auto& tk = p.tok[(size_t) r];
                const auto& mk = p.mask[(size_t) r];
                CHECK(tk.size() == mk.size());
                for (size_t i = 0; i < tk.size(); ++i) {
                    if (i) CHECK(tk[i - 1] < tk[i]);
                    CHECK(mk[i] != 0);
                    for (int j = 0; j < K; ++j)
                        if ((mk[i] >> j) & 1) {
                            ++seen[(size_t) tk[i] * K + j];
                            CHECK(pl.rank_of[(size_t) ids[(size_t) tk[i] * K + j]] == r);
                        }
                }
            }
            CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
        }
    }
    {   // unused slots (id < 0) are not sent
        const int32_t ids[] = {0, -1, 200, -1};
        const auto p = u::plan_dispatch(ids, 1, 4, u::Placement::blocks(256, 2), 0);
        CHECK(p.copies_naive == 2 && p.copies_dedup == 2 && p.remote_dedup == 1);
    }
}

static void test_combine_determinism() {
    std::mt19937_64 g(7);
    const int T = 64, K = 8, E = 256, H = 256, W = 4;
    const auto ids = route_distinct(T, K, E, g);
    const auto pl = u::Placement::blocks(E, W);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> rows((size_t) T * K * H), w((size_t) T * K);
    for (auto& v : rows) v = nd(g) * 3.0f;
    for (int t = 0; t < T; ++t) {   // softmax-like positive weights
        float s = 0.0f;
        for (int j = 0; j < K; ++j) s += (w[(size_t) t * K + j] = std::exp(nd(g)));
        for (int j = 0; j < K; ++j) w[(size_t) t * K + j] /= s;
    }
    // rows "arrive" from the cards in a shuffled order and land in their fixed slots; the combine then runs
    std::vector<float> y_ref((size_t) T * H), y((size_t) T * H), arrived((size_t) T * K * H);
    u::combine_fixed_slot(rows.data(), w.data(), ids.data(), T, K, H, y_ref.data());
    std::vector<float> part((size_t) W * T * H), y_rank_ref((size_t) T * H);
    u::rank_partials(rows.data(), w.data(), ids.data(), T, K, H, pl, part.data());
    u::combine_rank_order(part.data(), W, T, H, y_rank_ref.data());
    std::vector<int> order((size_t) T * K);
    std::iota(order.begin(), order.end(), 0);
    double max_fixed = 0.0, max_rank = 0.0, max_arrival = 0.0, max_fast_vs_exact = 0.0;
    std::vector<float> y_arr0;
    for (int run = 0; run < 10; ++run) {
        std::shuffle(order.begin(), order.end(), g);
        std::fill(arrived.begin(), arrived.end(), std::nanf(""));
        std::vector<float> y_arr((size_t) T * H, 0.0f);   // the order-dependent baseline: add as rows arrive
        for (int o : order) {
            std::copy(rows.begin() + (size_t) o * H, rows.begin() + (size_t) (o + 1) * H, arrived.begin() + (size_t) o * H);
            const int t = o / K;
            for (int h = 0; h < H; ++h) y_arr[(size_t) t * H + h] = std::fma(w[(size_t) o], rows[(size_t) o * H + h], y_arr[(size_t) t * H + h]);
        }
        u::combine_fixed_slot(arrived.data(), w.data(), ids.data(), T, K, H, y.data());
        for (size_t i = 0; i < y.size(); ++i) max_fixed = std::max(max_fixed, (double) std::fabs(y[i] - y_ref[i]));
        u::rank_partials(arrived.data(), w.data(), ids.data(), T, K, H, pl, part.data());
        std::vector<float> yr((size_t) T * H);
        u::combine_rank_order(part.data(), W, T, H, yr.data());
        for (size_t i = 0; i < yr.size(); ++i) {
            max_rank = std::max(max_rank, (double) std::fabs(yr[i] - y_rank_ref[i]));
            max_fast_vs_exact = std::max(max_fast_vs_exact, (double) std::fabs(yr[i] - y_ref[i]));
        }
        if (run == 0) y_arr0 = y_arr;
        else
            for (size_t i = 0; i < y_arr.size(); ++i) max_arrival = std::max(max_arrival, (double) std::fabs(y_arr[i] - y_arr0[i]));
    }
    std::printf("combine over 10 shuffled arrival orders (T %d, K %d, H %d, EP%d): fixed-slot max diff %.1e, card-order max "
                "diff %.1e; add-on-arrival baseline max diff %.3e; card-order vs fixed-slot %.3e (rounding order only)\n",
                T, K, H, W, max_fixed, max_rank, max_arrival, max_fast_vs_exact);
    CHECK(max_fixed == 0.0);
    CHECK(max_rank == 0.0);
    CHECK(max_fast_vs_exact < 1e-4);
}

static void test_task_order() {
    std::mt19937_64 g(11);
    const int T = 1000, K = 8, E = 256, W = 4, tile = 128;
    const auto ids = route_distinct(T, K, E, g);
    const auto pl = u::Placement::blocks(E, W);
    // every card's plan (each card starts with its own tokens; here all cards route the same tokens for simplicity)
    std::vector<u::DispatchPlan> plans;
    for (int r = 0; r < W; ++r) plans.push_back(u::plan_dispatch(ids.data(), T, K, pl, r));
    for (int me = 0; me < W; ++me) {
        const auto tasks = u::task_order(plans, me, tile);
        int phase = 0;   // 0 sends, 1 local, 2 remote: never goes back
        std::vector<int64_t> rows_by_kind(3, 0);
        for (const auto& t : tasks) {
            CHECK((int) t.kind >= phase);
            phase = (int) t.kind;
            CHECK(t.rows > 0 && t.rows <= tile);
            rows_by_kind[(size_t) t.kind] += t.rows;
            if (t.kind == u::Task::kSend) CHECK(t.peer != me);
        }
        int64_t sends = 0, recv = 0;
        for (int d = 0; d < W; ++d) if (d != me) sends += (int64_t) plans[(size_t) me].tok[(size_t) d].size();
        for (int s = 0; s < W; ++s) if (s != me) recv += (int64_t) plans[(size_t) s].tok[(size_t) me].size();
        CHECK(rows_by_kind[0] == sends);
        CHECK(rows_by_kind[1] == (int64_t) plans[(size_t) me].tok[(size_t) me].size());
        CHECK(rows_by_kind[2] == recv);
    }
    std::printf("task order: sends, then E0 (local) tiles, then received tiles by source card - checked for EP%d\n", W);
}

static void test_compact_rows() {
    // the peer tier: kind 2 = the peer computes the entry
    const int32_t kind[] = {0, 0, 2, 0,   1, 1, 1, 1,   2, 2, 0, 0,   0, 1, 0, 1};
    std::vector<int32_t> sent, cof;
    const int n = u::compact_rows(kind, 4, 4, 2, sent, cof);
    CHECK(n == 2);
    CHECK(sent.size() == 2 && sent[0] == 0 && sent[1] == 2);
    CHECK(cof.size() == 4 && cof[0] == 0 && cof[1] == -1 && cof[2] == 1 && cof[3] == -1);
    // a top-8 window with a peer holding a share p of the routed experts: rows not sent
    std::mt19937_64 g(3);
    for (double p : {0.1, 0.25, 0.5}) {
        const int T = 8, K = 8, trials = 20000;
        std::bernoulli_distribution bd(p);
        int64_t rows_sent = 0;
        std::vector<int32_t> kd((size_t) T * K);
        for (int i = 0; i < trials; ++i) {
            for (auto& x : kd) x = bd(g) ? 2 : 0;
            rows_sent += u::compact_rows(kd.data(), T, K, 2, sent, cof);
        }
        const double frac = (double) rows_sent / ((double) trials * T);
        std::printf("peer tier compaction: peer share %.2f of the routed slots -> %.1f%% of a window's rows sent (expected "
                    "%.1f%%)\n", p, 100.0 * frac, 100.0 * (1.0 - std::pow(1.0 - p, 8)));
        CHECK(std::fabs(frac - (1.0 - std::pow(1.0 - p, 8))) < 0.01);
    }
}

static void test_split_dflash2_plan() {
    namespace sd = strata::comm::split_dflash2;
    if (std::getenv("STRATA_SPLIT_DFLASH2") == nullptr) CHECK(!sd::enabled());

    // Qwen4-35B-A3B: L=40, n_embd=2048, DFlash2 taps [19,23,27,31,35] block-input (layers [20,24,28,32,36])
    const std::vector<int> q4_taps = {19, 23, 27, 31, 35};
    // 2-stage split 20/20: all 5 block-input taps [20,24,28,32,36] sit on head stage 1 -> 0 forwarded
    {
        const auto p = sd::plan_pipeline_taps({20}, 40, 2048, q4_taps, true);
        CHECK(p.n_stages == 2 && p.head_stage == 1 && p.total_taps == 5);
        CHECK(p.forwarded_taps == 0 && p.forwarded_bytes_per_row == 0);
        CHECK(p.boundary_bytes_per_row == 4 * 2048 * 4);   // 32 KiB/row
        CHECK(p.stages[1].tap_layers.size() == 5 && p.stages[1].slot0 == 0);
    }
    // 3-stage split 12,28: stage 0 [0,12) has 0 taps; stage 1 [12,28) has [20,24] -> 2 taps forwarded (16 KiB/row, 32 KiB/tap @ 4 rows); stage 2 [28,40) has [28,32,36]
    {
        const auto p = sd::plan_pipeline_taps({12, 28}, 40, 2048, q4_taps, true);
        CHECK(p.n_stages == 3 && p.head_stage == 2 && p.total_taps == 5);
        CHECK(p.forwarded_taps == 2);
        CHECK(p.forwarded_bytes_per_row == 2 * 2048 * 4);   // 16 KiB/row (8 KiB/row/tap -> 32 KiB/tap at 4 rows)
        CHECK(!p.stages[0].forwards_to_head && p.stages[0].tap_layers.empty());
        CHECK(p.stages[1].forwards_to_head && p.stages[1].slot0 == 0 && p.stages[1].tap_layers == std::vector<int>({20, 24}));
        CHECK(!p.stages[2].forwards_to_head && p.stages[2].slot0 == 2 && p.stages[2].tap_layers == std::vector<int>({28, 32, 36}));
    }
    // 2-stage split 25/15: stage 0 [0,25) forwards [20,24] (2 taps) to head stage 1 [25,40)
    {
        const auto p = sd::plan_pipeline_taps({25}, 40, 2048, q4_taps, true);
        CHECK(p.forwarded_taps == 2 && p.stages[0].forwards_to_head && p.stages[0].slot0 == 0);
        CHECK(p.stages[1].slot0 == 2 && p.stages[1].tap_layers.size() == 3);
    }
    // Eager forwarding gate: off by default, never on same GPU, never during batch_rec
    CHECK(!sd::eager_forward_eligible(false, 0, 1, 2, false));
    CHECK(sd::eager_forward_eligible(true, 0, 1, 2, false));
    CHECK(!sd::eager_forward_eligible(true, 1, 1, 2, false));
    CHECK(!sd::eager_forward_eligible(true, 0, 1, 0, false));
    CHECK(!sd::eager_forward_eligible(true, 0, 1, 2, true));
    std::printf("split_dflash2 plan: Qwen4 L=40 taps [19,23,27,31,35] (block-input) verified on 2-stage and 3-stage splits\n");
}

static void test_switch_defaults() {
    if (std::getenv("STRATA_UNIEP_MULTICAST") == nullptr) CHECK(!u::multicast_on());
    if (std::getenv("STRATA_UNIEP_MULTICAST_EXACT") == nullptr) CHECK(!u::multicast_exact());
    if (std::getenv("STRATA_UNIEP_COMM_COMP") == nullptr) CHECK(!u::comm_comp_on());
}

int main() {
    test_arithmetic();
    test_plan_measured();
    test_combine_determinism();
    test_task_order();
    test_compact_rows();
    test_split_dflash2_plan();
    test_switch_defaults();
    if (g_fail) {
        std::fprintf(stderr, "test_uniep_multicast_determinism: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_uniep_multicast_determinism: all checks passed\n");
    return 0;
}
