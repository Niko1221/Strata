#include "strata/spec/linear_draft_plan.hpp"
#include "strata/spec/draft_ledger.hpp"
#include "strata/spec/draft_scores.hpp"
#include <algorithm>
#include <cstdlib>
#include <random>
#include <type_traits>
using namespace strata::spec::linear;

#define CHECK(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #__VA_ARGS__); std::exit(1); } } while (false)

static_assert(!std::is_copy_constructible_v<Window>);
static_assert(!std::is_copy_assignable_v<Window>);

static void check_windows() {
    const Anchor at{2, 13, 128, 4};
    const std::int32_t offer[]{8, 15, 16};
    const std::int32_t answers[]{8, 15, 42, 23};
    const Proposal df{Source::df2, offer, 3};
    std::int32_t scratch[5]{-1, -1, -1, -1, -1};
    const Rows room{scratch, 4};
    const VerifiedRows result{scratch, answers, 4};
    auto allow = [](int) { return true; };
    Window w;
    CHECK(!w.stage(Mode::df2, at, df, 4, {scratch, 3}));
    CHECK(!w.stage(Mode::df2, at, df, 4, {nullptr, 4}));
    CHECK(!w.stage(Mode::mtp, at, df, 4, room));
    CHECK(!w.stage(Mode::mtp, at, {Source::mtp, offer, 1}, 3, room));
    CHECK(!w.stage(Mode::df2, at, {Source::df2, nullptr, 3}, 4, room));
    CHECK(!w.stage(Mode::idle, at, df, 1, room));
    CHECK(!w.stage(Mode::off, at, df, 1, room));
    CHECK(scratch[0] == -1);
    CHECK(w.stage(Mode::df2, at, df, 4, room));
    CHECK(scratch[0] == 4 && scratch[1] == 8 && scratch[2] == 15 && scratch[3] == 16 && scratch[4] == -1);
    CHECK(w.greedy(at, result, allow) == 3);
    CHECK(w.greedy(at, result, allow) == 0);
    for (Anchor wrong : {Anchor{2, 14, 128, 4}, Anchor{3, 13, 128, 4}, Anchor{2, 13, 129, 4}, Anchor{2, 13, 128, 5}}) {
        CHECK(w.stage(Mode::df2, at, df, 4, room));
        CHECK(w.greedy(wrong, result, allow) == 0);
        CHECK(w.greedy(at, result, allow) == 0);
    }
    CHECK(w.stage(Mode::df2, at, df, 4, room));
    CHECK(w.greedy(at, {scratch, answers, 2}, allow) == 0);
    CHECK(w.stage(Mode::df2, at, df, 4, room));
    CHECK(w.stage(Mode::df2, at, df, 2, {scratch, 2}));
    CHECK(w.greedy(at, {scratch, answers, 2}, allow) == 2);
    CHECK(w.stage(Mode::df2, at, df, 4, room));
    CHECK(!w.stage(Mode::df2, at, df, 2, {scratch, 1}));
    CHECK(w.greedy(at, result, allow) == 0);
    CHECK(w.stage(Mode::idle, at, {Source::none, nullptr, 0}, 1, room));
    CHECK(w.greedy(at, {scratch, answers, 1}, allow) == 1);
}

int main() {
    check_windows();
    CHECK(parse(nullptr) == Mode::off && parse("0") == Mode::off);
    CHECK(parse("solospec") == Mode::invalid && parse("AUTO") == Mode::invalid);
    CHECK(Binding{false, false, false, false, false}.supports(parse("raw")));
    CHECK(!Binding{true, true, false, false, false}.supports(Mode::raw));
    CHECK(Binding{true, true, false, false, false}.supports(parse("mtp_idle")));
    CHECK(!Binding{false, true, false, false, false}.supports(Mode::idle));
    CHECK(Binding{false, true, false, false, false}.supports(parse("mtp")));
    CHECK(!Binding{true, true, false, false, false}.supports(Mode::mtp));
    CHECK(Binding{true, false, true, true, true}.supports(parse("dflash2")));
    CHECK(!Binding{true, true, true, true, true}.supports(Mode::df2));
    CHECK(!Binding{true, false, true, false, false}.supports(Mode::df2));

    std::mt19937 g(9141);
    std::int32_t input[64]{}, drafts[63]{}, output[64]{};
    Window window;
    const Anchor at{3, 7, 200, 11};
    const Rows storage{input, 64};
    const Proposal proposal{Source::mtp, drafts, 63};
    Totals t;
    for (int n = 1; n <= 64; ++n) for (int j = 0; j < 1000; ++j) {
        const int mismatch = int(g() % n);
        const int cap = int(g() % n) + 1;
        const int stop = int(g() % n);
        for (int i = 0; i < n - 1; ++i) {
            drafts[i] = int(g() % 2048);
            output[i] = drafts[i] + (i == mismatch);
        }
        CHECK(window.stage(Mode::mtp, at, proposal, n, storage));
        const int keep = window.greedy(at, {input, output, n}, [&](int k) { return k < cap && k != stop; });
        CHECK(keep == std::min(std::min(mismatch + 1, cap), stop ? stop : n));
        t.observe(n, keep);
    }
    CHECK(t.rows == t.steps + t.offered && t.steps == 64000);
    CHECK(t.taken[0] <= t.tried[0] && t.tried[0] == 63000);
    const Proposal none{Source::none, nullptr, 0};
    CHECK(!window.stage(Mode::raw, at, none, 2, storage));
    CHECK(!window.stage(Mode::df2, at, {Source::df2, drafts, 63}, 65, storage));
    CHECK(!window.stage(Mode::mtp, at, proposal, 0, storage));
    CHECK(window.stage(Mode::raw, at, none, 1, storage));
    CHECK(window.greedy(at, {input, output, 1}, [](int) { return false; }) == 1);

    Request slot;
    slot.start(5, "mtp", 3);
    slot.totals.observe(4, 1);
    ++slot.totals.emitted;
    CHECK(slot.totals.offered == 3 && slot.totals.accepted == 0);
    slot.start(6, "mtp", 3);
    CHECK(slot.totals.steps == 0 && slot.totals.offered == 0 && slot.totals.emitted == 0);
    slot.totals.observe(2, 2);
    slot.start(6, "mtp", 3);
    CHECK(slot.totals.accepted == 1 && slot.totals.taken[0] == 1);

    float before[] = {0.125f, 0.5f, -2.0f}, after[] = {0.125f, 0.5f, -2.0f};
    const ScoreRow a{1, 23, 8, 1200, 1, before, 3}, b{1, 23, 8, 1200, 1, after, 3};
    CHECK(compare_committed(a, b, 3) == Match::exact);
    after[2] = -2.000000238418579f;
    CHECK(compare_committed(a, b, 3) == Match::different_score);
    after[2] = -2.0f;
    CHECK(compare_committed(a, b, 4) == Match::missing);
    auto wrong = b;
    wrong.scores = nullptr;
    CHECK(compare_committed(a, wrong, 3) == Match::missing);
    wrong = b;
    ++wrong.ordinal;
    CHECK(compare_committed(a, wrong, 3) == Match::misaligned);
    wrong = b;
    ++wrong.generation;
    CHECK(compare_committed(a, wrong, 3) == Match::misaligned);
    wrong = b;
    ++wrong.token;
    CHECK(compare_committed(a, wrong, 3) == Match::different_token);
    after[0] = -0.0f;
    before[0] = 0.0f;
    CHECK(compare_committed(a, b, 3) == Match::different_score);
    after[0] = before[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(compare_committed(a, b, 3) == Match::nonfinite);
    after[0] = before[0] = std::numeric_limits<float>::infinity();
    CHECK(compare_committed(a, b, 3) == Match::nonfinite);
    Totals bad;
    bad.observe(65, 1);
    CHECK(bad.invalid && bad.steps == 0);
}
