// engine/tests/dsv41/ds4_marks_test.cpp
// Pure host C++20 unit test for dsv41 restore point planning (`plan_prompt_marks`,
// `auto_tail_mark`, `mark_plan`, `mark_victim`, `latest_point`) and issue #11810
// cancel-and-retry prefix recovery boundaries.
#include "ds4_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace {
using namespace strata::ds4;
int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

// Minimal state machine mirroring Model's ck[0..2] + mk[0..cap) + prompt_begin/feed_mark/prompt_end
// so tests exercise the exact production `plan_prompt_marks()` output rather than hand-crafted lists.
struct SimState {
    int cap = 4;
    int64_t pos = 0;
    int64_t ck[3] = {-1, -1, -1};
    std::vector<MarkUse> mk;
    uint64_t clock = 0;

    void mark(int64_t at, bool shared, bool preserve_shared = false) {
        if (cap <= 0 || at <= 0) return;
        for (MarkUse& x : mk) {
            if (x.pos == at) {
                x.shared = x.shared || shared;
                x.used = ++clock;
                return;
            }
        }
        if ((int) mk.size() >= cap) {
            const int v = mark_victim(mk, preserve_shared);
            if (v < 0) return;
            mk[(size_t) v] = {at, shared, ++clock};
        } else {
            mk.push_back({at, shared, ++clock});
        }
    }

    int64_t restorable(int64_t limit) const {
        std::vector<int64_t> at = {ck[0], ck[1], ck[2]};
        for (const MarkUse& x : mk) at.push_back(x.pos);
        const int b = latest_point(at, limit, pos);
        return b < 0 ? -1 : at[(size_t) b];
    }

    bool restore(int64_t limit) {
        const int64_t r = restorable(limit);
        if (r < 0) return false;
        pos = r;
        for (int64_t& c : ck)
            if (c > pos) c = -1;
        mk.erase(std::remove_if(mk.begin(), mk.end(), [this](const MarkUse& x) { return x.pos > pos; }), mk.end());
        for (MarkUse& x : mk)
            if (x.pos == pos) x.used = ++clock;
        return true;
    }

    // Run prompt_begin -> prefill -> prompt_end using production plan_prompt_marks().
    // If stop_after_first_cut is true, simulates STOP during prefill after the first cut > from.
    PromptMarkPlan run_prompt(int64_t from, int64_t total, const std::vector<int64_t>& asked = {},
                              int64_t shared = -1, bool allow_auto_tail = true, bool last_window = false,
                              bool prefix_stop = false, bool marks_inside_ok = true,
                              const std::vector<std::pair<int64_t, int64_t>>& spans = {},
                              bool stop_after_first_cut = false) {
        const auto plan = plan_prompt_marks(
            asked, shared, from, total, cap, 131072, allow_auto_tail, last_window, prefix_stop, spans,
            [marks_inside_ok](int, const std::vector<int64_t>&) { return marks_inside_ok; });
        if (plan.keep_ck1_from) ck[1] = from;
        size_t next_cut = 0;
        if (!plan.cuts.empty() && plan.cuts[0].pos == from) mark(from, plan.cuts[next_cut++].shared);
        if (plan.persist_from) mark(from, false, /*preserve_shared=*/true);
        if (stop_after_first_cut) {
            if (next_cut < plan.cuts.size()) {
                pos = plan.cuts[next_cut].pos;
                mark(pos, plan.cuts[next_cut].shared);
            }
            // Prefill STOP recovery must restore to exact `from`
            return plan;
        }
        for (size_t i = next_cut; i < plan.cuts.size(); ++i) mark(plan.cuts[i].pos, plan.cuts[i].shared);
        ck[1] = total - 1;   // feed_mark overwrites ck[1]
        pos = total;
        ck[0] = total;       // prompt_end overwrites ck[0]
        return plan;
    }
};

}  // namespace

int main() {
    // 1. auto_tail_mark boundaries (min_read = 512 covers both flow_min=96 and resident chunk_min=512)
    CHECK(auto_tail_mark(0, 46074) == 46070, "cold 46074 prompt places auto_tail at 46070");
    CHECK(auto_tail_mark(46056, 46074) == -1, "short 18-token continuation does not emit auto_tail");
    CHECK(auto_tail_mark(0, 511) == -1, "prompt shorter than kAutoTailMinRead (512) does not emit auto_tail");
    CHECK(auto_tail_mark(0, 512) == 508, "prompt of exactly 512 tokens places auto_tail at 508");
    CHECK(auto_tail_mark(10000, 46074) == 46070, "long continuation places auto_tail at 46070");
    CHECK(auto_tail_mark(-1, 1000) == -1, "negative from returns -1");

    // 2. Picture span boundaries
    {
        // Picture ending right before 2-token <|Assistant|><think>: [45800, 46072)
        const std::vector<std::pair<int64_t, int64_t>> spans = {{45800, 272}};
        CHECK(auto_tail_mark(0, 46074, kAutoTailMinRead, 4, spans) == 46072,
              "auto_tail inside trailing picture span snaps to span end (46072)");
    }
    {
        // Picture reaching total - 1: snap to span start
        const std::vector<std::pair<int64_t, int64_t>> spans = {{45800, 273}};
        CHECK(auto_tail_mark(0, 46074, kAutoTailMinRead, 4, spans) == 45800,
              "auto_tail inside span reaching total-1 snaps to span start (45800)");
    }
    {
        // Picture ending exactly at `from` does not interfere with continuation marks
        const std::vector<std::pair<int64_t, int64_t>> spans = {{100, 900}};
        CHECK(auto_tail_mark(1000, 2000, kAutoTailMinRead, 4, spans) == 1996,
              "picture span ending at from (1000) leaves auto_tail at 1996");
    }

    // 3. Issue #11810 Event 2 end-to-end simulation via production plan_prompt_marks():
    // Turn 1 cold 46000 -> gen 56 -> Turn 2 continuation (from=46056, total=46074) -> gen 567 + cancel ->
    // Retry appends 58 tokens, chat_template rewrites tail so LCP = 46071 (total - 3) or 46072 (total - 2).
    {
        SimState st;
        st.run_prompt(0, 46000);
        st.pos = 46056;
        st.run_prompt(46056, 46074);
        st.pos = 46641;   // cancelled after 567 generated tokens
        CHECK(st.restorable(46071) == 46056, "Event 2 retry (LCP=total-3) recovers turn boundary 46056");
        CHECK(st.restorable(46072) == 46056, "Event 2 retry (LCP=total-2) recovers turn boundary 46056");
        CHECK(st.restorable(46073) == 46073, "exact prompt retry still hits ck[1]=46073");
        CHECK(st.restorable(46056) == 46056, "edit of last user message recovers 46056");
    }

    // 4. Cold Turn 1 (>= 512 tokens) cancelled mid-decode + retry with appended user message
    {
        SimState st;
        st.run_prompt(0, 46074);
        st.pos = 46641;
        CHECK(st.restorable(46071) == 46070, "cold Turn 1 retry (LCP=total-3) recovers auto_tail 46070");
        CHECK(st.restorable(46072) == 46070, "cold Turn 1 retry (LCP=total-2) recovers auto_tail 46070");
        CHECK(st.restorable(46073) == 46073, "cold Turn 1 exact retry hits ck[1]=46073");
    }

    // 5. Regression guard: STRATA_DS4_RESTORE_POINTS=1 + STOP during prefill after explicit mark
    {
        SimState st;
        st.cap = 1;
        st.run_prompt(0, 1000);
        st.pos = 1050;
        // Continuation with explicit mark at 1500, STOP arrives right after mark(1500) evicts from=1050 from mk!
        st.run_prompt(1050, 2000, {1500}, -1, true, false, false, false, {}, /*stop_after_first_cut=*/true);
        // Dedicated ck[1] MUST still hold 1050 so prefill STOP rollback succeeds!
        CHECK(st.restore(1050) && st.pos == 1050,
              "cap=1 prefill STOP after mid-prefill mark eviction must still restore exact from=1050 via ck[1]");
    }

    // 6. Regression guard: cap=0 disables all marks while preserving ck[1] prefill-STOP safety
    {
        const auto plan = plan_prompt_marks(
            {1500}, 500, 1000, 46074, /*cap=*/0, 131072, true, false, false, {},
            [](int, const std::vector<int64_t>&) { return true; });
        CHECK(plan.cuts.empty(), "cap=0 emits no cuts");
        CHECK(plan.keep_ck1_from, "cap=0 still keeps ck[1] at from for prefill STOP");
        CHECK(!plan.persist_from, "cap=0 does not persist from in mk");
    }

    // 7. Regression guard: --parallel with STRATA_DS4_READ_PIECES=1 (allow_auto_tail=false)
    {
        const auto plan = plan_prompt_marks(
            {}, -1, 0, 46074, 4, 131072, /*allow_auto_tail=*/false, false, false, {},
            [](int, const std::vector<int64_t>&) { return true; });
        CHECK(plan.cuts.empty(), "allow_auto_tail=false must not inject inner marks that block read_pieces yielding");
    }

    // 8. Regression guards: DS4_LAST_WINDOW, STRATA_DS4_PREFIX_STOP, and marks_inside=false
    {
        const auto p_lw = plan_prompt_marks(
            {}, -1, 0, 46074, 4, 131072, true, /*last_window=*/true, false, {},
            [](int, const std::vector<int64_t>&) { return true; });
        CHECK(p_lw.cuts.empty(), "DS4_LAST_WINDOW=1 suppresses auto_tail");

        const auto p_ps = plan_prompt_marks(
            {}, /*shared=*/5000, 0, 46074, 4, 131072, true, false, /*prefix_stop=*/true, {},
            [](int, const std::vector<int64_t>&) { return true; });
        CHECK(p_ps.cuts.size() == 1 && p_ps.cuts[0].pos == 5000 && p_ps.cuts[0].shared,
              "STRATA_DS4_PREFIX_STOP=1 keeps only shared cut, no auto_tail");

        const auto p_no_in = plan_prompt_marks(
            {}, -1, 0, 46074, 4, 131072, true, false, false, {},
            [](int, const std::vector<int64_t>&) { return false; });
        CHECK(p_no_in.cuts.empty(), "marks_inside=false suppresses auto_tail to guarantee zero extra feed splits");
    }

    // 9. Shared mark preservation across turn boundaries and auto_tail marks
    {
        SimState st;
        st.cap = 3;
        st.run_prompt(0, 10000, {}, /*shared=*/4000);   // mk: [4000(shared), 9996]
        st.pos = 10050;
        st.run_prompt(10050, 10100);                    // mk: [4000(shared), 9996, 10050]
        st.pos = 10200;
        st.run_prompt(10200, 10250);                    // evicts 9996 (oldest non-shared), keeps 4000(shared)
        CHECK(st.restorable(4000) == 4000, "shared mark at 4000 survives turn-boundary evictions");
        CHECK(st.restorable(10247) == 10200, "latest turn boundary 10200 is restorable");
    }

    // 10. Exact prompt retry (from == total - 1) does not pollute mk with duplicate total - 1
    {
        const auto plan = plan_prompt_marks(
            {}, -1, 46073, 46074, 4, 131072, true, false, false, {},
            [](int, const std::vector<int64_t>&) { return true; });
        CHECK(plan.keep_ck1_from && !plan.persist_from && plan.cuts.empty(),
              "exact retry (from == total - 1) skips mk persistence");
    }

    // 11. Regression guard: automatic tail mark never evicts caller's explicit marks under small cap
    {
        SimState st;
        st.cap = 2;
        st.run_prompt(0, 1000, {}, /*shared=*/500);     // mk: [500(shared), 996]
        st.pos = 1050;
        // Caller explicitly requests mark at 1500; auto_tail (1996) must NOT be injected to evict 1500!
        const auto plan = st.run_prompt(1050, 2000, /*asked=*/{1500});
        CHECK(plan.cuts.size() == 1 && plan.cuts[0].pos == 1500,
              "explicit marks=1500 suppresses automatic tail mark 1996");
        CHECK(st.restorable(500) == 500 && st.restorable(1500) == 1500,
              "both shared mark (500) and explicit mark (1500) survive under cap=2");
    }

    // 12. Regression guard: DS4_CHUNK_MIN / DS4_PICK_MIN / DS4_PICK=adaptive prevent feed_windows split
    {
        CHECK(auto_tail_min_read(nullptr, nullptr, nullptr) == kAutoTailMinRead, "default min_read is 512");
        CHECK(auto_tail_min_read("1024", nullptr, nullptr) == 1024, "DS4_CHUNK_MIN=1024 raises min_read to 1024");
        CHECK(auto_tail_min_read(nullptr, "1024", nullptr) == 1024, "DS4_PICK_MIN=1024 raises min_read to 1024");
        CHECK(auto_tail_min_read(nullptr, nullptr, "adaptive") == -1, "DS4_PICK=adaptive disables auto_tail");

        const auto p_chunk = plan_prompt_marks(
            {}, -1, 0, 512, 4, 131072, true, false, false, {},
            [](int, const std::vector<int64_t>&) { return true; },
            auto_tail_min_read("1024", nullptr, nullptr));
        CHECK(p_chunk.cuts.empty(), "512-token read with DS4_CHUNK_MIN=1024 skips auto_tail");

        const auto p_adapt = plan_prompt_marks(
            {}, -1, 0, 46074, 4, 131072, true, false, false, {},
            [](int, const std::vector<int64_t>&) { return true; },
            auto_tail_min_read(nullptr, nullptr, "adaptive"));
        CHECK(p_adapt.cuts.empty(), "DS4_PICK=adaptive skips auto_tail");
    }

    // A STOP before the first new token must leave the older shared point available for an edited retry.
    for (int cap : {1, 2}) {
        SimState st;
        st.cap = cap;
        st.run_prompt(0, 600, {}, /*shared=*/300);
        st.run_prompt(600, 650, {}, -1, true, false, false, true, {}, /*stop_after_first_cut=*/true);
        CHECK(st.restore(600) && st.pos == 600, "cap=%d: STOP restores the exact prompt start", cap);
        CHECK(st.restorable(400) == 300, "cap=%d: edited retry can reuse the shared checkpoint", cap);
        st.run_prompt(600, 650);
        CHECK(st.restorable(600) == (cap == 1 ? 300 : 600),
              "cap=%d: a completed read keeps the turn boundary if space allows", cap);
    }

    // Only the automatic prompt-start save skips eviction when all slots are shared.
    const std::vector<MarkUse> shared_only = {{300, true, 2}, {400, true, 1}};
    CHECK(mark_victim(shared_only, /*preserve_shared=*/true) == -1, "shared-only cache has no automatic victim");
    CHECK(mark_victim(shared_only) == 1, "default policy can evict the least recently used shared point");

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ds4_marks_test CHECKS PASSED!\n");
    return 0;
}
