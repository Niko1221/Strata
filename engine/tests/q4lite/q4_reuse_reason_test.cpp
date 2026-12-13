// q4_reuse_reason_test: the phrase a stateless-start log gives for a discarded resident conversation
// (src/q4lite/q4_reuse_reason.hpp), the check that each cause is reachable and distinct, and the two speculative
// guards that keep a finished request's resident state reusable at all (src/q4lite/q4_spec_guard.hpp).  No GPU.
#include "q4_reuse_reason.hpp"
#include "q4_spec_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    // #9193's case: the client's re-sent history re-tokenises to other ids.  common < fed, the prompt is longer than the resident
    // text, the positions did not move: the ids-differ phrase, and it must SAY that the prompt is re-read rather than look like a
    // normal start.
    const char* why = q4_reuse_reset_why(false, false, /*common*/ 17, /*fed*/ 40, /*T0*/ 52);
    CHECK(std::strcmp(why, q4_reuse_ids_differ_why()) == 0);
    CHECK(std::strstr(why, "re-tokenises") != nullptr);

    // the whole resident prefix is there and the prompt still does not extend it: not an id problem, say so.
    CHECK(std::strcmp(q4_reuse_reset_why(false, false, 40, 40, 52), q4_reuse_not_extension_why()) == 0);

    // a prompt no longer than the resident text: nothing to continue into.
    CHECK(std::strcmp(q4_reuse_reset_why(false, false, 52, 52, 52), q4_reuse_not_longer_why()) == 0);
    CHECK(std::strcmp(q4_reuse_reset_why(false, false, 52, 52, 30), q4_reuse_not_longer_why()) == 0);

    // a speculator that committed a window the caller did not keep wins over everything else: the prompt's ids alone would not
    // explain the reset, and reading the prompt again is unavoidable.
    CHECK(std::strcmp(q4_reuse_reset_why(true, false, 0, 40, 52), q4_reuse_pos_moved_why()) == 0);
    CHECK(std::strcmp(q4_reuse_reset_why(true, true, 0, 52, 30), q4_reuse_pos_moved_why()) == 0);

    // the Loop mode is the single-request path's own cause (the batched path passes false and can never report it).
    CHECK(std::strcmp(q4_reuse_reset_why(false, true, 40, 40, 52), q4_reuse_loop_changed_why()) == 0);

    // every cause is a non-empty phrase, and the five are distinct (a log line is a diagnosis, not a shrug).
    const char* all[] = {q4_reuse_pos_moved_why(), q4_reuse_loop_changed_why(), q4_reuse_not_longer_why(),
                         q4_reuse_ids_differ_why(), q4_reuse_not_extension_why()};
    for (int i = 0; i < 5; ++i) {
        CHECK(all[i] && all[i][0]);
        for (int j = i + 1; j < 5; ++j) CHECK(std::strcmp(all[i], all[j]) != 0);
    }

    // #9193's other half -- the speculative guards.  A window commits its pending anchor plus up to n - 1 new
    // tokens, so it can push the state past the reply's tokens exactly when n > rem + 1; the DFlash2 paths refuse
    // such a window (the MTP path always did).
    CHECK(!q4_spec_window_overruns(5, 4));        // a 5-row window with 4 tokens left: commits at most 4 new -- exact fit
    CHECK(q4_spec_window_overruns(5, 3));         // a 5-row window with 3 tokens left: could commit 4 new -- overruns
    CHECK(!q4_spec_window_overruns(2, 1));        // the smallest window always fits the smallest budget
    CHECK(!q4_spec_window_overruns(32, 31));      // the wide 32 with 31 tokens left: exact fit
    CHECK(q4_spec_window_overruns(32, 30));       // the wide 32 with 30 tokens left: overruns (the wide path's cap)
    CHECK(q4_spec_window_overruns(64, 62));       // the wide 64 needs 63 tokens left
    CHECK(!q4_spec_window_overruns(64, 63));

    // #9193 stop fence: a reply-ending token must be the LAST emitted token of its round and is never fed.  The
    // accepted tokens are in order; the cut is the position just past the first stop id, and n when there is none.
    const int32_t stops2[] = {248044, 248046};
    const int32_t plain[]  = {900, 901, 902};
    CHECK(q4_spec_stop_cut(plain, 3, stops2, 2) == 3);            // no stop id: the whole round is emitted
    const int32_t end2[]   = {900, 248046};
    CHECK(q4_spec_stop_cut(end2, 2, stops2, 2) == 2);             // stop at the last position: unchanged
    const int32_t end1[]   = {900, 248044, 901};
    CHECK(q4_spec_stop_cut(end1, 3, stops2, 2) == 2);             // stop in the middle: cut just past it
    const int32_t end0[]   = {248046, 900, 901};
    CHECK(q4_spec_stop_cut(end0, 3, stops2, 2) == 1);             // stop first: only it is emitted (never fed)
    CHECK(q4_spec_stop_cut(plain, 3, nullptr, 0) == 3);           // no stop set at all: unchanged
    CHECK(q4_spec_stop_cut(plain, 0, stops2, 2) == 0);            // an empty round stays empty

    // and a finished request whose state holds more positions than its tokens can never be reused: it is dropped.
    // 440 of 438 is the signature the reuse probe logged on 2026-12-12 (a length-ending request whose last window
    // committed two positions past max_new); 437 of 438 is the design's normal case (the trailing token was never
    // fed) and 438 of 438 is "everything committed is reported" -- neither is dropped.
    CHECK(q4_resident_run_ahead(440, 438));
    CHECK(q4_resident_run_ahead(441, 438));
    CHECK(!q4_resident_run_ahead(438, 438));
    CHECK(!q4_resident_run_ahead(437, 438));
    CHECK(!q4_resident_run_ahead(0, 0));          // no resident: nothing to drop

    if (g_bad) { std::printf("%d check(s) failed\n", g_bad); return 1; }
    std::printf("q4_reuse_reason_test: ok\n");
    return 0;
}