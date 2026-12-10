// q4_reuse_reason_test: the phrase a stateless-start log gives for a discarded resident conversation
// (src/q4lite/q4_reuse_reason.hpp), and the check that each cause is reachable and distinct.  No GPU.
#include "q4_reuse_reason.hpp"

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

    if (g_bad) { std::printf("%d check(s) failed\n", g_bad); return 1; }
    std::printf("q4_reuse_reason_test: ok\n");
    return 0;
}