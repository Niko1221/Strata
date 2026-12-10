// idle_drain (include/strata/program/idle_drain.hpp, STRATA_IDLE_ADAPT_DRAIN): the switch parse and the rule for when the serve loop drains before it
// waits for a line.  No GPU.
#include <cstdio>

#include "strata/program/idle_drain.hpp"

using namespace strata::program;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!idle_drain_parse(nullptr) && !idle_drain_parse("") && !idle_drain_parse("0") && !idle_drain_parse("11") && idle_drain_parse("1"));
    CHECK(idle_drain_now(true, true, false, false, false));     // idle, a job, a plain serve loop: drain
    CHECK(!idle_drain_now(false, true, false, false, false));   // off: never (the default path is untouched)
    CHECK(!idle_drain_now(true, false, false, false, false));   // no adaptive job: nothing to drain
    CHECK(!idle_drain_now(true, true, true, false, false));     // batch / pipelined loop: its windows own the tier
    CHECK(!idle_drain_now(true, true, false, true, false));     // a request is in flight
    CHECK(!idle_drain_now(true, true, false, false, true));     // a line is already waiting: the request's own drain is as early
    if (failed) { std::fprintf(stderr, "idle_drain_test: %d failure(s)\n", failed); return 1; }
    std::printf("idle_drain_test: ok\n");
    return 0;
}
