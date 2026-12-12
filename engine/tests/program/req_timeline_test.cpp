// req_timeline (include/strata/program/req_timeline.hpp, STRATA_REQ_TIMELINE): the switch parse, the interval arithmetic and the line's shape.  No GPU.
#include <cstdio>
#include <string>

#include "strata/program/req_timeline.hpp"

using namespace strata::program::req_timeline;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

int main() {
    CHECK(!parse(nullptr) && !parse("") && !parse("0") && !parse("11") && parse("1"));
    CHECK(gap(1.0, 3.5) == 2.5 && gap(-1.0, 3.0) == -1.0 && gap(1.0, -1.0) == -1.0 && gap(5.0, 4.0) == -1.0);
    CHECK(wall_of(-1.0) == -1.0 && wall_of(0.0) > 1.0e12);   // an epoch in milliseconds
    CHECK(mono_ms() >= 0.0);

    CHECK(std::string(walk_of(16, 1024, 64)) == "windows" && std::string(walk_of(65, 1024, 64)) == "staged" && std::string(walk_of(1023, 1024, 64)) == "staged");
    CHECK(std::string(walk_of(1024, 1024, 64)) == "streamed" && std::string(walk_of(0, 1024, 64)) == "none" && std::string(walk_of(100, -1, 64)) == "unknown");
    Req q;
    q.idle0 = 100; q.arrive = 400; q.line = 402; q.r0 = 405; q.prompt0 = 480; q.pp1 = 900; q.pdone = 2000; q.first_t = 2030; q.dec_end = 2400; q.done = 2410;
    q.resume = 450; q.win0 = 2005; q.df2_ms = 20.0; q.floor = 1024; q.short_read = 64; q.adapt_ms = 12.5; q.park_ms = 42.0; q.parks = 1; q.restore_ms = 36.0; q.ptail_ms = 80.0;
    const std::string line = format(q, 90.0, 7, 10345, 8820, 32);
    CHECK(has(line, "strata timeline: engine req=7 prompt=10345 reused=8820 read=1525 generated=32"));
    CHECK(has(line, "prev_done_to_idle=10.0 idle_wait=302.0 arrive_to_line=2.0 line_to_r0=3.0"));
    CHECK(has(line, "r0_to_prompt0=75.0 (adapt_drain=12.5 park=42.0 x1 restore=36.0)"));
    CHECK(has(line, "prompt0_to_pp1=420.0 prompt0_to_pdone=1520.0 (prompt_tail=80.0)"));
    CHECK(has(line, "r0_to_resume=45.0 (df2_rebuild=20.0) resume_to_prompt0=30.0"));
    CHECK(has(line, "pdone_to_first_t=30.0 (pdone_to_win0=5.0 win0_to_first_t=25.0) first_t_to_dec_end=370.0 dec_end_to_done=10.0"));
    CHECK(has(line, "r0_to_first_t=1625.0 line_to_done=2008.0 | floor=1024 short_read=64 walk=streamed"));

    Req cold;   // a request where nothing but the line and r0 happened (an error path): every other interval is -1.0
    cold.line = 5; cold.r0 = 6;
    const std::string c = format(cold, -1.0, 1, 100, 0, 0);
    CHECK(has(c, "line_to_r0=1.0") && has(c, "prompt0_to_pp1=-1.0") && has(c, "r0_to_first_t=-1.0") && has(c, "wall_ms arrive=-1 first_t=-1 done=-1"));
    CHECK(has(format(q, 90.0, 8, 10, 0, 1), "x1") && !has(line, " swap"));
    q.swapped = true;
    CHECK(has(format(q, 90.0, 9, 10, 0, 1), "x1 swap"));
    if (failed) { std::fprintf(stderr, "req_timeline_test: %d failure(s)\n", failed); return 1; }
    std::printf("req_timeline_test: ok\n");
    return 0;
}
