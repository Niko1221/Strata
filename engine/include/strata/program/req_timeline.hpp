// STRATA_REQ_TIMELINE=1 (default off; log only): one stderr line per request with the engine's own stage boundaries, so the path from "the
// request line is in hand" to "DONE is written" can be read as a timeline (MOD_PLAN.md request-path timeline, TEST_LEDGER.md; the Python server's
// own STRATA_REQ_TIMELINE line is tools/pancake/req_timeline.py's other half).  Nothing is computed or reordered: a stamp is one clock read at a
// boundary that already exists.  Header-only, no GPU: tests/program/req_timeline_test.cpp.
//
// The stages, in the order a reusing request passes them (all milliseconds on one monotonic clock, -1 = the stage did not happen):
//   idle0      the serve loop went back to waiting for a line (end of the previous request: after its DONE and bookkeeping)
//   arrive     the stdin thread finished reading this request's line (the server's write is done)
//   line       the serve loop took the line (arrive..line is the loop being busy elsewhere: pool upkeep, a drain)
//   r0         the request line is parsed and validated (line..r0 = the id parse and the checks)
//   adapt      the wait for the adaptive tier's round in flight (duration), park (sum of parks, duration), restore (duration)
//   resume     the park, the restore and the set-up are over, RESUME is about to be written (r0..resume; df2 = the DFlash2 ring rebuild inside it)
//   prompt0    the prompt pass is about to start (resume..prompt0 = the adaptive drain and the sampler / layout set-up)
//   pp1        the first prompt chunk is reported (its PP line)
//   ptail      the STRATA_PROMPT_TAIL blocking round (duration)
//   pdone      the prompt pass is over (REUSED written)
//   win0       the first decode window is about to start (pdone..win0 = the drafter hand-off after the prompt; win0..first_t = the window)
//   first_t    the first token is written and flushed
//   dec_end    the decode loop ended
//   done       DONE is written and flushed
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::program::req_timeline {

/// "1" = on; unset, empty or anything else = off.
inline bool parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline bool on() {
    static const bool v = parse(std::getenv("STRATA_REQ_TIMELINE"));
    return v;
}

/// Milliseconds on the process's monotonic clock, from the first call.
inline double mono_ms() {
    static const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// Wall-clock milliseconds since the epoch of a monotonic stamp (for joining with the server's log; a stamp < 0 gives -1).
inline double wall_of(double mono) {
    static const double offset = [] {
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
        return wall - mono_ms();
    }();
    return mono < 0.0 ? -1.0 : offset + mono;
}

struct Req {
    double idle0 = -1, arrive = -1, line = -1, r0 = -1, resume = -1, win0 = -1, df2_ms = -1, prompt0 = -1, pp1 = -1, pdone = -1, first_t = -1, dec_end = -1, done = -1;
    double adapt_ms = -1, park_ms = -1, restore_ms = -1, ptail_ms = -1;
    int parks = 0;
    long long floor = -1, short_read = -1;   // the streamed-walk floor (Prefill::stream_all_min_tokens) and --short-read in force for this request
    bool swapped = false;
};

/// The previous request's DONE time (it survives the reset) and this request's marks.
struct State {
    Req q;
    double prev_done = -1;
    long long seq = 0;
    std::atomic<double> arrive{-1};   // the stdin thread's stamp of the last request line it finished
};

inline State& state() {
    static State s;
    return s;
}

/// Which walk reads the main piece of `read` fresh tokens, by the rules (the first piece of a request that has a turn boundary, a header after it is always
/// read through the windows): at most `short_read` tokens go through the verify windows, fewer than `floor` take the staged walk (only the routed experts are
/// copied), the rest the streamed walk (every non-resident expert is copied).  -1 inputs: "unknown".
inline const char* walk_of(long long read, long long floor, long long short_read) {
    if (floor < 0 || short_read < 0) return "unknown";
    if (read <= 0) return "none";
    if (read <= short_read) return "windows";
    return read < floor ? "staged" : "streamed";
}

/// The first PP line of the request (the first prompt chunk is reported).
inline void mark_pp1() {
    if (!on()) return;
    Req& q = state().q;
    if (q.pp1 < 0.0) q.pp1 = mono_ms();
}

inline double gap(double a, double b) { return a >= 0.0 && b >= 0.0 && b >= a ? b - a : -1.0; }

/// The one line.  Intervals are -1.0 when a boundary is missing.  `n` the prompt's tokens, `resume` the reused ones, `produced` the tokens made.
inline std::string format(const Req& q, double prev_done, long long seq, long long n, long long resume, long long produced) {
    char buf[1900];
    std::snprintf(
        buf, sizeof buf,
        "strata timeline: engine req=%lld prompt=%lld reused=%lld read=%lld generated=%lld"
        " | prev_done_to_idle=%.1f idle_wait=%.1f arrive_to_line=%.1f line_to_r0=%.1f"
        " | r0_to_prompt0=%.1f (adapt_drain=%.1f park=%.1f x%d%s restore=%.1f) r0_to_resume=%.1f (df2_rebuild=%.1f) resume_to_prompt0=%.1f"
        " | prompt0_to_pp1=%.1f prompt0_to_pdone=%.1f (prompt_tail=%.1f) | pdone_to_first_t=%.1f (pdone_to_win0=%.1f win0_to_first_t=%.1f)"
        " first_t_to_dec_end=%.1f dec_end_to_done=%.1f"
        " | r0_to_first_t=%.1f line_to_done=%.1f | floor=%lld short_read=%lld walk=%s | wall_ms arrive=%.0f first_t=%.0f done=%.0f",
        seq, n, resume, n - resume, produced,
        gap(prev_done, q.idle0), gap(q.idle0, q.line), gap(q.arrive, q.line), gap(q.line, q.r0),
        gap(q.r0, q.prompt0), q.adapt_ms, q.park_ms, q.parks, q.swapped ? " swap" : "", q.restore_ms,
        gap(q.r0, q.resume), q.df2_ms, gap(q.resume, q.prompt0),
        gap(q.prompt0, q.pp1), gap(q.prompt0, q.pdone), q.ptail_ms,
        gap(q.pdone, q.first_t), gap(q.pdone, q.win0), gap(q.win0, q.first_t), gap(q.first_t, q.dec_end), gap(q.dec_end, q.done),
        gap(q.r0, q.first_t), gap(q.line, q.done), q.floor, q.short_read, walk_of(n - resume, q.floor, q.short_read), wall_of(q.arrive), wall_of(q.first_t), wall_of(q.done));
    return buf;
}

}  // namespace strata::program::req_timeline
