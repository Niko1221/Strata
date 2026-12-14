// STRATA_IDLE_ADAPT_DRAIN=1 (default off): the adaptive tier's round that the last decode window left in flight is finished while the engine is idle,
// right after DONE, instead of at the start of the next request (where the request's prompt time pays for it: "the request first waited N ms for
// the adaptive tier's round in flight").  A pure reorder: the drain is the same adapt_tick(true) call the next request makes first (it finishes
// the round and starts none, no window is counted), run earlier on an engine that has nothing else to do, so the tier's tables, the swaps and the
// tokens are the same.  Header-only, no GPU: tests/program/idle_drain_test.cpp.
#pragma once

#include <cstdlib>

namespace strata::program {

/// "1" = on; unset, empty or anything else = off.
inline bool idle_drain_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline bool idle_drain_env() {
    static const bool on = idle_drain_parse(std::getenv("STRATA_IDLE_ADAPT_DRAIN"));
    return on;
}

/// Whether the serve loop drains at the top of an iteration, before it waits for the next line: the switch is on, an adaptive job exists, the loop is
/// not a batch or pipelined loop (their windows drive the tier themselves), no request is in flight (`busy`) and a request line is not already waiting
/// (then the request's own drain, a moment later, is as early).
inline bool idle_drain_now(bool env_on, bool has_job, bool batch_or_piped, bool busy, bool line_waiting) {
    return env_on && has_job && !batch_or_piped && !busy && !line_waiting;
}

}  // namespace strata::program
