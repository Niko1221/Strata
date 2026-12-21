#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - the wire format of the GEN-path DONE line, shared by
// every GlimmerEngine backend.  CTest (glimmer_protocol) pins the exact bytes consumed by
// terminal/serve's StrataEngine._parse_done.  Ported from cobra91/Strata-DualGPU PR #60
// (@aiordanescu), adapted to this tree's RunStats names (drafts_accepted / drafts_offered).

#include "glimmer_engine.hpp"
#include <cstdio>

namespace strata::glimmer {

// DONE ends with accepted drafts, offered drafts and reused tokens.
inline void print_done(long long produced, int prompt_tokens, const char* finish, const RunStats& stats) {
    std::printf("DONE %lld %d %.1f %.1f %s %d %d %d\n",
                produced, prompt_tokens, stats.pp_s * 1000.0, stats.decode_s * 1000.0,
                finish, stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens);
}

} // namespace strata::glimmer
