#pragma once

#include "glimmer_engine.hpp"
#include <cstdio>

namespace strata::glimmer {

// The serve protocol ends DONE with accepted drafts, offered drafts and reused tokens.
inline void print_done(long long produced, int prompt_tokens, const char* finish, const RunStats& stats, double prompt_ms) {
    std::printf("DONE %lld %d %.1f %.1f %s %d %d %d\n",
                produced, prompt_tokens, prompt_ms, stats.decode_s * 1000.0,
                finish, stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens);
}

} // namespace strata::glimmer
