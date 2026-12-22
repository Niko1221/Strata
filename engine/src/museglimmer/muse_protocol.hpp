#pragma once
#include <cstddef>
#include <cstdio>

namespace strata::museglimmer {

inline void emit_done(std::FILE* out, long long made, int prompt, double prompt_ms, double decode_ms,
                      const char* finish, int accepted, int offered, std::size_t reused) {
    // Preserve the original Muse layout. The cache reuse field is independent of DFlash counters.
    std::fprintf(out, "DONE %lld %d %.1f %.1f %s %d %d %zu\n", made, prompt, prompt_ms,
                 decode_ms, finish, accepted, offered, reused);
}

}  // namespace strata::museglimmer
