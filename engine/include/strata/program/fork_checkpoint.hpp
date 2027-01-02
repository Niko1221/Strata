#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program {

/// STRATA_FORK_CKPT: where to stop and save a checkpoint when a prompt of `n` tokens, read from `read_from`, shares its first
/// `fork` tokens with a kept conversation that has no checkpoint near there; -1: nowhere.  `cuts`: the places the read stops at
/// already (each one before `n - 1` leaves a checkpoint; -1 = unused).  At least `min_tokens` must lie between the previous stop
/// and the new one.  `chunk` > 0: the read goes in chunks of that many tokens and a shorter one costs a pass of its own, so the
/// stop moves down to the end of the last whole chunk; when not even one chunk fits it stays at the fork.
inline int64_t fork_checkpoint_boundary(const std::vector<int64_t>& cuts, int64_t read_from, int64_t fork, int64_t n,
                                        int64_t min_tokens, int64_t chunk) {
    fork = std::min(fork, n - 2);   // (the last prompt token is read by the first window)
    if (min_tokens <= 0 || read_from < 0 || fork <= read_from) return -1;
    int64_t base = read_from;
    for (const int64_t c : cuts) {
        if (c == fork) return -1;
        if (c < fork) base = std::max(base, c);
    }
    int64_t at = fork;
    if (chunk > 0 && fork - base >= chunk) at = base + (fork - base) / chunk * chunk;
    return at - base >= min_tokens ? at : -1;
}

} // namespace strata::program
