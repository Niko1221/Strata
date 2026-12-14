#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

/// Where a prompt read from token 0 is checkpointed for the next new chat of the same client (the chain's root, PR #65).
/// `first`: the first turn boundary (the end of the first turn), as before.  `system_end`: the end of the run of
/// leading turns that open with the first turn's role, when that run is longer than one turn.  A template that writes
/// its own header as the first system turn (Qwen4: `<|im_start|>system` + "Reasoning effort is set to low." + tools)
/// renders the client's system prompt as the next system turn, so `first` ends a few tokens in (or after the tools)
/// and only `system_end` is the end of the system prompt.  Each is -1 below `min_prefix` tokens; boundaries are
/// looked for before `last_turn` (the last turn opening, the new turn's header).
struct RootBoundaries {
    int64_t first = -1;
    int64_t system_end = -1;
};

inline RootBoundaries root_checkpoint_boundaries(const std::vector<int64_t>& ids, int64_t last_turn,
                                                 int64_t turn_token, int64_t min_prefix) {
    RootBoundaries r;
    const int64_t n = int64_t(ids.size());
    if (turn_token < 0 || min_prefix <= 0 || n < 2) return r;
    if (last_turn > n) last_turn = n;
    auto next_turn = [&](int64_t from) {
        for (int64_t i = from; i < last_turn; ++i)
            if (ids[std::size_t(i)] == turn_token) return i;
        return int64_t(-1);
    };
    const int64_t first = next_turn(1);
    if (first < 0) return r;
    if (first >= min_prefix) r.first = first;
    if (ids[0] != turn_token) return r;   // no turn opens the prompt: no role to follow
    const int64_t role0 = ids[1];
    int64_t end = first;
    while (end + 1 < n && ids[std::size_t(end + 1)] == role0) {
        const int64_t next = next_turn(end + 1);
        if (next < 0) return r;           // the run reaches the new turn's header: nothing after it to share
        end = next;
    }
    if (end > first && end >= min_prefix) r.system_end = end;
    return r;
}

} // namespace strata::program
