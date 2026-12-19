#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

/// Where a prompt read is checkpointed for the next new chat of the same client (the chain's root, PR #65).
/// `first`: the first turn boundary (the end of the first turn), as before: only in a read from token 0 (`from0`) and
/// only at `min_prefix` tokens or more.  `system_end`: the end of the run of leading turns that open with the first
/// turn's role, when that run is longer than one turn.  A template that writes its own header as the first system turn
/// (Qwen4: `<|im_start|>system` + "Reasoning effort is set to low." + tools) renders the client's system prompt as the
/// next system turn, so `first` ends a few tokens in (or after the tools) and only `system_end` is the end of the
/// system prompt.  `system_end` is taken only when it is `min_prefix` tokens or more past the last point the read
/// already has a checkpoint at (`read_from`, or `first` when it is taken), so a short system prompt after a long tools
/// header adds no checkpoint that would save only a few tokens.  Boundaries are looked for before `last_turn` (the
/// last turn opening, the new turn's header); -1 where none qualifies.
struct RootBoundaries {
    int64_t first = -1;
    int64_t system_end = -1;
};

inline RootBoundaries root_checkpoint_boundaries(const std::vector<int64_t>& ids, int64_t last_turn,
                                                 int64_t turn_token, int64_t min_prefix, int64_t read_from,
                                                 bool from0) {
    RootBoundaries r;
    const int64_t n = int64_t(ids.size());
    if (turn_token < 0 || min_prefix <= 0 || n < 2 || read_from < 0) return r;
    if (last_turn > n) last_turn = n;
    auto next_turn = [&](int64_t from) {
        for (int64_t i = from; i < last_turn; ++i)
            if (ids[std::size_t(i)] == turn_token) return i;
        return int64_t(-1);
    };
    const int64_t first = next_turn(1);
    if (first < 0) return r;
    if (from0 && first >= min_prefix) r.first = first;
    if (ids[0] != turn_token) return r;   // no turn opens the prompt: no role to follow
    const int64_t role0 = ids[1];
    int64_t end = first;
    while (end + 1 < n && ids[std::size_t(end + 1)] == role0) {
        const int64_t next = next_turn(end + 1);
        if (next < 0) return r;           // the run reaches the new turn's header: nothing after it to share
        end = next;
    }
    const int64_t base = r.first > read_from ? r.first : read_from;   // the read's last checkpoint before `end`
    if (end > first && end - base >= min_prefix) r.system_end = end;
    return r;
}

} // namespace strata::program
