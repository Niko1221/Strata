#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

/// Where a prompt read is checkpointed for the next new chat of the same client (the chain's root, PR #65).
/// `first`: the first turn boundary (the end of the first turn), as before: only in a read from token 0 and
/// only at `min_prefix` tokens or more.  `system_end`: the end of the run of leading turns that open with the first
/// turn's role, when that run is longer than one turn.  A template that writes its own header as the first system turn
/// (Qwen4: `<|im_start|>system` + "Reasoning effort is set to low." + tools) renders the client's system prompt as the
/// next system turn, so `first` ends a few tokens in (or after the tools) and only `system_end` is the end of the
/// system prompt.  `system_end` is taken only when it is `min_prefix` tokens or more past the last point the read
/// already has a checkpoint at (`read_start`, or `first` when it is taken), so a short system prompt after a long tools
/// header adds no checkpoint that would save only a few tokens.  Boundaries are looked for before `last_turn` (the
/// last turn opening, the new turn's header); -1 where none qualifies.  `read_start` is where the request's read began: for
/// one that gave way and goes on, where it began before that (no checkpoint is made where it stopped).  `system_run` is
/// the end of that run whatever its length: a checkpoint there is the system prompt's.
struct RootBoundaries {
    int64_t first = -1;
    int64_t system_end = -1;
    int64_t system_run = -1;
};

inline RootBoundaries root_checkpoint_boundaries(const std::vector<int64_t>& ids, int64_t last_turn,
                                                 int64_t turn_token, int64_t min_prefix, int64_t read_start) {
    RootBoundaries r;
    const int64_t n = int64_t(ids.size());
    if (turn_token < 0 || min_prefix <= 0 || n < 2 || read_start < 0) return r;
    if (last_turn > n) last_turn = n;
    auto next_turn = [&](int64_t from) {
        for (int64_t i = from; i < last_turn; ++i)
            if (ids[std::size_t(i)] == turn_token) return i;
        return int64_t(-1);
    };
    const int64_t first = next_turn(1);
    if (first < 0) return r;
    if (read_start == 0 && first >= min_prefix) r.first = first;
    if (ids[0] != turn_token) return r;   // no turn opens the prompt: no role to follow
    const int64_t role0 = ids[1];
    int64_t end = first;
    while (end + 1 < n && ids[std::size_t(end + 1)] == role0) {
        const int64_t next = next_turn(end + 1);
        if (next < 0) return r;           // the run reaches the new turn's header: nothing after it to share
        end = next;
    }
    if (end > first) r.system_run = end;
    const int64_t base = r.first > read_start ? r.first : read_start;   // the read's last checkpoint before `end`
    if (end > first && end - base >= min_prefix) r.system_end = end;
    return r;
}

/// Which system prompts earlier requests read, so that only one that comes again pays for its checkpoint: the extra read
/// part slows the prompt on a card that streams experts, and a system prompt read only once never gets that back.  The
/// first request with a prefix only leaves its hash here, the second one takes the checkpoint, the ones after it start
/// from there.  A checkpoint that was lost before any request started from it (clients that take turns on one chain) did
/// not pay either: the prefix then waits for twice as many requests as the last time, up to `kMaxWait`, until one is
/// used.  The newest `kKeep` prefixes are remembered.  A hash collision costs one early checkpoint, never a wrong reuse
/// (checkpoints are matched by their tokens).
class SeenPrefixes {
public:
    static constexpr std::size_t kKeep = 64;
    static constexpr int kMaxWait = 16;

    /// Whether the request that has to read the prefix ids[0, len) stops at its end for a checkpoint.  `resumed`: its
    /// interrupted read goes on: it is not counted again, and what was decided for the prefix last still holds.
    bool split(const std::vector<int64_t>& ids, int64_t len, bool resumed) {
        if (len <= 0 || std::size_t(len) > ids.size()) return false;
        Entry e{hash(ids, len), len};
        const std::size_t i = find(e);
        if (i < seen_.size()) {
            e = seen_[i];
            seen_.erase(seen_.begin() + std::ptrdiff_t(i));
        } else if (seen_.size() >= kKeep) {
            seen_.erase(seen_.begin());
        }
        if (!resumed || e.reads == 0) {
            if (e.unused) {                    // the last checkpoint is gone, and nothing started from it
                e.wait = e.wait * 2 < kMaxWait ? e.wait * 2 : kMaxWait;
                e.reads = 0;
            }
            ++e.reads;
            e.unused = e.reads >= e.wait;
        }
        seen_.push_back(e);                    // the newest last
        return e.unused;
    }

    /// A request started from the checkpoint at the end of ids[0, len): it paid, the next lost one is taken again at once.
    void used(const std::vector<int64_t>& ids, int64_t len) {
        if (len <= 0 || std::size_t(len) > ids.size()) return;
        const std::size_t i = find({hash(ids, len), len});
        if (i < seen_.size()) seen_[i].wait = 2, seen_[i].reads = 2, seen_[i].unused = false;
    }

private:
    struct Entry { uint64_t hash; int64_t len; int reads = 0; int wait = 2; bool unused = false; };

    static uint64_t hash(const std::vector<int64_t>& ids, int64_t len) {
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the token ids
        for (int64_t i = 0; i < len; ++i) h = (h ^ uint64_t(ids[std::size_t(i)])) * 1099511628211ull;
        return h;
    }
    std::size_t find(const Entry& e) const {
        std::size_t i = 0;
        while (i < seen_.size() && (seen_[i].hash != e.hash || seen_[i].len != e.len)) ++i;
        return i;
    }
    std::vector<Entry> seen_;
};

/// A streamed Flash-Next prompt shorter than a chunk has no aligned root. Avoid
/// splitting a one-off read, then take an exact checkpoint when the prefix recurs.
inline int64_t short_streamed_root(SeenPrefixes& seen, const std::vector<int64_t>& ids,
                                   int64_t end, int64_t read_from, bool resumed) {
    if (read_from == end) seen.used(ids, end);
    if (read_from >= end || (read_from > 0 && !resumed)) return -1;
    return seen.split(ids, end, resumed) ? end : -1;
}

} // namespace strata::program
