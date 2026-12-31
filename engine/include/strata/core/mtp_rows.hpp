// include/strata/core/mtp_rows.hpp - the draft layer's prompt rows: which cells a prompt chunk computes (MtpDrafter::first_needed /
// first_needed_for) and which mid-prompt checkpoint generate.cpp's prompt loop names for them (set_next_checkpoint).  Plain
// arithmetic, no device: metal/tests/mtp_rows_test.cpp walks whole prompts through it.
//
// A cell's draft K/V is read by the draft attention of every later position up to `window` cells on.  A cell no later read can
// reach is not computed: before the prompt's last window (+ kMargin), unless a checkpoint the request saves on the way has it in
// its window - a conversation restored from that checkpoint reads it.  Skipped cells only cost draft quality where a read did
// reach them (drafts are verified: the output is the same either way), so every rule here keeps at least the cells read.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::mtp_rows {

constexpr int64_t kMargin = 64;   // cells kept in front of a window's start

// The Metal drafter's window (MtpDrafter::load): its attention reads the trailing attn_cells cells (mtp_attn_cells(), geo::BUD)
// whatever --mtp-window says (that is the CUDA drafter's attention window), so the cells kept are those; 0 (every cell
// computed) with STRATA_METAL_MTP_SKIP=0.
inline int64_t metal_window(bool skip_on, int64_t mtp_window, int64_t attn_cells) {
    (void) mtp_window;   // (a narrower --mtp-window would skip cells the Metal attention still reads)
    return skip_on ? attn_cells : 0;
}

// The first cell the draft layer can still read once the prompt (prompt_len cells) is read: the window's start, and never below
// the KVA floor.  window 0: every cell.
inline int64_t first_needed(int64_t window, int64_t prompt_len, int64_t floor) {
    const int64_t w = (window > 0 && prompt_len > 0) ? prompt_len - window - kMargin : 0;
    return std::max<int64_t>(w, floor);
}

// The same for the chunk [cell0, cell0 + n) of a prompt that may save a checkpoint at next_ckpt (0 = none) on the way: a
// conversation restored there reads the window in front of it too.
inline int64_t first_needed_for(int64_t window, int64_t prompt_len, int64_t floor, int64_t next_ckpt, int64_t cell0, int64_t n) {
    int64_t fn = first_needed(window, prompt_len, floor);
    if (window > 0 && next_ckpt > 0 && cell0 < next_ckpt) {
        const int64_t ck = std::max<int64_t>(floor, next_ckpt - window - kMargin);
        if (cell0 + n > ck) fn = std::min(fn, ck);
    }
    return fn;
}

// --prompt-cache-tail (generate.cpp): the tail checkpoint is saved at the end `done` of the first chunk (of T rows) that leaves
// more than max(1, --short-read) prompt tokens and no more than T.
inline bool tail_here(int64_t pp_total, int64_t done, int64_t T, int64_t short_read) {
    const int64_t left = pp_total - done;
    return left > std::max<int64_t>(1, short_read) && left <= T;
}

// What generate.cpp's prompt loop knows of the checkpoints still ahead of the chunk it reads.
struct Ahead {
    int64_t pp_total = 0;    // the prompt's tokens
    int64_t cut = 0;         // the checkpoint the current segment ends on (turn, root, message, pin), else 0
    int64_t periodic = 0;    // the next periodic boundary (saved at the first chunk end at or after it), else 0
    bool tail = false;       // a tail checkpoint is still to come (--prompt-cache-tail, not saved yet)
    int64_t max_chunk = 0;   // the most rows one chunk can have (the prompt path's chunk size); 0: unknown
};

// The checkpoint the draft layer keeps cells for while the chunk [p0, p0 + T) is read (0 = none): the nearest one ahead.  A
// nearer one keeps more cells, never fewer (first_needed_for's floor is lower), so it covers the others.  Periodic and cut
// checkpoints are named from the start; a periodic one is saved at a chunk end at or after its boundary, which the kept cells
// cover too.  The tail checkpoint's place is exact only in the chunk that saves it (tail_here); a chunk before that names its
// lower bound instead: the tail leaves at most one chunk's rows, so it is at or after pp_total - max_chunk.  Without that bound
// the chunk before the tail would skip up to window - T of the cells the tail checkpoint reads (1,026 with 1024-row chunks).
inline int64_t next_checkpoint(const Ahead& c, int64_t p0, int64_t T) {
    int64_t next = 0;
    auto take = [&](int64_t at) {
        if (at > p0 && (next == 0 || at < next)) next = at;
    };
    if (c.cut > 0) take(c.cut);
    if (c.periodic > 0 && c.periodic < c.pp_total) take(c.periodic);
    if (c.tail) {
        const int64_t done = p0 + T;
        if (c.pp_total - done <= T) take(done);   // (this chunk saves it, unless --short-read leaves no tail at all)
        else if (c.max_chunk > 0) take(std::max(done + 1, c.pp_total - c.max_chunk));
    }
    return next;
}

}  // namespace strata::core::mtp_rows
