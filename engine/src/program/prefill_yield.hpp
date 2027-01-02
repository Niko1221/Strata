// src/program/prefill_yield.hpp - STRATA_PREFILL_YIELD_TOKENS (--prefill-yield-tokens N): a prompt read beside decoding
// writer slots goes in sub-pieces of N tokens, and between two sub-pieces every writer runs exactly ONE decode step
// (token-budgeted, not timed).  Header-only: the rules are arithmetic, the engine wiring is in generate.cpp (the serve
// batch read) and q4lite/q4_serve_batch.hpp.
//
// Off (unset / 0): nothing here is asked and the read runs as before.  With no writer decoding beside the read, the
// read runs as before too (no extra pieces, no extra drains).
//
// The grid.  A read runs in chunks: the prefill plan's chunk (--prefill-pipe on a layer split) or the buffers' chunk
// (--prefill), counted from the segment's start.  A sub-piece of a whole number of grid chunks reads exactly the chunks
// one run would, so the reader's bytes do not change.  N below one grid chunk:
//   - STRATA_PREFILL_YIELD_TOKENS_EXACT=1: the sub-piece is one grid chunk (the reader reads the same chunks as off;
//     the writers' rows never depend on the read, so greedy output is identical for both);
//   - otherwise (the fast form): the largest divisor of the grid chunk that is <= N, so every grid boundary is still a
//     sub-piece boundary (a BYIELD give-way and a resume land on the grid), but the reader reads smaller runs than off
//     (its rounding can differ; the writers' cannot).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program::prefill_yield {

/// The effective N: `--prefill-yield-tokens` when given (cli >= 0), else STRATA_PREFILL_YIELD_TOKENS when set, else 512
/// when STRATA_Q4_ARCH=1 (arch_env non-zero) or `default_on` is true (E7 q4_lite default), else 0 (off).
/// Anything below 0 (or not a number) is 0.
inline int64_t tokens_setting(int64_t cli, const char* env, const char* arch_env = nullptr, bool default_on = false) {
    if (cli >= 0) return cli;
    if (env != nullptr && env[0] != '\0') {
        const long long v = std::atoll(env);
        return v > 0 ? (int64_t) v : 0;
    }
    if (arch_env != nullptr && arch_env[0] != '\0' && std::atoi(arch_env) != 0) return 512;
    if (default_on) return 512;
    return 0;
}

#ifdef STRATA_Q4_LITE
/// #12598: E7 automatic 512-token prefill yield is only safe when 100% of experts fit in GPU VRAM and the prompt path
/// does not lend expert-cache slots; otherwise slicing a multi-K prompt into 512-token sub-pieces multiplies PCIe
/// expert streaming (~20x) and forces intervening decode rounds onto CPU workers. Explicit CLI/env overrides still win.
inline constexpr bool default_on_for(bool all_experts_resident, bool lends_experts) noexcept {
    return all_experts_resident && !lends_experts;
}
#endif

/// STRATA_PREFILL_YIELD_TOKENS_EXACT=1 (any non-zero number): the exact form.
inline bool exact_setting(const char* env) { return env != nullptr && std::atoi(env) != 0; }

/// The largest divisor of `grid` that is at most `n` (at least 1).
inline int64_t grid_divisor_at_most(int64_t grid, int64_t n) {
    grid = std::max<int64_t>(grid, 1);
    n = std::max<int64_t>(n, 1);
    if (n >= grid) return grid;
    for (int64_t d = n; d > 1; --d)
        if (grid % d == 0) return d;
    return 1;
}

/// What the read looks like when it starts (or after a sub-piece).
struct ReadState {
    int64_t tokens = 0;             ///< N (tokens_setting); <= 0: off
    bool exact = false;             ///< STRATA_PREFILL_YIELD_TOKENS_EXACT
    bool writers = false;           ///< at least one slot is decoding beside this read
    bool text_only = true;          ///< no picture in the request (pictures are read the usual way)
    bool other_concurrent = false;  ///< a concurrent-read mode runs this read instead (STRATA_BATCH_CONCURRENT_READ)
    bool lends_experts = false;     ///< the read borrows expert cache slots (no --no-prefill-borrow): the windows
                                    ///< between sub-pieces compute those experts on the CPU
    int64_t grid = 1;               ///< the read's chunk: the plan's chunk, else the buffers' chunk
};

/// Tokens of each sub-piece, or 0 for "not this read: the usual path".
/// The exact form also stays off where the writers' windows would see lent experts (computed on the CPU instead).
inline int64_t sub_piece(const ReadState& s) {
    if (s.tokens <= 0 || !s.writers || !s.text_only || s.other_concurrent) return 0;
    if (s.exact && s.lends_experts) return 0;
    const int64_t g = std::max<int64_t>(s.grid, 1);
    if (s.tokens >= g) return s.tokens / g * g;   // whole grid chunks (rounded down)
    return s.exact ? g : grid_divisor_at_most(g, s.tokens);
}

/// Whether `q` (a sub-piece end) is on the grid of a segment that starts at `a0` (a BYIELD is looked at only there).
inline bool on_grid(int64_t a0, int64_t q, int64_t grid) {
    grid = std::max<int64_t>(grid, 1);
    return q >= a0 && (q - a0) % grid == 0;
}

/// The end of the next sub-piece of [q, b0) (piece > 0).
inline int64_t piece_end(int64_t q, int64_t b0, int64_t piece) { return std::min(b0, q + std::max<int64_t>(piece, 1)); }

/// One decode round on the pipelined slot groups: every group active at the start owes one window; the round is over
/// when each of them was seen in flight (started) or went idle.  The caller pumps (may start) until done(), then
/// drains the pipeline.  A guard ends a round that cannot finish (nothing in flight for kIdleLimit pumps in a row: no
/// owing group can start), so the read never waits forever.
struct PipedRound {
    static constexpr int kIdleLimit = 64;
    std::vector<char> owe;
    int idle = 0;
    bool stuck = false;

    explicit PipedRound(size_t groups) : owe(groups, 0) {}

    /// Mark the groups that owe a window (active: group_active(gi)).
    template <class Active>
    void start(Active active) {
        for (size_t g = 0; g < owe.size(); ++g) owe[g] = active((int) g) ? 1 : 0;
    }

    /// After one pump: settle what it started.  Returns true when the round is over.
    template <class Inflight, class Active>
    bool after_pump(Inflight inflight, Active active, bool any_inflight) {
        bool left = false;
        for (size_t g = 0; g < owe.size(); ++g) {
            if (!owe[g]) continue;
            if (inflight((int) g) || !active((int) g)) owe[g] = 0;
            else left = true;
        }
        if (!left) return true;
        idle = any_inflight ? 0 : idle + 1;
        if (idle >= kIdleLimit) {
            stuck = true;
            return true;
        }
        return false;
    }

    bool owes_any() const {
        for (char c : owe)
            if (c) return true;
        return false;
    }
};

/// strata-q4-lite: the tokens of one prompt pass (its buffers hold cfg.chunk rows) - `chunk` when the switch is off,
/// no slot decodes, or N is not below the chunk; else the sub-piece (the exact form keeps the chunk).
inline int q4_pass_tokens(int chunk, int64_t tokens, bool exact, bool writers) {
    chunk = std::max(chunk, 1);
    ReadState s;
    s.tokens = tokens;
    s.exact = exact;
    s.writers = writers;
    s.grid = chunk;
    const int64_t p = sub_piece(s);
    return p > 0 && p < chunk ? (int) p : chunk;
}

}  // namespace strata::program::prefill_yield
