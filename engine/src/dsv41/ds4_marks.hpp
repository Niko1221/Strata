// src/dsv41/ds4_marks.hpp - maya-ds4's restore points: which one a new prompt goes back to, which of the ones a request
// asks for its read keeps, and which one gives way to a new one.  A restore point is the state at a position (the
// window rings and the compressors' partial groups; the rest of the state is indexed by position).  Besides the three a
// conversation always has (the end of its last prompt, the position before it, the anchor), the server may ask for more
// on a GEN line (marks=<pos>,... and shared=<pos>): the start of the last user message, a point near the prompt's tail,
// the end of a start that other conversations share (a system prompt and its tools).  The read stops at each to keep
// it, so a prompt that differs from the conversation after one of them - its last message edited, a new question
// after the same document, a history rendered again - goes back there instead of further.  Pure logic, no GPU
// (tests/ds4_marks_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::ds4 {

// the restore points a conversation keeps besides its three, at most (MAYA_DS4_RESTORE_POINTS is clamped to it)
constexpr int kMarksMax = 16;

// the latest of the points `at` (positions; -1: none) at or before `limit` - where the state's tokens still agree with
// the new prompt - and at or before the state's own position `pos`; the first of equal ones; -1: none
inline int latest_point(const std::vector<int64_t>& at, int64_t limit, int64_t pos) {
    int b = -1;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] >= 0 && at[i] <= limit && at[i] <= pos && (b < 0 || at[i] > at[(size_t) b])) b = (int) i;
    return b;
}

// a restore point a prompt's read keeps: where, and whether it is the shared start (kept before the others)
struct MarkAt {
    int64_t pos = 0;
    bool shared = false;
};

// The restore points the read of a prompt's tokens [from, total) keeps, in order, from the positions a request asks
// for (`asked`, and `shared`: -1 none): those the read starts at or goes past - from `from` (the state there, kept
// before the read) to short of the prompt's last token (checkpoint 1 keeps the state before it).  One inside a
// picture's span (`spans`: start, length) is moved to the span's start (a span is read whole); one fewer than `gap`
// tokens past `from` is kept at `from` (no read of its own for a few tokens), and of two fewer than `gap` apart the
// first is kept, with the second's role too.  At most `cap`: the shared start first, then the latest.
inline std::vector<MarkAt> mark_plan(const std::vector<int64_t>& asked, int64_t shared, int64_t from, int64_t total,
                                     int cap, int64_t gap,
                                     const std::vector<std::pair<int64_t, int64_t>>& spans = {}) {
    std::vector<MarkAt> v;
    if (cap <= 0 || from < 0 || total - from < 2) return v;
    const auto add = [&](int64_t p, bool sh) {
        for (const auto& s : spans)
            if (p > s.first && p < s.first + s.second) p = s.first;
        if (p < from || p >= total - 1) return;
        if (p - from < gap) p = from;
        v.push_back({p, sh});
    };
    for (int64_t p : asked) add(p, false);
    if (shared >= 0) add(shared, true);
    std::stable_sort(v.begin(), v.end(), [](const MarkAt& a, const MarkAt& b) { return a.pos < b.pos; });
    std::vector<MarkAt> out;
    for (const MarkAt& m : v) {
        if (!out.empty() && m.pos - out.back().pos < std::max<int64_t>(gap, 1)) {
            out.back().shared = out.back().shared || m.shared;
            continue;
        }
        out.push_back(m);
    }
    while ((int) out.size() > cap) {   // (the earliest that is not the shared start goes first)
        auto it = std::find_if(out.begin(), out.end(), [](const MarkAt& m) { return !m.shared; });
        out.erase(it == out.end() ? out.begin() : it);
    }
    return out;
}

// Minimum new-token read length before placing an automatic near-tail restore point: 512 tokens is at or above both
// `kPromptFlowMin` (96) and the resident-expert `chunk_min` (512), so `feed_marks()` stays on the single-pass chunked
// prefill path (`forward_chunks`) rather than splitting `feed_windows()`.  Shorter continuations preserve `from` itself.
constexpr int64_t kAutoTailMinRead = 512;

// Effective minimum read length for automatic near-tail marks, respecting `DS4_CHUNK_MIN`, `DS4_PICK_MIN`, and
// `DS4_PICK=adaptive` (returns -1 when adaptive path selection is enabled so automatic marks never risk splitting
// a `feed_windows()` fallback).
inline int64_t auto_tail_min_read(const char* chunk_min_env, const char* pick_min_env, const char* pick_env) {
    if (pick_env != nullptr && std::strcmp(pick_env, "adaptive") == 0) return -1;
    int64_t m = kAutoTailMinRead;
    if (chunk_min_env != nullptr && *chunk_min_env) m = std::max<int64_t>(m, std::atoll(chunk_min_env));
    if (pick_min_env != nullptr && *pick_min_env) m = std::max<int64_t>(m, std::atoll(pick_min_env));
    return m;
}

// Automatic near-tail restore point for a prompt read of [from, total) when no caller mark already covers the tail:
// sits `back` tokens before `total` so a prompt whose trailing generation suffix is rewritten (e.g. DeepSeek-V4.1's
// 2-token `<|Assistant|><think>` removed plus a 1-token BPE merge with `\n\n` when a cancelled turn is retried with
// an appended user message) still lands on a checkpoint instead of resetting to token 0.  Skipped on reads shorter
// than `min_read` tokens (short continuations keep `from` itself).  Never placed strictly inside a picture span
// `(start, start + len)`: prefers `start + len` when it lies before `total - 1` (image placeholder tokens do not
// BPE-merge with trailing text), else snaps to `start`.  Returns -1 when no valid position exists in (from, total - 1).
inline int64_t auto_tail_mark(int64_t from, int64_t total, int64_t min_read = kAutoTailMinRead, int64_t back = 4,
                              const std::vector<std::pair<int64_t, int64_t>>& spans = {}) {
    if (from < 0 || min_read < 0 || total - from < std::max<int64_t>(min_read, back + 2)) return -1;
    int64_t p = total - std::max<int64_t>(back, 2);
    for (const auto& s : spans) {
        if (p > s.first && p < s.first + s.second) {
            const int64_t end = s.first + s.second;
            p = (end < total - 1) ? end : s.first;
            break;
        }
    }
    return (p > from && p < total - 1) ? p : -1;
}

// Pure prompt-mark planning result for `prompt_begin()` so every guard (cap 0/1, prefill STOP safety, parallel
// read-pieces yielding, DS4_LAST_WINDOW, STRATA_DS4_PREFIX_STOP, chunk/pick thresholds, and marks_inside) is directly
// unit-testable.
struct PromptMarkPlan {
    std::vector<MarkAt> cuts;
    bool keep_ck1_from = false;   // save `from` in dedicated ck[1] throughout prefill (cannot be evicted by mk on STOP)
    bool persist_from = false;    // try saving `from` in mk so it survives feed_mark() overwriting ck[1] at total - 1
};

template <class MarksInsideFn>
inline PromptMarkPlan plan_prompt_marks(const std::vector<int64_t>& asked, int64_t shared, int64_t from, int64_t total,
                                        int cap, int64_t feed_unit, bool allow_auto_tail, bool last_window,
                                        bool prefix_stop,
                                        const std::vector<std::pair<int64_t, int64_t>>& spans,
                                        MarksInsideFn&& marks_inside_fn,
                                        int64_t min_auto_read = kAutoTailMinRead) {
    PromptMarkPlan plan;
    plan.keep_ck1_from = (from > 0 && from < total);
    plan.persist_from = (cap > 0 && from > 0 && from < total - 1);
    if (cap <= 0 || from < 0 || total - from < 2) return plan;

    if (!asked.empty() || shared >= 0) {
        plan.cuts = mark_plan(asked, shared, from, total, cap, 16, spans);
    }
    const bool stop_at_shared = prefix_stop && shared >= 0 && from == 0;
    const int64_t auto_tail = auto_tail_mark(from, total, min_auto_read, 4, spans);
    // Only add an automatic near-tail mark when the caller did not specify explicit `marks=`/`tail=` (so an automatic
    // mark can never evict an explicitly requested mark under a small cap) and the read stays on the single-pass chunk
    // path.
    if (asked.empty() && allow_auto_tail && !last_window && !stop_at_shared && auto_tail > from &&
        (int) plan.cuts.size() < cap && (plan.cuts.empty() || plan.cuts.back().pos + 16 < auto_tail) &&
        total - from <= feed_unit) {
        std::vector<int64_t> rel;
        for (const MarkAt& c : plan.cuts)
            if (c.pos > from) rel.push_back(c.pos - from);
        rel.push_back(auto_tail - from);
        if (marks_inside_fn((int) (total - from), rel)) {
            std::vector<int64_t> with_tail = asked;
            with_tail.push_back(auto_tail);
            plan.cuts = mark_plan(with_tail, shared, from, total, cap, 16, spans);
        }
    }
    return plan;
}

// The tail point's cost on this PC (the server's tail=<pos>, MAYA_DS4_RESTORE_TAIL; #668).  The read stops there, so
// the tokens after it are a run of their own: where most experts are not in VRAM, that short run costs nearly a whole
// pass over them (each expert's weights read for a few rows - on the CPU lane, or lent to the GPU's prompt path one
// run at a time; on a layer split whose experts stream, one more pass of them through every stage, one stage after
// another), seconds on a long prompt that a single run did not spend.  Measured on the reads that kept the point, in
// wall time a token: the run after it against the runs before it.  Read as one run, the tail's tokens would have cost
// about the long read's time a token (the long-prompt skip's cut moves with the run's end, and a split's pipeline fills
// and drains once either way), so the point costs what its run spends beyond that.  It is kept while that is no more
// than reading its tokens again: a ratio of 2 or less.  (v1.1.39 compared the time a routed expert pick took, over the
// split's stages: a run's fixed cost - the experts streamed again, the stages one after another - hid behind both, and
// a 4-GPU split kept a point that cost 4-9x, #668.)  Until two reads have measured it the point is kept, and one tail
// point in `probe` is kept while it is left out, to measure again (the cost moves with the experts the PC holds in
// VRAM).  Pure logic (tests/ds4_marks_test.cpp).
struct TailCost {
    int n = 0;              // the reads measured
    double ratio = 0.0;     // their tail run's time a token over the rest of the read's, a running mean (the last two
                            // halves: the first read after a start is slow everywhere)
    int left_out = 0;       // tail points left out since the last one kept
    double last_tail_ms = 0.0, last_main_ms_token = 0.0;   // the last read measured (the log's line)
    size_t last_tail_tokens = 0;
    static constexpr double kKeepAt = 2.0;
    // a read that kept the point: its runs before it (ms, tokens) and its run after it (ms, tokens).  A read too short
    // before the point to be a long run's rate (`tail_tokens` x 4 tokens or fewer) is not counted: false
    bool add(double ms_main, size_t main_tokens, double ms_tail, size_t tail_tokens) {
        if (!(ms_main > 0.0) || !(ms_tail > 0.0) || tail_tokens == 0 || main_tokens <= 4 * tail_tokens) return false;
        const double r = (ms_tail / (double) tail_tokens) / (ms_main / (double) main_tokens);
        last_tail_ms = ms_tail;
        last_tail_tokens = tail_tokens;
        last_main_ms_token = ms_main / (double) main_tokens;
        ratio = n == 0 ? r : 0.5 * (ratio + r);
        ++n;
        left_out = 0;
        return true;
    }
    bool measured() const { return n >= 2; }
    bool costly() const { return measured() && ratio > kKeepAt; }
    // keep the next tail point?  (a point left out counts towards the next probe)
    bool keep(int probe = 32) {
        if (!costly()) return true;
        if (++left_out >= probe) {
            left_out = 0;
            return true;
        }
        return false;
    }
};

// a kept restore point as the choice of the one to give up sees it
struct MarkUse {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;   // (its last use: kept or gone back to - a clock that only grows)
};

// the restore point that gives way to a new one at capacity: the least recently used non-shared point, then
// the least recently used shared point if allowed; -1 when no eligible point is held
inline int mark_victim(const std::vector<MarkUse>& v, bool preserve_shared = false) {
    const int passes = preserve_shared ? 1 : 2;
    for (int pass = 0; pass < passes; ++pass) {
        int b = -1;
        for (size_t i = 0; i < v.size(); ++i)
            if ((pass == 1 || !v[i].shared) && (b < 0 || v[i].used < v[(size_t) b].used)) b = (int) i;
        if (b >= 0) return b;
    }
    return -1;
}

}  // namespace strata::ds4
