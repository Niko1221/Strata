// ink_lookup.h - prompt-lookup drafting for the Inkling serve loop (STRATA_INK_LOOKUP, default off), host-only pure logic.
//
// What it does.  The single-stream drafting block of the serve loop (ink_serve.h, "2.") asks the neural drafter (DFlash 2: about 3.4 ms a call on a 7900 XT, the comment in
// df2_draft) for up to 7 draft tokens and verifies them with one forward_batch window.  On copy-heavy turns (a rename, a refactor, a patch that repeats most of the file, a tool
// result quoted back) the next tokens are already in the context: the last `n` tokens of the history occurred before, and what followed them then is a free draft.  This header
// finds that continuation (the most recent earlier occurrence of the last `n` tokens) with an incremental hash index, O(1) per step after the first call, no GPU and no model.
// When it hits, the serve loop uses it INSTEAD of the neural draft (the 3.4 ms is not spent); on a miss the neural drafter runs exactly as before.
//
// Exactness.  A draft only proposes.  Every emitted token is still the target's own: greedy requests keep the token the target samples (verify_draft_logits compares it with the
// draft), sampled requests go through the same rejection test as the neural drafts.  What can differ from a run without drafting is the kernel shape of the verify window
// (M rows instead of one), the same last-bit class as every drafter window already is.  A lookup that is wrong costs one window of M rows for one token, so a short cool-off
// (LookupGov) switches the lookup off after consecutive windows in which no draft token was accepted.
//
// Pure logic, a host test (ink_lookup_test.cpp); the serve loop only calls draft() and feedback().
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink2 {

inline constexpr int kLookupDefaultMatch = 4;     // STRATA_INK_LOOKUP=1 means this many tokens of context to match
inline constexpr int kLookupMinMatch = 2;
inline constexpr int kLookupMaxMatch = 16;
inline constexpr int kLookupDefaultMax = 6;       // drafts per window (a window of 7 rows); the serve loop's draft buffer holds 7
inline constexpr int kLookupHardMax = 7;
inline constexpr int kLookupCoolAfter = 2;        // consecutive windows without an accepted draft token ...
inline constexpr int kLookupCoolSteps = 16;       // ... switch the lookup off for this many steps

struct LookupCfg {
    int match = 0;            // 0 = off, else the n-gram length
    int max_draft = kLookupDefaultMax;
    bool on() const noexcept { return match > 0; }
};

// STRATA_INK_LOOKUP: unset, empty, "0", text, a sign or a value outside 1..16 = off; "1" = on with kLookupDefaultMatch; 2..16 = on with that n-gram length.
inline int lookup_parse_match(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        n = n * 10 + (*p - '0');
        if (n > 1000) return 0;
    }
    if (n == 1) return kLookupDefaultMatch;
    return (n >= kLookupMinMatch && n <= kLookupMaxMatch) ? n : 0;
}

// STRATA_INK_LOOKUP_MAX: 1..7 drafts per window; anything else keeps the default.
inline int lookup_parse_max(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kLookupDefaultMax;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9') return kLookupDefaultMax;
        n = n * 10 + (*p - '0');
        if (n > 1000) return kLookupDefaultMax;
    }
    return (n >= 1 && n <= kLookupHardMax) ? n : kLookupDefaultMax;
}

inline LookupCfg lookup_cfg(const char* match_env, const char* max_env) noexcept {
    LookupCfg c;
    c.match = lookup_parse_match(match_env);
    c.max_draft = lookup_parse_max(max_env);
    return c;
}

// The last `n` tokens of a history hashed (FNV-1a over the 4 bytes of every id).
inline uint64_t lookup_key(const int32_t* t, int n) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) {
        const uint32_t x = static_cast<uint32_t>(t[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= (x >> (8 * b)) & 0xffu;
            h *= 1099511628211ull;
        }
    }
    return h;
}

// Incremental n-gram index of one request's history (prompt ids followed by the generated ids).  Maps the hash of every n-gram that has a SUCCESSOR token to the position of its
// last token (the most recent occurrence wins).  sync() indexes only the positions that appeared since the last call.
class LookupIndex {
public:
    void reset() noexcept {
        end_.clear();
        next_ = 0;
        seen_ = 0;
        n_ = 0;
    }
    // Index end positions i = n-1 .. size-2 (position i needs hist[i + 1] to exist).  A history that shrank, or a changed n, rebuilds from scratch.
    void sync(const std::vector<int32_t>& hist, int n) {
        if (n != n_ || hist.size() < seen_) reset();
        n_ = n;
        seen_ = hist.size();
        if (n < 1) return;
        const size_t sz = hist.size();
        while (next_ + 1 < sz) {
            if (next_ + 1 >= static_cast<size_t>(n)) end_[lookup_key(hist.data() + (next_ + 1 - static_cast<size_t>(n)), n)] = next_;
            ++next_;
        }
    }
    // The continuation of the most recent earlier occurrence of the last n tokens of `hist`: up to max_draft tokens into out[], returns how many (0 = no match).
    // The continuation never reads past the current end of the history.
    int draft(const std::vector<int32_t>& hist, int n, int max_draft, int32_t* out) {
        const size_t sz = hist.size();
        if (n < 1 || max_draft < 1 || out == nullptr || sz < static_cast<size_t>(n) + 1) return 0;
        sync(hist, n);
        const int32_t* tail = hist.data() + (sz - static_cast<size_t>(n));
        const auto it = end_.find(lookup_key(tail, n));
        if (it == end_.end()) return 0;
        const size_t e = it->second;                          // last token of the earlier occurrence, e <= sz - 2
        if (e + 1 < static_cast<size_t>(n) || e + 1 >= sz) return 0;
        const int32_t* occ = hist.data() + (e + 1 - static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) if (occ[i] != tail[i]) return 0;      // hash collision
        size_t avail = sz - 1 - e;                            // tokens after e that exist
        const size_t k = avail < static_cast<size_t>(max_draft) ? avail : static_cast<size_t>(max_draft);
        for (size_t i = 0; i < k; ++i) out[i] = hist[e + 1 + i];
        return static_cast<int>(k);
    }
    size_t indexed_grams() const noexcept { return end_.size(); }

private:
    std::unordered_map<uint64_t, size_t> end_;
    size_t next_ = 0;
    size_t seen_ = 0;
    int n_ = 0;
};

// Per request: after kLookupCoolAfter consecutive lookup windows with no accepted draft token the lookup pauses for kLookupCoolSteps steps (the neural drafter, or a plain step,
// runs meanwhile).  A window that accepts at least one draft token clears the run.
struct LookupGov {
    int zero_run = 0;
    int cool = 0;
    void reset() noexcept { zero_run = 0; cool = 0; }
    // true when the lookup may run this step (a paused step counts down)
    bool allow() noexcept {
        if (cool > 0) { --cool; return false; }
        return true;
    }
    void feedback(int drafts_accepted) noexcept {
        if (drafts_accepted > 0) { zero_run = 0; return; }
        if (++zero_run >= kLookupCoolAfter) { zero_run = 0; cool = kLookupCoolSteps; }
    }
};

struct LookupReq {
    LookupIndex idx;
    LookupGov gov;
    void reset() { idx.reset(); gov.reset(); }
};

struct LookupStats {
    long steps = 0;            // decision points (the drafting block reached with the lookup on)
    long paused = 0;           // steps the cool-off skipped
    long hits = 0;             // windows built from a lookup draft
    long drafted = 0;          // draft tokens offered by lookup windows
    long accepted = 0;         // draft tokens the target accepted in lookup windows
    long zero_windows = 0;     // lookup windows with no accepted draft token
    std::string line() const {
        char b[320];
        std::snprintf(b, sizeof b,
                      "[ink-lookup] steps %ld, paused %ld, lookup windows %ld (%.1f%% of steps), draft tokens %ld, accepted %ld (%.1f%%), windows with no accepted draft %ld",
                      steps, paused, hits, steps > 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(steps) : 0.0, drafted, accepted,
                      drafted > 0 ? 100.0 * static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0, zero_windows);
        return std::string(b);
    }
};

// Offline model of the step cost, used by the simulator (a benchmark script has the same constants): a plain step costs 1.0, a verify window of M rows costs
// 1 + (U(M) / U(1) - 1) * share_experts  with U(M) = E (1 - (1 - k/E)^M) distinct experts of E = 128, top-k = 8 (independent routing, pessimistic) and the expert bytes
// share of a plain step `share_experts` (0.15 reproduces the ink-cap window model 1.56x / 1.76x / 2.07x at M = 5 / 8 / 12, an ESTIMATE, ).
inline double lookup_window_cost(int rows, double share_experts = 0.15) noexcept {
    if (rows <= 1) return 1.0;
    double keep = 1.0;
    for (int i = 0; i < rows; ++i) keep *= (1.0 - 8.0 / 128.0);
    const double u1 = 128.0 * (1.0 - (1.0 - 8.0 / 128.0));
    const double um = 128.0 * (1.0 - keep);
    return 1.0 + (um / u1 - 1.0) * share_experts;
}

}  // namespace ink2
