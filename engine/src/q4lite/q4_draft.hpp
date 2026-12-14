// src/q4lite/q4_draft.hpp - host draft sources of the speculative decoder (lane Q4-C1, 0.2.27).  No GPU, no CUDA headers.
//
// The MTP chain drafts 2 tokens a round.  Structured output (JSON, tables, counting) is mostly text the sequence already contains or text that follows a
// rule, and a verify window of 8-16 tokens costs little more than one of 3 on this model (the dense trunk is read once), so the decoder can take its drafts
// from the history instead: a suffix lookup (prompt / output n-gram) and a numeric progression (1, 2, 3 ...; ids; columns of a table that are polynomials of the row).
// Every draft is only a proposal: the target verifies the whole window and keeps the longest prefix it agrees with, so greedy output stays identical to plain decoding.
//
// Switch: `--lookup N` (min match, 0 = off, the default: the decoder is then exactly the MTP-only one), `--num-draft DIGIT0` (token id of '0').
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::spec { class SuffixDrafter; struct ShadowCodec; }

namespace strata::q4lite {

struct LookupCfg {
    int min_match = 0;          // 0 = suffix lookup off; else the last min_match+ tokens must have occurred before (3 or more)
    int max_t = 16;             // widest verify window (2..64)
    int min_len = 1;            // a host window needs at least this many draft tokens
    bool warm = true;           // run every window size once at start (graph capture) so that no request pays for it
    int digit0 = -1;            // numeric progression drafter: token id of '0' ('0'..'9' are consecutive ids); -1 = off
    bool prefer_mtp_first = false;   // MTP draft 1 wins over a host window of exactly one token (default: no)
    int cons_single = 0;             // 0 = plain suffix lookup; N > 0 = consensus lookup: with 2+ earlier occurrences only the continuation they agree on is drafted (templates: keys and braces, not values); a single occurrence needs an N-token match
    float mtp_tau = 0.0f;            // --mtp-conf TAU: an MTP window keeps the drafts while the product of the draft head's top-1 probabilities stays >= TAU (0 = all K drafts)
    bool enabled() const { return min_match > 0 || digit0 >= 0 || mtp_tau > 0.0f; }
};

enum DraftSrc { kSrcMtp = 0, kSrcLookup = 1, kSrcNumeric = 2, kSrcGrammar = 3 };

// the numeric progression drafter on a token history: digit0 .. digit0 + 9 are the digit tokens.  Writes up to max_k continuation tokens to out; returns how many.
int numeric_progression_draft(const std::vector<int>& hist, int digit0, int max_k, int* out);

class HostDrafter {
public:
    explicit HostDrafter(const LookupCfg& cfg, size_t capacity_tokens);
    ~HostDrafter();
    HostDrafter(const HostDrafter&) = delete;
    HostDrafter& operator=(const HostDrafter&) = delete;
    // history = seq (the tokens so far, the last one is the pending token).  rebuild: from scratch (a new request); sync: appends seq[history size ..) (the caller only appends to seq)
    void rebuild(const std::vector<int>& seq);
    void sync(const std::vector<int>& seq);
    // up to max_k draft tokens that continue the history; *src = DraftSrc of the winner, *match = its match length / confidence
    int propose(int max_k, int* out, int* src, int* match);
    // Optional ShadowSam + feedback wiring (used by offline Wide-64 replay simulator and shadow-enabled hosts).
    void set_shadow_codec(const strata::spec::ShadowCodec& codec);
    void set_prompt_len(size_t prompt_len);
    void observe(int proposed, int accepted);
    int last_source() const;
    strata::spec::SuffixDrafter* suffix_drafter() { return sfx_.get(); }
    const LookupCfg& cfg() const { return cfg_; }
private:
    LookupCfg cfg_;
    size_t cap_;
    std::unique_ptr<strata::spec::SuffixDrafter> sfx_;
};

}  // namespace strata::q4lite
