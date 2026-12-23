#pragma once
// engine/src/glimmer/glimmer_suffix.hpp
// Standalone lossless SuffixDrafter (4-gram+ history lookup with decoupled
// const peek / commit / reset_cursor and adaptive widths W in {1, 2, 4, 8, 16, 32, 64})
// + exact SplitMix64 Exponential-Race helper (Zero Entropy Speculation,
// arXiv:2612.25280 Eq. 2-3).
//
// Completely independent of DFlash-2: zero extra VRAM, zero GPU kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(0, 1) in (2^-53, 1.0).
inline double exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) noexcept {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

// Exact Exponential-Race draw over filtered probability distribution (id, p).
// Preserves target marginal distribution exactly: Pr[argmax_i ln(U_i)/p_i == j] == p_j.
inline int32_t exp_race_draw(const std::vector<std::pair<int32_t, float>>& dist,
                             uint64_t seed, uint64_t abs_pos, float* out_p = nullptr) noexcept {
    int32_t best_id = dist[0].first;
    float best_p = dist[0].second;
    double best_sc = -1e300;
    for (const auto& [id, p] : dist) {
        if (p <= 0.0f) continue;
        const double u = exp_race_u(seed, abs_pos, static_cast<uint32_t>(id));
        const double sc = std::log(u) / static_cast<double>(p);
        if (sc > best_sc) {
            best_sc = sc;
            best_id = id;
            best_p = p;
        }
    }
    if (out_p) *out_p = best_p;
    return best_id;
}

// Read-only proposal returned by SuffixDrafter::peek(max_width).
struct SuffixProposal {
    std::vector<int32_t> ids;   // ids[0] = anchor, ids[1..width-1] = suffix continuation
    int match_len = 0;          // backward match length in tokens (>= 3 for Table B 3-gram, >= 4 for 4-gram)
    int matched_ctx_len = 0;    // alias for match_len (for Wide-32/Wide-64 gating)
    int cont_len = 0;           // total continuation tokens available in history after match
    int draft_len = 0;          // proposed continuation length (width - 1 when valid)
    int tentative_cursor = -1;  // anchor index in history for this match (pass tentative_cursor + n_committed to commit)
    int width = 0;              // adaptive block width W in {0, 1, 2, 4, 8, 16, 32, 64}
    bool from_cursor = false;   // true when served from locked O(1) cursor
    bool from_gen = false;      // true when matched in Table B (generated output)

    bool has_draft() const noexcept { return width >= 2 && static_cast<int>(ids.size()) == width; }
    bool can_wide32() const noexcept {
        return (matched_ctx_len >= 4 && cont_len >= 20) ||
               ((from_cursor || matched_ctx_len >= 5) && cont_len >= 14);
    }
    bool can_wide64() const noexcept {
        return (matched_ctx_len >= 4 && cont_len >= 40) ||
               ((from_cursor || matched_ctx_len >= 5) && cont_len >= 28);
    }
    explicit operator bool() const noexcept { return has_draft(); }
};

// Wide-32 / Wide-64 linear suffix fast-path result (continuation tokens without anchor).
struct SuffixPeekResult {
    std::vector<int32_t> draft_tokens; // continuation tokens [0..draft_len-1] (excluding anchor)
    int draft_len = 0;                 // number of continuation tokens (0..kMaxDraft)
    int matched_ctx_len = 0;           // backward context match length
    int tentative_cursor = -1;         // anchor index in history for transactional commit()
    int width = 0;                     // recommended block width W in {0, 1, 2, 4, 8, 16, 32, 64}
    bool from_cursor = false;          // true when served from locked O(1) cursor
    bool from_gen = false;             // true when matched in Table B (generated output)

    bool has_draft() const noexcept {
        return draft_len >= 1 && static_cast<int>(draft_tokens.size()) == draft_len;
    }
    bool can_wide32() const noexcept {
        return (matched_ctx_len >= 4 && draft_len >= 20) ||
               ((from_cursor || matched_ctx_len >= 5) && draft_len >= 14);
    }
    bool can_wide64() const noexcept {
        return (matched_ctx_len >= 4 && draft_len >= 40) ||
               ((from_cursor || matched_ctx_len >= 5) && draft_len >= 28);
    }
    explicit operator bool() const noexcept { return has_draft(); }
};

class SuffixDrafter {
public:
    static constexpr int kMinMatch = 4;
    static constexpr int kMaxOcc = 16;
    static constexpr int kMaxWidth = 64;
    static constexpr int kMaxDraft = kMaxWidth - 1; // 63 continuation tokens (Wide-64)

    // Reset history from prompt tokens only (populates Table A prompt index).
    void reset(const std::vector<int32_t>& prompt) {
        hist_.clear();
        hist_.reserve(prompt.size() + 2048);
        prompt_index4_.clear();
        gen_index4_.clear();
        gen_index3_.clear();
        gen_start_ = static_cast<int>(prompt.size());
        cursor_pos_ = -1;
        cursor_locked_ = false;
        miss_cooldown_ = 0;
        for (int32_t t : prompt) push_one(t, /*is_gen=*/false);
    }

    // Reset history from prompt tokens (Table A) + first generated token (Table B).
    void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
        reset(prompt);
        push_one(first_tok, /*is_gen=*/true);
    }

    // Clear the locked continuation cursor without erasing history.
    void reset_cursor() noexcept {
        cursor_pos_ = -1;
        cursor_locked_ = false;
    }

    // Feedback hooks for adaptive miss-cooldown hysteresis (prevents noisy 3-gram false positives on prose).
    void note_suffix_outcome(int accepted) noexcept {
        if (accepted >= 1) {
            miss_cooldown_ = 0;
        } else {
            miss_cooldown_ = 2;
        }
    }
    void tick_dflash_round() noexcept {
        if (miss_cooldown_ > 0) --miss_cooldown_;
    }

    size_t history_size() const noexcept { return hist_.size(); }
    int cursor_pos() const noexcept { return cursor_pos_; }
    bool cursor_locked() const noexcept { return cursor_locked_; }
    int miss_cooldown() const noexcept { return miss_cooldown_; }

    // Map an arbitrary positive capacity to the largest adaptive bucket W in {1, 2, 4, 8, 16, 32, 64}.
    static int adaptive_width(int avail_total, int max_width) noexcept {
        const int lim = std::min(std::min(avail_total, max_width), kMaxWidth);
        if (lim >= 64) return 64;
        if (lim >= 32) return 32;
        if (lim >= 16) return 16;
        if (lim >= 8)  return 8;
        if (lim >= 4)  return 4;
        if (lim >= 2)  return 2;
        if (lim >= 1)  return 1;
        return 0;
    }

    // Strictly read-only suffix lookup using hist_.back() as anchor.
    // Selects adaptive width W in {1, 2, 4, 8, 16, 32, 64} <= max_width without mutating any state.
    SuffixProposal peek(int max_width = kMaxWidth) const {
        SuffixProposal prop;
        const int n = static_cast<int>(hist_.size());
        if (n <= 0 || max_width <= 0) return prop;

        const int32_t anchor_tok = hist_[n - 1];
        if (max_width == 1) {
            prop.ids.push_back(anchor_tok);
            prop.width = 1;
            return prop;
        }

        int best_end = -1;
        int best_len = 0;
        int best_cont = 0;
        bool from_cur = false;
        bool from_gen = false;
        if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur, from_gen)) return prop;

        const int w = adaptive_width(1 + best_cont, max_width);
        if (w < 2) return prop;

        prop.match_len = best_len;
        prop.matched_ctx_len = best_len;
        prop.cont_len = best_cont;
        prop.draft_len = w - 1;
        prop.tentative_cursor = best_end;
        prop.width = w;
        prop.from_cursor = from_cur;
        prop.from_gen = from_gen;
        prop.ids.resize(static_cast<size_t>(w));
        prop.ids[0] = anchor_tok;
        for (int i = 1; i < w; ++i) prop.ids[static_cast<size_t>(i)] = hist_[best_end + i];
        return prop;
    }

    // Read-only peek that also verifies the caller's anchor matches hist_.back().
    SuffixProposal peek(int32_t anchor_tok, int max_width) const {
        if (hist_.empty() || hist_.back() != anchor_tok) return SuffixProposal{};
        return peek(max_width);
    }

    // Strictly read-only wide suffix lookup returning exact unpadded continuation tokens (up to 63)
    // and matched_ctx_len for Wide-32 and Wide-64 fast paths.
    SuffixPeekResult peek_result(int max_width = kMaxWidth) const {
        SuffixPeekResult res;
        const int n = static_cast<int>(hist_.size());
        if (n <= 0 || max_width < 2) return res;

        int best_end = -1;
        int best_len = 0;
        int best_cont = 0;
        bool from_cur = false;
        bool from_gen = false;
        if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur, from_gen)) return res;

        const int max_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
        const int dlen = std::min(best_cont, max_draft);
        if (dlen < 1) return res;

        res.matched_ctx_len = best_len;
        res.draft_len = dlen;
        res.tentative_cursor = best_end;
        res.from_cursor = from_cur;
        res.from_gen = from_gen;
        if (res.can_wide64() && max_width >= 64) {
            res.width = 64;
        } else if (res.can_wide32() && max_width >= 32) {
            res.width = 32;
        } else {
            res.width = adaptive_width(1 + dlen, max_width);
        }
        res.draft_tokens.resize(static_cast<size_t>(dlen));
        for (int i = 0; i < dlen; ++i) {
            res.draft_tokens[static_cast<size_t>(i)] = hist_[best_end + 1 + i];
        }
        return res;
    }

    // Read-only peek_result that also verifies the caller's anchor matches hist_.back().
    SuffixPeekResult peek_result(int32_t anchor_tok, int max_width) const {
        if (hist_.empty() || hist_.back() != anchor_tok) return SuffixPeekResult{};
        return peek_result(max_width);
    }

    // Commit n_committed newly verified tokens into Table B (generated output) and update cursor state.
    void commit(int n_committed, const int32_t* committed_ids, int next_cursor = -1) {
        if (committed_ids && n_committed > 0) {
            for (int i = 0; i < n_committed; ++i) push_one(committed_ids[i], /*is_gen=*/true);
        }
        const int n = static_cast<int>(hist_.size());
        if (next_cursor >= 0 && next_cursor < n - 1 && hist_[next_cursor] == hist_[n - 1]) {
            cursor_pos_ = next_cursor;
            cursor_locked_ = true;
        } else {
            cursor_pos_ = -1;
            cursor_locked_ = false;
        }
    }

    // ---- Legacy compatibility helpers (preserved for existing callers) ----
    void append_tokens(const int32_t* toks, int n, bool from_suffix_hit, int accepted_n) {
        int next_cur = -1;
        if (from_suffix_hit && accepted_n >= 4 && cursor_pos_ >= 0) {
            next_cur = cursor_pos_ + accepted_n + 1;
        }
        commit(n, toks, next_cur);
    }

    // Propose exact block_size tokens: out[0] = anchor_tok, out[1..block_size-1] = suffix copy.
    bool try_draft(int32_t anchor_tok, int block_size, std::vector<int32_t>& out) {
        const SuffixProposal p = peek(anchor_tok, block_size);
        if (!p.has_draft() || p.width < block_size) return false;
        cursor_pos_ = p.tentative_cursor;
        out = p.ids;
        return true;
    }

private:
    void scan_occs(const std::vector<int>& occs, int n, int min_m, int min_cont, int cap_draft,
                   bool is_gen_table, int& best_end, int& best_len, int& best_cont,
                   int& best_score, bool& best_from_gen) const {
        for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
            const int end_p = occs[idx];
            if (end_p >= n - 1) continue;
            const int avail_cont = (n - 1) - end_p;
            if (avail_cont < min_cont) continue;
            int mlen = 0;
            while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hist_[end_p - mlen] == hist_[n - 1 - mlen]) {
                ++mlen;
            }
            if (mlen < min_m) continue;
            const int eff_d = std::min(avail_cont, cap_draft);
            // Dual-table priority: longer backward match first; ties favor Table B (generated) & longer continuation.
            const int score = mlen * 256 + (is_gen_table ? 128 : 0) + eff_d;
            if (score > best_score) {
                best_score = score;
                best_len = mlen;
                best_end = end_p;
                best_cont = avail_cont;
                best_from_gen = is_gen_table;
            }
        }
    }

    bool find_best_match(int max_width, int& best_end, int& best_len, int& best_cont,
                         bool& from_cur, bool& from_gen) const {
        const int n = static_cast<int>(hist_.size());
        if (n < 4 || max_width < 2) return false;
        const int32_t anchor_tok = hist_[n - 1];

        // 1) Try locked O(1) cursor first for uninterrupted multi-block copies (always bypasses cooldown).
        if (cursor_locked_ && cursor_pos_ >= 0 && cursor_pos_ < n - 1 &&
            hist_[cursor_pos_] == anchor_tok) {
            const int avail_cont = (n - 1) - cursor_pos_;
            if (avail_cont >= 1) {
                int mlen = 0;
                while (mlen < 64 && cursor_pos_ - mlen >= 0 && n - 1 - mlen >= 0 &&
                       hist_[cursor_pos_ - mlen] == hist_[n - 1 - mlen]) {
                    ++mlen;
                }
                best_end = cursor_pos_;
                best_len = std::max(mlen, kMinMatch);
                best_cont = avail_cont;
                from_cur = true;
                from_gen = (cursor_pos_ >= gen_start_);
                return true;
            }
        }

        const int cap_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
        int local_end = -1;
        int local_len = 0;
        int local_cont = 0;
        int local_score = -1;
        bool local_gen = false;

        // 2) Dual-Table 4-gram search: Table B (generated output, higher priority) + Table A (prompt).
        if (n >= kMinMatch + 1) {
            const uint64_t key4 = gram4_key(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1]);
            const auto it_g4 = gen_index4_.find(key4);
            if (it_g4 != gen_index4_.end()) {
                scan_occs(it_g4->second, n, kMinMatch, kMinMatch, cap_draft, true,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
            const auto it_p4 = prompt_index4_.find(key4);
            if (it_p4 != prompt_index4_.end()) {
                scan_occs(it_p4->second, n, kMinMatch, kMinMatch, cap_draft, false,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
        }

        // 3) Table B (generated output) 3-gram fast-lock when no 4-gram hit and not in miss cooldown.
        //    Catches structured JSON/YAML/code/table patterns immediately after a 1-token variation!
        if (local_end < 0 && miss_cooldown_ == 0 && (n - gen_start_) >= 8 && n >= 4) {
            const uint64_t key3 = gram3_key(hist_[n - 3], hist_[n - 2], hist_[n - 1]);
            const auto it_g3 = gen_index3_.find(key3);
            if (it_g3 != gen_index3_.end()) {
                scan_occs(it_g3->second, n, 3, 7, cap_draft, true,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
        }

        if (local_end < 0) return false;
        // During miss cooldown, only accept strong >=5-gram matches.
        if (miss_cooldown_ > 0 && local_len < 5) return false;

        best_end = local_end;
        best_len = local_len;
        best_cont = local_cont;
        from_cur = false;
        from_gen = local_gen;
        return true;
    }

    static uint64_t gram3_key(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        return h ^ (h >> 32);
    }

    static uint64_t gram4_key(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
        return h ^ (h >> 32);
    }

    void push_one(int32_t t, bool is_gen) {
        const int pos = static_cast<int>(hist_.size());
        hist_.push_back(t);
        if (pos >= 3) {
            const uint64_t key4 = gram4_key(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            auto& v = is_gen ? gen_index4_[key4] : prompt_index4_[key4];
            if (static_cast<int>(v.size()) >= kMaxOcc) v.erase(v.begin());
            v.push_back(pos);
        }
        if (is_gen && pos >= 2 && pos >= gen_start_ + 2) {
            const uint64_t key3 = gram3_key(hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            auto& v3 = gen_index3_[key3];
            if (static_cast<int>(v3.size()) >= 12) v3.erase(v3.begin());
            v3.push_back(pos);
        }
    }

    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, std::vector<int>> prompt_index4_; // Table A: prompt 4-grams
    std::unordered_map<uint64_t, std::vector<int>> gen_index4_;    // Table B: generated 4-grams
    std::unordered_map<uint64_t, std::vector<int>> gen_index3_;    // Table B: generated 3-grams
    int gen_start_ = 0;
    int cursor_pos_ = -1;
    bool cursor_locked_ = false;
    int miss_cooldown_ = 0;
};

} // namespace strata::glimmer
