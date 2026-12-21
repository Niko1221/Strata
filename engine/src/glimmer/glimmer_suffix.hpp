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
    int match_len = 0;          // backward match length in tokens (>= kMinMatch when valid)
    int matched_ctx_len = 0;    // alias for match_len (for Wide-32/Wide-64 gating)
    int cont_len = 0;           // total continuation tokens available in history after match
    int draft_len = 0;          // proposed continuation length (width - 1 when valid)
    int tentative_cursor = -1;  // anchor index in history for this match (pass tentative_cursor + n_committed to commit)
    int width = 0;              // adaptive block width W in {0, 1, 2, 4, 8, 16, 32, 64}
    bool from_cursor = false;   // true when served from locked O(1) cursor

    bool has_draft() const noexcept { return width >= 2 && static_cast<int>(ids.size()) == width; }
    bool can_wide32() const noexcept { return matched_ctx_len >= 4 && cont_len >= 20; }
    bool can_wide64() const noexcept { return matched_ctx_len >= 4 && cont_len >= 40; }
    explicit operator bool() const noexcept { return has_draft(); }
};

// Wide-32 / Wide-64 linear suffix fast-path result (continuation tokens without anchor).
struct SuffixPeekResult {
    std::vector<int32_t> draft_tokens; // continuation tokens [0..draft_len-1] (excluding anchor)
    int draft_len = 0;                 // number of continuation tokens (0..kMaxDraft)
    int matched_ctx_len = 0;           // backward context match length (>= kMinMatch when valid)
    int tentative_cursor = -1;         // anchor index in history for transactional commit()
    int width = 0;                     // recommended block width W in {0, 1, 2, 4, 8, 16, 32, 64}
    bool from_cursor = false;          // true when served from locked O(1) cursor

    bool has_draft() const noexcept {
        return draft_len >= 1 && static_cast<int>(draft_tokens.size()) == draft_len;
    }
    bool can_wide32() const noexcept { return matched_ctx_len >= 4 && draft_len >= 20; }
    bool can_wide64() const noexcept { return matched_ctx_len >= 4 && draft_len >= 40; }
    explicit operator bool() const noexcept { return has_draft(); }
};

class SuffixDrafter {
public:
    static constexpr int kMinMatch = 4;
    static constexpr int kMaxOcc = 8;
    static constexpr int kMaxWidth = 64;
    static constexpr int kMaxDraft = kMaxWidth - 1; // 63 continuation tokens (Wide-64)

    // Reset history from prompt tokens only (for standalone use before first generated token).
    void reset(const std::vector<int32_t>& prompt) {
        hist_.clear();
        hist_.reserve(prompt.size() + 2048);
        index_.clear();
        cursor_pos_ = -1;
        cursor_locked_ = false;
        for (int32_t t : prompt) push_one(t);
    }

    // Reset history from prompt tokens + first generated token.
    void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
        reset(prompt);
        push_one(first_tok);
    }

    // Clear the locked continuation cursor without erasing history.
    void reset_cursor() noexcept {
        cursor_pos_ = -1;
        cursor_locked_ = false;
    }

    size_t history_size() const noexcept { return hist_.size(); }
    int cursor_pos() const noexcept { return cursor_pos_; }
    bool cursor_locked() const noexcept { return cursor_locked_; }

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
        if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur)) return prop;

        const int w = adaptive_width(1 + best_cont, max_width);
        if (w < 2) return prop;

        prop.match_len = best_len;
        prop.matched_ctx_len = best_len;
        prop.cont_len = best_cont;
        prop.draft_len = w - 1;
        prop.tentative_cursor = best_end;
        prop.width = w;
        prop.from_cursor = from_cur;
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
    // and matched_ctx_len for Wide-32 (ctx>=4, draft>=20) and Wide-64 (ctx>=4, draft>=40) fast paths.
    SuffixPeekResult peek_result(int max_width = kMaxWidth) const {
        SuffixPeekResult res;
        const int n = static_cast<int>(hist_.size());
        if (n <= 0 || max_width < 2) return res;

        int best_end = -1;
        int best_len = 0;
        int best_cont = 0;
        bool from_cur = false;
        if (!find_best_match(max_width, best_end, best_len, best_cont, from_cur)) return res;

        const int max_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
        const int dlen = std::min(best_cont, max_draft);
        if (dlen < 1) return res;

        res.matched_ctx_len = best_len;
        res.draft_len = dlen;
        res.tentative_cursor = best_end;
        res.from_cursor = from_cur;
        if (best_len >= 4 && dlen >= 40 && max_width >= 64) {
            res.width = 64;
        } else if (best_len >= 4 && dlen >= 20 && max_width >= 32) {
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

    // Commit n_committed newly verified tokens into history and update cursor state.
    // Pass next_cursor = tentative_cursor + n_committed when continuing a high-confidence
    // suffix streak, or next_cursor = -1 to unlock/clear the cursor.
    void commit(int n_committed, const int32_t* committed_ids, int next_cursor = -1) {
        if (committed_ids && n_committed > 0) {
            for (int i = 0; i < n_committed; ++i) push_one(committed_ids[i]);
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
    // Returns true if high-confidence suffix match of full block_size found.
    bool try_draft(int32_t anchor_tok, int block_size, std::vector<int32_t>& out) {
        const int need_cont = block_size - 1;
        const int n = static_cast<int>(hist_.size());
        if (block_size < 2 || n < kMinMatch + 1 || hist_[n - 1] != anchor_tok) return false;
        if (cursor_locked_ && cursor_pos_ >= 0 && cursor_pos_ + need_cont < n &&
            hist_[cursor_pos_] == anchor_tok) {
            out.resize(static_cast<size_t>(block_size));
            out[0] = anchor_tok;
            for (int i = 1; i < block_size; ++i) out[static_cast<size_t>(i)] = hist_[cursor_pos_ + i];
            return true;
        }
        const uint64_t key = gram4_key(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1]);
        const auto it = index_.find(key);
        if (it == index_.end()) return false;

        int best_end = -1;
        int best_len = 0;
        const auto& occs = it->second;
        for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
            const int end_p = occs[idx];
            if (end_p >= n - 1) continue;
            if (end_p + need_cont >= n) continue;
            if (n - 1 - end_p < kMinMatch) continue;
            int mlen = 0;
            while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hist_[end_p - mlen] == hist_[n - 1 - mlen]) {
                ++mlen;
            }
            if (mlen > best_len) {
                best_len = mlen;
                best_end = end_p;
            }
        }
        if (best_end < 0 || best_len < kMinMatch) return false;
        cursor_pos_ = best_end;
        out.resize(static_cast<size_t>(block_size));
        out[0] = anchor_tok;
        for (int i = 1; i < block_size; ++i) out[static_cast<size_t>(i)] = hist_[best_end + i];
        return true;
    }

private:
    bool find_best_match(int max_width, int& best_end, int& best_len, int& best_cont, bool& from_cur) const {
        const int n = static_cast<int>(hist_.size());
        if (n < kMinMatch + 1 || max_width < 2) return false;
        const int32_t anchor_tok = hist_[n - 1];

        // 1) Try locked O(1) cursor first for uninterrupted multi-block copies.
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
                return true;
            }
        }

        // 2) 4-gram hash lookup ending at hist_[n - 1] (anchor_tok).
        const uint64_t key = gram4_key(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1]);
        const auto it = index_.find(key);
        if (it == index_.end()) return false;

        const int cap_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
        int local_end = -1;
        int local_len = 0;
        int local_cont = 0;
        const auto& occs = it->second;
        for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
            const int end_p = occs[idx]; // index of hist_[n - 1] match
            if (end_p >= n - 1) continue;
            const int avail_cont = (n - 1) - end_p;
            // Avoid trivial self-overlapping tail loops shorter than kMinMatch.
            if (avail_cont < kMinMatch) continue;
            int mlen = 0;
            while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hist_[end_p - mlen] == hist_[n - 1 - mlen]) {
                ++mlen;
            }
            if (mlen < kMinMatch) continue;
            const int eff_d = std::min(avail_cont, cap_draft);
            const int best_eff_d = (local_end >= 0) ? std::min(local_cont, cap_draft) : 0;
            if (mlen > local_len || (mlen == local_len && eff_d > best_eff_d)) {
                local_len = mlen;
                local_end = end_p;
                local_cont = avail_cont;
            }
        }
        if (local_end < 0 || local_len < kMinMatch) return false;
        best_end = local_end;
        best_len = local_len;
        best_cont = local_cont;
        from_cur = false;
        return true;
    }

    static uint64_t gram4_key(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
        return h ^ (h >> 32);
    }

    void push_one(int32_t t) {
        const int pos = static_cast<int>(hist_.size());
        hist_.push_back(t);
        if (pos >= 3) {
            const uint64_t key = gram4_key(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            auto& v = index_[key];
            if (static_cast<int>(v.size()) >= kMaxOcc) v.erase(v.begin());
            v.push_back(pos);
        }
    }

    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, std::vector<int>> index_;
    int cursor_pos_ = -1;
    bool cursor_locked_ = false;
};

} // namespace strata::glimmer
