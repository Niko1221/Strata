#pragma once
// Cleanroom zero-VRAM suffix lookup drafter for Hy4.1-Flash (Plan 2 Wave 2 E2-E4).
//
// Proposes tokens following the longest earlier occurrence of the current suffix in the
// conversation history (or an OpenAI `prediction` output seed, E4). Uses a 3-gram + 6-gram
// 8-way open-addressing hash table plus an O(1) sequential cursor hint so common code trigrams
// (braces, indentation, punctuation) stay locked during long file edits and tool outputs.
//
// Modes:
//   - Standalone zero-VRAM drafting (no DFly model loaded): propose(max_k, out)
//   - Chained after DFly2.1 proposals: propose_after(dfly_tokens, n_dfly, max_k, out)
//   - OpenAI prediction field (E4): seed_prediction(pred_tokens, n_pred)
//   - Copy windows up to 32 tokens (E3): verified in <= 8-row GPU graph chunks
//
// 100% lossless: every proposed token goes through exact target verification + sample-and-match.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::hy4_flash {

class SuffixLookupDrafter {
public:
    static constexpr int kWays = 8;
    static constexpr int kMaxDraftTokens = 32;

    explicit SuffixLookupDrafter(int min_match = 3, int max_match = 32, std::size_t table_bits = 16)
        : min_match_(std::max(3, min_match)),
          max_match_(std::max(min_match_, max_match)),
          mask_((std::size_t(1) << std::clamp<std::size_t>(table_bits, 10, 20)) - 1u) {
        table3_.resize(mask_ + 1u);
        table6_.resize(mask_ + 1u);
    }

    void reset() {
        clear_table(table3_, touched3_, dense3_);
        clear_table(table6_, touched6_, dense6_);
        hist_.clear();
        pred_begin_ = 0;
        pred_end_ = 0;
        has_cursor_ = false;
        cursor_pos_ = 0;
        cursor_hist_len_ = 0;
        last_match_ = 0;
        last_from_prediction_ = false;
        silence_misses_ = 0;
        silence_skip_ = 0;
        total_proposed_ = 0;
        total_accepted_ = 0;
    }

    /// E4: Seed predicted output tokens (e.g. OpenAI `prediction` field) BEFORE prompt tokens so
    /// suffix matches can pull directly from the predicted file/response without altering the actual
    /// prompt token stream. A sentinel separates prediction tokens from live conversation history.
    void seed_prediction(const int32_t* tokens, std::size_t n) {
        if (!tokens || n == 0) return;
        // Prediction lives in the prefix [0, pred_end_) followed by an unreachable sentinel token
        // so n-grams never bridge prediction and prompt boundaries.
        pred_begin_ = hist_.size();
        append_raw(tokens, n);
        pred_end_ = hist_.size();
        const int32_t sentinel = -2147483647;
        hist_.push_back(sentinel);
        has_cursor_ = false;
    }

    void append(const int32_t* tokens, std::size_t n) {
        if (!tokens || n == 0) return;
        append_raw(tokens, n);
    }

    void append(int32_t token) { append_raw(&token, 1); }

    /// Observe verification outcome to dynamically throttle futile probes on plain new prose
    /// while staying instantly responsive as soon as a match hits.
    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        total_proposed_ += proposed;
        total_accepted_ += accepted;
        if (accepted > 0) {
            silence_misses_ = 0;
            silence_skip_ = 0;
            if (has_cursor_) {
                cursor_pos_ += static_cast<std::size_t>(accepted);
                cursor_hist_len_ += static_cast<std::size_t>(accepted);
            }
        } else {
            has_cursor_ = false;
            ++silence_misses_;
            if (silence_misses_ >= 8) {
                silence_skip_ = std::min(silence_misses_ >= 24 ? 8 : 4, 8);
            }
        }
    }

    /// Propose up to `max_k` continuation tokens from the current committed history.
    int propose(int max_k, int32_t* out) {
        last_match_ = 0;
        last_from_prediction_ = false;
        if (!out || max_k <= 0 || hist_.size() < static_cast<std::size_t>(min_match_)) return 0;
        if (silence_skip_ > 0) {
            --silence_skip_;
            return 0;
        }
        const int k = std::min(max_k, kMaxDraftTokens);
        const std::size_t cur = hist_.size();
        std::size_t best_end = 0;
        int best_len = 0;
        bool from_pred = false;
        if (!find_best_match(nullptr, 0, cur, best_end, best_len, from_pred)) return 0;

        // Extract continuation tokens after `best_end` (stopping at sentinel or cur boundary).
        const std::size_t limit = (from_pred && best_end <= pred_end_) ? pred_end_ : (cur - 1u);
        int n = 0;
        while (n < k && best_end + static_cast<std::size_t>(n) < limit) {
            const int32_t tok = hist_[best_end + static_cast<std::size_t>(n)];
            if (tok == -2147483647) break;
            out[n++] = tok;
        }
        if (n > 0) {
            last_match_ = best_len;
            last_from_prediction_ = from_pred;
            has_cursor_ = true;
            cursor_pos_ = best_end;
            cursor_hist_len_ = cur;
        }
        return n;
    }

    /// E2 chained mode: propose up to `max_k` continuation tokens assuming `extra[0..n_extra)`
    /// (e.g. DFly2.1's proposal) immediately follow the committed history. Does NOT mutate history
    /// or committed cursor state.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                      int* match_len_out = nullptr) const {
        if (match_len_out) *match_len_out = 0;
        if (!out || max_k <= 0 || !extra || n_extra <= 0) return 0;
        const std::size_t virtual_len = hist_.size() + static_cast<std::size_t>(n_extra);
        if (virtual_len < static_cast<std::size_t>(min_match_)) return 0;
        const int k = std::min(max_k, kMaxDraftTokens);
        std::size_t best_end = 0;
        int best_len = 0;
        bool from_pred = false;
        if (!find_best_match(extra, n_extra, virtual_len, best_end, best_len, from_pred)) return 0;
        const std::size_t limit = (from_pred && best_end <= pred_end_) ? pred_end_ : hist_.size();
        int n = 0;
        while (n < k && best_end + static_cast<std::size_t>(n) < limit) {
            const int32_t tok = hist_[best_end + static_cast<std::size_t>(n)];
            if (tok == -2147483647) break;
            out[n++] = tok;
        }
        if (n > 0 && match_len_out) *match_len_out = best_len;
        return n;
    }

    int last_match() const noexcept { return last_match_; }
    bool last_from_prediction() const noexcept { return last_from_prediction_; }
    bool has_prediction() const noexcept { return pred_end_ > pred_begin_; }
    std::size_t size() const noexcept { return hist_.size(); }
    long total_proposed() const noexcept { return total_proposed_; }
    long total_accepted() const noexcept { return total_accepted_; }

private:
    struct Slot {
        uint64_t key = 0;
        uint32_t pos[kWays] = {};
        uint8_t n = 0;
    };

    static inline uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        const uint64_t h = mix64((static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) ^
                                 static_cast<uint32_t>(b)) ^
                           mix64(static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x9e3779b97f4a7c15ULL);
        return h == 0 ? 1ULL : h;
    }

    static inline uint64_t hash6(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f) noexcept {
        const uint64_t h = hash3(a, b, c) ^ mix64(hash3(d, e, f) + 0x517cc1b727220a95ULL);
        return h == 0 ? 1ULL : h;
    }

    int32_t token_at(const int32_t* extra, int n_extra, std::size_t idx) const noexcept {
        if (idx < hist_.size()) return hist_[idx];
        const std::size_t off = idx - hist_.size();
        return (extra && off < static_cast<std::size_t>(n_extra)) ? extra[off] : -2147483647;
    }

    void clear_table(std::vector<Slot>& tab, std::vector<uint32_t>& touched, bool& dense) {
        if (dense) {
            std::fill(tab.begin(), tab.end(), Slot{});
        } else {
            for (uint32_t idx : touched) tab[idx] = Slot{};
        }
        touched.clear();
        dense = false;
    }

    Slot* find_slot_mut(std::vector<Slot>& tab, uint64_t key, std::vector<uint32_t>& touched, bool& dense) {
        std::size_t idx = static_cast<std::size_t>(key) & mask_;
        for (std::size_t step = 0; step < 16; ++step) {
            Slot& s = tab[idx];
            if (s.key == key) return &s;
            if (s.key == 0) {
                s.key = key;
                s.n = 0;
                if (!dense) {
                    if (touched.size() * 8 < tab.size()) touched.push_back(static_cast<uint32_t>(idx));
                    else dense = true;
                }
                return &s;
            }
            idx = (idx + 1u) & mask_;
        }
        // Evict bucket head on 16-probe collision so hot recent n-grams always index cleanly.
        Slot& s = tab[static_cast<std::size_t>(key) & mask_];
        s.key = key;
        s.n = 0;
        return &s;
    }

    const Slot* find_slot_const(const std::vector<Slot>& tab, uint64_t key) const noexcept {
        std::size_t idx = static_cast<std::size_t>(key) & mask_;
        for (std::size_t step = 0; step < 16; ++step) {
            const Slot& s = tab[idx];
            if (s.key == key) return &s;
            if (s.key == 0) return nullptr;
            idx = (idx + 1u) & mask_;
        }
        return nullptr;
    }

    static void insert_pos(Slot* s, uint32_t end_pos) noexcept {
        if (!s) return;
        const int keep = std::min<int>(s->n, kWays - 1);
        for (int i = keep; i > 0; --i) s->pos[i] = s->pos[i - 1];
        s->pos[0] = end_pos;
        if (s->n < kWays) ++s->n;
    }

    void append_raw(const int32_t* tokens, std::size_t n) {
        const std::size_t old_sz = hist_.size();
        hist_.insert(hist_.end(), tokens, tokens + n);
        const std::size_t new_sz = hist_.size();
        for (std::size_t end = std::max<std::size_t>(3, old_sz + 1u); end <= new_sz; ++end) {
            const int32_t t0 = hist_[end - 3], t1 = hist_[end - 2], t2 = hist_[end - 1];
            if (t0 == -2147483647 || t1 == -2147483647 || t2 == -2147483647) continue;
            insert_pos(find_slot_mut(table3_, hash3(t0, t1, t2), touched3_, dense3_), static_cast<uint32_t>(end));
            if (end >= 6) {
                const int32_t p0 = hist_[end - 6], p1 = hist_[end - 5], p2 = hist_[end - 4];
                if (p0 != -2147483647 && p1 != -2147483647 && p2 != -2147483647) {
                    insert_pos(find_slot_mut(table6_, hash6(p0, p1, p2, t0, t1, t2), touched6_, dense6_),
                               static_cast<uint32_t>(end));
                }
            }
        }
    }

    bool find_best_match(const int32_t* extra, int n_extra, std::size_t vlen,
                         std::size_t& best_end, int& best_len, bool& best_pred) const noexcept {
        best_end = 0;
        best_len = 0;
        best_pred = false;
        if (vlen < static_cast<std::size_t>(min_match_)) return false;

        auto eval_candidate = [&](std::size_t cand_end) {
            if (cand_end < static_cast<std::size_t>(min_match_) || cand_end >= hist_.size()) return;
            if (n_extra == 0 && cand_end >= vlen - 1u) return;
            // Ensure there is at least one valid continuation token after cand_end.
            if (hist_[cand_end] == -2147483647) return;
            int mlen = 0;
            const int cap = static_cast<int>(std::min<std::size_t>({
                static_cast<std::size_t>(max_match_), cand_end, vlen}));
            while (mlen < cap) {
                const int32_t a = hist_[cand_end - 1u - static_cast<std::size_t>(mlen)];
                const int32_t b = token_at(extra, n_extra, vlen - 1u - static_cast<std::size_t>(mlen));
                if (a != b || a == -2147483647) break;
                ++mlen;
            }
            if (mlen < min_match_) return;
            const bool is_pred = (pred_end_ > pred_begin_) && (cand_end >= pred_begin_ && cand_end < pred_end_);
            // Prefer longer match; break ties toward prediction seed first, then most recent occurrence.
            const int eff_len = mlen + (is_pred ? 1 : 0);
            const int best_eff = best_len + (best_pred ? 1 : 0);
            if (eff_len > best_eff || (eff_len == best_eff && cand_end > best_end)) {
                best_len = mlen;
                best_end = cand_end;
                best_pred = is_pred;
            }
        };

        // 1. O(1) sequential cursor hint (stays locked across repeated braces/indentation).
        if (has_cursor_ && n_extra == 0 && vlen >= cursor_hist_len_) {
            const std::size_t delta = vlen - cursor_hist_len_;
            if (delta <= 64) {
                const std::size_t hint = cursor_pos_ + delta;
                eval_candidate(hint);
                // Small +/- 8 token re-lock scan for minor single-token edits inside a copied file.
                for (std::size_t off = 1; off <= 8; ++off) {
                    if (hint + off < hist_.size()) eval_candidate(hint + off);
                    if (hint > off) eval_candidate(hint - off);
                }
            }
        }

        // 2. 6-gram index (unique matches in long code files / diffs / JSON).
        const int32_t t0 = token_at(extra, n_extra, vlen - 3);
        const int32_t t1 = token_at(extra, n_extra, vlen - 2);
        const int32_t t2 = token_at(extra, n_extra, vlen - 1);
        if (vlen >= 6) {
            const int32_t p0 = token_at(extra, n_extra, vlen - 6);
            const int32_t p1 = token_at(extra, n_extra, vlen - 5);
            const int32_t p2 = token_at(extra, n_extra, vlen - 4);
            if (const Slot* s6 = find_slot_const(table6_, hash6(p0, p1, p2, t0, t1, t2))) {
                for (int i = 0; i < s6->n; ++i) eval_candidate(s6->pos[i]);
            }
        }

        // 3. 3-gram index (catches shorter 3..5-token matches).
        if (best_len < 6) {
            if (const Slot* s3 = find_slot_const(table3_, hash3(t0, t1, t2))) {
                for (int i = 0; i < s3->n; ++i) eval_candidate(s3->pos[i]);
            }
        }
        return best_len >= min_match_;
    }

    int min_match_ = 3;
    int max_match_ = 32;
    std::size_t mask_ = 0;
    std::vector<int32_t> hist_;
    std::vector<Slot> table3_, table6_;
    std::vector<uint32_t> touched3_, touched6_;
    bool dense3_ = false, dense6_ = false;
    std::size_t pred_begin_ = 0, pred_end_ = 0;
    bool has_cursor_ = false;
    std::size_t cursor_pos_ = 0, cursor_hist_len_ = 0;
    int last_match_ = 0;
    bool last_from_prediction_ = false;
    int silence_misses_ = 0, silence_skip_ = 0;
    long total_proposed_ = 0, total_accepted_ = 0;
};

} // namespace strata::hy4_flash
