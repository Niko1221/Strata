// Optional Qwen4 text lookup. Infer one short replacement from this reply's
// committed tokens. The normal target verifier still decides every token.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace strata::spec {

class RepeatedEdit {
    using Id = int32_t;
    using View = std::span<const Id>;
    static constexpr int side = 8, max_gap = 8, max_run = 192;
    static constexpr int max_drafts = 15, max_prompt = 131072;
    static bool special(Id id) { return id < 0 || id >= 248044; }  // Qwen4 end-of-text and control tokens
    static bool same(View a, View b) { return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()); }

    // Only offsets survive append() reallocation. A negative end marks an
    // ambiguous 8-gram. Resolve collisions by comparing all eight tokens.
    const size_t prompt_size_;
    std::vector<int32_t> index_;
    int quiet_ = 0;
    bool seen_copy_ = false;

    size_t slot(View prompt, View key) const {
        uint32_t hash = 0x9e3779b9u;
        for (Id id : key) hash = (hash ^ uint32_t(id)) * 16777619u;
        const size_t mask = index_.size() - 1;
        size_t pos = (hash ^ (hash >> 16)) & mask;
        // Bound work on clustered hashes. An unindexed key is just a miss.
        for (int probes = 0; probes < 64; ++probes) {
            int end = index_[pos];
            if (end < 0) end = -end;
            if (!end || same(prompt.subspan(end - side, side), key)) return pos;
            pos = (pos + 1) & mask;
        }
        return index_.size();
    }

    void build(View prompt) {
        size_t capacity = 16;
        while (capacity < 2 * prompt.size()) capacity *= 2;
        index_.resize(capacity);
        for (int end = side; end <= int(prompt.size()); ++end) {
            const auto key = slot(prompt, prompt.subspan(end - side, side));
            if (key == index_.size()) continue;
            auto& at = index_[key];
            if (at == 0) at = end;
            else if (at > 0) at = -at;
        }
    }

    struct Gap {
        int src, dst, removed, added;
    };

    // Walk back over a literal span. A gap must have a unique alignment
    // with an exact left flank. For insertions keep one token as a marker.
    static std::optional<Gap> previous(View p, View r, int a, int b) {
        const int start = a;
        while (a > 0 && b > 0 && start - a < max_run && p[a - 1] == r[b - 1]) {
            if (special(p[a - 1])) return {};
            --a;
            --b;
        }
        if (start - a < side || start - a == max_run) return {};
        std::optional<Gap> found;
        for (int i = 0; i <= max_gap && a - i >= side; ++i) {
            for (int j = 0; j <= max_gap && b - j >= side; ++j) {
                if ((!i && !j) || a - i >= int(p.size()) || b - j >= int(r.size()) ||
                    p[a - i] == r[b - j]) continue;
                if (!same(p.subspan(a - i - side, side), r.subspan(b - j - side, side))) continue;
                if (found) return {};
                found = i ? Gap{a - i, b - j, i, j} : Gap{a - 1, b - j - 1, 1, j + 1};
            }
        }
        return found;
    }

    int direct(View p, View r, int cap, Id* out) const {
        if (r.size() < 3 * side + 2) return 0;
        const auto key = slot(p, r.last(side));
        if (key == index_.size()) return 0;
        const int pos = index_[key];
        if (pos < side) return 0;
        const auto last = previous(p, r, pos, int(r.size()));
        if (!last) return 0;
        const auto first = previous(p, r, last->src, last->dst);
        const View from = p.subspan(last->src, last->removed);
        const View to = r.subspan(last->dst, last->added);
        if (std::any_of(from.begin(), from.end(), special) || std::any_of(to.begin(), to.end(), special)) return 0;
        auto identical = [&](const std::optional<Gap>& g) {
            return g && same(from, p.subspan(g->src, g->removed)) && same(to, r.subspan(g->dst, g->added));
        };
        if (!identical(first)) return 0;

        // A varying identifier suffix may share a token with its separator.
        // For a short left flank and no right flank require a third example.
        const bool right = first->src + first->removed < int(p.size()) &&
                           last->src + last->removed < int(p.size()) &&
                           p[first->src + first->removed] == p[last->src + last->removed];
        auto agrees = [&](int at, int n) { return same(p.subspan(at - n, n), p.subspan(last->src - n, n)); };
        int left = right ? 2 : 4;
        if (!agrees(first->src, left)) {
            if (right || !agrees(first->src, 2)) return 0;
            const auto prior = previous(p, r, first->src, first->dst);
            if (!identical(prior) || !agrees(prior->src, 2)) return 0;
            left = 2;
        }
        auto occurs = [&](int i) {
            return i + last->removed < int(p.size()) && same(from, p.subspan(i, last->removed)) &&
                   agrees(i, left) && (!right || p[i + last->removed] == p[last->src + last->removed]);
        };
        // An unchanged occurrence contradicts the rule.
        for (int i = first->src + first->removed; i < pos; ++i)
            if (i != last->src && occurs(i)) return 0;

        bool changed = false;
        int n = 0;
        for (int j = pos; n < cap && j < int(p.size()) && !special(p[j]);) {
            if (!occurs(j)) {
                out[n++] = p[j++];
                continue;
            }
            if (changed || n + last->added > cap) break;
            std::copy(to.begin(), to.end(), out + n);
            n += last->added;
            j += last->removed;
            changed = true;
        }
        return changed && n >= 2 ? n : 0;
    }

public:
    static constexpr int evidence = 3 * side;  // three matching spans, not a literal suffix length
    using Draft = std::array<Id, max_drafts>;
    int windows = 0, offered = 0, accepted = 0;

    explicit RepeatedEdit(size_t prompt_size) : prompt_size_(prompt_size) {}

    // One instance per request. On failure leave the ordinary suffix draft intact.
    int propose(View history, int cap, Id* out, int raw_match) {
        // Avoid indexing unrelated prompts. Remember an earlier match for a
        // partial edit. A wide window can skip an entire matching flank.
        seen_copy_ = seen_copy_ || raw_match >= side;
        if (!seen_copy_ && cap < side) return 0;
        if (!out || cap < 2 || prompt_size_ < 3 * side || prompt_size_ > max_prompt ||
            history.size() < prompt_size_ + 3 * side + 2 || history.size() > max_prompt) return 0;
        if (quiet_) { --quiet_; return 0; }
        cap = std::min(cap, max_drafts);
        const View p = history.first(prompt_size_), r = history.subspan(prompt_size_);
        if (index_.empty()) build(p);
        std::array<Id, max_drafts + max_gap> candidate;
        int n = direct(p, r, cap, candidate.data());
        if (n) {
            std::copy_n(candidate.data(), n, out);
            return n;
        }
        // A verification may have committed the start of the replacement.
        // Resume only when the bridge and all overlapping proposals agree.
        std::array<Id, max_drafts> best;
        for (int d = 1; d <= max_gap; ++d) {
            const int len = direct(p, r.first(r.size() - d), cap + d, candidate.data()) - d;
            if (len < 2 || !same(View(candidate.data(), d), r.last(d))) continue;
            const int common = std::min(n, len);
            if (!std::equal(best.begin(), best.begin() + common, candidate.begin() + d)) return 0;
            n = n ? common : len;
            std::copy_n(candidate.begin() + d, n, best.begin());
        }
        if (n) std::copy_n(best.data(), n, out);
        return n;
    }

    void observe(int proposed, int hits) {
        if (proposed < 1) return;
        ++windows;
        offered += proposed;
        accepted += std::min(hits, proposed);
        if (hits < proposed) quiet_ = 8;
    }
};

}  // namespace strata::spec
