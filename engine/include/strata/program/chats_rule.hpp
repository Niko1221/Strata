// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/program/chats_rule.hpp - STRATA_CHATS_DRAFTS: how many drafts does each chat of a step with several chats send?
//
// A step of S rows costs ms(S) and gives every chat its next token plus the drafts of it that stand.  A draft stands when all drafts before it stand, so
// the chance falls along a chat's chain, and the best n drafts of all chats together are the n with the highest chance: sorted once, every step size is
// judged by   (chats + sum of the chances) / (ms(S) + the time between two steps).
//   * ms(S) is measured (sizes not run yet lie on the line between their neighbours, or follow the usual shape);
//   * the chance of a draft is the draft layer's own probability, corrected by what its drafts of that probability did (greedy and sampled chats apart),
//     and for a lookup's draft the measured rate of matches of that length;
//   * every new pattern of rows costs a graph capture (10 to 30 ms), so a pattern that has its graph wins against a slightly better one that has none.
// It only chooses which drafts are checked: every token is still the model's own.  Header only, no GPU: src/program/chats_rule_test.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace strata::program::chats {

inline constexpr int kChats = 64;       ///< chats in one step
inline constexpr int kDeep = 7;         ///< drafts of one chat in one step (its token makes 8 rows)
inline constexpr int kRows = 64;        ///< rows of one step the cost table knows

/// What one chat of the next step could send.
struct Chat {
    int slot = 0;
    int n_mtp = 0;                      ///< drafts of the draft layer ...
    const float* p = nullptr;           ///< ... and its probability of each
    bool sampled = false;               ///< the request draws its tokens (temperature > 0): a likely draft stands less often
    int n_look = 0;                     ///< drafts of the lookup
    double q_look = 0.0;                ///< the chance that one of them stands
    int limit = kDeep;                  ///< drafts the context still has room for
    int64_t left = 1 << 30;             ///< tokens the request may still write: drafts past them are worth nothing
};

struct Choice {
    std::array<int, kChats> extra{};    ///< drafts of chat i (in the order given) ...
    std::array<int, kChats> real{};     ///< ... of which it has this many; the caller fills up with any token
    std::array<bool, kChats> look{};    ///< chat i sends the lookup's
    int rows = 0;
    double tokens = 0.0;                ///< expected
};

/// The measured time of a step by its rows.
class StepCost {
public:
    double ms(int rows) const {
        rows = std::clamp(rows, 1, kRows);
        if (n_[(size_t) rows] > 0) return ms_[(size_t) rows];
        int lo = rows, hi = rows;
        while (lo > 0 && n_[(size_t) lo] == 0) --lo;
        while (hi <= kRows && n_[(size_t) hi] == 0) ++hi;
        if (lo > 0 && hi <= kRows) {
            const double f = (double) (rows - lo) / (double) (hi - lo);
            return ms_[(size_t) lo] * (1.0 - f) + ms_[(size_t) hi] * f;
        }
        if (lo > 0) return ms_[(size_t) lo] * shape(rows) / shape(lo);
        if (hi <= kRows) return ms_[(size_t) hi] * shape(rows) / shape(hi);
        return 3.0 * shape(rows);
    }
    bool known(int rows) const { return rows >= 1 && rows <= kRows && n_[(size_t) rows] > 0; }
    void observe(int rows, double ms) {
        if (rows < 1 || rows > kRows || !(ms > 0.0)) return;
        double& m = ms_[(size_t) rows];
        int64_t& n = n_[(size_t) rows];
        if (n == 0) m = ms;
        else m += (std::min(ms, 2.0 * m) - m) * std::max(0.05, 1.0 / (double) (n + 1));   // (a stalled step counts as at most twice the usual)
        ++n;
    }
    std::string text() const {
        std::string s;
        char b[48];
        for (int r = 1; r <= kRows; ++r)
            if (n_[(size_t) r] > 0) {
                std::snprintf(b, sizeof b, "%s%d:%.2f(%lld)", s.empty() ? "" : " ", r, ms_[(size_t) r], (long long) n_[(size_t) r]);
                s += b;
            }
        return s;
    }
    /// The usual growth with the rows, 1 for one row (an RTX 5090: 3.1 ms, 4.0 at 4 rows, about 5 at 8).
    static double shape(int rows) { return 1.0 + 0.07 * (double) (rows - 1); }

private:
    std::array<double, kRows + 1> ms_{};
    std::array<int64_t, kRows + 1> n_{};
};

/// How often drafts of a probability stood.
class DraftRate {
public:
    double rate(double p, bool sampled) const {
        const size_t s = sampled ? 1 : 0, b = bucket(p);
        const double prior = std::clamp(p, 0.0, 1.0);
        return (ok_[s][b] + kPrior * prior) / (n_[s][b] + kPrior);
    }
    /// One chat's step: `sent` drafts of the draft layer, the first `held` of them stood.
    void observe(const float* p, int sent, int held, bool sampled) {
        const size_t s = sampled ? 1 : 0;
        for (int j = 0; j < sent && j <= held; ++j) {
            const size_t b = bucket((double) p[j]);
            ok_[s][b] = kKeep * ok_[s][b] + (j < held ? 1.0 : 0.0);
            n_[s][b] = kKeep * n_[s][b] + 1.0;
        }
    }

private:
    static size_t bucket(double p) { return (size_t) std::clamp((int) (p * 8.0), 0, 7); }
    static constexpr double kPrior = 6.0, kKeep = 0.99;
    std::array<std::array<double, 8>, 2> ok_{}, n_{};
};

class Rule {
public:
    /// `mode` 1: the same number of rows for every chat; 2: each chat its own.  `width`: the most rows of a chat with the draft layer's drafts (--spec).
    Rule(int mode, int width) : mode_(mode), width_(std::clamp(width, 1, kDeep + 1)) {}

    StepCost cost;
    DraftRate rate;

    /// The time of a step outside its run (drafts, commit, printing) and what one more step of the draft chain takes.
    void observe_rest(double ms) { if (ms > 0.0) rest_ms_ += (std::min(ms, 3.0 * rest_ms_) - rest_ms_) * 0.1; }
    void observe_chain(int steps, double ms) {
        if (steps >= 1 && ms > 0.0) chain_ms_ += (std::min(ms / steps, 3.0 * chain_ms_) - chain_ms_) * 0.1;
        for (int d = 0; d < kDeep; ++d) went_[(size_t) d] += ((d < steps ? 1.0 : 0.0) - went_[(size_t) d]) * 0.1;
    }
    double rest_ms() const { return rest_ms_; }
    double chain_ms() const { return chain_ms_; }
    /// Chain steps that nearly every round runs: they are launched without waiting for the probabilities before them.
    int sure_steps(int most) const {
        int d = 1;
        while (d < most && went_[(size_t) d] > 0.9) ++d;
        return d;
    }

    /// The drafts of the next step.  `cap`: its most rows.  `ready(extra)`: the graphs of this pattern exist.
    Choice choose(const Chat* chats, int n, int cap, const std::function<bool(const int*)>& ready) {
        Choice out;
        n = std::min({n, kChats, cap});
        if (n <= 0) return out;
        std::vector<List> lists = make_lists(chats, n, cap, out.look);
        std::vector<int> pattern((size_t) n, 0), best((size_t) n, 0);
        double best_v = -1.0;
        const auto key = active_key(chats, n);
        auto& known = seen_[key];
        auto consider = [&](const std::vector<int>& e) {
            int rows = n;
            for (int i = 0; i < n; ++i) {
                if (e[(size_t) i] > lists[(size_t) i].room) return;
                rows += e[(size_t) i];
            }
            if (rows > cap) return;
            const double tok = tokens(lists, e);
            double ms = cost.ms(rows) + rest_ms_;
            if (!cost.known(rows)) ms *= 0.9;   // a size never run is worth a try before it is judged by a guess
            if (!ready(e.data())) ms += known.size() < kFreePatterns ? kCaptureMs / kReuse : 3.0 * kCaptureMs / kReuse;
            const double v = tok / ms;
            if (v > best_v * (1.0 + 1e-9)) { best_v = v; best = e; out.rows = rows; out.tokens = tok; }
        };
        for (int w = 0; w <= kDeep && n * (w + 1) <= cap; ++w) {   // the same for all
            for (int i = 0; i < n; ++i) pattern[(size_t) i] = std::min(w, lists[(size_t) i].room);
            consider(pattern);
        }
        if (mode_ >= 2) {
            std::fill(pattern.begin(), pattern.end(), 0);
            consider(pattern);
            for (const Next& d : sorted(lists)) {                      // the best 1, 2, 3 ... drafts of all chats
                pattern[(size_t) d.chat] = d.at + 1;
                consider(pattern);
            }
            for (const std::vector<int8_t>& k : known) {               // patterns that ran before
                for (int i = 0; i < n; ++i) pattern[(size_t) i] = k[(size_t) i];
                consider(pattern);
            }
        }
        if (best_v < 0.0) { std::fill(best.begin(), best.end(), 0); out.rows = n; out.tokens = n; }
        for (int i = 0; i < n; ++i) {
            out.extra[(size_t) i] = best[(size_t) i];
            out.real[(size_t) i] = std::min(best[(size_t) i], lists[(size_t) i].n);
            if (out.look[(size_t) i] && best[(size_t) i] == 0) out.look[(size_t) i] = false;
        }
        std::vector<int8_t> k(best.begin(), best.end());
        if (std::find(known.begin(), known.end(), k) == known.end()) {
            if (known.size() >= kMostPatterns) known.erase(known.begin());
            known.push_back(std::move(k));
        }
        return out;
    }

    /// While the drafts are made: every chat has `done` of them (Chat::n_mtp, Chat::p).  Is one more step of the chain worth its time?
    bool more(const Chat* chats, int n, int done, int cap) const {
        if (done >= width_ - 1 || n <= 0 || n >= cap) return false;
        std::array<bool, kChats> look{};
        std::vector<List> now = make_lists(chats, std::min(n, kChats), cap, look);
        const double v0 = best_rate(now, cap, 0.0);
        bool any = false;
        for (int i = 0; i < std::min(n, kChats); ++i) {                 // the next draft of each chain, as likely to stand as the one before it
            List& l = now[(size_t) i];
            if (look[(size_t) i] || l.n != done || l.n >= l.room || l.n >= l.worth_most) continue;
            const double last = l.hold[(size_t) (l.n - 1)], before = l.n > 1 ? l.hold[(size_t) (l.n - 2)] : 1.0;
            l.hold[(size_t) l.n] = before > 0.0 ? last * last / before : 0.0;
            ++l.n;
            any = true;
        }
        return any && best_rate(now, cap, chain_ms_) > v0 * 1.01;
    }

    void forget_patterns() { seen_.clear(); }

    // counts for the log
    struct Counts { int64_t steps = 0, rows = 0, chats = 0, sent = 0, held = 0, first = 0, first_held = 0, look = 0, look_held = 0, fill = 0; } counts;
    void count(int rows, int chats) { ++counts.steps; counts.rows += rows; counts.chats += chats; }
    void count_chat(int sent, int real, int held, bool look) {
        counts.sent += real; counts.fill += sent - real; counts.held += std::min(held, real);
        if (look) { counts.look += real; counts.look_held += std::min(held, real); }
        else if (real > 0) { ++counts.first; counts.first_held += held > 0; }
    }
    std::string text() const {
        char b[420];
        const Counts& c = counts;
        auto pct = [](int64_t a, int64_t n) { return 100.0 * (double) a / (double) std::max<int64_t>(n, 1); };
        std::snprintf(b, sizeof b, "%lld steps, %.2f chats and %.2f rows a step, drafts sent %lld, held %lld (%.1f%%); first drafts of the draft layer held %lld of %lld (%.1f%%); "
                                   "lookup %lld of %lld; filler rows %lld; between two steps %.2f ms, a chain step %.2f ms; ms by rows ",
                      (long long) c.steps, (double) c.chats / (double) std::max<int64_t>(c.steps, 1), (double) c.rows / (double) std::max<int64_t>(c.steps, 1),
                      (long long) c.sent, (long long) c.held, pct(c.held, c.sent), (long long) c.first_held, (long long) c.first, pct(c.first_held, c.first),
                      (long long) c.look_held, (long long) c.look, (long long) c.fill, rest_ms_, chain_ms_);
        return b + cost.text();
    }

private:
    static constexpr double kCaptureMs = 20.0, kReuse = 60.0;
    static constexpr size_t kFreePatterns = 10, kMostPatterns = 48;

    struct List {
        int n = 0, room = 0, worth_most = 0;
        std::array<double, kDeep> hold{};   ///< hold[j]: the chance that the drafts 0..j all stand
    };
    struct Next { double hold; int chat, at; };

    static uint64_t active_key(const Chat* chats, int n) {
        uint64_t k = 0;
        for (int i = 0; i < n; ++i) k |= 1ull << (chats[i].slot & 63);
        return k;
    }
    static double tokens(const std::vector<List>& l, const std::vector<int>& e) {
        double t = 0.0;
        for (size_t i = 0; i < l.size(); ++i) {
            t += 1.0;
            for (int j = 0; j < std::min(e[i], l[i].n); ++j) t += l[i].hold[(size_t) j];
        }
        return t;
    }
    static std::vector<Next> sorted(const std::vector<List>& l) {
        std::vector<Next> v;
        for (size_t i = 0; i < l.size(); ++i)
            for (int j = 0; j < l[i].n; ++j) v.push_back({l[i].hold[(size_t) j], (int) i, j});
        std::stable_sort(v.begin(), v.end(), [](const Next& a, const Next& b) { return a.hold != b.hold ? a.hold > b.hold : a.at < b.at; });
        return v;
    }
    /// The best tokens per ms of these drafts, `add_ms` spent on top.
    double best_rate(const std::vector<List>& l, int cap, double add_ms) const {
        const int n = (int) l.size();
        double best = (double) n / (cost.ms(n) + rest_ms_ + add_ms);
        if (mode_ >= 2) {
            double t = n;
            int rows = n;
            for (const Next& d : sorted(l)) {
                if (++rows > cap) break;
                t += d.hold;
                best = std::max(best, t / (cost.ms(rows) + rest_ms_ + add_ms));
            }
            return best;
        }
        for (int w = 1; w <= kDeep && n * (w + 1) <= cap; ++w) {
            double t = n;
            for (const List& x : l) for (int j = 0; j < std::min(w, x.n); ++j) t += x.hold[(size_t) j];
            best = std::max(best, t / (cost.ms(n * (w + 1)) + rest_ms_ + add_ms));
        }
        return best;
    }
    std::vector<List> make_lists(const Chat* chats, int n, int cap, std::array<bool, kChats>& look) const {
        // what a row costs in tokens: the step's growth per row at the rate that one draft a chat would give
        const int hi = std::min(cap, 2 * n);
        const double slope = hi > n ? std::max(0.0, cost.ms(hi) - cost.ms(n)) / (double) (hi - n) : 0.0;
        const double price = slope * 1.5 * (double) n / (cost.ms(hi) + rest_ms_);
        std::vector<List> out((size_t) n);
        for (int i = 0; i < n; ++i) {
            const Chat& c = chats[i];
            const int room = std::clamp(c.limit, 0, kDeep), worth = (int) std::clamp<int64_t>(c.left - 1, 0, kDeep);
            List m, k;
            m.room = k.room = room;
            m.worth_most = k.worth_most = worth;
            double h = 1.0;
            for (m.n = 0; m.n < std::min({c.n_mtp, room, worth, width_ - 1}); ++m.n) m.hold[(size_t) m.n] = h *= rate.rate((double) c.p[m.n], c.sampled);
            h = 1.0;
            for (k.n = 0; k.n < std::min({c.n_look, room, worth}); ++k.n) k.hold[(size_t) k.n] = h *= std::clamp(c.q_look, 0.0, 1.0);
            look[(size_t) i] = k.n > 0 && worth_of(k, price) > 1.05 * worth_of(m, price) + 0.02;
            out[(size_t) i] = look[(size_t) i] ? k : m;
        }
        return out;
    }
    static double worth_of(const List& l, double price) {
        double v = 0.0, best = 0.0;
        for (int j = 0; j < l.n; ++j) { v += l.hold[(size_t) j] - price; best = std::max(best, v); }
        return best;
    }

    int mode_, width_;
    double rest_ms_ = 0.9, chain_ms_ = 0.25;
    std::array<double, kDeep + 1> went_{};
    std::map<uint64_t, std::vector<std::vector<int8_t>>> seen_;   ///< by the set of active chats: the patterns chosen before
};

}  // namespace strata::program::chats
