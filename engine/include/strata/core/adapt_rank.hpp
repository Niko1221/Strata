// include/strata/core/adapt_rank.hpp - the serve adaptive tier's choice of swaps as pure rules (no GPU needed to test).
//
// Per layer (the default): each layer's most-routed missing experts take the slots of that layer's least-routed residents.
// STRATA_ADAPT_ACROSS=1: one ranking over every layer, so the slots follow the layers the conversation routes to (basalt's
// rank_swaps(across)); only where every layer's blob has the same size and every slot has room for it, and never a layer's
// last resident.  STRATA_ADAPT_SATBOOST=1: after a round whose ranking had kSatRatio x --adapt-swaps swaps or more, the next
// round may take kSatBoost x as many (basalt's kSatBoost).  STRATA_ADAPT_SEED=1: the routing of the prompt just read seeds the
// counts the ranking reads (basalt's seed_usage_from_prompt).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::core {

/// Expert `in` of `layer` takes the slot that expert `out` of layer `lout` holds; the per-layer rule always has lout == layer.
struct AdaptSwap { float gain; int32_t layer, in, out, lout; };

constexpr float kAdaptCandFloor = 2.0f;     ///< per layer: the count a missing expert needs to be a candidate
constexpr float kAdaptAcrossFloor = 1.5f;   ///< across layers (basalt): every layer's residents compete, so a lower count
constexpr size_t kSatRatio = 2;
constexpr size_t kSatBoost = 4;
constexpr size_t kSatMaxSwaps = 1024;       ///< a boosted round's ceiling (a larger --adapt-swaps is not boosted past itself)

/// The per-layer ranking, swaps by gain.  `cand_ok(l, e)`: a missing expert the tier may copy in; `vict_ok(l, e)`: a resident
/// it may evict.
template <class CandOk, class VictOk>
void adapt_rank_layers(const float* usage, const int32_t* res, int64_t n_layers, int64_t n_expert, float min_gain,
                       CandOk&& cand_ok, VictOk&& vict_ok, std::vector<AdaptSwap>& swaps) {
    swaps.clear();
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert;
        const int32_t* r = res + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r[e] < 0) { if (u[e] >= kAdaptCandFloor && cand_ok(l, e)) cand.emplace_back(u[e], e); }
            else if (vict_ok(l, e)) vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
}

/// The ranking over every layer: the most-routed missing experts of any layer against the least-routed residents of any
/// layer, ties by (layer, expert).  A count that is not finite counts as 0.  A layer's last resident is never a victim: a layer
/// left without a slot could not win one back where STRATA_ADAPT_FETCH=2 holds its misses for the PCIe share, which admits
/// only into a slot of the layer itself.
template <class CandOk, class VictOk>
void adapt_rank_across(const float* usage, const int32_t* res, int64_t n_layers, int64_t n_expert, float min_gain,
                       CandOk&& cand_ok, VictOk&& vict_ok, std::vector<AdaptSwap>& swaps) {
    swaps.clear();
    struct Ent { float u; int32_t layer, e; };
    std::vector<Ent> cand, vict;
    std::vector<int64_t> left((size_t) std::max<int64_t>(0, n_layers), 0);   // per layer: the residents the round leaves
    for (int64_t l = 0; l < n_layers; ++l) {
        const float* u = usage + l * n_expert;
        const int32_t* r = res + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const float v = std::isfinite(u[e]) ? u[e] : 0.0f;
            if (r[e] < 0) { if (v >= kAdaptAcrossFloor && cand_ok(l, e)) cand.push_back({v, (int32_t) l, e}); }
            else {
                ++left[(size_t) l];
                if (vict_ok(l, e)) vict.push_back({v, (int32_t) l, e});
            }
        }
    }
    if (cand.empty() || vict.empty()) return;
    std::sort(cand.begin(), cand.end(), [](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u > b.u : std::tie(a.layer, a.e) < std::tie(b.layer, b.e);
    });
    std::sort(vict.begin(), vict.end(), [](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u < b.u : std::tie(a.layer, a.e) > std::tie(b.layer, b.e);
    });
    std::vector<uint8_t> used(vict.size(), 0);
    size_t first = 0;   // the first victim not taken; before it only taken ones, after it at most one per layer is held back
    for (const Ent& c : cand) {
        while (first < vict.size() && used[first]) ++first;
        size_t j = first;
        while (j < vict.size() && (used[j] || left[(size_t) vict[j].layer] <= 1)) ++j;
        if (j == vict.size() || c.u < vict[j].u + min_gain) break;
        used[j] = 1;
        --left[(size_t) vict[j].layer];
        swaps.push_back({c.u - vict[j].u, c.layer, c.e, vict[j].e, vict[j].layer});
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
}

/// STRATA_ADAPT_FETCH=2: `fetched` gets the layers where the PCIe share fetched since the last round (their pinned misses are
/// the admission's, not the tier's), but not a layer with no resident: the share admits only into a slot of the layer itself,
/// so there the tier's ranking is the only way back.  Every mark is taken.  `fetched` stays empty unless a layer is marked,
/// and keeps its storage from round to round.
inline void take_fetched_layers(int fetch_admit, std::vector<uint8_t>& fetch_avail, const int32_t* res, int64_t n_layers,
                                int64_t n_expert, std::vector<uint8_t>& fetched) {
    fetched.clear();
    if (fetch_admit == 2 && std::any_of(fetch_avail.begin(), fetch_avail.end(), [](uint8_t b) { return b != 0; })) {
        fetched.assign((size_t) std::max<int64_t>(0, n_layers), 0);
        for (size_t l = 0; l < fetched.size() && l < fetch_avail.size(); ++l) {
            const int32_t* r = res + (int64_t) l * n_expert;
            fetched[l] = fetch_avail[l] != 0 && std::any_of(r, r + n_expert, [](int32_t s) { return s >= 0; });
        }
    }
    std::fill(fetch_avail.begin(), fetch_avail.end(), (uint8_t) 0);
}

/// STRATA_ADAPT_ACROSS: a slot may take another layer's expert only when every layer's blob has the same size (basalt's rule:
/// a copy writes its own blob's bytes, so a smaller blob would leave the tail of a larger one in the slot, which the kernels'
/// padded rows read) and every slot has room for it.
inline bool across_slots_fit(const std::vector<uint64_t>& blob_bytes, const std::vector<uint64_t>& slot_room) {
    if (blob_bytes.empty() || slot_room.empty()) return false;
    const uint64_t b = blob_bytes.front();
    return b > 0 && std::all_of(blob_bytes.begin(), blob_bytes.end(), [&](uint64_t x) { return x == b; }) &&
           std::all_of(slot_room.begin(), slot_room.end(), [&](uint64_t r) { return r >= b; });
}

/// STRATA_ADAPT_SATBOOST: `cap` gives this round's swap cap, then records whether this round's ranking (`n_ranked` swaps
/// before the cap) saturates the next one.  A boosted cap stays within kSatMaxSwaps and `room` (the resident RAM mode's
/// exchange buffers), and is never below `base`.
struct AdaptSatBoost {
    bool saturated = false;
    size_t cap(size_t base, size_t n_ranked, size_t room = kSatMaxSwaps) {
        size_t c = base;
        if (saturated && base > 0) {
            const size_t lim = std::max(base, std::min(room, kSatMaxSwaps));
            c = base > lim / kSatBoost ? lim : base * kSatBoost;
        }
        saturated = base > 0 && n_ranked / kSatRatio >= base;
        return c;
    }
};

/// A setting's value read whole: blanks around the number are allowed; an empty value, trailing text ("64junk", "abc") or a
/// value out of the type's range is refused and leaves `v` as it was.
namespace strict {
inline bool strtod(const char* s, double& v) {
    if (s == nullptr) return false;
    char* end = nullptr;
    errno = 0;
    const double x = std::strtod(s, &end);
    if (end == s || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r' || *end == '\f' || *end == '\v') ++end;
    if (*end != '\0') return false;
    v = x;
    return true;
}
inline bool strtoll(const char* s, int64_t& v) {
    if (s == nullptr) return false;
    char* end = nullptr;
    errno = 0;
    const long long x = std::strtoll(s, &end, 10);
    if (end == s || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r' || *end == '\f' || *end == '\v') ++end;
    if (*end != '\0') return false;
    v = (int64_t) x;
    return true;
}
}  // namespace strict

/// The routing of a prompt, counted per (layer, expert) while it is read.
struct PromptRouteHist {
    int64_t n_layers = 0, n_expert = 0;
    std::vector<uint32_t> hist;   ///< [layer * n_expert + expert]
    std::vector<int64_t> rows;    ///< per layer: the tokens counted
    void reset(int64_t layers, int64_t experts) {
        n_layers = std::max<int64_t>(0, layers);
        n_expert = std::max<int64_t>(0, experts);
        hist.assign((size_t) (n_layers * n_expert), 0);
        rows.assign((size_t) n_layers, 0);
    }
    /// `n` ids of `layer` (tokens x `k`); an id outside [0, n_expert) is not counted
    void add(int64_t layer, const int32_t* ids, int64_t n, int64_t k) {
        if (layer < 0 || layer >= n_layers || ids == nullptr || n <= 0 || k <= 0) return;
        uint32_t* h = hist.data() + layer * n_expert;
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < n_expert && h[ids[i]] != std::numeric_limits<uint32_t>::max()) ++h[ids[i]];
        rows[(size_t) layer] += n / k;
    }
    int64_t tokens() const { return rows.empty() ? 0 : *std::max_element(rows.begin(), rows.end()); }
};

/// The seed's shape (basalt's kSeedTokens, kSeedKeep, kSeedTop): STRATA_ADAPT_SEED_TOKENS, _KEEP, _TOP.
struct AdaptSeedParams {
    double tokens = 64.0;   ///< the prompt counts as this many tokens of decode routing (0 < tokens <= 1e6)
    double keep = 0.3;      ///< what is left of every earlier count (0..1)
    int64_t top = 32;       ///< the missing experts seeded, most prompt entries first (>= 0)
};

/// Each value out of its range (or not a number) back to its default.
inline AdaptSeedParams adapt_seed_valid(AdaptSeedParams p) {
    const AdaptSeedParams d;
    if (!(p.tokens > 0.0 && p.tokens <= 1e6)) p.tokens = d.tokens;
    if (!(p.keep >= 0.0 && p.keep <= 1.0)) p.keep = d.keep;
    if (p.top < 0) p.top = d.top;
    return p;
}

/// Every count decays to `keep`; a resident expert gains its prompt entries scaled to `tokens` tokens of usage, a missing one
/// only when it is among the `top` with the most entries (ties: the lower index).  Returns the missing experts seeded.  An
/// empty histogram, tables of another size or params out of range change nothing; a count that is not finite or below 0
/// starts from 0.
inline size_t seed_usage(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                         const std::vector<int32_t>& res, const AdaptSeedParams& p) {
    if (tokens <= 0 || usage.empty() || hist.size() != usage.size() || res.size() != usage.size()) return 0;
    if (!(p.tokens > 0.0 && p.tokens <= 1e6) || !(p.keep >= 0.0 && p.keep <= 1.0) || p.top < 0) return 0;
    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<uint32_t, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (hist[i] == 0 || res[i] >= 0) continue;
        allow[i] = 0;
        rank.emplace_back(hist[i], i);
    }
    const size_t k = (uint64_t) p.top < (uint64_t) rank.size() ? (size_t) p.top : rank.size();
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const double scale = p.tokens / (double) tokens;
    constexpr double kMax = (double) std::numeric_limits<float>::max();
    for (size_t i = 0; i < hist.size(); ++i) {
        const double old = std::isfinite(usage[i]) && usage[i] > 0.0f ? (double) usage[i] : 0.0;
        const double add = allow[i] ? std::min(p.tokens, scale * (double) hist[i]) : 0.0;
        usage[i] = (float) std::min(kMax, old * p.keep + add);
    }
    return k;
}

}  // namespace strata::core
