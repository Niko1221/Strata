// src/core/adapt_rank_test.cpp - the serve adaptive tier's swap rules (adapt_rank.hpp): the per-layer default, STRATA_ADAPT_ACROSS,
// STRATA_ADAPT_SATBOOST, STRATA_ADAPT_SEED and the STRATA_ADAPT_FETCH=2 layer marks; no GPU needed.
#include "strata/core/adapt_rank.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <utility>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

using namespace strata::core;

namespace {

// The serve tier's per-layer ranking as it was written inline in generate.cpp before adapt_rank.hpp (0.2.25): the default
// must choose exactly these swaps, in this order.
struct OldSwap { float gain; int32_t layer, in, out; };
template <class CandOk, class VictOk>
std::vector<OldSwap> old_rank(const std::vector<float>& usage, const std::vector<int32_t>& res, int64_t n_layers, int64_t n_expert,
                              float min_gain, CandOk cand_ok, VictOk vict_ok) {
    std::vector<OldSwap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage.data() + l * n_expert;
        const int32_t* r = res.data() + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r[e] < 0) { if (u[e] >= 2.0f && cand_ok(l, e)) cand.emplace_back(u[e], e); }
            else if (vict_ok(l, e)) vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const OldSwap& a, const OldSwap& b) { return a.gain > b.gain; });
    return swaps;
}

// A residency table of `n_layers` x `n_expert` with `per_layer` residents per layer in distinct slots.
std::vector<int32_t> table(int64_t n_layers, int64_t n_expert, int per_layer) {
    std::vector<int32_t> res((size_t) (n_layers * n_expert), -1);
    int32_t slot = 0;
    for (int64_t l = 0; l < n_layers; ++l)
        for (int e = 0; e < per_layer; ++e) res[(size_t) (l * n_expert + e)] = slot++;
    return res;
}

// What the serve tier does with a round: the victim's slot goes to the incoming expert.  False when a swap would move a slot
// that is not where the swap says, or would put an expert into VRAM twice.
bool apply(std::vector<int32_t>& res, int64_t n_expert, const std::vector<AdaptSwap>& swaps) {
    for (const AdaptSwap& s : swaps) {
        const size_t out = (size_t) s.lout * (size_t) n_expert + (size_t) s.out;
        const size_t in = (size_t) s.layer * (size_t) n_expert + (size_t) s.in;
        if (res[out] < 0 || res[in] >= 0) return false;
        res[in] = res[out];
        res[out] = -1;
    }
    return true;
}

bool slots_unique(const std::vector<int32_t>& res, size_t expect) {
    std::set<int32_t> seen;
    for (int32_t r : res)
        if (r >= 0 && !seen.insert(r).second) return false;
    return seen.size() == expect;
}

const auto any_ok = [](int64_t, int32_t) { return true; };

}  // namespace

int main() {
    // ---- the per-layer default: the same swaps, in the same order, as the inline rule it replaced (many ties on purpose)
    {
        std::mt19937 rng(1234);
        for (int trial = 0; trial < 300; ++trial) {
            const int64_t L = 1 + (int64_t) (rng() % 6), E = 4 + (int64_t) (rng() % 28);
            std::vector<float> usage((size_t) (L * E));
            std::vector<int32_t> res((size_t) (L * E), -1);
            std::vector<uint8_t> blocked((size_t) (L * E)), pinned((size_t) (L * E));
            int32_t slot = 0;
            for (size_t i = 0; i < usage.size(); ++i) {
                usage[i] = (float) (rng() % 9) * 0.5f;   // 0, 0.5 ... 4.0: ties everywhere
                if (rng() % 3 == 0) res[i] = slot++;
                blocked[i] = rng() % 5 == 0;
                pinned[i] = rng() % 7 == 0;
            }
            auto cand_ok = [&](int64_t l, int32_t e) { return blocked[(size_t) (l * E + e)] == 0; };
            auto vict_ok = [&](int64_t l, int32_t e) { return pinned[(size_t) (l * E + e)] == 0; };
            const float gain = trial % 2 ? 1.5f : 0.5f;
            const std::vector<OldSwap> want = old_rank(usage, res, L, E, gain, cand_ok, vict_ok);
            std::vector<AdaptSwap> got;
            adapt_rank_layers(usage.data(), res.data(), L, E, gain, cand_ok, vict_ok, got);
            bool same = got.size() == want.size();
            for (size_t i = 0; same && i < got.size(); ++i)
                same = got[i].gain == want[i].gain && got[i].layer == want[i].layer && got[i].in == want[i].in &&
                       got[i].out == want[i].out && got[i].lout == got[i].layer;
            CHECK(same);
        }
    }

    // ---- across: a layer that routes more experts than its slots hold takes slots of a quiet layer
    {
        const int64_t L = 2, E = 8;
        std::vector<int32_t> res = table(L, E, 3);   // layer 0: experts 0-2 in slots 0-2; layer 1: experts 0-2 in slots 3-5
        std::vector<float> usage((size_t) (L * E), 0.0f);
        usage[0] = usage[1] = usage[2] = 9.0f;         // layer 0's residents are busy
        usage[3] = 8.0f; usage[4] = 7.0f;              // and two of its missing experts are routed a lot
        usage[8 + 0] = 0.0f; usage[8 + 1] = 0.5f; usage[8 + 2] = 6.0f;   // layer 1 is quiet but for expert 2
        std::vector<AdaptSwap> per;
        adapt_rank_layers(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, per);
        CHECK(per.empty());                            // per layer: layer 0's slots are all busy, nothing moves
        std::vector<AdaptSwap> sw;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 2);
        if (sw.size() == 2) {
            CHECK(sw[0].layer == 0 && sw[0].in == 3 && sw[0].lout == 1 && sw[0].out == 0 && sw[0].gain == 8.0f);
            CHECK(sw[1].layer == 0 && sw[1].in == 4 && sw[1].lout == 1 && sw[1].out == 1 && sw[1].gain == 6.5f);
        }
        std::vector<int32_t> after = res;
        CHECK(apply(after, E, sw));
        CHECK(slots_unique(after, 6));                // every slot still holds one expert
        CHECK(after[3] == 3 && after[4] == 4);        // layer 0's new experts sit in layer 1's old slots
        CHECK(after[8 + 0] < 0 && after[8 + 1] < 0 && after[8 + 2] == 5);
    }

    // ---- across: random rounds keep the slots a one-to-one map (no victim or candidate twice, no slot lost or shared)
    {
        std::mt19937 rng(77);
        for (int trial = 0; trial < 300; ++trial) {
            const int64_t L = 2 + (int64_t) (rng() % 5), E = 6 + (int64_t) (rng() % 20);
            std::vector<int32_t> res((size_t) (L * E), -1);
            std::vector<float> usage((size_t) (L * E));
            std::vector<uint8_t> pinned((size_t) (L * E));
            int32_t slots = 0;
            for (size_t i = 0; i < usage.size(); ++i) {
                usage[i] = (float) (rng() % 13) * 0.5f;
                if (rng() % 3 == 0) res[i] = slots++;
                pinned[i] = rng() % 6 == 0;
            }
            auto vict_ok = [&](int64_t l, int32_t e) { return pinned[(size_t) (l * E + e)] == 0; };
            std::vector<AdaptSwap> sw;
            adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, vict_ok, sw);
            std::set<std::pair<int32_t, int32_t>> ins, outs;
            bool ok = true;
            for (size_t i = 0; i < sw.size(); ++i) {
                ok = ok && ins.insert({sw[i].layer, sw[i].in}).second && outs.insert({sw[i].lout, sw[i].out}).second;
                ok = ok && vict_ok(sw[i].lout, sw[i].out) && sw[i].gain >= 1.5f;
                ok = ok && (i == 0 || sw[i - 1].gain >= sw[i].gain);
            }
            CHECK(ok);
            std::vector<int32_t> after = res;
            CHECK(apply(after, E, sw));
            CHECK(slots_unique(after, (size_t) slots));
            bool kept = true;                             // a layer with a resident before still has one
            for (int64_t l = 0; l < L; ++l) {
                const auto r0 = res.begin() + l * E, r1 = after.begin() + l * E;
                const auto held = [](int32_t s) { return s >= 0; };
                kept = kept && (std::none_of(r0, r0 + E, held) || std::any_of(r1, r1 + E, held));
            }
            CHECK(kept);
            std::vector<AdaptSwap> again;
            adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, vict_ok, again);
            bool same = again.size() == sw.size();
            for (size_t i = 0; same && i < sw.size(); ++i)
                same = again[i].layer == sw[i].layer && again[i].in == sw[i].in && again[i].lout == sw[i].lout && again[i].out == sw[i].out;
            CHECK(same);                                  // the same counts give the same round
        }
    }

    // ---- across: a count that is not finite neither ranks as a candidate nor poisons the order; such a resident counts as 0
    {
        const int64_t L = 2, E = 4;
        std::vector<int32_t> res = table(L, E, 2);
        std::vector<float> usage((size_t) (L * E), 1.0f);
        usage[2] = std::numeric_limits<float>::quiet_NaN();   // missing in layer 0
        usage[3] = std::numeric_limits<float>::infinity();    // missing in layer 0
        usage[4 + 0] = std::numeric_limits<float>::quiet_NaN();   // resident in layer 1
        usage[4 + 2] = 5.0f;                                       // missing in layer 1
        std::vector<AdaptSwap> sw;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].layer == 1 && sw[0].in == 2 && sw[0].lout == 1 && sw[0].out == 0 && sw[0].gain == 5.0f);
    }

    // ---- across: equal counts go in (layer, expert) order, candidates from the lowest, victims from the highest
    {
        const int64_t L = 2, E = 4;
        std::vector<int32_t> res = table(L, E, 3);   // experts 0-2 of each layer resident
        std::vector<float> usage((size_t) (L * E), 1.0f);
        usage[3] = usage[4 + 3] = 5.0f;              // expert 3 of each layer missing, both routed alike
        std::vector<AdaptSwap> sw;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 2);
        if (sw.size() == 2) {
            CHECK(sw[0].layer == 0 && sw[0].in == 3 && sw[0].lout == 1 && sw[0].out == 2 && sw[0].gain == 4.0f);
            CHECK(sw[1].layer == 1 && sw[1].in == 3 && sw[1].lout == 1 && sw[1].out == 1 && sw[1].gain == 4.0f);
        }
    }

    // ---- across: a layer's last resident is never a victim
    {
        const int64_t L = 2, E = 4;
        std::vector<int32_t> res((size_t) (L * E), -1);
        res[0] = 0; res[1] = 1; res[4 + 0] = 2;      // layer 0: experts 0, 1; layer 1: expert 0 alone
        std::vector<float> usage((size_t) (L * E), 0.0f);
        usage[0] = usage[1] = 9.0f;                   // layer 0's residents are busy
        usage[2] = 8.0f;                              // and its missing expert 2 is routed a lot
        std::vector<AdaptSwap> sw;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.empty());                            // layer 1's only slot (count 0) stays layer 1's
        res[4 + 1] = 3;                               // a second resident of layer 1
        usage[4 + 1] = 0.5f;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].layer == 0 && sw[0].in == 2 && sw[0].lout == 1 && sw[0].out == 0 && sw[0].gain == 8.0f);

        // all counts alike: the victims of the highest (layer, expert) first, until a layer is down to one slot
        std::vector<int32_t> r2 = table(L, E, 2);
        std::vector<float> u2((size_t) (L * E), 1.0f);
        u2[2] = u2[3] = u2[4 + 2] = u2[4 + 3] = 5.0f;
        adapt_rank_across(u2.data(), r2.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 2);
        if (sw.size() == 2) {
            CHECK(sw[0].layer == 0 && sw[0].in == 2 && sw[0].lout == 1 && sw[0].out == 1);
            CHECK(sw[1].layer == 0 && sw[1].in == 3 && sw[1].lout == 0 && sw[1].out == 1);
        }
        std::vector<int32_t> after = r2;
        CHECK(apply(after, E, sw));
        CHECK(slots_unique(after, 4));
        CHECK(after[4 + 0] >= 0);                     // layer 1 keeps expert 0
    }

    // ---- STRATA_ADAPT_FETCH=2: a fetched layer's marks are taken; its pinned misses stay the admission's, its residents may
    // still be evicted across layers
    {
        const std::vector<int32_t> r3 = table(3, 2, 1);   // every layer has a resident
        std::vector<uint8_t> avail = {1, 0, 1};
        std::vector<uint8_t> fetched;
        take_fetched_layers(2, avail, r3.data(), 3, 2, fetched);
        CHECK((fetched == std::vector<uint8_t>{1, 0, 1}));
        CHECK((avail == std::vector<uint8_t>{0, 0, 0}));
        avail = {1, 1, 0};
        take_fetched_layers(1, avail, r3.data(), 3, 2, fetched);
        CHECK(fetched.empty());                           // =1 holds no layer back
        CHECK((avail == std::vector<uint8_t>{0, 0, 0}));
        take_fetched_layers(2, avail, r3.data(), 3, 2, fetched);
        CHECK(fetched.empty());                           // no mark
        std::vector<uint8_t> none, idle;
        for (int round = 0; round < 3; ++round) take_fetched_layers(0, none, r3.data(), 3, 2, idle);
        CHECK(idle.empty() && idle.capacity() == 0);      // the default path never allocates for it

        const int64_t L = 2, E = 4;
        std::vector<int32_t> res = table(L, E, 2);
        std::vector<float> usage((size_t) (L * E), 0.0f);
        usage[0] = usage[1] = 6.0f;             // layer 0 (fetched): busy residents
        usage[2] = 9.0f;                        // layer 0: a pinned miss (the PCIe share's)
        usage[4 + 2] = 8.0f;                    // layer 1 (not fetched): a pinned miss
        avail = {1, 0};
        take_fetched_layers(2, avail, res.data(), L, E, fetched);
        auto cand_ok = [&](int64_t l, int32_t) { return fetched.empty() || !fetched[(size_t) l]; };   // every miss here is pinned
        std::vector<AdaptSwap> sw;
        adapt_rank_layers(usage.data(), res.data(), L, E, 1.5f, cand_ok, any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].layer == 1 && sw[0].in == 2 && sw[0].lout == 1);
        usage[4 + 0] = usage[4 + 1] = 7.0f;     // layer 1's own residents are busy now: across, a quiet fetched-layer slot does
        usage[1] = 0.0f;
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, cand_ok, any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].layer == 1 && sw[0].in == 2 && sw[0].lout == 0 && sw[0].out == 1);
    }

    // ---- STRATA_ADAPT_FETCH=2 with across: a layer left without a slot is not held back, so it wins one back
    {
        const int64_t L = 2, E = 4;
        std::vector<int32_t> res((size_t) (L * E), -1);
        res[0] = 0; res[1] = 1; res[2] = 2;          // layer 0 holds every slot; layer 1 has none
        std::vector<float> usage((size_t) (L * E), 0.0f);
        usage[1] = 0.5f; usage[2] = 9.0f;
        usage[4 + 1] = 8.0f;                         // layer 1's miss, pinned (the PCIe share's), routed a lot
        std::vector<uint8_t> avail = {1, 1}, fetched;   // the share fetched in both layers since the last round
        take_fetched_layers(2, avail, res.data(), L, E, fetched);
        CHECK((fetched == std::vector<uint8_t>{1, 0}));
        auto cand_ok = [&](const std::vector<uint8_t>& f) {   // every miss here is pinned
            return [&f](int64_t l, int32_t) { return f.empty() || !f[(size_t) l]; };
        };
        std::vector<AdaptSwap> sw;
        const std::vector<uint8_t> both = {1, 1};    // were layer 1 held back too, nothing could give it a slot
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, cand_ok(both), any_ok, sw);
        CHECK(sw.empty());
        adapt_rank_across(usage.data(), res.data(), L, E, 1.5f, cand_ok(fetched), any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].layer == 1 && sw[0].in == 1 && sw[0].lout == 0 && sw[0].out == 0 && sw[0].gain == 8.0f);
        std::vector<int32_t> after = res;
        CHECK(apply(after, E, sw));
        CHECK(after[4 + 1] == 0);                    // layer 1 has a slot again
    }

    // ---- across only where every layer's blob has the same size (basalt) and every slot has room for it
    {
        CHECK(across_slots_fit({100, 100, 100}, {100, 100, 100, 100}));
        CHECK(across_slots_fit({100, 100}, {100, 128, 120}));          // a slot may be larger than the blob
        CHECK(!across_slots_fit({100, 120}, {100, 100, 120, 120}));   // per-layer sized slots: back to per layer
        CHECK(!across_slots_fit({100, 120}, {120, 120, 128}));        // room for both, but the blobs differ in size
        CHECK(!across_slots_fit({100, 100}, {100, 99}));              // one slot too small
        CHECK(!across_slots_fit({}, {100}));
        CHECK(!across_slots_fit({100}, {}));
        CHECK(!across_slots_fit({0, 0}, {100}));
    }

    // ---- STRATA_ADAPT_SATBOOST: 4x after a round with 2x the cap's candidates, back once the ranking is short again
    {
        AdaptSatBoost sb;
        CHECK(sb.cap(96, 191) == 96);    // 191 < 192: not saturated
        CHECK(sb.cap(96, 192) == 96);    // this round saturates the next
        CHECK(sb.cap(96, 50) == 384);    // boosted; 50 < 192 ends it
        CHECK(sb.cap(96, 500) == 96);
        CHECK(sb.cap(96, 0) == 384);
        CHECK(sb.cap(96, 0) == 96);
        AdaptSatBoost big;
        CHECK(big.cap(300, 600) == 300);
        CHECK(big.cap(300, 0) == 1024);   // 4 x 300 is past the ceiling
        AdaptSatBoost huge;
        const size_t base = std::numeric_limits<size_t>::max() / 2;
        CHECK(huge.cap(base, std::numeric_limits<size_t>::max()) == base);
        CHECK(huge.cap(base, 0) == base);   // never past --adapt-swaps itself when that is above the ceiling, never wrapped
        AdaptSatBoost zero;
        CHECK(zero.cap(0, 1000) == 0);
        CHECK(zero.cap(0, 1000) == 0);
        AdaptSatBoost ram;                // the resident RAM mode: a boosted round stays within the exchange buffers
        CHECK(ram.cap(48, 96, 96) == 48);
        CHECK(ram.cap(48, 96, 96) == 96);   // 4 x 48 is past the 96 buffers
        CHECK(ram.cap(48, 0, 160) == 160);
        CHECK(ram.cap(48, 0, 160) == 48);
        AdaptSatBoost small;
        CHECK(small.cap(10, 20, 192) == 10);
        CHECK(small.cap(10, 0, 192) == 40);   // within the buffers: the plain boost
        AdaptSatBoost low;
        CHECK(low.cap(96, 500, 50) == 96);
        CHECK(low.cap(96, 500, 50) == 96);   // buffers below --adapt-swaps: no boost, and never below --adapt-swaps
        CHECK(low.cap(96, 0, 0) == 96);
    }

    // ---- the prompt histogram: bad ids and layers are not counted, a count saturates instead of wrapping
    {
        PromptRouteHist h;
        h.reset(2, 4);
        const int32_t ids0[] = {0, 1, 1, 3, -1, 4, 2, 1};   // 4 tokens x k = 2
        h.add(0, ids0, 8, 2);
        h.add(5, ids0, 8, 2);
        h.add(-1, ids0, 8, 2);
        h.add(1, nullptr, 8, 2);
        CHECK((h.hist == std::vector<uint32_t>{1, 3, 1, 1, 0, 0, 0, 0}));
        CHECK(h.rows[0] == 4 && h.rows[1] == 0 && h.tokens() == 4);
        const int32_t ids1[] = {2, 3};
        h.add(1, ids1, 2, 2);
        CHECK(h.tokens() == 4);
        h.hist[4 + 2] = std::numeric_limits<uint32_t>::max() - 1;
        h.add(1, ids1, 2, 2);
        h.add(1, ids1, 2, 2);
        CHECK(h.hist[4 + 2] == std::numeric_limits<uint32_t>::max());
        PromptRouteHist empty;
        CHECK(empty.tokens() == 0);
    }

    // ---- the seed: earlier counts decay to `keep`, residents gain their share, only the top missing experts are seeded
    {
        AdaptSeedParams p;   // 64 tokens, keep 0.3, top 32
        const std::vector<int32_t> res = {0, -1, -1, -1, 1, -1};
        std::vector<float> usage = {10.0f, 10.0f, 0.0f, 0.0f, 0.0f, 2.0f};
        const std::vector<uint32_t> hist = {32, 0, 16, 8, 0, 8};   // of 64 prompt tokens
        p.top = 2;   // the missing ones with entries: 2 (16), 3 (8), 5 (8): 2 and 3 (the tie goes to the lower index)
        CHECK(seed_usage(usage, hist, 64, res, p) == 2);
        CHECK(std::fabs(usage[0] - 35.0f) < 1e-4f);   // 10 x 0.3 + 32 x 64 / 64
        CHECK(std::fabs(usage[1] - 3.0f) < 1e-4f);    // decayed, no entries
        CHECK(std::fabs(usage[2] - 16.0f) < 1e-4f);
        CHECK(std::fabs(usage[3] - 8.0f) < 1e-4f);
        CHECK(std::fabs(usage[4] - 0.0f) < 1e-6f);
        CHECK(std::fabs(usage[5] - 0.6f) < 1e-4f);    // not in the top 2: decayed only

        std::vector<float> u2 = {5.0f, 5.0f};
        const std::vector<float> u2_before = u2;
        CHECK(seed_usage(u2, {0, 0}, 0, {0, -1}, AdaptSeedParams{}) == 0);           // an empty prompt changes nothing
        CHECK(u2 == u2_before);
        CHECK(seed_usage(u2, {1}, 10, {0, -1}, AdaptSeedParams{}) == 0);             // tables of another size
        CHECK(u2 == u2_before);
        AdaptSeedParams bad;
        bad.keep = 2.0f;
        CHECK(seed_usage(u2, {1, 1}, 10, {0, -1}, bad) == 0);
        bad = AdaptSeedParams{};
        bad.tokens = std::numeric_limits<double>::quiet_NaN();
        CHECK(seed_usage(u2, {1, 1}, 10, {0, -1}, bad) == 0);
        CHECK(u2 == u2_before);

        std::vector<float> u3 = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -4.0f,
                                 std::numeric_limits<float>::max()};
        const std::vector<uint32_t> h3 = {4, 4, 4, 1000};   // the last is past the 10 tokens read: bad data, capped at 64
        AdaptSeedParams one;
        one.keep = 1.0f;
        seed_usage(u3, h3, 10, {0, 1, 2, 3}, one);
        CHECK(std::fabs(u3[0] - 25.6f) < 1e-3f);   // 0 + 4 x 64 / 10
        CHECK(std::fabs(u3[1] - 25.6f) < 1e-3f);
        CHECK(std::fabs(u3[2] - 25.6f) < 1e-3f);
        CHECK(std::isfinite(u3[3]) && u3[3] == std::numeric_limits<float>::max());

        // seeded, the prompt's missing expert is a candidate of the very next round (it was not before)
        const int64_t L = 1, E = 4;
        std::vector<int32_t> r4 = table(L, E, 2);   // experts 0, 1 resident
        std::vector<float> u4 = {3.0f, 3.0f, 0.0f, 1.0f};
        std::vector<AdaptSwap> sw;
        adapt_rank_layers(u4.data(), r4.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.empty());
        AdaptSeedParams sp;
        CHECK(seed_usage(u4, {0, 16, 48, 0}, 64, r4, sp) == 1);   // expert 2: 48 of 64 tokens
        adapt_rank_layers(u4.data(), r4.data(), L, E, 1.5f, any_ok, any_ok, sw);
        CHECK(sw.size() == 1);
        if (sw.size() == 1) CHECK(sw[0].in == 2 && sw[0].out == 0);   // expert 0 (0.9) is now the quietest resident
    }

    // ---- the seed's settings: basalt's values by default, each value out of range back to its default
    {
        const AdaptSeedParams d;
        CHECK(d.tokens == 64.0 && d.keep == 0.3 && d.top == 32);
        const AdaptSeedParams s = adapt_seed_valid({128.0, 0.5, 256});
        CHECK(s.tokens == 128.0 && s.keep == 0.5 && s.top == 256);
        const AdaptSeedParams z = adapt_seed_valid({1e6, 0.0, 0});
        CHECK(z.tokens == 1e6 && z.keep == 0.0 && z.top == 0);
        const AdaptSeedParams one = adapt_seed_valid({16.0, 1.0, 5});
        CHECK(one.tokens == 16.0 && one.keep == 1.0 && one.top == 5);
        const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
        for (const AdaptSeedParams bad : {AdaptSeedParams{0.0, -0.1, -1}, AdaptSeedParams{-5.0, 1.5, -100},
                                          AdaptSeedParams{nan, nan, -1}, AdaptSeedParams{inf, inf, -1},
                                          AdaptSeedParams{1e6 + 1.0, -inf, -1}}) {
            const AdaptSeedParams b = adapt_seed_valid(bad);
            CHECK(b.tokens == 64.0 && b.keep == 0.3 && b.top == 32);
        }
        CHECK(adapt_seed_valid({128.0, 2.0, 7}).keep == 0.3);   // one bad value does not reset the others
        CHECK(adapt_seed_valid({128.0, 2.0, 7}).tokens == 128.0);
        CHECK(adapt_seed_valid({128.0, 2.0, 7}).top == 7);
        AdaptSeedParams neg_top;
        neg_top.top = -1;
        std::vector<float> u = {1.0f};
        CHECK(seed_usage(u, {1}, 1, {-1}, neg_top) == 0 && u[0] == 1.0f);   // a top below 0 seeds nothing
    }

    // ---- the seed's settings are read whole: an empty value, "abc" or "64junk" keeps the default
    {
        double d = 7.0;
        CHECK(strict::strtod("0.5", d) && d == 0.5);
        CHECK(strict::strtod("  1e3 \n", d) && d == 1000.0);
        d = 7.0;
        CHECK(!strict::strtod("abc", d) && d == 7.0);
        CHECK(!strict::strtod("64junk", d) && d == 7.0);
        CHECK(!strict::strtod("0.5 x", d) && d == 7.0);
        CHECK(!strict::strtod("", d) && d == 7.0);
        CHECK(!strict::strtod("   ", d) && d == 7.0);
        CHECK(!strict::strtod("1e999", d) && d == 7.0);
        CHECK(!strict::strtod(nullptr, d) && d == 7.0);
        int64_t n = 5;
        CHECK(strict::strtoll(" 256 ", n) && n == 256);
        CHECK(strict::strtoll("-3", n) && n == -3);
        n = 5;
        CHECK(!strict::strtoll("64junk", n) && n == 5);
        CHECK(!strict::strtoll("abc", n) && n == 5);
        CHECK(!strict::strtoll("12.5", n) && n == 5);
        CHECK(!strict::strtoll("", n) && n == 5);
        CHECK(!strict::strtoll("99999999999999999999", n) && n == 5);
        // as the serve start reads them (read as 0, KEEP=abc would erase every count and TOP=abc seed no missing expert)
        AdaptSeedParams p;
        strict::strtod("64junk", p.tokens);
        strict::strtod("abc", p.keep);
        strict::strtoll("abc", p.top);
        p = adapt_seed_valid(p);
        CHECK(p.tokens == 64.0 && p.keep == 0.3 && p.top == 32);
        AdaptSeedParams q;
        strict::strtod(" 128 ", q.tokens);
        strict::strtod("0.5", q.keep);
        strict::strtoll("256", q.top);
        q = adapt_seed_valid(q);
        CHECK(q.tokens == 128.0 && q.keep == 0.5 && q.top == 256);
    }

    if (fails == 0) std::printf("adapt_rank_test: OK\n");
    return fails == 0 ? 0 : 1;
}
