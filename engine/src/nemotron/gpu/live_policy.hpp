// gpu: nemotron global-key live-cache policy (adapter)
//
// nemotron's expert slot cache is keyed by the GLOBAL pair (layer, expert): stage.cu slot_reserve computes
// key = il*n_expert + ex, a space of n_trunk*n_expert (6656 for the 30B-A3B model: 52 trunk layers x 128
// experts). The lifted strata::core::live::Policy (live_cache.hpp) is flat over expert-id with
// kLiveMaxExperts=512 and cannot represent those pairs - per-layer expert ids would conflate the same id
// across 52 layers (different weights, one slot). This adapter mirrors Policy's heat/observe algorithm sized
// to the global key space, but ranks the evict over nemotron's NATIVE slot maps (slot_key/n_loaded) instead
// of Policy's spare/map/slots model - the two slot-management schemes are not interchangeable, and forcing
// Policy's spare-based poll here would mean rewriting slot_reserve's whole bookkeeping. It is nemotron-specific
// and opt-in (STRATA_NEMO_LIVE=1), leaving the lifted core and its unit test byte-for-byte for other models.
// live_cache.hpp's own contingency ("if more than 512, parameterize via std::vector") triggers it.
//
// Async promotion (Policy's submit/poll over a promo ring, alesha nc_engine.cu:2092-2126) is V2 (plan step 5):
// nemotron has no promo_ring yet, so this adapter ships the synchronous evict ranking (victim/choose) only.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::nemotron {

struct GlobalPolicy {
    std::vector<unsigned> prompt, heat;   // one slot per global key (layer*n_expert + expert)
    std::vector<uint64_t> last;
    uint64_t rows = 0;

    void init(int64_t n_keys) {
        prompt.assign((size_t)n_keys, 0);
        heat.assign((size_t)n_keys, 0);
        last.assign((size_t)n_keys, 0);
    }

    // base = il * n_expert: the router's per-layer expert ids become global keys base + ids[i]. Mirrors
    // Policy::observe (live_cache.hpp:28-40) - prefill counts prompt hits, decode decays heat every 128 rows.
    void observe(int base, const int* ids, int n, int tokens, bool prefill) {
        if (prefill) {
            for (int i = 0; i < n; ++i) ++prompt[base + ids[i]];
            return;
        }
        if (rows / 128 != (rows + tokens) / 128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i = 0; i < n; ++i) {
            ++heat[base + ids[i]];
            last[base + ids[i]] = rows;
        }
    }

    // The coldest resident expert (by heat, ties by last) that cand outranks. nemotron evicts through its own
    // slot_key/slot_map/n_loaded; this only ranks, returning the global key to evict (-1 when none is colder,
    // i.e. the candidate is not worth a slot). Mirrors Policy::victim (live_cache.hpp:59-68) over slot_key.
    int victim(const std::vector<int>& slot_key, int64_t n_loaded, int cand) const {
        int old = -1;
        for (int64_t s = 0; s < n_loaded; ++s) {
            int e = slot_key[(size_t)s];
            if (e < 0) continue;
            if (old < 0 || heat[e] < heat[old] || (heat[e] == heat[old] && last[e] < last[old]))
                old = e;
        }
        return old >= 0 && heat[cand] > heat[old] ? old : -1;
    }

    // The hottest missed expert worth pre-loading async (V2), if any reached heat >= 2. Mirrors Policy::choose
    // (live_cache.hpp:52-57); the pending gate is dropped here because async promotion lands in V2.
    int choose(const int* misses, int count) const {
        if (!count) return -1;
        int best = misses[0];
        for (int i = 1; i < count; ++i)
            if (heat[misses[i]] > heat[best]) best = misses[i];
        return heat[best] >= 2 ? best : -1;
    }
};

}  // namespace strata::nemotron