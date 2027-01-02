// Per-graph bit-plane LM-head tracking for Verifier.
//
// When STRATA_VHEAD_BITPLANE=1 is active, a captured CUDA/HIP graph may run
// vhead_bitplane_argmax into m_out_ and skip writing head_logits_.  Whether
// head_logits_ must be materialized on demand by ensure_head_logits() is a
// property of the SPECIFIC captured graph that was just launched — not just
// the window size T.  Solo graphs are keyed by (is_tree, ar_off, sel_long, T),
// batch graphs by bkey(), and single-slot batch graphs by SingleSlotGraphEntry.
// Sharing a single head_bitplane_used_[T] array lets one variant (for example,
// a doorbell graph captured during a sampled request while experts are shrunk)
// clear the flag for another variant (a pre-captured zero-doorbell bit-plane
// graph), leaving head_logits_ stale after restoring full residency (#10774).
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace strata::core {

template <int MaxT>
struct SoloBitplaneBank {
    bool normal[2][MaxT + 1] = {};
    bool nr[2][MaxT + 1] = {};

    static bool in_range(int sel_long, int T) {
        return (sel_long == 0 || sel_long == 1) && T >= 1 && T <= MaxT;
    }

    void set(bool ar_off, int sel_long, int T, bool used) {
        if (!in_range(sel_long, T)) return;
        (ar_off ? nr : normal)[sel_long][T] = used;
    }

    bool get(bool ar_off, int sel_long, int T) const {
        if (!in_range(sel_long, T)) return false;
        return (ar_off ? nr : normal)[sel_long][T];
    }

    void clear_entry(bool ar_off, int sel_long, int T) {
        set(ar_off, sel_long, T, false);
    }

    void clear_sel(int sel_long) {
        if (sel_long != 0 && sel_long != 1) return;
        std::memset(normal[sel_long], 0, sizeof normal[sel_long]);
        std::memset(nr[sel_long], 0, sizeof nr[sel_long]);
    }

    void clear_all() {
        std::memset(normal, 0, sizeof normal);
        std::memset(nr, 0, sizeof nr);
    }
};

template <int LongT, int TreeCap>
struct VerifyBitplaneState {
    SoloBitplaneBank<LongT> solo;
    SoloBitplaneBank<TreeCap> tree;
    std::map<std::vector<int>, bool> batch;
    bool last_used = false;
    mutable bool materialized = false;

    void record_solo(bool is_tree, bool ar_off, int sel_long, int T, bool used) {
        if (is_tree) tree.set(ar_off, sel_long, T, used);
        else solo.set(ar_off, sel_long, T, used);
    }

    void select_solo(bool is_tree, bool ar_off, int sel_long, int T) {
        last_used = is_tree ? tree.get(ar_off, sel_long, T) : solo.get(ar_off, sel_long, T);
        materialized = false;
    }

    void record_batch(const std::vector<int>& key, bool used) {
        batch[key] = used;
    }

    void select_batch(const std::vector<int>& key) {
        const auto it = batch.find(key);
        last_used = (it != batch.end() && it->second);
        materialized = false;
    }

    void select_single_slot(int8_t bitplane) {
        last_used = (bitplane > 0);
        materialized = false;
    }

    void erase_batch(const std::vector<int>& key) {
        batch.erase(key);
    }

    void clear_solo_all() {
        solo.clear_all();
        tree.clear_all();
        last_used = false;
        materialized = false;
    }

    void clear_solo_linear() {
        solo.clear_all();
        materialized = false;
    }

    void clear_solo_sel(int sel_long) {
        solo.clear_sel(sel_long);
    }

    void clear_solo_entry(bool ar_off, int sel_long, int T) {
        solo.clear_entry(ar_off, sel_long, T);
    }

    void reset_materialized() const {
        materialized = false;
    }

    bool needs_materialize() const {
        return last_used && !materialized;
    }

    void mark_materialized() const {
        materialized = true;
    }
};

}  // namespace strata::core
