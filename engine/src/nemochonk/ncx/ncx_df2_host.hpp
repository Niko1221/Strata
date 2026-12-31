// ncx_df2_host.hpp - GPU-free DFlash2 tap mapping and Spec2 commit-boundary rules.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace ncx::df2::host {

struct TapLayer {
    int original_id = -1;  // original Megatron sublayer id, not the packed NCX block index
    bool has_mixer = false;
};

// Map DF2P target ids to slots in the packed NCX layer array.  The last tap is
// the final-norm sentinel and is deliberately not assigned to a mixer.
inline bool map_target_taps(const std::vector<TapLayer>& layers, const std::vector<int>& taps,
                            int target_layers, std::vector<int>& slots, std::string& err) {
    slots.assign(layers.size(), -1);
    if (target_layers <= 0 || taps.size() < 2 || taps.back() != target_layers) {
        err = "ncx df2: invalid target-layer/final-norm contract";
        return false;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].original_id < 0) {
            err = "ncx df2: packed layer has no original Megatron id";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (layers[j].original_id == layers[i].original_id) {
                err = "ncx df2: duplicate original Megatron layer id";
                return false;
            }
        }
    }
    for (size_t slot = 0; slot < taps.size(); ++slot) {
        if (taps[slot] < 0 || (slot + 1 < taps.size() && taps[slot] >= target_layers) ||
            (slot > 0 && taps[slot] <= taps[slot - 1])) {
            err = "ncx df2: target taps must be distinct, ascending, and below the final sentinel";
            return false;
        }
    }
    for (size_t slot = 0; slot + 1 < taps.size(); ++slot) {
        int matches = 0;
        for (size_t b = 0; b < layers.size(); ++b) {
            if (layers[b].original_id != taps[slot]) continue;
            if (!layers[b].has_mixer) {
                err = "ncx df2: target tap is not a mixer layer";
                return false;
            }
            if (slots[b] >= 0) {
                err = "ncx df2: multiple taps on one packed layer";
                return false;
            }
            slots[b] = static_cast<int>(slot);
            ++matches;
        }
        if (matches != 1) {
            err = "ncx df2: target mixer tap was not found exactly once";
            return false;
        }
    }
    return true;
}

// Spec2 verifies [y_cur, drafts...] but commits only y_cur plus the accepted
// prefix.  The bonus at am[n_acc] is emitted, never fed to the target/drafter.
inline int clamp_accepted_drafts(int n_acc, int chain_rows, int budget) {
    if (budget < 1) return 0;
    return std::max(0, std::min({n_acc, chain_rows, budget - 1}));
}
inline int committed_rows(int n_acc) { return n_acc + 1; }

}  // namespace ncx::df2::host
